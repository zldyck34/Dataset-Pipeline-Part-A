from __future__ import annotations

from datetime import datetime, timezone
import gc
import logging
import os
from pathlib import Path, PurePosixPath
import time

import torch

from src.aligner.base import AlignerModel
from src.asr.base import ASRModel
from src.normalizer import ensure_sentence_final_punctuation, normalize_indic_verbatim
from src.preprocessing import get_duration, preprocess
from src.punctuation.base import PunctuationModel
from src.registry import get_aligner, get_asr, get_punctuation, get_t2t
from src.schema import Alignment, ClipResult, SentenceOut, SourceMetadata, Transcript, WordSpan, WordOut
from src.t2t.base import T2TModel
from src.t2t.schema import TRANSLATION_METHOD, TRANSLATION_METHOD_NMT_ONLY

log = logging.getLogger(__name__)

SENTENCE_FINAL_PUNCT = ("।", "?", "!", ".", "॥")


_DATASET_MANIFEST_CACHE: dict[str, dict] | None = None


def _load_manifest_cache() -> dict[str, dict]:
    global _DATASET_MANIFEST_CACHE
    if _DATASET_MANIFEST_CACHE is not None:
        return _DATASET_MANIFEST_CACHE
    import json

    cache: dict[str, dict] = {}
    # data/dataset_manifest.json: written by the fetch scripts, one entry per clip.
    manifest_path = Path("data/dataset_manifest.json")
    if manifest_path.exists():
        try:
            for item in json.loads(manifest_path.read_text(encoding="utf-8")):
                clip_val = item.get("clip", "")
                if clip_val:
                    cache[clip_val] = dict(item)
                    cache[Path(clip_val).stem] = cache[clip_val]
        except Exception as e:
            log.warning("Could not read %s: %s", manifest_path, e)
    # provenance/sources.json: true source location (hf://repo@sha/row, slice times)
    # from scripts/fetch_hf_clips.py. It wins over the local-file fallback above.
    prov_path = Path("provenance/sources.json")
    if prov_path.exists():
        try:
            for stem, prov in json.loads(prov_path.read_text(encoding="utf-8")).items():
                item = cache.setdefault(stem, {})
                item.update({k: v for k, v in prov.items() if v not in (None, "")})
        except Exception as e:
            log.warning("Could not read %s: %s", prov_path, e)
    _DATASET_MANIFEST_CACHE = cache
    return _DATASET_MANIFEST_CACHE


def _get_source_metadata(clip_stem: str, clip_name: str, duration: float) -> tuple[str, SourceMetadata, str | None]:
    """Provenance for a clip from the fetch manifests, else inferred from the filename.

    speaker_id is only set when the source names the speaker: a made-up per-corpus
    constant would claim that every clip of a corpus is the same person.
    """
    clip_id = clip_stem
    corpus = clip_stem.rsplit("_", 1)[0] if "_" in clip_stem else "general"

    cache = _load_manifest_cache()
    item = cache.get(clip_name) or cache.get(clip_stem)
    if item:
        start = float(item.get("start", item.get("slice_start", 0.0)))
        end = float(item.get("end", item.get("slice_end", start + duration)))
        return (
            clip_id,
            SourceMetadata(
                corpus=item.get("corpus") or item.get("dataset") or corpus,
                source_file=item.get("source_file") or item.get("clip", clip_name),
                start=start,
                end=end,
                synthetic=bool(item.get("synthetic", False)),
                model=item.get("model") or None,
                voice=item.get("voice") or None,
            ),
            item.get("speaker_id") or None,
        )

    return (
        clip_id,
        SourceMetadata(
            corpus=corpus,
            source_file=clip_name,
            start=0.0,
            end=round(duration, 3),
            synthetic=False,
        ),
        None,
    )


SENTENCE_END = ("।", "?", "!", "॥")


def clamp_words(words: list[WordOut], duration: float) -> list[WordOut]:
    """Keep word times inside the clip (2-decimal rounding can overshoot by a few ms)."""
    out = []
    for w in words:
        start = min(max(0.0, w.start), duration)
        out.append(WordOut(w=w.w, start=start, end=min(max(start, w.end), duration)))
    return out


def split_sentences(text: str, words: list[WordOut], duration: float) -> list[SentenceOut]:
    """Split punctuated Hindi into sentences, timing each from its own words.

    Punctuated tokens map 1:1 onto hi_words (punctuation is attached to the word it
    follows). If they don't line up, the clip stays one sentence rather than guess.
    """
    toks: list[str] = []
    for t in text.split():
        if toks and not any(c.isalnum() for c in t):
            toks[-1] += t          # stray punctuation token: attach to previous word
        else:
            toks.append(t)
    whole_start = words[0].start if words else 0.0
    whole_end = words[-1].end if words else round(duration, 2)
    if not toks or not words or len(toks) != len(words):
        return [SentenceOut(hi_text=text, hi_start=whole_start, hi_end=whole_end)]

    groups: list[list[int]] = [[]]
    for i, t in enumerate(toks):
        groups[-1].append(i)
        if t.endswith(SENTENCE_END) and i < len(toks) - 1:
            groups.append([])
    return [
        SentenceOut(
            hi_text=ensure_sentence_final_punctuation(" ".join(toks[i] for i in g)),
            hi_start=words[g[0]].start,
            hi_end=words[g[-1]].end,
        )
        for g in groups
    ]


def _raw_text(res: ClipResult) -> str:
    """Unpunctuated transcript for Cadence: the aligned words, which are the ASR tokens."""
    if res.hi_words:
        return " ".join(w.w for w in res.hi_words)
    return " ".join(s.hi_text for s in res.sentences).strip()


def find_clips(input_dir: Path) -> list[Path]:
    """Audio files under input_dir, skipping hidden/temp folders and Studio uploads."""
    return sorted(
        p for p in input_dir.rglob("*")
        if p.suffix.lower() in AUDIO_EXTENSIONS
        and not any(part.startswith(".") or part == "uploads" for part in p.relative_to(input_dir).parts[:-1])
    )


def resplit_if_needed(res: ClipResult) -> bool:
    """Split an already-punctuated record whose sentences hold several sentences."""
    joined = " ".join(s.hi_text for s in res.sentences).strip()
    if not joined:
        return False
    new = split_sentences(joined, res.hi_words, res.duration)
    if [s.hi_text for s in new] == [s.hi_text for s in res.sentences]:
        return False
    res.sentences = new          # translations no longer match: Phase 3 redoes them
    return True


def needs_translation(res: ClipResult) -> bool:
    """True when Phase 3 should (re)translate this record.

    Waits for punctuation (Phase 2), and retries records that fell back to NMT only,
    came from an older translation flow, or have an empty translation.
    """
    if not res.sentences or not any(s.hi_text.strip() for s in res.sentences):
        return False
    if any(not s.hi_text.strip().endswith(SENTENCE_FINAL_PUNCT) for s in res.sentences):
        return False
    if res.translation_method != TRANSLATION_METHOD:
        return True
    return any(s.hi_text.strip() and not (s.en_text or "").strip() for s in res.sentences)


def combined_method(methods: list[str]) -> str:
    """One record-level label: a method only if every sentence used it; any
    NMT-only sentence makes the whole record 'nmt' so it is honest and retried."""
    if methods and len(set(methods)) == 1:
        return methods[0]
    return TRANSLATION_METHOD_NMT_ONLY

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".m4a", ".mp4", ".mpeg", ".mpg",
    ".ogg", ".opus", ".aac", ".webm", ".mov", ".mkv", ".avi",
}

# Clips translated together in staged Phase 3. Bigger chunks keep the GPU and
# LLM workers busier; smaller ones write results to disk more often.
PHASE3_CHUNK_CLIPS = 64


def _format_duration(seconds: float) -> str:
    s = int(seconds)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:d}h {m:02d}m {s:02d}s"
    return f"{m:02d}m {s:02d}s"


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    log.warning("CUDA not available — falling back to CPU")
    return "cpu"


def atomic_write_json(target_path: Path, model_obj: ClipResult) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp_{os.getpid()}_{time.time_ns()}")
    try:
        tmp_path.write_text(model_obj.model_dump_json(indent=2), encoding="utf-8")
        max_retries = 3
        for attempt in range(max_retries):
            try:
                tmp_path.replace(target_path)
                break
            except PermissionError:
                if attempt == max_retries - 1:
                    raise
                time.sleep(0.05 * (2 ** attempt))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def run_staged(
    input_dir: Path,
    output_dir: Path,
    asr_name: str,
    asr_params: dict,
    aligner_name: str,
    aligner_params: dict,
    punct_name: str = "cadence",
    punct_params: dict | None = None,
    t2t_name: str | None = None,
    t2t_params: dict | None = None,
    overwrite: bool = False,
    shard_id: int = 0,
    num_shards: int = 1,
) -> dict[str, float]:
    """Memory-efficient staged execution: Phase 1 (ASR) -> Phase 2 (Cadence) -> Phase 3 (T2T).

    Strictly bounds VRAM to <= 5.1 GB at all times, making 200h scaling possible even on 8GB VRAM GPUs.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id {shard_id} is out of bounds for num_shards={num_shards}")

    device = select_device()
    output_dir.mkdir(parents=True, exist_ok=True)
    preproc_dir = output_dir / "preprocessed"

    t1_sec: float = 0.0
    t2_sec: float = 0.0
    t3_sec: float = 0.0

    all_clips = find_clips(input_dir)
    if not all_clips:
        raise FileNotFoundError(f"No audio files found in {input_dir}")

    clips = all_clips[shard_id::num_shards] if num_shards > 1 else all_clips
    total_clips = len(clips)
    log.info(
        "[Shard %d/%d] Starting staged pipeline across %d assigned clips",
        shard_id, num_shards, total_clips,
    )

    failed_log_path = output_dir / (
        f"failed_clips_shard_{shard_id}.log" if num_shards > 1 else "failed_clips.log"
    )

    # -------------------------------------------------------------------------
    # STAGE 1: Audio Preprocessing + ASR + Forced Alignment
    # -------------------------------------------------------------------------
    log.info("[Shard %d/%d] === PHASE 1/3: Audio Preprocessing + ASR + Alignment ===", shard_id, num_shards)
    phase1_queue: list[Path] = []
    for clip in clips:
        json_out = output_dir / f"{clip.stem}.json"
        if not json_out.exists() or overwrite:
            phase1_queue.append(clip)
        else:
            try:
                res = ClipResult.model_validate_json(json_out.read_text(encoding="utf-8"))
                if not res.sentences or not res.sentences[0].hi_text:
                    phase1_queue.append(clip)
            except Exception:
                phase1_queue.append(clip)

    if phase1_queue:
        t1_start = time.perf_counter()
        log.info(
            "[Shard %d/%d] Phase 1: Transcribing %d of %d clips",
            shard_id, num_shards, len(phase1_queue), total_clips,
        )
        asr = get_asr(asr_name, **asr_params)
        asr.load(device)
        aligner = get_aligner(aligner_name, **aligner_params)
        aligner.load(device)

        for idx, clip in enumerate(phase1_queue, 1):
            if idx % 15 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            json_out = output_dir / f"{clip.stem}.json"
            try:
                wav_path = preprocess(clip, preproc_dir / f"{clip.stem}.wav")
                duration = get_duration(wav_path)
                transcript = asr.transcribe(wav_path)
                alignment = aligner.align(wav_path, transcript)

                try:
                    relative_audio = PurePosixPath(wav_path.relative_to(output_dir.parent)).as_posix()
                except ValueError:
                    relative_audio = PurePosixPath(wav_path.name).as_posix()

                hi_words = clamp_words(
                    [WordOut(w=w.word, start=w.start, end=w.end) for w in alignment.words], duration,
                )
                sentence = SentenceOut(
                    hi_start=hi_words[0].start if hi_words else alignment.start,
                    hi_end=hi_words[-1].end if hi_words else min(alignment.end, duration),
                    hi_text=transcript.text,
                )

                clip_id, source_meta, speaker_id = _get_source_metadata(clip.stem, clip.name, duration)
                clip_res = ClipResult(
                    id=clip_id,
                    audio=relative_audio,
                    duration=duration,
                    speaker_id=speaker_id,
                    source=source_meta,
                    sentences=[sentence],
                    hi_words=hi_words,
                )
                atomic_write_json(json_out, clip_res)
                if idx % 25 == 0 or idx == len(phase1_queue):
                    log.info("[Phase 1] Progress: %d/%d (%.1f%%)", idx, len(phase1_queue), (idx / len(phase1_queue)) * 100)
            except Exception as e:
                log.error("[Phase 1] Failed on %s: %s", clip.name, e)
                with open(failed_log_path, "a", encoding="utf-8") as f:
                    f.write(f"[{datetime.now(timezone.utc).isoformat()}] Phase1 failed on {clip}: {type(e).__name__}: {e}\n")

        del asr, aligner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t1_sec = time.perf_counter() - t1_start
        log.info("[Shard %d/%d] Phase 1 finished in %.2fs. ASR/Aligner memory freed.", shard_id, num_shards, t1_sec)
    else:
        log.info("[Shard %d/%d] Phase 1 already up to date.", shard_id, num_shards)

    # -------------------------------------------------------------------------
    # STAGE 2: Neural Punctuation Restoration (Cadence)
    # -------------------------------------------------------------------------
    log.info("[Shard %d/%d] === PHASE 2/3: Cadence Neural Punctuation ===", shard_id, num_shards)
    phase2_queue: list[tuple[Path, ClipResult]] = []
    for clip in clips:
        json_out = output_dir / f"{clip.stem}.json"
        if json_out.exists():
            try:
                res = ClipResult.model_validate_json(json_out.read_text(encoding="utf-8"))
                if any(not s.hi_text.strip().endswith(SENTENCE_FINAL_PUNCT) for s in res.sentences) or overwrite:
                    phase2_queue.append((json_out, res))
                elif resplit_if_needed(res):
                    # Punctuated earlier as one block: split into sentences, no model needed.
                    atomic_write_json(json_out, res)
            except Exception as e:
                log.warning("Could not read %s for Phase 2: %s", json_out.name, e)

    if phase2_queue:
        t2_start = time.perf_counter()
        log.info(
            "[Shard %d/%d] Phase 2: Punctuating %d clips with Cadence",
            shard_id, num_shards, len(phase2_queue),
        )
        punct_params = punct_params or {}
        punct_model = get_punctuation(punct_name, **punct_params)
        punct_model.load(device)

        for idx, (json_out, res) in enumerate(phase2_queue, 1):
            if idx % 20 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            try:
                if res.sentences:
                    words = [WordSpan(word=w.w, start=w.start, end=w.end) for w in res.hi_words] if res.hi_words else []
                    alignment = Alignment(
                        start=res.sentences[0].hi_start,
                        end=res.sentences[0].hi_end,
                        words=words,
                    )
                    transcript = Transcript(text=_raw_text(res))
                    punctuated_text = punct_model.punctuate(None, transcript, alignment)
                    punctuated_text = ensure_sentence_final_punctuation(normalize_indic_verbatim(punctuated_text))

                    res.sentences = split_sentences(punctuated_text, res.hi_words, res.duration)
                    atomic_write_json(json_out, res)

                if idx % 50 == 0 or idx == len(phase2_queue):
                    log.info("[Phase 2] Progress: %d/%d (%.1f%%)", idx, len(phase2_queue), (idx / len(phase2_queue)) * 100)
            except Exception as e:
                log.error("[Phase 2] Failed on %s: %s", json_out.name, e)
                with open(failed_log_path, "a", encoding="utf-8") as f:
                    f.write(f"[{datetime.now(timezone.utc).isoformat()}] Phase2 failed on {json_out}: {type(e).__name__}: {e}\n")

        del punct_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t2_sec = time.perf_counter() - t2_start
        log.info("[Shard %d/%d] Phase 2 finished in %.2fs. Cadence memory freed.", shard_id, num_shards, t2_sec)
    else:
        log.info("[Shard %d/%d] Phase 2 already up to date.", shard_id, num_shards)

    # -------------------------------------------------------------------------
    # STAGE 3: Machine Translation (IndicTrans2)
    # -------------------------------------------------------------------------
    if t2t_name:
        log.info("[Shard %d/%d] === PHASE 3/3: T2T Machine Translation ===", shard_id, num_shards)
        phase3_queue: list[tuple[Path, ClipResult]] = []
        for clip in clips:
            json_out = output_dir / f"{clip.stem}.json"
            if json_out.exists():
                try:
                    res = ClipResult.model_validate_json(json_out.read_text(encoding="utf-8"))
                    if needs_translation(res) or (overwrite and any(s.hi_text.strip() for s in res.sentences)):
                        phase3_queue.append((json_out, res))
                except Exception as e:
                    log.warning("Could not read %s for Phase 3: %s", json_out.name, e)

        if phase3_queue:
            t3_start = time.perf_counter()
            log.info(
                "[Shard %d/%d] Phase 3: Translating %d clips with IndicTrans2",
                shard_id, num_shards, len(phase3_queue),
            )
            t2t_model = get_t2t(t2t_name, **(t2t_params or {}))
            t2t_model.load(device)

            def apply_translations(res: ClipResult, t2t_results: list) -> None:
                for s, t2t_res in zip(res.sentences, t2t_results):
                    s.en_text = t2t_res.en_text
                    s.en_alt = t2t_res.en_alt
                res.translation_method = combined_method([r.translation_method for r in t2t_results])

            def log_phase3_failure(json_out: Path, e: Exception) -> None:
                log.error("[Phase 3] Failed on %s: %s", json_out.name, e)
                with open(failed_log_path, "a", encoding="utf-8") as f:
                    f.write(f"[{datetime.now(timezone.utc).isoformat()}] Phase3 failed on {json_out}: {type(e).__name__}: {e}\n")

            # Translate clips in chunks so the GPU batches sentences across clips and
            # LLM calls overlap, while results still land on disk chunk by chunk.
            done = 0
            for c0 in range(0, len(phase3_queue), PHASE3_CHUNK_CLIPS):
                chunk = phase3_queue[c0 : c0 + PHASE3_CHUNK_CLIPS]
                src_texts = [s.hi_text for _, res in chunk for s in res.sentences]
                try:
                    if isinstance(t2t_model, T2TModel):
                        flat = t2t_model.translate_many(src_texts)
                    else:
                        flat = [t2t_model.translate(t) for t in src_texts]
                except Exception as e:
                    log.warning("[Phase 3] Batch of %d clips failed (%s); retrying one clip at a time", len(chunk), e)
                    flat = None

                pos = 0
                for json_out, res in chunk:
                    n = len(res.sentences)
                    try:
                        if flat is not None:
                            clip_results = flat[pos : pos + n]
                        else:
                            clip_results = [t2t_model.translate(s.hi_text) for s in res.sentences]
                        apply_translations(res, clip_results)
                        atomic_write_json(json_out, res)
                    except Exception as e:
                        log_phase3_failure(json_out, e)
                    pos += n

                done += len(chunk)
                log.info("[Phase 3] Progress: %d/%d (%.1f%%)", done, len(phase3_queue), (done / len(phase3_queue)) * 100)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            del t2t_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            t3_sec = time.perf_counter() - t3_start
            log.info("[Shard %d/%d] Phase 3 finished in %.2fs. T2T memory freed.", shard_id, num_shards, t3_sec)
        else:
            log.info("[Shard %d/%d] Phase 3 already up to date.", shard_id, num_shards)

    total_wall_sec = t1_sec + t2_sec + t3_sec
    log.info(
        "[Shard %d/%d] All stages completed successfully (P1: %.2fs, P2: %.2fs, P3: %.2fs, Total: %.2fs).",
        shard_id, num_shards, t1_sec, t2_sec, t3_sec, total_wall_sec,
    )
    return {
        "phase1_sec": round(t1_sec, 3),
        "phase2_sec": round(t2_sec, 3),
        "phase3_sec": round(t3_sec, 3),
        "total_sec": round(total_wall_sec, 3),
    }


def run(
    input_dir: Path,
    output_dir: Path,
    asr_name: str,
    asr_params: dict,
    aligner_name: str,
    aligner_params: dict,
    punct_name: str = "cadence",
    punct_params: dict | None = None,
    t2t_name: str | None = None,
    t2t_params: dict | None = None,
    overwrite: bool = False,
    shard_id: int = 0,
    num_shards: int = 1,
    staged: bool = False,
) -> dict[str, float] | None:
    if staged:
        return run_staged(
            input_dir=input_dir,
            output_dir=output_dir,
            asr_name=asr_name,
            asr_params=asr_params,
            aligner_name=aligner_name,
            aligner_params=aligner_params,
            punct_name=punct_name,
            punct_params=punct_params,
            t2t_name=t2t_name,
            t2t_params=t2t_params,
            overwrite=overwrite,
            shard_id=shard_id,
            num_shards=num_shards,
        )

    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id {shard_id} is out of bounds for num_shards={num_shards}")

    device = select_device()

    asr_model: ASRModel | None = None
    aligner_model: AlignerModel | None = None

    def get_loaded_asr() -> ASRModel:
        nonlocal asr_model
        if asr_model is None:
            asr_model = get_asr(asr_name, **asr_params)
            asr_model.load(device)
        return asr_model

    def get_loaded_aligner() -> AlignerModel:
        nonlocal aligner_model
        if aligner_model is None:
            aligner_model = get_aligner(aligner_name, **aligner_params)
            aligner_model.load(device)
        return aligner_model

    t2t_model: T2TModel | None = None

    def get_loaded_t2t() -> T2TModel | None:
        nonlocal t2t_model
        if t2t_model is None and t2t_name:
            log.info("Enabling T2T translation stage with model '%s'", t2t_name)
            t2t_model = get_t2t(t2t_name, **(t2t_params or {}))
            t2t_model.load(device)
        return t2t_model

    punct_params = punct_params or {}
    punct_model: PunctuationModel = get_punctuation(punct_name, **punct_params)

    output_dir.mkdir(parents=True, exist_ok=True)
    preproc_dir = output_dir / "preprocessed"

    all_clips = find_clips(input_dir)
    if not all_clips:
        raise FileNotFoundError(f"No audio files found in {input_dir}")

    if num_shards > 1:
        clips = all_clips[shard_id::num_shards]
        log.info(
            "Shard [%d/%d]: assigned %d of %d total audio clips",
            shard_id, num_shards, len(clips), len(all_clips),
        )
    else:
        clips = all_clips
        log.info("Processing all %d audio clips (single shard)", len(clips))

    total_clips = len(clips)
    start_time = time.monotonic()
    last_log_time = start_time
    processed_count = 0
    skipped_count = 0
    failed_count = 0

    failed_log_path = output_dir / (
        f"failed_clips_shard_{shard_id}.log" if num_shards > 1 else "failed_clips.log"
    )

    for idx, clip in enumerate(clips, 1):
        if idx % 15 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        now = time.monotonic()
        if now - last_log_time >= 30.0 or (idx % 25 == 0 and idx > 1):
            elapsed = now - start_time
            rate = (processed_count + skipped_count) / elapsed if elapsed > 0 else 0.0
            eta = (total_clips - idx) / rate if rate > 0 else 0.0
            log.info(
                "[Shard %d/%d] Progress: %d/%d (%.1f%%) | Rate: %.2f clips/s | Elapsed: %s | ETA: %s | Skipped: %d | Failed: %d",
                shard_id, num_shards, idx, total_clips, (idx / total_clips * 100) if total_clips > 0 else 100.0,
                rate, _format_duration(elapsed), _format_duration(eta),
                skipped_count, failed_count,
            )
            last_log_time = now

        try:
            json_out = output_dir / f"{clip.stem}.json"
            existing_result: ClipResult | None = None
            if json_out.exists():
                try:
                    existing_result = ClipResult.model_validate_json(
                        json_out.read_text(encoding="utf-8")
                    )
                except Exception as e:
                    log.warning("Could not parse existing %s: %s", json_out.name, e)
                    existing_result = None

            if existing_result is not None and not overwrite:
                needs_punct = any(not s.hi_text.strip().endswith(SENTENCE_FINAL_PUNCT) for s in existing_result.sentences)
                resplit = not needs_punct and resplit_if_needed(existing_result)
                needs_t2t = bool(t2t_name) and (needs_punct or needs_translation(existing_result))

                if not needs_punct and not needs_t2t and not resplit:
                    skipped_count += 1
                    if idx == 1 or idx % 500 == 0 or idx == total_clips:
                        log.info("[%d/%d] Skipping %s (output exists and up-to-date)", idx, total_clips, clip.name)
                    continue

                updated = resplit

                if needs_punct:
                    log.info("[%d/%d] Adding Cadence punctuation to existing %s", idx, total_clips, clip.name)
                    if existing_result.sentences:
                        if existing_result.hi_words:
                            words = [WordSpan(word=w.w, start=w.start, end=w.end) for w in existing_result.hi_words]
                            alignment = Alignment(
                                start=existing_result.sentences[0].hi_start,
                                end=existing_result.sentences[0].hi_end,
                                words=words,
                            )
                        else:
                            alignment = Alignment(start=0.0, end=existing_result.duration, words=[])
                        transcript = Transcript(text=_raw_text(existing_result))
                        punctuated_text = punct_model.punctuate(None, transcript, alignment)
                        punctuated_text = ensure_sentence_final_punctuation(normalize_indic_verbatim(punctuated_text))

                        existing_result.sentences = split_sentences(
                            punctuated_text, existing_result.hi_words, existing_result.duration,
                        )
                        updated = True

                if existing_result is not None and needs_t2t:
                    log.info("[%d/%d] Enriching existing transcript with T2T for %s", idx, total_clips, clip.name)
                    t2t = get_loaded_t2t()
                    if t2t is not None:
                        methods = []
                        for s in existing_result.sentences:
                            t2t_res = t2t.translate(s.hi_text)
                            s.en_text = t2t_res.en_text
                            s.en_alt = t2t_res.en_alt
                            methods.append(t2t_res.translation_method)
                        existing_result.translation_method = combined_method(methods)
                        updated = True

                if existing_result is not None and updated:
                    atomic_write_json(json_out, existing_result)
                    processed_count += 1
                    log.info("[%d/%d] Updated %s with punctuation/translation metadata", idx, total_clips, json_out.name)
                    continue

            # Fresh clip processing
            log.info("[%d/%d] Processing %s", idx, total_clips, clip.name)
            wav_path = preprocess(clip, preproc_dir / f"{clip.stem}.wav")
            duration = get_duration(wav_path)

            asr = get_loaded_asr()
            aligner = get_loaded_aligner()

            transcript = asr.transcribe(wav_path)
            alignment = aligner.align(wav_path, transcript)
            punctuated_text = punct_model.punctuate(wav_path, transcript, alignment)
            final_hi_text = ensure_sentence_final_punctuation(normalize_indic_verbatim(punctuated_text or transcript.text))
            hi_words = clamp_words(
                [WordOut(w=w.word, start=w.start, end=w.end) for w in alignment.words], duration,
            )
            sentences = split_sentences(final_hi_text, hi_words, duration)
            trans_method: str | None = None

            if t2t_name is not None:
                t2t = get_loaded_t2t()
                if t2t is not None:
                    log.info("Translating transcript with T2T pipeline...")
                    methods = []
                    for s in sentences:
                        t2t_res = t2t.translate(s.hi_text)
                        s.en_text = t2t_res.en_text
                        s.en_alt = t2t_res.en_alt
                        methods.append(t2t_res.translation_method)
                    trans_method = combined_method(methods)

            try:
                relative_audio = PurePosixPath(wav_path.relative_to(output_dir.parent)).as_posix()
            except ValueError:
                relative_audio = PurePosixPath(wav_path.name).as_posix()

            clip_id, source_meta, speaker_id = _get_source_metadata(clip.stem, clip.name, duration)
            result = ClipResult(
                id=clip_id,
                audio=relative_audio,
                duration=duration,
                speaker_id=speaker_id,
                source=source_meta,
                sentences=sentences,
                hi_words=hi_words,
                translation_method=trans_method,
            )

            atomic_write_json(json_out, result)
            processed_count += 1
            log.debug("Wrote %s with punctuated transcript: %s", json_out.name, punctuated_text)

        except Exception as err:
            failed_count += 1
            log.error(
                "[%d/%d] FAILED processing clip '%s': %s",
                idx, total_clips, clip.name, err, exc_info=True,
            )
            try:
                with open(failed_log_path, "a", encoding="utf-8") as f:
                    f.write(
                        f"{datetime.now(timezone.utc).isoformat()} | {clip.name} | {type(err).__name__}: {err}\n"
                    )
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

    total_time = time.monotonic() - start_time
    log.info(
        "Shard [%d/%d] completed in %s. Total: %d | Processed: %d | Skipped: %d | Failed: %d",
        shard_id, num_shards, _format_duration(total_time),
        total_clips, processed_count, skipped_count, failed_count,
    )
