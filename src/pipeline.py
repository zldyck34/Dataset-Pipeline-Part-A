from __future__ import annotations

import gc
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import torch

from src.normalizer import ensure_sentence_final_punctuation, normalize_indic_verbatim
from src.preprocessing import get_duration, preprocess
from src.punctuation.base import PunctuationModel
from src.registry import get_aligner, get_asr, get_punctuation, get_t2t
from src.schema import Alignment, ClipResult, SentenceOut, SourceMetadata, Transcript, WordSpan, WordOut
from src.t2t.base import T2TModel
from src.t2t.schema import TRANSLATION_METHOD, TRANSLATION_METHOD_NMT_ONLY

log = logging.getLogger(__name__)

SENTENCE_FINAL_PUNCT = ("।", "?", "!", ".", "॥")

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".m4a", ".mp4", ".mpeg", ".mpg",
    ".ogg", ".opus", ".aac", ".webm", ".mov", ".mkv", ".avi",
}

# Clips translated together in staged Phase 3. Bigger chunks keep the GPU and
# LLM workers busier; smaller ones write results to disk more often.
PHASE3_CHUNK_CLIPS = 64

_DATASET_MANIFEST_CACHE: dict[str, dict] | None = None


def _load_manifest_cache() -> dict[str, dict]:
    global _DATASET_MANIFEST_CACHE
    if _DATASET_MANIFEST_CACHE is not None:
        return _DATASET_MANIFEST_CACHE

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


def clamp_words(words: list[WordOut], duration: float) -> list[WordOut]:
    """Keep word times inside the clip (2-decimal rounding can overshoot by a few ms)."""
    out = []
    for w in words:
        start = min(max(0.0, w.start), duration)
        out.append(WordOut(w=w.w, start=start, end=min(max(start, w.end), duration)))
    return out


def one_sentence(text: str, words: list[WordOut], duration: float) -> list[SentenceOut]:
    """The whole clip as one sentence, spanning its first to last word."""
    return [SentenceOut(
        hi_text=text,
        hi_start=words[0].start if words else 0.0,
        hi_end=words[-1].end if words else round(duration, 2),
    )]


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


def _free_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass
class _Job:
    """The clips this worker handles, and where their results go."""

    clips: list[Path]
    output_dir: Path
    device: str
    shard: str  # "2/4" style label for log lines
    failed_log: Path

    @classmethod
    def create(cls, input_dir: Path, output_dir: Path, device: str, shard_id: int, num_shards: int) -> "_Job":
        output_dir.mkdir(parents=True, exist_ok=True)
        all_clips = find_clips(input_dir)
        if not all_clips:
            raise FileNotFoundError(f"No audio files found in {input_dir}")
        log_name = f"failed_clips_shard_{shard_id}.log" if num_shards > 1 else "failed_clips.log"
        return cls(
            clips=all_clips[shard_id::num_shards],
            output_dir=output_dir,
            device=device,
            shard=f"{shard_id}/{num_shards}",
            failed_log=output_dir / log_name,
        )

    def record_path(self, clip: Path) -> Path:
        return self.output_dir / f"{clip.stem}.json"

    def log_phase_failure(self, phase: int, path: Path, error: Exception) -> None:
        log.error("[Phase %d] Failed on %s: %s", phase, path.name, error)
        with open(self.failed_log, "a", encoding="utf-8") as f:
            f.write(f"[{_utc_now()}] Phase{phase} failed on {path}: {type(error).__name__}: {error}\n")

    def log_phase_progress(self, phase: int, done: int, total: int) -> None:
        log.info("[Phase %d] Progress: %d/%d (%.1f%%)", phase, done, total, (done / total) * 100)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _check_shard(shard_id: int, num_shards: int) -> None:
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id {shard_id} is out of bounds for num_shards={num_shards}")


def _read_record(path: Path) -> ClipResult:
    return ClipResult.model_validate_json(path.read_text(encoding="utf-8"))


def _needs_punctuation(record: ClipResult) -> bool:
    return any(not s.hi_text.strip().endswith(SENTENCE_FINAL_PUNCT) for s in record.sentences)


def _final_text(text: str) -> str:
    return ensure_sentence_final_punctuation(normalize_indic_verbatim(text))


# Steps on one clip, shared by both ways of running the pipeline


def _new_record(clip: Path, wav_path: Path, output_dir: Path, duration: float,
                sentences: list[SentenceOut], hi_words: list[WordOut], **extra: Any) -> ClipResult:
    try:
        audio = PurePosixPath(wav_path.relative_to(output_dir.parent)).as_posix()
    except ValueError:
        audio = PurePosixPath(wav_path.name).as_posix()
    clip_id, source, speaker_id = _get_source_metadata(clip.stem, clip.name, duration)
    return ClipResult(id=clip_id, audio=audio, duration=duration, speaker_id=speaker_id, source=source,
                      sentences=sentences, hi_words=hi_words, **extra)


def _timed_words(alignment: Alignment, duration: float) -> list[WordOut]:
    return clamp_words([WordOut(w=w.word, start=w.start, end=w.end) for w in alignment.words], duration)


def _punctuate_record(record: ClipResult, model: PunctuationModel) -> None:
    """Replace the record's text with a punctuated version of its raw transcript."""
    alignment = Alignment(
        start=record.sentences[0].hi_start,
        end=record.sentences[0].hi_end,
        words=[WordSpan(word=w.w, start=w.start, end=w.end) for w in record.hi_words],
    )
    text = model.punctuate(None, Transcript(text=_raw_text(record)), alignment)
    record.sentences = one_sentence(_final_text(text), record.hi_words, record.duration)


def _apply_translations(sentences: list[SentenceOut], translations: list) -> str:
    """Fill in the English; return the method to record for the whole clip."""
    for sentence, translation in zip(sentences, translations):
        sentence.en_text = translation.en_text
        sentence.en_alt = translation.en_alt
    return combined_method([t.translation_method for t in translations])


def _translate_sentences(sentences: list[SentenceOut], model: T2TModel) -> str:
    return _apply_translations(sentences, [model.translate(s.hi_text) for s in sentences])


# Staged run: one model on the GPU at a time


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
    """Run each phase over all clips before loading the next phase's model.

    This keeps GPU memory at or below 5.1 GB, so it fits on an 8 GB card. Results are saved to
    disk after every phase, so an interrupted run continues where it stopped.
    """
    _check_shard(shard_id, num_shards)
    job = _Job.create(input_dir, output_dir, select_device(), shard_id, num_shards)
    log.info("[Shard %s] Starting staged pipeline across %d assigned clips", job.shard, len(job.clips))

    phase1 = _transcribe_clips(
        job, lambda: get_asr(asr_name, **asr_params), lambda: get_aligner(aligner_name, **aligner_params), overwrite,
    )
    phase2 = _punctuate_clips(job, lambda: get_punctuation(punct_name, **(punct_params or {})), overwrite)
    phase3 = 0.0
    if t2t_name:
        phase3 = _translate_clips(job, lambda: get_t2t(t2t_name, **(t2t_params or {})), overwrite)

    total = phase1 + phase2 + phase3
    log.info(
        "[Shard %s] All stages completed successfully (P1: %.2fs, P2: %.2fs, P3: %.2fs, Total: %.2fs).",
        job.shard, phase1, phase2, phase3, total,
    )
    return {
        "phase1_sec": round(phase1, 3),
        "phase2_sec": round(phase2, 3),
        "phase3_sec": round(phase3, 3),
        "total_sec": round(total, 3),
    }


def _transcribe_clips(job: _Job, make_asr: Callable, make_aligner: Callable, overwrite: bool) -> float:
    """Phase 1: speech to text, with a time for every word. Returns the seconds taken."""
    log.info("[Shard %s] === PHASE 1/3: Audio Preprocessing + ASR + Alignment ===", job.shard)
    todo = [clip for clip in job.clips if overwrite or not _has_transcript(job.record_path(clip))]
    if not todo:
        log.info("[Shard %s] Phase 1 already up to date.", job.shard)
        return 0.0

    started = time.perf_counter()
    log.info("[Shard %s] Phase 1: Transcribing %d of %d clips", job.shard, len(todo), len(job.clips))
    asr = make_asr()
    asr.load(job.device)
    aligner = make_aligner()
    aligner.load(job.device)

    for n, clip in enumerate(todo, 1):
        if n % 15 == 0:
            _free_gpu_memory()
        try:
            wav_path = preprocess(clip, job.output_dir / "preprocessed" / f"{clip.stem}.wav")
            duration = get_duration(wav_path)
            transcript = asr.transcribe(wav_path)
            alignment = aligner.align(wav_path, transcript)
            hi_words = _timed_words(alignment, duration)
            sentence = SentenceOut(
                hi_start=hi_words[0].start if hi_words else alignment.start,
                hi_end=hi_words[-1].end if hi_words else min(alignment.end, duration),
                hi_text=transcript.text,
            )
            record = _new_record(clip, wav_path, job.output_dir, duration, [sentence], hi_words)
            atomic_write_json(job.record_path(clip), record)
            if n % 25 == 0 or n == len(todo):
                job.log_phase_progress(1, n, len(todo))
        except Exception as e:
            job.log_phase_failure(1, clip, e)

    del asr, aligner
    _free_gpu_memory()
    seconds = time.perf_counter() - started
    log.info("[Shard %s] Phase 1 finished in %.2fs. ASR/Aligner memory freed.", job.shard, seconds)
    return seconds


def _has_transcript(record_path: Path) -> bool:
    try:
        record = _read_record(record_path)
    except Exception:  # missing, or half-written by a crash
        return False
    return bool(record.sentences and record.sentences[0].hi_text)


def _records_to_update(job: _Job, phase: int, needs_update: Callable[[ClipResult], bool]) -> list[tuple[Path, ClipResult]]:
    todo = []
    for path in map(job.record_path, job.clips):
        if not path.exists():
            continue
        try:
            record = _read_record(path)
            if needs_update(record):
                todo.append((path, record))
        except Exception as e:
            log.warning("Could not read %s for Phase %d: %s", path.name, phase, e)
    return todo


def _punctuate_clips(job: _Job, make_model: Callable, overwrite: bool) -> float:
    """Phase 2: add punctuation to the transcripts. Returns the seconds taken."""
    log.info("[Shard %s] === PHASE 2/3: Cadence Neural Punctuation ===", job.shard)
    todo = _records_to_update(job, 2, lambda record: _needs_punctuation(record) or overwrite)
    if not todo:
        log.info("[Shard %s] Phase 2 already up to date.", job.shard)
        return 0.0

    started = time.perf_counter()
    log.info("[Shard %s] Phase 2: Punctuating %d clips with Cadence", job.shard, len(todo))
    model = make_model()
    model.load(job.device)

    for n, (path, record) in enumerate(todo, 1):
        if n % 20 == 0:
            _free_gpu_memory()
        try:
            if record.sentences:
                _punctuate_record(record, model)
                atomic_write_json(path, record)
            if n % 50 == 0 or n == len(todo):
                job.log_phase_progress(2, n, len(todo))
        except Exception as e:
            job.log_phase_failure(2, path, e)

    del model
    _free_gpu_memory()
    seconds = time.perf_counter() - started
    log.info("[Shard %s] Phase 2 finished in %.2fs. Cadence memory freed.", job.shard, seconds)
    return seconds


def _translate_clips(job: _Job, make_model: Callable, overwrite: bool) -> float:
    """Phase 3: translate to English. Returns the seconds taken."""
    log.info("[Shard %s] === PHASE 3/3: T2T Machine Translation ===", job.shard)
    todo = _records_to_update(job, 3, lambda record: needs_translation(record) or (
        overwrite and any(s.hi_text.strip() for s in record.sentences)
    ))
    if not todo:
        log.info("[Shard %s] Phase 3 already up to date.", job.shard)
        return 0.0

    started = time.perf_counter()
    log.info("[Shard %s] Phase 3: Translating %d clips with IndicTrans2", job.shard, len(todo))
    model = make_model()
    model.load(job.device)

    for first in range(0, len(todo), PHASE3_CHUNK_CLIPS):
        chunk = todo[first:first + PHASE3_CHUNK_CLIPS]
        _translate_chunk(job, chunk, model)
        job.log_phase_progress(3, first + len(chunk), len(todo))
        _free_gpu_memory()

    del model
    _free_gpu_memory()
    seconds = time.perf_counter() - started
    log.info("[Shard %s] Phase 3 finished in %.2fs. T2T memory freed.", job.shard, seconds)
    return seconds


def _translate_chunk(job: _Job, chunk: list[tuple[Path, ClipResult]], model: T2TModel) -> None:
    """Translate several clips in one batch; if the batch fails, retry them one at a time."""
    texts = [s.hi_text for _, record in chunk for s in record.sentences]
    try:
        if isinstance(model, T2TModel):
            translations = iter(model.translate_many(texts))
        else:
            translations = iter([model.translate(t) for t in texts])
    except Exception as e:
        log.warning("[Phase 3] Batch of %d clips failed (%s); retrying one clip at a time", len(chunk), e)
        translations = None

    for path, record in chunk:
        try:
            if translations is None:
                method = _translate_sentences(record.sentences, model)
            else:
                method = _apply_translations(record.sentences, [next(translations) for _ in record.sentences])
            record.translation_method = method
            atomic_write_json(path, record)
        except Exception as e:
            job.log_phase_failure(3, path, e)


# Normal run: every model stays loaded, and each clip is finished before the next


class _LazyModel:
    """Loads a model the first time it is needed, so a run with nothing to do loads nothing."""

    def __init__(self, make: Callable, device: str) -> None:
        self._make = make
        self._device = device
        self._model: Any = None

    def get(self) -> Any:
        if self._model is None:
            self._model = self._make()
            self._model.load(self._device)
        return self._model


@dataclass
class _Models:
    asr: _LazyModel
    aligner: _LazyModel
    punctuation: PunctuationModel  # loads itself on first use
    translator: _LazyModel | None


class _Progress:
    """Counts finished clips and logs the speed now and then."""

    def __init__(self, shard: str, total: int) -> None:
        self.shard = shard
        self.total = total
        self.processed = self.skipped = self.failed = 0
        self.started = self.last_logged = time.monotonic()

    def maybe_log(self, n: int) -> None:
        now = time.monotonic()
        if now - self.last_logged < 30.0 and n % 25 != 0:
            return
        elapsed = now - self.started
        rate = (self.processed + self.skipped) / elapsed if elapsed > 0 else 0.0
        eta = (self.total - n) / rate if rate > 0 else 0.0
        log.info(
            "[Shard %s] Progress: %d/%d (%.1f%%) | Rate: %.2f clips/s | Elapsed: %s | ETA: %s | Skipped: %d | Failed: %d",
            self.shard, n, self.total, n / self.total * 100, rate,
            _format_duration(elapsed), _format_duration(eta), self.skipped, self.failed,
        )
        self.last_logged = now

    def log_summary(self) -> None:
        log.info(
            "Shard [%s] completed in %s. Total: %d | Processed: %d | Skipped: %d | Failed: %d",
            self.shard, _format_duration(time.monotonic() - self.started),
            self.total, self.processed, self.skipped, self.failed,
        )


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
    """Turn every audio file in input_dir into a JSON record in output_dir.

    Clips that already have a complete record are skipped, and incomplete ones only get the
    missing steps. staged=True needs less GPU memory; see run_staged.
    """
    if staged:
        return run_staged(
            input_dir, output_dir, asr_name, asr_params, aligner_name, aligner_params,
            punct_name=punct_name, punct_params=punct_params, t2t_name=t2t_name, t2t_params=t2t_params,
            overwrite=overwrite, shard_id=shard_id, num_shards=num_shards,
        )

    _check_shard(shard_id, num_shards)
    device = select_device()
    models = _Models(
        asr=_LazyModel(lambda: get_asr(asr_name, **asr_params), device),
        aligner=_LazyModel(lambda: get_aligner(aligner_name, **aligner_params), device),
        punctuation=get_punctuation(punct_name, **(punct_params or {})),
        translator=_LazyModel(lambda: get_t2t(t2t_name, **(t2t_params or {})), device) if t2t_name else None,
    )
    job = _Job.create(input_dir, output_dir, device, shard_id, num_shards)
    progress = _Progress(job.shard, len(job.clips))
    log.info("Shard [%s]: processing %d audio clips", job.shard, len(job.clips))

    for n, clip in enumerate(job.clips, 1):
        if n % 15 == 0:
            _free_gpu_memory()
        progress.maybe_log(n)
        label = f"[{n}/{len(job.clips)}]"
        try:
            record = _load_existing(job.record_path(clip))
            if record is None or overwrite:
                log.info("%s Processing %s", label, clip.name)
                atomic_write_json(job.record_path(clip), _process_clip(clip, job, models))
                progress.processed += 1
            elif _complete_record(record, models, f"{label} {clip.name}"):
                atomic_write_json(job.record_path(clip), record)
                progress.processed += 1
            else:
                progress.skipped += 1
                if n == 1 or n % 500 == 0 or n == len(job.clips):
                    log.info("%s Skipping %s (output exists and up-to-date)", label, clip.name)
        except Exception as e:
            progress.failed += 1
            log.error("%s FAILED processing clip '%s': %s", label, clip.name, e, exc_info=True)
            try:
                with open(job.failed_log, "a", encoding="utf-8") as f:
                    f.write(f"{_utc_now()} | {clip.name} | {type(e).__name__}: {e}\n")
            except Exception:
                pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    progress.log_summary()
    return None


def _load_existing(path: Path) -> ClipResult | None:
    if not path.exists():
        return None
    try:
        return _read_record(path)
    except Exception as e:
        log.warning("Could not parse existing %s: %s", path.name, e)
        return None


def _process_clip(clip: Path, job: _Job, models: _Models) -> ClipResult:
    """Every step for a clip that has no record yet."""
    wav_path = preprocess(clip, job.output_dir / "preprocessed" / f"{clip.stem}.wav")
    duration = get_duration(wav_path)
    asr, aligner = models.asr.get(), models.aligner.get()
    transcript = asr.transcribe(wav_path)
    alignment = aligner.align(wav_path, transcript)
    text = models.punctuation.punctuate(wav_path, transcript, alignment) or transcript.text

    hi_words = _timed_words(alignment, duration)
    sentences = one_sentence(_final_text(text), hi_words, duration)
    method = _translate_sentences(sentences, models.translator.get()) if models.translator else None
    return _new_record(clip, wav_path, job.output_dir, duration, sentences, hi_words, translation_method=method)


def _complete_record(record: ClipResult, models: _Models, label: str) -> bool:
    """Add missing punctuation or translation. False if the record was already complete."""
    needs_punctuation = _needs_punctuation(record)
    needs_english = models.translator is not None and (needs_punctuation or needs_translation(record))
    if needs_punctuation:
        log.info("%s: adding punctuation to the existing record", label)
        _punctuate_record(record, models.punctuation)
    if needs_english:
        log.info("%s: translating the existing record", label)
        record.translation_method = _translate_sentences(record.sentences, models.translator.get())
    return needs_punctuation or needs_english
