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
from src.preprocessing import get_duration, preprocess
from src.punctuation.base import PunctuationModel
from src.registry import get_aligner, get_asr, get_punctuation, get_t2t
from src.schema import Alignment, ClipResult, SentenceOut, Transcript, WordSpan, WordOut
from src.t2t.base import T2TModel

log = logging.getLogger(__name__)

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".m4a", ".mp4", ".mpeg", ".mpg",
    ".ogg", ".opus", ".aac", ".webm", ".mov", ".mkv", ".avi",
}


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
) -> None:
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
    if t2t_name:
        log.info("Enabling T2T translation stage with model '%s'", t2t_name)
        t2t_model = get_t2t(t2t_name, **(t2t_params or {}))
        t2t_model.load(device)

    punct_params = punct_params or {}
    punct_model: PunctuationModel = get_punctuation(punct_name, **punct_params)

    output_dir.mkdir(parents=True, exist_ok=True)
    preproc_dir = output_dir / "preprocessed"

    all_clips = sorted(
        p for p in input_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS
    )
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
                needs_punct = (
                    existing_result.hi_punctuated is None
                    or any(s.hi_punctuated is None for s in existing_result.sentences)
                )
                already_translated = (
                    bool(existing_result.sentences)
                    and all(s.en_text is not None for s in existing_result.sentences)
                    and bool(existing_result.translation_method)
                )
                needs_t2t = (t2t_model is not None and not already_translated)

                if not needs_punct and not needs_t2t:
                    skipped_count += 1
                    if idx == 1 or idx % 500 == 0 or idx == total_clips:
                        log.info("[%d/%d] Skipping %s (output exists and up-to-date)", idx, total_clips, clip.name)
                    continue

                updated = False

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
                        transcript = Transcript(text=existing_result.sentences[0].hi_text)
                        punctuated_text = punct_model.punctuate(None, transcript, alignment)

                        existing_result.hi_punctuated = punctuated_text
                        for s in existing_result.sentences:
                            s.hi_punctuated = punctuated_text
                        updated = True

                if existing_result is not None and needs_t2t:
                    log.info("[%d/%d] Enriching existing transcript with T2T for %s", idx, total_clips, clip.name)
                    trans_method = "llm"
                    for s in existing_result.sentences:
                        source_text = s.hi_punctuated or s.hi_text
                        t2t_res = t2t_model.translate(source_text)
                        s.en_text = t2t_res.en_text
                        s.en_alt = t2t_res.en_alt
                        trans_method = t2t_res.translation_method
                    existing_result.translation_method = trans_method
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

            en_text = None
            en_alt: list[str] = []
            trans_method = "llm"

            if t2t_model is not None:
                log.info("Translating transcript with T2T pipeline...")
                text_to_translate = punctuated_text or transcript.text
                t2t_res = t2t_model.translate(text_to_translate)
                en_text = t2t_res.en_text
                en_alt = t2t_res.en_alt
                trans_method = t2t_res.translation_method

            try:
                relative_audio = PurePosixPath(wav_path.relative_to(output_dir.parent)).as_posix()
            except ValueError:
                relative_audio = PurePosixPath(wav_path.name).as_posix()

            result = ClipResult(
                audio=relative_audio,
                duration=duration,
                hi_punctuated=punctuated_text,
                sentences=[
                    SentenceOut(
                        hi_text=transcript.text,
                        hi_punctuated=punctuated_text,
                        hi_start=alignment.start,
                        hi_end=alignment.end,
                        en_text=en_text,
                        en_alt=en_alt,
                    )
                ],
                hi_words=[
                    WordOut(w=w.word, start=w.start, end=w.end)
                    for w in alignment.words
                ],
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
