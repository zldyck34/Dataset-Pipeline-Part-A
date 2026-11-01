from __future__ import annotations

import logging
from pathlib import Path, PurePosixPath

import torch

from src.aligner.base import AlignerModel
from src.asr.base import ASRModel
from src.preprocessing import get_duration, preprocess
from src.registry import get_aligner, get_asr
from src.schema import ClipResult, SentenceOut, WordOut

log = logging.getLogger(__name__)

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".m4a", ".mp4", ".mpeg", ".mpg",
    ".ogg", ".opus", ".aac", ".webm", ".mov", ".mkv", ".avi",
}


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
) -> None:
    device = select_device()

    asr_model: ASRModel = get_asr(asr_name, **asr_params)
    asr_model.load(device)

    aligner_model: AlignerModel = get_aligner(aligner_name, **aligner_params)
    aligner_model.load(device)

    output_dir.mkdir(parents=True, exist_ok=True)
    preproc_dir = output_dir / "preprocessed"

    clips = sorted(
        p for p in input_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not clips:
        raise FileNotFoundError(f"No audio files found in {input_dir}")

    for clip in clips:
        json_out = output_dir / f"{clip.stem}.json"
        if json_out.exists():
            log.info("Skipping %s (output exists)", clip.name)
            continue

        log.info("Processing %s", clip.name)
        wav_path = preprocess(clip, preproc_dir / f"{clip.stem}.wav")
        duration = get_duration(wav_path)

        transcript = asr_model.transcribe(wav_path)
        alignment = aligner_model.align(wav_path, transcript)

        try:
            relative_audio = PurePosixPath(wav_path.relative_to(output_dir.parent)).as_posix()
        except ValueError:
            relative_audio = PurePosixPath(wav_path.name).as_posix()

        result = ClipResult(
            audio=relative_audio,
            duration=duration,
            sentences=[
                SentenceOut(
                    hi_text=transcript.text,
                    hi_start=alignment.start,
                    hi_end=alignment.end,
                )
            ],
            hi_words=[
                WordOut(w=w.word, start=w.start, end=w.end)
                for w in alignment.words
            ],
        )

        # Validate via Pydantic, then write
        json_out.write_text(
            result.model_dump_json(indent=2),
            encoding="utf-8",
        )
        log.info("Wrote %s", json_out)
