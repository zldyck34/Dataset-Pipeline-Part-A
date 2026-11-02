from __future__ import annotations

import logging
from pathlib import Path, PurePosixPath

import torch

from src.aligner.base import AlignerModel
from src.asr.base import ASRModel
from src.preprocessing import get_duration, preprocess
from src.registry import get_aligner, get_asr, get_t2t
from src.schema import ClipResult, SentenceOut, WordOut
from src.t2t.base import T2TModel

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
    t2t_name: str | None = None,
    t2t_params: dict | None = None,
) -> None:
    device = select_device()

    asr_model: ASRModel = get_asr(asr_name, **asr_params)
    asr_model.load(device)

    aligner_model: AlignerModel = get_aligner(aligner_name, **aligner_params)
    aligner_model.load(device)

    t2t_model: T2TModel | None = None
    if t2t_name:
        log.info("Enabling T2T translation stage with model '%s'", t2t_name)
        t2t_model = get_t2t(t2t_name, **(t2t_params or {}))
        t2t_model.load(device)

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

        en_text = None
        en_alt: list[str] = []
        trans_method = "llm"

        if t2t_model is not None:
            log.info("Translating transcript with T2T pipeline...")
            t2t_res = t2t_model.translate(transcript.text)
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
            sentences=[
                SentenceOut(
                    hi_text=transcript.text,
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

        # Validate via Pydantic, then write
        json_out.write_text(
            result.model_dump_json(indent=2),
            encoding="utf-8",
        )
        log.info("Wrote %s", json_out)
