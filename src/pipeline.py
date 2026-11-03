from __future__ import annotations

import logging
from pathlib import Path, PurePosixPath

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
    punct_name: str = "prosody_punct",
    punct_params: dict | None = None,
    t2t_name: str | None = None,
    t2t_params: dict | None = None,
    overwrite: bool = False,
) -> None:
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

    clips = sorted(
        p for p in input_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not clips:
        raise FileNotFoundError(f"No audio files found in {input_dir}")

    total_clips = len(clips)
    for idx, clip in enumerate(clips, 1):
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
                log.info("[%d/%d] Skipping %s (output exists and up-to-date)", idx, total_clips, clip.name)
                continue

            wav_path = preprocess(clip, preproc_dir / f"{clip.stem}.wav")
            updated = False

            if needs_punct:
                log.info("[%d/%d] Adding punctuation to existing %s", idx, total_clips, clip.name)
                if existing_result.sentences and existing_result.hi_words:
                    words = [WordSpan(word=w.w, start=w.start, end=w.end) for w in existing_result.hi_words]
                    alignment = Alignment(
                        start=existing_result.sentences[0].hi_start,
                        end=existing_result.sentences[0].hi_end,
                        words=words,
                    )
                    transcript = Transcript(text=existing_result.sentences[0].hi_text)
                    punctuated_text = punct_model.punctuate(wav_path, transcript, alignment)
                    existing_result.hi_punctuated = punctuated_text
                    for s in existing_result.sentences:
                        s.hi_punctuated = punctuated_text
                    updated = True
                else:
                    existing_result = None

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
                json_out.write_text(
                    existing_result.model_dump_json(indent=2),
                    encoding="utf-8",
                )
                log.info("[%d/%d] Updated %s with punctuation/translation metadata", idx, total_clips, json_out.name)
                continue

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
            text_to_translate = punctuated_text if punctuated_text else transcript.text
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

        json_out.write_text(
            result.model_dump_json(indent=2),
            encoding="utf-8",
        )
        log.info("Wrote %s with punctuated transcript: %s", json_out, punctuated_text)
