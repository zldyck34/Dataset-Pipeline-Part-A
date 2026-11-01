from __future__ import annotations

import sys
from pathlib import Path

import torch

from bill_cipher.asr.base import ASRModel
from bill_cipher.preprocessing import load_audio
from bill_cipher.schema import SentenceSpan, Transcript

_MODEL_SR = 16_000


class IndicTranscribeASR(ASRModel):
    """Adapter for bodhan-ai/indic-transcribe-core."""

    def __init__(self, model_id: str = "bodhan-ai/indic-transcribe-core", lang: str = "hi") -> None:
        self._model_id = model_id
        self._lang = lang
        self._model: object | None = None

    def load(self, device: str) -> None:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(self._model_id)
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)

        from indic_transcribe import IndicTranscribe  # type: ignore[import-untyped]

        self._model = IndicTranscribe.from_pretrained(model_dir)
        self._device = device

    def transcribe(self, wav_path: Path) -> Transcript:
        if self._model is None:
            raise RuntimeError("Model not loaded — call load() first")

        with torch.inference_mode():
            text = self._model(str(wav_path), lang=self._lang)

        text = text.strip()
        sentences = _split_sentences(text)
        return Transcript(text=text, sentences=sentences)


def _split_sentences(text: str) -> list[SentenceSpan]:
    """Split Hindi text on sentence-ending punctuation."""
    parts: list[SentenceSpan] = []
    current: list[str] = []
    for ch in text:
        current.append(ch)
        if ch in ("।", "?", "!", ".", "।"):
            sentence = "".join(current).strip()
            if sentence:
                parts.append(SentenceSpan(text=sentence))
            current = []
    remainder = "".join(current).strip()
    if remainder:
        parts.append(SentenceSpan(text=remainder))
    return parts if parts else [SentenceSpan(text=text)]
