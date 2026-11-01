from __future__ import annotations

import sys
from pathlib import Path

import torch

from bill_cipher.asr.base import ASRModel
from bill_cipher.schema import Transcript


class IndicTranscribeASR(ASRModel):
    """Adapter for bodhan-ai/indic-transcribe-core."""

    def __init__(self, model_id: str = "bodhan-ai/indic-transcribe-core", lang: str = "hi") -> None:
        self._model_id = model_id
        self._lang = lang
        self._model: object | None = None

    def load(self, device: str) -> None:
        local_candidate = Path(self._model_id)
        if local_candidate.is_dir():
            model_dir = str(local_candidate.resolve())
        elif Path("models/indic-transcribe-core").is_dir():
            model_dir = str(Path("models/indic-transcribe-core").resolve())
        else:
            from huggingface_hub import snapshot_download
            model_dir = snapshot_download(self._model_id)

        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)

        from indic_transcribe import IndicTranscribe  # type: ignore[import-untyped]

        self._model = IndicTranscribe.from_pretrained(model_dir, device=device)
        self._device = device

    def transcribe(self, wav_path: Path) -> Transcript:
        if self._model is None:
            raise RuntimeError("Model not loaded — call load() first")

        with torch.inference_mode():
            text = self._model(str(wav_path), lang=self._lang)

        return Transcript(text=text.strip())
