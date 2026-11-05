from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import torch

from src.punctuation.base import PunctuationModel
from src.schema import Alignment, Transcript

log = logging.getLogger(__name__)


class CadencePunctuation(PunctuationModel):
    """Neural punctuation restoration using ai4bharat/Cadence via cadence-punctuation."""

    def __init__(
        self,
        model: str = "Cadence",
        model_path: str | None = None,
        gpu_id: int | None = None,
        cpu: bool = False,
        batch_size: int = 8,
        d_type: str = "bfloat16",
        max_length: int = 300,
        attn_implementation: str = "eager",
        sliding_window: bool = True,
        verbose: bool = False,
        **kwargs: Any,
    ) -> None:
        self.model_variant = model
        self.model_path = model_path
        self.gpu_id = gpu_id
        self.cpu = cpu or not torch.cuda.is_available()
        self.batch_size = batch_size
        self.d_type = d_type
        self.max_length = max_length
        self.attn_implementation = attn_implementation
        self.sliding_window = sliding_window
        self.verbose = verbose
        self._cadence_model: Any | None = None

    def load(self, device: str | None = None) -> None:
        """Pre-load Cadence model onto the specified device."""
        if self._cadence_model is not None:
            return

        from cadence import PunctuationModel as RawCadenceModel

        use_cpu = self.cpu or (device == "cpu") or not torch.cuda.is_available()
        gpu_id = self.gpu_id
        if not use_cpu and device and "cuda" in device:
            if ":" in device:
                try:
                    gpu_id = int(device.split(":")[1])
                except Exception:
                    gpu_id = 0
            else:
                gpu_id = 0

        # Auto-detect local weights path if present
        resolved_path = self.model_path
        if not resolved_path:
            candidates = [
                Path(f"models/{self.model_variant}"),
                Path("models/Cadence"),
                Path("models/cadence"),
                Path("models/Cadence-Fast"),
                Path("models/cadence-fast"),
            ]
            for candidate in candidates:
                if candidate.is_dir():
                    resolved_path = str(candidate.resolve())
                    break

        log.info(
            "Loading Cadence punctuation model '%s' (weights: %s, cpu: %s, gpu_id: %s)...",
            self.model_variant,
            resolved_path or "huggingface:ai4bharat/" + self.model_variant,
            use_cpu,
            gpu_id,
        )

        init_kwargs: dict[str, Any] = {
            "model": self.model_variant,
            "model_path": resolved_path,
            "gpu_id": gpu_id,
            "cpu": use_cpu,
            "max_length": self.max_length,
            "attn_implementation": self.attn_implementation,
            "sliding_window": self.sliding_window,
            "verbose": self.verbose,
            "d_type": self.d_type,
        }

        self._cadence_model = RawCadenceModel(**init_kwargs)
        log.info("Cadence punctuation model loaded successfully.")

    def punctuate(
        self,
        wav_path: Path | None = None,
        transcript: Transcript | str | None = None,
        alignment: Alignment | None = None,
        text: str | None = None,
    ) -> str:
        """Punctuate an unpunctuated text or transcript."""
        raw_text = ""
        if text is not None:
            raw_text = text
        elif transcript is not None:
            raw_text = transcript.text if isinstance(transcript, Transcript) else str(transcript)
        elif alignment is not None and alignment.words:
            raw_text = " ".join(w.word for w in alignment.words)

        raw_text = raw_text.strip()
        if not raw_text:
            return ""

        if self._cadence_model is None:
            self.load()

        results = self._cadence_model.punctuate([raw_text], batch_size=1)
        if results and len(results) > 0:
            return results[0]
        return raw_text

    def punctuate_batch(
        self,
        texts: Sequence[str],
        batch_size: int | None = None,
    ) -> list[str]:
        """Punctuate a batch of texts in one forward pass."""
        if not texts:
            return []

        if self._cadence_model is None:
            self.load()

        bs = batch_size or self.batch_size
        return list(self._cadence_model.punctuate(list(texts), batch_size=bs))
