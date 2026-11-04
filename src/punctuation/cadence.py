from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from src.punctuation.base import PunctuationModel
from src.schema import Alignment, Transcript

log = logging.getLogger(__name__)


class CadencePunctuation(PunctuationModel):
    """Punctuation restoration model powered by AI4Bharat's Cadence.

    Cadence (Gemma-3-1B bidirectional encoder) or Cadence-Fast (270M)
    restores punctuation and sentence boundaries across 22 Indic languages including Hindi.
    """

    def __init__(
        self,
        model_name: str = "ai4bharat/Cadence",
        device: Optional[str] = None,
        batch_size: int = 1,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._pipe = None
        self._load_attempted = False

    def _ensure_loaded(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True

        # Attempt 1: dedicated cadence package if installed
        try:
            from cadence import PunctuationModel as CadenceModel

            log.info("Loading Cadence model via 'cadence' package: %s", self.model_name)
            self._model = CadenceModel(
                model=self.model_name.split("/")[-1],
                model_path=self.model_name,
            )
            return
        except ImportError:
            log.debug("cadence package not installed; trying transformers pipeline")
        except Exception as e:
            log.warning("cadence package failed to load (%s); trying transformers", e)

        # Attempt 2: transformers pipeline
        try:
            import torch
            from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

            device_id = 0 if (torch.cuda.is_available() and self.device != "cpu") else -1
            log.info("Loading Cadence via transformers: %s (device=%d)", self.model_name, device_id)
            tok = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True, use_fast=False)
            mdl = AutoModelForTokenClassification.from_pretrained(self.model_name, trust_remote_code=True)
            if device_id == 0:
                mdl = mdl.to("cuda")
            self._pipe = pipeline(
                "token-classification",
                model=mdl,
                tokenizer=tok,
                aggregation_strategy="simple",
                device=device_id,
            )
        except Exception as exc:
            log.warning("Could not load Cadence model %s: %s", self.model_name, exc)
            self._pipe = None

    def punctuate(
        self,
        wav_path: Path | None,
        transcript: Transcript,
        alignment: Alignment,
    ) -> str:
        text = transcript.text.strip()
        if not text:
            return text

        self._ensure_loaded()

        if self._model is not None:
            try:
                clean_text = re.sub(r"[।,\.?!\-;:]", " ", text).strip()
                results = self._model.punctuate([clean_text], batch_size=self.batch_size)
                return results[0] if results else text
            except Exception as e:
                log.warning("Cadence inference error: %s", e)
                return text

        if self._pipe is not None:
            try:
                clean_text = re.sub(r"[।,\.?!\-;:]", " ", text).strip()
                raw_pred = self._pipe(clean_text)
                mark_map = {
                    "PERIOD": "।",
                    "FULLSTOP": "।",
                    "COMMA": ",",
                    "QUESTION": "?",
                    "EXCLAMATION": "!",
                }
                parts = []
                for item in raw_pred:
                    w = item.get("word", "").replace("▁", " ").replace("Ġ", " ").strip()
                    if w:
                        parts.append(w)
                        label = item.get("entity_group", "").upper()
                        mark = mark_map.get(label, "")
                        if mark:
                            parts.append(mark)
                out = " ".join(parts)
                out = re.sub(r"\s+([।,\.?!])", r"\1", out)
                return out.strip()
            except Exception as e:
                log.warning("Cadence pipeline inference error: %s", e)
                return text

        return text
