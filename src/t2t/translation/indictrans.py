from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.t2t.translation.processor import IndicProcessor

log = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "ai4bharat/indictrans2-indic-en-1B"
SRC_LANG = "hin_Deva"
TGT_LANG = "eng_Latn"


def split_sentences(text: str) -> list[str]:
    """Split after '।', '|', '?', '!' and keep the delimiter attached to its sentence."""
    parts = re.split(r"(?<=[।|?!])\s*", text.strip())
    return [p.strip() for p in parts if p.strip()]


class IndicTranslator:
    """Translates Hindi text to English using IndicTrans2."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        src_lang: str = SRC_LANG,
        tgt_lang: str = TGT_LANG,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = None
        self._model = None
        self._processor: IndicProcessor | None = None

    def load(self, device: str | None = None) -> None:
        if device:
            self.device = device
        if self._model is not None:
            return

        log.info("Loading IndicTrans2 (%s) on %s...", self.model_name, self.device)
        hf_token = os.getenv("HF_TOKEN")

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True, token=hf_token
        )
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            torch_dtype=dtype,
            token=hf_token,
        ).to(self.device)
        self._model.eval()

        self._processor = IndicProcessor(inference=True)
        log.info("IndicTrans2 loaded successfully.")

    def translate(self, hi_text: str) -> str:
        """Translate Hindi text to natural English using IndicTrans2."""
        if not hi_text or not hi_text.strip():
            return ""

        if self._model is None or self._tokenizer is None or self._processor is None:
            self.load()

        sentences = split_sentences(hi_text)
        if not sentences:
            return ""

        batch = self._processor.preprocess_batch(
            sentences, src_lang=self.src_lang, tgt_lang=self.tgt_lang
        )

        inputs = self._tokenizer(
            batch,
            truncation=True,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True,
        ).to(self.device)

        with torch.no_grad():
            generated_tokens = self._model.generate(
                **inputs,
                use_cache=True,
                min_length=0,
                max_length=256,
                num_beams=5,
                num_return_sequences=1,
            )

        if inputs["input_ids"].shape[1] >= 256 or generated_tokens.shape[1] >= 256:
            log.warning("Possible truncation in: %s...", hi_text[:60])

        decoded = self._tokenizer.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        translations = self._processor.postprocess_batch(decoded, lang=self.tgt_lang)
        return " ".join(translations).strip()
