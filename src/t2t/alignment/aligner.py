from __future__ import annotations

import logging
from typing import Optional

import torch
from simalign import SentenceAligner

log = logging.getLogger(__name__)


class CrossLingualWordAligner:
    """Aligns Hindi and English words and reorders English words to match Hindi word order."""

    def __init__(
        self,
        model: str = "xlmr",
        token_type: str = "bpe",
        matching_methods: str = "mai",
        device: Optional[str] = None,
    ) -> None:
        self.model = model
        self.token_type = token_type
        self.matching_methods = matching_methods
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._aligner: SentenceAligner | None = None

    def load(self, device: Optional[str] = None) -> None:
        if device:
            self.device = device
        if self._aligner is None:
            log.info("Loading SimAlign (%s) on %s...", self.model, self.device)
            self._aligner = SentenceAligner(
                model=self.model,
                token_type=self.token_type,
                matching_methods=self.matching_methods,
                device=self.device,
            )

    def align(self, hi_txt: str, en_txt: str) -> str:
        """Produce reordered English words matching the Hindi source order."""
        if not hi_txt or not en_txt:
            return en_txt

        if self._aligner is None:
            self.load()

        src_words = hi_txt.split()
        tgt_words = en_txt.split()

        if not src_words or not tgt_words:
            return en_txt

        try:
            assert self._aligner is not None
            alignments = self._aligner.get_word_aligns(src_words, tgt_words)
            mwmf_alignments = alignments.get("itermax", [])

            if not mwmf_alignments:
                return en_txt

            reordered = [tgt_words[tgt_idx] for _, tgt_idx in mwmf_alignments if tgt_idx < len(tgt_words)]
            return " ".join(reordered) if reordered else en_txt
        except Exception as e:
            log.warning("Word alignment failed (%s), returning original English text", e)
            return en_txt


# Convenience function matching the notebook API
_default_aligner: CrossLingualWordAligner | None = None


def align(hi_txt: str, en_txt: str) -> str:
    global _default_aligner
    if _default_aligner is None:
        _default_aligner = CrossLingualWordAligner()
    return _default_aligner.align(hi_txt, en_txt)
