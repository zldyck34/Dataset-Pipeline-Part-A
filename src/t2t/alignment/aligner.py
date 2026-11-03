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

    def align(hi_txt: str, en_txt:str):
        aligner = SentenceAligner(
            model='xlmr',
            token_type='bpe',
            matching_methods='mai',
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )

        src_words = hi_txt.split()
        trgt_words = en_txt.split()

        alignments = aligner.get_word_aligns(src_words, trgt_words)

        mwmf_alignments = alignments["itermax"]

        print(mwmf_alignments)
        for src_idx, tgt_idx in mwmf_alignments:
            print(f"{src_words[src_idx]} -> {trgt_words[tgt_idx]}")

        return " ".join([trgt_words[idx] for _, idx in mwmf_alignments])


# Convenience function matching the notebook API
_default_aligner: CrossLingualWordAligner | None = None


def align(hi_txt: str, en_txt: str) -> str:
    global _default_aligner
    if _default_aligner is None:
        _default_aligner = CrossLingualWordAligner()
    return _default_aligner.align(hi_txt, en_txt)
