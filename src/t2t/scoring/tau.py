from __future__ import annotations

import logging
import string
from typing import Optional

from scipy.stats import kendalltau
from simalign import SentenceAligner

log = logging.getLogger(__name__)

_PUNCT = string.punctuation + "।॥“”‘’…"


def tokenize(text: str) -> list[str]:
    """Strip punctuation and whitespace tokens."""
    toks = [t.strip(_PUNCT) for t in text.split()]
    return [t for t in toks if t]


class TauScorer:
    """Evaluates word-order monotonicity (Kendall's Tau) between Hindi and English."""

    def __init__(
        self,
        model: str = "bert",
        token_type: str = "bpe",
        matching_methods: str = "i",
        device: Optional[str] = None,
    ) -> None:
        self.model = model
        self.token_type = token_type
        self.matching_methods = matching_methods
        self.device = device
        self._aligner: SentenceAligner | None = None

    def load(self, device: Optional[str] = None) -> None:
        if device:
            self.device = device
        if self._aligner is None:
            log.info("Loading TauScorer SimAlign (%s)...", self.model)
            self._aligner = SentenceAligner(
                model=self.model,
                token_type=self.token_type,
                matching_methods=self.matching_methods,
                device=self.device,
            )

    def score(self, hindi_text: str, english_text: str) -> float:
        """Compute Kendall's Tau score measuring translation monotonicity."""
        src, tgt = tokenize(hindi_text), tokenize(english_text.lower())
        if len(src) < 2 or len(tgt) < 2:
            return 0.0

        if self._aligner is None:
            self.load()

        try:
            assert self._aligner is not None
            links = self._aligner.get_word_aligns(src, tgt).get("itermax", [])
            if len(links) < 2:
                return 0.0

            links = sorted(links)
            src_pos = [s for s, _ in links]
            tgt_pos = [t for _, t in links]

            t, _ = kendalltau(src_pos, tgt_pos)
            return 0.0 if t != t else float(t)
        except Exception as e:
            log.warning("Tau scoring error: %s", e)
            return 0.0


_default_tau_scorer: TauScorer | None = None


def tau(hindi_text: str, english_text: str) -> float:
    """Convenience function calculating tau monotonicity score."""
    global _default_tau_scorer
    if _default_tau_scorer is None:
        _default_tau_scorer = TauScorer()
    return _default_tau_scorer.score(hindi_text, english_text)
