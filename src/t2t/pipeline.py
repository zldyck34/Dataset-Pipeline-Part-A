from __future__ import annotations

import logging
from typing import Callable, Optional

from src.t2t.alignment.aligner import CrossLingualWordAligner
from src.t2t.base import T2TModel
from src.t2t.llm.client import DEFAULT_BASE_URL, DEFAULT_GEN_MODEL, DEFAULT_RPM
from src.t2t.llm.generator import (
    LLMCandidateGenerator,
    passes_basic_checks,
    rank_candidates,
)
from src.t2t.schema import T2TResult
from src.t2t.scoring.tau import TauScorer, tau
from src.t2t.translation.indictrans import IndicTranslator

log = logging.getLogger(__name__)


class T2TPipeline(T2TModel):
    """Full simultaneous Text-to-Text pipeline:
    Hindi text -> IndicTrans2 -> SimAlign reordering -> LLM candidate generation -> Tau ranking.
    """

    def __init__(
        self,
        translator: IndicTranslator | None = None,
        aligner: CrossLingualWordAligner | None = None,
        tau_scorer: TauScorer | None = None,
        llm_generator: LLMCandidateGenerator | None = None,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        self.device = device or "cpu"
        self.translator = translator or IndicTranslator(
            model_name=model_name or "ai4bharat/indictrans2-indic-en-1B",
            device=self.device,
        )
        self.aligner = aligner or CrossLingualWordAligner(device=self.device)
        self.tau_scorer = tau_scorer or TauScorer(device=self.device)
        self.llm_generator = llm_generator or LLMCandidateGenerator()

    def load(self, device: str) -> None:
        """Pre-load models onto the specified device."""
        self.device = device
        self.translator.load(device)
        self.aligner.load(device)
        self.tau_scorer.load(device)

    def translate(
        self,
        hi_text: str,
        en_txt: str | None = None,
        ali_en_txt: str | None = None,
    ) -> T2TResult:
        """Run the end-to-end T2T pipeline on input Hindi text."""
        if not hi_text or not hi_text.strip():
            return T2TResult(en_text="", en_alt=[], translation_method="llm")

        # Step 1: Base machine translation via IndicTrans2
        if en_txt is None:
            en_txt = self.translator.translate(hi_text)

        # Step 2: Source-order word alignment via SimAlign
        if ali_en_txt is None:
            ali_en_txt = self.aligner.align(hi_text, en_txt)

        # Step 3: Base Kendall's Tau monotonicity score
        tau_en = self.tau_scorer.score(hi_text, en_txt)

        # Step 4: Generate 3 diverse monotonic candidates via LLM
        raw_cands = self.llm_generator.generate_candidates(
            hi_txt=hi_text,
            en_txt=en_txt,
            ali_en_txt=ali_en_txt,
            tau_en=tau_en,
        )

        # Step 5: Filter candidates passing basic checks
        valid_cands = [c for c in raw_cands if passes_basic_checks(hi_text, c, en_txt)]
        if not valid_cands and raw_cands:
            # If all failed strict checks, retain raw candidates as fallback
            valid_cands = raw_cands

        # Step 6: Rank candidates by Tau score
        ranked = rank_candidates(hi_text, valid_cands, self.tau_scorer.score) if valid_cands else []

        if ranked:
            best_candidate = ranked[0][0]
            alt_candidates = [cand for cand, _ in ranked[1:]]
            best_tau = ranked[0][1]
        else:
            # Fallback to the base MT translation if LLM generation was empty
            best_candidate = en_txt
            alt_candidates = []
            best_tau = tau_en

        return T2TResult(
            en_text=best_candidate,
            en_alt=alt_candidates,
            translation_method="llm",
            hi_text=hi_text,
            ali_en_txt=ali_en_txt,
            tau_score=best_tau,
        )


def run_pipeline(
    hi_txt: str,
    en_txt: str,
    ali_en_txt: str,
    tau_fn: Optional[Callable[[str, str], float]] = None,
    generator: Optional[LLMCandidateGenerator] = None,
) -> dict:
    """Refined pipeline function executing candidate generation and Tau ranking.

    Returns the clean metadata format:
    {
        "en_text": "<best monotonic English translation>",
        "en_alt": ["<candidate 2>", "<candidate 3>"],
        "translation_method": "llm"
    }
    """
    _tau = tau_fn or tau
    _gen = generator or LLMCandidateGenerator()

    tau_en = _tau(hi_txt, en_txt)
    raw_cands = _gen.generate_candidates(hi_txt, en_txt, ali_en_txt, tau_en)

    cands = [c for c in raw_cands if passes_basic_checks(hi_txt, c, en_txt)]
    if not cands and raw_cands:
        cands = raw_cands

    ranked = rank_candidates(hi_txt, cands, _tau) if cands else []

    best = ranked[0][0] if ranked else en_txt
    alts = [c for c, _ in ranked]

    return {
        "en_text": translate(hi_txt),
        "en_alt": alts,
        "translation_method": "llm",
    }
