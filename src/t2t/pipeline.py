from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from src.t2t.alignment.aligner import CrossLingualWordAligner
from src.t2t.base import T2TModel
from src.t2t.llm.generator import (
    LLMCandidateGenerator,
    rank_candidates,
)
from src.t2t.schema import T2TResult
from src.t2t.scoring.tau import TauScorer, tau
from src.t2t.translation.indictrans import DEFAULT_BATCH_SIZE, IndicTranslator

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
        mt_batch_size: int = DEFAULT_BATCH_SIZE,
        llm_workers: int = 8,
    ) -> None:
        self.device = device or "cpu"
        self.translator = translator or IndicTranslator(
            model_name=model_name or "ai4bharat/indictrans2-indic-en-1B",
            device=self.device,
        )
        self.aligner = aligner or CrossLingualWordAligner(device=self.device)
        self.tau_scorer = tau_scorer or TauScorer(device=self.device)
        self.llm_generator = llm_generator or LLMCandidateGenerator()
        self.mt_batch_size = mt_batch_size
        # LLM calls are network-bound; running several at once lets the shared
        # RateLimiter (requests per minute) be the limit instead of call latency.
        self.llm_workers = max(1, llm_workers)

    def load(self, device: str) -> None:
        """Pre-load models onto the specified device."""
        self.device = device
        self.translator.load(device)
        self.aligner.load(device)
        self.tau_scorer.load(device)

    def _prepare(self, hi_text: str, en_txt: str, ali_en_txt: str | None) -> tuple[str, float]:
        """Steps 2-3: source-order alignment and base Tau score (GPU, main thread)."""
        if ali_en_txt is None:
            ali_en_txt = self.aligner.align(hi_text, en_txt)
        return ali_en_txt, self.tau_scorer.score(hi_text, en_txt)

    def _generate(self, hi_text: str, en_txt: str, ali_en_txt: str, tau_en: float) -> list[str]:
        """Step 4: three monotonic candidates from the LLM (network, safe to run in threads)."""
        return self.llm_generator.generate_candidates(
            hi_txt=hi_text, en_txt=en_txt, ali_en_txt=ali_en_txt, tau_en=tau_en,
        )

    def _finish(
        self, hi_text: str, en_txt: str, ali_en_txt: str, tau_en: float, raw_cands: list[str],
    ) -> T2TResult:
        """Step 5: rank candidates by Tau score (GPU, main thread)."""
        ranked = rank_candidates(hi_text, raw_cands, self.tau_scorer.score)
        return T2TResult(
            en_text=en_txt,
            en_alt=[cand for cand, _ in ranked],
            translation_method="llm",
            hi_text=hi_text,
            ali_en_txt=ali_en_txt,
            tau_score=ranked[0][1] if ranked else tau_en,
        )

    def translate(
        self,
        hi_text: str,
        en_txt: str | None = None,
        ali_en_txt: str | None = None,
    ) -> T2TResult:
        """Run the end-to-end T2T pipeline on input Hindi text."""
        if not hi_text or not hi_text.strip():
            return T2TResult(en_text="", en_alt=[], translation_method="llm")

        if en_txt is None:
            en_txt = self.translator.translate(hi_text)
        ali_en_txt, tau_en = self._prepare(hi_text, en_txt, ali_en_txt)
        raw_cands = self._generate(hi_text, en_txt, ali_en_txt, tau_en)
        return self._finish(hi_text, en_txt, ali_en_txt, tau_en, raw_cands)

    def translate_many(self, hi_texts: list[str]) -> list[T2TResult]:
        """Translate many texts: batched IndicTrans2 on the GPU, overlapping LLM calls.

        GPU models (IndicTrans2, SimAlign, Tau) run only on the calling thread;
        worker threads only wait on the LLM API. Results come back in input order.
        """
        results = [T2TResult(en_text="", en_alt=[], translation_method="llm") for _ in hi_texts]
        live = [i for i, t in enumerate(hi_texts) if t and t.strip()]
        if not live:
            return results

        en_texts = self.translator.translate_many(
            [hi_texts[i] for i in live], batch_size=self.mt_batch_size,
        )

        with ThreadPoolExecutor(max_workers=self.llm_workers) as pool:
            pending = []
            for i, en_txt in zip(live, en_texts):
                ali_en_txt, tau_en = self._prepare(hi_texts[i], en_txt, None)
                fut = pool.submit(self._generate, hi_texts[i], en_txt, ali_en_txt, tau_en)
                pending.append((i, en_txt, ali_en_txt, tau_en, fut))
            for i, en_txt, ali_en_txt, tau_en, fut in pending:
                results[i] = self._finish(hi_texts[i], en_txt, ali_en_txt, tau_en, fut.result())

        return results


def run_pipeline(
    hi_txt: str,
    en_txt: str,
    ali_en_txt: str,
    tau_fn: Optional[Callable[[str, str], float]] = None,
    generator: Optional[LLMCandidateGenerator] = None,
) -> dict:
    _tau = tau_fn or tau
    _gen = generator or LLMCandidateGenerator()

    tau_en = _tau(hi_txt, en_txt)
    raw_cands = _gen.generate_candidates(hi_txt, en_txt, ali_en_txt, tau_en)

    cands = [c for c in raw_cands]
    if not cands and raw_cands:
        cands = raw_cands

    ranked = rank_candidates(hi_txt, cands, _tau)

    alts = [c for c, _ in ranked]

    return {
        "en_text": en_txt,
        "en_alt": alts,
        "translation_method": "llm",
    }
