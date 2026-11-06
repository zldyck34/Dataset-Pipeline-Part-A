from __future__ import annotations

import json
import logging
import os
import re
from typing import Callable, Sequence

from src.t2t.llm.client import (
    DEFAULT_BASE_URL,
    DEFAULT_GEN_MODEL,
    DEFAULT_RPM,
    RateLimiter,
    call_llm,
    get_llm_client,
    parse_json,
)
from src.t2t.prompt import load_system_prompt

log = logging.getLogger(__name__)


def passes_basic_checks(hi_txt: str, cand: str, en_txt: str) -> bool:
    """Verify that numerals are preserved and length ratio is reasonable."""
    nums = re.findall(r"\d+", hi_txt)
    if any(n not in cand for n in nums):
        return False
    ratio = len(cand.split()) / max(1, len(en_txt.split()))
    return 0.7 <= ratio <= 1.5


def rank_candidates(
    hi_txt: str,
    candidates: Sequence[str],
    tau_fn: Callable[[str, str], float],
) -> list[tuple[str, float]]:
    """Rank candidate translations by their Tau monotonicity score descending."""
    scored = [(c, tau_fn(hi_txt, c)) for c in candidates]
    return sorted(scored, key=lambda x: x[1], reverse=True)


class LLMCandidateGenerator:
    """Generates 3 diverse monotonic English candidates using LLM and ranks them by Tau score."""

    def __init__(
        self,
        model: str = DEFAULT_GEN_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        rpm: int = DEFAULT_RPM,
        api_key: str | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.limiter = RateLimiter(rpm)
        self.api_key = api_key
        self.system_prompt = system_prompt or load_system_prompt()
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = get_llm_client(self.api_key, self.base_url)
        return self._client

    def generate_candidates(
        self,
        hi_txt: str,
        en_txt: str,
        ali_en_txt: str,
        tau_en: float | None = None,
        retries: int = 2,
    ) -> list[str]:
        """Generate 3 diverse monotonic candidate translations via LLM."""
        client = self.client
        if client is None:
            log.warning("LLM client not available (missing API key). Falling back to MT output.")
            return []

        parts = [f"hi_txt: {hi_txt}", f"en_txt: {en_txt}", f"ali_en_txt: {ali_en_txt}"]
        if tau_en is not None:
            parts.append(f"tau(en_txt): {tau_en:.3f}")
        parts.append(
            'Return only JSON: {"candidates": ["...", "...", "..."]} '
            "with exactly 3 distinct English translations."
        )
        user = "\n\n".join(parts)

        for _ in range(retries + 1):
            try:
                raw = call_llm(client, self.limiter, self.model, self.system_prompt, user)
                parsed = parse_json(raw)
                cands = parsed.get("candidates", [])
            except Exception as e:
                log.warning("LLM candidate generation attempt failed: %s", e)
                continue

            seen: set[str] = set()
            out: list[str] = []
            for c in cands:
                cand_str = c.strip() if isinstance(c, str) else ""
                if cand_str and cand_str not in seen and passes_basic_checks(hi_txt, cand_str, en_txt):
                    seen.add(cand_str)
                    out.append(cand_str)
            if out:
                return out

        return []
