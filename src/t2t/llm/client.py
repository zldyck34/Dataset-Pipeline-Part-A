from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
log = logging.getLogger(__name__)

DEFAULT_GEN_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_RPM = 38
DEFAULT_MAX_TOKENS = 8192


class RateLimiter:
    """Thread-safe rate limiter based on requests-per-minute (RPM)."""

    def __init__(self, rpm: int = DEFAULT_RPM) -> None:
        self.interval = 60.0 / max(1, rpm)
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.interval
        if slot > now:
            time.sleep(slot - now)


class TruncatedError(Exception):
    pass


def get_llm_client(
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> OpenAI | None:
    """Create OpenAI client for Nvidia NIM or OpenAI API."""
    key = api_key or os.getenv("NVIDIA_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        log.warning("Neither NVIDIA_API_KEY nor OPENAI_API_KEY is set. LLM calls will fallback.")
        return None
    return OpenAI(base_url=base_url, api_key=key)


def call_llm(
    client: OpenAI,
    limiter: RateLimiter,
    model: str,
    system: str,
    user: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    retries: int = 4,
) -> str:
    """Call the LLM with exponential backoff and rate limiting."""
    last_err: Exception | None = None
    for attempt in range(retries):
        limiter.wait()
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_tokens": max_tokens,
                "temperature": 1,
            }
            # Enable extra_body for Nvidia NIM if model is Nvidia Nemotron
            if "nvidia" in model.lower():
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

            resp = client.chat.completions.create(**kwargs)
            choice = resp.choices[0]
            text = (choice.message.content or "").strip()
            if choice.finish_reason == "length":
                raise TruncatedError("Hit max_tokens limit in LLM generation")
            if choice.finish_reason != "stop" or not text:
                raise RuntimeError(f"Bad completion finish_reason: {choice.finish_reason}")
            return text
        except TruncatedError:
            raise
        except Exception as e:
            last_err = e
            backoff = min(2 ** attempt, 20)
            log.warning("LLM attempt %d/%d failed: %s. Retrying in %ds...", attempt + 1, retries, e, backoff)
            time.sleep(backoff)

    raise RuntimeError(f"LLM call failed after {retries} attempts: {last_err}")


def parse_json(text: str) -> dict:
    """Extract and parse JSON object from LLM response text."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in response")
    return json.loads(text[start : end + 1])
