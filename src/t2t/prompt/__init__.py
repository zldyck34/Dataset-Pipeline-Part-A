from __future__ import annotations

from pathlib import Path

PROMPT_PATH = Path(__file__).parent / "system_prompt.txt"


def load_system_prompt() -> str:
    """Load the Hindi-to-English simultaneous translation system prompt."""
    if not PROMPT_PATH.exists():
        raise FileNotFoundError(f"System prompt file not found at {PROMPT_PATH}")
    return PROMPT_PATH.read_text(encoding="utf-8")
