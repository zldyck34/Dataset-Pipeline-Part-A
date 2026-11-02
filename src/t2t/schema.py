from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class T2TResult:
    """Output of Text-to-Text translation stage."""

    en_text: str
    en_alt: list[str] = field(default_factory=list)
    translation_method: str = "llm"
    hi_text: str = ""
    ali_en_txt: str = ""
    tau_score: float = 0.0
