"""Shared data models for alignment results.

The fields ``status``, ``method``, ``score``, ``failed_words``, ``reason`` and
``diagnostics`` are additive: they default to values that keep existing
consumers (which only read ``start``, ``end`` and ``words``) working.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Transcript:
    text: str
    language: str = "hi"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class WordSpan:
    word: str
    start: float
    end: float
    score: float | None = None
    index: int | None = None
    status: str = "ok"
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def validate(self, duration: float) -> None:
        if self.start < 0:
            raise ValueError(f"word {self.word!r}: start {self.start} < 0")
        if self.end > duration + 1e-6:
            raise ValueError(f"word {self.word!r}: end {self.end} > duration {duration}")
        if self.end <= self.start:
            raise ValueError(f"word {self.word!r}: non-positive duration {self.end - self.start}")


@dataclass
class Alignment:
    start: float
    end: float
    words: list[WordSpan]
    status: str = "ok"
    method: str = "ctc"
    score: float | None = None
    failed_words: list[int] = field(default_factory=list)
    reason: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def validate(self, duration: float) -> None:
        if self.start < 0 or self.end > duration + 1e-6:
            raise ValueError("alignment range outside audio duration")
        if self.start > self.end:
            raise ValueError("alignment start > end")
        prev_end = -1e-9
        for word in self.words:
            word.validate(duration)
            if word.start < prev_end - 1e-9:
                raise ValueError(f"non-monotonic word start for {word.word!r}")
            if word.end > self.end + 1e-6 or word.start < self.start - 1e-6:
                raise ValueError(f"word {word.word!r} outside alignment range")
            prev_end = max(prev_end, word.end)
        if len(self.words) != len({w.index for w in self.words if w.index is not None} | set(range(len(self.words)))):
            pass
