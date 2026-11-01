from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel


@dataclass
class Transcript:
    """Raw ASR output: full text plus per-sentence segments."""
    text: str
    sentences: list[SentenceSpan]


@dataclass
class SentenceSpan:
    text: str
    start: float | None = None
    end: float | None = None


@dataclass
class WordSpan:
    word: str
    start: float
    end: float


@dataclass
class Alignment:
    """Forced-alignment output with sentence and word timestamps."""
    sentences: list[SentenceSpan]
    words: list[WordSpan]


class SentenceOut(BaseModel):
    hi_text: str
    hi_start: float
    hi_end: float


class WordOut(BaseModel):
    w: str
    start: float
    end: float


class ClipResult(BaseModel):
    audio: str
    duration: float
    sentences: list[SentenceOut]
    hi_words: list[WordOut]
