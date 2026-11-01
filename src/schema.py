from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel


@dataclass
class Transcript:
    """Raw ASR output: full verbatim text for the clip."""
    text: str


@dataclass
class WordSpan:
    word: str
    start: float
    end: float


@dataclass
class Alignment:
    """Forced-alignment output with speech boundaries and word timestamps."""
    start: float
    end: float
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
