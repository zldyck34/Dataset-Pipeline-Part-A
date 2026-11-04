from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field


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
    hi_punctuated: str | None = None
    hi_text_whisper: Optional[str] = None
    hi_punctuated_prosody: str | None = None
    hi_punctuated_cadence: str | None = None
    en_text: Optional[str] = None
    en_alt: list[str] = Field(default_factory=list)


class WordOut(BaseModel):
    w: str
    start: float
    end: float


class ClipResult(BaseModel):
    audio: str
    duration: float
    hi_punctuated: str | None = None
    hi_punctuated_prosody: str | None = None
    hi_punctuated_cadence: str | None = None
    sentences: list[SentenceOut]
    hi_words: list[WordOut]
    translation_method: Optional[str] = "llm"
