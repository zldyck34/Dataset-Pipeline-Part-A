from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.schema import Alignment, Transcript


class PunctuationModel(ABC):
    """Abstract base class for punctuation restoration models."""

    @abstractmethod
    def punctuate(
        self,
        wav_path: Path | None,
        transcript: Transcript,
        alignment: Alignment,
    ) -> str:
        """Punctuate an unpunctuated ASR transcript using acoustic prosody and word alignments.

        Args:
            wav_path: Optional path to the preprocessed WAV audio file.
            transcript: Verbatim unpunctuated transcript from ASR.
            alignment: Forced alignment containing word spans with start and end times.

        Returns:
            Properly punctuated transcript in matching script (Devanagari / Latin / Code-mixed).
        """
        ...
