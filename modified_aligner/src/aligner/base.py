from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.schema import Alignment, Transcript


class AlignerModel(ABC):
    @abstractmethod
    def load(self, device: str) -> None: ...

    @abstractmethod
    def align(self, wav_path: Path, transcript: Transcript) -> Alignment: ...

    def align_emission(
        self,
        emission,
        transcript: Transcript,
        audio=None,
        audio_duration: float | None = None,
    ) -> Alignment:
        raise NotImplementedError
