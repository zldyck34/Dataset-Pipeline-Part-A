from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from bill_cipher.schema import Transcript


class ASRModel(ABC):
    @abstractmethod
    def load(self, device: str) -> None: ...

    @abstractmethod
    def transcribe(self, wav_path: Path) -> Transcript: ...
