from __future__ import annotations

from typing import Type

from bill_cipher.aligner.base import AlignerModel
from bill_cipher.aligner.vakyansh import VakyanshAligner
from bill_cipher.asr.base import ASRModel
from bill_cipher.asr.indic_transcribe import IndicTranscribeASR

_ASR_REGISTRY: dict[str, Type[ASRModel]] = {
    "indic_transcribe": IndicTranscribeASR,
}

_ALIGNER_REGISTRY: dict[str, Type[AlignerModel]] = {
    "vakyansh": VakyanshAligner,
}


def get_asr(name: str, **kwargs: object) -> ASRModel:
    cls = _ASR_REGISTRY.get(name)
    if cls is None:
        raise KeyError(f"Unknown ASR model: {name!r}. Available: {list(_ASR_REGISTRY)}")
    return cls(**kwargs)  # type: ignore[arg-type]


def get_aligner(name: str, **kwargs: object) -> AlignerModel:
    cls = _ALIGNER_REGISTRY.get(name)
    if cls is None:
        raise KeyError(f"Unknown aligner: {name!r}. Available: {list(_ALIGNER_REGISTRY)}")
    return cls(**kwargs)  # type: ignore[arg-type]
