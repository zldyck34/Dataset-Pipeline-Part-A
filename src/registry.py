from __future__ import annotations

from typing import Type

from src.aligner.base import AlignerModel
from src.aligner.vakyansh import VakyanshAligner
from src.asr.base import ASRModel
from src.asr.indic_transcribe import IndicTranscribeASR
from src.punctuation.base import PunctuationModel
from src.punctuation.cadence import CadencePunctuation
from src.punctuation.prosody import ProsodyPunctuation
from src.t2t.base import T2TModel
from src.t2t.pipeline import T2TPipeline

_ASR_REGISTRY: dict[str, Type[ASRModel]] = {
    "indic_transcribe": IndicTranscribeASR,
}

# Optional secondary ASR module (src/asr2 - easily removable without affecting pipeline)
try:
    from src.asr2.whisper_vaani import WhisperVaaniASR
    _ASR_REGISTRY["whisper_vaani"] = WhisperVaaniASR
except ImportError:
    pass

_ALIGNER_REGISTRY: dict[str, Type[AlignerModel]] = {
    "vakyansh": VakyanshAligner,
}

_PUNCTUATION_REGISTRY: dict[str, Type[PunctuationModel]] = {
    "prosody_punct": ProsodyPunctuation,
    "cadence": CadencePunctuation,
}

_T2T_REGISTRY: dict[str, Type[T2TModel]] = {
    "indictrans_llm": T2TPipeline,
    "default": T2TPipeline,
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


def get_punctuation(name: str = "prosody_punct", **kwargs: object) -> PunctuationModel:
    cls = _PUNCTUATION_REGISTRY.get(name)
    if cls is None:
        raise KeyError(f"Unknown punctuation model: {name!r}. Available: {list(_PUNCTUATION_REGISTRY)}")
    return cls(**kwargs)  # type: ignore[arg-type]


def get_t2t(name: str = "default", **kwargs: object) -> T2TModel:
    cls = _T2T_REGISTRY.get(name)
    if cls is None:
        raise KeyError(f"Unknown T2T model: {name!r}. Available: {list(_T2T_REGISTRY)}")
    return cls(**kwargs)  # type: ignore[arg-type]
