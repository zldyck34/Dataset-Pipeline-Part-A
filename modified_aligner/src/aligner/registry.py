from __future__ import annotations

from typing import Any

from src.aligner.vakyansh import VakyanshAligner


def create_aligner(name: str = "vakyansh", **kwargs: Any):
    if name.lower() in ("vakyansh", "vakyansh-hindi", "harveenchadha"):
        return VakyanshAligner(**kwargs)
    raise ValueError(f"unknown aligner {name!r}")


__all__ = ["create_aligner", "VakyanshAligner"]
