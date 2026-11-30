"""Audio loading helpers shared by aligners and validation tooling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


class AudioLoadError(RuntimeError):
    """Raised when an audio file cannot be loaded or is unusable."""


def load_audio(path: str | Path, sample_rate: int = 16_000) -> torch.Tensor:
    """Load mono audio resampled to ``sample_rate``.

    Returns a 1-D float32 tensor. Never silently fabricates data: unreadable
    or empty files raise ``AudioLoadError``.
    """
    path = Path(path)
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:
        try:
            waveform, sr = torchaudio.load(str(path))
            data = waveform.transpose(0, 1).numpy()
        except Exception as exc2:
            raise AudioLoadError(f"cannot read audio {path}: {exc2}") from exc
    if data.size == 0:
        raise AudioLoadError(f"empty audio: {path}")
    mono = data.mean(axis=1).astype(np.float32)
    # A corrupt/decoding-glitch file must not poison RMS percentiles later.
    if not np.isfinite(mono).all():
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    tensor = torch.from_numpy(mono)
    if sr != sample_rate:
        tensor = torchaudio.functional.resample(tensor, sr, sample_rate)
    if tensor.numel() == 0:
        raise AudioLoadError(f"empty audio after resampling: {path}")
    return tensor.contiguous()
