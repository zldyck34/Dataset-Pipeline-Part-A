from __future__ import annotations

import logging
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF

log = logging.getLogger(__name__)

TARGET_SR = 24_000
TARGET_CHANNELS = 1
TARGET_SUBTYPE = "PCM_16"


def preprocess(src: Path, dst: Path) -> Path:
    """Convert audio to mono 16-bit PCM 24 kHz WAV. Skips if already conformant."""
    if dst.exists() and _is_target_format(dst):
        return dst

    data, sr = sf.read(src, dtype="float32", always_2d=True)

    if data.size == 0:
        raise ValueError(f"Empty audio: {src}")

    # Mono: average channels → (samples,)
    if data.shape[1] > 1:
        data = data.mean(axis=1)
    else:
        data = data[:, 0]

    # Resample
    if sr != TARGET_SR:
        tensor = torch.from_numpy(data).unsqueeze(0)
        tensor = AF.resample(tensor, sr, TARGET_SR)
        data = tensor.squeeze(0).numpy()

    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), data, TARGET_SR, subtype=TARGET_SUBTYPE)
    return dst


def get_duration(wav_path: Path) -> float:
    info = sf.info(str(wav_path))
    return round(info.frames / info.samplerate, 2)


def load_audio(wav_path: Path, target_sr: int) -> torch.Tensor:
    """Load WAV and resample to target_sr, returning a 1-D float tensor."""
    data, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1)
    else:
        data = data[:, 0]

    tensor = torch.from_numpy(data)
    if sr != target_sr:
        tensor = AF.resample(tensor.unsqueeze(0), sr, target_sr).squeeze(0)
    return tensor


def _is_target_format(path: Path) -> bool:
    try:
        info = sf.info(str(path))
        return (
            info.samplerate == TARGET_SR
            and info.channels == TARGET_CHANNELS
            and info.subtype == TARGET_SUBTYPE
        )
    except Exception:
        return False
