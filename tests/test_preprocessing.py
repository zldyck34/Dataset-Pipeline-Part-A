from __future__ import annotations

import struct
import wave
from pathlib import Path

import pytest

from bill_cipher.preprocessing import TARGET_SR, preprocess


def _make_wav(path: Path, sr: int = 44100, channels: int = 2, duration_s: float = 0.5) -> Path:
    """Create a minimal valid WAV file."""
    n_frames = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n_frames * channels}h", *([0] * (n_frames * channels))))
    return path


def test_preprocess_converts_to_target(tmp_path: Path) -> None:
    src = _make_wav(tmp_path / "stereo_44k.wav", sr=44100, channels=2)
    dst = tmp_path / "out" / "mono_24k.wav"

    result = preprocess(src, dst)

    assert result.exists()
    with wave.open(str(result), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == TARGET_SR
        assert wf.getsampwidth() == 2


def test_preprocess_skips_if_already_correct(tmp_path: Path) -> None:
    src = _make_wav(tmp_path / "input.wav", sr=44100, channels=2)
    dst = tmp_path / "out" / "output.wav"

    preprocess(src, dst)
    mtime_first = dst.stat().st_mtime

    preprocess(src, dst)
    assert dst.stat().st_mtime == mtime_first


def test_preprocess_empty_audio_raises(tmp_path: Path) -> None:
    src = tmp_path / "empty.wav"
    src.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"")

    with pytest.raises(ValueError, match="Empty audio"):
        preprocess(src, tmp_path / "out" / "empty.wav")
