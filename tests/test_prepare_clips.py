from __future__ import annotations

import struct
import wave
from pathlib import Path

import soundfile as sf

from scripts.prepare_test_clips import slice_audio


def _create_wav(path: Path, duration_s: float = 35.0, sr: int = 16000) -> Path:
    n_frames = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n_frames}h", *([0] * n_frames)))
    return path


def test_slice_audio_cuts_within_bounds(tmp_path: Path) -> None:
    src = _create_wav(tmp_path / "long_speech.wav", duration_s=40.0)
    dst = tmp_path / "cut_clip.wav"

    timing = slice_audio(src, dst, min_duration=10.0, max_duration=30.0)
    assert timing is not None
    start_s, end_s, dur_s = timing

    assert 10.0 <= dur_s <= 30.0
    assert abs((end_s - start_s) - dur_s) < 0.05
    assert dst.exists()

    info = sf.info(str(dst))
    assert 10.0 <= info.duration <= 30.0


def test_slice_audio_skips_too_short(tmp_path: Path) -> None:
    src = _create_wav(tmp_path / "short_speech.wav", duration_s=5.0)
    dst = tmp_path / "cut_clip.wav"

    timing = slice_audio(src, dst, min_duration=10.0, max_duration=30.0)
    assert timing is None
    assert not dst.exists()
