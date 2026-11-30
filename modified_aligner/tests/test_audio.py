import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf


def test_resampling():
    from src.preprocessing import load_audio
    path = Path("tests/data/_sr.wav")
    sf.write(str(path), np.zeros(8000, dtype="float32"), 8000)
    try:
        t = load_audio(path, 16000)
        assert t.shape[0] == 16000
    finally:
        path.unlink(missing_ok=True)


def test_stereo_input():
    from src.preprocessing import load_audio
    path = Path("tests/data/_st.wav")
    data = np.zeros((8000, 2), dtype="float32")
    sf.write(str(path), data, 16000)
    try:
        t = load_audio(path, 16000)
        assert t.dim() == 1
    finally:
        path.unlink(missing_ok=True)


def test_short_audio():
    from src.preprocessing import load_audio
    path = Path("tests/data/_short.wav")
    sf.write(str(path), np.zeros(400, dtype="float32"), 16000)
    try:
        t = load_audio(path, 16000)
        assert t.numel() == 400
    finally:
        path.unlink(missing_ok=True)


def test_corrupted_audio():
    from src.preprocessing import load_audio, AudioLoadError
    path = Path("tests/data/_bad.wav")
    path.write_bytes(b"not a wav")
    try:
        try:
            load_audio(path, 16000)
            assert False, "expected AudioLoadError"
        except AudioLoadError:
            pass
    finally:
        path.unlink(missing_ok=True)
