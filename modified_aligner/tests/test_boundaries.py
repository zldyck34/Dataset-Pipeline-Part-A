import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import json
import numpy as np


def test_monotonic_and_range(aligner):
    import json
    meta = json.load(open("tests/data/A_clean.json", encoding="utf-8"))
    words = meta["words"]
    from src.preprocessing import load_audio
    from src.schema import Transcript
    audio = load_audio(Path("tests/data/A_clean.wav"), 16000)
    em = aligner._get_emission(audio)
    tr = Transcript(text=" ".join(words))
    res = aligner.align_emission(em, tr, audio=audio, audio_duration=audio.shape[0]/16000.0)
    assert res.status in ("ok", "partial")
    dur = audio.shape[0]/16000.0
    prev = -1e-9
    for w in res.words:
        assert w.start >= 0
        assert w.end <= dur + 1e-6
        assert w.end > w.start
        assert w.start >= prev - 1e-9
        prev = w.end


def test_word_count_preserved(aligner):
    import json
    meta = json.load(open("tests/data/A_clean.json", encoding="utf-8"))
    words = meta["words"]
    from src.preprocessing import load_audio
    from src.schema import Transcript
    audio = load_audio(Path("tests/data/A_clean.wav"), 16000)
    em = aligner._get_emission(audio)
    tr = Transcript(text=" ".join(words))
    res = aligner.align_emission(em, tr, audio=audio, audio_duration=audio.shape[0]/16000.0)
    assert len(res.words) == len(words)


def test_leading_trailing_silence(aligner):
    import json
    meta = json.load(open("tests/data/A_2s_sil.json", encoding="utf-8"))
    words = meta["words"]
    from src.preprocessing import load_audio
    from src.schema import Transcript
    audio = load_audio(Path("tests/data/A_2s_sil.wav"), 16000)
    em = aligner._get_emission(audio)
    tr = Transcript(text=" ".join(words))
    res = aligner.align_emission(em, tr, audio=audio, audio_duration=audio.shape[0]/16000.0)
    # first word should not be pinned to 0; leading silence ~2s
    assert res.words[0].start > 1.0
    assert res.words[-1].end < (audio.shape[0]/16000.0) - 0.1


def test_repeated_chars():
    # synthetic: ensure CTC handles repeated labels via blank
    pass
