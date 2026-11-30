import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import json
import numpy as np


def test_integration_boundaries_within_tolerance(aligner):
    meta = json.load(open("tests/data/A_clean.json", encoding="utf-8"))
    words = meta["words"]
    true = meta["true"]
    from src.preprocessing import load_audio
    from src.schema import Transcript
    audio = load_audio(Path("tests/data/A_clean.wav"), 16000)
    em = aligner._get_emission(audio)
    tr = Transcript(text=" ".join(words))
    res = aligner.align_emission(em, tr, audio=audio, audio_duration=audio.shape[0]/16000.0)
    assert res.status == "ok"
    # first-word onset within 80ms (provisional)
    assert abs(res.words[0].start - true[0]["start"]) * 1000 <= 80
    # all starts within 80ms
    for w, t in zip(res.words, true):
        assert abs(w.start - t["start"]) * 1000 <= 80, (w.word, w.start, t["start"])


def test_deterministic(aligner):
    meta = json.load(open("tests/data/A_clean.json", encoding="utf-8"))
    words = meta["words"]
    from src.preprocessing import load_audio
    from src.schema import Transcript
    audio = load_audio(Path("tests/data/A_clean.wav"), 16000)
    em = aligner._get_emission(audio)
    tr = Transcript(text=" ".join(words))
    r1 = aligner.align_emission(em, tr, audio=audio, audio_duration=audio.shape[0]/16000.0)
    r2 = aligner.align_emission(em, tr, audio=audio, audio_duration=audio.shape[0]/16000.0)
    assert [(w.start, w.end) for w in r1.words] == [(w.start, w.end) for w in r2.words]


def test_oov_uses_per_word_fallback(aligner):
    """Unknown words are kept as logged per-word fallbacks, not clip failure."""
    from src.preprocessing import load_audio
    from src.schema import Transcript
    path = Path("tests/data/A_clean.wav")
    audio = load_audio(path, 16000)
    em = aligner._get_emission(audio)
    tr = Transcript(text="नमस्ते hello")
    res = aligner.align_emission(em, tr, audio=audio, audio_duration=audio.shape[0]/16000.0)
    assert res.status == "partial"
    assert "partial_oov" in (res.reason or "")
    assert len(res.words) == 2
    assert res.words[0].status == "ok"
    assert res.words[1].status == "fallback"
    assert res.diagnostics["fallback_word_count"] == 1


def test_all_unknown_words_fail_cleanly(aligner):
    from src.preprocessing import load_audio
    from src.schema import Transcript
    path = Path("tests/data/A_clean.wav")
    audio = load_audio(path, 16000)
    em = aligner._get_emission(audio)
    res = aligner.align_emission(em, Transcript(text="hello world"),
                                 audio=audio, audio_duration=audio.shape[0]/16000.0)
    assert res.status == "failed"
    assert res.reason == "no_supported_words"
    assert res.words == []


def test_nukta_normalization(aligner):
    from src.aligner.text import normalize_word_text
    # precomposed kha? Use base+nukta which is supported
    t, r = normalize_word_text("क़")
    assert t == "क़" or t == "क़".replace(" ", "")
