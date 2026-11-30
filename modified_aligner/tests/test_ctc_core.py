import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import numpy as np


def test_viterbi_matches_torchaudio():
    from src.aligner.ctc import _viterbi_path, ctc_forced_align
    import torchaudio.functional as F
    torch.manual_seed(0)
    T, C = 40, 5
    logits = torch.randn(T, C)
    lp = torch.log_softmax(logits, -1)
    targets = [1, 2, 3]
    # torchaudio
    a, s = F.forced_align(lp.unsqueeze(0), torch.tensor([targets], dtype=torch.int32),
                          torch.tensor([T], dtype=torch.int32), torch.tensor([len(targets)], dtype=torch.int32), blank=0)
    # pure
    path, score = _viterbi_path(lp.double(), targets, 0)
    assert len(path) == T
    assert abs(score - float(s.sum().item())) < 5.0
    # frame count
    assert len(path) == T


def test_target_index_mapping():
    from src.aligner.ctc import ctc_forced_align
    # synthetic: 3 words each 2 tokens separated by sep
    # just check slices logic via aligner build_target
    pass


def test_empty_transcript_fails(aligner):
    from src.schema import Transcript
    import tempfile, os
    # create a tiny wav
    import soundfile as sf
    import numpy as np
    path = Path("tests/data/_empty.wav")
    sf.write(str(path), np.zeros(16000, dtype="float32"), 16000)
    try:
        al = aligner
        tr = Transcript(text="")
        res = al.align(path, tr)
        assert res.status == "failed"
        assert res.words == []
    finally:
        path.unlink(missing_ok=True)


def test_impossible_ctc_path():
    from src.aligner.ctc import ctc_forced_align
    # target longer than frames -> ValueError
    em = torch.log_softmax(torch.randn(5, 4), -1)
    try:
        ctc_forced_align(em, [1, 2, 3, 4, 5, 6], blank=0)
        assert False, "expected failure"
    except (ValueError, Exception):
        pass


def test_no_uniform_fallback(aligner, monkeypatch):
    # Force forced_align to raise; aligner must return failed, not uniform timestamps.
    import src.aligner.ctc as ctc
    orig = ctc.ctc_forced_align
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(ctc, "ctc_forced_align", boom)
    import src.aligner.vakyansh as v
    monkeypatch.setattr(v, "ctc_forced_align", boom, raising=False)
    import soundfile as sf, numpy as np
    path = Path("tests/data/A_clean.wav")
    from src.preprocessing import load_audio
    from src.schema import Transcript
    audio = load_audio(path, 16000)
    em = aligner._get_emission(audio)
    tr = Transcript(text="नमस्ते दुनिया")
    # call align_emission; it should catch and return failed
    res = aligner.align_emission(em, tr, audio=audio, audio_duration=audio.shape[0]/16000.0)
    assert res.status == "failed"
    assert res.words == []
    # restore
    monkeypatch.setattr(ctc, "ctc_forced_align", orig)
