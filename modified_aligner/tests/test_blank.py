import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import pytest

from src.aligner.blank import calibrate_blank, VERIFIED_BLANKS


def test_verified_blank_vakyansh():
    assert VERIFIED_BLANKS["Harveenchadha/vakyansh-wav2vec2-hindi-him-4200"] == 0


def test_blank_calibration_selects_zero(aligner):
    assert aligner.blank_id == 0


def test_blank_score_margin_large(aligner):
    # Re-calibrate on synthetic silence and check margin.
    import numpy as np
    audio = torch.zeros(24000)
    cal = calibrate_blank(aligner._model, aligner._processor, "cpu",
                          configured_blank=0, model_id=aligner._model_id)
    assert cal.blank_id == 0
    assert cal.margin >= 0.5


def test_wrong_blank_scores_much_worse(aligner, tmp_path):
    import soundfile as sf
    wav_path = Path("tests/data/A_clean.wav")
    if not wav_path.exists():
        wav_path = Path("tests/data") / "A_clean.wav"
    from src.preprocessing import load_audio
    from src.schema import Transcript
    audio = load_audio(wav_path, 16000)
    em = aligner._get_emission(audio)
    import torch
    from src.aligner.ctc import ctc_forced_align
    words = __import__("json").load(open("tests/data/A_clean.json", encoding="utf-8"))["words"]
    ids = aligner._processor.tokenizer(" ".join(words), add_special_tokens=False)["input_ids"]
    # build target with separators
    tid = []
    for i, w in enumerate(words):
        if i:
            tid.append(aligner._separator_id)
        tid.extend(aligner._processor.tokenizer(w, add_special_tokens=False)["input_ids"])
    # spans for blank 0
    a0, s0, sp0 = ctc_forced_align(em, tid, blank=0)
    a1, s1, sp1 = ctc_forced_align(em, tid, blank=1)
    assert float(s0.mean()) > float(s1.mean()) + 1.0
