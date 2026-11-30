"""Robustness tests: 2-D emissions, long audio, VAD safety, silence insertion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aligner.boundaries import VadConfig, vad_end, vad_start  # noqa: E402
from src.preprocessing import load_audio  # noqa: E402
from src.schema import Transcript, WordSpan  # noqa: E402
from tools.insert_silence import insert_pauses  # noqa: E402

DATA = ROOT / "tests" / "data"


def _run(aligner, name: str):
    meta = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    audio = load_audio(DATA / f"{name}.wav", 16000)
    em = aligner._get_emission(audio)
    res = aligner.align_emission(em, Transcript(text=" ".join(meta["words"])),
                                 audio=audio, audio_duration=audio.shape[0] / 16000.0)
    return res, meta, audio


def test_2d_emission_uses_frame_count(aligner):
    """A (T, C) emission must use T, not the vocabulary size C, for duration."""
    meta = json.loads((DATA / "A_clean.json").read_text(encoding="utf-8"))
    audio = load_audio(DATA / "A_clean.wav", 16000)
    em = aligner._get_emission(audio)  # (1, T, C)
    res = aligner.align_emission(em[0], Transcript(text=" ".join(meta["words"])))
    # A_clean speech ends around 6 s. With the old bug, duration was T*0.02.
    assert res.status in ("ok", "partial")
    assert res.end > 4.0
    assert res.end <= em.shape[1] * (aligner.frame_seconds or 0.02) + 1e-6


def test_vad_does_not_walk_through_continuous_speech():
    hop = 0.01
    rms = np.full(300, 0.1, dtype=np.float64)
    cfg = VadConfig()
    # No quiet frame in the search window -> keep the character boundary.
    assert vad_start(1.0, 0.5, 1.2, rms, hop, 0.025, cfg) == 1.0
    assert vad_end(1.0, 1.8, 0.5, rms, hop, 0.025, cfg) == 1.0


def test_vad_extends_to_a_real_valley():
    hop = 0.01
    rms = np.zeros(300, dtype=np.float64)
    rms[120:160] = 0.1  # voiced run 1.20-1.60 s
    cfg = VadConfig()
    s = vad_start(1.25, 0.8, 1.6, rms, hop, 0.025, cfg)
    e = vad_end(1.55, 2.3, 1.0, rms, hop, 0.025, cfg)
    assert s < 1.25
    assert e > 1.55


@pytest.mark.slow
def test_chunked_matches_full(aligner):
    meta = json.loads((DATA / "A_clean.json").read_text(encoding="utf-8"))
    base = load_audio(DATA / "A_clean.wav", 16000)
    gap = torch.zeros(int(0.5 * 16000), dtype=base.dtype)
    parts = []
    for _ in range(10):
        parts.extend([base, gap])
    long_wav = torch.cat(parts)
    tmp = DATA / "_long_chunk.wav"
    sf.write(str(tmp), long_wav.numpy(), 16000)
    text = " ".join(meta["words"] * 10)
    try:
        old = aligner._chunk_seconds
        aligner._chunk_seconds = 0.0
        full = aligner.align(tmp, Transcript(text=text))
        aligner._chunk_seconds = 20.0
        chunked = aligner.align(tmp, Transcript(text=text))
        aligner._chunk_seconds = old
    finally:
        tmp.unlink(missing_ok=True)
    assert len(full.words) == len(chunked.words) == len(text.split())
    ds = [abs(a.start - b.start) for a, b in zip(full.words, chunked.words)]
    de = [abs(a.end - b.end) for a, b in zip(full.words, chunked.words)]
    # Chunked inference changes the transformer context slightly; require
    # agreement well below one word, not bit-identical output.
    assert max(ds) < 0.15, f"max start diff {max(ds):.3f}s"
    assert max(de) < 0.15, f"max end diff {max(de):.3f}s"


def test_silence_fixed_mode(aligner):
    res, meta, audio = _run(aligner, "A_clean")
    out, remapped, ins, skipped = insert_pauses(
        audio.numpy()[:, None], 16000, res.words, mode="fixed", pause=0.2,
        fade_ms=0.0, skip_voiced=False,
    )
    n = len(res.words) - 1
    assert len(ins) == n
    assert out.shape[0] == audio.shape[0] + int(round(0.2 * 16000)) * n
    assert len(remapped) == len(res.words)
    assert abs(remapped[1]["start"] - (res.words[1].start + 0.2)) < 0.01
    assert abs(remapped[-1]["start"] - (res.words[-1].start + 0.2 * n)) < 0.02


def test_silence_min_gap_mode(aligner):
    res, meta, audio = _run(aligner, "A_clean")
    out, remapped, ins, skipped = insert_pauses(
        audio.numpy()[:, None], 16000, res.words, mode="min_gap", min_gap=0.5,
        fade_ms=0.0, skip_voiced=False,
    )
    assert len(ins) > 0
    gaps = [res.words[i + 1].start - res.words[i].end for i in range(len(res.words) - 1)]
    expected = sum(max(0.0, 0.5 - g) for g in gaps)
    assert abs(sum(x["seconds"] for x in ins) - expected) < 0.02
    assert out.shape[0] > audio.shape[0]


def test_silence_skips_fallback_neighbours():
    audio = np.zeros(16000, dtype=np.float32)[:, None]
    words = [
        WordSpan(word="नमस्ते", start=0.1, end=0.5, status="ok"),
        WordSpan(word="hello", start=0.6, end=1.0, status="fallback"),
    ]
    out, remapped, ins, skipped = insert_pauses(
        audio, 16000, words, mode="fixed", pause=0.2, skip_voiced=False,
        skip_fallback=True, fade_ms=0.0,
    )
    assert len(ins) == 0
    assert out.shape[0] == audio.shape[0]
    assert skipped[0]["reason"] == "fallback_neighbour"
