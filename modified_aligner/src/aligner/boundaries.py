"""Word-boundary handling built on CTC spans plus acoustic refinement.

Two boundary strategies are available:

* ``separator``: legacy. Start at the first character frame, end at the next
  separator token (or the last character frame).
* ``acoustic``: start/end are moved to the acoustic speech onset/offset found
  in an RMS envelope, bounded by the midpoint of the gap to the neighbouring
  word. This addresses the observed bias where CTC character spikes start
  after the sound and stop before it.

All audio envelope work is computed once per clip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.schema import WordSpan

SR = 16000


@dataclass
class VadConfig:
    """Parameters for acoustic onset/offset search (seconds)."""

    start_max_ext: float = 0.16
    start_max_gap: float = 0.06
    start_max_initial_gap: float = 0.08
    start_noise_k: float = 3.5
    start_peak_k: float = 0.02
    end_max_ext: float = 0.30
    end_max_gap: float = 0.06
    end_max_initial_gap: float = 0.12
    end_noise_k: float = 3.0
    end_peak_k: float = 0.02
    hop: float = 0.01
    win: float = 0.025


DEFAULT_VAD = VadConfig()


def energy_envelope(wav: np.ndarray | torch.Tensor, sr: int = SR,
                    hop: float = 0.01, win: float = 0.025) -> tuple[np.ndarray, float]:
    """Return (RMS frames, hop seconds). Empty array for audio shorter than win."""
    arr = wav.detach().cpu().numpy() if torch.is_tensor(wav) else np.asarray(wav)
    arr = arr.astype(np.float64, copy=False)
    h = int(hop * sr)
    w = int(win * sr)
    if len(arr) < w:
        return np.zeros(0, dtype=np.float64), hop
    frames = np.lib.stride_tricks.sliding_window_view(arr, w)[::h]
    rms = np.sqrt((frames ** 2).mean(axis=1))
    return rms, hop


def _threshold(rms: np.ndarray, noise_k: float, peak_k: float) -> float:
    noise = float(np.percentile(rms, 10))
    peak = float(np.percentile(rms, 95))
    return max(noise * noise_k, peak_k * peak, 1e-4)


def vad_start(char_start: float, lower: float, word_end: float,
              rms: np.ndarray, hop: float, win: float,
              cfg: VadConfig = DEFAULT_VAD) -> float:
    """Earliest frame of the voiced run that reaches ``char_start``.

    Never earlier than ``lower`` and never later than ``char_start``.
    """
    if rms.size == 0:
        return char_start
    thr = _threshold(rms, cfg.start_noise_k, cfg.start_peak_k)
    a = max(lower, char_start - cfg.start_max_ext)
    b = min(word_end, char_start + 0.02)
    ia = max(0, int(round(a / hop)))
    ib = min(len(rms), int(round(b / hop)) + 1)
    if ib <= ia:
        return char_start
    voiced = np.where(rms[ia:ib] > thr)[0] + ia
    if voiced.size == 0:
        return char_start
    last = int(voiced[-1])
    if char_start - last * hop > cfg.start_max_initial_gap:
        return char_start
    first = last
    prev = last
    for v in voiced[::-1]:
        v = int(v)
        if (prev - v) * hop > cfg.start_max_gap:
            break
        first = v
        prev = v
    cand = first * hop + win * 0.5
    return min(char_start, max(lower, cand))


def vad_end(char_end: float, upper: float, word_start: float,
            rms: np.ndarray, hop: float, win: float,
            cfg: VadConfig = DEFAULT_VAD) -> float:
    """Latest frame of the voiced run that reaches ``char_end``.

    Never later than ``upper`` and never earlier than ``char_end``.
    """
    if rms.size == 0:
        return char_end
    thr = _threshold(rms, cfg.end_noise_k, cfg.end_peak_k)
    a = max(word_start, char_end - 0.03)
    b = min(upper, char_end + cfg.end_max_ext)
    ia = max(0, int(round(a / hop)))
    ib = min(len(rms), int(round(b / hop)) + 1)
    if ib <= ia:
        return char_end
    voiced = np.where(rms[ia:ib] > thr)[0] + ia
    if voiced.size == 0:
        return char_end
    first = int(voiced[0])
    if first * hop - char_end > cfg.end_max_initial_gap:
        return char_end
    last = first
    prev = first
    for v in voiced[1:]:
        v = int(v)
        if (v - prev) * hop > cfg.end_max_gap:
            break
        last = v
        prev = v
    # Centre of the last voiced analysis window. Using ``(last + 1) * hop + win``
    # overshoots by half a window (~22.5 ms with 10 ms hop / 25 ms window);
    # measured median end error was +24 ms before this correction.
    return max(char_end, min(upper, last * hop + win * 0.5))


# Backwards-compatible thin wrapper (single word, energy recomputed).
def acoustic_end(char_end: float, upper: float, word_start: float, wav,
                 max_ext: float = 0.40, max_initial_gap: float = 0.20,
                 max_gap: float = 0.08, hop: float = 0.01,
                 win: float = 0.025) -> float:
    rms, h = energy_envelope(wav, hop=hop, win=win)
    if rms.size == 0:
        return min(char_end, upper)
    cfg = VadConfig(end_max_ext=max_ext, end_max_initial_gap=max_initial_gap,
                    end_max_gap=max_gap, hop=hop, win=win)
    return vad_end(char_end, upper, word_start, rms, h, win, cfg)


def build_words_from_spans(
    spans,
    words: list[str],
    slices: list[tuple[int, int]],
    frame_seconds: float,
    wav=None,
    refinement: str = "acoustic",
    diagnostics: dict[str, Any] | None = None,
    time_offset: float = 0.0125,
    vad: VadConfig | None = None,
    stats: dict[str, Any] | None = None,
) -> list[WordSpan]:
    """Map CTC token spans to words.

    ``refinement``:
      - ``none``: character span start/end.
      - ``separator``: end at the next separator start.
      - ``acoustic``: VAD onset/offset, bounded by neighbour gap midpoints.
    ``time_offset`` is added to acoustic-mode frame times to correct the
    Wav2Vec2 receptive-field centre (stride-only timestamps are early).
    """
    if diagnostics is None:
        diagnostics = {}
    if vad is None:
        vad = DEFAULT_VAD
    if stats is None:
        stats = {}
    stats.setdefault("vad_start_applied", 0)
    stats.setdefault("vad_end_applied", 0)

    n = len(spans)
    dur = None
    if wav is not None:
        dur = (wav.numel() if torch.is_tensor(wav) else len(wav)) / float(SR)
    rms = hop = win = None
    if refinement == "acoustic" and wav is not None:
        rms, hop = energy_envelope(wav, hop=vad.hop, win=vad.win)
        win = vad.win

    # Raw frame-derived boundaries for every word first, so acoustic bounds can
    # use neighbour character edges rather than already-refined edges.
    raw = []
    sep_id = diagnostics.get("separator_id", None)
    for i, (word, (s, e)) in enumerate(zip(words, slices)):
        if e <= s or s >= len(spans) or e > len(spans):
            raw.append({"bad": True, "word": word})
            continue
        char_start = spans[s].start * frame_seconds
        char_end = spans[e - 1].end * frame_seconds
        has_sep = (e < n) and (sep_id is not None) and (spans[e].token == sep_id)
        sep_start = spans[e].start * frame_seconds if has_sep else None
        next_char_start = spans[slices[i + 1][0]].start * frame_seconds if i + 1 < len(words) else None
        prev_char_end = (spans[slices[i - 1][1] - 1].end * frame_seconds
                         if i > 0 and slices[i - 1][1] > slices[i - 1][0] else None)
        raw.append({
            "bad": False, "word": word, "char_start": char_start,
            "char_end": char_end, "has_sep": has_sep,
            "sep_start": sep_start, "next_char_start": next_char_start,
            "prev_char_end": prev_char_end,
        })

    out: list[WordSpan] = []
    for i, item in enumerate(raw):
        if item.get("bad"):
            out.append(WordSpan(word=item["word"], start=0.0, end=0.0,
                                status="failed", diagnostics={"reason": "bad_slice"}))
            continue
        char_start = item["char_start"]
        char_end = item["char_end"]
        has_sep = item["has_sep"]
        start = char_start
        end = char_end

        if refinement == "none":
            pass
        elif refinement == "separator":
            if has_sep:
                end = max(item["sep_start"], char_end)
        elif refinement == "acoustic":
            off = time_offset
            cs = char_start + off
            ce = char_end + off
            lo = 0.0
            if item["prev_char_end"] is not None:
                lo = (item["prev_char_end"] + off + cs) / 2.0
            hi = (dur if dur is not None else ce + 1.0)
            if item["next_char_start"] is not None:
                hi = (ce + item["next_char_start"] + off) / 2.0
            if rms is not None and rms.size and dur is not None:
                s2 = vad_start(cs, lo, ce, rms, hop, win, vad)
                if s2 < cs - 1e-9:
                    stats["vad_start_applied"] += 1
                start = s2
                e2 = vad_end(ce, hi, start, rms, hop, win, vad)
                if e2 > ce + 1e-9:
                    stats["vad_end_applied"] += 1
                end = e2
            else:
                start, end = cs, ce
        else:
            raise ValueError(f"unknown refinement mode {refinement!r}")

        if dur is not None:
            start = min(max(start, 0.0), dur)
            end = min(end, dur)
        if end <= start:
            end = min(start + frame_seconds, dur if dur is not None else start + frame_seconds)
        score = None
        try:
            toks = spans[slices[i][0]:slices[i][1]]
            score = float(sum(getattr(sp, "score", 0.0) for sp in toks) / max(1, len(toks)))
        except Exception:
            score = None
        out.append(WordSpan(word=item["word"], start=round(start, 3), end=round(end, 3),
                            score=score, index=i, status="ok"))

    # Monotonic clamp: share any residual overlap at the midpoint.
    for i in range(len(out) - 1):
        if out[i].end > out[i + 1].start:
            mid = (out[i].end + out[i + 1].start) / 2.0
            out[i].end = round(mid, 3)
            out[i + 1].start = round(mid, 3)
    return out
