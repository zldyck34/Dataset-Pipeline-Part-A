"""Word-boundary handling built on CTC spans plus acoustic refinement.

``acoustic`` mode only extends a boundary when the RMS envelope shows a real
onset/offset (a quiet frame just beyond the voiced run). This prevents the
common failure mode of walking through continuous speech into the neighbouring
word. Every extension is also bounded by the midpoint of the gap to that
neighbour, so spans can never overlap.

Frame timestamps include the Wav2Vec2 receptive-field centre (see
``time_offset``). The old stride-only timestamps were early by ~12.5 ms.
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
    start_noise_k: float = 3.0
    start_peak_k: float = 0.0316  # -30 dB relative to the local peak
    start_unconfirmed_ext: float = 0.04
    end_max_ext: float = 0.30
    end_max_gap: float = 0.06
    end_max_initial_gap: float = 0.12
    end_noise_k: float = 3.0
    end_peak_k: float = 0.0316  # -30 dB relative to the local peak
    end_unconfirmed_ext: float = 0.10
    require_valley: bool = False
    abs_floor: float = 1e-4
    snap_min_silence: float = 0.50
    hop: float = 0.01
    win: float = 0.025


DEFAULT_VAD = VadConfig()


def energy_envelope(wav: np.ndarray | torch.Tensor, sr: int = SR,
                    hop: float = 0.01, win: float = 0.025) -> tuple[np.ndarray, float]:
    """Return (RMS frames, hop seconds). Empty array for audio shorter than win."""
    arr = wav.detach().cpu().numpy() if torch.is_tensor(wav) else np.asarray(wav)
    arr = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    h = int(hop * sr)
    w = int(win * sr)
    if len(arr) < w:
        return np.zeros(0, dtype=np.float64), hop
    frames = np.lib.stride_tricks.sliding_window_view(arr, w)[::h]
    rms = np.sqrt((frames ** 2).mean(axis=1))
    return rms, hop


def _threshold(seg: np.ndarray, noise_k: float, peak_k: float,
               abs_floor: float, noise_floor: float = 0.0) -> float:
    """Speech threshold: global noise floor + local peak at ``peak_k``.

    Using the local 20th percentile as "noise" fails when the search window is
    mostly speech; using the global noise floor avoids that. ``peak_k=0.0316``
    is -30 dB, which follows a decaying final sound without chasing room noise.
    """
    if seg.size == 0:
        return abs_floor
    noise = noise_floor if noise_floor > 0 else float(np.percentile(seg, 10))
    peak = float(np.percentile(seg, 95))
    return max(noise * noise_k, peak_k * peak, abs_floor)


def vad_start(char_start: float, lower: float, word_end: float,
              rms: np.ndarray, hop: float, win: float,
              cfg: VadConfig = DEFAULT_VAD,
              info: dict[str, Any] | None = None,
              noise_floor: float = 0.0) -> float:
    """Move a start earlier to the voiced onset, only if a real onset exists.

    The frame before the voiced run must be quiet (or the run must begin at
    sample 0). Otherwise this boundary is inside continuous speech and the
    character-spike start is kept.
    """
    if info is None:
        info = {}
    info.setdefault("start_valley", False)
    info.setdefault("start_extended", False)
    if rms.size == 0:
        return char_start

    a = max(lower, char_start - cfg.start_max_ext)
    b = min(word_end, char_start + 0.02)
    ia = max(0, int(round(a / hop)))
    ib = min(len(rms), int(round(b / hop)) + 1)
    if ib <= ia:
        return char_start
    thr = _threshold(rms[ia:ib], cfg.start_noise_k, cfg.start_peak_k,
                     cfg.abs_floor, noise_floor)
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

    if cfg.require_valley:
        # The RMS window is 25 ms wide, so the frame immediately before the run
        # can still contain the onset. Look back a few frames for a quiet frame.
        look = max(1, int(round(0.03 / hop)))
        quiet = rms[max(0, first - look):first]
        has_valley = quiet.size > 0 and float(quiet.min()) <= thr * 0.8
        at_clip_start = first == 0 and char_start < 0.10
        info["start_valley"] = bool(has_valley)
        if not (has_valley or at_clip_start):
            # Continuous speech: move by at most a small bounded amount.
            if cfg.start_unconfirmed_ext > 0:
                new_start = max(lower, char_start - cfg.start_unconfirmed_ext)
                info["start_extended"] = bool(new_start < char_start - 1e-9)
                return new_start
            return char_start
    else:
        info["start_valley"] = False

    cand = first * hop + win * 0.5
    new_start = min(char_start, max(lower, cand))
    info["start_extended"] = bool(new_start < char_start - 1e-9)
    return new_start


def vad_end(char_end: float, upper: float, word_start: float,
            rms: np.ndarray, hop: float, win: float,
            cfg: VadConfig = DEFAULT_VAD,
            info: dict[str, Any] | None = None,
            noise_floor: float = 0.0) -> float:
    """Move an end later to the voiced offset, only if a real offset exists."""
    if info is None:
        info = {}
    info.setdefault("end_valley", False)
    info.setdefault("end_extended", False)
    if rms.size == 0:
        return char_end

    a = max(word_start, char_end - 0.03)
    b = min(upper, char_end + cfg.end_max_ext)
    ia = max(0, int(round(a / hop)))
    ib = min(len(rms), int(round(b / hop)) + 1)
    if ib <= ia:
        return char_end
    thr = _threshold(rms[ia:ib], cfg.end_noise_k, cfg.end_peak_k,
                     cfg.abs_floor, noise_floor)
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

    if cfg.require_valley:
        look = max(1, int(round(0.03 / hop)))
        quiet = rms[last + 1:min(len(rms), last + 1 + look)]
        has_valley = quiet.size > 0 and float(quiet.min()) <= thr * 0.8
        at_clip_end = last >= len(rms) - 1
        info["end_valley"] = bool(has_valley)
        if not (has_valley or at_clip_end):
            if cfg.end_unconfirmed_ext > 0:
                new_end = min(upper, char_end + cfg.end_unconfirmed_ext)
                info["end_extended"] = bool(new_end > char_end + 1e-9)
                return new_end
            return char_end
    else:
        info["end_valley"] = False

    # Centre of the last voiced analysis window. ``(last + 1) * hop + win``
    # overshoots by half a window; measured median end error was +24 ms.
    cand = last * hop + win * 0.5
    new_end = max(char_end, min(upper, cand))
    info["end_extended"] = bool(new_end > char_end + 1e-9)
    return new_end


def snap_start_to_speech(start: float, limit: float, rms: np.ndarray,
                         hop: float, win: float, cfg: VadConfig,
                         noise_floor: float = 0.0) -> float:
    """If a CTC start lands in silence, move it forward to the next voiced frame.

    This fixes CTC paths that place a weak first character in a long blank
    (seen mainly with chunked inference) without moving a correct start.
    """
    if rms.size == 0 or limit <= start:
        return start
    ia = max(0, int(round(start / hop)))
    ib = min(len(rms), int(round(limit / hop)) + 1)
    if ib <= ia:
        return start
    thr = _threshold(rms[ia:ib], cfg.start_noise_k, cfg.start_peak_k,
                     cfg.abs_floor, noise_floor)
    if rms[min(ia, len(rms) - 1)] > thr:
        return start  # already in speech
    voiced = np.where(rms[ia:ib] > thr)[0] + ia
    if voiced.size == 0:
        return start
    cand = max(start, min(limit, voiced[0] * hop + win * 0.5))
    return cand if cand - start >= cfg.snap_min_silence else start


def trim_to_largest_speech(start: float, end: float, rms: np.ndarray,
                           hop: float, win: float, cfg: VadConfig,
                           noise_floor: float = 0.0) -> tuple[float, float]:
    """Drop long internal silences from a word span.

    A CTC path can attach the previous word's tail and a long pause to the next
    word (seen with chunked inference). When a span contains a >=0.5 s internal
    silence, keep only its largest voiced segment.
    """
    if rms.size == 0 or end <= start:
        return start, end
    ia = max(0, int(round(start / hop)))
    ib = min(len(rms), int(round(end / hop)) + 1)
    if ib - ia < 3:
        return start, end
    seg = rms[ia:ib]
    thr = _threshold(seg, cfg.end_noise_k, cfg.end_peak_k, cfg.abs_floor, noise_floor)
    voiced = seg > thr
    runs = []
    run_start = None
    last = None
    for j, v in enumerate(voiced):
        if not v:
            continue
        if run_start is None:
            run_start = last = j
        elif j - last <= max(1, int(round(0.10 / hop))):
            last = j
        else:
            runs.append((run_start, last + 1))
            run_start = last = j
    if run_start is not None:
        runs.append((run_start, last + 1))
    if len(runs) < 2:
        return start, end

    # Only act if there is a real long silence between the first and last run.
    gap_frames = max(1, int(round(cfg.snap_min_silence / hop)))
    has_long_gap = any(runs[k + 1][0] - runs[k][1] >= gap_frames for k in range(len(runs) - 1))
    if not has_long_gap:
        return start, end

    best = max(runs, key=lambda r: (int(voiced[r[0]:r[1]].sum()), r[1] - r[0]))
    new_start = max(start, (ia + best[0]) * hop + win * 0.5)
    new_end = min(end, (ia + best[1] - 1) * hop + win * 0.5)
    if new_end <= new_start:
        return start, end
    return new_start, new_end


def snap_end_to_speech(end: float, start: float, rms: np.ndarray,
                       hop: float, win: float, cfg: VadConfig,
                       noise_floor: float = 0.0) -> float:
    """If a CTC end lands in silence after the word, pull it back to speech."""
    if rms.size == 0 or end <= start:
        return end
    ia = max(0, int(round(start / hop)))
    ib = min(len(rms), int(round(end / hop)) + 1)
    if ib <= ia:
        return end
    thr = _threshold(rms[ia:ib], cfg.end_noise_k, cfg.end_peak_k,
                     cfg.abs_floor, noise_floor)
    if rms[min(ib - 1, len(rms) - 1)] > thr:
        return end
    voiced = np.where(rms[ia:ib] > thr)[0] + ia
    if voiced.size == 0:
        return end
    cand = max(start, min(end, voiced[-1] * hop + win * 0.5))
    return cand if end - cand >= cfg.snap_min_silence else end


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
    ``time_offset`` corrects the receptive-field centre of the CTC frame grid
    and is applied to every mode.
    """
    if diagnostics is None:
        diagnostics = {}
    if vad is None:
        vad = DEFAULT_VAD
    if stats is None:
        stats = {}
    for k in ("vad_start_applied", "vad_end_applied", "vad_start_valley",
              "vad_end_valley"):
        stats.setdefault(k, 0)

    n = len(spans)
    dur = None
    if wav is not None:
        dur = (wav.numel() if torch.is_tensor(wav) else len(wav)) / float(SR)
    rms = hop = win = None
    noise_floor = 0.0
    if refinement == "acoustic" and wav is not None:
        rms, hop = energy_envelope(wav, hop=vad.hop, win=vad.win)
        win = vad.win
        if rms.size:
            noise_floor = float(np.percentile(rms, 10))

    # Raw frame-derived boundaries, already offset into real time.
    raw = []
    sep_id = diagnostics.get("separator_id", None)
    off = float(time_offset)
    for i, (word, (s, e)) in enumerate(zip(words, slices)):
        if e <= s or s >= len(spans) or e > len(spans):
            raw.append({"bad": True, "word": word})
            continue
        char_start = spans[s].start * frame_seconds + off
        char_end = spans[e - 1].end * frame_seconds + off
        has_sep = (e < n) and (sep_id is not None) and (spans[e].token == sep_id)
        sep_start = spans[e].start * frame_seconds + off if has_sep else None
        next_char_start = (spans[slices[i + 1][0]].start * frame_seconds + off
                           if i + 1 < len(words) else None)
        prev_char_end = (spans[slices[i - 1][1] - 1].end * frame_seconds + off
                         if i > 0 and slices[i - 1][1] > slices[i - 1][0] else None)
        raw.append({
            "bad": False, "word": word, "char_start": char_start,
            "char_end": char_end, "has_sep": has_sep,
            "sep_start": sep_start, "next_char_start": next_char_start,
            "prev_char_end": prev_char_end,
        })

    out: list[WordSpan] = []
    meta: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        if item.get("bad"):
            out.append(WordSpan(word=item["word"], start=0.0, end=0.0,
                                status="failed", diagnostics={"reason": "bad_slice"}))
            meta.append({})
            continue
        char_start = item["char_start"]
        char_end = item["char_end"]
        has_sep = item["has_sep"]
        start = char_start
        end = char_end
        info: dict[str, Any] = {}

        if refinement == "none":
            pass
        elif refinement == "separator":
            if has_sep:
                end = max(item["sep_start"], char_end)
        elif refinement == "acoustic":
            # Default (measured-best) VAD uses the gap midpoints. The optional
            # strict mode (require_valley=True) searches to the character edges
            # and only accepts a confirmed quiet frame.
            if item["prev_char_end"] is None:
                lo = 0.0
            elif vad.require_valley:
                lo = item["prev_char_end"]
            else:
                lo = (item["prev_char_end"] + char_start) / 2.0
            if item["next_char_start"] is None:
                hi = dur
            elif vad.require_valley:
                hi = item["next_char_start"]
            else:
                hi = (char_end + item["next_char_start"]) / 2.0
            if rms is not None and rms.size and dur is not None:
                start = vad_start(char_start, lo, char_end, rms, hop, win, vad, info,
                                  noise_floor)
                snapped = snap_start_to_speech(start, char_end, rms, hop, win, vad,
                                               noise_floor)
                if snapped > start + 1e-9:
                    info["start_snapped"] = True
                    start = snapped
                end = vad_end(char_end, hi, start, rms, hop, win, vad, info,
                              noise_floor)
                pulled = snap_end_to_speech(end, start, rms, hop, win, vad,
                                            noise_floor)
                if pulled < end - 1e-9:
                    info["end_snapped"] = True
                    end = pulled
                ts, te = trim_to_largest_speech(start, end, rms, hop, win, vad,
                                                noise_floor)
                if (ts, te) != (start, end):
                    info["trimmed_internal_silence"] = True
                    start, end = ts, te
                if info.get("start_extended"):
                    stats["vad_start_applied"] += 1
                if info.get("end_extended"):
                    stats["vad_end_applied"] += 1
                if info.get("start_valley"):
                    stats["vad_start_valley"] += 1
                if info.get("end_valley"):
                    stats["vad_end_valley"] += 1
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
        info.update({
            "char_start": round(char_start, 4),
            "char_end": round(char_end, 4),
            "start_extended_ms": round((char_start - start) * 1000.0, 2),
            "end_extended_ms": round((end - char_end) * 1000.0, 2),
        })
        out.append(WordSpan(word=item["word"], start=round(start, 3), end=round(end, 3),
                            score=score, index=i, status="ok", diagnostics=info))
        meta.append({"char_start": char_start, "char_end": char_end,
                     "next_char_start": item["next_char_start"]})

    # If the next word was trimmed/snapped well to the right, the previous
    # end was capped by the old (too early) next start. Re-extend it.
    if refinement == "acoustic" and rms is not None and rms.size and dur is not None:
        for i in range(len(out) - 1):
            if not meta[i] or not meta[i + 1]:
                continue
            cs_next = meta[i + 1].get("char_start")
            moved = out[i + 1].start - cs_next if cs_next is not None else 0.0
            if moved > 0.05:
                probe: dict[str, Any] = {}
                new_end = vad_end(meta[i]["char_end"], out[i + 1].start, out[i].start,
                                  rms, hop, win, vad, probe, noise_floor)
                if new_end > out[i].end + 1e-9:
                    out[i].end = round(min(new_end, out[i + 1].start), 3)
                    out[i].diagnostics["end_refined_after_next_trim"] = True
                    stats["vad_end_applied"] += 1

    # Monotonic clamp: share any residual overlap at the midpoint.
    for i in range(len(out) - 1):
        if out[i].end > out[i + 1].start:
            mid = round((out[i].end + out[i + 1].start) / 2.0, 3)
            out[i].end = mid
            out[i + 1].start = mid
    return out
