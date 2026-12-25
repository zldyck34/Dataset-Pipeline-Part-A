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


@dataclass
class SpeechEnvelope:
    """Loudness of the clip over time, used to find where speech really starts and stops."""

    rms: np.ndarray
    hop: float
    win: float
    noise_floor: float


@dataclass
class CtcTiming:
    """Where the model placed a word, in seconds, and its neighbours' edges."""

    start: float
    end: float
    separator_start: float | None
    previous_end: float | None
    next_start: float | None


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
    vad = vad or DEFAULT_VAD
    if stats is None:
        stats = {}
    for key in ("vad_start_applied", "vad_end_applied", "vad_start_valley", "vad_end_valley"):
        stats.setdefault(key, 0)

    duration = None
    if wav is not None:
        duration = (wav.numel() if torch.is_tensor(wav) else len(wav)) / float(SR)
    speech = _measure_speech(wav, vad) if refinement == "acoustic" and wav is not None else None

    separator_id = (diagnostics or {}).get("separator_id")
    timings = _ctc_timings(spans, slices[:len(words)], frame_seconds, float(time_offset), separator_id)

    out: list[WordSpan] = []
    for i, (word, timing) in enumerate(zip(words, timings)):
        if timing is None:
            out.append(WordSpan(word=word, start=0.0, end=0.0, status="failed",
                                diagnostics={"reason": "bad_slice"}))
            continue
        info: dict[str, Any] = {}
        start, end = _refine(timing, refinement, speech, duration, vad, info, stats)
        if duration is not None:
            start = min(max(start, 0.0), duration)
            end = min(end, duration)
        if end <= start:
            end = start + frame_seconds if duration is None else min(start + frame_seconds, duration)
        info.update({
            "char_start": round(timing.start, 4),
            "char_end": round(timing.end, 4),
            "start_extended_ms": round((timing.start - start) * 1000.0, 2),
            "end_extended_ms": round((end - timing.end) * 1000.0, 2),
        })
        out.append(WordSpan(word=word, start=round(start, 3), end=round(end, 3),
                            score=_mean_score(spans[slices[i][0]:slices[i][1]]),
                            index=i, status="ok", diagnostics=info))

    if speech is not None:
        _extend_ends_into_freed_gaps(out, timings, speech, vad, stats)
    _split_overlaps(out)
    return out


def _measure_speech(wav, vad: VadConfig) -> SpeechEnvelope | None:
    """None if the clip is shorter than one analysis window."""
    rms, hop = energy_envelope(wav, hop=vad.hop, win=vad.win)
    if not rms.size:
        return None
    return SpeechEnvelope(rms, hop, vad.win, noise_floor=float(np.percentile(rms, 10)))


def _ctc_timings(spans, slices, frame_seconds: float, offset: float, separator_id: int | None) -> list[CtcTiming | None]:
    """Convert each word's token range to seconds. None marks a range that does not fit the spans."""
    n = len(spans)

    def seconds(frame: int) -> float:
        return frame * frame_seconds + offset

    timings: list[CtcTiming | None] = []
    for i, (first, stop) in enumerate(slices):
        if stop <= first or first >= n or stop > n:
            timings.append(None)
            continue
        followed_by_separator = stop < n and separator_id is not None and spans[stop].token == separator_id
        has_previous = i > 0 and slices[i - 1][1] > slices[i - 1][0]
        timings.append(CtcTiming(
            start=seconds(spans[first].start),
            end=seconds(spans[stop - 1].end),
            separator_start=seconds(spans[stop].start) if followed_by_separator else None,
            previous_end=seconds(spans[slices[i - 1][1] - 1].end) if has_previous else None,
            next_start=seconds(spans[slices[i + 1][0]].start) if i + 1 < len(slices) else None,
        ))
    return timings


def _refine(timing: CtcTiming, refinement: str, speech: SpeechEnvelope | None, duration: float | None,
            vad: VadConfig, info: dict[str, Any], stats: dict[str, Any]) -> tuple[float, float]:
    if refinement == "none":
        return timing.start, timing.end
    if refinement == "separator":
        if timing.separator_start is None:
            return timing.start, timing.end
        return timing.start, max(timing.separator_start, timing.end)
    if refinement == "acoustic":
        if speech is None:
            return timing.start, timing.end
        return _refine_with_audio(timing, speech, duration, vad, info, stats)
    raise ValueError(f"unknown refinement mode {refinement!r}")


def _refine_with_audio(timing: CtcTiming, speech: SpeechEnvelope, duration: float,
                       vad: VadConfig, info: dict[str, Any], stats: dict[str, Any]) -> tuple[float, float]:
    """Move a word's edges to where the sound starts and stops, without entering its neighbours."""
    lowest, highest = _search_limits(timing, duration, vad)
    envelope = (speech.rms, speech.hop, speech.win, vad)

    start = vad_start(timing.start, lowest, timing.end, *envelope, info, speech.noise_floor)
    snapped = snap_start_to_speech(start, timing.end, *envelope, speech.noise_floor)
    if snapped > start + 1e-9:
        info["start_snapped"] = True
        start = snapped

    end = vad_end(timing.end, highest, start, *envelope, info, speech.noise_floor)
    pulled = snap_end_to_speech(end, start, *envelope, speech.noise_floor)
    if pulled < end - 1e-9:
        info["end_snapped"] = True
        end = pulled

    trimmed = trim_to_largest_speech(start, end, *envelope, speech.noise_floor)
    if trimmed != (start, end):
        info["trimmed_internal_silence"] = True
        start, end = trimmed

    for flag, counter in (("start_extended", "vad_start_applied"), ("end_extended", "vad_end_applied"),
                          ("start_valley", "vad_start_valley"), ("end_valley", "vad_end_valley")):
        if info.get(flag):
            stats[counter] += 1
    return start, end


def _search_limits(timing: CtcTiming, duration: float, vad: VadConfig) -> tuple[float, float]:
    """How far the edges may move.

    The default (measured best) is the middle of the gap to each neighbour. The strict mode
    (require_valley) may search up to the neighbour, because it only accepts a confirmed quiet frame.
    """
    lowest = 0.0
    if timing.previous_end is not None:
        lowest = timing.previous_end if vad.require_valley else (timing.previous_end + timing.start) / 2.0
    highest = duration
    if timing.next_start is not None:
        highest = timing.next_start if vad.require_valley else (timing.end + timing.next_start) / 2.0
    return lowest, highest


def _mean_score(tokens) -> float | None:
    try:
        return float(sum(getattr(sp, "score", 0.0) for sp in tokens) / max(1, len(tokens)))
    except Exception:
        return None


def _extend_ends_into_freed_gaps(words: list[WordSpan], timings: list[CtcTiming | None],
                                 speech: SpeechEnvelope, vad: VadConfig, stats: dict[str, Any]) -> None:
    """Re-check a word's end if the next word's start moved well to the right.

    The end was limited by that start before it moved, so it may have been cut short.
    """
    for i in range(len(words) - 1):
        if timings[i] is None or timings[i + 1] is None:
            continue
        if words[i + 1].start - timings[i + 1].start <= 0.05:
            continue
        end = vad_end(timings[i].end, words[i + 1].start, words[i].start,
                      speech.rms, speech.hop, speech.win, vad, noise_floor=speech.noise_floor)
        if end > words[i].end + 1e-9:
            words[i].end = round(min(end, words[i + 1].start), 3)
            words[i].diagnostics["end_refined_after_next_trim"] = True
            stats["vad_end_applied"] += 1


def _split_overlaps(words: list[WordSpan]) -> None:
    """If two words still overlap, make them meet in the middle."""
    for current, following in zip(words, words[1:]):
        if current.end > following.start:
            middle = round((current.end + following.start) / 2.0, 3)
            current.end = middle
            following.start = middle
