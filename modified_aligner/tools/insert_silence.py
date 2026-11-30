"""Insert pauses into Hindi audio at word boundaries found by the aligner.

The aligner gives the boundary *region*; this tool snaps the cut to the local
RMS minimum (and a nearby zero crossing) so it does not cut mid-phone. It never
removes audio: the original samples are preserved and silence is inserted.

Modes:
  fixed     insert ``pause`` seconds at every selected inter-word boundary.
  min_gap   insert only enough to make the gap at least ``min_gap`` seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aligner.vakyansh import VakyanshAligner  # noqa: E402
from src.schema import Transcript, WordSpan  # noqa: E402


def read_native(path: Path):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    info = sf.info(str(path))
    return data, sr, info


def rms_envelope(mono: np.ndarray, sr: int, hop_s: float = 0.005,
                 win_s: float = 0.025) -> tuple[np.ndarray, float]:
    h = max(1, int(round(hop_s * sr)))
    w = max(1, int(round(win_s * sr)))
    if len(mono) < w:
        return np.zeros(0, dtype=np.float64), hop_s
    frames = np.lib.stride_tricks.sliding_window_view(mono, w)[::h]
    return np.sqrt((frames ** 2).mean(axis=1)), hop_s


def energy_threshold(rms: np.ndarray, floor: float = 1e-4) -> float:
    if rms.size == 0:
        return floor
    return max(float(np.percentile(rms, 20)) * 3.0,
               float(np.percentile(rms, 95)) * 0.02, floor)


def zero_crossing(mono: np.ndarray, idx: int, radius: int) -> int:
    """Sample near ``idx`` with the smallest absolute amplitude."""
    lo = max(0, idx - radius)
    hi = min(len(mono), idx + radius + 1)
    if hi <= lo:
        return idx
    seg = np.abs(mono[lo:hi])
    return lo + int(np.argmin(seg))


def choose_boundary(rms: np.ndarray, hop: float, lo: float, hi: float,
                    thr: float, skip_voiced: bool):
    """Return (time, min_rms, skipped_reason)."""
    if rms.size == 0 or hi <= lo:
        return (lo + hi) / 2.0, float("nan"), None
    ia = max(0, int(round(lo / hop)))
    ib = min(len(rms), int(round(hi / hop)) + 1)
    if ib <= ia:
        return (lo + hi) / 2.0, float("nan"), None
    seg = rms[ia:ib]
    j = int(np.argmin(seg))
    t = (ia + j) * hop
    min_rms = float(seg[j])
    if skip_voiced and min_rms > thr:
        return t, min_rms, "no_low_energy_valley"
    return t, min_rms, None


def apply_fades(audio: np.ndarray, points: list[int], sr: int, fade_ms: float) -> None:
    fade = int(round(fade_ms * sr / 1000.0))
    if fade <= 1:
        return
    n = audio.shape[0]
    for p in points:
        a = max(0, p - fade)
        b = min(n, p + fade)
        if p - a >= 2:
            ramp = np.linspace(1.0, 0.0, p - a, endpoint=False, dtype=np.float32)
            audio[a:p] *= ramp[:, None]
        if b - p >= 2:
            ramp = np.linspace(0.0, 1.0, b - p, endpoint=True, dtype=np.float32)
            audio[p:b] *= ramp[:, None]


def insert_pauses(
    audio: np.ndarray,
    sr: int,
    words: list[WordSpan],
    *,
    mode: str = "fixed",
    pause: float = 0.25,
    min_gap: float = 0.30,
    fade_ms: float = 5.0,
    search_margin: float = 0.04,
    skip_voiced: bool = True,
    skip_fallback: bool = True,
    sentence_pause: float = 0.0,
) -> tuple[np.ndarray, list[dict], list[dict], list[dict]]:
    """Return (output audio, remapped words, insertions, skipped)."""
    if mode not in ("fixed", "min_gap"):
        raise ValueError(f"unknown mode {mode!r}")
    if audio.size == 0:
        raise ValueError("empty audio")
    audio = np.asarray(audio, dtype=np.float32).copy()
    if audio.ndim == 1:
        audio = audio[:, None]
    mono = audio.mean(axis=1).astype(np.float64)
    dur = len(mono) / sr
    rms, hop = rms_envelope(mono, sr)
    thr = energy_threshold(rms)

    insertions: list[dict] = []
    skipped: list[dict] = []
    for i in range(len(words) - 1):
        left, right = words[i], words[i + 1]
        if skip_fallback and (left.status != "ok" or right.status != "ok"):
            skipped.append({"after": i, "reason": "fallback_neighbour"})
            continue
        gap = max(0.0, right.start - left.end)
        need = pause if mode == "fixed" else max(0.0, min_gap - gap)
        if sentence_pause > 0 and left.word and left.word[-1] in "।?!.":
            need += sentence_pause
        if need <= 1e-4:
            skipped.append({"after": i, "reason": "gap_already_large"})
            continue

        lo = max(0.0, min(left.end, right.start) - search_margin)
        hi = min(dur, max(left.end, right.start) + search_margin)
        if hi <= lo:
            lo = hi = (left.end + right.start) / 2.0
        t, min_rms, why = choose_boundary(rms, hop, lo, hi, thr, skip_voiced)
        if why:
            skipped.append({"after": i, "reason": why,
                            "min_rms": round(min_rms, 6)})
            continue

        idx = int(round(t * sr))
        idx = zero_crossing(mono, idx, max(1, int(round(0.005 * sr))))
        idx = min(max(1, idx), len(mono) - 1)
        insertions.append({
            "after": i, "before": i + 1, "sample": idx, "time": idx / sr,
            "seconds": need, "min_rms": min_rms,
        })

    if not insertions:
        out = audio.copy()
    else:
        apply_fades(audio, [x["sample"] for x in insertions], sr, fade_ms)
        segs = []
        cursor = 0
        for ins in sorted(insertions, key=lambda x: x["sample"]):
            p = ins["sample"]
            if p <= cursor:
                continue
            segs.append(audio[cursor:p])
            n_sil = max(1, int(round(ins["seconds"] * sr)))
            segs.append(np.zeros((n_sil, audio.shape[1]), dtype=np.float32))
            cursor = p
        segs.append(audio[cursor:])
        out = np.concatenate(segs, axis=0)

    inserted = sorted(insertions, key=lambda x: x["sample"])
    cum = []
    total = 0
    for ins in inserted:
        total += max(1, int(round(ins["seconds"] * sr)))
        cum.append((ins["sample"], total))

    remapped = []
    for w in words:
        start_s = int(round(w.start * sr))
        shift = 0
        for p, t in cum:
            if p <= start_s:
                shift = t
        remapped.append({
            "w": w.word,
            "start": round((w.start * sr + shift) / sr, 3),
            "end": round((w.end * sr + shift) / sr, 3),
            "status": w.status,
        })
    return out, remapped, insertions, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", default=None)
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--mode", choices=["fixed", "min_gap"], default="fixed")
    ap.add_argument("--pause", type=float, default=0.25)
    ap.add_argument("--min-gap", type=float, default=0.30)
    ap.add_argument("--fade-ms", type=float, default=5.0)
    ap.add_argument("--search-margin", type=float, default=0.04)
    ap.add_argument("--skip-voiced", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--skip-fallback", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sentence-pause", type=float, default=0.0)
    ap.add_argument("--device", default="cuda" if _cuda() else "cpu")
    ap.add_argument("--model-id", default="Harveenchadha/vakyansh-wav2vec2-hindi-him-4200")
    ap.add_argument("--refinement", default="acoustic",
                    choices=["none", "separator", "acoustic"])
    ap.add_argument("--out-audio", required=True)
    ap.add_argument("--out-words", default=None)
    args = ap.parse_args()

    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8").strip()
    elif args.text:
        text = args.text
    else:
        raise SystemExit("provide --text or --text-file")

    audio_path = Path(args.audio)
    audio, sr, info = read_native(audio_path)
    if audio.size == 0:
        raise SystemExit(f"empty audio: {audio_path}")
    dur = len(audio) / sr

    aligner = VakyanshAligner(model_id=args.model_id, refinement=args.refinement,
                              device=args.device)
    aligner.load(args.device)
    alignment = aligner.align(audio_path, Transcript(text=text))
    if alignment.status == "failed" or len(alignment.words) != len(text.split()):
        raise SystemExit(
            f"alignment unusable: status={alignment.status} reason={alignment.reason} "
            f"words={len(alignment.words)}/{len(text.split())}"
        )

    out, remapped, insertions, skipped = insert_pauses(
        audio, sr, alignment.words, mode=args.mode, pause=args.pause,
        min_gap=args.min_gap, fade_ms=args.fade_ms,
        search_margin=args.search_margin, skip_voiced=args.skip_voiced,
        skip_fallback=args.skip_fallback, sentence_pause=args.sentence_pause,
    )

    out_path = Path(args.out_audio)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subtype = info.subtype if info.subtype in (
        "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE") else "PCM_16"
    sf.write(str(out_path), out, sr, subtype=subtype)

    added = sum(x["seconds"] for x in insertions)
    if args.out_words:
        payload = {
            "audio": str(out_path),
            "source_audio": str(audio_path),
            "sample_rate": sr,
            "input_duration": round(dur, 3),
            "output_duration": round(len(out) / sr, 3),
            "insertions": len(insertions),
            "added_seconds": round(added, 3),
            "skipped": skipped,
            "words": remapped,
            "details": [{k: v for k, v in x.items() if k != "sample"}
                        for x in insertions],
        }
        Path(args.out_words).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                        encoding="utf-8")

    print(json.dumps({
        "status": alignment.status,
        "words": len(alignment.words),
        "insertions": len(insertions),
        "skipped": len(skipped),
        "added_seconds": round(added, 3),
        "input_duration": round(dur, 3),
        "output_duration": round(len(out) / sr, 3),
        "out_audio": str(out_path),
    }, ensure_ascii=False))


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
