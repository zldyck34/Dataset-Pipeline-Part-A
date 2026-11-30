"""Experiment: constant vs acoustic (energy-onset) start refinement.

Runs on a saved prediction JSONL plus the clip WAVs, so the CTC model is not
re-run. Bounds every extension by the midpoint of the gap to the neighbour.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf

from eval_alignment import load_gold, load_preds

SR = 16000


def envelope(wav: np.ndarray, hop: float = 0.01, win: float = 0.025):
    h, w = int(hop * SR), int(win * SR)
    if len(wav) < w:
        return np.zeros(0), hop, win
    frames = np.lib.stride_tricks.sliding_window_view(wav, w)[::h]
    return np.sqrt((frames ** 2).mean(axis=1)), hop, win


def vad_start(char_start, lower, word_end, rms, hop, win,
              max_ext=0.12, max_gap=0.06, max_initial_gap=0.08):
    if rms.size == 0:
        return char_start
    noise, peak = np.percentile(rms, 10), np.percentile(rms, 95)
    thr = max(noise * 3.5, 0.02 * peak, 1e-4)
    a = max(lower, char_start - max_ext)
    b = min(word_end, char_start + 0.02)
    ia = max(0, int(round(a / hop)))
    ib = min(len(rms), int(round(b / hop)) + 1)
    if ib <= ia:
        return char_start
    voiced = np.where(rms[ia:ib] > thr)[0] + ia
    if voiced.size == 0:
        return char_start
    # voiced run that connects to the character region
    last = int(voiced[-1])
    if char_start - last * hop > max_initial_gap:
        return char_start
    first = last
    prev = last
    for v in voiced[::-1]:
        v = int(v)
        if (prev - v) * hop > max_gap:
            break
        first = v
        prev = v
    cand = first * hop + win * 0.5
    return min(char_start, max(lower, cand))


def evaluate(gold, preds, audio_dir, config):
    se, ee, ious = [], [], []
    for clip, gwords in gold.items():
        pred = preds.get(clip)
        if not pred or not pred.get("words"):
            continue
        wav_path = Path(audio_dir) / f"{clip}.wav"
        wav, sr = sf.read(str(wav_path), dtype="float32")
        if sr != SR:
            raise SystemExit(f"{wav_path}: expected {SR} Hz, got {sr}")
        rms, hop, win = envelope(wav)
        dur = len(wav) / SR
        base = [(float(w["start"]), float(w["end"])) for w in pred["words"]]
        out = []
        off = config["offset_ms"] / 1000.0
        for i, (s0, e0) in enumerate(base):
            s, e = s0 + off, e0 + off
            lo = 0.0 if i == 0 else ((base[i - 1][1] + off) + s) / 2.0
            hi = dur if i + 1 == len(base) else (e + (base[i + 1][0] + off)) / 2.0
            if config["mode"] == "baseline":
                s2 = s
            elif config["mode"] == "constant":
                s2 = s - config["pad_start_ms"] / 1000.0
            else:
                s2 = vad_start(s, lo, e, rms, hop, win,
                               max_ext=config["max_ext_ms"] / 1000.0,
                               max_gap=config["max_gap_ms"] / 1000.0)
            s2 = max(lo, s2)
            e2 = min(hi, e + config["pad_end_ms"] / 1000.0)
            if e2 <= s2:
                e2 = s2 + 0.001
            out.append((s2, e2))
        for (ps, pe), g in zip(out, gwords):
            se.append((ps - g["start"]) * 1000.0)
            ee.append((pe - g["end"]) * 1000.0)
            inter = max(0.0, min(pe, g["end"]) - max(ps, g["start"]))
            union = max(pe, g["end"]) - min(ps, g["start"])
            ious.append(inter / union if union > 0 else 0.0)

    def mae(v): return statistics.fmean(abs(x) for x in v)
    return {
        "start_mae": mae(se), "end_mae": mae(ee),
        "start_bias": statistics.fmean(se), "end_bias": statistics.fmean(ee),
        "iou": statistics.fmean(ious),
        "w20s": 100 * sum(abs(x) <= 20 for x in se) / len(se),
        "w50s": 100 * sum(abs(x) <= 50 for x in se) / len(se),
        "w50e": 100 * sum(abs(x) <= 50 for x in ee) / len(ee),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--audio-dir", default="tests/data")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gold = load_gold(Path(args.gold))
    preds = load_preds(Path(args.preds))

    configs = [{"mode": "baseline", "offset_ms": 0, "pad_start_ms": 0,
                "pad_end_ms": 0, "max_ext_ms": 0, "max_gap_ms": 0}]
    for off in (0, 12.5):
        for ps in (0, 12, 20, 24, 30):
            configs.append({"mode": "constant", "offset_ms": off, "pad_start_ms": ps,
                            "pad_end_ms": 0, "max_ext_ms": 0, "max_gap_ms": 0})
        for ext in (50, 80, 120, 160):
            for gap in (40, 60, 90):
                configs.append({"mode": "vad", "offset_ms": off, "pad_start_ms": 0,
                                "pad_end_ms": 0, "max_ext_ms": ext, "max_gap_ms": gap})
    rows = []
    for c in configs:
        r = evaluate(gold, preds, args.audio_dir, c)
        r.update(c)
        rows.append(r)
    rows.sort(key=lambda r: 0.5 * (r["start_mae"] + r["end_mae"]))
    print(f"{'mode':9s} {'off':>5s} {'ps':>3s} {'ext':>4s} {'gap':>4s} "
          f"{'sMAE':>6s} {'eMAE':>6s} {'sBias':>6s} {'IoU':>5s} {'w20s':>5s} {'w50s':>5s}")
    for r in rows[:18]:
        print(f"{r['mode']:9s} {r['offset_ms']:5.1f} {r['pad_start_ms']:3.0f} "
              f"{r['max_ext_ms']:4.0f} {r['max_gap_ms']:4.0f} {r['start_mae']:6.1f} "
              f"{r['end_mae']:6.1f} {r['start_bias']:6.1f} {r['iou']:5.3f} "
              f"{r['w20s']:5.1f} {r['w50s']:5.1f}")
    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
