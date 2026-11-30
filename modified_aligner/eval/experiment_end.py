"""Experiment: tune acoustic end refinement on char-end predictions.

Start refinement is fixed at the best VAD onset setting; only end parameters
vary. Uses the ``refinement=none`` predictions as the char-end baseline.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf

from eval_alignment import load_gold, load_preds

SR = 16000


def envelope(wav, hop=0.01, win=0.025):
    h, w = int(hop * SR), int(win * SR)
    if len(wav) < w:
        return np.zeros(0), hop, win
    frames = np.lib.stride_tricks.sliding_window_view(wav, w)[::h]
    return np.sqrt((frames ** 2).mean(axis=1)), hop, win


def vad_start(char_start, lower, word_end, rms, hop, win,
              max_ext=0.16, max_gap=0.06, max_initial_gap=0.08,
              noise_k=3.5, peak_k=0.02):
    if rms.size == 0:
        return char_start
    noise, peak = np.percentile(rms, 10), np.percentile(rms, 95)
    thr = max(noise * noise_k, peak_k * peak, 1e-4)
    ia = max(0, int(round(max(lower, char_start - max_ext) / hop)))
    ib = min(len(rms), int(round(min(word_end, char_start + 0.02) / hop)) + 1)
    if ib <= ia:
        return char_start
    voiced = np.where(rms[ia:ib] > thr)[0] + ia
    if voiced.size == 0:
        return char_start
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
    return min(char_start, max(lower, first * hop + win * 0.5))


def vad_end(char_end, upper, word_start, rms, hop, win,
            max_ext=0.4, max_gap=0.06, max_initial_gap=0.12,
            noise_k=3.0, peak_k=0.015):
    if rms.size == 0:
        return char_end
    noise, peak = np.percentile(rms, 10), np.percentile(rms, 95)
    thr = max(noise * noise_k, peak_k * peak, 1e-4)
    a = max(word_start, char_end - 0.03)
    b = min(upper, char_end + max_ext)
    ia = max(0, int(round(a / hop)))
    ib = min(len(rms), int(round(b / hop)) + 1)
    if ib <= ia:
        return char_end
    voiced = np.where(rms[ia:ib] > thr)[0] + ia
    if voiced.size == 0:
        return char_end
    first = int(voiced[0])
    if first * hop - char_end > max_initial_gap:
        return char_end
    last = first
    prev = first
    for v in voiced[1:]:
        v = int(v)
        if (v - prev) * hop > max_gap:
            break
        last = v
        prev = v
    return max(char_end, min(upper, (last + 1) * hop + win))


def evaluate(gold, preds, audio_dir, offset, end_cfg):
    se, ee, ious = [], [], []
    for clip, gwords in gold.items():
        pred = preds.get(clip)
        if not pred or not pred.get("words"):
            continue
        wav, sr = sf.read(str(Path(audio_dir) / f"{clip}.wav"), dtype="float32")
        if sr != SR:
            raise SystemExit(f"expected {SR} Hz")
        rms, hop, win = envelope(wav)
        dur = len(wav) / SR
        base = [(float(w["start"]), float(w["end"])) for w in pred["words"]]
        off = offset / 1000.0
        out = []
        for i, (s0, e0) in enumerate(base):
            s, e = s0 + off, e0 + off
            lo = 0.0 if i == 0 else ((base[i - 1][1] + off) + s) / 2.0
            hi = dur if i + 1 == len(base) else (e + (base[i + 1][0] + off)) / 2.0
            s2 = vad_start(s, lo, e, rms, hop, win)
            e2 = vad_end(e, hi, s, rms, hop, win, **end_cfg)
            s2 = max(lo, s2)
            e2 = min(hi, max(e2, s2 + 0.001))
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

    rows = []
    for ext, gap, init, nk, pk in itertools.product(
        (0.2, 0.3, 0.4, 0.6), (0.04, 0.06, 0.08), (0.08, 0.12, 0.2),
        (2.5, 3.0, 4.0), (0.01, 0.015, 0.02),
    ):
        cfg = dict(max_ext=ext, max_gap=gap, max_initial_gap=init,
                   noise_k=nk, peak_k=pk)
        for off in (0.0, 12.5):
            r = evaluate(gold, preds, args.audio_dir, off, cfg)
            r.update({"offset_ms": off, **{k: v for k, v in cfg.items()}})
            rows.append(r)
    rows.sort(key=lambda r: 0.5 * (r["start_mae"] + r["end_mae"]))
    print(f"{'off':>5s} {'ext':>4s} {'gap':>4s} {'init':>4s} {'nk':>4s} {'pk':>5s} "
          f"{'sMAE':>6s} {'eMAE':>6s} {'eBias':>6s} {'IoU':>5s} {'w50e':>5s}")
    for r in rows[:20]:
        print(f"{r['offset_ms']:5.1f} {r['max_ext']:4.1f} {r['max_gap']:4.2f} "
              f"{r['max_initial_gap']:4.2f} {r['noise_k']:4.1f} {r['peak_k']:5.3f} "
              f"{r['start_mae']:6.1f} {r['end_mae']:6.1f} {r['end_bias']:6.1f} "
              f"{r['iou']:5.3f} {r['w50e']:5.1f}")
    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
