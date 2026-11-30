"""Post-hoc tuning of word-boundary transforms on a fixed prediction set.

The transform applied to every word is::

    start' = clamp(start + offset - pad_start, lo, midpoint(prev_end, start))
    end'   = clamp(end   + offset + pad_end,   start', midpoint(end, next_start))

This is exactly the boundary-padding hypothesis: move onsets earlier and
offsets later, but never past the midpoint of the silent gap to a neighbour.
Because it is deterministic and does not touch the model, a single prediction
run can be re-scored for a whole grid.

Reports a grid plus leave-one-clip-out (LOCO) held-out scores for fixed
candidate settings, so the chosen padding is not just in-sample best.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
from pathlib import Path

from eval_alignment import load_gold, load_preds


def transform(words: list[dict], duration: float, offset_ms: float,
              pad_start_ms: float, pad_end_ms: float) -> list[dict]:
    n = len(words)
    off = offset_ms / 1000.0
    base = [(float(w["start"]) + off, float(w["end"]) + off) for w in words]
    out = []
    for i, w in enumerate(words):
        s, e = base[i]
        # Single split point per gap: both neighbours are clamped to it, so a
        # padded start can never push the previous end earlier.
        lo = 0.0 if i == 0 else (base[i - 1][1] + s) / 2.0
        hi = duration if i + 1 == n else (e + base[i + 1][0]) / 2.0
        s2 = max(lo, s - pad_start_ms / 1000.0)
        e2 = min(hi, e + pad_end_ms / 1000.0)
        if e2 <= s2:
            e2 = s2 + 0.001
        out.append({"word": w.get("word"), "start": s2, "end": e2})
    # enforce monotonicity after per-word midpoint clamps
    for i in range(len(out) - 1):
        if out[i]["end"] > out[i + 1]["start"]:
            mid = (out[i]["end"] + out[i + 1]["start"]) / 2.0
            out[i]["end"] = mid
            out[i + 1]["start"] = mid
    return out


def score(gold, preds, offset, ps, pe, only_clips=None):
    se, ee, ious = [], [], []
    for clip, gwords in gold.items():
        if only_clips is not None and clip not in only_clips:
            continue
        pred = preds.get(clip)
        if not pred or not pred.get("words"):
            continue
        dur = float(pred.get("duration") or gwords[-1]["end"] + 1.0)
        tw = transform(pred["words"], dur, offset, ps, pe)
        for g, p in zip(gwords, tw):
            se.append((p["start"] - g["start"]) * 1000.0)
            ee.append((p["end"] - g["end"]) * 1000.0)
            inter = max(0.0, min(p["end"], g["end"]) - max(p["start"], g["start"]))
            union = max(p["end"], g["end"]) - min(p["start"], g["start"])
            ious.append(inter / union if union > 0 else 0.0)
    def mae(v): return statistics.fmean(abs(x) for x in v) if v else float("nan")
    return {
        "start_mae": mae(se), "end_mae": mae(ee),
        "start_bias": statistics.fmean(se) if se else float("nan"),
        "end_bias": statistics.fmean(ee) if ee else float("nan"),
        "iou": statistics.fmean(ious) if ious else float("nan"),
        "within20_start": 100 * sum(abs(x) <= 20 for x in se) / len(se) if se else 0,
        "within50_start": 100 * sum(abs(x) <= 50 for x in se) / len(se) if se else 0,
        "within50_end": 100 * sum(abs(x) <= 50 for x in ee) / len(ee) if ee else 0,
        "n": len(se),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gold = load_gold(Path(args.gold))
    preds = load_preds(Path(args.preds))
    clips = sorted(gold)

    offsets = json.loads(__import__("os").environ.get("OFFSETS", "[-20,-10,0,10,20]"))
    pads_s = json.loads(__import__("os").environ.get("PADS_START", "[0,10,20,30,40]"))
    pads_e = json.loads(__import__("os").environ.get("PADS_END", "[0,10,20]"))

    rows = []
    for off, ps, pe in itertools.product(offsets, pads_s, pads_e):
        r = score(gold, preds, off, ps, pe)
        r.update({"offset_ms": off, "pad_start_ms": ps, "pad_end_ms": pe})
        rows.append(r)

    def obj(r):
        return 0.5 * (r["start_mae"] + r["end_mae"])

    rows.sort(key=obj)
    print(f"{'off':>4} {'ps':>3} {'pe':>3} {'sMAE':>6} {'eMAE':>6} {'sBias':>6} "
          f"{'eBias':>6} {'IoU':>5} {'w20s':>5} {'w50s':>5} {'w50e':>5}")
    for r in rows[:20]:
        print(f"{r['offset_ms']:4.1f} {r['pad_start_ms']:3.0f} {r['pad_end_ms']:3.0f} "
              f"{r['start_mae']:6.1f} {r['end_mae']:6.1f} {r['start_bias']:6.1f} "
              f"{r['end_bias']:6.1f} {r['iou']:5.3f} {r['within20_start']:5.1f} "
              f"{r['within50_start']:5.1f} {r['within50_end']:5.1f}")

    # Leave-one-clip-out: choose on the other 6, score the held-out clip.
    print("\nLOCO held-out for a few fixed candidates:")
    candidates = [(0, 0, 0), (0, 10, 0), (0, 20, 0), (-10, 20, 0), (0, 30, 0), (10, 20, 0)]
    loco = {}
    for cand in candidates:
        held = []
        for c in clips:
            train = set(clips) - {c}
            held.append(score(gold, preds, *cand, only_clips={c}))
        agg = {k: statistics.fmean(h[k] for h in held if h["n"])
               for k in ("start_mae", "end_mae", "start_bias", "end_bias", "iou")}
        loco[cand] = agg
        print(f"  off={cand[0]:3d} ps={cand[1]:3d} pe={cand[2]:3d}  "
              f"held sMAE={agg['start_mae']:.1f} eMAE={agg['end_mae']:.1f} "
              f"IoU={agg['iou']:.3f}")

    # LOCO model selection: for each fold, best candidate by training objective.
    grid = [(o, ps, pe) for o in offsets for ps in pads_s for pe in pads_e]
    fold_choices = []
    for c in clips:
        train = set(clips) - {c}
        best = min(grid, key=lambda g: obj(score(gold, preds, *g, only_clips=train)))
        h = score(gold, preds, *best, only_clips={c})
        fold_choices.append((c, best, h))
    print("\nLOCO selected per fold:")
    for c, best, h in fold_choices:
        print(f"  {c:12s} best={best} held sMAE={h['start_mae']:.1f} eMAE={h['end_mae']:.1f}")
    agg = {k: statistics.fmean(h[k] for _, _, h in fold_choices)
           for k in ("start_mae", "end_mae", "iou")}
    print(f"  LOCO-selection aggregate: sMAE={agg['start_mae']:.1f} eMAE={agg['end_mae']:.1f} IoU={agg['iou']:.3f}")

    Path(args.out).write_text(json.dumps({
        "grid": rows,
        "loco_fixed_candidates": {str(k): v for k, v in loco.items()},
        "loco_selected": [{"clip": c, "choice": b, "held": h} for c, b, h in fold_choices],
        "loco_aggregate": agg,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
