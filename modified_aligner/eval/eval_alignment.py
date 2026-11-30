"""Alignment measurement harness.

Two modes, one script:

1. Gold evaluation (``--gold``): compare predicted word times against a
   hand-corrected CSV (``clip,word,start,end`` or ``clip,word_index,word,start,end``).
   Reports signed start/end error, MAE, tolerance rates and per-word IoU.

2. Label-free audit (no ``--gold``): runs on every predicted clip and reports
   failure/fallback rate, word-count match, monotonicity, duration outliers,
   edge offsets and mean CTC score.

The same script and the same gold CSV are used for baseline and final runs,
so deltas are directly comparable. Times in the CSV are seconds.

Usage:
    python eval/eval_alignment.py --preds eval/preds_baseline.jsonl \
        --gold eval/gold.csv --out eval/results_baseline.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


# --------------------------------------------------------------------------- io
def load_gold(path: Path) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit(f"empty gold file: {path}")
        fields = {f.strip().lower(): f for f in reader.fieldnames}
        required = {"clip", "word", "start", "end"}
        if not required.issubset(fields):
            raise SystemExit(
                f"gold CSV needs columns {sorted(required)}; got {reader.fieldnames}"
            )
        for i, row in enumerate(reader):
            clip = (row[fields["clip"]] or "").strip()
            word = (row[fields["word"]] or "").strip()
            if not clip:
                continue
            try:
                start = float(row[fields["start"]])
                end = float(row[fields["end"]])
            except (TypeError, ValueError):
                continue  # blank / not yet annotated
            idx_raw = row.get(fields.get("word_index", ""), "")
            idx = int(idx_raw) if str(idx_raw).strip().isdigit() else None
            rows.setdefault(clip, []).append(
                {"word": word, "start": start, "end": end, "index": idx, "row": i}
            )
    for clip, words in rows.items():
        if all(w["index"] is not None for w in words):
            words.sort(key=lambda w: w["index"])
    return rows


def load_preds(path: Path) -> dict[str, dict]:
    preds: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            clip = rec.get("clip") or rec.get("id")
            if clip is None:
                continue
            preds[str(clip)] = rec
    return preds


# ----------------------------------------------------------------------- stats
def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def dist(values: list[float], prefix: str = "") -> dict:
    if not values:
        return {f"{prefix}n": 0}
    return {
        f"{prefix}n": len(values),
        f"{prefix}mean": statistics.fmean(values),
        f"{prefix}median": statistics.median(values),
        f"{prefix}p90": percentile(values, 0.90),
        f"{prefix}p95": percentile(values, 0.95),
        f"{prefix}min": min(values),
        f"{prefix}max": max(values),
    }


def within(errors_abs: list[float], ms: float) -> float:
    if not errors_abs:
        return float("nan")
    return 100.0 * sum(1 for e in errors_abs if e <= ms) / len(errors_abs)


# ------------------------------------------------------------------ gold eval
def evaluate_gold(gold: dict[str, list[dict]], preds: dict[str, dict]) -> dict:
    per_word: list[dict] = []
    missing_clips: list[str] = []
    start_err: list[float] = []
    end_err: list[float] = []
    start_abs: list[float] = []
    end_abs: list[float] = []
    ious: list[float] = []
    first_start_err: list[float] = []
    last_end_err: list[float] = []
    word_mismatch = 0
    matched_words = 0

    for clip, gold_words in gold.items():
        pred = preds.get(clip)
        if pred is None or not pred.get("words"):
            missing_clips.append(clip)
            continue
        pw = pred["words"]
        if len(pw) != len(gold_words):
            word_mismatch += 1
        for j, g in enumerate(gold_words):
            if j >= len(pw):
                break
            p = pw[j]
            ps, pe = float(p["start"]), float(p["end"])
            gs, ge = g["start"], g["end"]
            se = (ps - gs) * 1000.0
            ee = (pe - ge) * 1000.0
            inter = max(0.0, min(pe, ge) - max(ps, gs))
            union = max(pe, ge) - min(ps, gs)
            iou = inter / union if union > 0 else 0.0
            start_err.append(se)
            end_err.append(ee)
            start_abs.append(abs(se))
            end_abs.append(abs(ee))
            ious.append(iou)
            matched_words += 1
            per_word.append(
                {
                    "clip": clip,
                    "index": j,
                    "gold_word": g["word"],
                    "pred_word": p.get("word"),
                    "gold_start": gs,
                    "gold_end": ge,
                    "pred_start": ps,
                    "pred_end": pe,
                    "start_err_ms": se,
                    "end_err_ms": ee,
                    "iou": iou,
                }
            )
        first_start_err.append((float(pw[0]["start"]) - gold_words[0]["start"]) * 1000.0)
        last_end_err.append((float(pw[-1]["end"]) - gold_words[-1]["end"]) * 1000.0)

    return {
        "mode": "gold",
        "n_gold_clips": len(gold),
        "n_matched_clips": len(gold) - len(missing_clips),
        "n_matched_words": matched_words,
        "missing_or_failed_clips": missing_clips,
        "clip_word_count_mismatches": word_mismatch,
        "start_error_ms": {
            **dist(start_err, ""),
            **dist(start_abs, "abs_"),
            "within_20ms_pct": within(start_abs, 20),
            "within_50ms_pct": within(start_abs, 50),
            "within_100ms_pct": within(start_abs, 100),
        },
        "end_error_ms": {
            **dist(end_err, ""),
            **dist(end_abs, "abs_"),
            "within_20ms_pct": within(end_abs, 20),
            "within_50ms_pct": within(end_abs, 50),
            "within_100ms_pct": within(end_abs, 100),
        },
        "iou": {**dist(ious, ""), "mean": statistics.fmean(ious) if ious else float("nan")},
        "first_word_start_error_ms": dist(first_start_err, ""),
        "last_word_end_error_ms": dist(last_end_err, ""),
        "per_word": per_word,
    }


# --------------------------------------------------------------- label-free
def _is_fallback(pred: dict) -> bool:
    if pred.get("fallback"):
        return True
    status = str(pred.get("status", "")).lower()
    method = str(pred.get("method", "")).lower()
    reason = str(pred.get("reason", "")).lower()
    if status == "failed":
        return True
    if "uniform" in method or "fallback" in method:
        return True
    if "fallback" in reason or "uniform" in reason:
        return True
    diag = pred.get("diagnostics") or {}
    if isinstance(diag, dict):
        if diag.get("fallback") or diag.get("used_uniform_fallback"):
            return True
        if "uniform" in str(diag.get("reason", "")).lower():
            return True
    return False


def evaluate_label_free(preds: dict[str, dict]) -> dict:
    n_clips = len(preds)
    n_words = 0
    fallback_clips = 0
    failed_clips = 0
    count_match = 0
    count_known = 0
    nonpositive = 0
    negative = 0
    out_of_range = 0
    overlap = 0
    short_words = 0
    long_words = 0
    word_durs: list[float] = []
    first_starts: list[float] = []
    last_ends: list[float] = []
    trailing_gaps: list[float] = []
    edge_at_zero = 0
    scores: list[float] = []
    reasons: dict[str, int] = {}

    for clip, pred in preds.items():
        words = pred.get("words") or []
        duration = pred.get("duration")
        if fallback := _is_fallback(pred):
            fallback_clips += 1
        if str(pred.get("status", "")).lower() == "failed":
            failed_clips += 1
        reason = pred.get("reason")
        if reason:
            reasons[str(reason)[:80]] = reasons.get(str(reason)[:80], 0) + 1
        n_expected = pred.get("n_transcript_words")
        if n_expected is not None:
            count_known += 1
            if len(words) == int(n_expected):
                count_match += 1
        n_words += len(words)
        for i, w in enumerate(words):
            s, e = float(w["start"]), float(w["end"])
            d = e - s
            word_durs.append(d)
            if d <= 0:
                nonpositive += 1
            if s < 0:
                negative += 1
            if duration is not None and e > float(duration) + 1e-6:
                out_of_range += 1
            if d < 0.04:
                short_words += 1
            if d > 2.0:
                long_words += 1
            if i and float(words[i - 1]["end"]) > s + 1e-9:
                overlap += 1
            sc = w.get("score")
            if sc is not None:
                scores.append(float(sc))
        if words:
            fs = float(words[0]["start"])
            le = float(words[-1]["end"])
            first_starts.append(fs)
            last_ends.append(le)
            if fs < 0.02:
                edge_at_zero += 1
            if duration is not None:
                trailing_gaps.append(max(0.0, float(duration) - le))

    return {
        "mode": "label_free",
        "n_clips": n_clips,
        "n_words": n_words,
        "fallback_clips": fallback_clips,
        "fallback_rate": fallback_clips / n_clips if n_clips else float("nan"),
        "failed_clips": failed_clips,
        "failed_rate": failed_clips / n_clips if n_clips else float("nan"),
        "word_count_match_rate": count_match / count_known if count_known else float("nan"),
        "word_count_known_clips": count_known,
        "nonpositive_word_durations": nonpositive,
        "negative_starts": negative,
        "end_beyond_duration": out_of_range,
        "overlapping_word_pairs": overlap,
        "words_under_40ms": short_words,
        "words_under_40ms_pct": 100.0 * short_words / n_words if n_words else float("nan"),
        "words_over_2s": long_words,
        "word_duration_s": dist(word_durs, ""),
        "first_word_start_s": dist(first_starts, ""),
        "clips_first_word_at_zero": edge_at_zero,
        "last_word_end_s": dist(last_ends, ""),
        "trailing_gap_s": dist(trailing_gaps, ""),
        "mean_ctc_score": statistics.fmean(scores) if scores else float("nan"),
        "ctc_score_s": dist(scores, ""),
        "failure_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:15]),
    }


# ---------------------------------------------------------------------- print
def _fmt(v, nd=1):
    if isinstance(v, float):
        if math.isnan(v):
            return "n/a"
        return f"{v:.{nd}f}"
    return str(v)


def print_gold_table(r: dict) -> None:
    print("\n=== GOLD EVALUATION (all times in ms unless noted) ===")
    print(f"clips matched: {r['n_matched_clips']}/{r['n_gold_clips']}  "
          f"words: {r['n_matched_words']}  clip word-count mismatches: {r['clip_word_count_mismatches']}")
    s, e = r["start_error_ms"], r["end_error_ms"]
    print(f"{'metric':<22}{'start':>12}{'end':>12}")
    for key in ("mean", "median", "p90", "abs_mean", "abs_median", "abs_p90"):
        print(f"{key:<22}{_fmt(s.get(key)):>12}{_fmt(e.get(key)):>12}")
    for thr in (20, 50, 100):
        k = f"within_{thr}ms_pct"
        print(f"{'within ' + str(thr) + 'ms %':<22}{_fmt(s.get(k), 1):>12}{_fmt(e.get(k), 1):>12}")
    print(f"{'word IoU mean':<22}{_fmt(r['iou'].get('mean'), 3):>12}")
    print(f"first-word start err: mean {_fmt(r['first_word_start_error_ms']['mean'])} ms  "
          f"last-word end err: mean {_fmt(r['last_word_end_error_ms']['mean'])} ms")


def print_label_free(r: dict) -> None:
    print("\n=== LABEL-FREE AUDIT (all predictions) ===")
    for k in (
        "n_clips", "n_words", "fallback_clips", "fallback_rate", "failed_rate",
        "word_count_match_rate", "nonpositive_word_durations", "negative_starts",
        "end_beyond_duration", "overlapping_word_pairs", "words_under_40ms",
        "words_under_40ms_pct", "words_over_2s", "clips_first_word_at_zero",
        "mean_ctc_score",
    ):
        print(f"{k:<30}{_fmt(r.get(k), 4)}")
    for k in ("word_duration_s", "first_word_start_s", "trailing_gap_s"):
        d = r.get(k, {})
        print(f"{k:<30}mean={_fmt(d.get('mean'), 3)} median={_fmt(d.get('median'), 3)} "
              f"p90={_fmt(d.get('p90'), 3)} max={_fmt(d.get('max'), 3)}")
    if r.get("failure_reasons"):
        print("top failure reasons:", r["failure_reasons"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--gold", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-word-csv", default=None)
    args = ap.parse_args()

    preds = load_preds(Path(args.preds))
    result = {"preds": str(args.preds), "n_pred_clips": len(preds)}
    if args.gold:
        result["gold"] = evaluate_gold(load_gold(Path(args.gold)), preds)
    result["label_free"] = evaluate_label_free(preds)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    if "gold" in result:
        print_gold_table(result["gold"])
    print_label_free(result["label_free"])
    print(f"\nwrote {out}")

    pw = result.get("gold", {}).get("per_word")
    if pw and args.per_word_csv:
        p = Path(args.per_word_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(pw[0].keys()))
            w.writeheader()
            w.writerows(pw)
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
