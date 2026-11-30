"""Evaluate predicted word alignments against human-gold references."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_refs(path):
    refs = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            refs.append(row)
    return refs


def load_preds(path):
    preds = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            preds[rec["id"]] = rec
    return preds


def pct_within(errors, ms):
    if not errors:
        return 0.0
    return 100.0 * sum(1 for e in errors if abs(e) <= ms) / len(errors)


def stats(errors):
    if not errors:
        return {}
    ae = [abs(e) for e in errors]
    return {
        "mae_ms": statistics.mean(ae),
        "median_ms": statistics.median(ae),
        "bias_ms": statistics.mean(errors),
        "p90_ms": sorted(ae)[int(0.9 * (len(ae) - 1))],
        "p95_ms": sorted(ae)[int(0.95 * (len(ae) - 1))],
        "within_50": pct_within(errors, 50),
        "within_100": pct_within(errors, 100),
        "within_150": pct_within(errors, 150),
        "within_200": pct_within(errors, 200),
        "n": len(errors),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True, help="CSV with clip_id,word_index,word,reference_start,reference_end,annotator_id")
    ap.add_argument("--preds", required=True, help="per_clip_results.jsonl")
    ap.add_argument("--out", default="eval_report.json")
    args = ap.parse_args()

    refs = load_refs(args.refs)
    preds = load_preds(args.preds)

    # Group refs by clip.
    by_clip = {}
    for r in refs:
        by_clip.setdefault(r["clip_id"], []).append(r)

    start_errors = []
    end_errors = []
    first_starts = []
    last_ends = []
    coverage = []
    oov_rate = 0.0
    all_words = 0
    aligned_words = 0

    worst = []
    for clip_id, rlist in by_clip.items():
        pred = preds.get(clip_id)
        if not pred:
            continue
        pw = pred.get("hi_words", [])
        # sort refs by word_index
        rlist_sorted = sorted(rlist, key=lambda x: int(x["word_index"]))
        # per-word
        clip_start_errs = []
        clip_end_errs = []
        for ref in rlist_sorted:
            wi = int(ref["word_index"])
            if wi >= len(pw):
                continue
            p = pw[wi]
            rs = float(ref["reference_start"])
            re_ = float(ref["reference_end"])
            se = (p["start"] - rs) * 1000.0
            ee = (p["end"] - re_) * 1000.0
            start_errors.append(se)
            end_errors.append(ee)
            clip_start_errs.append(se)
            clip_end_errs.append(ee)
            worst.append((abs(se) + abs(ee), clip_id, wi, p["w"], se, ee))
        if pw:
            first_starts.append((pw[0]["start"] - float(rlist_sorted[0]["reference_start"])) * 1000.0)
            last_ends.append((pw[-1]["end"] - float(rlist_sorted[-1]["reference_end"])) * 1000.0)
        coverage.append(len(pw) / max(1, len(rlist_sorted)))
        all_words += len(rlist_sorted)
        aligned_words += len(pw)

    # Annotator disagreement (if multiple annotators).
    annotators = {}
    for r in refs:
        annotators.setdefault(r["clip_id"], {}).setdefault(r["annotator_id"], []).append(r)
    disagreements = []
    for clip_id, by_ann in annotators.items():
        if len(by_ann) < 2:
            continue
        anns = list(by_ann.values())
        # compare first two
        a, b = anns[0], anns[1]
        a_sorted = sorted(a, key=lambda x: int(x["word_index"]))
        b_sorted = sorted(b, key=lambda x: int(x["word_index"]))
        for ra, rb in zip(a_sorted, b_sorted):
            disagreements.append(abs(float(ra["reference_start"]) - float(rb["reference_start"])) * 1000.0)
            disagreements.append(abs(float(ra["reference_end"]) - float(rb["reference_end"])) * 1000.0)

    report = {
        "n_clips": len(by_clip),
        "n_words": len(start_errors),
        "coverage": aligned_words / max(1, all_words),
        "start": stats(start_errors),
        "end": stats(end_errors),
        "first_word_onset": stats(first_starts),
        "final_word_offset": stats(last_ends),
        "annotator_disagreement_ms": (statistics.mean(disagreements) if disagreements else None),
        "n_annotator_pairs": len(disagreements),
        "worst_10": sorted(worst, reverse=True)[:10],
    }
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
