"""Create a human-annotation manifest template from predictions/manifest."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="per_clip_results.jsonl")
    ap.add_argument("--out", default="annotation_template.csv")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    args = ap.parse_args()

    rows = []
    with open(args.preds, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for i, w in enumerate(rec.get("hi_words", [])):
                rows.append({
                    "clip_id": rec["id"],
                    "word_index": i,
                    "word": w["w"],
                    "reference_start": "",
                    "reference_end": "",
                    "annotator_id": "",
                    "split": args.split,
                    "speaker_id": rec.get("speaker_id", ""),
                    "session_id": rec.get("source", {}).get("source_file", ""),
                    "speech_rate": "",
                    "code_switching": "",
                })
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
