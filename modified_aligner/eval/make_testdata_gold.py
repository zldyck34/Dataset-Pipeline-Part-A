"""Build eval/gold_testdata.csv from the controlled clips' JSON layouts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"
OUT = ROOT / "eval" / "gold_testdata.csv"


def main() -> None:
    rows = []
    for meta_path in sorted(DATA.glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for i, w in enumerate(meta["true"]):
            rows.append([meta_path.stem, i, w["word"], w["start"], w["end"]])
    with OUT.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["clip", "word_index", "word", "start", "end"])
        wr.writerows(rows)
    print(f"wrote {OUT} with {len(rows)} words from {len(list(DATA.glob('*.json')))} clips")


if __name__ == "__main__":
    main()
