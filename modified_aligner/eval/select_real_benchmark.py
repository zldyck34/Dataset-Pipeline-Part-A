"""Select a duration-proportional, shuffled real-audio benchmark.

Target default: 2.5 hours spread over every corpus in proportion to its
duration, then shuffled with a fixed seed. This is the same set used for the
baseline-vs-fixed comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def text_of(rec: dict) -> str:
    return " ".join(str(s.get("hi_text", "")) for s in rec.get("sentences", [])).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hours", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--ids-out", required=True)
    ap.add_argument("--meta-out", required=True)
    args = ap.parse_args()

    recs = [json.loads(l) for l in Path(args.manifest).open(encoding="utf-8") if l.strip()]
    recs = [r for r in recs if float(r.get("duration", 0) or 0) > 1.0 and text_of(r)]
    target = args.hours * 3600.0

    by_corpus: dict[str, list[dict]] = defaultdict(list)
    dur_corpus: dict[str, float] = defaultdict(float)
    for r in recs:
        c = str((r.get("source") or {}).get("corpus", "?"))
        by_corpus[c].append(r)
        dur_corpus[c] += float(r["duration"])

    rng = random.Random(args.seed)
    chosen: list[dict] = []
    for c in sorted(by_corpus):
        share = target * dur_corpus[c] / sum(dur_corpus.values())
        need, got, pool = share, 0.0, by_corpus[c][:]
        rng.shuffle(pool)
        for r in pool:
            if got >= need:
                break
            chosen.append(r)
            got += float(r["duration"])
    rng.shuffle(chosen)

    total = sum(float(r["duration"]) for r in chosen)
    Path(args.ids_out).write_text(
        json.dumps([r["id"] for r in chosen], indent=0), encoding="utf-8"
    )
    with Path(args.meta_out).open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["clip", "corpus", "group", "duration", "n_words", "audio"])
        for r in chosen:
            wr.writerow([
                r["id"],
                (r.get("source") or {}).get("corpus", ""),
                str(r.get("audio", "")).split("/", 1)[0],
                r["duration"],
                len(text_of(r).split()),
                r.get("audio", ""),
            ])
    from collections import Counter
    print(f"clips={len(chosen)} seconds={total:.1f} hours={total/3600:.3f}")
    print("corpora:", dict(Counter((r.get('source') or {}).get('corpus') for r in chosen)))
    print("groups:", dict(Counter(str(r.get('audio', '')).split('/', 1)[0] for r in chosen)))


if __name__ == "__main__":
    main()
