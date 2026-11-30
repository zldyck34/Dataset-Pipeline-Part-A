"""Deterministic stratified clip selection for audit and gold-template sets.

Outputs:
  * ``--audit-out``: JSON id list, ~N clips spread over every corpus/group.
  * ``--gold-out``: JSON id list of ~20 short, diverse clips for hand timing.
  * ``--meta-out``: CSV with the selection metadata (no audio needed).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path


def text_of(rec: dict) -> str:
    return " ".join(str(s.get("hi_text", "")) for s in rec.get("sentences", [])).strip()


def flags(text: str) -> dict:
    latin = digits = danda = other_punct = False
    for ch in text:
        name = unicodedata.name(ch, "")
        cat = unicodedata.category(ch)
        if cat.startswith("L") and "LATIN" in name:
            latin = True
        if ch.isdigit() or "DIGIT" in name:
            digits = True
        if ch in "।॥":
            danda = True
        elif cat.startswith("P"):
            other_punct = True
    return {"latin": latin, "digits": digits, "danda": danda, "other_punct": other_punct}


def allocation(sizes: dict[str, int], total: int, cap: int) -> dict[str, int]:
    keys = sorted(sizes)
    grand = sum(sizes.values())
    alloc = {k: min(cap, max(1, round(total * sizes[k] / grand))) for k in keys}
    # trim / grow to hit total
    while sum(alloc.values()) > total:
        k = max(alloc, key=lambda x: alloc[x] if alloc[x] > 1 else -1)
        if alloc[k] <= 1:
            break
        alloc[k] -= 1
    while sum(alloc.values()) < total:
        k = min(keys, key=lambda x: alloc[x])
        if alloc[k] >= sizes[k]:
            break
        alloc[k] += 1
    return alloc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audit-out", required=True)
    ap.add_argument("--gold-out", required=True)
    ap.add_argument("--meta-out", required=True)
    ap.add_argument("--audit-total", type=int, default=300)
    ap.add_argument("--audit-cap", type=int, default=40)
    ap.add_argument("--gold-total", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261130)
    args = ap.parse_args()

    recs = [json.loads(l) for l in Path(args.manifest).open(encoding="utf-8") if l.strip()]
    by_corpus: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_corpus[str((r.get("source") or {}).get("corpus", "?"))].append(r)

    rng = random.Random(args.seed)
    audit: list[dict] = []
    alloc = allocation({k: len(v) for k, v in by_corpus.items()}, args.audit_total, args.audit_cap)
    for corpus in sorted(by_corpus):
        pool = sorted(by_corpus[corpus], key=lambda r: r["id"])
        picked = rng.sample(pool, min(alloc[corpus], len(pool)))
        audit.extend(picked)
    audit.sort(key=lambda r: r["id"])

    # Gold template: short transcripts, round-robin over corpora for diversity.
    pools: dict[str, list[dict]] = {}
    for corpus in sorted(by_corpus):
        pool = []
        for r in by_corpus[corpus]:
            text = text_of(r)
            nw = len(text.split())
            if 6 <= nw <= 28 and 6.0 <= float(r.get("duration", 0) or 0) <= 35.0:
                pool.append(r)
        rng.shuffle(pool)
        pools[corpus] = pool
    gold: list[dict] = []
    round_no = 0
    while len(gold) < args.gold_total:
        added = False
        for corpus in sorted(pools):
            if len(gold) >= args.gold_total:
                break
            if round_no < len(pools[corpus]):
                gold.append(pools[corpus][round_no])
                added = True
        if not added:
            break
        round_no += 1
    gold_ids = {r["id"] for r in gold}

    def meta_row(r: dict, purpose: str) -> dict:
        text = text_of(r)
        f = flags(text)
        return {
            "clip": r["id"],
            "purpose": purpose,
            "group": str(r.get("audio", "")).split("/", 1)[0],
            "corpus": (r.get("source") or {}).get("corpus", ""),
            "duration_s": r.get("duration"),
            "n_words": len(text.split()),
            "synthetic": (r.get("source") or {}).get("synthetic"),
            "latin": f["latin"],
            "digits": f["digits"],
            "danda": f["danda"],
            "other_punct": f["other_punct"],
            "audio": r.get("audio", ""),
            "transcript": text,
        }

    Path(args.audit_out).write_text(json.dumps([r["id"] for r in audit], indent=0),
                                    encoding="utf-8")
    Path(args.gold_out).write_text(json.dumps(sorted(gold_ids), indent=0), encoding="utf-8")
    rows = [meta_row(r, "audit") for r in audit] + [meta_row(r, "gold_template") for r in gold]
    meta_path = Path(args.meta_out)
    with meta_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    print(f"audit clips: {len(audit)}  gold-template clips: {len(gold)}")
    import collections
    counter = collections.Counter
    print("audit corpora:", dict(counter(meta_row(r, 'a')['corpus'] for r in audit)))
    print("audit groups:", dict(counter(meta_row(r, 'a')['group'] for r in audit)))
    print("gold corpora:", dict(counter(meta_row(r, 'g')['corpus'] for r in gold)))
    print("gold word counts:", [len(text_of(r).split()) for r in gold])
    print(f"wrote {args.audit_out}, {args.gold_out}, {args.meta_out}")


if __name__ == "__main__":
    main()
