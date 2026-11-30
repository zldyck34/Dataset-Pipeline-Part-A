"""Download the audio for a selected benchmark, in resumable batches.

Token is read from ``~/.hf_token_aligners``; it is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "team2-2-59/sarvam-midterm-dataset"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch", type=int, default=40)
    args = ap.parse_args()

    token = Path(os.path.expanduser("~/.hf_token_aligners")).read_text().strip()
    recs = [json.loads(l) for l in Path(args.manifest).open(encoding="utf-8") if l.strip()]
    by_id = {r["id"]: r for r in recs}
    ids = json.loads(Path(args.ids).read_text())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    needed = []
    for rid in ids:
        audio = by_id[rid]["audio"]
        if not (out / audio).is_file():
            needed.append(audio)
    print(f"{len(ids)} ids, {len(needed)} files to fetch", flush=True)

    t0 = time.time()
    for i in range(0, len(needed), args.batch):
        batch = needed[i:i + args.batch]
        print(f"batch {i//args.batch + 1}: {len(batch)} files", flush=True)
        for attempt in range(3):
            try:
                snapshot_download(repo_id=REPO, repo_type="dataset", token=token,
                                  local_dir=str(out), allow_patterns=batch,
                                  max_workers=4)
                break
            except Exception as exc:
                print(f"  retry {attempt+1}: {type(exc).__name__}: {exc}", flush=True)
                time.sleep(3)
        ok = sum((out / f).is_file() for f in batch)
        print(f"  present {ok}/{len(batch)}  elapsed {time.time()-t0:.0f}s", flush=True)

    missing = [f for f in needed if not (out / f).is_file()]
    print(f"missing {len(missing)}", flush=True)
    if missing:
        print("first missing:", missing[:5], flush=True)


if __name__ == "__main__":
    main()
