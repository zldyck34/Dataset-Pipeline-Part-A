"""Run the current aligner over a manifest / clip list and dump predictions.

The JSONL written here is the single input to ``eval/eval_alignment.py`` for
both baseline and final runs.

    python eval/run_aligner.py --manifest data/manifest.jsonl \
        --audio-root data --ids eval/sample_ids.json --limit 200 \
        --device cuda --out eval/preds_baseline.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aligner.vakyansh import VakyanshAligner  # noqa: E402
from src.schema import Transcript  # noqa: E402


def read_ids(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return [str(x) for x in json.loads(text)]
    return [line.strip() for line in text.splitlines() if line.strip()]


def transcript_text(rec: dict) -> str:
    if rec.get("sentences"):
        return " ".join(str(s.get("hi_text", "")) for s in rec["sentences"]).strip()
    for key in ("transcript", "text", "hi_text"):
        if rec.get(key):
            return str(rec[key]).strip()
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio-root", default=".")
    ap.add_argument("--audio-template", default="{audio}")
    ap.add_argument("--ids", default=None, help="JSON array or newline list of record ids")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model-id", default="Harveenchadha/vakyansh-wav2vec2-hindi-him-4200")
    ap.add_argument("--refinement", default="separator",
                    choices=["none", "separator", "acoustic"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    records = [json.loads(l) for l in Path(args.manifest).open(encoding="utf-8") if l.strip()]
    if args.ids:
        keep = set(read_ids(Path(args.ids)))
        records = [r for r in records if r.get("id") in keep]
    if args.limit:
        records = records[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if args.resume and out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            if line.strip():
                try:
                    done.add(json.loads(line)["clip"])
                except Exception:
                    pass
    mode = "a" if args.resume else "w"

    aligner = VakyanshAligner(
        model_id=args.model_id, refinement=args.refinement, device=args.device
    )
    aligner.load(args.device)
    print(f"loaded model={args.model_id} refinement={args.refinement} device={args.device}")

    root = Path(args.audio_root)
    t0 = time.time()
    n_ok = n_fail = 0
    with out_path.open(mode, encoding="utf-8") as f:
        for i, rec in enumerate(records, 1):
            rid = str(rec["id"])
            if rid in done:
                continue
            audio = Path(args.audio_template.format(id=rid, audio=rec.get("audio", "")))
            if not audio.is_absolute():
                audio = root / audio
            text = transcript_text(rec)
            tr = Transcript(text=text)
            try:
                alignment = aligner.align(audio, tr)
            except Exception as exc:  # keep the run alive; record the error
                payload = {
                    "clip": rid,
                    "duration": float(rec.get("duration", 0.0) or 0.0),
                    "n_transcript_words": len(text.split()),
                    "words": [],
                    "status": "failed",
                    "reason": f"exception:{type(exc).__name__}:{exc}",
                    "method": None,
                    "score": None,
                    "diagnostics": {},
                }
            else:
                payload = {
                    "clip": rid,
                    "duration": float(rec.get("duration", 0.0) or 0.0),
                    "n_transcript_words": len(text.split()),
                    "words": [
                        {
                            "word": w.word,
                            "start": w.start,
                            "end": w.end,
                            "score": w.score,
                            "index": w.index,
                            "status": w.status,
                        }
                        for w in alignment.words
                    ],
                    "status": alignment.status,
                    "reason": alignment.reason,
                    "method": alignment.method,
                    "score": alignment.score,
                    "failed_words": alignment.failed_words,
                    "diagnostics": alignment.diagnostics,
                    "fallback": bool((alignment.diagnostics or {}).get("fallback")),
                }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            f.flush()
            if payload["status"] == "failed":
                n_fail += 1
            else:
                n_ok += 1
            if i % 25 == 0:
                dt = time.time() - t0
                print(f"{i}/{len(records)} ok={n_ok} fail={n_fail} "
                      f"{(i/dt):.2f} clips/s", flush=True)
    print(f"done: ok={n_ok} fail={n_fail} -> {out_path}")


if __name__ == "__main__":
    main()
