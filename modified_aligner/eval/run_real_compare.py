"""Run the original or fixed aligner on a selected real-audio benchmark."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from src.schema import Transcript  # noqa: E402


def text_of(rec: dict) -> str:
    return " ".join(str(s.get("hi_text", "")) for s in rec.get("sentences", [])).strip()


def uniform_like(words, duration: float, tol: float = 0.015) -> bool:
    n = len(words)
    if n == 0 or duration <= 0:
        return False
    step = duration / n
    return all(
        abs(float(w["start"]) - i * step) <= tol
        and abs(float(w["end"]) - (i + 1) * step) <= tol
        for i, w in enumerate(words)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True, choices=["baseline", "final"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--refinement", default="acoustic")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.impl == "baseline":
        from baseline_vakyansh import BaselineVakyanshAligner as Cls
        aligner = Cls()
    else:
        from src.aligner.vakyansh import VakyanshAligner as Cls
        aligner = Cls(refinement=args.refinement, device=args.device)
    aligner.load(args.device)
    print(f"loaded {args.impl} refinement={getattr(aligner, '_refinement', 'n/a')}", flush=True)

    recs = [json.loads(l) for l in Path(args.manifest).open(encoding="utf-8") if l.strip()]
    by_id = {r["id"]: r for r in recs}
    ids = json.loads(Path(args.ids).read_text())
    if args.limit:
        ids = ids[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume and out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            if line.strip():
                try:
                    done.add(json.loads(line)["clip"])
                except Exception:
                    pass
    root = Path(args.audio_root)
    t0 = time.time()
    n_ok = n_fail = n_fallback = 0
    mode = "a" if args.resume else "w"
    with out_path.open(mode, encoding="utf-8") as f:
        for k, rid in enumerate(ids, 1):
            if rid in done:
                continue
            rec = by_id[rid]
            text = text_of(rec)
            expected = len(text.split())
            duration = float(rec.get("duration", 0) or 0)
            audio_path = root / rec["audio"]
            t = time.time()
            try:
                result = aligner.align(audio_path, Transcript(text=text))
                words = [
                    {"word": w.word, "start": float(w.start), "end": float(w.end),
                     "score": w.score, "status": w.status}
                    for w in result.words
                ]
                status = result.status
                reason = result.reason
                method = result.method
                diag = result.diagnostics or {}
            except Exception as exc:
                words = []
                status = "failed"
                reason = f"exception:{type(exc).__name__}:{exc}"
                method = None
                diag = {}
            elapsed = time.time() - t
            if args.impl == "baseline":
                fallback = uniform_like(words, duration)
            else:
                fallback = bool(diag.get("fallback_word_count", 0) > 0)
            payload = {
                "impl": args.impl,
                "clip": rid,
                "corpus": (rec.get("source") or {}).get("corpus", ""),
                "duration": duration,
                "n_transcript_words": expected,
                "words": words,
                "status": status,
                "reason": reason,
                "method": method,
                "fallback": fallback,
                "diagnostics": {
                    k2: diag.get(k2) for k2 in (
                        "oov_word_count", "fallback_word_count", "fallback_rate",
                        "vad_start_applied", "vad_end_applied", "frame_offset_seconds",
                    ) if k2 in diag
                },
                "elapsed_s": round(elapsed, 4),
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += status != "failed"
            n_fail += status == "failed"
            n_fallback += fallback
            if k % 25 == 0:
                dt = time.time() - t0
                print(f"{k}/{len(ids)} ok={n_ok} fail={n_fail} fallback={n_fallback} "
                      f"{k/dt:.2f} clips/s", flush=True)
    print(f"done ok={n_ok} fail={n_fail} fallback={n_fallback} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
