"""Independent reference check with torchaudio MMS_FA (uroman + CTC).

MMS_FA is a different model and a different aligner. It is not ground truth;
it is an independent second opinion. We compare how far each system's word
boundaries are from MMS_FA on the same clips and words.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torchaudio.pipelines import MMS_FA

SR = 16000
FRAME = 320 / SR


def load_mono16k(path: Path) -> torch.Tensor:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype(np.float32)
    t = torch.from_numpy(mono)
    if sr != SR:
        t = torchaudio.functional.resample(t, sr, SR)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from uroman import Uroman
    uroman = Uroman()
    bundle = MMS_FA
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    dictionary = tokenizer.dictionary
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = bundle.get_model().to(device).eval()
    print("MMS_FA loaded on", device, "dict", len(dictionary), flush=True)

    def to_tokens(word: str) -> list[int]:
        s = uroman.romanize_string(word)
        s = "".join(c for c in s.lower() if c in dictionary)
        return [dictionary[c] for c in s]

    recs = {}
    for line in Path(args.manifest).open(encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            recs[r["id"]] = r
    base = {json.loads(l)["clip"]: json.loads(l) for l in Path(args.baseline).open(encoding="utf-8") if l.strip()}
    final = {json.loads(l)["clip"]: json.loads(l) for l in Path(args.final).open(encoding="utf-8") if l.strip()}
    ids = sorted(set(base) & set(final))
    if args.limit:
        ids = ids[: args.limit]

    diffs = {"baseline": defaultdict(list), "final": defaultdict(list)}
    pair = defaultdict(list)
    n_words = 0
    for k, cid in enumerate(ids, 1):
        rec = recs[cid]
        words = " ".join(str(s.get("hi_text", "")) for s in rec.get("sentences", [])).split()
        try:
            wav = load_mono16k(Path(args.audio_root) / rec["audio"]).to(device)
            with torch.inference_mode():
                emission, _ = model(wav.unsqueeze(0))
            toks = [to_tokens(w) for w in words]
            valid = [i for i, t in enumerate(toks) if t]
            if not valid:
                continue
            spans = aligner(emission[0], [toks[i] for i in valid])
        except Exception as exc:
            print(f"skip {cid}: {type(exc).__name__}: {exc}", flush=True)
            continue

        mms = {}
        for idx, sp in zip(valid, spans):
            if sp:
                mms[idx] = (sp[0].start * FRAME, sp[-1].end * FRAME)
        if not mms:
            continue
        n_words += len(mms)
        for name, preds in (("baseline", base), ("final", final)):
            pwords = preds[cid].get("words", [])
            for idx, (ms, me) in mms.items():
                if idx >= len(pwords):
                    continue
                ps, pe = float(pwords[idx]["start"]), float(pwords[idx]["end"])
                diffs[name]["ds"].append(abs(ps - ms) * 1000)
                diffs[name]["de"].append(abs(pe - me) * 1000)
                inter = max(0.0, min(pe, me) - max(ps, ms))
                union = max(pe, me) - min(ps, ms)
                diffs[name]["iou"].append(inter / union if union > 0 else 0.0)
        for idx, (ms, me) in mms.items():
            if idx < len(base[cid].get("words", [])) and idx < len(final[cid].get("words", [])):
                b = base[cid]["words"][idx]
                f = final[cid]["words"][idx]
                pair["ds"].append((abs(float(b["start"]) - ms) - abs(float(f["start"]) - ms)) * 1000)
                pair["de"].append((abs(float(b["end"]) - me) - abs(float(f["end"]) - me)) * 1000)
                bi = _iou(float(b["start"]), float(b["end"]), ms, me)
                fi = _iou(float(f["start"]), float(f["end"]), ms, me)
                pair["iou"].append(fi - bi)
        if k % 50 == 0:
            print(f"{k}/{len(ids)}", flush=True)

    def agg(v):
        return {
            "n": len(v),
            "mean": statistics.fmean(v) if v else float("nan"),
            "median": statistics.median(v) if v else float("nan"),
            "p90": float(np.percentile(v, 90)) if v else float("nan"),
        }

    # cluster bootstrap on paired diffs by clip would need per-clip storage; use
    # a simple clip-level pairing here (stored as flattened lists).
    report = {
        "n_clips": len(ids),
        "n_words_matched": n_words,
        "baseline": {k: agg(v) for k, v in diffs["baseline"].items()},
        "final": {k: agg(v) for k, v in diffs["final"].items()},
        "paired_reduction_ms_or_iou": {k: agg(v) for k, v in pair.items()},
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== MMS_FA distance (ms) ===")
    for name in ("baseline", "final"):
        d = report[name]
        print(f"{name:9s} start MAE={d['ds']['mean']:.1f} med={d['ds']['median']:.1f} | "
              f"end MAE={d['de']['mean']:.1f} med={d['de']['median']:.1f} | "
              f"IoU={d['iou']['mean']:.3f}")
    pr = report["paired_reduction_ms_or_iou"]
    print(f"paired final-baseline: start {pr['ds']['mean']:+.1f} ms, "
          f"end {pr['de']['mean']:+.1f} ms, IoU {pr['iou']['mean']:+.3f}")
    print(f"wrote {args.out}")


def _iou(s1, e1, s2, e2):
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    return inter / union if union > 0 else 0.0


if __name__ == "__main__":
    main()
