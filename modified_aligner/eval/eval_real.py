"""Audio-grounded comparison of two alignment systems on real clips.

There is no human word-level gold for the 2.5 h benchmark, so this script uses
three independent-of-CTC signals:

1. Coverage: did the aligner emit a valid span for every transcript word, and
   did it fall back to a uniform timeline?
2. Voiced-frame F1: within each system's own word partition, how much of the
   speech energy is inside the span (recall) and how much of the span is speech
   (precision). Threshold is a fixed -30 dB relative to the clip's 95th
   percentile RMS, not the aligner's tuned threshold.
3. Boundary transitions: does energy rise at word starts and fall at word ends?
   Also distance from each boundary to the nearest voiced-run edge.

These are proxies, not human truth. They directly target the organiser
complaint ("words begin after the speaker starts; ends stop before the sound").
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

SR = 16000
HOP = 0.01
WIN = 0.025


def load_mono16k(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype(np.float32)
    if sr != SR:
        mono = torchaudio.functional.resample(
            torch.from_numpy(mono), sr, SR
        ).numpy()
    return mono


def envelope(wav: np.ndarray):
    h, w = int(HOP * SR), int(WIN * SR)
    if len(wav) < w:
        return np.zeros(0), HOP
    frames = np.lib.stride_tricks.sliding_window_view(wav, w)[::h]
    return np.sqrt((frames ** 2).mean(axis=1)), HOP


def voiced_mask(rms: np.ndarray) -> np.ndarray:
    if rms.size == 0:
        return np.zeros(0, dtype=bool)
    noise = float(np.percentile(rms, 10))
    peak = float(np.percentile(rms, 95))
    thr = max(noise * 3.0, peak * 10 ** (-30 / 20), 1e-4)
    return rms > thr


def voiced_runs(voiced: np.ndarray, max_gap_frames: int = 6):
    runs = []
    start = None
    last = None
    for i, v in enumerate(voiced):
        if not v:
            continue
        if start is None:
            start = last = i
        elif i - last <= max_gap_frames:
            last = i
        else:
            runs.append((start, last + 1))
            start = last = i
    if start is not None:
        runs.append((start, last + 1))
    return runs


def db_ratio(a: float, b: float) -> float:
    eps = 1e-8
    return 20.0 * math.log10((a + eps) / (b + eps))


def mean_slice(rms: np.ndarray, t0: float, t1: float) -> float:
    ia = max(0, int(round(t0 / HOP)))
    ib = min(len(rms), int(round(t1 / HOP)))
    if ib <= ia:
        return 0.0
    return float(rms[ia:ib].mean())


def word_stats(words, rms, voiced, runs, duration):
    n = len(words)
    out = []
    nf = len(voiced)
    for i, w in enumerate(words):
        s, e = float(w["start"]), float(w["end"])
        if e <= s or s < 0 or e > duration + 1e-3:
            continue
        left = 0.0 if i == 0 else min(s, (float(words[i - 1]["end"]) + s) / 2.0)
        right = duration if i + 1 == n else max(e, (e + float(words[i + 1]["start"])) / 2.0)
        ia = max(0, int(round(s / HOP)))
        ib = min(nf, int(round(e / HOP)))
        ca = max(0, int(round(left / HOP)))
        cb = min(nf, int(round(right / HOP)))
        if ib <= ia or cb <= ca:
            continue
        v_in = int(voiced[ia:ib].sum())
        f_in = ib - ia
        v_cell = int(voiced[ca:cb].sum())
        v_before = int(voiced[ca:ia].sum())
        v_after = int(voiced[ib:cb].sum())
        precision = v_in / f_in
        recall = v_in / v_cell if v_cell else float("nan")
        f1 = (2 * precision * recall / (precision + recall)
              if v_cell and (precision + recall) > 0 else float("nan"))

        # transition direction at each edge
        pre_s = mean_slice(rms, s - 0.06, s - 0.02)
        post_s = mean_slice(rms, s + 0.02, s + 0.06)
        pre_e = mean_slice(rms, e - 0.06, e - 0.02)
        post_e = mean_slice(rms, e + 0.02, e + 0.06)
        start_db = db_ratio(post_s, pre_s)
        end_db = db_ratio(pre_e, post_e)

        # nearest voiced-run edge containing/overlapping the span
        fi_a, fi_b = int(round(s / HOP)), int(round(e / HOP))
        best = None
        best_ov = 0
        for (ra, rb) in runs:
            ov = min(fi_b, rb) - max(fi_a, ra)
            if ov > best_ov:
                best_ov, best = ov, (ra, rb)
        d_start = d_end = float("nan")
        if best is not None:
            d_start = min(0.5, abs(s - best[0] * HOP))
            d_end = min(0.5, abs(e - best[1] * HOP))

        out.append({
            "i": i, "s": s, "e": e,
            "precision": precision, "recall": recall, "f1": f1,
            "voiced_in": v_in, "frames_in": f_in, "voiced_cell": v_cell,
            "speech_miss_ms": max(0, v_cell - v_in) * HOP * 1000.0,
            "start_miss_ms": v_before * HOP * 1000.0,
            "end_miss_ms": v_after * HOP * 1000.0,
            "silence_leak_ms": max(0, f_in - v_in) * HOP * 1000.0,
            "start_db": start_db, "end_db": end_db,
            "start_ok": start_db > 0, "end_ok": end_db > 0,
            "d_start_ms": d_start * 1000.0, "d_end_ms": d_end * 1000.0,
        })
    return out


def summarize(per_clip: dict, label: str) -> dict:
    clips = len(per_clip)
    n_words = sum(c["n_transcript_words"] for c in per_clip.values())
    n_out = sum(c["n_output_words"] for c in per_clip.values())
    failed = sum(c["status"] == "failed" for c in per_clip.values())
    fallback = sum(c["fallback"] for c in per_clip.values())
    count_match = sum(c["n_output_words"] == c["n_transcript_words"] for c in per_clip.values())
    words = [w for c in per_clip.values() for w in c["words"]]
    f1 = [w["f1"] for w in words if not math.isnan(w["f1"])]
    prec = [w["precision"] for w in words]
    rec = [w["recall"] for w in words if not math.isnan(w["recall"])]
    ds = [w["d_start_ms"] for w in words if not math.isnan(w["d_start_ms"])]
    de = [w["d_end_ms"] for w in words if not math.isnan(w["d_end_ms"])]
    start_ok = [w["start_ok"] for w in words]
    end_ok = [w["end_ok"] for w in words]

    def q(v, p):
        return float(np.percentile(v, p)) if v else float("nan")

    return {
        "label": label,
        "clips": clips,
        "clips_failed": failed,
        "clips_fallback": fallback,
        "failed_rate": failed / clips if clips else float("nan"),
        "fallback_rate": fallback / clips if clips else float("nan"),
        "word_count_match_rate": count_match / clips if clips else float("nan"),
        "transcript_words": n_words,
        "output_words": n_out,
        "word_coverage": n_out / n_words if n_words else float("nan"),
        "words_evaluated": len(words),
        "zero_duration_words": sum(c["zero"] for c in per_clip.values()),
        "out_of_range_words": sum(c["oob"] for c in per_clip.values()),
        "overlapping_pairs": sum(c["overlap"] for c in per_clip.values()),
        "voiced_f1_mean": statistics.fmean(f1) if f1 else float("nan"),
        "voiced_f1_median": statistics.median(f1) if f1 else float("nan"),
        "voiced_f1_p10": q(f1, 10),
        "voiced_precision_mean": statistics.fmean(prec) if prec else float("nan"),
        "voiced_recall_mean": statistics.fmean(rec) if rec else float("nan"),
        "speech_miss_ms_mean": statistics.fmean(w["speech_miss_ms"] for w in words),
        "start_miss_ms_mean": statistics.fmean(w["start_miss_ms"] for w in words),
        "start_miss_ms_median": statistics.median(w["start_miss_ms"] for w in words) if words else float("nan"),
        "end_miss_ms_mean": statistics.fmean(w["end_miss_ms"] for w in words),
        "end_miss_ms_median": statistics.median(w["end_miss_ms"] for w in words) if words else float("nan"),
        "silence_leak_ms_mean": statistics.fmean(w["silence_leak_ms"] for w in words),
        "silence_leak_ms_median": statistics.median(w["silence_leak_ms"] for w in words) if words else float("nan"),
        "start_transition_correct_pct": 100 * sum(start_ok) / len(start_ok) if start_ok else float("nan"),
        "end_transition_correct_pct": 100 * sum(end_ok) / len(end_ok) if end_ok else float("nan"),
        "start_db_mean": statistics.fmean(w["start_db"] for w in words),
        "end_db_mean": statistics.fmean(w["end_db"] for w in words),
        "d_start_ms_mean": statistics.fmean(ds) if ds else float("nan"),
        "d_start_ms_median": statistics.median(ds) if ds else float("nan"),
        "d_end_ms_mean": statistics.fmean(de) if de else float("nan"),
        "d_end_ms_median": statistics.median(de) if de else float("nan"),
    }


def cluster_bootstrap(pairs: dict, key: str, iterations: int = 1000, seed: int = 0) -> dict:
    """Bootstrap mean(final-baseline) by resampling clips, not words."""
    rng = np.random.default_rng(seed)
    clip_ids = sorted(pairs)
    diffs = {c: pairs[c] for c in clip_ids}
    means = []
    for _ in range(iterations):
        sample = rng.choice(len(clip_ids), size=len(clip_ids), replace=True)
        vals = []
        for idx in sample:
            vals.extend(diffs[clip_ids[int(idx)]])
        if vals:
            means.append(float(np.mean(vals)))
    if not means:
        return {"mean": float("nan"), "ci95": [float("nan")] * 2, "n_clips": len(clip_ids)}
    return {
        "mean": float(np.mean(means)),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "n_clips": len(clip_ids),
        "p_final_better": float(np.mean(np.array(means) > 0)),
    }


def load_preds(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            out[r["clip"]] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-clips", type=int, default=0)
    args = ap.parse_args()

    recs = {}
    for line in Path(args.manifest).open(encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            recs[r["id"]] = r
    base = load_preds(Path(args.baseline))
    final = load_preds(Path(args.final))
    clip_ids = sorted(set(base) & set(final))
    if args.max_clips:
        clip_ids = clip_ids[: args.max_clips]

    per_base, per_final = {}, {}
    pair_f1, pair_ds, pair_de, pair_start, pair_end = (defaultdict(list) for _ in range(5))
    pair_smiss, pair_emiss = defaultdict(list), defaultdict(list)

    for k, cid in enumerate(clip_ids, 1):
        rec = recs[cid]
        path = Path(args.audio_root) / rec["audio"]
        try:
            wav = load_mono16k(path)
        except Exception as exc:
            print(f"skip {cid}: {exc}", flush=True)
            continue
        rms, _ = envelope(wav)
        voiced = voiced_mask(rms)
        runs = voiced_runs(voiced)
        duration = len(wav) / SR
        n_exp = len(" ".join(str(s.get("hi_text", "")) for s in rec.get("sentences", [])).split())

        for sys_name, preds, store in (
            ("baseline", base, per_base), ("final", final, per_final)
        ):
            p = preds[cid]
            w = word_stats(p.get("words", []), rms, voiced, runs, duration)
            raw = p.get("words", [])
            zero = sum(1 for x in raw if float(x["end"]) <= float(x["start"]))
            oob = sum(1 for x in raw if float(x["start"]) < 0
                      or float(x["end"]) > duration + 1e-3)
            overlap = sum(1 for j in range(1, len(raw))
                          if float(raw[j - 1]["end"]) > float(raw[j]["start"]) + 1e-9)
            store[cid] = {
                "n_transcript_words": n_exp,
                "n_output_words": len(raw),
                "status": p.get("status", "ok"),
                "fallback": bool(p.get("fallback")),
                "corpus": p.get("corpus", ""),
                "words": w,
                "zero": zero, "oob": oob, "overlap": overlap,
            }

        bw = {x["i"]: x for x in per_base[cid]["words"]}
        fw = {x["i"]: x for x in per_final[cid]["words"]}
        for i in sorted(set(bw) & set(fw)):
            b, f = bw[i], fw[i]
            if not math.isnan(b["f1"]) and not math.isnan(f["f1"]):
                pair_f1[cid].append(f["f1"] - b["f1"])
            if not math.isnan(b["d_start_ms"]) and not math.isnan(f["d_start_ms"]):
                pair_ds[cid].append(b["d_start_ms"] - f["d_start_ms"])
            if not math.isnan(b["d_end_ms"]) and not math.isnan(f["d_end_ms"]):
                pair_de[cid].append(b["d_end_ms"] - f["d_end_ms"])
            pair_start[cid].append(int(f["start_ok"]) - int(b["start_ok"]))
            pair_end[cid].append(int(f["end_ok"]) - int(b["end_ok"]))
            pair_smiss[cid].append(b["start_miss_ms"] - f["start_miss_ms"])
            pair_emiss[cid].append(b["end_miss_ms"] - f["end_miss_ms"])
        if k % 50 == 0:
            print(f"scored {k}/{len(clip_ids)}", flush=True)

    res_b = summarize(per_base, "baseline")
    res_f = summarize(per_final, "final")
    report = {
        "n_clips": len(per_base),
        "baseline": res_b,
        "final": res_f,
        "paired": {
            "voiced_f1": cluster_bootstrap(pair_f1, "f1"),
            "start_boundary_distance_reduction_ms": cluster_bootstrap(pair_ds, "ds"),
            "end_boundary_distance_reduction_ms": cluster_bootstrap(pair_de, "de"),
            "start_transition_correct_delta": cluster_bootstrap(pair_start, "s"),
            "end_transition_correct_delta": cluster_bootstrap(pair_end, "e"),
            "start_speech_miss_reduction_ms": cluster_bootstrap(pair_smiss, "sm"),
            "end_speech_miss_reduction_ms": cluster_bootstrap(pair_emiss, "em"),
        },
        "by_corpus": {},
    }
    clean_ids = [c for c in per_base if not per_base[c]["fallback"]]
    report["subset_baseline_no_fallback"] = {
        "clips": len(clean_ids),
        "baseline": summarize({c: per_base[c] for c in clean_ids}, "baseline"),
        "final": summarize({c: per_final[c] for c in clean_ids}, "final"),
    }

    corpora = sorted({c["corpus"] for c in per_base.values()})
    for corpus in corpora:
        ids = [c for c in per_base if per_base[c]["corpus"] == corpus]
        report["by_corpus"][corpus] = {
            "clips": len(ids),
            "baseline_f1": summarize({c: per_base[c] for c in ids}, "b")["voiced_f1_mean"],
            "final_f1": summarize({c: per_final[c] for c in ids}, "f")["voiced_f1_mean"],
            "baseline_fallback": summarize({c: per_base[c] for c in ids}, "b")["fallback_rate"],
            "final_fallback": summarize({c: per_final[c] for c in ids}, "f")["fallback_rate"],
        }

    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")

    def row(label, r):
        print(f"{label:10s} fallback={r['fallback_rate']*100:5.1f}% fail={r['failed_rate']*100:5.1f}% "
              f"cov={r['word_coverage']*100:5.1f}% count_ok={r['word_count_match_rate']*100:5.1f}% "
              f"F1={r['voiced_f1_mean']:.3f} P={r['voiced_precision_mean']:.3f} "
              f"R={r['voiced_recall_mean']:.3f} startOK={r['start_transition_correct_pct']:4.1f}% "
              f"endOK={r['end_transition_correct_pct']:4.1f}% dS={r['d_start_ms_mean']:.1f} "
              f"dE={r['d_end_ms_mean']:.1f} missS={r['start_miss_ms_mean']:.1f} "
              f"missE={r['end_miss_ms_mean']:.1f} leak={r['silence_leak_ms_mean']:.1f} "
              f"zero={r['zero_duration_words']} oob={r['out_of_range_words']} "
              f"ov={r['overlapping_pairs']}")

    print("\n=== REAL-AUDIO BENCHMARK ===")
    row("baseline", res_b)
    row("final", res_f)
    sub = report["subset_baseline_no_fallback"]
    print(f"\n--- subset: {sub['clips']} clips where baseline did NOT fall back ---")
    row("baseline", sub["baseline"])
    row("final", sub["final"])
    print("\npaired (final - baseline), cluster bootstrap 95% CI:")
    for k, v in report["paired"].items():
        print(f"  {k:42s} mean={v['mean']:+.4f}  CI=[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
