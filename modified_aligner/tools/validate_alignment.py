"""Scalable 10-20h Hindi alignment validation runner.

Usage:
  python tools/validate_alignment.py --manifest manifest.jsonl --audio-root . --limit-hours 0.5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.aligner.vakyansh import VakyanshAligner
from src.preprocessing import load_audio
from src.schema import Transcript


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--audio-root", default=".")
    ap.add_argument("--audio-template", default="{audio}")
    ap.add_argument("--output-dir", default="validation_out")
    ap.add_argument("--limit-hours", type=float, default=0.0, help="0 = all")
    ap.add_argument("--limit-clips", type=int, default=0, help="0 = all")
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--model-id", default="Harveenchadha/vakyansh-wav2vec2-hindi-him-4200")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--refinement", default="separator", choices=["none", "separator", "acoustic"])
    ap.add_argument("--resume", action="store_true", default=True)
    return ap.parse_args()


def audio_path_for(rec, audio_root, template):
    audio_root = Path(audio_root)
    if "{audio}" in template and rec.get("audio"):
        rel = template.format(id=rec["id"], audio=rec["audio"])
    elif "{id}" in template:
        rel = template.format(id=rec["id"], audio=rec.get("audio", ""))
    else:
        rel = template
    p = Path(rel)
    if not p.is_absolute():
        p = audio_root / p
    return p


def transcript_for(rec):
    if "sentences" in rec:
        text = " ".join(s.get("hi_text", "") for s in rec["sentences"])
    elif "transcript" in rec:
        text = rec["transcript"]
    elif "text" in rec:
        text = rec["text"]
    else:
        text = ""
    return text.strip()


def read_jsonl(path):
    out = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    return out


def manifest_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_clip_path = out_dir / "per_clip_results.jsonl"
    per_word_path = out_dir / "per_word_results.csv"
    failure_path = out_dir / "failure_cases.jsonl"
    metrics_path = out_dir / "metrics.json"
    metadata_path = out_dir / "run_metadata.json"
    report_path = out_dir / "validation_report.md"

    manifest_path = Path(args.manifest)
    with manifest_path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    # Enrich records with audio paths and transcripts.
    enriched = []
    for rec in records:
        rec = dict(rec)
        rec["_audio_path"] = str(audio_path_for(rec, args.audio_root, args.audio_template))
        rec["_transcript"] = transcript_for(rec)
        rec["_duration"] = float(rec.get("duration", 0.0) or 0.0)
        enriched.append(rec)

    # Deterministic selection: shuffle clip order only.
    rng = random.Random(args.seed)
    rng.shuffle(enriched)

    selected = []
    total_hours = 0.0
    for rec in enriched:
        dur_h = rec["_duration"] / 3600.0
        if args.limit_hours > 0 and total_hours + dur_h > args.limit_hours and selected:
            continue
        selected.append(rec)
        total_hours += dur_h
        if args.limit_clips > 0 and len(selected) >= args.limit_clips:
            break

    # Resume.
    done_ids = set()
    if args.resume:
        for r in read_jsonl(per_clip_path):
            done_ids.add(r.get("id"))
        for r in read_jsonl(failure_path):
            done_ids.add(r.get("id"))

    # Load model once.
    aligner = VakyanshAligner(model_id=args.model_id, refinement=args.refinement, device=args.device)
    aligner.load(args.device)

    # Open outputs.
    per_clip_f = per_clip_path.open("a", encoding="utf-8")
    failure_f = failure_path.open("a", encoding="utf-8")
    word_csv_f = per_word_path.open("a", newline="", encoding="utf-8")
    word_writer = csv.writer(word_csv_f)
    if per_word_path.stat().st_size == 0:
        word_writer.writerow(["clip_id", "word_index", "word", "start", "end", "status", "score"])

    started = time.time()
    processed = 0
    successes = 0
    failures = 0
    total_audio_seconds = 0.0
    success_seconds = 0.0
    oov_words = 0
    oov_chars = 0
    invalid_ts = 0
    zero_dur = 0
    missing_words = 0

    def memory_mb():
        try:
            import psutil
            return psutil.Process().memory_info().rss / (1024 * 1024)
        except Exception:
            return None

    gpu_util = None

    try:
        for rec in selected:
            rid = rec["id"]
            if rid in done_ids:
                continue
            audio_path = rec["_audio_path"]
            transcript_text = rec["_transcript"]
            duration = rec["_duration"]
            processed += 1
            total_audio_seconds += duration
            try:
                audio = load_audio(audio_path, 16000)
                from src.schema import Transcript
                tr = Transcript(text=transcript_text)
                emission = aligner._get_emission(audio)
                alignment = aligner.align_emission(emission, tr, audio=audio, audio_duration=audio.shape[0] / 16000.0)
            except Exception as exc:
                alignment = None
                err = str(exc)
                failure_f.write(json.dumps({"id": rid, "error": err[:1000], "status": "failed"}, ensure_ascii=False) + "\n")
                failure_f.flush()
                failures += 1
                continue

            if alignment is None or alignment.status == "failed":
                failure_f.write(json.dumps({"id": rid, "error": alignment.reason if alignment else "unknown",
                                           "status": "failed", "failed_words": alignment.failed_words if alignment else []},
                                          ensure_ascii=False) + "\n")
                failure_f.flush()
                failures += 1
                # keep source record unchanged in per_clip? write failure only
                continue

            # success
            successes += 1
            success_seconds += duration
            if alignment.diagnostics:
                oov_words += alignment.diagnostics.get("oov_word_count", 0)
                oov_chars += alignment.diagnostics.get("oov_char_count", 0)
            # update record
            updated = dict(rec)
            # remove internal keys
            for k in ("_audio_path", "_transcript", "_duration"):
                updated.pop(k, None)
            updated["hi_words"] = [{"w": w.word, "start": w.start, "end": w.end} for w in alignment.words]
            updated["alignment"] = {
                "status": alignment.status,
                "method": alignment.method,
                "score": alignment.score,
                "failed_words": alignment.failed_words,
                "reason": alignment.reason,
                "diagnostics": alignment.diagnostics,
            }
            per_clip_f.write(json.dumps(updated, ensure_ascii=False) + "\n")
            per_clip_f.flush()

            for idx, w in enumerate(alignment.words):
                word_writer.writerow([rid, idx, w.word, w.start, w.end, w.status, w.score])
                if w.end <= w.start:
                    zero_dur += 1
                if w.start < 0 or w.end > duration + 1e-6:
                    invalid_ts += 1
            word_csv_f.flush()

            # missing words
            expected = len(transcript_text.split())
            if len(alignment.words) != expected:
                missing_words += (expected - len(alignment.words))

            if processed % 10 == 0:
                elapsed = time.time() - started
                rate = processed / max(elapsed, 1)
                print(f"processed={processed} ok={successes} fail={failures} rate={rate:.2f} clips/s", flush=True)
    finally:
        per_clip_f.close()
        failure_f.close()
        word_csv_f.close()

    # Metrics.
    metrics = {
        "total_clips_selected": len(selected),
        "processed": processed,
        "successes": successes,
        "failures": failures,
        "success_rate": successes / max(processed, 1),
        "total_audio_seconds": round(total_audio_seconds, 3),
        "success_audio_seconds": round(success_seconds, 3),
        "failed_audio_seconds": round(total_audio_seconds - success_seconds, 3),
        "oov_word_count": oov_words,
        "oov_char_count": oov_chars,
        "invalid_timestamps": invalid_ts,
        "zero_duration_words": zero_dur,
        "missing_words": missing_words,
        "throughput_clips_per_s": processed / max(time.time() - started, 1e-9),
        "elapsed_seconds": round(time.time() - started, 3),
        "peak_memory_mb": memory_mb(),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    metadata = {
        "git_commit": _git_commit(),
        "model_id": args.model_id,
        "model_revision": _model_revision(aligner),
        "tokenizer_version": getattr(aligner._processor.tokenizer, "version", None) if aligner._processor else None,
        "torch_version": torch.__version__,
        "torchaudio_version": _torchaudio_version(),
        "transformers_version": _transformers_version(),
        "device": args.device,
        "sampling_rate": 16000,
        "random_seed": args.seed,
        "manifest": str(manifest_path),
        "manifest_hash": manifest_hash(manifest_path),
        "limit_hours": args.limit_hours,
        "limit_clips": args.limit_clips,
        "refinement": args.refinement,
        "frame_seconds": aligner.frame_seconds,
        "blank_id": aligner.blank_id,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # Report.
    lines = [
        "# Validation Report",
        "",
        f"- Total clips selected: {len(selected)}",
        f"- Processed: {processed}",
        f"- Successes: {successes}",
        f"- Failures: {failures}",
        f"- Success rate: {metrics['success_rate']:.4f}",
        f"- Total audio: {total_audio_seconds/3600:.3f} h",
        f"- Success audio: {success_seconds/3600:.3f} h",
        f"- Failed audio: {(total_audio_seconds-success_seconds)/3600:.3f} h",
        f"- OOV words: {oov_words}",
        f"- OOV chars: {oov_chars}",
        f"- Invalid timestamps: {invalid_ts}",
        f"- Zero-duration words: {zero_dur}",
        f"- Missing words: {missing_words}",
        f"- Throughput: {metrics['throughput_clips_per_s']:.2f} clips/s",
        f"- Elapsed: {metrics['elapsed_seconds']:.1f} s",
        "",
        "See per_clip_results.jsonl, per_word_results.csv, failure_cases.jsonl.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def _git_commit():
    try:
        import subprocess
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _model_revision(aligner):
    try:
        return getattr(aligner._model.config, "_name_or_path", None)
    except Exception:
        return None


def _torchaudio_version():
    try:
        import torchaudio
        return torchaudio.__version__
    except Exception:
        return None


def _transformers_version():
    try:
        import transformers
        return transformers.__version__
    except Exception:
        return None


if __name__ == "__main__":
    main()
