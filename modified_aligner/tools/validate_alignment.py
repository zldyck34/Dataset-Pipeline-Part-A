"""Scalable 10-20h Hindi alignment validation runner.

Usage:
  python tools/validate_alignment.py --manifest manifest.jsonl --audio-root . --limit-hours 0.5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from dataclasses import dataclass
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


@dataclass
class Totals:
    processed: int = 0
    successes: int = 0
    failures: int = 0
    audio_seconds: float = 0.0
    success_seconds: float = 0.0
    oov_words: int = 0
    oov_chars: int = 0
    invalid_timestamps: int = 0
    zero_duration_words: int = 0
    missing_words: int = 0

    def add_success(self, alignment, duration, expected_words):
        self.successes += 1
        self.success_seconds += duration
        self.oov_words += alignment.diagnostics.get("oov_word_count", 0)
        self.oov_chars += alignment.diagnostics.get("oov_char_count", 0)
        self.missing_words += expected_words - len(alignment.words)
        for w in alignment.words:
            if w.end <= w.start:
                self.zero_duration_words += 1
            if w.start < 0 or w.end > duration + 1e-6:
                self.invalid_timestamps += 1


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = select_clips(load_manifest(args), args)
    done_ids = finished_clip_ids(out_dir) if args.resume else set()
    aligner = VakyanshAligner(model_id=args.model_id, refinement=args.refinement, device=args.device)
    aligner.load(args.device)

    started = time.time()
    totals = align_clips(aligner, [rec for rec in selected if rec["id"] not in done_ids], out_dir, started)
    metrics = build_metrics(totals, len(selected), started)
    write_json(out_dir / "metrics.json", metrics)
    write_json(out_dir / "run_metadata.json", build_metadata(args, aligner))
    (out_dir / "validation_report.md").write_text(build_report(totals, metrics), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def load_manifest(args):
    """Read the manifest, adding each clip's audio path, transcript and duration under _ keys."""
    with Path(args.manifest).open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    for rec in records:
        rec["_audio_path"] = str(audio_path_for(rec, args.audio_root, args.audio_template))
        rec["_transcript"] = transcript_for(rec)
        rec["_duration"] = float(rec.get("duration", 0.0) or 0.0)
    return records


def select_clips(records, args):
    """Pick a random sample within the limits. The same seed always picks the same clips."""
    random.Random(args.seed).shuffle(records)
    selected = []
    total_hours = 0.0
    for rec in records:
        hours = rec["_duration"] / 3600.0
        if args.limit_hours > 0 and total_hours + hours > args.limit_hours and selected:
            continue
        selected.append(rec)
        total_hours += hours
        if args.limit_clips > 0 and len(selected) >= args.limit_clips:
            break
    return selected


def finished_clip_ids(out_dir):
    """Clips an earlier run already handled, whether they passed or failed."""
    rows = read_jsonl(out_dir / "per_clip_results.jsonl") + read_jsonl(out_dir / "failure_cases.jsonl")
    return {row.get("id") for row in rows}


def align_clips(aligner, records, out_dir, started):
    totals = Totals()
    words_path = out_dir / "per_word_results.csv"
    with (
        (out_dir / "per_clip_results.jsonl").open("a", encoding="utf-8") as clips_file,
        (out_dir / "failure_cases.jsonl").open("a", encoding="utf-8") as failures_file,
        words_path.open("a", newline="", encoding="utf-8") as words_file,
    ):
        word_writer = csv.writer(words_file)
        if words_path.stat().st_size == 0:
            word_writer.writerow(["clip_id", "word_index", "word", "start", "end", "status", "score"])

        for rec in records:
            totals.processed += 1
            totals.audio_seconds += rec["_duration"]
            alignment, failure = align_clip(aligner, rec)
            if failure:
                totals.failures += 1
                append_json(failures_file, failure)
                continue

            totals.add_success(alignment, rec["_duration"], len(rec["_transcript"].split()))
            append_json(clips_file, result_record(rec, alignment))
            for i, w in enumerate(alignment.words):
                word_writer.writerow([rec["id"], i, w.word, w.start, w.end, w.status, w.score])
            words_file.flush()

            if totals.processed % 10 == 0:
                rate = totals.processed / max(time.time() - started, 1)
                print(f"processed={totals.processed} ok={totals.successes} fail={totals.failures} rate={rate:.2f} clips/s", flush=True)
    return totals


def align_clip(aligner, rec):
    """Return (alignment, None), or (None, failure row) if the clip could not be aligned."""
    try:
        audio = load_audio(rec["_audio_path"], 16000)
        emission = aligner._get_emission(audio)
        alignment = aligner.align_emission(emission, Transcript(text=rec["_transcript"]), audio=audio,
                                           audio_duration=audio.shape[0] / 16000.0)
    except Exception as exc:
        return None, {"id": rec["id"], "error": str(exc)[:1000], "status": "failed"}
    if alignment.status == "failed":
        return None, {"id": rec["id"], "error": alignment.reason, "status": "failed",
                      "failed_words": alignment.failed_words}
    return alignment, None


def result_record(rec, alignment):
    """The manifest record with its word times replaced by the new ones."""
    result = {k: v for k, v in rec.items() if k not in ("_audio_path", "_transcript", "_duration")}
    result["hi_words"] = [{"w": w.word, "start": w.start, "end": w.end} for w in alignment.words]
    result["alignment"] = {
        key: getattr(alignment, key)
        for key in ("status", "method", "score", "failed_words", "reason", "diagnostics")
    }
    return result


def append_json(file, row):
    file.write(json.dumps(row, ensure_ascii=False) + "\n")
    file.flush()  # keep finished clips if the run is interrupted


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def build_metrics(totals, selected_count, started):
    elapsed = time.time() - started
    return {
        "total_clips_selected": selected_count,
        "processed": totals.processed,
        "successes": totals.successes,
        "failures": totals.failures,
        "success_rate": totals.successes / max(totals.processed, 1),
        "total_audio_seconds": round(totals.audio_seconds, 3),
        "success_audio_seconds": round(totals.success_seconds, 3),
        "failed_audio_seconds": round(totals.audio_seconds - totals.success_seconds, 3),
        "oov_word_count": totals.oov_words,
        "oov_char_count": totals.oov_chars,
        "invalid_timestamps": totals.invalid_timestamps,
        "zero_duration_words": totals.zero_duration_words,
        "missing_words": totals.missing_words,
        "throughput_clips_per_s": totals.processed / max(elapsed, 1e-9),
        "elapsed_seconds": round(elapsed, 3),
        "peak_memory_mb": _memory_mb(),
    }


def build_metadata(args, aligner):
    """Everything needed to repeat the run."""
    return {
        "git_commit": _git_commit(),
        "model_id": args.model_id,
        "model_revision": _model_revision(aligner),
        "tokenizer_version": getattr(aligner._processor.tokenizer, "version", None),
        "torch_version": torch.__version__,
        "torchaudio_version": _torchaudio_version(),
        "transformers_version": _transformers_version(),
        "device": args.device,
        "sampling_rate": 16000,
        "random_seed": args.seed,
        "manifest": str(Path(args.manifest)),
        "manifest_hash": manifest_hash(args.manifest),
        "limit_hours": args.limit_hours,
        "limit_clips": args.limit_clips,
        "refinement": args.refinement,
        "frame_seconds": aligner.frame_seconds,
        "blank_id": aligner.blank_id,
    }


def build_report(totals, metrics):
    failed_seconds = totals.audio_seconds - totals.success_seconds
    return "\n".join([
        "# Validation Report",
        "",
        f"- Total clips selected: {metrics['total_clips_selected']}",
        f"- Processed: {totals.processed}",
        f"- Successes: {totals.successes}",
        f"- Failures: {totals.failures}",
        f"- Success rate: {metrics['success_rate']:.4f}",
        f"- Total audio: {totals.audio_seconds/3600:.3f} h",
        f"- Success audio: {totals.success_seconds/3600:.3f} h",
        f"- Failed audio: {failed_seconds/3600:.3f} h",
        f"- OOV words: {totals.oov_words}",
        f"- OOV chars: {totals.oov_chars}",
        f"- Invalid timestamps: {totals.invalid_timestamps}",
        f"- Zero-duration words: {totals.zero_duration_words}",
        f"- Missing words: {totals.missing_words}",
        f"- Throughput: {metrics['throughput_clips_per_s']:.2f} clips/s",
        f"- Elapsed: {metrics['elapsed_seconds']:.1f} s",
        "",
        "See per_clip_results.jsonl, per_word_results.csv, failure_cases.jsonl.",
    ])


def _memory_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return None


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
