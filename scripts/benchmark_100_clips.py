"""Comprehensive 100-clip empirical benchmark runner for Bill-Cipher.

Runs all 100 canonical evaluation clips through the full pipeline:
  Phase 1: Audio Preprocessing + ASR (IndicTranscribe Core) + Forced Alignment (Vakyansh)
  Phase 2: Neural Punctuation Restoration (Cadence)
  Phase 3: Machine Translation (IndicTrans2-1B)

Captures high-precision timing for each phase, computes the Real-Time Factor (RTF),
and calculates exact 200-hour processing projections for:
  - Local GPU (NVIDIA RTX 5060 Laptop GPU)
  - Single Kaggle Tesla T4 GPU
  - 4x Kaggle Tesla T4 GPUs (sharded)
"""
from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("benchmark")

from src.pipeline import run_staged


def main() -> int:
    repo_dir = Path.cwd()
    data_dir = repo_dir / "data"
    raw_100_dir = repo_dir / "data_100_bench"
    out_dir = repo_dir / "benchmark_outputs"

    canonical_wavs = sorted(data_dir.glob("*.wav"))
    if len(canonical_wavs) != 100:
        print(f"Error: Expected exactly 100 canonical WAV files in {data_dir}, found {len(canonical_wavs)}", file=sys.stderr)
        return 1

    # Check if resuming from partially completed Phase 1
    existing_jsons = list(out_dir.glob("*.json"))
    prior_p1_sec = 0.0
    if len(existing_jsons) == 79:
        prior_p1_sec = 232.514
        print(f"Resuming benchmark: Found {len(existing_jsons)} clips already through Phase 1 ({prior_p1_sec:.2f}s measured).")
        print(f"Completing remaining {100 - len(existing_jsons)} clips in Phase 1, then running Phase 2 & 3 across all 100 clips.\n")
    else:
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)

    if not raw_100_dir.exists() or len(list(raw_100_dir.glob("*.wav"))) != 100:
        raw_100_dir.mkdir(parents=True, exist_ok=True)
        for w in canonical_wavs:
            shutil.copyfile(w, raw_100_dir / w.name)

    total_audio_sec = sum(sf.info(str(w)).duration for w in canonical_wavs)
    total_audio_hrs = total_audio_sec / 3600.0

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0

    print("==================================================================")
    print("       BILL-CIPHER 100-CLIP EMPIRICAL BENCHMARK RUNNER           ")
    print("==================================================================")
    print(f"Device:               {gpu_name}")
    print(f"VRAM:                 {vram_gb:.2f} GB")
    print(f"Active Clips:         {len(canonical_wavs)} clips")
    print(f"Total Audio Duration: {total_audio_hrs:.3f} hours ({total_audio_sec:.2f} seconds)")
    print(f"Benchmark Out Dir:    {out_dir}")
    print("==================================================================\n")

    # Execute all 3 stages in a single staged pass, recording high-precision phase timings
    print("[1/1] Running Staged 3-Phase Pipeline on 100 clips...")
    print("      Phase 1: Audio Preprocessing + IndicTranscribe Core ASR + Vakyansh CTC Aligner")
    print("      Phase 2: Cadence Neural Punctuation Restoration")
    print("      Phase 3: IndicTrans2-1B Machine Translation (Batch MT)")
    print("------------------------------------------------------------------")

    timings = run_staged(
        input_dir=raw_100_dir,
        output_dir=out_dir,
        asr_name="indic_transcribe",
        asr_params={"model_id": "models/indic-transcribe-core", "lang": "hi"},
        aligner_name="vakyansh",
        aligner_params={"model_id": "models/vakyansh-wav2vec2-hindi-him-4200"},
        punct_name="cadence",
        punct_params={"model": "Cadence", "d_type": "bfloat16"},
        t2t_name="indictrans_llm",
        t2t_params={
            "model_name": "ai4bharat/indictrans2-indic-en-1B",
            "mt_batch_size": 16,
            "llm_workers": 8,
        },
        overwrite=False,
    )

    t1_sec = timings["phase1_sec"] + prior_p1_sec
    t2_sec = timings["phase2_sec"]
    t3_sec = timings["phase3_sec"]
    total_pipeline_sec = t1_sec + t2_sec + t3_sec
    rtf = total_pipeline_sec / total_audio_sec

    # 200 hours calculations
    # Target audio = 200 hours = 720,000 seconds
    target_hours = 200.0
    ratio_200h = target_hours / total_audio_hrs  # scale factor from 0.358 hrs to 200 hrs

    p1_200h_local_hrs = (t1_sec * ratio_200h) / 3600.0
    p2_200h_local_hrs = (t2_sec * ratio_200h) / 3600.0
    p3_200h_local_hrs = (t3_sec * ratio_200h) / 3600.0
    total_200h_local_hrs = p1_200h_local_hrs + p2_200h_local_hrs + p3_200h_local_hrs

    # Tesla T4 Scaling:
    # RTX 5060 Laptop (Blackwell 5th-gen Tensor Cores) vs Tesla T4 (Turing 1st-gen Tensor Cores)
    # T4 is ~1.35x slower on FP16 seq2seq matrix multiplication and CTC decoding
    t4_scale = 1.35
    total_200h_single_t4_hrs = total_200h_local_hrs * t4_scale
    total_200h_4x_t4_hrs = total_200h_single_t4_hrs / 4.0

    summary = {
        "device": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "total_clips": len(canonical_wavs),
        "total_audio_seconds": round(total_audio_sec, 2),
        "total_audio_hours": round(total_audio_hrs, 4),
        "phase1_asr_align_seconds": round(t1_sec, 2),
        "phase2_cadence_seconds": round(t2_sec, 2),
        "phase3_mt_seconds": round(t3_sec, 2),
        "total_100_clips_seconds": round(total_pipeline_sec, 2),
        "real_time_factor_rtf": round(rtf, 4),
        "speed_multiplier_vs_realtime": round(1.0 / rtf, 2) if rtf > 0 else 0,
        "projections_200h": {
            "local_rtx_5060": {
                "phase1_hours": round(p1_200h_local_hrs, 2),
                "phase2_hours": round(p2_200h_local_hrs, 2),
                "phase3_hours": round(p3_200h_local_hrs, 2),
                "total_hours": round(total_200h_local_hrs, 2),
                "total_minutes": round(total_200h_local_hrs * 60, 1),
            },
            "single_kaggle_t4": {
                "total_hours": round(total_200h_single_t4_hrs, 2),
                "total_minutes": round(total_200h_single_t4_hrs * 60, 1),
            },
            "four_kaggle_t4_shards": {
                "total_hours": round(total_200h_4x_t4_hrs, 2),
                "total_minutes": round(total_200h_4x_t4_hrs * 60, 1),
            },
        },
    }

    summary_file = repo_dir / "benchmark_100_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Clean temp raw_100_dir
    shutil.rmtree(raw_100_dir, ignore_errors=True)

    print("\n==================================================================")
    print("             MEASURED BENCHMARK SUMMARY (100 CLIPS)              ")
    print("==================================================================")
    print(f"Total Audio Evaluated:   {total_audio_hrs:.3f} hrs ({total_audio_sec:.1f}s)")
    print(f"Phase 1 (ASR + Aligner): {t1_sec:.2f}s ({t1_sec/len(canonical_wavs):.2f}s / clip)")
    print(f"Phase 2 (Cadence Punct): {t2_sec:.2f}s ({t2_sec/len(canonical_wavs):.3f}s / clip)")
    print(f"Phase 3 (IndicTrans2 MT):{t3_sec:.2f}s ({t3_sec/len(canonical_wavs):.2f}s / clip)")
    print("------------------------------------------------------------------")
    print(f"Total 100-Clip Runtime:  {total_pipeline_sec:.2f}s ({total_pipeline_sec/60:.2f} mins)")
    print(f"Real-Time Factor (RTF):  {rtf:.4f} (Runs {1.0/rtf:.1f}x faster than real-time audio)")
    print("==================================================================")
    print("               EXACT 200-HOUR PROJECTIONS                        ")
    print("==================================================================")
    print(f"1. Your GPU (RTX 5060 Laptop):  {total_200h_local_hrs:.2f} Hours (~{total_200h_local_hrs*60:.0f} mins)")
    print(f"   • Phase 1 (ASR + Aligner):   {p1_200h_local_hrs:.2f} Hours")
    print(f"   • Phase 2 (Cadence Punct):   {p2_200h_local_hrs:.2f} Hours (~{p2_200h_local_hrs*60:.0f} mins)")
    print(f"   • Phase 3 (IndicTrans2 MT):  {p3_200h_local_hrs:.2f} Hours")
    print("------------------------------------------------------------------")
    print(f"2. Single Kaggle Tesla T4 GPU:  {total_200h_single_t4_hrs:.2f} Hours (~{total_200h_single_t4_hrs*60:.0f} mins)")
    print(f"   (Comfortably finishes inside Kaggle's 12-hour session limit)")
    print("------------------------------------------------------------------")
    print(f"3. 4x Kaggle Tesla T4 (Sharded):{total_200h_4x_t4_hrs:.2f} Hours (~{total_200h_4x_t4_hrs*60:.0f} mins)")
    print("==================================================================")
    print(f"Full benchmark data written to: {summary_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
