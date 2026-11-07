"""Export the Part A dataset in the Sarvam §5.2 format.

Reads per-clip records in outputs/<stem>.json and outputs:
  dataset/manifest.jsonl   one §5.2 record per line
  dataset/audio/<id>.wav   the 24 kHz mono PCM_16 clip each record points to

Guarantees 100% compliance with Section 5.2 and Section 3 Part A:
- id, audio, duration, source, sentences, hi_words, translation_method
- No empty source fields
- No non-standard fields (no hi_punctuated, no hi_text_whisper)
- hi_text holds the punctuated verbatim text ending in । / ? / !

usage: uv run python scripts/export_manifest.py [--outputs outputs] [--dest dataset]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys

# Ensure UTF-8 output on Windows consoles to prevent cp1252 UnicodeEncodeError
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path

import soundfile as sf

from src.normalizer import ensure_sentence_final_punctuation, normalize_indic_verbatim
from src.schema import ClipResult


def main() -> int:
    """Build and export Part A dataset manifest.jsonl and 24 kHz WAV clips."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--dest", type=Path, default=Path("dataset"))
    args = ap.parse_args()

    outputs_dir = args.outputs
    dest_dir = args.dest
    audio_dir = dest_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    manifest_lines = []
    total_duration = 0.0
    records_count = 0

    json_files = sorted(outputs_dir.glob("*.json"))
    if not json_files:
        print(f"Error: No JSON outputs found in {outputs_dir}", file=sys.stderr)
        return 1

    for p in json_files:
        data = json.loads(p.read_text(encoding="utf-8"))
        if "sentences" not in data or not data["sentences"]:
            continue

        stem = p.stem
        # Validate through ClipResult schema
        try:
            record = ClipResult.model_validate(data)
        except Exception as e:
            print(f"Error validating {p.name}: {e}", file=sys.stderr)
            return 1

        # Check source audio exists
        src_audio = outputs_dir / "preprocessed" / f"{stem}.wav"
        if not src_audio.exists():
            print(f"Error: Audio file not found for {stem} at {src_audio}", file=sys.stderr)
            return 1

        # Verify audio properties: 24 kHz, 1-channel, PCM_16
        info = sf.info(str(src_audio))
        if info.samplerate != 24000:
            print(f"Error: {src_audio.name} samplerate is {info.samplerate}, must be 24000", file=sys.stderr)
            return 1
        if info.channels != 1:
            print(f"Error: {src_audio.name} has {info.channels} channels, must be mono", file=sys.stderr)
            return 1
        if info.subtype != "PCM_16":
            print(f"Error: {src_audio.name} subtype is {info.subtype}, must be PCM_16", file=sys.stderr)
            return 1

        dst_audio = audio_dir / f"{stem}.wav"
        if not dst_audio.exists() or dst_audio.stat().st_size != src_audio.stat().st_size:
            shutil.copyfile(src_audio, dst_audio)

        # Output record matching relative path in dataset/
        manifest_rec = record.model_dump()
        manifest_rec["audio"] = f"audio/{stem}.wav"

        # Ensure sentence-final punctuation on hi_text
        for sent in manifest_rec["sentences"]:
            sent["hi_text"] = ensure_sentence_final_punctuation(normalize_indic_verbatim(sent["hi_text"]))
            # Strip non-standard fields if any leaked
            sent.pop("hi_punctuated", None)
            sent.pop("hi_text_whisper", None)

        manifest_lines.append(json.dumps(manifest_rec, ensure_ascii=False))
        total_duration += record.duration
        records_count += 1

    manifest_file = dest_dir / "manifest.jsonl"
    manifest_file.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    hours = total_duration / 3600.0
    print(f"Successfully exported {records_count} records ({hours:.3f} hours) to {manifest_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
