"""Prepare balanced 100-clip Hindi evaluation dataset from raw sources."""
from __future__ import annotations

import argparse
import json
import logging
import random
import subprocess
import sys
from pathlib import Path

import soundfile as sf

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("prepare_clips")

TARGET_DISTRIBUTION = {
    "indicvoices": {"count": 40, "style": "extempore", "prefix": "indicvoices"},
    "gramvaani": {"count": 20, "style": "extempore", "prefix": "gramvaani"},
    "shrutilipi": {"count": 20, "style": "extempore", "prefix": "shrutilipi"},
    "rasa": {"count": 20, "style": "read", "prefix": "rasa"},
}

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def slice_audio(
    src_path: Path,
    dst_path: Path,
    min_duration: float = 10.0,
    max_duration: float = 30.0,
) -> tuple[float, float, float] | None:
    """Randomly extract a 10-30s slice from audio. Returns (start, end, duration) or None if too short."""
    try:
        info = sf.info(str(src_path))
    except Exception as e:
        log.warning("Could not read %s: %s", src_path.name, e)
        return None

    total_sec = info.duration
    if total_sec < min_duration:
        return None

    clip_len = random.uniform(min_duration, min(max_duration, total_sec))
    max_start = max(0.0, total_sec - clip_len)
    start_sec = random.uniform(0.0, max_start)
    end_sec = start_sec + clip_len

    start_frame = int(start_sec * info.samplerate)
    stop_frame = int(end_sec * info.samplerate)

    data, sr = sf.read(str(src_path), start=start_frame, stop=stop_frame)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_path), data, sr)

    return round(start_sec, 2), round(end_sec, 2), round(clip_len, 2)


def collect_audio_files(directory: Path) -> list[Path]:
    """Find all audio files recursively in directory."""
    return sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def process_dataset(
    dataset_name: str,
    source_dir: Path,
    output_dir: Path,
    needed_count: int,
    style: str,
    min_dur: float,
    max_dur: float,
) -> list[dict]:
    """Sample and cut `needed_count` clips from source_dir."""
    all_files = collect_audio_files(source_dir)
    if not all_files:
        log.warning("No audio files found in %s", source_dir)
        return []

    random.shuffle(all_files)
    results: list[dict] = []
    clip_num = 1

    for src in all_files:
        if len(results) >= needed_count:
            break

        dst_filename = f"{dataset_name}_{clip_num:03d}.wav"
        dst_path = output_dir / dst_filename

        timing = slice_audio(src, dst_path, min_dur, max_dur)
        if timing is None:
            continue

        start_s, end_s, dur_s = timing
        results.append({
            "clip": dst_filename,
            "dataset": dataset_name,
            "style": style,
            "source_file": src.name,
            "duration": dur_s,
            "slice_start": start_s,
            "slice_end": end_s,
        })
        log.info("Saved %s (%.2fs, from %s)", dst_filename, dur_s, src.name)
        clip_num += 1

    if len(results) < needed_count:
        log.warning(
            "Only extracted %d / %d clips for %s (check clip durations in source)",
            len(results), needed_count, dataset_name,
        )
    return results


def generate_synthetic_clips(output_dir: Path) -> list[dict]:
    """Generate 100 sample clips matching the distribution using Windows TTS to test the pipeline immediately."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    # Hindi phrases repeated to ensure 10-30s duration
    phrases = [
        "नमस्ते, यह बिल साइफर ऑडियो पाइपलाइन का परीक्षण है।",
        "कृत्रिम बुद्धिमत्ता और मशीन लर्निंग भाषा प्रसंस्करण में महत्वपूर्ण भूमिका निभाते हैं।",
        "ध्वनि को प्रोसेस करके पाठ और समय अंतराल उत्पन्न किया जाता है।",
        "भारतीय भाषाओं के लिए स्वचालित वाक् पहचान प्रणाली बहुत उपयोगी है।",
    ]

    for name, spec in TARGET_DISTRIBUTION.items():
        needed = spec["count"]
        style = spec["style"]
        log.info("Synthesizing %d clips for %s (%s)...", needed, name, style)

        for i in range(1, needed + 1):
            dst_filename = f"{name}_{i:03d}.wav"
            dst_path = output_dir / dst_filename

            # Random duration between 10 and 28 seconds (number of repeated sentences)
            reps = random.randint(3, 7)
            text_to_speak = " ".join(random.choices(phrases, k=reps))

            ps_cmd = (
                f'Add-Type -AssemblyName System.Speech; '
                f'$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; '
                f'$s.SetOutputToWaveFile("{dst_path}"); '
                f'$s.Speak("{text_to_speak}"); '
                f'$s.Dispose()'
            )
            subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)

            info = sf.info(str(dst_path))
            dur = round(info.duration, 2)

            results.append({
                "clip": dst_filename,
                "dataset": name,
                "style": style,
                "source_file": "synthetic_speech",
                "duration": dur,
                "slice_start": 0.0,
                "slice_end": dur,
            })
            log.info("Created %s (%.2fs)", dst_filename, dur)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract 100 audio clips (10-30s) across GramVaani, Rasa, IndicVoices, Shrutilipi",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data"),
        help="Target folder for audio clips (default: data/)",
    )
    parser.add_argument(
        "--gramvaani-dir", type=Path,
        help="Directory containing GramVaani audio clips",
    )
    parser.add_argument(
        "--rasa-dir", type=Path,
        help="Directory containing Rasa (read) audio clips",
    )
    parser.add_argument(
        "--indicvoices-dir", type=Path,
        help="Directory containing IndicVoices (extempore) audio clips",
    )
    parser.add_argument(
        "--shrutilipi-dir", type=Path,
        help="Directory containing Shrutilipi audio clips",
    )
    parser.add_argument(
        "--source-root", type=Path,
        help="Parent directory containing subfolders named gramvaani, rasa, indicvoices, shrutilipi",
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Generate 100 test speech clips (10-30s) using Windows TTS to test pipeline immediately",
    )
    parser.add_argument(
        "--min-dur", type=float, default=10.0, help="Minimum clip duration in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--max-dur", type=float, default=30.0, help="Maximum clip duration in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducible selection (default: 42)",
    )

    args = parser.parse_args()
    random.seed(args.seed)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict] = []

    if args.synthetic:
        log.info("Generating 100 synthetic test clips matching the target distribution...")
        manifest_entries = generate_synthetic_clips(output_dir)
    else:
        # Resolve source dirs
        source_dirs = {
            "indicvoices": args.indicvoices_dir or (args.source_root / "indicvoices" if args.source_root else None),
            "gramvaani": args.gramvaani_dir or (args.source_root / "gramvaani" if args.source_root else None),
            "shrutilipi": args.shrutilipi_dir or (args.source_root / "shrutilipi" if args.source_root else None),
            "rasa": args.rasa_dir or (args.source_root / "rasa" if args.source_root else None),
        }

        missing = [name for name, d in source_dirs.items() if not d or not d.is_dir()]
        if missing:
            log.error(
                "Missing source directory for: %s.\nProvide --%s-dir <path> or use --synthetic to test pipeline right away.",
                ", ".join(missing), missing[0],
            )
            sys.exit(1)

        for name, spec in TARGET_DISTRIBUTION.items():
            src_dir = source_dirs[name]
            assert src_dir is not None
            log.info("Processing %s from %s (target: %d clips, %s)...", name, src_dir, spec["count"], spec["style"])
            entries = process_dataset(
                dataset_name=name,
                source_dir=src_dir,
                output_dir=output_dir,
                needed_count=spec["count"],
                style=spec["style"],
                min_dur=args.min_dur,
                max_dur=args.max_dur,
            )
            manifest_entries.extend(entries)

    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest_entries, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Done! Processed %d total clips into %s. Manifest saved to %s", len(manifest_entries), output_dir, manifest_path)


if __name__ == "__main__":
    main()
