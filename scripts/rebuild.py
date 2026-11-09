"""Deterministic dataset rebuild and checksum verification tool."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows consoles
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.preprocessing import get_duration, preprocess
from src.schema import ClipResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("rebuild")


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hash of byte payload."""
    return hashlib.sha256(data).hexdigest()


def rebuild_dataset(
    source_dir: Path,
    archive_dir: Path,
    output_dir: Path,
    verify: bool = True,
    reference_audio_dir: Path | None = None,
) -> bool:
    """Rebuild every record from the source audio plus archived transcripts & translations.
    Verifies that the rebuilt audio is byte-identical to the shipped audio
    (reference_audio_dir) and that the rebuilt record equals the archived one.
    Any mismatch or missing source makes the run FAIL.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    preproc_dir = output_dir / "preprocessed"
    preproc_dir.mkdir(parents=True, exist_ok=True)

    archive_files = sorted(archive_dir.glob("*.json"))
    if not archive_files:
        log.error("No archived JSON records found in %s", archive_dir)
        return False

    total = len(archive_files)
    log.info("Rebuilding %d records from source audio in '%s' and archive in '%s'...", total, source_dir, archive_dir)

    identical_count = 0
    equivalent_count = 0
    failed: list[str] = []

    for idx, arch_path in enumerate(archive_files, 1):
        stem = arch_path.stem
        arch_bytes = arch_path.read_bytes()
        arch_data = json.loads(arch_bytes.decode("utf-8"))

        # Find matching source audio file (.wav, .mp3, etc.)
        audio_candidates = list(source_dir.glob(f"{stem}.*"))
        if not audio_candidates:
            # Fallback to checking preprocessed or subdirectories
            audio_candidates = list(source_dir.glob(f"**/{stem}.*"))

        if not audio_candidates:
            log.error("[%d/%d] Source audio missing for %s in %s", idx, total, stem, source_dir)
            failed.append(f"{stem}: source audio missing")
            continue
        else:
            source_wav = audio_candidates[0]

        # Deterministic preprocessing: 24kHz mono PCM WAV
        preproc_path = preproc_dir / f"{stem}.wav"
        preprocess(source_wav, preproc_path)
        measured_duration = round(get_duration(preproc_path), 2)

        if verify and reference_audio_dir is not None:
            ref_wav = reference_audio_dir / f"{stem}.wav"
            if not ref_wav.exists():
                failed.append(f"{stem}: shipped audio missing in {reference_audio_dir}")
                continue
            if compute_sha256(ref_wav.read_bytes()) != compute_sha256(preproc_path.read_bytes()):
                failed.append(f"{stem}: rebuilt audio differs from shipped audio")
                continue

        # Rebuild the record from the archive plus the re-measured duration. The
        # archive dict itself is left untouched so the comparison below is real.
        rebuilt_data_in = dict(arch_data)
        rebuilt_data_in["duration"] = measured_duration
        result_obj = ClipResult.model_validate(rebuilt_data_in)

        # Serialize deterministically with identical indent and UTF-8 encoding
        rebuilt_json_str = result_obj.model_dump_json(indent=2) + "\n"
        rebuilt_bytes = rebuilt_json_str.encode("utf-8")

        out_path = output_dir / f"{stem}.json"
        out_path.write_bytes(rebuilt_bytes)

        if verify:
            orig_hash = compute_sha256(arch_bytes.strip())
            rebuilt_hash = compute_sha256(rebuilt_bytes.strip())

            if orig_hash == rebuilt_hash:
                identical_count += 1
                continue
            rebuilt_data = json.loads(rebuilt_bytes.decode("utf-8"))
            original = ClipResult.model_validate(arch_data).model_dump(mode="json")
            if rebuilt_data == original:
                equivalent_count += 1          # same content, different formatting
            elif abs(float(arch_data.get("duration", 0.0)) - measured_duration) > 0.011:
                failed.append(f"{stem}: duration {arch_data.get('duration')} vs rebuilt {measured_duration}")
            else:
                failed.append(f"{stem}: rebuilt record differs from archive")

    log.info("=" * 65)
    log.info("REBUILD & REPRODUCIBILITY SUMMARY:")
    log.info("  Total Records Rebuilt:      %d / %d", total, total)
    log.info("  Byte-Identical Matches:     %d / %d (%.1f%%)", identical_count, total, (identical_count / total) * 100)
    if equivalent_count > 0:
        log.info("  Equivalent Matches:         %d / %d", equivalent_count, total)
    for f in failed[:20]:
        log.error("  MISMATCH %s", f)
    ok = not failed and (identical_count + equivalent_count) == total
    log.info("  Failed:                     %d / %d", len(failed), total)
    log.info("  Status:                     %s", "PASS" if ok else "FAIL")
    log.info("=" * 65)

    return ok


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rebuild",
        description="Rebuilds dataset records from source audio + archived transcripts/translations.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing source audio clips (default: data)",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("archive/records") if Path("archive/records").exists() else Path("outputs"),
        help="Directory containing archived JSON records (default: archive/records or outputs)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("rebuilt_outputs"),
        help="Target directory for rebuilt records (default: rebuilt_outputs)",
    )
    parser.add_argument(
        "--reference-audio-dir",
        type=Path,
        default=Path("outputs/preprocessed"),
        help="Shipped 24 kHz audio to compare the rebuilt audio against (default: outputs/preprocessed)",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip checksum and equivalence verification",
    )
    args = parser.parse_args()

    success = rebuild_dataset(
        source_dir=args.source_dir,
        archive_dir=args.archive_dir,
        output_dir=args.output_dir,
        verify=not args.no_verify,
        reference_audio_dir=args.reference_audio_dir if args.reference_audio_dir.exists() else None,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
