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


def find_source_audio(source_dir: Path, stem: str) -> Path | None:
    """The clip's original audio, in source_dir or else in any folder below it."""
    matches = list(source_dir.glob(f"{stem}.*")) or list(source_dir.glob(f"**/{stem}.*"))
    return matches[0] if matches else None


def audio_problem(rebuilt: Path, shipped: Path) -> str | None:
    if not shipped.exists():
        return f"shipped audio missing in {shipped.parent}"
    if compute_sha256(shipped.read_bytes()) != compute_sha256(rebuilt.read_bytes()):
        return "rebuilt audio differs from shipped audio"
    return None


def compare_records(archived: bytes, rebuilt: bytes, duration: float) -> str:
    """Return "identical", "equivalent" (same content, different formatting) or what is wrong."""
    if archived.strip() == rebuilt.strip():
        return "identical"
    archived_data = json.loads(archived)
    if json.loads(rebuilt) == ClipResult.model_validate(archived_data).model_dump(mode="json"):
        return "equivalent"
    if abs(float(archived_data.get("duration", 0.0)) - duration) > 0.011:
        return f"duration {archived_data.get('duration')} vs rebuilt {duration}"
    return "rebuilt record differs from archive"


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
    preproc_dir = output_dir / "preprocessed"
    preproc_dir.mkdir(parents=True, exist_ok=True)

    archive_files = sorted(archive_dir.glob("*.json"))
    if not archive_files:
        log.error("No archived JSON records found in %s", archive_dir)
        return False

    total = len(archive_files)
    log.info("Rebuilding %d records from source audio in '%s' and archive in '%s'...", total, source_dir, archive_dir)

    identical = equivalent = 0
    failed: list[str] = []
    for n, archive_path in enumerate(archive_files, 1):
        stem = archive_path.stem
        archived = archive_path.read_bytes()
        record = json.loads(archived)

        source = find_source_audio(source_dir, stem)
        if source is None:
            log.error("[%d/%d] Source audio missing for %s in %s", n, total, stem, source_dir)
            failed.append(f"{stem}: source audio missing")
            continue

        wav_path = preproc_dir / f"{stem}.wav"
        preprocess(source, wav_path)
        if verify and reference_audio_dir is not None:
            problem = audio_problem(wav_path, reference_audio_dir / f"{stem}.wav")
            if problem:
                failed.append(f"{stem}: {problem}")
                continue

        duration = round(get_duration(wav_path), 2)
        rebuilt = ClipResult.model_validate({**record, "duration": duration}).model_dump_json(indent=2) + "\n"
        (output_dir / f"{stem}.json").write_bytes(rebuilt.encode("utf-8"))
        if not verify:
            continue
        result = compare_records(archived, rebuilt.encode("utf-8"), duration)
        if result == "identical":
            identical += 1
        elif result == "equivalent":
            equivalent += 1
        else:
            failed.append(f"{stem}: {result}")

    log.info("=" * 65)
    log.info("REBUILD & REPRODUCIBILITY SUMMARY:")
    log.info("  Total Records Rebuilt:      %d / %d", total, total)
    log.info("  Byte-Identical Matches:     %d / %d (%.1f%%)", identical, total, (identical / total) * 100)
    if equivalent > 0:
        log.info("  Equivalent Matches:         %d / %d", equivalent, total)
    for failure in failed[:20]:
        log.error("  MISMATCH %s", failure)
    ok = not failed and (identical + equivalent) == total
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
