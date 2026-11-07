"""Export the Part A dataset in the Sarvam §5.2 format.

Reads the per-clip records in outputs/<stem>.json and the source provenance in
provenance/sources.json, and writes:
  dataset/manifest.jsonl   one §5.2 record per line
  dataset/audio/<id>.wav   the 24 kHz mono PCM_16 clip each record points to

Clips from corpora named with --exclude are left out. Any clip whose
provenance is missing or has an empty source field stops the export: the gate
forbids empty source fields, so there are no placeholders.

usage: uv run python scripts/export_manifest.py [--outputs outputs] [--dest dataset] [--exclude gramvaani]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

SOURCE_FIELDS = ("corpus", "source_file", "start", "end")


def clean_hindi(text: str) -> str:
    """Drop the dangling hyphen Cadence puts between compound words ("माता- पिता").

    Only the hyphen goes; the words, and so their timings, stay the same.
    """
    return re.sub(r"-\s+", " ", text).strip()


def load_records(outputs_dir: Path) -> dict[str, dict]:
    records = {}
    for path in sorted(outputs_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "sentences" in data and "hi_words" in data:
            records[path.stem] = data
    return records


def to_manifest_record(stem: str, rec: dict, src: dict) -> dict:
    sentences = []
    for s in rec["sentences"]:
        sent = {
            # The verbatim transcript is the punctuated one: every sentence must
            # end with sentence-final punctuation.
            "hi_text": clean_hindi(s.get("hi_punctuated") or s["hi_text"]),
            "hi_start": s["hi_start"],
            "hi_end": s["hi_end"],
            "en_text": s["en_text"],
        }
        if s.get("en_alt"):
            sent["en_alt"] = list(s["en_alt"])
        sentences.append(sent)

    source = {k: src[k] for k in SOURCE_FIELDS}
    source["synthetic"] = bool(src.get("synthetic", False))
    if source["synthetic"]:
        source["model"] = src["model"]
        source["voice"] = src["voice"]

    out = {
        "id": stem,
        "audio": f"audio/{stem}.wav",
        "duration": rec["duration"],
    }
    if src.get("speaker_id"):
        out["speaker_id"] = src["speaker_id"]
    out.update({
        "source": source,
        "sentences": sentences,
        "hi_words": [{"w": w["w"], "start": w["start"], "end": w["end"]} for w in rec["hi_words"]],
        "translation_method": rec["translation_method"],
    })
    return out


def missing_source_fields(src: dict | None) -> list[str]:
    if not src:
        return list(SOURCE_FIELDS)
    missing = [k for k in SOURCE_FIELDS if src.get(k) in (None, "")]
    if src.get("synthetic"):
        missing += [k for k in ("model", "voice") if not src.get(k)]
    return missing


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--provenance", type=Path, default=Path("provenance/sources.json"))
    ap.add_argument("--dest", type=Path, default=Path("dataset"))
    ap.add_argument("--exclude", default="", help="comma-separated corpora to leave out, e.g. gramvaani")
    args = ap.parse_args()

    excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}
    records = load_records(args.outputs)
    provenance = json.loads(args.provenance.read_text(encoding="utf-8")) if args.provenance.exists() else {}

    selected, problems = [], []
    for stem, rec in records.items():
        corpus = (provenance.get(stem) or {}).get("corpus") or stem.rsplit("_", 1)[0]
        if corpus in excluded:
            continue
        missing = missing_source_fields(provenance.get(stem))
        if missing:
            problems.append(f"{stem}: missing source fields {missing}")
            continue
        audio = args.outputs / "preprocessed" / f"{stem}.wav"
        if not audio.exists():
            problems.append(f"{stem}: audio not found at {audio}")
            continue
        selected.append((stem, rec, provenance[stem], audio))

    if problems:
        print(f"Export stopped: {len(problems)} clip(s) can't be exported without empty fields:", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        return 1

    audio_dir = args.dest / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for stem, rec, src, audio in selected:
        shutil.copyfile(audio, audio_dir / f"{stem}.wav")
        lines.append(json.dumps(to_manifest_record(stem, rec, src), ensure_ascii=False))
    (args.dest / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    hours = sum(r["duration"] for _, r, _, _ in selected) / 3600
    print(f"Wrote {len(selected)} records ({hours:.3f} h) to {args.dest / 'manifest.jsonl'}; "
          f"excluded corpora: {sorted(excluded) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
