"""Validate manifest.jsonl and audio clips against Part A specification."""
from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterator

# Ensure UTF-8 output on Windows consoles to prevent cp1252 UnicodeEncodeError
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path

import soundfile as sf

SENTENCE_FINAL = ("।", "?", "!", ".", "॥")
_DIGIT = re.compile(r"[0-9०-९]")
_LATIN = re.compile(r"[A-Za-z]")


def check_fields(rec: dict) -> Iterator[str]:
    for k in ("id", "audio", "duration", "source", "sentences", "hi_words", "translation_method"):
        if k not in rec:
            yield f"Missing required field '{k}'"

    src = rec.get("source", {})
    for k in ("corpus", "source_file", "start", "end", "synthetic"):
        if src.get(k) in (None, ""):
            yield f"Source field '{k}' is empty"
    if src.get("synthetic"):
        for k in ("model", "voice"):
            if not src.get(k):
                yield f"Synthetic record requires source.{k}"


def check_audio(rec: dict, info) -> Iterator[str]:
    if info.channels != 1:
        yield f"Audio channels {info.channels} != 1 (must be mono)"
    if info.samplerate != 24000:
        yield f"Audio samplerate {info.samplerate} != 24000 Hz"
    if info.subtype != "PCM_16":
        yield f"Audio subtype {info.subtype} != PCM_16"

    actual = info.frames / info.samplerate
    claimed = rec.get("duration", 0.0)
    if abs(actual - claimed) > 0.05:
        yield f"Duration mismatch in manifest ({claimed:.3f}s) vs audio ({actual:.3f}s)"
    if actual > 60.0:
        yield f"Duration ({actual:.1f}s) exceeds 60s limit"


def check_sentences(sentences: list[dict]) -> Iterator[str]:
    if not sentences:
        yield "No sentences in record"
    for s in sentences:
        text = s.get("hi_text", "").strip()
        if not text:
            yield "Empty hi_text"
        if not text.endswith(SENTENCE_FINAL):
            yield f"hi_text does not end with sentence-final punctuation: {text[-10:]}"
        if _DIGIT.search(text):
            yield f"hi_text contains digits (must be spoken words in IndicVoices Level 1): '{text[:40]}...'"
        if _LATIN.search(text):
            yield f"hi_text contains Latin characters (English words must be in Devanagari): '{text[:40]}...'"
        if s.get("hi_start") is None or s.get("hi_end") is None:
            yield "Sentence start/end timestamps missing"
        if not s.get("en_text", "").strip():
            yield "Empty en_text"
        for k in ("hi_punctuated", "hi_text_whisper"):
            if k in s:
                yield f"Forbidden non-standard key '{k}' found in sentence"


def check_words(words: list[dict]) -> Iterator[str]:
    """Only the first problem is reported: one bad word usually throws off the ones after it."""
    if not words:
        yield "Missing hi_words alignment"

    last_start, last_end = -1.0, 0.0
    for w in words:
        word, start, end = w.get("w", ""), w.get("start", 0.0), w.get("end", 0.0)
        if _DIGIT.search(word):
            yield f"Word '{word}' contains digits (must be spoken words)"
            return
        if _LATIN.search(word):
            yield f"Word '{word}' contains Latin characters (English words must be Devanagari)"
            return
        if start < 0 or end < start or start < last_start - 1e-6:
            yield f"Word times not ordered at '{word}' (start={start}, end={end})"
            return
        if start < last_end - 0.05:
            yield f"Word '{word}' overlaps previous word by >50ms"
            return
        last_start, last_end = start, end


def validate_manifest(dataset_dir: Path = Path("dataset")) -> int:
    """Check every record and its audio, print a summary, and return 0 if there are no problems."""
    manifest_path = dataset_dir / "manifest.jsonl"
    if not manifest_path.exists():
        print(f"Error: manifest file not found at {manifest_path}", file=sys.stderr)
        return 1

    lines = [line.strip() for line in manifest_path.read_text(encoding="utf-8").split("\n") if line.strip()]
    print(f"Validating {len(lines)} records in {manifest_path} against Part A (§3 & §5.2)...")

    issues: list[str] = []
    seen_ids: set[str] = set()
    total_sec = 0.0
    for i, line in enumerate(lines, 1):
        try:
            rec = json.loads(line)
        except Exception as e:
            issues.append(f"Line {i}: Invalid JSON: {e}")
            continue

        rid = rec.get("id", f"line_{i}")
        problems = ["Duplicate record ID"] if rid in seen_ids else []
        seen_ids.add(rid)
        problems += check_fields(rec)
        audio_path = dataset_dir / rec.get("audio", "")
        if audio_path.exists():
            info = sf.info(str(audio_path))
            problems += check_audio(rec, info)
            total_sec += info.frames / info.samplerate
        else:
            problems.append(f"Audio file not found: {audio_path}")
        problems += check_sentences(rec.get("sentences", []))
        problems += check_words(rec.get("hi_words", []))
        issues += [f"{rid}: {problem}" for problem in problems]

    print("\n--- VALIDATION SUMMARY ---")
    print(f"Total Records: {len(lines)}")
    print(f"Total Duration: {total_sec / 3600.0:.3f} hours ({total_sec:.2f} seconds)")
    if issues:
        print(f"RESULT: FAIL - Found {len(issues)} issues:")
        for issue in issues[:15]:
            print(f"  [X] {issue}")
        return 1
    print("RESULT: PASS - 100% COMPLIANT WITH ALL PART A & SECTION 5.2 RULES!")
    return 0


if __name__ == "__main__":
    sys.exit(validate_manifest())
