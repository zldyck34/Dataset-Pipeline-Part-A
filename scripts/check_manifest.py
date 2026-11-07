"""Check a Part A manifest against the §3 Part A and §5.2 rules we know of.

This is not the official validator (validate_part_a.py from
part_a_validator_and_samples.zip); run that too before submitting.

usage: uv run python scripts/check_manifest.py [dataset/manifest.jsonl]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import soundfile as sf

LATIN = re.compile(r"[A-Za-z]")
DIGITS = re.compile(r"[0-9०-९]")
SENTENCE_END = ("।", "?", "!", ".", "॥")
MAX_CLIP_S = 60.0
MAX_HOURS = 200.0
EPS = 0.011  # times and durations are rounded to 0.01 s


def is_empty(v: object) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def check_record(rec: dict, root: Path) -> list[str]:
    errs: list[str] = []
    for key in ("id", "audio", "duration", "source", "sentences", "hi_words", "translation_method"):
        if key not in rec or is_empty(rec[key]):
            errs.append(f"missing or empty field '{key}'")
    if errs:
        return errs

    dur = rec["duration"]
    if not 0 < dur <= MAX_CLIP_S:
        errs.append(f"duration {dur} outside (0, {MAX_CLIP_S}]")

    audio = root / rec["audio"]
    if not audio.exists():
        errs.append(f"audio file not found: {rec['audio']}")
    else:
        info = sf.info(str(audio))
        if (info.samplerate, info.channels, info.subtype) != (24000, 1, "PCM_16"):
            errs.append(f"audio is {info.samplerate} Hz / {info.channels} ch / {info.subtype}, need 24000 Hz mono PCM_16")
        if abs(info.duration - dur) > 0.02:
            errs.append(f"duration {dur} != audio length {info.duration:.3f}")

    sources = rec["source"] if isinstance(rec["source"], list) else [rec["source"]]
    for i, src in enumerate(sources):
        for k in ("corpus", "source_file", "start", "end", "synthetic"):
            if k not in src or is_empty(src[k]):
                errs.append(f"source[{i}].{k} missing or empty")
        if src.get("synthetic"):
            for k in ("model", "voice"):
                if is_empty(src.get(k)):
                    errs.append(f"source[{i}].{k} required for synthetic audio")
        if isinstance(src.get("start"), (int, float)) and isinstance(src.get("end"), (int, float)):
            if not 0 <= src["start"] < src["end"]:
                errs.append(f"source[{i}] start/end invalid ({src['start']}, {src['end']})")

    for j, s in enumerate(rec["sentences"]):
        for k in ("hi_text", "hi_start", "hi_end", "en_text"):
            if k not in s or is_empty(s[k]):
                errs.append(f"sentences[{j}].{k} missing or empty")
        hi = s.get("hi_text") or ""
        if LATIN.search(hi):
            errs.append(f"sentences[{j}].hi_text has Latin letters (English must be in Devanagari)")
        if DIGITS.search(hi):
            errs.append(f"sentences[{j}].hi_text has digits (numbers must be words)")
        if hi and not hi.rstrip().endswith(SENTENCE_END):
            errs.append(f"sentences[{j}].hi_text does not end with sentence-final punctuation")
        if not (0 <= s.get("hi_start", -1) <= s.get("hi_end", -1) <= dur + EPS):
            errs.append(f"sentences[{j}] hi_start/hi_end outside the clip")

    prev_start = 0.0
    for k, w in enumerate(rec["hi_words"]):
        if is_empty(w.get("w")):
            errs.append(f"hi_words[{k}] has an empty word")
        st, en = w.get("start"), w.get("end")
        if not (isinstance(st, (int, float)) and isinstance(en, (int, float))):
            errs.append(f"hi_words[{k}] start/end not numbers")
            continue
        if st < 0 or en < st or en > dur + EPS:
            errs.append(f"hi_words[{k}] times ({st}, {en}) not ordered/non-negative/inside clip")
        if st < prev_start:
            errs.append(f"hi_words[{k}] starts before the previous word")
        prev_start = st
    return errs


def main() -> int:
    manifest = Path(sys.argv[1] if len(sys.argv) > 1 else "dataset/manifest.jsonl")
    root = manifest.parent
    ids: set[str] = set()
    total_s = 0.0
    bad = 0
    n = 0
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        n += 1
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            print(f"line {line_no}: not valid JSON ({e})")
            bad += 1
            continue
        errs = check_record(rec, root)
        if rec.get("id") in ids:
            errs.append("duplicate id")
        ids.add(rec.get("id"))
        total_s += rec.get("duration") or 0
        if errs:
            bad += 1
            for e in errs:
                print(f"{rec.get('id', f'line {line_no}')}: {e}")

    hours = total_s / 3600
    if hours > MAX_HOURS:
        print(f"total {hours:.2f} h exceeds the {MAX_HOURS} h cap")
        bad += 1
    print(f"{n} records, {hours:.3f} h, {bad} with problems -> {'PASS' if bad == 0 else 'FAIL'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
