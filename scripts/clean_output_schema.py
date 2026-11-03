from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# UTF-8 stdout on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("clean_schema")


def clean_clip_json(data: dict) -> dict:
    duration = data.get("duration", 0.0)
    root_punctuated = data.get("hi_punctuated")
    root_whisper = data.get("hi_text_whisper")

    sentences = []
    for s in data.get("sentences", []):
        sentences.append({
            "hi_text": s.get("hi_text", ""),
            "hi_text_whisper": s.get("hi_text_whisper") or root_whisper or "",
            "hi_punctuated": s.get("hi_punctuated") or root_punctuated or "",
            "hi_start": s.get("hi_start", 0.0),
            "hi_end": s.get("hi_end", duration),
            "en_text": s.get("en_text"),
            "en_alt": s.get("en_alt", []),
        })

    return {
        "audio": data.get("audio", ""),
        "duration": duration,
        "hi_punctuated": root_punctuated,
        "sentences": sentences,
        "hi_words": data.get("hi_words", []),
        "translation_method": data.get("translation_method", "llm"),
    }


def main() -> None:
    outputs_dir = Path("outputs")
    json_files = sorted(outputs_dir.glob("*.json"))

    total = len(json_files)
    log.info("Standardizing JSON structure for %d files in %s...", total, outputs_dir)

    updated = 0
    for jpath in json_files:
        try:
            raw = jpath.read_text(encoding="utf-8")
            data = json.loads(raw)
            cleaned = clean_clip_json(data)
            jpath.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
            updated += 1
        except Exception as e:
            log.warning("Failed to clean %s: %s", jpath.name, e)

    log.info("Successfully standardized %d/%d JSON files!", updated, total)


if __name__ == "__main__":
    main()
