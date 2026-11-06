#!/usr/bin/env python3
"""Compare T2T translations from raw Hindi (hi_text) vs Cadence-punctuated Hindi (hi_punctuated)."""

import json
import logging
import sys
import time
from pathlib import Path

# Configure utf-8 stdout for Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.t2t.translation.indictrans import IndicTranslator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("compare_translations")

SAMPLE_FILES = [
    "outputs/indicvoices_002.json",
    "outputs/indicvoices_004.json",
    "outputs/indicvoices_005.json",
    "outputs/indicvoices_006.json",
    "outputs/rasa_003.json",
    "outputs/rasa_004.json",
    "outputs/rasa_007.json",
    "outputs/shrutilipi_002.json",
    "outputs/shrutilipi_003.json",
    "outputs/gramvaani_001.json",
]


def main():
    log.info("Initializing IndicTrans2 translator on CUDA...")
    translator = IndicTranslator()
    translator.load("cuda")

    results = []

    for path_str in SAMPLE_FILES:
        path = Path(path_str)
        if not path.exists():
            log.warning("File not found: %s", path_str)
            continue

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        clip_id = path.stem
        raw_text = data.get("sentences", [{}])[0].get("hi_text", "")
        punctuated_text = data.get("hi_punctuated", "")
        reference_en = data.get("sentences", [{}])[0].get("en_text", "")

        if not raw_text or not punctuated_text:
            log.warning("Skipping %s: missing raw or punctuated text", clip_id)
            continue

        log.info("Translating %s...", clip_id)

        # 1. Translate raw text
        t0 = time.perf_counter()
        raw_trans = translator.translate(raw_text)
        raw_time = time.perf_counter() - t0

        # 2. Translate punctuated text
        t1 = time.perf_counter()
        punc_trans = translator.translate(punctuated_text)
        punc_time = time.perf_counter() - t1

        entry = {
            "clip_id": clip_id,
            "raw_hindi": raw_text,
            "punctuated_hindi": punctuated_text,
            "reference_english": reference_en,
            "raw_translation": raw_trans,
            "punctuated_translation": punc_trans,
            "raw_time_sec": round(raw_time, 3),
            "punc_time_sec": round(punc_time, 3),
        }
        results.append(entry)

    # Save to JSON
    out_path = Path("outputs/translation_comparison.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    log.info("Saved %d comparative translations to %s", len(results), out_path)

    # Print summary
    print("\n" + "=" * 100)
    print("SIDE-BY-SIDE T2T TRANSLATION COMPARISON (RAW vs CADENCE-PUNCTUATED)")
    print("=" * 100)

    for i, r in enumerate(results, 1):
        print(f"\n--- Sample {i}: {r['clip_id']} ---")
        print(f"RAW HINDI:        {r['raw_hindi']}")
        print(f"CADENCE HINDI:    {r['punctuated_hindi']}")
        print(f"RAW TRANS:        {r['raw_translation']} ({r['raw_time_sec']}s)")
        print(f"PUNC TRANS:       {r['punctuated_translation']} ({r['punc_time_sec']}s)")
        if r['reference_english']:
            print(f"REFERENCE EN:     {r['reference_english']}")


if __name__ == "__main__":
    main()
