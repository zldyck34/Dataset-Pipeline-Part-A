"""Demo script for Cadence neural punctuation restoration."""
from __future__ import annotations

import sys
from pathlib import Path

# Fix Windows cp1252 output
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.punctuation.cadence import CadencePunctuation
from src.registry import get_punctuation


def main() -> None:
    print("=" * 60)
    print("Cadence Neural Punctuation Demo (ai4bharat/Cadence)")
    print("=" * 60)

    # Initialize model via registry or direct class
    punct_model = get_punctuation("cadence")

    # 1. Punctuate single English text
    text_en = "hello world how are you today"
    res_en = punct_model.punctuate(text=text_en)
    print(f"Original:   {text_en}")
    print(f"Punctuated: {res_en}\n")

    # 2. Punctuate multiple texts (English & Hindi)
    texts = [
        "hello world how are you",
        "this is another test sentence",
        "यह एक हिंदी वाक्य है",
        "नमस्ते आप कैसे हैं आज मौसम बहुत अच्छा है",
    ]
    print("Batch punctuation:")
    results = punct_model.punctuate_batch(texts, batch_size=8)
    for original, punctuated in zip(texts, results):
        print(f"  Original:   {original}")
        print(f"  Punctuated: {punctuated}")
        print()


if __name__ == "__main__":
    main()
