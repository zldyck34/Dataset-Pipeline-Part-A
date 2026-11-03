from __future__ import annotations

import re

# Mapping ASCII digits to Devanagari script numerals
DIGIT_MAP = {
    "0": "०",
    "1": "१",
    "2": "२",
    "3": "३",
    "4": "४",
    "5": "५",
    "6": "६",
    "7": "७",
    "8": "८",
    "9": "९",
}

DIGIT_PATTERN = re.compile(r"[0-9]")


def to_devanagari_numerals(text: str) -> str:
    """Convert all Western Arabic digits (0-9) to Devanagari numerals (०-९)."""
    return DIGIT_PATTERN.sub(lambda m: DIGIT_MAP[m.group(0)], text)


def normalize_indic_verbatim(text: str) -> str:
    """Normalize transcribed Hindi text adhering to Indic Level 1 verbatim standards:
    - All numerals in Devanagari script (०-९).
    - Preserves all hesitation sounds & fillers (e.g., अह, उम, मतलब, हाँ).
    - Preserves repeated words as spoken (no deduplication).
    - Cleans up irregular whitespace while maintaining verbatim utterance.
    """
    if not text:
        return ""

    # Convert any numbers to Devanagari script
    text = to_devanagari_numerals(text)

    # Normalize multiple whitespace characters to single space
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()
