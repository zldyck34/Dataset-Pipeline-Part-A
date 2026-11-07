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
SENTENCE_FINAL_PUNCT = ("।", "?", "!", ".", "॥")


def to_devanagari_numerals(text: str) -> str:
    """Convert all Western Arabic digits (0-9) to Devanagari numerals (०-९)."""
    return DIGIT_PATTERN.sub(lambda m: DIGIT_MAP[m.group(0)], text)


def ensure_sentence_final_punctuation(text: str, default_punct: str = "।") -> str:
    """Ensure the text ends with sentence-final punctuation (। / ? / !)."""
    t = text.strip()
    if not t:
        return t
    if not t.endswith(SENTENCE_FINAL_PUNCT):
        t = f"{t}{default_punct}"
    return t


def normalize_indic_verbatim(text: str, ensure_final_punct: bool = False) -> str:
    """Normalize transcribed Hindi text adhering to Indic Level 1 verbatim standards:
    - Preserves all hesitation sounds & fillers (e.g., अह, उम, मतलब, हाँ).
    - Preserves repeated words as spoken (no deduplication).
    - Cleans up irregular whitespace while maintaining verbatim utterance.
    - Optionally ensures sentence-final punctuation is present.
    """
    if not text:
        return ""

    # Clean up dangling hyphens often inserted between compound words
    text = re.sub(r"-\s+", " ", text)

    # Normalize multiple whitespace characters to single space
    text = re.sub(r"[ \t]+", " ", text).strip()

    if ensure_final_punct:
        text = ensure_sentence_final_punctuation(text)

    return text
