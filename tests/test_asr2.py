from __future__ import annotations

import pytest

from src.asr2.normalizer import normalize_indic_verbatim, to_devanagari_numerals
from src.registry import get_asr


def test_to_devanagari_numerals() -> None:
    text = "Room 102 on 3rd floor, phone 9876543210"
    converted = to_devanagari_numerals(text)
    assert "१०२" in converted
    assert "३" in converted
    assert "९८७६५४३२१०" in converted
    assert "1" not in converted
    assert "9" not in converted


def test_normalize_indic_verbatim_preserves_fillers_and_repetitions() -> None:
    # Verbatim Hindi utterance with fillers and repeated words
    raw = "अह, मतलब   जैसे 10 भाई थे और वो धीरे  धीरे हाँ हाँ बोल रहे थे।"
    normalized = normalize_indic_verbatim(raw)

    # Check numerals in Devanagari
    assert "१०" in normalized
    assert "10" not in normalized

    # Check fillers preserved
    assert "अह" in normalized
    assert "मतलब" in normalized
    assert "जैसे" in normalized

    # Check repetitions preserved
    assert "धीरे धीरे" in normalized
    assert "हाँ हाँ" in normalized


def test_whisper_vaani_registry() -> None:
    # Verify whisper_vaani is registered in ASR registry
    asr = get_asr("whisper_vaani")
    assert asr is not None
    assert asr.__class__.__name__ == "WhisperVaaniASR"
    assert asr._temperature == 0.0
    assert asr._lang == "hi"
