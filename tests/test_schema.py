from __future__ import annotations

import json

from src.schema import ClipResult, SentenceOut, WordOut


def test_clip_result_schema() -> None:
    result = ClipResult(
        audio="audio/rec-000123.wav",
        duration=41.36,
        hi_punctuated="नमस्ते, दुनिया!",
        hi_punctuated_prosody="नमस्ते, दुनिया!",
        hi_punctuated_cadence="नमस्ते, दुनिया!",
        sentences=[
            SentenceOut(
                hi_text="नमस्ते दुनिया",
                hi_punctuated="नमस्ते, दुनिया!",
                hi_punctuated_prosody="नमस्ते, दुनिया!",
                hi_punctuated_cadence="नमस्ते, दुनिया!",
                hi_start=0.42,
                hi_end=4.10,
                en_text="Hello world.",
                en_alt=["Hi world.", "Greetings world."],
            ),
        ],
        hi_words=[
            WordOut(w="नमस्ते", start=0.42, end=0.71),
            WordOut(w="दुनिया", start=0.72, end=1.10),
        ],
        translation_method="llm",
    )

    raw = result.model_dump_json(indent=2)
    parsed = json.loads(raw)

    assert parsed["audio"] == "audio/rec-000123.wav"
    assert parsed["duration"] == 41.36
    assert parsed["hi_punctuated"] == "नमस्ते, दुनिया!"
    assert parsed["hi_punctuated_prosody"] == "नमस्ते, दुनिया!"
    assert parsed["hi_punctuated_cadence"] == "नमस्ते, दुनिया!"
    assert len(parsed["sentences"]) == 1
    assert parsed["sentences"][0]["hi_text"] == "नमस्ते दुनिया"
    assert parsed["sentences"][0]["hi_punctuated"] == "नमस्ते, दुनिया!"
    assert parsed["sentences"][0]["hi_start"] == 0.42
    assert parsed["sentences"][0]["hi_end"] == 4.10
    assert parsed["sentences"][0]["en_text"] == "Hello world."
    assert parsed["sentences"][0]["en_alt"] == ["Hi world.", "Greetings world."]
    assert len(parsed["hi_words"]) == 2
    assert parsed["hi_words"][0]["w"] == "नमस्ते"
    assert parsed["translation_method"] == "llm"

    # Ensure Devanagari is preserved (not ASCII-escaped)
    assert "नमस्ते" in raw

    # Validate round-trip
    ClipResult.model_validate(parsed)


def test_no_extra_fields() -> None:
    result = ClipResult(
        audio="test.wav",
        duration=1.0,
        sentences=[],
        hi_words=[],
        hi_punctuated="परीक्षण।",
    )
    keys = set(json.loads(result.model_dump_json()).keys())
    expected = {
        "audio", "duration", "sentences", "hi_words", "hi_punctuated",
        "hi_punctuated_prosody", "hi_punctuated_cadence", "translation_method",
    }
    assert keys == expected
