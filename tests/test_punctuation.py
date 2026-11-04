from __future__ import annotations

import struct
import wave
from pathlib import Path

import pytest
import torch

from src.punctuation.prosody import ProsodyPunctuation
from src.schema import Alignment, Transcript, WordSpan


def _make_tone_wav(
    path: Path,
    sr: int = 16000,
    duration_s: float = 2.0,
    freq_start: float = 180.0,
    freq_end: float = 180.0,
) -> Path:
    """Generate a clean sinusoidal WAV file with optional pitch glide for testing intonation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = torch.linspace(0, duration_s, int(sr * duration_s))
    freq = torch.linspace(freq_start, freq_end, int(sr * duration_s))
    phase = 2 * 3.1415926535 * torch.cumsum(freq / sr, dim=0)
    waveform = (0.5 * torch.sin(phase) * 32767).to(torch.int16).numpy()

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(waveform.tobytes())
    return path


def test_negation_scope_comma_before_negation() -> None:
    """Test 'रुको, मत जाओ' when pause is after 'रुको'."""
    punct = ProsodyPunctuation()
    words = [
        WordSpan(word="रुको", start=0.0, end=0.60),
        # Noticeable pause (0.35s) between रुको and मत
        WordSpan(word="मत", start=0.95, end=1.20),
        # Tiny gap (0.05s) between मत and जाओ
        WordSpan(word="जाओ", start=1.25, end=1.70),
    ]
    alignment = Alignment(start=0.0, end=1.70, words=words)
    transcript = Transcript(text="रुको मत जाओ")

    result = punct.punctuate(None, transcript, alignment)
    assert result == "रुको, मत जाओ।"


def test_negation_scope_comma_after_negation() -> None:
    """Test 'रुको मत, जाओ' when pause is after 'मत'."""
    punct = ProsodyPunctuation()
    words = [
        WordSpan(word="रुको", start=0.0, end=0.45),
        # Tiny gap (0.05s) between रुको and मत
        WordSpan(word="मत", start=0.50, end=0.80),
        # Noticeable pause (0.35s) between मत and जाओ
        WordSpan(word="जाओ", start=1.15, end=1.65),
    ]
    alignment = Alignment(start=0.0, end=1.65, words=words)
    transcript = Transcript(text="रुको मत जाओ")

    result = punct.punctuate(None, transcript, alignment)
    assert result == "रुको मत, जाओ।"


def test_vocative_disambiguation_with_pause() -> None:
    """Test 'राम, श्याम को बुलाओ' with pause break after 'राम'."""
    punct = ProsodyPunctuation()
    words = [
        WordSpan(word="राम", start=0.0, end=0.40),
        # Pause after vocative (0.22s)
        WordSpan(word="श्याम", start=0.62, end=1.00),
        WordSpan(word="को", start=1.05, end=1.20),
        WordSpan(word="बुलाओ", start=1.25, end=1.75),
    ]
    alignment = Alignment(start=0.0, end=1.75, words=words)
    transcript = Transcript(text="राम श्याम को बुलाओ")

    result = punct.punctuate(None, transcript, alignment)
    assert result == "राम, श्याम को बुलाओ।"


def test_continuous_compound_without_vocative_comma() -> None:
    """Test 'राम श्याम को बुलाओ' (Call Ram and Shyam) in continuous speech without boundary lengthening."""
    punct = ProsodyPunctuation()
    words = [
        # Normal unlengthened duration (0.22s)
        WordSpan(word="राम", start=0.0, end=0.22),
        # Zero pause
        WordSpan(word="श्याम", start=0.23, end=0.55),
        WordSpan(word="को", start=0.58, end=0.75),
        WordSpan(word="बुलाओ", start=0.78, end=1.15),
    ]
    alignment = Alignment(start=0.0, end=1.15, words=words)
    transcript = Transcript(text="राम श्याम को बुलाओ")

    result = punct.punctuate(None, transcript, alignment)
    assert result == "राम श्याम को बुलाओ।"


def test_vocative_with_preboundary_lengthening_and_audio(tmp_path: Path) -> None:
    """Test vocative 'राम, श्याम को बुलाओ' when there is NO silent pause, but pitch jump and lengthening exist."""
    wav_path = _make_tone_wav(tmp_path / "vocative.wav", duration_s=2.0, freq_start=180.0, freq_end=220.0)

    punct = ProsodyPunctuation()
    words = [
        # Lengthened syllable (0.42s vs 0.20s baseline)
        WordSpan(word="राम", start=0.0, end=0.42),
        # Negligible gap (0.02s - continuous speech)
        WordSpan(word="श्याम", start=0.44, end=0.75),
        WordSpan(word="को", start=0.77, end=0.95),
        WordSpan(word="बुलाओ", start=0.98, end=1.35),
    ]
    alignment = Alignment(start=0.0, end=1.35, words=words)
    transcript = Transcript(text="राम श्याम को बुलाओ")

    result = punct.punctuate(wav_path, transcript, alignment)
    assert "राम," in result


def test_question_detection_with_lexical_word() -> None:
    """Test that clauses with interrogative tokens terminate with '?'."""
    punct = ProsodyPunctuation()
    words = [
        WordSpan(word="तुम", start=0.0, end=0.25),
        WordSpan(word="कब", start=0.30, end=0.55),
        WordSpan(word="आ", start=0.60, end=0.75),
        WordSpan(word="रहे", start=0.78, end=0.95),
        WordSpan(word="हो", start=0.98, end=1.20),
    ]
    alignment = Alignment(start=0.0, end=1.20, words=words)
    transcript = Transcript(text="तुम कब आ रहे हो")

    result = punct.punctuate(None, transcript, alignment)
    assert result == "तुम कब आ रहे हो?"


def test_question_detection_with_rising_intonation(tmp_path: Path) -> None:
    """Test in-situ question detected via steeply rising acoustic pitch.

    Uses a 80→320 Hz glide (+300% rise) to produce a rise_ratio clearly above
    the 0.08 threshold even after torchaudio's win_length=30 median smoothing.
    """
    # Steep pitch glide: 80Hz → 320Hz — a +300% rise, comparable to an emphatic
    # Hindi yes-no question ("तुम कल आ रहे हो ↑?")
    wav_path = _make_tone_wav(tmp_path / "rising_question.wav", duration_s=1.5, freq_start=80.0, freq_end=320.0)

    punct = ProsodyPunctuation()
    words = [
        WordSpan(word="तुम", start=0.0, end=0.25),
        WordSpan(word="कल", start=0.30, end=0.55),
        WordSpan(word="आ", start=0.60, end=0.75),
        WordSpan(word="रहे", start=0.78, end=0.95),
        WordSpan(word="हो", start=1.00, end=1.45),
    ]
    alignment = Alignment(start=0.0, end=1.45, words=words)
    transcript = Transcript(text="तुम कल आ रहे हो")

    result = punct.punctuate(wav_path, transcript, alignment)
    assert result == "तुम कल आ रहे हो?"


def test_discourse_marker_comma() -> None:
    """Test discourse markers at start of clause take a comma when followed by pause."""
    punct = ProsodyPunctuation()
    words = [
        WordSpan(word="हाँ", start=0.0, end=0.30),
        # Pause after discourse marker (0.15s)
        WordSpan(word="मैं", start=0.45, end=0.65),
        WordSpan(word="ठीक", start=0.70, end=0.95),
        WordSpan(word="हूँ", start=0.98, end=1.25),
    ]
    alignment = Alignment(start=0.0, end=1.25, words=words)
    transcript = Transcript(text="हाँ मैं ठीक हूँ")

    result = punct.punctuate(None, transcript, alignment)
    assert result == "हाँ, मैं ठीक हूँ।"


def test_conjunction_clause_boundary() -> None:
    """Test that conjunctions with preceding pauses get commas."""
    punct = ProsodyPunctuation()
    words = [
        WordSpan(word="वह", start=0.0, end=0.20),
        WordSpan(word="आया", start=0.22, end=0.55),
        # Pause before conjunction (0.18s)
        WordSpan(word="क्योंकि", start=0.73, end=1.15),
        WordSpan(word="उसे", start=1.18, end=1.40),
        WordSpan(word="बुलाया", start=1.42, end=1.75),
        WordSpan(word="था", start=1.78, end=1.95),
    ]
    alignment = Alignment(start=0.0, end=1.95, words=words)
    transcript = Transcript(text="वह आया क्योंकि उसे बुलाया था")

    result = punct.punctuate(None, transcript, alignment)
    assert result == "वह आया, क्योंकि उसे बुलाया था।"


def test_hinglish_code_mixed_transcript() -> None:
    """Test code-mixed Hinglish: terminator follows script of last word (Latin → '.')."""
    punct = ProsodyPunctuation()
    words = [
        WordSpan(word="okay", start=0.0, end=0.35),
        WordSpan(word="सुनो", start=0.50, end=0.85),
        WordSpan(word="we", start=1.05, end=1.25),
        WordSpan(word="have", start=1.28, end=1.45),
        WordSpan(word="to", start=1.48, end=1.60),
        WordSpan(word="complete", start=1.62, end=1.95),
        WordSpan(word="this", start=1.98, end=2.15),
        WordSpan(word="project", start=2.18, end=2.60),
    ]
    alignment = Alignment(start=0.0, end=2.60, words=words)
    transcript = Transcript(text="okay सुनो we have to complete this project")

    result = punct.punctuate(None, transcript, alignment)
    assert "okay," in result
    assert "सुनो," in result
    # Last word is Latin ("project") → period, not Purna Viram
    assert result.endswith(".")


def test_reduplication_guard_no_comma() -> None:
    """Test that repeated words (धीरे धीरे) are never separated by a comma even with a pause."""
    punct = ProsodyPunctuation()
    words = [
        WordSpan(word="गाड़ी", start=0.0, end=0.35),
        WordSpan(word="धीरे", start=0.40, end=0.75),
        # 0.20s pause between identical words (normally triggers comma)
        WordSpan(word="धीरे", start=0.95, end=1.30),
        WordSpan(word="चलाओ", start=1.35, end=1.75),
    ]
    alignment = Alignment(start=0.0, end=1.75, words=words)
    transcript = Transcript(text="गाड़ी धीरे धीरे चलाओ")

    result = punct.punctuate(None, transcript, alignment)
    assert "धीरे धीरे" in result
    assert "धीरे," not in result
    assert result == "गाड़ी धीरे धीरे चलाओ।"


def test_postposition_guard_no_comma() -> None:
    """Test that postpositions (ने, को, से, में, पर) never have a comma directly before them."""
    punct = ProsodyPunctuation()
    words = [
        WordSpan(word="राम", start=0.0, end=0.40),
        # 0.22s hesitation pause before case marker 'ने'
        WordSpan(word="ने", start=0.62, end=0.75),
        WordSpan(word="किताब", start=0.78, end=1.10),
        WordSpan(word="पढ़ी", start=1.12, end=1.45),
    ]
    alignment = Alignment(start=0.0, end=1.45, words=words)
    transcript = Transcript(text="राम ने किताब पढ़ी")

    result = punct.punctuate(None, transcript, alignment)
    assert "राम ने" in result
    assert "राम," not in result
    assert result == "राम ने किताब पढ़ी।"


def test_tag_question_with_comma_and_question_mark() -> None:
    """Test tag questions (e.g. 'तुम चलोगे ना' -> 'तुम चलोगे, ना?')."""
    punct = ProsodyPunctuation()
    words = [
        WordSpan(word="तुम", start=0.0, end=0.25),
        WordSpan(word="चलोगे", start=0.28, end=0.65),
        # Pause before final tag 'ना' (0.15s)
        WordSpan(word="ना", start=0.80, end=1.05),
    ]
    alignment = Alignment(start=0.0, end=1.05, words=words)
    transcript = Transcript(text="तुम चलोगे ना")

    result = punct.punctuate(None, transcript, alignment)
    assert result == "तुम चलोगे, ना?"


def test_pipeline_enriches_existing_json_missing_punctuation(tmp_path: Path) -> None:
    """Verify that existing JSON files without hi_punctuated are automatically enriched."""
    from unittest.mock import patch
    import wave, struct, json
    from src.pipeline import run
    from src.schema import ClipResult, SentenceOut, WordOut

    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir()
    output_dir.mkdir()

    dummy_wav = input_dir / "sample1.wav"
    with wave.open(str(dummy_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<16000h", *([0] * 16000)))

    old_result = ClipResult(
        audio="preprocessed/sample1.wav",
        duration=1.0,
        hi_punctuated=None,
        sentences=[
            SentenceOut(
                hi_text="नमस्ते दुनिया",
                hi_punctuated=None,
                hi_start=0.0,
                hi_end=1.0,
            )
        ],
        hi_words=[
            WordOut(w="नमस्ते", start=0.0, end=0.4),
            WordOut(w="दुनिया", start=0.45, end=1.0),
        ],
    )
    json_path = output_dir / "sample1.json"
    json_path.write_text(old_result.model_dump_json(indent=2), encoding="utf-8")

    with patch("src.pipeline.get_asr") as mock_asr, patch("src.pipeline.get_aligner") as mock_aligner:
        run(
            input_dir=input_dir,
            output_dir=output_dir,
            asr_name="indic_transcribe",
            asr_params={},
            aligner_name="vakyansh",
            aligner_params={},
            punct_name="prosody_punct",
            punct_params={},
            overwrite=False,
        )
        mock_asr.assert_not_called()
        mock_aligner.assert_not_called()

    updated = json.loads(json_path.read_text(encoding="utf-8"))
    assert updated.get("hi_punctuated") is not None
    assert updated["sentences"][0].get("hi_punctuated") is not None
    assert "नमस्ते" in updated["hi_punctuated"]


def test_spontaneous_speech_hesitations_no_spurious_punctuation() -> None:
    """Test that real speech hesitation pauses on non-terminal words (कोई, हमें, से, दिल्ली)
    do not trigger full stops (।), question marks (?), or vocative commas.
    """
    punct = ProsodyPunctuation()
    words_data = [
        {"w": "कोई", "start": 0, "end": 0.12},
        # 1.18s hesitation pause after pronoun 'कोई' -> MUST NOT terminate sentence with '।'
        {"w": "गाड़ी", "start": 1.3, "end": 1.58},
        {"w": "हमें", "start": 1.68, "end": 1.9},
        # 0.94s pause after oblique pronoun 'हमें' -> MUST NOT terminate sentence with '।'
        {"w": "निर्धारित", "start": 2.84, "end": 3.48},
        # Adjective modifying 'समय' with 0.04s gap -> MUST NOT take vocative comma
        {"w": "समय", "start": 3.52, "end": 3.82},
        {"w": "से", "start": 3.92, "end": 4.1},
        # 0.73s pause after postposition 'से' -> MUST NOT terminate or become question '?'
        {"w": "बुक", "start": 4.83, "end": 5.05},
        {"w": "कर", "start": 5.07, "end": 5.19},
        {"w": "दिया", "start": 5.31, "end": 5.47},
        {"w": "जाए", "start": 5.57, "end": 5.77},
        # Subordinate conjunction 'जिससे' -> SHOULD take comma before it
        {"w": "जिससे", "start": 5.81, "end": 6.11},
        {"w": "हम", "start": 6.23, "end": 7.07},
        {"w": "उदयपुरा", "start": 7.19, "end": 7.63},
        {"w": "से", "start": 7.83, "end": 7.93},
        # Stutter repetition 'दिल्ली दिल्ली' -> MUST NOT be split by '।' or comma
        {"w": "दिल्ली", "start": 9.13, "end": 9.41},
        {"w": "दिल्ली", "start": 10.41, "end": 10.67},
        {"w": "स्टेशन", "start": 10.73, "end": 11.29},
        {"w": "जा", "start": 11.93, "end": 12.11},
        {"w": "पाएँ", "start": 12.19, "end": 12.45},
        {"w": "इसके", "start": 12.59, "end": 12.87},
        {"w": "लिए", "start": 12.97, "end": 13.13},
        {"w": "हमें", "start": 13.25, "end": 13.69}
    ]
    words = [WordSpan(word=d["w"], start=d["start"], end=d["end"]) for d in words_data]
    alignment = Alignment(start=0, end=13.69, words=words)
    transcript = Transcript(text=" ".join(w.word for w in words))

    result = punct.punctuate(None, transcript, alignment)

    # Assertions ensuring zero broken fragments and zero accidental question marks
    assert "कोई।" not in result
    assert "गाड़ी हमें।" not in result
    assert "हमें निर्धारित" in result
    assert "से?" not in result
    assert "स्टेशन?" not in result
    assert "निर्धारित," not in result
    assert "दिल्ली। दिल्ली" not in result
    assert "?" not in result
    assert "बुक कर दिया जाए, जिससे" in result
    assert result.endswith("।")



def test_morphological_verb_multi_sentence() -> None:
    """Test that open-vocabulary verbs with inflectional suffixes (e.g. पहुंचे)
    trigger clean sentence boundaries on major pause without hallucination.
    """
    punct = ProsodyPunctuation()
    words_data = [
        {"w": "हम", "start": 0.0, "end": 0.20},
        {"w": "कल", "start": 0.22, "end": 0.40},
        {"w": "दिल्ली", "start": 0.42, "end": 0.80},
        {"w": "पहुंचे", "start": 0.82, "end": 1.20},
        # 0.85s pause after verb पहुंचे
        {"w": "वहाँ", "start": 2.05, "end": 2.30},
        {"w": "बहुत", "start": 2.32, "end": 2.50},
        {"w": "बारिश", "start": 2.52, "end": 2.80},
        {"w": "थी", "start": 2.82, "end": 3.10},
    ]
    words = [WordSpan(word=d["w"], start=d["start"], end=d["end"]) for d in words_data]
    alignment = Alignment(start=0.0, end=3.10, words=words)
    transcript = Transcript(text="हम कल दिल्ली पहुंचे वहाँ बहुत बारिश थी")

    result = punct.punctuate(None, transcript, alignment)
    assert result == "हम कल दिल्ली पहुंचे। वहाँ बहुत बारिश थी।"


def test_indirect_question_terminates_with_purna_viram() -> None:
    """Test that indirect speech clauses (e.g. 'मुझे नहीं पता कि वह कब आएगा')
    terminate with Purna Viram (।), NOT a question mark (?).
    """
    punct = ProsodyPunctuation()
    words_data = [
        {"w": "मुझे", "start": 0.0, "end": 0.20},
        {"w": "नहीं", "start": 0.22, "end": 0.40},
        {"w": "पता", "start": 0.42, "end": 0.60},
        {"w": "कि", "start": 0.62, "end": 0.75},
        {"w": "वह", "start": 0.78, "end": 0.95},
        {"w": "कब", "start": 0.98, "end": 1.15},
        {"w": "आएगा", "start": 1.18, "end": 1.50},
    ]
    words = [WordSpan(word=d["w"], start=d["start"], end=d["end"]) for d in words_data]
    alignment = Alignment(start=0.0, end=1.50, words=words)
    transcript = Transcript(text="मुझे नहीं पता कि वह कब आएगा")

    result = punct.punctuate(None, transcript, alignment)
    assert result == "मुझे नहीं पता कि वह कब आएगा।"
    assert "?" not in result


def test_postposition_phrase_no_spurious_commas() -> None:
    """Test that phrases with compound postpositions ('शहर के लिए निकल जब दोनो भाई')
    do not have commas placed before or after 'के लिए'.
    """
    punct = ProsodyPunctuation()
    words_data = [
        {"w": "शहर", "start": 0.0, "end": 0.55},
        {"w": "के", "start": 0.58, "end": 0.68},
        {"w": "लिए", "start": 0.70, "end": 0.90},
        {"w": "निकल", "start": 1.30, "end": 1.60},
        {"w": "जब", "start": 1.65, "end": 1.80},
        {"w": "दोनो", "start": 1.83, "end": 2.10},
        {"w": "भाई", "start": 2.12, "end": 2.55},
    ]
    words = [WordSpan(word=d["w"], start=d["start"], end=d["end"]) for d in words_data]
    alignment = Alignment(start=0.0, end=2.55, words=words)
    transcript = Transcript(text="शहर के लिए निकल जब दोनो भाई")

    result = punct.punctuate(None, transcript, alignment)
    assert "के लिए," not in result
    assert "शहर," not in result
    assert result == "शहर के लिए निकल जब दोनो भाई।"


def test_cadence_punctuation_registry() -> None:
    """Verify CadencePunctuation is registered and instantiable from registry."""
    from src.registry import get_punctuation
    from src.punctuation.cadence import CadencePunctuation

    model = get_punctuation("cadence", model_name="ai4bharat/Cadence")
    assert isinstance(model, CadencePunctuation)
    assert model.model_name == "ai4bharat/Cadence"

    # Fallback when weights are not downloaded
    alignment = Alignment(start=0.0, end=1.0, words=[WordSpan(word="परीक्षण", start=0.0, end=1.0)])
    transcript = Transcript(text="परीक्षण")
    # punctuate should return gracefully without crashing even if offline
    res = model.punctuate(None, transcript, alignment)
    assert isinstance(res, str)
