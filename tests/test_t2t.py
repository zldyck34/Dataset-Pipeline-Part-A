from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from src.t2t.llm.client import RateLimiter, parse_json
from src.t2t.llm.generator import LLMCandidateGenerator, passes_basic_checks, rank_candidates
from src.t2t.pipeline import T2TPipeline, run_pipeline
from src.t2t.prompt import load_system_prompt
from src.t2t.schema import T2TResult
from src.t2t.translation.indictrans import split_sentences
from src.t2t.translation.processor import IndicProcessor


def test_system_prompt_loading() -> None:
    prompt = load_system_prompt()
    assert "simultaneous (streaming) speech translation" in prompt
    assert "RULE 1: FAITHFUL MEANING" in prompt
    assert "RULE 2: SOURCE-ORDER" in prompt


def test_split_sentences() -> None:
    text = "यह पहला वाक्य है। क्या यह दूसरा वाक्य है? हाँ, यह तीसरा है!"
    parts = split_sentences(text)
    assert len(parts) == 3
    assert parts[0] == "यह पहला वाक्य है।"
    assert parts[1] == "क्या यह दूसरा वाक्य है?"
    assert parts[2] == "हाँ, यह तीसरा है!"


def test_indic_processor() -> None:
    ip = IndicProcessor(inference=True)
    batch = ip.preprocess_batch(["नमस्ते दुनिया!"], src_lang="hin_Deva", tgt_lang="eng_Latn")
    assert len(batch) == 1
    assert "hin_Deva" in batch[0]
    assert "eng_Latn" in batch[0]

    out = ip.postprocess_batch(["Hello world !"], lang="eng_Latn")
    assert len(out) == 1
    assert out[0] == "Hello world!"


def test_parse_json() -> None:
    raw = '```json\n{"candidates": ["Cand 1", "Cand 2", "Cand 3"]}\n```'
    parsed = parse_json(raw)
    assert parsed["candidates"] == ["Cand 1", "Cand 2", "Cand 3"]


def test_passes_basic_checks() -> None:
    hi = "मैंने 2,50,000 रुपये जमा किए हैं।"
    valid_cand = "I have deposited 2,50,000 rupees."
    invalid_cand = "I have deposited money."
    en_base = "I have deposited 2,50,000 rupees."

    assert passes_basic_checks(hi, valid_cand, en_base) is True
    assert passes_basic_checks(hi, invalid_cand, en_base) is False


def test_rank_candidates() -> None:
    hi = "परीक्षण वाक्य"
    cands = ["Candidate A", "Candidate B", "Candidate C"]

    # Mock tau scoring function: B > C > A
    scores = {"Candidate A": 0.2, "Candidate B": 0.8, "Candidate C": 0.5}

    def mock_tau(h: str, e: str) -> float:
        return scores.get(e, 0.0)

    ranked = rank_candidates(hi, cands, mock_tau)
    assert ranked[0][0] == "Candidate B"
    assert ranked[0][1] == 0.8
    assert ranked[1][0] == "Candidate C"
    assert ranked[2][0] == "Candidate A"


def test_run_pipeline_output_format() -> None:
    hi = "मैंने 2,50,000 रुपये जमा किए।"
    en = "I deposited 2,50,000 rupees."
    ali_en = "I 2,50,000 rupees deposited."

    mock_gen = MagicMock(spec=LLMCandidateGenerator)
    mock_gen.generate_candidates.return_value = [
        "In bank, I deposited 2,50,000 rupees.",
        "I deposited 2,50,000 rupees.",
        "2,50,000 rupees I deposited.",
    ]

    scores = {
        "In bank, I deposited 2,50,000 rupees.": 0.75,
        "I deposited 2,50,000 rupees.": 0.50,
        "2,50,000 rupees I deposited.": 0.90,
    }

    def mock_tau(h: str, e: str) -> float:
        return scores.get(e, 0.0)

    result = run_pipeline(hi, en, ali_en, tau_fn=mock_tau, generator=mock_gen)

    # Validate output format requested by the user
    assert "en_text" in result
    assert "en_alt" in result
    assert "translation_method" in result

    assert result["en_text"] == "2,50,000 rupees I deposited."
    assert len(result["en_alt"]) == 2
    assert result["en_alt"][0] == "In bank, I deposited 2,50,000 rupees."
    assert result["translation_method"] == "llm"


def test_t2t_pipeline_translate_fallback_when_offline() -> None:
    # Translator mock
    mock_translator = MagicMock()
    mock_translator.translate.return_value = "This is a test translation."

    mock_aligner = MagicMock()
    mock_aligner.align.return_value = "This is test a translation."

    mock_tau = MagicMock()
    mock_tau.score.return_value = 0.65

    # LLM generator with no API key returns []
    mock_llm = MagicMock()
    mock_llm.generate_candidates.return_value = []

    pipeline = T2TPipeline(
        translator=mock_translator,
        aligner=mock_aligner,
        tau_scorer=mock_tau,
        llm_generator=mock_llm,
    )

    res = pipeline.translate("यह एक परीक्षण अनुवाद है।")
    assert isinstance(res, T2TResult)
    assert res.en_text == "This is a test translation."
    assert res.en_alt == []
    assert res.translation_method == "llm"
