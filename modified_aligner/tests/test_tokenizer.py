import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import json
import unicodedata


def test_space_becomes_separator(aligner):
    tok = aligner._processor.tokenizer
    ids = tok("नमस्ते दुनिया", add_special_tokens=False)["input_ids"]
    assert 4 in ids
    assert tok.convert_ids_to_tokens(4) == "|"


def test_no_edge_delimiters_needed(aligner):
    # Tokenizing plain text already contains internal separators.
    tok = aligner._processor.tokenizer
    ids = tok("आज मौसम", add_special_tokens=False)["input_ids"]
    assert ids.count(4) == 1


def test_oov_detection(aligner):
    from src.aligner.text import normalize_transcript
    words = ["नमस्ते", "hello", "123", "आज।"]
    wn, oov = normalize_transcript(words, aligner._processor.tokenizer, aligner._processor.tokenizer.unk_token_id, aligner._separator_id)
    # hello -> code_switch, digits -> digits, punctuation stripped
    assert wn[1].status == "failed"
    assert wn[2].status == "failed"
    # "आज।" -> punctuation stripped -> "आज" supported
    assert wn[3].status == "ok"
    assert wn[3].alignment_text == "आज"
