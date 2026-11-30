"""Transcript normalization for CTC alignment (alignment text only).

The original transcript words are never replaced in the output. This module
only builds an alignment representation and reports unsupported characters.
"""

from __future__ import annotations

import unicodedata
import re
from dataclasses import dataclass, field
from typing import Any

NORMALIZATION_VERSION = "2"

# Characters removed because they are never part of the acoustic target.
_SILENT_CHARS = {"\u200c", "\u200d", "\u200b", "\ufeff", "\u2060"}
# Symbols that would collide with the CTC word delimiter or carry no sound.
_SYMBOL_DROP = {"|", "\u00a6", "\u2016"}
# Variation selectors / emoji modifiers are formatting, not phonemes.
_VARIATION_RANGES = ((0xFE00, 0xFE0F), (0xE0100, 0xE01EF))


@dataclass
class WordNormalization:
    original_index: int
    original_text: str
    alignment_text: str
    token_ids: list[int] = field(default_factory=list)
    oov_chars: list[str] = field(default_factory=list)
    dropped_chars: list[str] = field(default_factory=list)
    reason: str | None = None
    status: str = "ok"  # ok | partial | failed

    @property
    def supported(self) -> bool:
        return self.status == "ok" and not self.oov_chars and self.token_ids


def _is_punctuation(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


def _is_variation_selector(ch: str) -> bool:
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in _VARIATION_RANGES)


def normalize_word_text_detailed(text: str) -> tuple[str, str | None, list[str]]:
    """Return (alignment_text, reason_if_empty, dropped_non_speech_chars)."""
    text = unicodedata.normalize("NFC", text or "")
    chars: list[str] = []
    dropped: list[str] = []
    for ch in text:
        if ch in _SILENT_CHARS or _is_variation_selector(ch):
            dropped.append(ch)
            continue
        if ch in _SYMBOL_DROP:
            dropped.append(ch)
            chars.append(" ")
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Cc"):
            dropped.append(ch)
            continue
        if _is_punctuation(ch):
            dropped.append(ch)
            chars.append(" ")
            continue
        chars.append(ch)
    out = re.sub(r"\s+", " ", "".join(chars)).strip()
    # A single word must not contain whitespace; collapse it.
    out = out.replace(" ", "")
    if not out:
        return "", "punctuation_only", dropped
    return out, None, dropped


def normalize_word_text(text: str) -> tuple[str, str | None]:
    """Return (alignment_text, reason_if_empty). Backwards-compatible wrapper."""
    out, reason, _ = normalize_word_text_detailed(text)
    return out, reason


def _vocab_variant(text: str, vocab: dict) -> str:
    """Return a compose/decompose variant fully present in ``vocab``, if any.

    Handles Devanagari nukta letters (U+0958..U+095F), which Unicode NFC leaves
    decomposed but some vocabularies store composed.
    """
    if text and all(ch in vocab for ch in text):
        return text
    for form in ("NFC", "NFD"):
        cand = unicodedata.normalize(form, text)
        if cand != text and all(ch in vocab for ch in cand):
            return cand
    return text


def detect_script_issues(text: str) -> str | None:
    for ch in text:
        name = unicodedata.name(ch, "")
        if "LATIN" in name:
            return "code_switch_latin"
        if ch.isdigit():
            return "digits"
        if "DIGIT" in name:
            return "digits"
    return None


def normalize_transcript(
    words: list[str],
    tokenizer: Any,
    unk_id: int | None,
    separator_id: int | None = None,
) -> tuple[list[WordNormalization], list[str]]:
    """Normalize each word; return (normalized_words, global OOV char list).

    Never drops a word silently: an unsupported word is marked failed with the
    offending characters recorded.
    """
    result: list[WordNormalization] = []
    global_oov: list[str] = []
    vocab = tokenizer.get_vocab()
    for i, word in enumerate(words):
        wn = WordNormalization(original_index=i, original_text=word, alignment_text="")
        alignment_text, empty_reason, dropped = normalize_word_text_detailed(word)
        wn.dropped_chars = dropped
        alignment_text = _vocab_variant(alignment_text, vocab)
        wn.alignment_text = alignment_text
        if empty_reason:
            wn.reason = empty_reason
            wn.status = "failed"
            result.append(wn)
            continue
        script_reason = detect_script_issues(alignment_text)
        if script_reason:
            wn.reason = script_reason
            wn.status = "failed"
            # Keep alignment text but mark failed; do not tokenize.
            result.append(wn)
            continue
        oov = [ch for ch in alignment_text if ch not in vocab or vocab.get(ch) in (unk_id,)]
        # Also reject special tokens masquerading as content.
        for ch in alignment_text:
            tid = vocab.get(ch)
            if tid is not None and tid in (unk_id, 0, 1, 2, separator_id):
                if tid == unk_id or tid in (0, 1, 2):
                    if ch not in oov:
                        oov.append(ch)
        wn.oov_chars = oov
        if oov:
            wn.reason = "oov"
            wn.status = "failed"
            global_oov.extend(oov)
            result.append(wn)
            continue
        try:
            ids = tokenizer(alignment_text, add_special_tokens=False)["input_ids"]
        except Exception as exc:
            wn.reason = f"tokenizer_error:{exc}"
            wn.status = "failed"
            result.append(wn)
            continue
        ids = [int(x) for x in ids]
        if unk_id is not None and unk_id in ids:
            wn.reason = "unk_after_tokenization"
            wn.status = "failed"
            wn.oov_chars = [ch for ch in alignment_text]
            global_oov.extend(wn.oov_chars)
            result.append(wn)
            continue
        if not ids:
            wn.reason = "no_tokens"
            wn.status = "failed"
            result.append(wn)
            continue
        wn.token_ids = ids
        wn.status = "ok"
        result.append(wn)
    return result, global_oov
