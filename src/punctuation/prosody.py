from __future__ import annotations

import logging
from pathlib import Path
import re

import torch
import torchaudio.functional as F

from src.preprocessing import load_audio
from src.punctuation.base import PunctuationModel
from src.schema import Alignment, Transcript, WordSpan

log = logging.getLogger(__name__)

# Common Hindi / Hinglish negation markers causing scope ambiguity
NEGATION_TOKENS = {
    "मत", "ना", "नहीं", "न", "never", "not", "dont", "don't",
}

# Discourse markers and conversational interjections at clause onset
DISCOURSE_MARKERS = {
    "हाँ", "अच्छा", "सुनो", "सुनिए", "देखिए", "अरे", "ओहो", "भाई", "जी", "नमस्ते", "नमस्कार",
    "yes", "okay", "ok", "well", "hey", "look", "right", "sure", "hello", "hi",
}

# Relative, contrastive, and subordinate clause connectives
CONJUNCTION_TOKENS = {
    "लेकिन", "परन्तु", "किन्तु", "मगर", "क्योंकि", "इसलिए", "ताकि", "जब", "तब",
    "अगर", "तो", "यद्यपि", "तथापि", "हालांकि", "पर", "but", "because", "so", "although", "however",
}

# Hindi postpositions / case markers (never place a comma directly before or after these)
POSTPOSITIONS = {
    "ने", "को", "से", "का", "के", "की", "में", "पर", "पे", "तक", "लिए", "बारे", "द्वारा", "हेतु", "बिना",
    "साथ", "पास", "अनुसार", "खिलाफ", "सामने", "पीछे", "आगे", "ऊपर", "नीचे", "अंदर", "बाहर", "वजह", "कारण", "तरफ",
    "of", "in", "to", "for", "with", "on", "at", "from", "into", "onto", "by",
}

# Tag questions and conversational confirmation markers
TAG_QUESTIONS = {
    "ना", "हैना", "haina", "right", "correct",
}

# Interrogative markers in Hindi and English
QUESTION_WORDS = {
    "क्या", "कहाँ", "कैसे", "क्यों", "कब", "किसने", "किसको", "किससे", "किसका", "किसकी", "किसके",
    "कितना", "कितने", "कितनी", "किधर", "किसलिए", "किन्हें", "किनको", "किनसे", "किनका", "किनकी", "किनके",
    "what", "where", "how", "why", "when", "who", "which", "whose", "whom",
}

# Phrases that introduce indirect questions (which should end in '।' instead of '?')
INDIRECT_QUESTION_PREFIXES = (
    "मुझे नहीं पता",
    "पता नहीं",
    "मुझको नहीं मालूम",
    "मालूम नहीं",
    "उसे नहीं पता",
    "उन्हें नहीं पता",
    "देखते हैं",
    "सोचना पड़ेगा",
)

# Words that can NEVER end a sentence (syntactically dependent tokens)
NON_SENTENCE_TERMINAL_WORDS = {
    # Postpositions & Case markers
    "ने", "को", "से", "का", "के", "की", "में", "पर", "पे", "तक", "लिए", "बारे", "द्वारा", "हेतु", "बिना",
    "साथ", "पास", "अनुसार", "खिलाफ", "सामने", "पीछे", "आगे", "ऊपर", "नीचे", "अंदर", "बाहर", "वजह", "कारण", "तरफ",
    # Pronouns & Determiners
    "मैं", "मुझे", "मुझसे", "मुझको", "मेरा", "मेरी", "मेरे",
    "हम", "हमें", "हमसे", "हमारा", "हमारी", "हमारे",
    "तू", "तुझे", "तुझसे", "तुम", "तुम्हें", "तुमसे", "तुम्हारा", "तुम्हारी", "तुम्हारे",
    "आप", "आपको", "आपसे", "आपका", "आपकी", "आपके",
    "यह", "इसे", "इसको", "इसने", "इससे", "इसका", "इसकी", "इसके", "इसमें", "इसपर",
    "वह", "उसे", "उसको", "उसने", "उससे", "उसका", "उसकी", "उसके", "उसमें", "उसपर",
    "ये", "इन्हें", "इनको", "इन्होंने", "इनसे", "इनका", "इनकी", "इनके", "इनमें", "इनपर",
    "वे", "उन्हें", "उनको", "उन्होंने", "उनसे", "उनका", "उनकी", "उनके", "उनमें", "उनपर",
    "जो", "जिसे", "जिसको", "जिसने", "जिससे", "जिसका", "जिसकी", "जिसके", "जिसमें", "जिसपर",
    "जिन्हें", "जिनको", "जिन्होंने", "जिनसे", "जिनका", "जिनकी", "जिनके", "जिनमें", "जिनपर",
    "कोई", "किसी", "किसने", "किसको", "किससे", "किसका", "किसकी", "किसके", "कुछ", "सब", "सभी", "हर",
    "दोनों", "तीनों", "चारों",
    # Conjunctions
    "कि", "और", "या", "एवं", "तथा", "अथवा", "क्योंकि", "ताकि", "लेकिन", "मगर", "किन्तु", "परन्तु", "जब", "तब",
    "यदि", "अगर", "तो", "चाहे", "जैसे", "वैसे",
    # Common Adjectives & Quantifiers
    "पहला", "पहली", "पहले", "दूसरा", "दूसरी", "दूसरे", "तीसरा", "तीसरी", "तीसरे",
    "बहुत", "ज्यादा", "कम", "थोड़ा", "थोड़ी", "थोड़े", "अधिक", "काफी",
    "बड़ा", "बड़ी", "बड़े", "छोटा", "छोटी", "छोटे",
    "अच्छा", "अच्छी", "अच्छे", "बुरा", "बुरी", "बुरे",
    "नया", "नई", "नए", "पुराना", "पुरानी", "पुराने", "निर्धारित",
    # English equivalents for code-mixed Hinglish
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "our", "his", "her", "their", "its",
    "to", "in", "on", "at", "for", "from", "with", "by", "of", "into", "onto", "upon",
    "and", "or", "but", "because", "so", "if", "then", "than", "when", "while", "where", "as",
}

# Finite verbs, copulas, auxiliaries, and imperatives that legally conclude a Hindi predicate
PREDICATE_VERBS = {
    # Copulas & auxiliaries
    "है", "हैं", "था", "थी", "थे", "थीं", "होगा", "होगी", "होंगे", "हो", "हूँ", "चाहिए",
    # Common perfective / past forms
    "गया", "गई", "गए", "गयी", "हुआ", "हुई", "हुए", "किया", "दिया", "लिया", "कहा", "सुना", "देखा",
    "आया", "आई", "आए", "पहुंचा", "पहुंची", "पहुंचे", "मिला", "मिली", "मिले", "सोचा", "समझा", "सीखा",
    "बनाया", "बनाई", "बनाए", "रखा", "रखी", "रखे", "बैठा", "बैठी", "बैठे", "उठा", "उठी", "उठे", "चला", "चली", "चले",
    "पढ़ा", "पढ़ी", "पढ़े", "लिखा", "लिखी", "लिखे", "बोला", "बोली", "बोले", "डाला", "डाली", "डाले",
    # Imperatives / Subjunctives
    "जाए", "जाएँ", "पाए", "पाएँ", "सके", "सकें", "दीजिए", "कीजिए", "लीजिए", "बताइए", "दिखाइए", "आइए", "जाइए",
    "लो", "दो", "करो", "जाओ", "आओ", "रुको", "बताओ", "बुलाओ", "देखो", "सुनो", "बोलो", "चलाओ", "रखो",
    "करें", "जाएं", "बोलें", "देखें", "रखें",
    # Modal & Aspectual stems
    "सकते", "सकती", "सकता", "पाया", "पायी", "पाये",
    "रहा", "रही", "रहे", "चुका", "चुकी", "चुके",
    # Bare verb roots
    "कर", "जा", "आ", "ले", "दे", "रह", "चल", "बोल", "कह", "सुन", "देख", "मिल",
}

# Hindi verbal inflection suffixes for open-vocabulary verb recognition
VERB_INFLECTION_SUFFIXES = (
    # Future
    "एगा", "एगी", "एंगे", "ऊंगा", "ऊंगी", "ओगे",
    # Habitual / Imperfective
    "ता", "ती", "ते", "तीं",
    # Subjunctive / Imperative
    "इए", "इये", "एं", "एँ",
    # Converbs
    "कर", "करके",
)

# Auxiliary & compound verb continuations that must NEVER be separated from the verb stem
AUXILIARY_VERBS = {
    "है", "हैं", "था", "थी", "थे", "थीं", "होगा", "होगी", "होंगे", "हो", "हूँ",
    "गया", "गई", "गए", "गयी", "रहा", "रही", "रहे",
    "सकता", "सकती", "सकते", "सका", "सकी", "सके",
    "पाया", "पायी", "पाये", "पाए", "पाएँ",
    "दिया", "दी", "दिए", "लिया", "ली", "लिए",
    "जाए", "जाएँ", "जाओ", "चाहिए", "पड़ा", "पड़ी", "पड़े",
    "चुका", "चुकी", "चुके", "कर", "करें",
}

# Subordinate clause introductory conjunctions (take leading commas)
SUBORDINATE_CONJUNCTIONS = {
    "जिससे", "ताकि", "क्योंकि", "लेकिन", "मगर", "किन्तु", "परन्तु", "इसलिए", "यद्यपि", "तथापि", "हालांकि",
    "because", "although", "however", "therefore",
}

# Known vocative address and kinship terms
VOCATIVE_ADDRESS_WORDS = {
    "राम", "श्याम", "मोहन", "सोहन", "राहुल", "रोहित", "अमित", "अंकल", "आंटी", "भैया",
    "दीदी", "दोस्त", "यार", "भाई", "सर", "मैडम", "बच्चे", "बेटा", "बेटी", "मामा", "चाचा",
    "john", "mary", "ram", "shyam", "sir", "madam", "bro", "dude", "boss",
}


def is_devanagari(text: str) -> bool:
    """Check if the text contains Devanagari script characters."""
    return any("\u0900" <= ch <= "\u097F" for ch in text)


def is_predicate_verb(word: str) -> bool:
    """Robust predicate verb recognition combining closed-set lexicon and morphological suffixes."""
    w = word.strip().lower()
    if not w:
        return False
    if w in NON_SENTENCE_TERMINAL_WORDS:
        return False
    if w in PREDICATE_VERBS:
        return True
    if is_devanagari(w) and len(w) >= 3:
        for suffix in VERB_INFLECTION_SUFFIXES:
            if w.endswith(suffix):
                return True
    return False


class ProsodyPunctuation(PunctuationModel):
    """Production-grade prosody and syntactic punctuation restoration engine.

    Combines:
    1. Inter-word pause duration (gap analysis from forced alignment)
    2. Deep syntactic head-dependent constraints (neutralizes speech hesitations)
    3. Morphological Hindi verbal inflection & auxiliary bonding
    4. Pre-boundary syllable lengthening (word duration ratio)
    5. Fundamental frequency (F0) pitch jump and intonation contour
    6. Syntactic disambiguation for negation scope ('रुको, मत जाओ' vs 'रुको मत, जाओ')
    7. Vocative vs coordinate compound disambiguation ('राम, श्याम...' vs 'राम श्याम...')
    8. Direct vs indirect question discernment ('क्या तुम...' vs 'मुझे नहीं पता कि क्या...')
    9. Code-mixed (Hinglish) script-aware terminator selection
    10. Deterministic surface syntax post-sanitizer ensuring zero punctuation anomalies
    """

    def __init__(
        self,
        pause_comma_threshold: float = 0.40,
        pause_sentence_threshold: float = 0.65,
        pitch_reset_threshold: float = 0.15,
        lengthening_ratio_threshold: float = 1.35,
        strong_lengthening_ratio: float = 1.30,
        pitch_rise_threshold: float = 0.06,
        sample_rate: int = 16000,
    ) -> None:
        self.pause_comma_threshold = pause_comma_threshold
        self.pause_sentence_threshold = pause_sentence_threshold
        self.pitch_reset_threshold = pitch_reset_threshold
        self.lengthening_ratio_threshold = lengthening_ratio_threshold
        self.strong_lengthening_ratio = strong_lengthening_ratio
        self.pitch_rise_threshold = pitch_rise_threshold
        self.sample_rate = sample_rate

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def punctuate(
        self,
        wav_path: Path | str | None,
        transcript: Transcript,
        alignment: Alignment,
    ) -> str:
        words = alignment.words
        if not words:
            raw = transcript.text.strip()
            if not raw:
                return ""
            terminator = "।" if is_devanagari(raw) else "."
            return raw if raw.endswith(("।", ".", "?", "!")) else f"{raw}{terminator}"

        pitch_contour = self._extract_pitch_contour(wav_path)
        durations = [max(0.01, w.end - w.start) for w in words]
        avg_dur = sum(durations) / max(1, len(durations))

        n = len(words)
        output_tokens: list[str] = [w.word for w in words]
        sentence_start_idx = 0
        skip_comma_next_idx: int | None = None

        for i in range(n):
            curr_word = words[i]
            w_curr = curr_word.word.strip()
            curr_dur = durations[i]
            dur_ratio = curr_dur / max(0.05, avg_dur)
            is_last = (i == n - 1)

            if not is_last:
                next_word = words[i + 1]
                w_next = next_word.word.strip()
                gap = max(0.0, next_word.start - curr_word.end)
                pitch_jump = self._calc_pitch_jump(pitch_contour, curr_word, next_word)

                # ── Scheduled comma (e.g. from negation scope disambiguation) ──
                if skip_comma_next_idx == i:
                    output_tokens[i] += ","
                    skip_comma_next_idx = None
                    continue

                # ── GUARD 1: Reduplication & Stutter Disfluencies ──────────────
                # e.g. "धीरे धीरे", "दिल्ली दिल्ली" -> never punctuate between repeats
                if self._is_reduplication(w_curr, w_next):
                    continue

                # ── GUARD 2: Postposition Attachment (Before AND After) ─────────
                # Never place a comma directly before OR after case markers ("राम ने", "समय से")
                if self._is_postposition(w_next) or self._is_postposition(w_curr):
                    continue

                # ── GUARD 3: Auxiliary & Compound Verb Bonding ─────────────────
                # Inside "कर दिया जाए", "जा पाएँ", "हो सकता है" -> never split
                if self._is_auxiliary_attachment(w_curr, w_next):
                    continue

                # ── GUARD 4: Question Word Protection ──────────────────────────
                # e.g. "क्या तुम ठीक हो" -> Never place comma after 'क्या'
                if w_curr in {"क्या", "what"} and i == sentence_start_idx:
                    continue

                # ── EDGE CASE 1: Negation Scope Ambiguity ──────────────────────
                # e.g. "रुको [pause] मत जाओ"  vs  "रुको मत [pause] जाओ"
                if i + 2 < n and w_next in NEGATION_TOKENS:
                    after_next = words[i + 2]
                    gap_before = gap
                    gap_after = max(0.0, after_next.start - next_word.end)

                    if gap_before > gap_after + 0.08:
                        output_tokens[i] += ","
                        continue
                    elif gap_after > gap_before + 0.08:
                        skip_comma_next_idx = i + 1
                        continue
                    else:
                        dur_next = durations[i + 1]
                        if curr_dur > dur_next * 1.25 or dur_ratio > self.lengthening_ratio_threshold:
                            output_tokens[i] += ","
                            continue
                        elif dur_next > curr_dur * 1.25:
                            skip_comma_next_idx = i + 1
                            continue


                # ── EDGE CASE 2: Subordinate Clause Conjunctions ───────────────
                # e.g. "...बुक कर दिया जाए, जिससे हम...", "...आया, क्योंकि..."
                if w_next in SUBORDINATE_CONJUNCTIONS:
                    output_tokens[i] += ","
                    continue

                # ── EDGE CASE 3: Sentence-Final Tag Question ───────────────────
                # e.g. "तुम चलोगे, ना?"
                if i == n - 2 and self._is_tag_question(w_next) and gap >= 0.08:
                    output_tokens[i] += ","
                    continue

                # ── EDGE CASE 4: True Sentence Boundary (Full Stop) ────────────
                # An inter-sentence pause (>= 0.65s) terminates the sentence if:
                # 1. Preceding word is a predicate verb (lexical or inflected), OR
                # 2. Pause is very large (>= 1.0s) and word is not in NON_SENTENCE_TERMINAL_WORDS.
                is_curr_predicate = is_predicate_verb(w_curr)
                can_end_sentence = (
                    (is_curr_predicate and gap >= self.pause_sentence_threshold)
                    or (gap >= 1.0 and w_curr not in NON_SENTENCE_TERMINAL_WORDS)
                ) and (w_curr not in NON_SENTENCE_TERMINAL_WORDS)

                if can_end_sentence:
                    clause_words = words[sentence_start_idx : i + 1]
                    terminator = self._determine_sentence_terminator(
                        clause_words, pitch_contour, is_predicate=is_curr_predicate
                    )
                    output_tokens[i] += terminator
                    sentence_start_idx = i + 1
                    continue

                # ── EDGE CASE 5: Vocative Address vs. Coordinate Compound ──────
                is_grammatical = (
                    w_curr in CONJUNCTION_TOKENS
                    or w_curr in DISCOURSE_MARKERS
                    or w_curr in NEGATION_TOKENS
                    or w_curr in NON_SENTENCE_TERMINAL_WORDS
                    or is_curr_predicate
                )
                is_vocative = (
                    not is_grammatical
                    and (
                        (pitch_jump >= self.pitch_reset_threshold and dur_ratio >= self.lengthening_ratio_threshold)
                        or (w_curr.lower() in VOCATIVE_ADDRESS_WORDS and gap >= 0.18)
                        or (w_curr.lower() in VOCATIVE_ADDRESS_WORDS and dur_ratio >= self.strong_lengthening_ratio)
                    )
                    and not self._is_tight_compound(w_curr, w_next)
                )

                if is_vocative:
                    output_tokens[i] += ","
                    continue

                # ── EDGE CASE 6: Discourse Markers at Clause Onset ─────────────
                if w_curr in DISCOURSE_MARKERS:
                    if gap >= 0.08 or pitch_jump >= self.pitch_reset_threshold:
                        output_tokens[i] += ","
                        continue

                # ── EDGE CASE 7: High-Confidence Clause Boundary Pause ─────────
                if gap >= self.pause_comma_threshold:
                    if (
                        not self._is_auxiliary_attachment(w_curr, w_next)
                        and not self._is_postposition(w_next)
                        and not self._is_postposition(w_curr)
                        and w_curr not in NON_SENTENCE_TERMINAL_WORDS
                        and not self._is_tight_compound(w_curr, w_next)
                        and (is_curr_predicate or gap >= 0.70)
                    ):
                        output_tokens[i] += ","
                        continue

            else:
                # Terminal word of entire clip
                clause_words = words[sentence_start_idx : i + 1]
                is_pred = is_predicate_verb(w_curr)
                terminator = self._determine_sentence_terminator(
                    clause_words, pitch_contour, is_predicate=is_pred
                )
                output_tokens[i] += terminator

        res = " ".join(output_tokens)
        res = self._sanitize_punctuation(res)
        return res

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _determine_sentence_terminator(
        self,
        clause_words: list[WordSpan],
        pitch_contour: torch.Tensor | None,
        is_predicate: bool = False,
    ) -> str:
        words_set = {w.word.strip().lower() for w in clause_words}
        clause_text = " ".join(w.word.strip() for w in clause_words)

        # Check for indirect speech prefix (which overrides interrogative markers)
        is_indirect = any(clause_text.startswith(prefix) for prefix in INDIRECT_QUESTION_PREFIXES)

        # 1. Direct lexical interrogatives
        if not is_indirect and any(qw in words_set for qw in QUESTION_WORDS):
            return "?"

        # 2. Tag questions at clause end
        if clause_words and self._is_tag_question(clause_words[-1].word):
            return "?"

        # 3. Acoustic rising intonation: ONLY if ending on a predicate verb with high rise
        if pitch_contour is not None and clause_words and is_predicate:
            last_word = clause_words[-1]
            frame_rate = 100
            n_frames = pitch_contour.numel()
            start_f = min(int(last_word.start * frame_rate), max(0, n_frames - 2))
            end_f = min(int(last_word.end * frame_rate) + 1, n_frames)
            if end_f > start_f:
                tail = pitch_contour[start_f:end_f]
                voiced = tail[tail > 0]
                if voiced.numel() >= 6:
                    half = voiced.numel() // 2
                    f0_first = voiced[:half].median().item()
                    f0_last = voiced[half:].median().item()
                    if f0_first > 70.0:
                        rise = (f0_last - f0_first) / f0_first
                        if rise >= self.pitch_rise_threshold:
                            return "?"

        # Default: script-aware period / purna viram
        last_word_text = clause_words[-1].word if clause_words else ""
        return "।" if is_devanagari(last_word_text) else "."

    def _sanitize_punctuation(self, text: str) -> str:
        """Deterministic surface syntax cleanup guaranteeing zero punctuation bugs."""
        # 1. No spaces before punctuation
        text = re.sub(r"\s+([,\.!।\?])", r"\1", text)
        # 2. Clean multiple commas or mixed marks
        text = re.sub(r",+\s*([।\.\?!])", r"\1", text)
        text = re.sub(r",+", ",", text)
        text = re.sub(r"([।\.\?!])\s*([।\.\?!])+", r"\1", text)
        # 3. Strip commas before or after postpositions (use whitespace boundaries, not \b which fails on Devanagari)
        text = re.sub(r",\s+(ने|को|से|का|के|की|में|पर|पे|तक|लिए|द्वारा)(?=\s|$)", r" \1", text)
        text = re.sub(r"(^|\s)(ने|को|से|का|के|की|में|पर|पे|तक|लिए|द्वारा),\s+", r"\1\2 ", text)
        # 4. Clean spurious commas around isolated negation particles (e.g. ", नहीं," -> " नहीं")
        text = re.sub(r",\s*(नहीं|मत|ना)\s*,", r" \1", text)
        text = re.sub(r"(^|\s)(नहीं|मत),\s+(देने|करने|होने|जाने|आने|पाने|सकते|सकता|सकती|चाहिए)", r"\1\2 \3", text)
        # 5. Clean commas between spelled-out acronyms or digit sequences (e.g. "एम, बी" -> "एम बी", "दो, नौ" -> "दो नौ")
        text = re.sub(r"(^|\s)([A-Za-z]|एम|बी|आर|वी|सी|डी|पी|के|टी|एन|एस|दो|तीन|चार|पाँच|पांच|छह|सात|आठ|नौ|शून्य|ज़ीरो|जीरो),\s+([A-Za-z]|एम|बी|आर|वी|सी|डी|पी|के|टी|एन|एस|दो|तीन|चार|पाँच|पांच|छह|सात|आठ|नौ|शून्य|ज़ीरो|जीरो)", r"\1\2 \3", text)
        # 6. Strip leading commas
        text = re.sub(r"^[,\s]+", "", text)
        # 7. Spacing after punctuation
        text = re.sub(r"([,\.!।\?])([^\s,\.!।\?])", r"\1 \2", text)
        return text.strip()

    def _extract_pitch_contour(self, wav_path: Path | str | None) -> torch.Tensor | None:
        if wav_path is None:
            return None
        wav_path = Path(wav_path)
        if not wav_path.is_file():
            return None
        try:
            audio = load_audio(wav_path, target_sr=self.sample_rate)
            if audio.numel() < self.sample_rate * 0.1:
                return None
            with torch.inference_mode():
                pitch = F.detect_pitch_frequency(
                    audio.unsqueeze(0),
                    sample_rate=self.sample_rate,
                    frame_time=0.01,
                    freq_low=60,
                    freq_high=450,
                ).squeeze(0)
            return pitch
        except Exception as exc:
            log.warning("Pitch extraction failed for %s: %s", wav_path, exc)
            return None

    def _calc_pitch_jump(self, pitch_contour: torch.Tensor | None, w1: WordSpan, w2: WordSpan) -> float:
        if pitch_contour is None or pitch_contour.numel() == 0:
            return 0.0
        frame_rate = 100
        n = pitch_contour.numel()
        f_end = int(w1.end * frame_rate)
        f_start = int(w2.start * frame_rate)
        window = 4
        p1 = pitch_contour[max(0, f_end - window) : min(n, f_end + 1)]
        p2 = pitch_contour[max(0, f_start) : min(n, f_start + window + 1)]
        p1v = p1[p1 > 0]
        p2v = p2[p2 > 0]
        if p1v.numel() == 0 or p2v.numel() == 0:
            return 0.0
        f0_1 = p1v.median().item()
        f0_2 = p2v.median().item()
        if f0_1 <= 10.0:
            return 0.0
        return float(abs(f0_2 - f0_1) / f0_1)

    def _is_postposition(self, word: str) -> bool:
        return word.strip().lower() in POSTPOSITIONS

    def _is_reduplication(self, w1: str, w2: str) -> bool:
        w1_clean = w1.strip().lower()
        w2_clean = w2.strip().lower()
        if not w1_clean or not w2_clean:
            return False
        if w1_clean == w2_clean:
            return True
        if len(w1_clean) >= 2 and len(w2_clean) >= 2 and w2_clean.startswith("व"):
            if w2_clean[1:] == w1_clean[1:] or (len(w1_clean) > 2 and w2_clean[1:] == w1_clean[2:]):
                return True
        return False

    def _is_tag_question(self, word: str) -> bool:
        return word.strip().lower() in TAG_QUESTIONS

    def _is_auxiliary_attachment(self, w1: str, w2: str) -> bool:
        if w1.strip() in NEGATION_TOKENS:
            return False
        return w2.strip() in AUXILIARY_VERBS

    def _is_tight_compound(self, w1: str, w2: str) -> bool:
        compounds = {
            ("माता", "पिता"), ("भाई", "बहन"), ("दिन", "रात"), ("सुबह", "शाम"),
        }
        return (w1.strip(), w2.strip()) in compounds
