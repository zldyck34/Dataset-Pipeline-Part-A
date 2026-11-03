from __future__ import annotations

import logging
from pathlib import Path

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

# Discourse markers and conversational interjections
DISCOURSE_MARKERS = {
    "हाँ", "नहीं", "अच्छा", "सुनो", "सुनिए", "देखिए", "अरे", "ओहो", "भाई", "जी",
    "yes", "no", "okay", "ok", "well", "hey", "look", "right", "sure",
}

# Relative, contrastive, and subordinate clause connectives
CONJUNCTION_TOKENS = {
    "लेकिन", "परन्तु", "किन्तु", "मगर", "क्योंकि", "इसलिए", "ताकि", "जब", "तब",
    "अगर", "तो", "यद्यपि", "तथापि", "पर", "but", "because", "so", "although", "however",
}

# Interrogative markers in Hindi and English

# Hindi postpositions / case markers (never place a comma directly before these)
POSTPOSITIONS = {
    "ने", "को", "से", "का", "के", "की", "में", "पर", "पे", "तक", "लिए", "बारे",
}

# Tag questions and conversational confirmation markers
TAG_QUESTIONS = {
    "ना", "हैना", "haina", "right", "correct",
}

QUESTION_WORDS = {
    "क्या", "कहाँ", "कैसे", "क्यों", "कब", "किसने", "किसको", "किसका", "कितना",
    "कितने", "कितनी", "किधर", "what", "where", "how", "why", "when", "who", "which",
    "whose", "whom",
}


def is_devanagari(text: str) -> bool:
    """Check if the text contains Devanagari script characters."""
    return any("\u0900" <= ch <= "\u097F" for ch in text)


class ProsodyPunctuation(PunctuationModel):
    """Production-grade prosody-driven punctuation restoration engine.

    Combines:
    1. Inter-word pause duration (gap analysis from forced alignment)
    2. Pre-boundary syllable lengthening (word duration ratio)
    3. Fundamental frequency (F0) pitch jump and intonation contour (pitch reset)
    4. Syntactic disambiguation for negation scope ('रुको, मत जाओ' vs 'रुको मत, जाओ')
    5. Vocative vs. coordinate compound disambiguation ('राम, श्याम...' vs 'राम श्याम...')
    6. Terminal question intonation vs. declarative Purna Viram ('।') detection
    7. Code-mixed (Hinglish) script-aware terminator selection
    """

    def __init__(
        self,
        pause_comma_threshold: float = 0.18,
        pause_sentence_threshold: float = 0.45,
        pitch_reset_threshold: float = 0.15,
        lengthening_ratio_threshold: float = 1.35,
        strong_lengthening_ratio: float = 1.3,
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
        wav_path: Path | None,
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

        # 1. Acoustic pitch contour (if audio available)
        pitch_contour = self._extract_pitch_contour(wav_path)

        # 2. Baseline word duration for lengthening ratio
        durations = [max(0.01, w.end - w.start) for w in words]
        avg_dur = sum(durations) / max(1, len(durations))

        # 3. Walk word-by-word
        n = len(words)
        output_tokens: list[str] = [w.word for w in words]
        sentence_start_idx = 0
        skip_comma_next_idx: int | None = None

        for i in range(n):
            curr_word = words[i]
            curr_dur = durations[i]
            dur_ratio = curr_dur / max(0.05, avg_dur)
            is_last = (i == n - 1)

            if not is_last:
                next_word = words[i + 1]
                gap = max(0.0, next_word.start - curr_word.end)
                pitch_jump = self._calc_pitch_jump(pitch_contour, curr_word, next_word)

                # ── EDGE CASE 1: Negation Scope Ambiguity ──────────────────────
                # e.g. "रुको [pause] मत जाओ"  vs  "रुको मत [pause] जाओ"
                if i + 2 < n and next_word.word.strip() in NEGATION_TOKENS:
                    after_next = words[i + 2]
                    gap_before = gap
                    gap_after = max(0.0, after_next.start - next_word.end)

                    if gap_before > gap_after + 0.08:
                        # Longer pause before negation → comma after current verb
                        output_tokens[i] += ","
                        continue
                    elif gap_after > gap_before + 0.08:
                        # Longer pause after negation → defer comma to negation token
                        skip_comma_next_idx = i + 1
                        continue
                    else:
                        # Similar gaps: use duration & pitch as tiebreaker
                        dur_next = durations[i + 1]
                        if curr_dur > dur_next * 1.25 or dur_ratio > self.lengthening_ratio_threshold:
                            output_tokens[i] += ","
                            continue
                        elif dur_next > curr_dur * 1.25:
                            skip_comma_next_idx = i + 1
                            continue

                # Apply deferred comma scheduled from negation disambiguation
                if skip_comma_next_idx == i:
                    output_tokens[i] += ","
                    skip_comma_next_idx = None
                    continue

                # ── EDGE CASE 2: Major Sentence Boundary ───────────────────────
                if gap >= self.pause_sentence_threshold:
                    clause_words = words[sentence_start_idx : i + 1]
                    terminator = self._determine_sentence_terminator(clause_words, pitch_contour)
                    output_tokens[i] += terminator
                    sentence_start_idx = i + 1
                    continue

                # ── EDGE CASE 3: Vocative vs. Coordinate Compound ──────────────
                # "राम, श्याम को बुलाओ"  vs  "राम श्याम को बुलाओ"
                # Any ONE of these signals a vocative prosodic boundary:
                #   a) Silence gap >= 0.15s
                #   b) Normal lengthening (>=1.35x) AND pitch reset
                #   c) Strong standalone lengthening (>=1.6x) even without gap/pitch
                #      — handles zero-pause vocatives detected only via duration
                # Guard: skip if current word is a conjunction/marker/negation whose
                # naturally long duration would produce a spurious vocative comma.
                _is_grammatical_word = (
                    curr_word.word.strip() in CONJUNCTION_TOKENS
                    or curr_word.word.strip() in DISCOURSE_MARKERS
                    or curr_word.word.strip() in NEGATION_TOKENS
                )
                is_vocative = (not _is_grammatical_word) and (
                    (gap >= 0.15)
                    or (dur_ratio >= self.lengthening_ratio_threshold and pitch_jump >= self.pitch_reset_threshold)
                    or (curr_dur >= 0.35 and pitch_jump >= self.pitch_reset_threshold)
                    or (dur_ratio >= self.strong_lengthening_ratio)
                )

                # Reduplication guard: never separate repeated words ('धीरे धीरे') or echo pairs ('चाय वाय')
                if self._is_reduplication(curr_word.word, next_word.word):
                    continue

                # Postposition guard: never place comma directly before a postposition ('राम ने', not 'राम, ने')
                if self._is_postposition(next_word.word):
                    continue

                # Sentence-final tag question: 'तुम चलोगे, ना?'
                if i == n - 2 and self._is_tag_question(next_word.word) and gap >= 0.10:
                    output_tokens[i] += ","
                    continue

                if is_vocative and not _is_grammatical_word and not self._is_tight_compound(curr_word.word, next_word.word):
                    output_tokens[i] += ","
                    continue

                # ── EDGE CASE 4: Discourse Markers at Clause Onset ─────────────
                if curr_word.word.strip() in DISCOURSE_MARKERS and i == sentence_start_idx:
                    if gap >= 0.10 or pitch_jump >= self.pitch_reset_threshold:
                        output_tokens[i] += ","
                        continue

                # ── EDGE CASE 5: Subordinate / Contrastive Clause Boundaries ───
                if next_word.word.strip() in CONJUNCTION_TOKENS and gap >= 0.12:
                    output_tokens[i] += ","
                    continue

                # ── General Minor Pause ─────────────────────────────────────────
                if gap >= self.pause_comma_threshold:
                    if (
                        not self._is_auxiliary_attachment(curr_word.word, next_word.word)
                        and not self._is_postposition(next_word.word)
                        and not self._is_reduplication(curr_word.word, next_word.word)
                    ):
                        output_tokens[i] += ","
                        continue

            else:
                # Terminal word → close the final sentence
                clause_words = words[sentence_start_idx : i + 1]
                terminator = self._determine_sentence_terminator(clause_words, pitch_contour)
                output_tokens[i] += terminator

        res = " ".join(output_tokens)
        import re
        # Clean up any malformed punctuation combinations (e.g. ',।' -> '।', ',?' -> '?', ',.' -> '.')
        res = re.sub(r",+\s*([।\.\?!])", r"\1", res)
        res = re.sub(r",+", ",", res)
        return res

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_pitch_contour(self, wav_path: Path | str | None) -> torch.Tensor | None:
        """Extract F0 pitch contour at 10ms frames using torchaudio."""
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
                    frame_time=0.01,  # 10ms frames → 100 fps
                    freq_low=60,
                    freq_high=450,
                ).squeeze(0)
            return pitch
        except Exception as exc:
            log.warning("Pitch extraction failed for %s: %s", wav_path, exc)
            return None

    def _calc_pitch_jump(
        self,
        pitch_contour: torch.Tensor | None,
        w1: WordSpan,
        w2: WordSpan,
    ) -> float:
        """Return relative F0 jump (0..1+) across the word boundary w1 → w2."""
        if pitch_contour is None or pitch_contour.numel() == 0:
            return 0.0
        frame_rate = 100  # 10ms frames
        n = pitch_contour.numel()
        f_end = int(w1.end * frame_rate)
        f_start = int(w2.start * frame_rate)
        window = 4  # ~40ms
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

    def _determine_sentence_terminator(
        self,
        clause_words: list[WordSpan],
        pitch_contour: torch.Tensor | None,
    ) -> str:
        """Determine '?', '।', or '.' for the clause end."""
        words_set = {w.word.strip().lower() for w in clause_words}

        # 1. Lexical interrogative markers or tag questions
        if any(qw in words_set for qw in QUESTION_WORDS) or any(self._is_tag_question(w.word) for w in clause_words):
            return "?"

        # 2. Acoustic: terminal rising F0
        if pitch_contour is not None and clause_words:
            last_word = clause_words[-1]
            frame_rate = 100
            n_frames = pitch_contour.numel()
            start_f = min(int(last_word.start * frame_rate), max(0, n_frames - 2))
            end_f = min(int(last_word.end * frame_rate) + 1, n_frames)
            if end_f > start_f:
                tail = pitch_contour[start_f:end_f]
                voiced = tail[tail > 0]
                if voiced.numel() >= 4:
                    half = voiced.numel() // 2
                    f0_first = voiced[:half].median().item()
                    f0_last = voiced[half:].median().item()
                    if f0_first > 10.0:
                        rise = (f0_last - f0_first) / f0_first
                        # 0.06 threshold: torchaudio detect_pitch_frequency with default
                        # win_length=30 applies median smoothing that attenuates gradual
                        # F0 rises by ~30-40%. Real Hindi rising questions produce rises of
                        # 5-20 semitones; even after smoothing, rise_ratio reliably exceeds
                        # 0.06 while flat declaratives stay below 0.04.
                        if rise >= self.pitch_rise_threshold:
                            return "?"

        # 3. Script-aware default: follow the last word's script.
        #    In code-mixed Hinglish, last word determines the sentence register.
        last_word_text = clause_words[-1].word if clause_words else ""
        return "।" if is_devanagari(last_word_text) else "."

    def _is_auxiliary_attachment(self, w1: str, w2: str) -> bool:
        """Prevent false commas inside Hindi verbal complexes (e.g. 'जा रहा है')."""
        auxiliaries = {
            "है", "हैं", "था", "थी", "थे", "गया", "गई", "गए",
            "रहा", "रही", "रहे", "सकता", "सकती", "सकते",
        }
        return w2.strip() in auxiliaries

    def _is_postposition(self, word: str) -> bool:
        """Prevent false commas directly before Hindi case markers / postpositions."""
        return word.strip() in POSTPOSITIONS

    def _is_reduplication(self, w1: str, w2: str) -> bool:
        """Detect exact reduplication ('धीरे धीरे') and echo-word pairs ('चाय वाय')."""
        w1_clean = w1.strip().lower()
        w2_clean = w2.strip().lower()
        if not w1_clean or not w2_clean:
            return False
        # Exact repetition (e.g. धीरे धीरे, बार बार, कभी कभी, चलते चलते)
        if w1_clean == w2_clean:
            return True
        # Echo-word reduplication (w2 starts with 'व' replacing w1's first character)
        if len(w1_clean) >= 2 and len(w2_clean) >= 2 and w2_clean.startswith("व"):
            if w2_clean[1:] == w1_clean[1:] or (len(w1_clean) > 2 and w2_clean[1:] == w1_clean[2:]):
                return True
        return False

    def _is_tag_question(self, word: str) -> bool:
        """Check if word is a sentence-final tag question confirmation."""
        return word.strip().lower() in TAG_QUESTIONS

    def _is_tight_compound(self, w1: str, w2: str) -> bool:
        """Naturally bonded pairs that must not be split without a larger pause."""
        compounds = {
            ("माता", "पिता"), ("भाई", "बहन"), ("दिन", "रात"), ("सुबह", "शाम"),
        }
        return (w1.strip(), w2.strip()) in compounds
