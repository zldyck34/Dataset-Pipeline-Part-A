"""Corrected Vakyansh CTC forced aligner."""

from __future__ import annotations

import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from src.aligner.base import AlignerModel
from src.aligner.blank import BlankCalibration, calibrate_blank, VERIFIED_BLANKS
from src.aligner.boundaries import build_words_from_spans
from src.aligner.ctc import ctc_forced_align
from src.aligner.text import normalize_transcript
from src.preprocessing import load_audio, AudioLoadError
from src.schema import Alignment, Transcript, WordSpan

log = logging.getLogger(__name__)

_ALIGNER_SR = 16_000
_MODEL_SLUGS = {
    "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200": "vakyansh-wav2vec2-hindi-him-4200",
    "Harveenchadha/hindi_base_wav2vec2": "hindi_base_wav2vec2",
}

_METHOD_NAMES = {"none": "ctc", "separator": "ctc+refinement", "acoustic": "ctc+vad"}


class VakyanshAligner(AlignerModel):
    def __init__(
        self,
        model_id: str = "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
        blank_id: int | None = None,
        refinement: str = "acoustic",
        device: str = "cpu",
        cache_dir: str | None = None,
        chunk_seconds: float = 60.0,
        chunk_overlap: float = 2.0,
    ) -> None:
        if refinement not in ("none", "separator", "acoustic"):
            raise ValueError(f"unknown refinement {refinement!r}")
        if chunk_seconds < 0:
            raise ValueError("chunk_seconds must be >= 0")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be >= 0")
        self._model_id = model_id
        self._configured_blank = blank_id
        self._refinement = refinement
        self._device = device
        self._cache_dir = cache_dir
        self._chunk_seconds = float(chunk_seconds)
        self._chunk_overlap = float(chunk_overlap)
        self._last_emission_info: dict[str, Any] = {"chunked": False}
        self._processor = None
        self._model = None
        self._blank: BlankCalibration | None = None
        self._frame_seconds: float | None = None
        self._frame_offset: float = 12.5 / 1000.0
        self._separator_id: int | None = None
        self._last_diagnostics: dict[str, Any] = {}

    def load(self, device: str) -> None:
        self._device = device
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        model_path, local_only = self._find_model()
        self._processor = Wav2Vec2Processor.from_pretrained(
            model_path, local_files_only=local_only, cache_dir=self._cache_dir
        )
        self._model = Wav2Vec2ForCTC.from_pretrained(
            model_path, local_files_only=local_only, cache_dir=self._cache_dir
        ).to(device)
        self._model.eval()

        self._set_frame_geometry(self._model.config)
        self._separator_id = self._find_separator()
        if self._separator_id is None or self._separator_id == self._processor.tokenizer.unk_token_id:
            raise RuntimeError("cannot identify the word delimiter token")
        self._blank = self._calibrate_blank()
        log.info("VakyanshAligner loaded: blank=%d margin=%.3f frame_seconds=%.4f",
                 self._blank.blank_id, self._blank.margin, self._frame_seconds)

    def attach(self, model, processor, device: str | None = None,
               model_id: str | None = None) -> None:
        """Attach already-loaded components (used by batched runners)."""
        self._model = model
        self._processor = processor
        if device is not None:
            self._device = device
        if model_id is not None:
            self._model_id = model_id
        self._set_frame_geometry(self._model.config)
        self._separator_id = self._find_separator()
        self._blank = self._calibrate_blank()

    def _find_model(self) -> tuple[str, bool]:
        """Return (path or hub id, True if it is a local folder)."""
        candidates = [Path(self._model_id)]
        if self._model_id in _MODEL_SLUGS:
            candidates.append(Path("models") / _MODEL_SLUGS[self._model_id])
        for folder in candidates:
            if folder.is_dir():
                return str(folder.resolve()), True
        return self._model_id, False

    def _find_separator(self) -> int | None:
        tokenizer = self._processor.tokenizer
        return tokenizer.convert_tokens_to_ids(getattr(tokenizer, "word_delimiter_token", None) or "|")

    def _calibrate_blank(self) -> BlankCalibration:
        """Check the blank token on synthetic silence (deterministic, no audio needed)."""
        configured = self._configured_blank
        if configured is None:
            configured = VERIFIED_BLANKS.get(self._model_id)
        return calibrate_blank(self._model, self._processor, self._device,
                               configured_blank=configured, model_id=self._model_id)

    def _set_frame_geometry(self, cfg) -> None:
        """Derive stride and receptive-field centre from the model config.

        A CTC frame index is the *left* edge of a convolution window whose
        centre is ``(receptive_field - 1) / 2`` samples later. Using
        ``frame * stride`` alone therefore timestamps every frame early by
        that centre. For this model RF = 400 samples => 12.47 ms.
        """
        conv_stride = getattr(cfg, "conv_stride", [5, 2, 2, 2, 2, 2, 2])
        stride_samples = 1
        for s in conv_stride:
            stride_samples *= int(s)
        fe_sr = getattr(self._processor.feature_extractor, "sampling_rate", _ALIGNER_SR)
        self._frame_seconds = stride_samples / float(fe_sr)
        conv_kernel = getattr(cfg, "conv_kernel", None)
        if conv_kernel and len(conv_kernel) == len(conv_stride):
            rf = 1
            acc = 1
            for k, s in zip(conv_kernel, conv_stride):
                rf += (int(k) - 1) * acc
                acc *= int(s)
            self._frame_offset = ((rf - 1) / 2.0) / float(fe_sr)
        else:
            self._frame_offset = 0.0

    def align(self, wav_path: Path, transcript: Transcript) -> Alignment:
        if self._model is None or self._processor is None:
            raise RuntimeError("Model not loaded — call load() first")
        try:
            audio = load_audio(wav_path, _ALIGNER_SR)
        except AudioLoadError as exc:
            return Alignment(start=0.0, end=0.0, words=[], status="failed",
                             reason=f"audio_load_error:{exc}", diagnostics={"error": str(exc)})
        try:
            emission = self._get_emission(audio)
        except Exception as exc:
            if str(self._device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            reason = f"emission_error:{type(exc).__name__}:{exc}"
            log.warning("emission failed for %s: %s", wav_path, reason)
            return Alignment(start=0.0, end=0.0, words=[], status="failed",
                             reason=reason, diagnostics={"error": str(exc),
                                                        "chunked": bool(self._last_emission_info.get("chunked"))})
        return self.align_emission(emission, transcript, audio=audio,
                                  audio_duration=audio.shape[0] / _ALIGNER_SR)

    def align_emission(self, emission, transcript: Transcript, audio=None,
                      audio_duration: float | None = None) -> Alignment:
        """Time each word of the transcript, given the model's output for the clip.

        Words the model cannot spell (Latin letters, digits) get estimated times and
        ``status="fallback"`` instead of failing the whole clip.
        """
        if self._model is None or self._processor is None or self._blank is None:
            raise RuntimeError("Model not loaded — call load() first")
        if audio_duration is None:
            audio_duration = self._measure_duration(emission, audio)
        audio_duration = float(audio_duration)

        words_text = transcript.text.split()
        self._start_diagnostics(emission, audio_duration, len(words_text))
        if not words_text:
            return self._failed("empty_transcript", audio_duration)

        normalized, oov_chars = normalize_transcript(
            words_text, self._processor.tokenizer, self._processor.tokenizer.unk_token_id, self._separator_id
        )
        supported = [(i, wn) for i, wn in enumerate(normalized) if wn.supported]
        fallback_words = [i for i, wn in enumerate(normalized) if not wn.supported]
        self._note_unsupported(normalized, fallback_words, oov_chars)
        if not supported:
            result = self._failed("no_supported_words", audio_duration, failed_words=fallback_words)
            result.diagnostics["oov_chars"] = oov_chars
            result.diagnostics["normalized"] = [_describe(wn) for wn in normalized]
            return result

        target_ids, slices = self._build_target([wn for _, wn in supported])
        try:
            _, frame_scores, spans, ctc_backend = ctc_forced_align(
                emission[0] if emission.dim() == 3 else emission, target_ids,
                blank=self._blank.blank_id, device=self._device, return_backend=True,
            )
        except Exception as exc:
            log.warning("forced alignment failed: %s", exc)
            return self._failed(f"forced_align_error:{exc}", audio_duration)
        if len(spans) != len(target_ids):
            return self._failed("span_count_mismatch", audio_duration,
                                diagnostics_extra={"n_spans": len(spans), "n_targets": len(target_ids)})

        vad_stats: dict[str, Any] = {}
        aligned = build_words_from_spans(
            spans,
            [wn.original_text for _, wn in supported],
            slices,
            self._seconds_per_frame(),
            wav=audio,
            refinement=self._refinement,
            diagnostics={"separator_id": self._separator_id},
            time_offset=self._frame_offset,
            stats=vad_stats,
        )
        slots: list[WordSpan | None] = [None] * len(normalized)
        for (index, _), word in zip(supported, aligned):
            word.index = index
            slots[index] = word
        self._interpolate_fallbacks(normalized, slots, audio_duration)
        words = [w for w in slots if w is not None]
        self._clamp_monotonic(words, audio_duration)

        problems = _find_problems(words, audio_duration)
        if fallback_words:
            problems.append("partial_oov")
        status = "partial" if problems else "ok"
        reason = ",".join(sorted(set(problems))) or None
        score = _mean_score(frame_scores)

        self._last_diagnostics.update({
            "status": status,
            "aligned_word_count": len(supported),
            "fallback_word_count": len(fallback_words),
            "fallback_rate": round(len(fallback_words) / len(normalized), 4),
            "score": score,
            "min_token_score": _min_token_score(spans),
            "reason": reason,
            "failed_words": fallback_words,
            "ctc_backend": ctc_backend,
            **vad_stats,
            "diagnostics": {
                "token_count": len(target_ids),
                "span_count": len(spans),
                "oov_chars": oov_chars,
                "oov_words": [{**_describe(wn), "oov_chars": wn.oov_chars}
                              for wn in normalized if not wn.supported],
            },
        })
        return Alignment(
            start=round(float(words[0].start), 3),
            end=round(float(words[-1].end), 3),
            words=words,
            status=status,
            method=_METHOD_NAMES[self._refinement],
            score=score,
            failed_words=fallback_words,
            reason=reason,
            diagnostics=dict(self._last_diagnostics),
        )

    def _seconds_per_frame(self) -> float:
        return self._frame_seconds or (320 / _ALIGNER_SR)

    def _measure_duration(self, emission, audio) -> float:
        if audio is not None:
            return (audio.numel() if torch.is_tensor(audio) else len(audio)) / _ALIGNER_SR
        # The frame axis is 1 for a (1, T, C) emission and 0 for (T, C).
        frame_axis = {3: 1, 2: 0}.get(emission.dim())
        n_frames = 0 if frame_axis is None else int(emission.shape[frame_axis])
        return n_frames * self._seconds_per_frame()

    def _start_diagnostics(self, emission, audio_duration: float, word_count: int) -> None:
        self._last_diagnostics = {
            "model_id": self._model_id,
            "blank_id": self._blank.blank_id,
            "audio_duration": round(audio_duration, 3),
            "emission_frames": int(emission.shape[1]),
            "frame_seconds": self._frame_seconds,
            "frame_offset_seconds": round(self._frame_offset, 6),
            "refinement": self._refinement,
            "original_word_count": word_count,
            "oov_word_count": 0,
            "oov_char_count": 0,
            "fallback_word_count": 0,
            "aligned_word_count": 0,
            "status": "pending",
            **self._last_emission_info,
        }

    def _note_unsupported(self, normalized, fallback_words: list[int], oov_chars: list[str]) -> None:
        dropped = Counter(ch for wn in normalized for ch in wn.dropped_chars)
        self._last_diagnostics.update({
            "oov_word_count": len(fallback_words),
            "oov_char_count": len(oov_chars),
            "dropped_char_count": sum(dropped.values()),
            "dropped_chars": dict(dropped.most_common(20)),
        })

    def _failed(self, reason: str, audio_duration: float, **details: Any) -> Alignment:
        self._last_diagnostics.update(status="failed", reason=reason, **details)
        return Alignment(start=0.0, end=round(audio_duration, 3), words=[], status="failed", reason=reason,
                         failed_words=details.get("failed_words", []),
                         diagnostics=dict(self._last_diagnostics))

    def _build_target(self, words) -> tuple[list[int], list[tuple[int, int]]]:
        """Join the words' tokens with separators; also return where each word's tokens are."""
        target_ids: list[int] = []
        slices: list[tuple[int, int]] = []
        for wn in words:
            if target_ids:
                target_ids.append(self._separator_id)
            first = len(target_ids)
            target_ids.extend(wn.token_ids)
            slices.append((first, len(target_ids)))
        return target_ids, slices

    @staticmethod
    def _clamp_monotonic(words: list[WordSpan], audio_duration: float) -> None:
        """Final guard: no negative, zero or overlapping spans after rounding."""
        dur = max(0.0, float(audio_duration))
        prev_end = 0.0
        for w in words:
            s = round(max(0.0, min(float(w.start), dur)), 3)
            e = round(min(float(w.end), dur), 3)
            if s < prev_end:
                s = prev_end
            if e <= s:
                e = round(min(dur, s + 0.001), 3)
            if e <= s:  # clip ends at duration
                s = round(max(0.0, dur - 0.001), 3)
                e = dur
            w.start = s
            w.end = e
            prev_end = e

    def _interpolate_fallbacks(self, normalized, words_by_index, audio_duration: float) -> None:
        """Fill unsupported-word slots with proportional, explicitly flagged spans.

        The times are interpolation, not acoustic alignment: every such word has
        ``status="fallback"`` and the reason/characters in ``diagnostics``.
        """
        n = len(normalized)
        dur = max(0.0, float(audio_duration))
        i = 0
        while i < n:
            if words_by_index[i] is not None:
                i += 1
                continue
            j = i
            while j < n and words_by_index[j] is None:
                j += 1
            left = min(max(words_by_index[i - 1].end if i > 0 else 0.0, 0.0), dur)
            right = min(max(words_by_index[j].start if j < n else dur, left), dur)
            count = j - i
            min_step = 0.002
            if right <= left:
                # No acoustic room: keep a tiny ordered slot rather than
                # producing zero/negative durations.
                left = min(left, max(0.0, dur - count * min_step))
                right = min(dur, left + count * min_step)
            span = max(0.0, right - left)
            if span < count * min_step:
                span = max(span, min(dur - left, count * 0.0005))
                weights = [1.0] * count
            else:
                weights = [max(1, len(normalized[k].original_text)) for k in range(i, j)]
            wsum = sum(weights)
            t = left
            for pos, k in enumerate(range(i, j)):
                d = span * weights[pos] / wsum
                s = min(max(t, 0.0), dur)
                e = right if pos == count - 1 else min(t + d, dur)
                if e <= s:
                    e = min(dur, s + 0.0005)
                if e <= s:
                    s = max(0.0, dur - 0.0005)
                    e = dur
                wn = normalized[k]
                words_by_index[k] = WordSpan(
                    word=wn.original_text, start=round(s, 3), end=round(e, 3),
                    score=None, index=k, status="fallback",
                    diagnostics={"reason": wn.reason or "unsupported",
                                 "oov_chars": wn.oov_chars},
                )
                t = e
            i = j

    def _get_emission(self, audio: torch.Tensor) -> torch.Tensor:
        assert self._processor is not None and self._model is not None
        duration = audio.numel() / float(_ALIGNER_SR)
        stride = max(1, int(round((self._frame_seconds or 0.02) * _ALIGNER_SR)))
        core = int(round(self._chunk_seconds * _ALIGNER_SR / stride)) * stride
        overlap = int(round(self._chunk_overlap * _ALIGNER_SR / stride)) * stride
        if self._chunk_seconds > 0 and core > 0 and duration > (core + overlap) / _ALIGNER_SR:
            return self._get_emission_chunked(audio, core, overlap, stride)

        self._last_emission_info = {"chunked": False, "n_chunks": 1}
        return self._log_probs(audio)

    def _log_probs(self, audio: torch.Tensor) -> torch.Tensor:
        inputs = self._processor(audio.numpy(), sampling_rate=_ALIGNER_SR, return_tensors="pt")
        with torch.inference_mode():
            logits = self._model(inputs.input_values.to(self._device)).logits
        return torch.nn.functional.log_softmax(logits, dim=-1)

    def _get_emission_chunked(self, audio: torch.Tensor, core: int,
                              overlap: int, stride: int) -> torch.Tensor:
        """Run the encoder in bounded chunks and stitch the core frames.

        The encoder has no global recurrence, so a context window and discarding
        the overlap frames gives the same frame grid as one full pass while
        keeping peak memory bounded for long recordings.
        """
        total = int(audio.numel())
        if overlap * 2 >= core:
            overlap = max(stride, core // 4)
        n_chunks = int(math.ceil(total / core))
        pieces = []
        for k in range(n_chunks):
            core_start = k * core
            core_end = min(total, (k + 1) * core)
            if core_end <= core_start:
                continue
            in_start = max(0, core_start - overlap)
            in_end = min(total, core_end + overlap)
            if in_end <= in_start:
                continue
            logp = self._log_probs(audio[in_start:in_end])
            f_start = (core_start - in_start) // stride
            if k < n_chunks - 1:
                core_frames = core // stride
            else:
                core_frames = int(math.ceil((core_end - core_start) / stride))
            f_end = min(f_start + core_frames, int(logp.shape[1]))
            if f_end > f_start:
                pieces.append(logp[:, f_start:f_end, :])
        if not pieces:
            raise RuntimeError("chunked emission produced no frames")
        out = torch.cat(pieces, dim=1)
        self._last_emission_info = {
            "chunked": True,
            "n_chunks": n_chunks,
            "chunk_seconds": self._chunk_seconds,
            "chunk_overlap_seconds": self._chunk_overlap,
            "chunk_frames": int(out.shape[1]),
        }
        return out

    @property
    def last_diagnostics(self) -> dict[str, Any]:
        return dict(self._last_diagnostics)

    @property
    def frame_seconds(self) -> float | None:
        return self._frame_seconds

    @property
    def blank_id(self) -> int | None:
        return self._blank.blank_id if self._blank else None


def _describe(wn) -> dict[str, Any]:
    return {"index": wn.original_index, "text": wn.original_text,
            "alignment_text": wn.alignment_text, "reason": wn.reason}


def _find_problems(words: list[WordSpan], audio_duration: float) -> list[str]:
    """Check the finished word times. Fallback words are already reported separately."""
    problems: list[str] = []
    for w in words:
        if w.status == "fallback":
            continue
        if w.status != "ok":
            problems.append(w.status)
            continue
        if w.end <= w.start:
            problems.append("zero_duration")
        if w.start < 0 or w.end > audio_duration + 1e-6:
            problems.append("out_of_range")
    if any(a.end > b.start + 1e-9 for a, b in zip(words, words[1:])):
        problems.append("non_monotonic")
    return problems


def _mean_score(frame_scores) -> float | None:
    try:
        return float(frame_scores.mean().item()) if torch.is_tensor(frame_scores) else None
    except Exception:
        return None


def _min_token_score(spans) -> float | None:
    try:
        return float(min(getattr(sp, "score", 0.0) for sp in spans))
    except Exception:
        return None
