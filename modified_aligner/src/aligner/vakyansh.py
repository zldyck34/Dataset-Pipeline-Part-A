"""Corrected Vakyansh CTC forced aligner."""

from __future__ import annotations

import logging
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


class VakyanshAligner(AlignerModel):
    def __init__(
        self,
        model_id: str = "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
        blank_id: int | None = None,
        refinement: str = "acoustic",
        device: str = "cpu",
        cache_dir: str | None = None,
    ) -> None:
        self._model_id = model_id
        self._configured_blank = blank_id
        self._refinement = refinement
        self._device = device
        self._cache_dir = cache_dir
        self._processor = None
        self._model = None
        self._blank: BlankCalibration | None = None
        self._frame_seconds: float | None = None
        self._frame_offset: float = 12.5 / 1000.0
        self._separator_id: int | None = None
        self._last_diagnostics: dict[str, Any] = {}

    # ------------------------------------------------------------------ loading
    def load(self, device: str) -> None:
        self._device = device
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        local_candidate = Path(self._model_id)
        if local_candidate.is_dir():
            model_path = str(local_candidate.resolve())
            local_only = True
        else:
            slug = _MODEL_SLUGS.get(self._model_id)
            cand = Path("models") / slug if slug else None
            if cand is not None and cand.is_dir():
                model_path = str(cand.resolve())
                local_only = True
            else:
                model_path = self._model_id
                local_only = False

        self._processor = Wav2Vec2Processor.from_pretrained(model_path, local_files_only=local_only)
        self._model = Wav2Vec2ForCTC.from_pretrained(model_path, local_files_only=local_only).to(device)
        self._model.eval()

        self._set_frame_geometry(self._model.config)

        tok = self._processor.tokenizer
        sep = getattr(tok, "word_delimiter_token", None) or "|"
        self._separator_id = tok.convert_tokens_to_ids(sep)
        if self._separator_id is None or self._separator_id == tok.unk_token_id:
            raise RuntimeError(f"cannot identify word delimiter token {sep!r}")

        # Calibrate blank using synthetic silence (deterministic, no audio needed).
        configured = self._configured_blank
        if configured is None and self._model_id in VERIFIED_BLANKS:
            configured = VERIFIED_BLANKS[self._model_id]
        self._blank = calibrate_blank(
            self._model, self._processor, device,
            configured_blank=configured, model_id=self._model_id,
        )
        log.info("VakyanshAligner loaded: blank=%d margin=%.3f frame_seconds=%.4f",
                 self._blank.blank_id, self._blank.margin, self._frame_seconds)

    def attach(self, model, processor, device: str | None = None) -> None:
        """Attach already-loaded components (used by batched runners)."""
        self._model = model
        self._processor = processor
        if device is not None:
            self._device = device
        self._set_frame_geometry(self._model.config)
        tok = self._processor.tokenizer
        sep = getattr(tok, "word_delimiter_token", None) or "|"
        self._separator_id = tok.convert_tokens_to_ids(sep)
        configured = self._configured_blank
        if configured is None and self._model_id in VERIFIED_BLANKS:
            configured = VERIFIED_BLANKS[self._model_id]
        self._blank = calibrate_blank(self._model, self._processor, self._device,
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

    # ------------------------------------------------------------------ align
    def align(self, wav_path: Path, transcript: Transcript) -> Alignment:
        if self._model is None or self._processor is None:
            raise RuntimeError("Model not loaded — call load() first")
        try:
            audio = load_audio(wav_path, _ALIGNER_SR)
        except AudioLoadError as exc:
            return Alignment(start=0.0, end=0.0, words=[], status="failed",
                             reason=f"audio_load_error:{exc}", diagnostics={"error": str(exc)})
        emission = self._get_emission(audio)
        return self.align_emission(emission, transcript, audio=audio,
                                  audio_duration=audio.shape[0] / _ALIGNER_SR)

    def align_emission(self, emission, transcript: Transcript, audio=None,
                      audio_duration: float | None = None) -> Alignment:
        if self._model is None or self._processor is None or self._blank is None:
            raise RuntimeError("Model not loaded — call load() first")
        if audio_duration is None and audio is not None:
            audio_duration = (audio.numel() if torch.is_tensor(audio) else len(audio)) / _ALIGNER_SR
        if audio_duration is None:
            audio_duration = emission.shape[1] * (self._frame_seconds or (320 / _ALIGNER_SR))

        tokenizer = self._processor.tokenizer
        unk_id = tokenizer.unk_token_id
        words_text = transcript.text.split()
        self._last_diagnostics = {
            "model_id": self._model_id,
            "blank_id": self._blank.blank_id,
            "audio_duration": round(float(audio_duration), 3),
            "emission_frames": int(emission.shape[1]),
            "frame_seconds": self._frame_seconds,
            "frame_offset_seconds": round(self._frame_offset, 6),
            "refinement": self._refinement,
            "original_word_count": len(words_text),
            "oov_word_count": 0,
            "oov_char_count": 0,
            "fallback_word_count": 0,
            "aligned_word_count": 0,
            "status": "pending",
        }

        if not words_text:
            self._last_diagnostics["status"] = "failed"
            self._last_diagnostics["reason"] = "empty_transcript"
            return Alignment(start=0.0, end=round(float(audio_duration), 3), words=[],
                             status="failed", reason="empty_transcript",
                             diagnostics=dict(self._last_diagnostics))

        # Normalize. Unsupported words are kept as fallback slots instead of
        # failing the whole clip.
        normalized, global_oov = normalize_transcript(words_text, tokenizer, unk_id, self._separator_id)
        supported = [(i, wn) for i, wn in enumerate(normalized) if wn.supported]
        unsupported = [i for i, wn in enumerate(normalized) if not wn.supported]
        self._last_diagnostics["oov_word_count"] = len(unsupported)
        self._last_diagnostics["oov_char_count"] = len(global_oov)
        dropped_counts: dict[str, int] = {}
        for wn in normalized:
            for ch in wn.dropped_chars:
                dropped_counts[ch] = dropped_counts.get(ch, 0) + 1
        dropped_total = sum(dropped_counts.values())
        self._last_diagnostics["dropped_char_count"] = dropped_total
        self._last_diagnostics["dropped_chars"] = dict(
            sorted(dropped_counts.items(), key=lambda kv: -kv[1])[:20]
        )

        if not supported:
            self._last_diagnostics["status"] = "failed"
            self._last_diagnostics["reason"] = "no_supported_words"
            self._last_diagnostics["failed_words"] = unsupported
            return Alignment(
                start=0.0, end=round(float(audio_duration), 3), words=[],
                status="failed", reason="no_supported_words",
                failed_words=unsupported,
                diagnostics=dict(self._last_diagnostics,
                                 oov_chars=global_oov,
                                 normalized=[{"index": wn.original_index, "text": wn.original_text,
                                              "alignment_text": wn.alignment_text, "reason": wn.reason}
                                             for wn in normalized]),
            )

        # Build CTC target over supported words only, with exact index slices.
        target_ids: list[int] = []
        slices: list[tuple[int, int]] = []
        for k, (_, wn) in enumerate(supported):
            if k > 0:
                target_ids.append(self._separator_id)
            s = len(target_ids)
            target_ids.extend(wn.token_ids)
            slices.append((s, len(target_ids)))

        if not target_ids:
            self._last_diagnostics["status"] = "failed"
            self._last_diagnostics["reason"] = "no_tokens"
            return Alignment(start=0.0, end=round(float(audio_duration), 3), words=[],
                             status="failed", reason="no_tokens",
                             diagnostics=dict(self._last_diagnostics))

        # Forced alignment.
        em = emission[0] if emission.dim() == 3 else emission
        try:
            aligned_ids, frame_scores, spans = ctc_forced_align(
                em, target_ids, blank=self._blank.blank_id, device=self._device,
            )
        except Exception as exc:
            log.warning("forced alignment failed: %s", exc)
            self._last_diagnostics["status"] = "failed"
            self._last_diagnostics["reason"] = f"forced_align_error:{exc}"
            return Alignment(start=0.0, end=round(float(audio_duration), 3), words=[],
                             status="failed", reason=f"forced_align_error:{exc}",
                             diagnostics=dict(self._last_diagnostics))

        if len(spans) != len(target_ids):
            self._last_diagnostics["status"] = "failed"
            self._last_diagnostics["reason"] = "span_count_mismatch"
            self._last_diagnostics["diagnostics_extra"] = {
                "n_spans": len(spans), "n_targets": len(target_ids),
            }
            return Alignment(start=0.0, end=round(float(audio_duration), 3), words=[],
                             status="failed", reason="span_count_mismatch",
                             diagnostics=dict(self._last_diagnostics))

        try:
            mean_score = float(frame_scores.mean().item()) if torch.is_tensor(frame_scores) else None
        except Exception:
            mean_score = None
        try:
            min_token_score = float(min(getattr(sp, "score", 0.0) for sp in spans))
        except Exception:
            min_token_score = None

        frame_seconds = self._frame_seconds or (320 / _ALIGNER_SR)
        vad_stats: dict[str, Any] = {}
        core_words = build_words_from_spans(
            spans,
            [wn.original_text for _, wn in supported],
            slices,
            frame_seconds,
            wav=audio,
            refinement=self._refinement,
            diagnostics={"separator_id": self._separator_id},
            time_offset=self._frame_offset,
            stats=vad_stats,
        )

        words_by_index: list[WordSpan | None] = [None] * len(normalized)
        for (idx, _wn), w in zip(supported, core_words):
            w.index = idx
            words_by_index[idx] = w
        self._interpolate_fallbacks(normalized, words_by_index, float(audio_duration))
        words_out = [w for w in words_by_index if w is not None]
        self._clamp_monotonic(words_out, float(audio_duration))

        # Validate.
        valid = True
        reasons: list[str] = []
        for w in words_out:
            if w.status == "fallback":
                continue  # explicit, logged fallback; clip is still partial
            if w.status != "ok":
                valid = False
                reasons.append(w.status)
                continue
            if w.end <= w.start:
                valid = False
                reasons.append("zero_duration")
            if w.start < 0 or w.end > audio_duration + 1e-6:
                valid = False
                reasons.append("out_of_range")
        for i in range(len(words_out) - 1):
            if words_out[i].end > words_out[i + 1].start + 1e-9:
                valid = False
                reasons.append("non_monotonic")
                break

        fallback_words = [i for i, wn in enumerate(normalized) if not wn.supported]
        if fallback_words:
            reasons.append("partial_oov")
        status = "ok" if valid and not fallback_words else "partial"
        reason = None if not reasons else ",".join(sorted(set(reasons)))

        start = words_out[0].start if words_out else 0.0
        end = words_out[-1].end if words_out else round(float(audio_duration), 3)

        method = "ctc"
        if self._refinement == "acoustic":
            method = "ctc+vad"
        elif self._refinement != "none":
            method = "ctc+refinement"

        self._last_diagnostics.update({
            "status": status,
            "aligned_word_count": len(supported),
            "fallback_word_count": len(fallback_words),
            "fallback_rate": round(len(fallback_words) / max(1, len(normalized)), 4),
            "score": mean_score,
            "min_token_score": min_token_score,
            "reason": reason,
            "failed_words": fallback_words,
            "vad_start_applied": vad_stats.get("vad_start_applied", 0),
            "vad_end_applied": vad_stats.get("vad_end_applied", 0),
        })
        self._last_diagnostics["diagnostics"] = {
            "token_count": len(target_ids),
            "span_count": len(spans),
            "oov_chars": global_oov,
            "oov_words": [
                {"index": wn.original_index, "text": wn.original_text,
                 "alignment_text": wn.alignment_text, "reason": wn.reason,
                 "oov_chars": wn.oov_chars}
                for wn in normalized if not wn.supported
            ],
        }

        return Alignment(
            start=round(float(start), 3),
            end=round(float(end), 3),
            words=words_out,
            status=status,
            method=method,
            score=mean_score,
            failed_words=fallback_words,
            reason=reason,
            diagnostics=dict(self._last_diagnostics),
        )

    @staticmethod
    def _clamp_monotonic(words: list[WordSpan], audio_duration: float) -> None:
        """Final guard: no negative, zero or overlapping spans after rounding."""
        prev_end = 0.0
        for i, w in enumerate(words):
            w.start = max(0.0, min(float(w.start), audio_duration))
            w.end = min(float(w.end), audio_duration)
            if w.start < prev_end:
                w.start = prev_end
            if w.end <= w.start:
                w.end = min(audio_duration, w.start + 0.001)
            if w.end <= w.start:  # clip ends at duration
                w.start = max(0.0, w.end - 0.001)
            prev_end = w.end

    def _interpolate_fallbacks(self, normalized, words_by_index, audio_duration: float) -> None:
        """Fill unsupported-word slots with proportional, explicitly flagged spans.

        The times are interpolation, not acoustic alignment: every such word has
        ``status="fallback"`` and the reason/characters in ``diagnostics``.
        """
        n = len(normalized)
        i = 0
        while i < n:
            if words_by_index[i] is not None:
                i += 1
                continue
            j = i
            while j < n and words_by_index[j] is None:
                j += 1
            left = words_by_index[i - 1].end if i > 0 else 0.0
            right = words_by_index[j].start if j < n else float(audio_duration)
            count = j - i
            min_step = 0.002
            if right <= left:
                right = min(float(audio_duration), left + count * min_step)
            span = max(0.0, right - left)
            if span < count * min_step:
                span = min(float(audio_duration) - left, count * min_step)
                span = max(span, count * 0.0005)
                weights = [1.0] * count
            else:
                weights = [max(1, len(normalized[k].original_text)) for k in range(i, j)]
            wsum = sum(weights)
            t = left
            for pos, k in enumerate(range(i, j)):
                d = span * weights[pos] / wsum
                s = t
                e = right if pos == count - 1 else t + d
                if e <= s:
                    e = s + 0.0005
                e = min(e, max(float(audio_duration), s + 0.0005))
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
        inputs = self._processor(audio.numpy() if torch.is_tensor(audio) else audio,
                                 sampling_rate=_ALIGNER_SR, return_tensors="pt")
        input_values = inputs.input_values.to(self._device)
        with torch.inference_mode():
            logits = self._model(input_values).logits
        return torch.nn.functional.log_softmax(logits, dim=-1)

    @property
    def last_diagnostics(self) -> dict[str, Any]:
        return dict(self._last_diagnostics)

    @property
    def frame_seconds(self) -> float | None:
        return self._frame_seconds

    @property
    def blank_id(self) -> int | None:
        return self._blank.blank_id if self._blank else None
