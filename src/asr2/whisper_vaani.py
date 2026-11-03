from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import soundfile as sf
import torch
import torchaudio

from src.asr.base import ASRModel
from src.asr2.normalizer import normalize_indic_verbatim
from src.schema import Transcript

log = logging.getLogger(__name__)

TARGET_SR = 16_000
CHUNK_HARD_MAX = 30.0  # Whisper receptive field limit in seconds


class WhisperVaaniASR(ASRModel):
    """ASR Adapter for ARTPARK-IISc/whisper-large-v3-vaani-hindi.
    
    Attributes tuned strictly for Indic Level 1 verbatim:
    - Language: Hindi (Devanagari script only)
    - Task: Transcribe
    - Temperature: 0.0 (deterministic, greedy search, not creative mode)
    - Repetitions: Allowed (no penalty, natural repetition preserved)
    - Fillers: Preserved (hesitation tokens not suppressed)
    - Numbers: Converted to Devanagari script numerals (०-९)
    - Verbatim: Preserves natural spoken colloquial particles and false starts
    """

    def __init__(
        self,
        model_id: str = "models/whisper-large-v3-vaani-hindi",
        lang: str = "hi",
        temperature: float = 0.0,
    ) -> None:
        self._model_id = model_id
        self._lang = lang
        self._temperature = temperature
        self._model: object | None = None
        self._processor: object | None = None
        self._device: str = "cpu"

    def load(self, device: str) -> None:
        self._device = device
        local_candidate = Path(self._model_id)
        if local_candidate.is_dir():
            model_dir = str(local_candidate.resolve())
        elif Path("models/whisper-large-v3-vaani-hindi").is_dir():
            model_dir = str(Path("models/whisper-large-v3-vaani-hindi").resolve())
        else:
            model_dir = "ARTPARK-IISc/whisper-large-v3-vaani-hindi"

        log.info("Loading Whisper Vaani Large v3 from %s onto %s...", model_dir, device)
        from transformers import (
            AutoProcessor,
            WhisperForConditionalGeneration,
        )

        self._processor = AutoProcessor.from_pretrained(model_dir)

        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self._model = WhisperForConditionalGeneration.from_pretrained(
            model_dir,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device).eval()

        log.info("Whisper Vaani Large v3 loaded successfully.")

    def transcribe(self, wav_path: Path) -> Transcript:
        if self._model is None or self._processor is None:
            raise RuntimeError("Model not loaded — call load() first")

        info = sf.info(str(wav_path))
        duration = info.duration

        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        wav = torch.as_tensor(data).mean(dim=1)
        if sr != TARGET_SR:
            wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, TARGET_SR).squeeze(0)

        if duration <= CHUNK_HARD_MAX:
            text = self._decode_tensor(wav)
        else:
            # Chunking for audio exceeding 30s
            text = self._transcribe_long_form(wav, TARGET_SR)

        # Normalize numerals to Devanagari and enforce Indic Level 1 verbatim
        verbatim_text = normalize_indic_verbatim(text)
        return Transcript(text=verbatim_text)

    def _decode_tensor(self, wav_tensor: torch.Tensor) -> str:
        """Decode a single audio segment (<= 30s) with verbatim attributes."""
        inputs = self._processor(
            wav_tensor.numpy(),
            sampling_rate=TARGET_SR,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(self._device)
        if self._device.startswith("cuda"):
            input_features = input_features.half()

        # Prompt with Devanagari numerals and fillers to guide verbatim generation
        prompt_tensor = None
        try:
            raw_prompt = self._processor.get_prompt_ids("हाँ, अह, उम, मतलब, जैसे १, २, ३...")
            if raw_prompt is not None:
                prompt_tensor = torch.as_tensor(raw_prompt, device=self._device)
        except Exception:
            pass

        with torch.inference_mode():
            gen_kwargs = {
                "language": "hindi",
                "task": "transcribe",
                "forced_decoder_ids": None,
                "temperature": self._temperature,
                "do_sample": False,
                "repetition_penalty": 1.0,         # Allow repetition
                "no_repeat_ngram_size": None,       # Allow repetition
                "suppress_tokens": [],              # Preserve fillers
                "return_timestamps": False,
            }
            if prompt_tensor is not None:
                gen_kwargs["prompt_ids"] = prompt_tensor

            predicted_ids = self._model.generate(input_features, **gen_kwargs)
            transcription = self._processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

        return transcription.strip()

    def _transcribe_long_form(self, wav: torch.Tensor, sr: int) -> str:
        """Sequential chunking for audio clips longer than 30 seconds."""
        chunk_size = int(CHUNK_HARD_MAX * sr)
        step_size = chunk_size
        chunks_text = []

        total_samples = wav.shape[0]
        start = 0
        while start < total_samples:
            end = min(start + step_size, total_samples)
            segment = wav[start:end]
            if segment.numel() > 1600:
                seg_text = self._decode_tensor(segment)
                if seg_text.strip():
                    chunks_text.append(seg_text.strip())
            start += step_size

        return " ".join(chunks_text)
