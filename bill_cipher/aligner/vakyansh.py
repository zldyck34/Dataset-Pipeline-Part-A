from __future__ import annotations

from pathlib import Path

import torch
import torchaudio.functional as F
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor  # type: ignore[import-untyped]

from bill_cipher.aligner.base import AlignerModel
from bill_cipher.preprocessing import load_audio
from bill_cipher.schema import Alignment, SentenceSpan, Transcript, WordSpan

_ALIGNER_SR = 16_000


class VakyanshAligner(AlignerModel):
    """CTC forced alignment using the Vakyansh Hindi Wav2Vec2 model
    and torchaudio.functional.forced_align."""

    def __init__(
        self,
        model_id: str = "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
    ) -> None:
        self._model_id = model_id
        self._processor: Wav2Vec2Processor | None = None
        self._model: Wav2Vec2ForCTC | None = None
        self._device = "cpu"

    def load(self, device: str) -> None:
        self._device = device
        self._processor = Wav2Vec2Processor.from_pretrained(self._model_id)
        self._model = Wav2Vec2ForCTC.from_pretrained(self._model_id).to(device)
        self._model.eval()

    def align(self, wav_path: Path, transcript: Transcript) -> Alignment:
        if self._model is None or self._processor is None:
            raise RuntimeError("Model not loaded — call load() first")

        audio = load_audio(wav_path, _ALIGNER_SR)
        emission = self._get_emission(audio)
        audio_duration = audio.shape[0] / _ALIGNER_SR
        ratio = audio_duration / emission.shape[1]

        vocab = self._processor.tokenizer.get_vocab()
        inv_vocab = {v: k for k, v in vocab.items()}
        blank_id = self._processor.tokenizer.pad_token_id

        # Word-level alignment: tokenize each word, align, merge
        words_text = transcript.text.split()
        words = self._align_words(
            emission, words_text, vocab, inv_vocab, blank_id, ratio,
        )

        # Build sentence spans from word spans
        sentences = self._build_sentence_spans(transcript, words)

        return Alignment(sentences=sentences, words=words)

    def _get_emission(self, audio: torch.Tensor) -> torch.Tensor:
        """Return log-softmax emission of shape (1, T, C)."""
        assert self._processor is not None and self._model is not None
        inputs = self._processor(
            audio.numpy(), sampling_rate=_ALIGNER_SR, return_tensors="pt",
        )
        input_values = inputs.input_values.to(self._device)
        with torch.inference_mode():
            logits = self._model(input_values).logits
        return torch.nn.functional.log_softmax(logits, dim=-1)

    def _align_words(
        self,
        emission: torch.Tensor,
        words: list[str],
        vocab: dict[str, int],
        inv_vocab: dict[int, str],
        blank_id: int,
        ratio: float,
    ) -> list[WordSpan]:
        """Align each word individually against the full emission."""
        assert self._processor is not None

        # Build a single target sequence: all words joined by word-separator
        separator = "|"

        # Tokenize the full text as a single target
        full_text = " ".join(words)
        token_ids = self._tokenize_text(full_text, vocab)
        if not token_ids:
            return []

        targets = torch.tensor([token_ids], dtype=torch.int32, device=self._device)
        input_lengths = torch.tensor([emission.shape[1]], dtype=torch.int32, device=self._device)
        target_lengths = torch.tensor([len(token_ids)], dtype=torch.int32, device=self._device)

        aligned_tokens, scores = F.forced_align(
            emission, targets,
            input_lengths=input_lengths,
            target_lengths=target_lengths,
            blank=blank_id,
        )

        token_spans = F.merge_tokens(aligned_tokens[0], scores[0], blank=blank_id)

        # Group token spans into words using the separator token
        result: list[WordSpan] = []
        word_idx = 0
        current_chars: list[str] = []
        start_frame: int | None = None
        end_frame: int = 0

        for span in token_spans:
            char = inv_vocab.get(span.token, "")
            if char == separator:
                if current_chars and start_frame is not None:
                    target_w = words[word_idx] if word_idx < len(words) else "".join(current_chars)
                    result.append(WordSpan(
                        word=target_w,
                        start=round(start_frame * ratio, 2),
                        end=round(end_frame * ratio, 2),
                    ))
                    word_idx += 1
                    current_chars = []
                    start_frame = None
            else:
                if start_frame is None:
                    start_frame = span.start
                end_frame = span.end
                current_chars.append(char)

        if current_chars and start_frame is not None:
            target_w = words[word_idx] if word_idx < len(words) else "".join(current_chars)
            result.append(WordSpan(
                word=target_w,
                start=round(start_frame * ratio, 2),
                end=round(end_frame * ratio, 2),
            ))

        return result

    def _tokenize_text(self, text: str, vocab: dict[str, int]) -> list[int]:
        """Convert text to token IDs using the processor's vocab, character by character."""
        assert self._processor is not None
        ids = self._processor.tokenizer(text, add_special_tokens=False)["input_ids"]
        return [int(i) for i in ids]

    @staticmethod
    def _build_sentence_spans(
        transcript: Transcript, words: list[WordSpan],
    ) -> list[SentenceSpan]:
        """Map sentence boundaries onto aligned word spans."""
        if not words:
            return [SentenceSpan(text=s.text) for s in transcript.sentences]

        result: list[SentenceSpan] = []
        word_idx = 0
        for sentence in transcript.sentences:
            sent_words = sentence.text.split()
            n = len(sent_words)
            if word_idx + n <= len(words):
                start = words[word_idx].start
                end = words[word_idx + n - 1].end
            else:
                start = words[word_idx].start if word_idx < len(words) else 0.0
                end = words[-1].end if words else 0.0
            result.append(SentenceSpan(text=sentence.text, start=start, end=end))
            word_idx += n

        return result
