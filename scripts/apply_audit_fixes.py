"""Apply all audit improvements identified by Audio/ASR, NLP/T2T, and Systems auditors."""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def patch_indic_transcribe():
    path = REPO_ROOT / "src/asr/indic_transcribe.py"
    text = path.read_text(encoding="utf-8")

    # Add import
    if "is_silence_or_empty" not in text:
        text = text.replace(
            "from src.asr.base import ASRModel\nfrom src.schema import Transcript",
            "from src.asr.base import ASRModel\nfrom src.preprocessing import is_silence_or_empty, load_audio\nfrom src.schema import Transcript"
        )

    # Add silence gate in transcribe()
    old_block = """        with torch.inference_mode():
            if duration <= CHUNK_HARD_MAX:"""

    new_block = """        audio_tensor = load_audio(wav_path, 16000)
        if is_silence_or_empty(audio_tensor, sr=16000):
            log.info("Audio in %s is digital silence or below energy threshold; returning empty transcript", wav_path.name)
            return Transcript(text="")

        with torch.inference_mode():
            if duration <= CHUNK_HARD_MAX:"""

    if "is_silence_or_empty(audio_tensor" not in text:
        assert old_block in text, "Could not find target in indic_transcribe.py"
        text = text.replace(old_block, new_block, 1)

    path.write_text(text, encoding="utf-8")
    print("Patched src/asr/indic_transcribe.py")


def patch_whisper_vaani():
    path = REPO_ROOT / "src/asr2/whisper_vaani.py"
    text = path.read_text(encoding="utf-8")

    # Add imports
    if "is_silence_or_empty" not in text:
        text = text.replace(
            "from src.asr2.normalizer import normalize_indic_verbatim\nfrom src.schema import Transcript",
            "from src.asr.indic_transcribe import split_on_silence\nfrom src.asr2.normalizer import normalize_indic_verbatim\nfrom src.preprocessing import is_silence_or_empty, load_audio\nfrom src.schema import Transcript"
        )

    # Path resolution to project root
    old_load = """        local_candidate = Path(self._model_id)
        if local_candidate.is_dir():
            model_dir = str(local_candidate.resolve())
        elif Path("models/whisper-large-v3-vaani-hindi").is_dir():
            model_dir = str(Path("models/whisper-large-v3-vaani-hindi").resolve())
        else:
            model_dir = "ARTPARK-IISc/whisper-large-v3-vaani-hindi\""""

    new_load = """        repo_root = Path(__file__).resolve().parent.parent.parent
        local_candidate = Path(self._model_id)
        if local_candidate.is_dir():
            model_dir = str(local_candidate.resolve())
        elif (repo_root / self._model_id).is_dir():
            model_dir = str((repo_root / self._model_id).resolve())
        elif (repo_root / "models/whisper-large-v3-vaani-hindi").is_dir():
            model_dir = str((repo_root / "models/whisper-large-v3-vaani-hindi").resolve())
        else:
            model_dir = "ARTPARK-IISc/whisper-large-v3-vaani-hindi\""""

    if "repo_root = Path(__file__)" not in text:
        text = text.replace(old_load, new_load, 1)

    # Silence check in transcribe()
    old_transcribe = """        if duration <= CHUNK_HARD_MAX:
            text = self._decode_tensor(wav)"""

    new_transcribe = """        if is_silence_or_empty(wav, sr=TARGET_SR):
            log.info("Audio in %s is digital silence or below energy threshold; returning empty transcript", wav_path.name)
            return Transcript(text="")

        if duration <= CHUNK_HARD_MAX:
            text = self._decode_tensor(wav)"""

    if "is_silence_or_empty(wav, sr=TARGET_SR)" not in text:
        text = text.replace(old_transcribe, new_transcribe, 1)

    # Remove prompt injection in _decode_tensor
    old_decode = """        # Prompt with Devanagari numerals and fillers to guide verbatim generation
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

            predicted_ids = self._model.generate(input_features, **gen_kwargs)"""

    new_decode = """        with torch.inference_mode():
            gen_kwargs = {
                "language": "hindi",
                "task": "transcribe",
                "temperature": self._temperature,
                "do_sample": False,
                "return_timestamps": False,
            }
            predicted_ids = self._model.generate(input_features, **gen_kwargs)"""

    if "prompt_tensor = None" in text:
        text = text.replace(old_decode, new_decode, 1)

    # Replace blind chunking with split_on_silence
    old_chunk = """    def _transcribe_long_form(self, wav: torch.Tensor, sr: int) -> str:
        \"\"\"Sequential chunking for audio clips longer than 30 seconds.\"\"\"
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

        return " ".join(chunks_text)"""

    new_chunk = """    def _transcribe_long_form(self, wav: torch.Tensor, sr: int) -> str:
        \"\"\"Pause-aware chunking for audio clips longer than 30 seconds.\"\"\"
        chunks = split_on_silence(wav, sr=sr, target=25.0, hard_max=CHUNK_HARD_MAX)
        chunks_text: list[str] = []
        for start_sample, end_sample in chunks:
            segment = wav[start_sample:end_sample]
            if segment.numel() > 1600:
                seg_text = self._decode_tensor(segment)
                if seg_text.strip():
                    chunks_text.append(seg_text.strip())
        return " ".join(chunks_text)"""

    if "Pause-aware chunking" not in text:
        text = text.replace(old_chunk, new_chunk, 1)

    path.write_text(text, encoding="utf-8")
    print("Patched src/asr2/whisper_vaani.py")


def patch_vakyansh():
    path = REPO_ROOT / "src/aligner/vakyansh.py"
    text = path.read_text(encoding="utf-8")

    # Anchor model path to root
    old_load = """        local_candidate = Path(self._model_id)
        if local_candidate.is_dir():
            model_path = str(local_candidate.resolve())
        elif Path("models/vakyansh-wav2vec2-hindi-him-4200").is_dir():
            model_path = str(Path("models/vakyansh-wav2vec2-hindi-him-4200").resolve())
        else:
            model_path = self._model_id"""

    new_load = """        repo_root = Path(__file__).resolve().parent.parent.parent
        local_candidate = Path(self._model_id)
        if local_candidate.is_dir():
            model_path = str(local_candidate.resolve())
        elif (repo_root / self._model_id).is_dir():
            model_path = str((repo_root / self._model_id).resolve())
        elif (repo_root / "models/vakyansh-wav2vec2-hindi-him-4200").is_dir():
            model_path = str((repo_root / "models/vakyansh-wav2vec2-hindi-him-4200").resolve())
        else:
            model_path = self._model_id"""

    if "repo_root = Path(__file__)" not in text:
        text = text.replace(old_load, new_load, 1)

    # Word count reconciliation
    old_align = """            words = self._align_words(
                emission, words_text, inv_vocab, blank_id, ratio,
            )
            if not words and words_text:
                log.warning("Forced alignment returned empty words list; falling back to uniform timeline")
                words = self._fallback_align(words_text, audio_duration)"""

    new_align = """            words = self._align_words(
                emission, words_text, inv_vocab, blank_id, ratio,
            )
            if (not words or len(words) != len(words_text)) and words_text:
                log.warning("Forced alignment word count (%d) mismatch text words (%d); falling back to uniform timeline", len(words), len(words_text))
                words = self._fallback_align(words_text, audio_duration)"""

    if "len(words) != len(words_text)" not in text:
        text = text.replace(old_align, new_align, 1)

    path.write_text(text, encoding="utf-8")
    print("Patched src/aligner/vakyansh.py")


def patch_pipeline():
    path = REPO_ROOT / "src/pipeline.py"
    text = path.read_text(encoding="utf-8")

    # Update line 218: source_text = s.hi_punctuated or s.hi_text
    old_enr = """                    for s in existing_result.sentences:
                        source_text = s.hi_text
                        t2t_res = t2t_model.translate(source_text)"""

    new_enr = """                    for s in existing_result.sentences:
                        source_text = s.hi_punctuated or s.hi_text
                        t2t_res = t2t_model.translate(source_text)"""

    if old_enr in text:
        text = text.replace(old_enr, new_enr, 1)

    # Update line 250: text_to_translate = punctuated_text or transcript.text
    old_fresh = """            if t2t_model is not None:
                log.info("Translating transcript with T2T pipeline...")
                text_to_translate = transcript.text
                t2t_res = t2t_model.translate(text_to_translate)"""

    new_fresh = """            if t2t_model is not None:
                log.info("Translating transcript with T2T pipeline...")
                text_to_translate = punctuated_text or transcript.text
                t2t_res = t2t_model.translate(text_to_translate)"""

    if old_fresh in text:
        text = text.replace(old_fresh, new_fresh, 1)

    path.write_text(text, encoding="utf-8")
    print("Patched src/pipeline.py")


def patch_indictrans():
    path = REPO_ROOT / "src/t2t/translation/indictrans.py"
    text = path.read_text(encoding="utf-8")

    old_split = """def split_sentences(text: str) -> list[str]:
    \"\"\"Split after '।', '|', '?', '!' and keep the delimiter attached to its sentence.\"\"\"
    parts = re.split(r"(?<=[।|?!])\s*", text.strip())
    return [p.strip() for p in parts if p.strip()]"""

    new_split = """def split_sentences(text: str) -> list[str]:
    \"\"\"Split after sentence terminators (।, ॥, |, ?, !) while preserving repeated runs and abbreviations.\"\"\"
    text = text.strip()
    if not text:
        return []
    parts = re.split(r'([।॥|?!]+(?:\\s+|$))', text)
    sentences = []
    current = ''
    for p in parts:
        if not p:
            continue
        if re.fullmatch(r'[।॥|?!]+(?:\\s+|$)', p):
            current += p.strip()
            if current.strip() and not all(c in '।॥|?! ' for c in current):
                sentences.append(current.strip())
            current = ''
        else:
            current += p
    if current.strip() and not all(c in '।॥|?! ' for c in current):
        sentences.append(current.strip())
    return [s for s in sentences if s] if sentences else [text]"""

    if "sentence terminators (।, ॥, |, ?, !)" not in text:
        text = text.replace(old_split, new_split, 1)

    path.write_text(text, encoding="utf-8")
    print("Patched src/t2t/translation/indictrans.py")


def patch_llm_generator():
    path = REPO_ROOT / "src/t2t/llm/generator.py"
    text = path.read_text(encoding="utf-8")

    old_cand = """            seen: set[str] = set()
            out: list[str] = []
            for c in cands:
                if isinstance(c, str) and c.strip() and c.strip() not in seen:
                    seen.add(c.strip())
                    out.append(c.strip())"""

    new_cand = """            seen: set[str] = set()
            out: list[str] = []
            for c in cands:
                cand_str = c.strip() if isinstance(c, str) else ""
                if cand_str and cand_str not in seen and passes_basic_checks(hi_txt, cand_str, en_txt):
                    seen.add(cand_str)
                    out.append(cand_str)"""

    if "passes_basic_checks(hi_txt, cand_str, en_txt)" not in text:
        text = text.replace(old_cand, new_cand, 1)

    path.write_text(text, encoding="utf-8")
    print("Patched src/t2t/llm/generator.py")


def main():
    patch_indic_transcribe()
    patch_whisper_vaani()
    patch_vakyansh()
    patch_pipeline()
    patch_indictrans()
    patch_llm_generator()
    print("All audit patches applied successfully!")


if __name__ == "__main__":
    main()
