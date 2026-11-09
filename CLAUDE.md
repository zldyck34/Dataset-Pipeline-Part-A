# Bill-Cipher: Indic Audio & Translation Pipeline

## Project Overview
High-throughput, industrial-scale speech-to-text, forced alignment, neural punctuation, and machine translation pipeline for Hindi and Indic languages.

## Development Environment
- Runtime: Python 3.12 managed via `uv`
- Working Directory: `C:\Users\naman\.gemini\antigravity\scratch\Bill-Cipher`
- Test Execution: `uv run python -m pytest` (All 78 tests must pass 100% green)

## Hardware & Scaling Constraints
- Primary Target: NVIDIA GeForce RTX 5060 Laptop (8GB VRAM) & Cloud GPUs (T4 16GB, L4 24GB).
- Strict VRAM Ceiling: Models must NEVER exceed 5.1 GB VRAM at any time.
- Staged Execution: To avoid CUDA OOM, use `--staged` mode.
  - Phase 1: Preprocessing + ASR + Forced Alignment (Peak: ~3.2 GB). Memory freed.
  - Phase 2: Cadence Neural Punctuation (Peak: ~0.7 GB). Memory freed.
  - Phase 3: IndicTrans2 Machine Translation (Peak: ~5.1 GB). Memory freed.

## Core Models & Stack
1. Preprocessing (`src/preprocessing.py`): 24kHz Mono 16-bit PCM WAV with anti-phase stereo downmix protection and -45 dBFS silence pre-filtering.
2. ASR (`src/asr/indic_transcribe.py`): `bodhan-ai/indic-transcribe-core` (Canary-CTC) with adaptive RMS boundary chunking (>30s).
3. Forced Aligner (`src/aligner/vakyansh.py`): CTC forced aligner with word count reconciliation fallback.
4. Neural Punctuation (`src/punctuation/cadence.py`): `ai4bharat/Cadence` (BFloat16 + SDPA attention, true tensor batching).
5. Machine Translation (`src/t2t/translation/indictrans.py`): `ai4bharat/indictrans2-indic-en-1B` (Positional embedding weights explicitly initialized for Transformers 5.x compatibility).

## Output JSON Schema Standard
Every audio clip produces `outputs/<stem>.json` with the following strict structure:
- Root fields: `audio`, `duration`, `sentences`, `hi_words`, `translation_method`.
- `sentences[].hi_text` holds the punctuated verbatim Hindi; one entry per clip, spanning its first to last word. There is no `hi_punctuated` field.
- Atomic writes: Temporary files with PID and nanosecond timestamps with exponential backoff retries for Windows file-lock safety.

## Common CLI Commands
- Run Pipeline (Standard): `uv run python -m src.cli data outputs --with-t2t`
- Run Pipeline (Staged, 8GB VRAM safe): `uv run python -m src.cli data outputs --with-t2t --staged`
- Fetch audio from HF (sources in `hf_sources.json`): `uv run python scripts/fetch_hf_audio.py [--limit N]`
- Export + upload dataset (manifest, audio, metrics) to the private HF repo: `uv run python -m scripts.push_to_hf`
- Run Unit Tests: `uv run python -m pytest`
- Launch Interactive Studio Server: `uv run python scripts/serve_studio.py`
