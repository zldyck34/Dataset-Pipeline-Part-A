# Bill Cipher 👁️

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests Passing](https://img.shields.io/badge/tests-76%20passed-brightgreen.svg)]()
[![Sarvam Part A Compliant](https://img.shields.io/badge/Sarvam%20Part%20A-100%25%20Verified-success.svg)]()

Production-grade Hindi audio data engine for the **Sarvam AI Inter-IIT Problem Statement (Real-time Hindi → English Speech-to-Speech Translation, Part A)**.

Converts arbitrary raw audio/video into **24 kHz 16-bit mono PCM WAV**, transcribes verbatim spoken Hindi via **IndicTranscribe Core**, computes monotonic token-level forced word alignments via **Vakyansh Wav2Vec2 CTC**, restores neural punctuation via **ai4bharat/Cadence**, and generates incremental monotonic English translations and stylistic candidates via **IndicTrans2**, strictly formatted to the **Section 5.2 JSONL manifest specification**.

---

## 1. Pipeline Architecture

```text
Raw Audio / Video (WAV, MP3, MP4, MPEG, FLAC, M4A, etc.)
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│  Stage 0: Ingestion & Acoustic Preprocessing           │
│  - Downmix to Mono 16-bit PCM at 24 kHz WAV            │
│  - Anti-phase stereo cancellation protection (r < -0.5)│
│  - Digital silence / noise-floor gating (-45 dBFS)     │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│  Stage 1: Hindi ASR (IndicTranscribe Core)             │
│  - Model: bodhan-ai/indic-transcribe-core              │
│  - Conformer-CTC acoustic decoding                     │
│  - RMS energy boundary chunking for audio > 30s        │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│  Stage 2: Forced Word Alignment (Vakyansh CTC)         │
│  - Model: Harveenchadha/vakyansh-wav2vec2-hindi-him    │
│  - CTC trellis dynamic programming on raw phonemes     │
│  - Monotonic, non-overlapping (<=50ms) word timestamps │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│  Stage 3: Neural Punctuation Restoration (Cadence)     │
│  - Model: ai4bharat/Cadence (SDPA FlashAttention)      │
│  - Restores purna viram (।), commas (,), and (?)       │
│  - Section 3 IndicVoices Level 1 verbatim compliance   │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
┌────────────────────────────────────────────────────────┐
│  Stage 4: Simultaneous Translation (IndicTrans2)       │
│  - Model: ai4bharat/indictrans2-indic-en-1B           │
│  - Monotonic clause ordering for streaming speech      │
│  - Preserves Indian units (lakh, crore) & generates    │
│    diverse stylistic alternatives in en_alt            │
└─────────────────────────┬──────────────────────────────┘
                          │
                          ▼
             Section 5.2 JSONL Manifest Record
```

---

## 2. Sarvam Part A Compliance Checklist

Every record and audio file produced by this repository is verified against §3 Part A and §5.2 using [`scripts/validate_part_a.py`](scripts/validate_part_a.py):

| Item | Requirement (§3 & §5.2) | Implementation in Bill Cipher | Status |
| :--- | :--- | :--- | :---: |
| **Audio Format** | Mono, 16-bit, 24 kHz WAV format; $\le 60\text{s}$; 1 speaker | `sr=24000, ch=1, subtype="PCM_16"`, anti-phase correlation check, $-45\text{ dBFS}$ silence gating | **PASS** |
| **Verbatim Transcript** | IndicVoices Level 1 ("as spoken"); numbers in words; English in Devanagari; ends in `।` / `?` / `!` | `bodhan-ai/indic-transcribe-core` + `src/normalizer.py` + `ai4bharat/Cadence` punctuation | **PASS** |
| **Word Alignment** | Ordered, non-negative, within clip duration, no overlap $>50\text{ ms}$ | `vakyansh-wav2vec2-hindi` CTC trellis dynamic programming with proportional fallback | **PASS** |
| **English Translation** | Monotonic sentence-level targets; retains speaker units (`lakh`, `crore`); alternative candidates | `ai4bharat/indictrans2-indic-en-1B` with monotonic source-order prompt and `en_alt` alternatives | **PASS** |
| **Schema Compliance** | Strict §5.2 JSONL manifest with all mandatory `source` fields non-empty | Validated Pydantic V2 schema (`id`, `audio`, `duration`, `speaker_id`, `source`, `sentences`, `hi_words`) | **PASS** |

---

## 3. Strict Section 5.2 Output Schema

Outputs strictly follow the official Sarvam manifest specification. `hi_text` holds the **verbatim punctuated transcript ending in sentence-final punctuation**, and non-standard fields (`hi_punctuated`, `hi_text_whisper`) are strictly excluded:

```json
{
  "id": "indicvoices_002",
  "audio": "audio/indicvoices_002.wav",
  "duration": 12.35,
  "speaker_id": "spk-indicvoices",
  "source": {
    "corpus": "indicvoices",
    "source_file": "indicvoices_002.wav",
    "start": 0.0,
    "end": 12.35,
    "synthetic": false,
    "model": null,
    "voice": null
  },
  "sentences": [
    {
      "hi_text": "पर अगर मैं वही बात, अगर मैं अपनी बात करूँ, तो मैं इतनी बात नहीं कर पाती। लोगों के बीच में मैं इतनी जल्दी खुल नहीं पाती, तो एक वो चीज़ है जो मेरी बहन में है और मुझ में नहीं है, दूसरी चीज़।",
      "hi_start": 0.0,
      "hi_end": 12.35,
      "en_text": "But if I were to do the same thing, if I talk about myself, then I cannot talk that much among people, I cannot open up that quickly, so that is one thing that is in my sister and not in me, another thing.",
      "en_alt": [
        "But if I do the same, if I speak for myself, then I am not able to speak so much among people, I am not able to open up so quickly, so one thing that is in my sister and not in me, a second thing.",
        "However, if I do the same thing, if I talk about myself, then I am not able to talk so much among people, I am not able to open up so quickly, so that is a thing present in my sister and absent in me, another thing."
      ]
    }
  ],
  "hi_words": [
    {"w": "पर", "start": 0.0, "end": 0.10},
    {"w": "अगर", "start": 0.16, "end": 0.32},
    {"w": "मैं", "start": 0.40, "end": 0.50}
  ],
  "translation_method": "nmt+llm"
}
```

---

## 4. Setup & Installation

We recommend using [uv](https://github.com/astral-sh/uv) for deterministic Python 3.12 virtual environment management:

```bash
# Clone the repository
git clone https://github.com/namang34/Bill-Cipher.git
cd Bill-Cipher

# Install environment and dependencies
uv sync
```

### System Requirements
- **OS:** Windows 10/11, Ubuntu 22.04+, or macOS.
- **Python:** `3.12`.
- **FFmpeg:** Required for demuxing video/audio containers (`.mp4`, `.m4a`, `.mpeg`, `.mkv`).
- **GPU:** NVIDIA GPU with CUDA support (fits in $\le 5.1\text{ GB}$ VRAM via `--staged` mode, safe for 8GB GPUs like RTX 5060 / 4060 / 3060).

---

## 5. Usage & CLI

### Batch Audio Processing
Run the complete pipeline across any directory of raw audio or video files:

```bash
# Standard Execution: Preprocess -> ASR -> Alignment -> Cadence -> IndicTrans2
uv run bill-cipher <input_dir> <output_dir> --with-t2t
```

### Staged Mode (Fit in $\le 5.1\text{ GB}$ VRAM)
For GPUs with 8 GB VRAM, execute with `--staged`. This executes Phase 1 (ASR + Aligner), frees memory, executes Phase 2 (Cadence), frees memory, and executes Phase 3 (IndicTrans2):

```bash
uv run bill-cipher data outputs --with-t2t --staged
```

### Multi-GPU Sharding (Scaling to 200 Hours)
Distribute processing across multiple GPUs or workers with deterministic modulo indexing:

```bash
CUDA_VISIBLE_DEVICES=0 uv run bill-cipher data outputs --staged --with-t2t --num-shards 2 --shard-id 0 &
CUDA_VISIBLE_DEVICES=1 uv run bill-cipher data outputs --staged --with-t2t --num-shards 2 --shard-id 1 &
```

---

## 6. Manifest Export & Part A Validation

### Exporting `manifest.jsonl`
Export the final Section 5.2 dataset package (creates `dataset/manifest.jsonl` and copies/links audio to `dataset/audio/<id>.wav`):

```bash
uv run python scripts/export_manifest.py --outputs outputs --dest dataset
```

### Auditing & Validation
Run the independent compliance auditor to verify 100% compliance against §3 Part A and §5.2 rules:

```bash
uv run python scripts/validate_part_a.py
```

Expected output:
```text
Validating 100 records in dataset\manifest.jsonl against Part A (§3 & §5.2)...

--- VALIDATION SUMMARY ---
Total Records: 100
Total Duration: 0.358 hours (1288.97 seconds)
RESULT: PASS - 100% COMPLIANT WITH ALL PART A & SECTION 5.2 RULES!
```

---

## 7. Interactive Audio Studio & Karaoke Player

Launch the zero-dependency interactive web player to inspect transcripts, karaoke word synchronization, and translation candidates:

```bash
# Start background server
uv run python scripts/serve_studio.py
```
Then open `player.html` or browse to `http://127.0.0.1:8765/player.html`.

Features:
- **Real-Time Karaoke Highlighting:** Sub-10ms synchronized word-level highlighting on audio playback.
- **Section 5.2 Provenance Bar:** Inspect Record ID, Speaker ID, Source Corpus, Source File, and Time Slices.
- **Translation Candidate Switcher:** View primary monotonic translation along with ranked alternative translations (`en_alt`), ranked by lowest average lag, then normalised tau.
- **Interactive Word Seek:** Click any word in the alignment chip list to instantly jump audio playback to that exact phoneme.

---

## 8. Test Suite

Run the comprehensive 76-test verification harness:

```bash
uv run python -m pytest
```

All 76 tests pass cleanly covering schema validation, silence gating, anti-phase cancellation, RMS chunking, CTC trellis monotonicity, neural punctuation, and staged VRAM lifecycle.

---

## T2T Stage Flow

```
Cadence-punctuated Hindi -> IndicTrans2 (NMT) -> LLM-1 (fix entities / semantics)  -> en_text
                         -> SimAlign sentence aligner (Hindi-ordered alignment hint)
                         -> LLM-2 (Hindi + LLM-1 output + hint -> 3 monotonic candidates)
                         -> rank: normalised average lag (asc), then normalised tau (desc)  -> en_alt
```

- **`sentences[0].en_text`**: IndicTrans2 output corrected by LLM-1 (entities and semantic errors).
- **`sentences[0].en_alt`**: the 3 LLM-2 monotonic candidates, best first. Candidates that lose content (alignment coverage below 90% of `en_text`) are dropped.
- **`translation_method`**: `nmt+llm`; `nmt` if no LLM stage produced output (for example a missing API key).

Prompts: `src/t2t/prompt/entity_prompt.txt` (LLM-1) and `src/t2t/prompt/system_prompt.txt` (LLM-2).
LLM-1 and LLM-2 share one API key and one requests-per-minute limiter, so each clip costs two LLM calls.

## metrics.csv

`scripts/push_to_hf.py` (or `--push-hf` on a run) writes one row per clip using `src/metrics.py`: NumPy only, about 13 ms per clip, cached by record + audio + reference hash. Columns cover audio quality (level, clipping, DC, crest, silence, percentile SNR estimate, spectrum), speech timing from the aligner (rates, pauses, uniform-fallback and pinned-edge detection), Hindi text hygiene (script ratios, final punctuation, repetition), translation sanity (length ratio, untranslated or Hindi-in-English) and a `qc_flags` summary. `wer`/`cer` are filled only when a reference text exists (the synthetic HF dataset ships one) and are empty otherwise, never guessed. Heavy HAA components (Stanza, NER, Praat, openSMILE, pyannote, ECAPA, NISQA/DNSMOS) were left out as too costly for the information they add on single-speaker clips.
