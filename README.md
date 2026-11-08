# Bill Cipher 👁️

Production-grade Hindi audio transcription, forced word alignment, neural punctuation, and simultaneous Text-to-Text (T2T) translation pipeline.

Takes raw audio or video files in any common format (`.wav`, `.mp3`, `.flac`, `.m4a`, `.mp4`, `.mpeg`, etc.), converts them to 24 kHz Mono 16-bit PCM, runs state-of-the-art Hindi Automatic Speech Recognition (ASR), computes CTC forced word alignments on GPU, restores accurate punctuation via Cadence (`ai4bharat/Cadence`), and optionally enriches the output with monotonic English translations via IndicTrans2, an LLM correction pass, word-level cross-lingual alignment, LLM candidate generation, and ranking by average lag and normalised Tau.

---

## Architecture

```text
Raw Audio / Video (WAV, MP3, MP4, MPEG, etc.)
                   │
                   ▼
┌──────────────────────────────────────────────┐
│  Preprocessing (FFmpeg / PyAV / SoundFile)    │
│  Converts to Mono, 16-bit PCM, 24 kHz WAV    │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│  Hindi ASR (IndicTranscribe Core)             │
│  bodhan-ai/indic-transcribe-core             │
│  Outputs full verbatim clip transcript       │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│  Forced Alignment (Vakyansh Wav2Vec2 CTC)     │
│  Harveenchadha/vakyansh-wav2vec2-hindi-him    │
│  Computes token/word-level start & end times │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│  Cadence Punctuation (ai4bharat/Cadence)     │
│  Gemma 3 neural punctuation restoration      │
│  Outputs hi_punctuated transcript            │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│  T2T (NMT + LLM-1 + align + LLM-2 + rank)    │
│  Uses hi_punctuated for clause boundaries    │
│  Generates monotonic English candidates      │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
           Output JSON Schema File
```

---

## Requirements

### System Requirements
- **Operating System:** Windows, Linux, or macOS.
- **Python:** `>= 3.10, < 3.13`.
- **FFmpeg:** Required for extracting audio from video containers (`.mp4`, `.mpeg`, `.m4a`, `.mov`, etc.).
- **Hardware:** NVIDIA GPU with CUDA support recommended (automatically falls back to CPU if CUDA is unavailable).

### Core Dependencies
- `torch` & `torchaudio` (CUDA-enabled)
- `transformers>=4.51.3`
- `cadence-punctuation` (`ai4bharat/Cadence`)
- `sentencepiece`
- `soundfile`
- `av` (PyAV)
- `huggingface-hub`
- `pydantic>=2`
- `pyyaml`
- `openai` (optional, for LLM translation candidate generation)

---

## Installation

We recommend using [uv](https://github.com/astral-sh/uv) for fast, deterministic dependency management:

```bash
# Clone the repository
git clone https://github.com/namang34/Bill-Cipher.git
cd Bill-Cipher

# Install environment and dependencies
uv sync
```

---

## Model Weights (Offline Setup)

To avoid downloading model checkpoints repeatedly from Hugging Face during execution, model weights and architectures can be stored locally in the `models/` directory:

- `models/indic-transcribe-core/` (Hindi ASR model)
- `models/vakyansh-wav2vec2-hindi-him-4200/` (Hindi CTC Forced Aligner)
- `models/Cadence/` (Cadence Neural Punctuation model)

To download or populate the weights into `models/`:
```bash
uv run python scripts/download_models.py
```

---

## Usage

### Batch Processing CLI

Run the pipeline on any directory of audio or video clips:

```bash
uv run bill-cipher <input_dir> <output_dir>
```

#### Example with T2T English Translation:
```bash
uv run bill-cipher data outputs --with-t2t
```

Options:
- `--config <path>`: Path to custom configuration file (default: `config.yaml`).
- `--cadence-model <name/path>`: Model variant or weights path (`Cadence` or `Cadence-Fast`).
- `--with-t2t`: Enable Text-to-Text simultaneous translation to English.
- `--overwrite`, `--force`: Force re-processing of clips from scratch (by default, existing output files are automatically enriched with missing metadata such as `hi_punctuated` without re-running heavy ASR).
- `--num-shards <N>`: Total number of worker shards across parallel workers/GPUs (default: 1).
- `--shard-id <K>`: 0-based shard index for this worker (0 to N-1).
- `--verbose`: Enable debug logging.

#### Reproducibility & Offline Rebuild:
Rebuild every record from the source audio + archived transcripts/translations and verify 100% byte-identical checksums:
```bash
uv run python scripts/rebuild.py
```

---

## Supported Media Formats

The pipeline automatically demuxes and preprocesses:
- **Audio:** `.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`, `.opus`, `.aac`
- **Video / Containers:** `.mp4`, `.mpeg`, `.mpg`, `.webm`, `.mov`, `.mkv`, `.avi`

---

## Output JSON Schema

For each input clip `<stem>.<ext>`, the pipeline writes `<output_dir>/<stem>.json`:

```json
{
  "audio": "outputs/preprocessed/sample.wav",
  "duration": 11.0,
  "sentences": [
    {
      "hi_text": "शहर के लिए निकल जब दोनो भाई कुछ पैसा बचत करके माता पिता को देते थे",
      "hi_punctuated": "शहर के लिए, निकल जब दोनो भाई कुछ पैसा बचत करके माता पिता को देते थे।",
      "hi_start": 0.0,
      "hi_end": 11.0,
      "en_text": "When both brothers left for the city, they saved some money and gave it to their parents.",
      "en_alt": [
        "When the two brothers went to the city, they would save some money and give it to their mother and father."
      ]
    }
  ],
  "hi_words": [
    {
      "w": "शहर",
      "start": 0.0,
      "end": 0.68
    },
    {
      "w": "के",
      "start": 0.72,
      "end": 0.80
    },
    {
      "w": "लिए",
      "start": 0.88,
      "end": 0.98
    }
  ],
  "translation_method": "nmt+llm"
}
```

- **`sentences[0].hi_text`**: Verbatim transcript of the clip generated by ASR in Devanagari.
- **`sentences[0].hi_punctuated`**: Segment-level punctuated transcript generated by Cadence (commas, purna viram `।`, `?`).
- **`sentences[0].en_text`**: English translation: IndicTrans2 output corrected by LLM-1 (entities / semantic errors).
- **`sentences[0].en_alt`**: LLM-2 monotonic candidates (3), ranked best first by lowest normalised average lag, ties broken by higher normalised Tau.
- **`hi_words`**: List of all aligned words with exact `start` and `end` timestamps in seconds.
- **`translation_method`**: Method used for translation (`nmt+llm`; `nmt` if no LLM stage produced output, e.g. missing API key).

---

## Cadence Punctuation Module

Bill Cipher integrates **Cadence** (`cadence-punctuation` / `ai4bharat/Cadence`), a state-of-the-art bidirectional Gemma 3 token-classification neural model specifically fine-tuned for Indic and English punctuation restoration and capitalization.

### Features
- **Accurate Sentence & Clause Boundaries:** Accurately restores full stops (`।` in Devanagari, `.` in Latin), commas (`,`), and question marks (`?`).
- **Single & Batch Processing:** Supports both single-sentence punctuation and high-throughput batched inference (`batch_size=8`).
- **Zero Audio Dependency:** Operates directly on verbatim ASR text, eliminating acoustic pause/pitch heuristics.
- **Offline & Local Weights Support:** Automatically detects weights in `models/Cadence` or downloads directly from Hugging Face (`ai4bharat/Cadence` or `ai4bharat/Cadence-Fast`).

### Python Usage

```python
from src.punctuation.cadence import CadencePunctuation

# Initialize model (auto-detects CUDA / CPU and local models/Cadence)
model = CadencePunctuation(model="Cadence")

# 1. Punctuate single text
text = "hello world how are you today"
result = model.punctuate(text=text)
print(result)  # "Hello world, how are you today?"

# 2. Punctuate multiple texts in batch
texts = [
    "hello world how are you",
    "this is another test sentence",
    "यह एक हिंदी वाक्य है"  # Hindi example
]
results = model.punctuate_batch(texts, batch_size=8)
for orig, punct in zip(texts, results):
    print(f"{orig} -> {punct}")
```

### Configuration (`config.yaml`)

```yaml
punctuation:
  name: cadence               # registry key → CadencePunctuation
  params:
    model: "Cadence"          # "Cadence" or "Cadence-Fast"
    model_path: null          # Optional path to local weights (or null to auto-detect/download)
    d_type: "bfloat16"        # "bfloat16" (CUDA) or "float32" (CPU)
```

### Demo Script

Run the standalone Cadence demonstration:

```bash
uv run python scripts/test_punct_pipeline.py
```

---

## Scaling to 200 Hours & Production Batch Processing

Bill Cipher is architected and tested to process **200+ hours of audio** (~50,000 to 100,000 clips) reliably across single or multi-GPU environments without crashes, memory leaks, or lost progress:

### 1. Multi-Worker & Multi-GPU Sharding (`--num-shards`, `--shard-id`)
Workloads are partitioned deterministically across parallel workers using modulo indexing (`index % num_shards == shard_id`). All workers run concurrently and output to the exact same directory without locking or file contention:

```bash
# Example: Distribute 200 hours across 4 local GPUs (or 4 cloud nodes)
CUDA_VISIBLE_DEVICES=0 uv run bill-cipher data/raw_clips outputs/ --num-shards 4 --shard-id 0 &
CUDA_VISIBLE_DEVICES=1 uv run bill-cipher data/raw_clips outputs/ --num-shards 4 --shard-id 1 &
CUDA_VISIBLE_DEVICES=2 uv run bill-cipher data/raw_clips outputs/ --num-shards 4 --shard-id 2 &
CUDA_VISIBLE_DEVICES=3 uv run bill-cipher data/raw_clips outputs/ --num-shards 4 --shard-id 3 &
```

### 2. Zero-Overhead Resume & Checkpointing
Every clip produces an independent `{clip_stem}.json`. If a job is paused or preempted, re-running the exact same command automatically detects existing valid records and skips them in `< 1ms`, resuming work immediately where it stopped.

### 3. VRAM Leak Prevention & Periodic Memory Defragmentation
To avoid CUDA memory fragmentation over tens of thousands of variable-length audio clips, the pipeline automatically runs `gc.collect()` and `torch.cuda.empty_cache()` every 50 clips and executes all forward passes under `torch.inference_mode()`.

### 4. Poison-Pill Isolation & Fault Tolerance
In 200 hours of scraped or generated audio, corrupt audio headers, 0-byte clips, or decoding errors are unavoidable. Rather than aborting a multi-hour run, the pipeline catches clip-level exceptions, writes the failure details to `outputs/failed_clips.log`, and immediately continues processing subsequent clips.

### 5. Atomic File Writes
Outputs are written to process-unique temporary files (`.tmp_{pid}`) and atomically moved into place via atomic rename, ensuring that power loss or worker interruption never leaves truncated or corrupted JSON files on disk.

### 6. Real-Time Speed & ETA Tracking
Every 25 clips (or 30 seconds), the pipeline outputs live progress metrics:
```text
[Shard 0/4] Progress: 1,250/18,000 (6.9%) | Rate: 1.85 clips/s | Elapsed: 11m 15s | ETA: 2h 30m 45s | Skipped: 0 | Failed: 0
```

---

## Running Tests

Run the full test suite with `pytest`:

```bash
uv run python -m pytest
```

---

## Interactive Audio Studio

Launch the interactive audio studio and player:

```bash
uv run python scripts/serve_studio.py
```

Then open `http://127.0.0.1:8765/player.html` in your browser.

## T2T stage flow

```
Cadence-punctuated Hindi -> IndicTrans2 (NMT) -> LLM-1 (fix entities/semantics)  -> en_text
                         -> SimAlign sentence aligner (Hindi-ordered alignment hint)
                         -> LLM-2 (hindi + LLM-1 output + hint -> 3 monotonic candidates)
                         -> rank: normalised average lag (asc), then normalised tau (desc)  -> en_alt
```

Prompts: `src/t2t/prompt/entity_prompt.txt` (LLM-1, NMThelpersysprompt) and `src/t2t/prompt/system_prompt.txt` (LLM-2, genLLMsysprompt).
LLM-1 and LLM-2 share one API key and one requests-per-minute limiter.
