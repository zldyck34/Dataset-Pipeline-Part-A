# Bill Cipher 👁️

Production-grade Hindi audio transcription, forced word alignment, prosody-driven punctuation, and simultaneous Text-to-Text (T2T) translation pipeline.

Takes raw audio or video files in any common format (`.wav`, `.mp3`, `.flac`, `.m4a`, `.mp4`, `.mpeg`, etc.), converts them to 24 kHz Mono 16-bit PCM, runs state-of-the-art Hindi Automatic Speech Recognition (ASR), computes CTC forced word alignments on GPU, applies acoustic-prosody-based punctuation restoration, and optionally enriches the output with monotonic English translations via IndicTrans2, word-level cross-lingual alignment, LLM candidate generation, and Tau ranking.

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
│  Prosody Punctuation (ProsodyPunctuation)     │
│  Pause / pitch / lengthening analysis        │
│  Outputs hi_punctuated transcript            │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│  T2T Translation (IndicTrans2 + LLM + Tau)   │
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
- `transformers` & `sentencepiece`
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

To avoid downloading model checkpoints repeatedly from Hugging Face during execution, model weights and architectures are stored locally in the `models/` directory:

- `models/indic-transcribe-core/` (Hindi ASR model)
- `models/vakyansh-wav2vec2-hindi-him-4200/` (Hindi CTC Forced Aligner)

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
- `--with-t2t`: Enable Text-to-Text simultaneous translation to English.
- `--overwrite`, `--force`: Force re-processing of clips from scratch (by default, existing output files are automatically enriched with missing metadata such as `hi_punctuated` without re-running heavy ASR).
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
  "hi_punctuated": "शहर के लिए, निकल जब दोनो भाई।",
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
  "translation_method": "llm"
}
```

- **`hi_punctuated`** *(top-level)*: Complete punctuated transcript of the entire clip (commas, purna viram `।`, `?`).
- **`sentences[0].hi_text`**: Verbatim transcript of the clip generated by ASR in Devanagari.
- **`sentences[0].hi_punctuated`**: Segment-level punctuated transcript.
- **`sentences[0].en_text`**: Primary monotonic English translation generated by IndicTrans2 / LLM.
- **`sentences[0].en_alt`**: Alternative high-quality translation candidates ranked by Tau score.
- **`hi_words`**: List of all aligned words with exact `start` and `end` timestamps in seconds.
- **`translation_method`**: Method used for translation (`llm` or `indictrans`).

---

## Punctuation Module

Bill Cipher includes an offline, acoustic-prosody-based punctuation engine (`ProsodyPunctuation`) that runs **after forced alignment** and requires **no external API calls** or heavy model weights — it operates on word alignment timestamps and raw audio pitch contours.

### How It Works

| Signal | Detection Method | Output |
|---|---|---|
| Inter-word pause ≥ 0.45 s | `WordSpan.end` gap | Full stop / purna viram `।` |
| Inter-word pause 0.18–0.45 s | `WordSpan.end` gap | Comma `,` |
| Terminal F0 rise ≥ 6 % | `torchaudio.functional.detect_pitch_frequency` | Question mark `?` |
| Lexical question word | `क्या`, `कब`, `क्यों`, `कैसे`, … | Question mark `?` |
| Pre-boundary lengthening + pitch reset | Duration ratio + F0 jump | Vocative comma `राम,` |
| Coordinate compound guard | `_is_tight_compound` (`माता पिता`, `भाई बहन`) | No spurious comma |
| Reduplication & echo-word guard | `_is_reduplication` (`धीरे धीरे`, `चाय वाय`) | No comma between repeats |
| Postposition attachment guard | `_is_postposition` (`ने`, `को`, `से`, `में`, `पर`) | No comma before case marker |
| Sentence-final tag questions | `_is_tag_question` (`ना`, `हैना`, `right?`) | Comma before tag + terminal `?` |
| Code-mixed Hinglish | Last-word script detection | Latin → `.` / Devanagari → `।` |
| Negation scope | Pause position relative to `मत`/`नहीं` | `रुको, मत जाओ` vs `रुको मत, जाओ` |

### Key Edge Cases Handled

1. **Negation Scope Ambiguity**: `रुको, मत जाओ` ≠ `रुको मत, जाओ` — relative silence gap before vs. after negation particle determines syntactic scope.
2. **Vocative vs. Coordinate Compound**: `राम, श्याम को बुलाओ` (pause + pre-boundary lengthening) vs `राम श्याम को बुलाओ` (tight compound, no comma).
3. **Reduplication & Echo-Words**: Protects repeated words (`धीरे धीरे`, `बार बार`, `चलते चलते`) and echo pairs (`चाय वाय`, `पानी वानी`) from spurious split commas.
4. **Postposition Attachment**: Case markers (`ने`, `को`, `से`, `में`, `पर`, `तक`, `लिए`) never have a comma placed directly before them (`राम ने`, never `राम, ने`).
5. **Sentence-Final Tag Questions**: Conversational confirmations (`तुम चलोगे ना` → `तुम चलोगे, ना?`).
6. **In-situ Question Intonation**: Rising F0 glide at sentence terminal produces `?` even in the absence of interrogative WH-words.
7. **Discourse Markers**: Sentence-initial fillers (`हाँ`, `सुनो`, `देखो`, `अच्छा`) followed by a pause receive a comma delimiter.
8. **Subordinate / Conjunction Boundaries**: `क्योंकि`, `लेकिन`, `इसलिए` receive commas at clause boundaries.
9. **Code-Mixed Hinglish**: Sentence terminator automatically adapts to the script of the final word (`.` for Latin, `।` for Devanagari).
10. **Collision Sanitization**: Post-processing normalizes duplicate or conflicting delimiters (e.g., `,।` → `।`, `,.` → `.`, `,?` → `?`).

### Translation Accuracy Synergy

The punctuated transcript `hi_punctuated` is directly fed into the Text-to-Text (T2T) translation pipeline (`IndicTrans2` / `LLM`). This guarantees that clause boundaries, vocatives, and negation scopes are preserved during translation:

- `रुको, मत जाओ` → *"Wait, do not go."*
- `रुको मत, जाओ` → *"Do not wait, go."*

### Configuration (`config.yaml`)

```yaml
punctuation:
  name: prosody_punct          # registry key → ProsodyPunctuation
  params:
    pause_comma_threshold: 0.18      # seconds — gap → comma
    pause_sentence_threshold: 0.45   # seconds — gap → full stop
    pitch_rise_threshold: 0.06       # relative F0 rise ratio → ?
    lengthening_ratio_threshold: 1.35  # duration ratio → lengthening signal
```

### Demo Script

Run the standalone punctuation demo on sample audio:

```bash
uv run python scripts/test_punct_pipeline.py
# Generates test_audio/test_en.wav and writes result to test_output/test_en.json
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
uv run pytest
```

---

## Interactive Audio Studio

Launch the interactive audio studio and player:

```bash
uv run python scripts/serve_studio.py
```

Then open `http://127.0.0.1:8765/player.html` in your browser.
