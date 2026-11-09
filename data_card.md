# Data card: Bill-Cipher Part A dataset

Hindi audio (mono, 16-bit PCM, 24 kHz) with a verbatim Hindi transcript, Hindi word
times, sentence-level English translations and alternatives, in the §5.2 format.
Hosted privately at `namang34/final_submission_main`; the revision of each upload is in
`dataset/hf_revision.txt`.

## Sources

| Corpus (`source.corpus`) | Origin | Real / synthetic | Redistribution | Status |
| --- | --- | --- | --- | --- |
| IndicVoices | `ai4bharat/IndicVoices` (hindi) | real | TODO: confirm the licence allows redistribution | |
| Shrutilipi | `ai4bharat/Shrutilipi` (hindi) | real | TODO: confirm | |
| Rasa | `ai4bharat/Rasa` (Hindi) | real | TODO: confirm | |
| Gram Vaani | `Trelis/vistaar-hi-gramvaani-test` (OpenSLR 118) | real | **Not shown to allow redistribution** (academic-use licence, and a public test split). Ship only with written permission from Gram Vaani on file; otherwise export with `--exclude-corpus gramvaani`. | open |
| Synthetic (`llm-written`, `fallback:curated-rules`) | `namang34/hindi-voice-cloning-s2st`, OmniVoice voice cloning | synthetic | Our own generation | Reference speakers' consent for voice cloning: TODO, record here |

Each record's `source.source_file` points at the exact origin: `hf://datasets/<repo>@<commit>/<file or row>`
with `start`/`end` locating the clip. Synthetic records also carry `source.model` and `source.voice`.

## Hours (PS §3)

Counted by `src/hours.py` and checked on every export (`scripts/export_manifest.py`
fails above 200 h): real audio is the union of source intervals per source file
(overlapping cuts count once); synthetic audio counts every distinct generated file.

## Quality checks and filtering

- Export gates (`scripts/export_manifest.py`): audio format, ≤ 60 s, non-empty Hindi
  sentences, word timings present, an English translation for every sentence,
  synthetic provenance present. Excluded records and reasons go to `dataset/excluded.json`.
- **TTS check** (PS §3): for synthetic clips, our ASR transcript is compared with the
  text the TTS was given; clips with WER above 0.3 are dropped (mispronunciations,
  skipped or repeated words).
- `metrics.csv` / `metrics_summary.json`: per-clip audio, timing, text and translation
  metrics with `qc_flags` and a grade (see README).

## Transcripts and translations

- Hindi follows IndicVoices Level 1 ("as spoken"); English words in Devanagari; numbers
  as spoken words; the transcript ends in । ? or !. Each clip is one `sentences`
  entry spanning its first to last word, with one English translation.
- English: IndicTrans2 draft, corrected by LLM-1 (entities, numbers and lakh/crore
  units, roles, self-corrections) into `en_text`; LLM-2 writes up to three
  monotonic, streaming-friendly alternatives, ranked by lag, in `en_alt`.

## Reproducibility

`scripts/rebuild.py` rebuilds every record from the source audio plus the archived
records and fails on any mismatch with the shipped audio or records. LLM responses are
archived in `outputs/llm_archive.jsonl` and replayed on rerun. Source dataset
revisions are pinned to commit hashes.
