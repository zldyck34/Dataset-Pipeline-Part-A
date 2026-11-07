# 01 — Format & Gate Compliance (§5.2 JSONL, §3 Part A audio)

**Summary**
1. GATE-FAIL: there is no §5.2 `manifest.jsonl` and no code that writes one; the per-clip `outputs/<stem>.json` records have no `id` or `source` block, and the project never recorded which original source file/utterance each clip came from, so `source.source_file` cannot be filled from what is on disk.
2. The 100 clip records are otherwise internally clean. All 100 referenced audio files (`outputs/preprocessed/*.wav`) are 24 kHz, mono, PCM_16 and 10.0–26.21 s long. All 3,355 word times are ordered, non-negative and inside the clip. There are no NaNs, nulls, empty strings, duplicates or missing paths, and `hi_punctuated` appears only inside `sentences`.
3. Structural problems remain beyond the missing manifest. Every record has exactly 1 "sentence" covering the whole clip, but 43/100 punctuated transcripts contain 2–8 sentences. The raw `data/*.wav` files are 16 kHz or 48 kHz, not 24 kHz, so only the preprocessed copies can be shipped.

Evidence scripts: `C:\Users\naman\AppData\Local\Temp\claude\38105d8b72fc6072\2e133a7b-6738-4153-9a05-4e7522d08d99\scratchpad\audit\work_format\check.py` and `check2.py` (read-only, run on project root).

## Findings

### F1 — GATE-FAIL: no §5.2 JSONL manifest exists and nothing produces one
- `find` for `*jsonl*` outside .venv/.git: 0 hits. No grep hits for `jsonl` in src/ or scripts/.
- `manifest` hits only refer to `data/dataset_manifest.json`, an internal JSON array written by `scripts/fetch_hf_clips.py`.
- `speaker_id` and `corpus`: 0 hits.
- `source_file` appears only in `scripts/prepare_test_clips.py` (local-folder and Windows-TTS test path). It was not used for the real data, and its synthetic branch writes the placeholder `"synthetic_speech"`.
- `src/schema.py::ClipResult` has only `audio, duration, sentences, hi_words, translation_method`, with no `id` and no `source`.
- Fix: add `scripts/export_manifest.py`. It should join `outputs/*.json` with a provenance table (see F2) and write `dataset/manifest.jsonl`: one `json.dumps(rec, ensure_ascii=False)` per line, UTF-8, no BOM, `\n` endings. Validate it with the official `validate_part_a.py` once that is obtained (it is not on disk).

### F2 — GATE-FAIL: original source file is never recorded, so `source.source_file` would be empty
- The `data/dataset_manifest.json` keys (100/100) are `clip, dataset, style, duration, slice_start, slice_end`. There is no HF row id, utterance id, original path or speaker.
- `fetch_hf_clips.py` takes the first N streamed samples after `shuffle(seed=42, buffer_size=100)` and writes `{name}_{NNN}.wav`. It throws away the sample's id/path fields.
- All 100 entries have `slice_start=0.0` and `slice_end=duration`, so each clip is one whole HF row. That makes unique-hours counting trivial once the row is identified, but it cannot be identified today.
- Fix: re-stream each dataset with the same seed/buffer and match the audio (hash or length+correlation) against `data/*.wav` to recover each row's id/`audio.path`. Store this as `source_file` (e.g. `ai4bharat/IndicVoices:hindi/train/<utt_id>.wav`) in a provenance file. Change `fetch_hf_clips.py` to save it from now on. Do not fill the field with placeholders: the gate requires every source field to be non-empty and meaningful.

### F3 — HIGH: field mapping from the current record to §5.2 (inferred; the example record was lost)
| §5.2 field | Available? | Where it would come from |
|---|---|---|
| `id` | derivable | file stem, e.g. `gramvaani_001` (100 unique) |
| `audio` (path) | yes, needs remap | currently `outputs/preprocessed/<stem>.wav` (repo-relative). Must become the path inside the HF dataset repo (e.g. `audio/<stem>.wav`) to match `hf_link.txt` |
| `duration` | yes | record `duration` (matches audio, see F6) |
| `source.corpus` | derivable | `dataset_manifest.dataset` → map to the real corpus names: `ai4bharat/IndicVoices`, `Trelis/vistaar-hi-gramvaani-test` (GramVaani), `ai4bharat/Shrutilipi`, `ai4bharat/Rasa` (from `fetch_hf_clips.TARGETS`) |
| `source.source_file` | **missing** | see F2 |
| `source.start` / `source.end` | yes | `slice_start` / `slice_end` (0 and duration for all 100) |
| `source.model` / `source.voice` | n/a | no synthetic clips present (all 4 corpora are real) |
| `speaker_id` (optional) | missing | IndicVoices/Rasa rows carry speaker ids; recover them with F2 |
| transcript | yes | `sentences[*].hi_punctuated` (the verbatim text with sentence-final punctuation). `hi_text` is the unpunctuated version |
| word times | yes | `hi_words[*]{w,start,end}`. The field names may need renaming to the official ones (`word`/`start`/`end`?) once the spec is recovered |
| sentence translations | yes, but see F4 | `sentences[*].{hi_start,hi_end,en_text,en_alt}` |
- Fix: get the real §5.2 example (validator zip or official PDF) before exporting, and fill in this table using its exact key names.

### F4 — HIGH: `sentences` is not split into sentences (1 per record, 100/100)
- Every record has `len(sentences)==1`, with `hi_start=0` and `hi_end=duration`, which equals the span of the first and last word.
- Terminal punctuation (`।?!`) counts per `hi_punctuated`: 1 → 57 records, 2 → 36, 3 → 3, 4 → 2, 5 → 1, 8 → 1. So 43 records hold several sentences inside a single "sentence" entry (e.g. gramvaani_002, _005, _006, _008…).
- §3 asks for sentence-level translations with sentence boundaries that map onto streaming S2ST. A validator that checks each sentence ends in punctuation will pass these, but human auditors will mark them down.
- Fix: split `hi_punctuated` at `।?!`, map each piece onto `hi_words` in order to get `hi_start`/`hi_end`, then translate each sentence separately.

### F5 — HIGH: raw `data/*.wav` are not 24 kHz; only the preprocessed copies are compliant
- `data/*.wav`: 80 files at 16000 Hz (indicvoices 40, gramvaani 20, shrutilipi 20) and 20 at 48000 Hz (rasa). All are mono PCM_16.
- `outputs/preprocessed/<stem>.wav` (the file each record's `audio` points to): 100/100 are 24000 Hz, mono, PCM_16, ≤ 60 s (max 26.21 s, min 10.0 s; total 1289.0 s = 0.358 h).
- Fix: upload only `outputs/preprocessed/*.wav` to HF, and make the export script assert sr=24000/mono/PCM_16/≤60 s for each file.

### F6 — LOW: `duration` is rounded to 2 dp
- 40 records match the audio exactly. 60 differ by 1–20 ms (e.g. gramvaani_001 is 11.0 vs 11.003 s; gramvaani_009 is 11.54 vs 11.545 s). None differ by more than 20 ms.
- A strict validator that checks `end ≤ duration` against the real frame count passes today, because the words end inside the rounded value. It could still fail if the check is done the other way round.
- Fix: write `duration = frames/sr` rounded to 3 dp, or leave it unrounded.

### F7 — MEDIUM: a non-clip JSON sits in `outputs/` and a stray WAV sits in `outputs/preprocessed/`
- `outputs/translation_comparison.json` is a list of `{clip_id, raw_hindi, punctuated_hindi, …}`, not a clip record. A glob over `outputs/*.json` will pick it up as a bad record.
- `outputs/preprocessed/upload_1793544946289.wav` (from the Studio upload feature) has no record and no entry in `dataset_manifest.json` (101 wavs vs 100 records).
- Fix: build the export from an explicit id list (the `dataset_manifest.json` clips) and move or exclude these files when building the ZIP/HF upload.

### F8 — LOW: an extra non-spec field and a bracketed gloss
- `sentences[*].hi_text_whisper` is in 100/100 records. A strict validator (`additionalProperties: false`) would reject it, and it exposes a second ASR model that needs declaring. Fix: drop it from the export, or move it to a separate side file.
- `gramvaani_001` `en_text` contains a bracketed insertion, "when [going back] home". Fix: remove the brackets (write "when returning home").

### F9 — LOW (clean checks, for the record)
- 100 records, one per `dataset_manifest` clip; no missing or extra records, no duplicate `audio` paths, every path exists.
- Root key set is identical in all 100. `hi_punctuated` is never at root.
- `translation_method="llm"` in 100/100. It doesn't say which LLM; declare it in data_card.md.
- hi_words: 3,355 words. 0 empty, 0 non-numeric/NaN, 0 negative, 0 with start>end, 0 zero-length, 0 non-monotonic starts, 0 overlaps with the previous word, 0 beyond `duration`.
- Words joined with spaces equal `hi_text` tokens in 100/100.
- Sentences: 0 empty hi_text/hi_punctuated/en_text. `en_alt` is always a list of non-empty strings. Bounds are inside the clip. 100/100 `hi_punctuated` end with `।`, `?` or `!`.
- No digits and no Latin letters in any Hindi field or word. No Devanagari in `en_text`.

## Severity count
GATE-FAIL 2 · HIGH 3 · MEDIUM 1 · LOW 3 (F9 records passed checks and has no defect)
