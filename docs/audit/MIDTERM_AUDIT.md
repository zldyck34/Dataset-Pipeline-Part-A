# Bill-Cipher — Mid-term (Part A) audit

Audited 2026-11-07 against the Sarvam Inter-IIT problem statement (§3 Part A, §5.2, §10) and the mid-term guidelines.
Five independent auditors covered format, transcripts, word timings, translations, and licences/reproducibility.
Detailed reports with per-clip evidence are in `audit/details/`. Nothing in the pipeline was changed.

**Scope:** the current dataset is the 100 clips in `data/` → `outputs/*.json` (0.358 h of the 200 h cap).

## Verdict

**As it stands the dataset would score 0 on the 12-point dataset audit**, because it fails the gate in three places.
None of them is about quality; they are about missing files and provenance, and all are fixable.
Behind the gate, quality is decent on rasa/shrutilipi, weaker on indicvoices, and poor on gramvaani.

| Area | State |
|---|---|
| Format of what exists | Clean: 24 kHz mono PCM_16 audio, ≤ 26.2 s clips, all 3,355 word times ordered / non-negative / inside clip, no empty fields |
| Transcript writing rules | Pass: no Latin letters, no digits, every sentence ends in । or ? |
| Transcript accuracy | ~10 clips with wrong words; cannot measure WER (references were not kept) |
| Word timings | Real CTC times everywhere, but first/last word pinned to clip edges in 100/100 clips |
| Translations | Numbers, lakh/crore and phone digits exact everywhere; meaning errors in ~15 clips; one translation per clip, not per sentence |
| Licences | Gram Vaani (20 clips) does not clearly allow redistribution |
| Reproducibility | `rebuild.py` cannot fail; archive is stale; source audio not recoverable |
| Submission ZIP | Only `code/` exists |

## 1. Gate failures — fix first (dataset scores 0 otherwise)

**G1. No `manifest.jsonl`, and nothing that writes one.** (format, licence/repro)
`src/schema.py` `ClipResult` has no `id` and no `source` block; no script exports JSONL.
Fix: write an exporter that joins `outputs/*.json` with a provenance table into §5.2 records; get the official
`validate_part_a.py` (from `part_a_validator_and_samples.zip`) and run it. Also recover the exact §5.2 example record —
it was lost from the copied problem statement.

**G2. The original source file of each clip was never recorded.** (format, transcripts, licence/repro)
`scripts/fetch_hf_clips.py` streams HF rows (shuffle seed 42, buffer 100, no pinned revision) and keeps only audio + slice
times, dropping the row id, source path and reference transcript. `source.source_file` cannot be filled, and unique hours
(union of source intervals) cannot be verified. All clips are whole rows (`slice_start = 0`), so start/end are known.
Fix: re-fetch with a pinned dataset revision and save row id, source path and reference text; or match the 100 WAVs back
to their rows by audio fingerprint. Do not use placeholders — empty or fake source fields fail the gate.

**G3. Gram Vaani audio has no clear redistribution right.** (licence/repro, verified on openslr.org/118)
Licence text: free for academic purposes; commercial use needs permission. Redistribution is not addressed, and the rows
come from a public *test* split. Fix: drop or replace the 20 `gramvaani_*` clips (they are also the lowest-quality source),
or get written permission from contact@gramvaani.org.

## 2. High — costs audit points

**H1. Translations and timings are per clip, not per sentence.** (all four content auditors agree)
Every record has exactly one `sentences[]` entry spanning the whole clip; 43/100 clips hold 2–8 Hindi sentences. In 38 of
them `en_text` merges sentences, and 6 questions lose their "?". The rules ask for *sentence-level* translations.
Fix: split `hi_punctuated` on । ? ! and give each sentence its own entry with `hi_start/hi_end` from the word times and its
own translation.

**H2. First and last words are pinned to the clip edges.** (alignment, re-verified: 100/100 clips)
Every clip's first word starts at exactly 0.00 s and last word ends at exactly the clip end, even over silence.
22 clips' first word and 35 clips' last word are mostly silence (e.g. gramvaani_007 "जब" 0.00–0.04 s, speech starts
0.32 s). Likely cause: `src/aligner/vakyansh.py` aligns without a leading/trailing word separator, so CTC stretches the
edge tokens. Fix: add the `|` separator at both ends (or trim with VAD) and re-align.

**H3. Reproducibility check is a no-op, and the archive is stale.** (licence/repro, re-verified)
`scripts/rebuild.py` sets the archived duration, re-serialises the archive and compares it with itself; any mismatch is
counted as "equivalent", so it always prints PASS. `archive/records` still has the old punctuation (`hi_punctuated` differs
from `outputs/` in all 100 records; `rebuilt_outputs/` also differs). Source audio is gitignored and only reachable via the
unpinned HF fetch. Fix: archive the final transcripts/translations/word times, rebuild from source audio + archive, compare
against the *shipped* records, and fail on any difference.

**H4. Transcript accuracy can't be measured, and ~10 clips are wrong.** (transcripts)
Worst: indicvoices_029 (an extra "सात" makes the phone number 11 digits), gramvaani_002/017/006/020/011/015, indicvoices_001
(opening unintelligible), indicvoices_028 ("थूकने" for "फूँकने"). Median disagreement with the second ASR is 0.18;
28 clips are above 0.30. Fix: keep the upstream reference transcripts (G2) and report WER; listen to and hand-correct every
clip above 0.3 disagreement; check that phone numbers have 10 digits.

**H5. Translation meaning errors.** (translation; mean score 3.8/5 — shrutilipi 4.6, rasa 4.4, indicvoices 3.7, gramvaani 2.9)
Invented endings for cut-off Hindi (gramvaani_014, indicvoices_014), omissions (indicvoices_006, gramvaani_020), entity
errors (indicvoices_021 "Bomb Bomb Blast"; "I&B", "Peace Club"), and ungrammatical "monotonic" alternatives picked on
word-order score alone (rasa_016, indicvoices_009). Fix: add entity/number and back-translation checks, reject
ungrammatical candidates, hand-review the 10 worst clips (suggested corrections in `details/04_translation.md`).

**H6. The closed LLM API and the open models are not declared.** (translation, licence/repro)
All 200 `en_alt` strings come from NVIDIA NIM `nvidia/nemotron-3-ultra-550b-a55b`; there is no `data_card.md` or
`model_card.md`. §10 requires declaring closed APIs and every model used. Also list: bodhan-ai/indic-transcribe-core
(its licence requires attribution), vakyansh-wav2vec2-hindi-him-4200, whisper-large-v3-vaani-hindi, Cadence, IndicTrans2-1B.
Shrutilipi (All India Radio) needs upstream attribution.

**H7. Dataset size.** 0.358 h against a 200 h cap. Nothing hard-blocks scaling, but fetch counts are fixed (40/20/20/20)
and the LLM step runs at 38 requests/minute (~27 h for 200 h of audio).

## 3. Medium

- 13 clips have gaps over 1 s between words that still contain speech, which suggests dropped or misplaced words.
- The aligner's uniform fallback is silent: nothing in a record marks fake timings (none used in this dataset).
- No automated transcript checks: no test for Latin letters, digits or final punctuation, and no stored ASR confidence. The 100/100 pass on final punctuation is luck: Cadence never forces a final ।.
- `src/asr2/normalizer.py` converts 0-9 to ०-९, which still breaks the numbers-as-words rule if that ASR is used.
- Cadence writes "माता- पिता" with a space after the hyphen (21 cases), so a split on spaces mismatches the aligned words.
- `passes_basic_checks` only looks for digit strings, which this data never contains, so it never fires.
- The few-shot prompt example drops "lakh"; every clip got 2 `en_alt` though the prompt asks for 3.
- Which field is the training target (`en_text` or `en_alt[0]`) is undefined.
- HF model/dataset revisions are not pinned; IndicTrans2 loads with `trust_remote_code=True`.
- Stray files: `outputs/translation_comparison.json` (not a record), `outputs/preprocessed/upload_1793544946289.wav`.
- Raw `data/*.wav` are 16 kHz (80) and 48 kHz (20 rasa); only `outputs/preprocessed/` is compliant, so ship those.
- Some clips start or end mid-sentence; the added । hides it (e.g. "इसके लिए हमें।").

## 4. Low

- `duration` rounded to 0.01 s (≤ 20 ms off).
- `hi_text_whisper` has repetition loops and U+FFFD characters in rasa_001/015; keep it out of the manifest.
- Number spellings are inconsistent ("छः"/"छह", "जीरो").
- gramvaani_001 `en_text` contains "[going back]".
- Studio scripts are excluded via `.git/info/exclude`, so a `code/` ZIP built from git would miss them.
- The auditor counted 50 `def test` functions vs "56 tests" in CLAUDE.md (pytest reports 56 because some tests are parametrised).

## 5. What already passes

Audio format of preprocessed clips · clip length · word-time ordering and bounds · no empty fields · no Latin/digits in
transcripts · sentence-final punctuation · every transcript word has a timing · no fallback alignments · numbers, lakh/crore
and phone digits exact in translations · no untranslated Hindi in English · `uv.lock` committed · no hard-coded local paths.

## 6. Suggested order of work

1. Drop or replace Gram Vaani (G3); re-fetch the other sources with a pinned revision, saving row ids and reference transcripts (G2, H4).
2. Fix edge-pinned alignment (H2) and split records into sentences (H1); re-run alignment, punctuation and translation.
3. Write the §5.2 exporter and run the official validator (G1).
4. Archive final outputs and make `rebuild.py` compare against shipped records and fail on mismatch (H3).
5. Write `data_card.md` / `model_card.md` (H6); hand-review the worst transcripts and translations (H4, H5).
6. Scale up (H7), then write the 4-page report with the statistics and the quality checks above.

Still missing from the submission ZIP: `report/<IIT>_midterm_report.pdf`, `dataset/manifest.jsonl`, `dataset/hf_link.txt`
(private HF dataset + commit hash).
