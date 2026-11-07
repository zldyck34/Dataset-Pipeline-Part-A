# 03 — Hindi word-level alignment audit

**Summary**
1. All 100 records have real CTC timings (0 uniform fallbacks). Every transcript word has exactly one time span. There are 0 ordering, negative, overlap or out-of-clip violations, so the format-level word-time rules pass.
2. There is a systematic edge bug. In **100/100** clips the first word starts at exactly 0.00 s and the last word ends at exactly `duration`. As a result, 22 first words and 35 last words sit mostly (>50 %) in silence, and several of them are squashed into 40–80 ms slivers at the clip edges.
3. Interior words look fine (only 57 of 3,155 interior words are >80 % silence). Word ends tend to come early because the CTC output is peaky. Nothing in code records confidence or whether the fallback was used, and the >30 s chunking path is not tested by this dataset, because the longest clip is 26.2 s.

Method: a CPU-only energy VAD (25 ms window, 10 ms hop, threshold = p10 + 0.35·(p95−p10) dB, gaps < 150 ms filled) run over each `outputs/preprocessed/*.wav` (all 24 kHz, and durations match the JSON). 15 low-SNR clips (<20 dB spread) were left out of the gap statistics. Scripts and per-clip results: `scratchpad/audit/work_alignment/{analyze.py,summ.py,gaps.py,results.json}`.
Scope: 100 records and 3,355 words. Note that `outputs/hi_words` is copied byte-for-byte from `archive/records/` by `scripts/rebuild.py`. The rebuild never re-runs the aligner (0/100 records differ).

## Counts at a glance
| Check | Result |
|---|---|
| Uniform-fallback clips (equal spans 0→duration) | **0 / 100** (coefficient of variation of word length ≥ 0.41 in every clip) |
| hi_words == hi_text.split() (1:1, same order) | 100 / 100; and == de-punctuated hi_punctuated: 100 / 100 |
| Zero/negative length, overlaps, unordered, start < 0, end > duration | 0 / 0 / 0 / 0 / 0 |
| Words < 40 ms | 11 (10 clips) — 7 of them are the clip's last word |
| Words > 1.5 s | 3: indicvoices_001 "प्रोस्वेरा" 1.63 s, indicvoices_022 "हमारा" 0.00–1.68, shrutilipi_016 "उत्तराखंड" 0.00–1.90 |
| Inter-word gaps > 1 s | 19 (13 clips); max 4.60 s, indicvoices_037 |
| First word start == 0.00 | **100 / 100** |
| Last word end == duration | **100 / 100** |
| Aligned word time that is VAD-silence | median 6.3 %, mean 9.1 %, p90 19.4 %; worst indicvoices_012 31.3 %, indicvoices_019 27.9 %, indicvoices_038 27.2 %, indicvoices_013 26.6 % |
| VAD-speech not covered by any word | median 24 %, mean 26 %; worst indicvoices_038 48.7 %, indicvoices_026 43.6 %, indicvoices_005 41.4 % |
| By source (silence-in-words / speech-uncovered) | gramvaani 10.9/25.7, indicvoices 13.2/31.6, rasa 4.0/21.1, shrutilipi 4.2/21.2 |
| Time grid | 100 % of times are on the 20 ms CTC frame grid (rounding to 0.01 s does no harm) |
| Characters outside the aligner vocabulary | 0 (no `<unk>` targets) |

## Findings

### GATE-FAIL
None. The word-time format constraints (ordered, non-negative, inside the clip, every word timed) hold for all 100 records.

### HIGH-1 — First and last words pinned to the clip edges (100/100 clips)
Evidence: every clip has `hi_words[0].start == 0.00` and `hi_words[-1].end == duration`, even when the audio clearly starts or ends in silence.
- 28 clips have speech onset > 0.15 s but word 0 still starts at 0.00. Examples: shrutilipi_016 (onset 1.47 s; "उत्तराखंड" 0.00–1.90), indicvoices_031 (onset 0.80 s), indicvoices_022 (0.75 s), indicvoices_025 (0.57 s).
- Some first words are crushed into a sliver **before** the speech starts, followed by a long gap. Examples:
  - gramvaani_007 "जब" 0.00–0.04 (onset 0.32)
  - indicvoices_025 "और" 0.00–0.04 (onset 0.57)
  - indicvoices_031 "देश" 0.00–0.08, then gap to 1.12
  - rasa_001 "इस" 0.00–0.04
  - gramvaani_017 "अब" 0.00–0.04
  - indicvoices_005 "कोई" 0.00–0.12, then gap to 1.30 that is 62 % speech
  - indicvoices_037 "हलो जी" end at 0.42, next word at 5.02
- Last words get stretched or squashed into trailing silence. Examples:
  - indicvoices_027 "महत्वपूर्ण" 10.23–10.43, but speech ends at 9.67 and the previous word ends at 7.95
  - rasa_015 "रहा" 26.15–26.21, speech ends at 25.86
  - gramvaani_008 "धन्यवाद" 11.03–11.83, speech ends at 11.47
  - 13 clips have the last word ending > 0.3 s after the VAD speech offset
- Totals: first word > 50 % silence in **22 clips**, last word > 50 % silence in **35 clips** (lists in results.json; e.g. gramvaani_001/002/003/007/017, indicvoices_022/025/027/031, rasa_001/015, shrutilipi_016).

Likely cause: `_align_words` builds its targets from `" ".join(words)` with no leading or trailing word-delimiter `|`. Vakyansh puts `|`/pad on silence, so the Viterbi path is forced to start and finish on a word character. A model-free check cannot prove this cause, but the pattern holds in 100/100 clips, which is the signature.

Some clips are sliced mid-utterance (gramvaani_001 ends on "जब घर"), so a few edge words are legitimately cut off. Those cut words still need real times, not times pinned to the clip edges.

Fix:
- Pad the targets with `|` at both ends, or with a short silence token, and drop the delimiter spans.
- Or post-trim each word: shrink a word's start and end inward to the first and last frame where that word's character posteriors exceed the blank or `|` posterior, or to VAD speech inside the span.
- Re-run alignment, and add a test that fails when `start == 0` while the onset is > 0.1 s.

### HIGH-2 — Gaps over 1 s inside utterances contain speech (13 clips)
In the 85 clips with reliable VAD, 21 gaps over 1 s are on average 39 % speech:
- indicvoices_004 has 3 gaps (45–67 % speech)
- indicvoices_007 has 3.82–5.00 (70 %) and 9.93–10.99 (53 %)
- indicvoices_016 has 5.83–7.35 (64 %)
- gramvaani_002 has 5.49–6.53 (34 %)

These are either speech the ASR dropped (fillers or deletions) or misplaced neighbouring words. The rules accept omitted fillers but say "the remaining words must still be aligned correctly". The neighbouring words in these clips (and in the worst "speech-uncovered" clips: indicvoices_038, 026, 005) should be spot-checked by ear.

Fix: flag any clip with a gap of more than 0.8 s that is more than 30 % speech, and send those clips for manual review or re-transcription.

### MEDIUM-1 — Word ends come early and starts come late (CTC peakiness)
Small inter-word gaps (50–200 ms, 1,648 of 2,083 gaps) are **79 % speech**, about the same as inside words (84 %). Within the 30 ms after a word's end, speech is present 94 % of the time. On average, speech runs on for 78 ms past a word's end before silence or the next word.

So the `|` delimiter frames absorb word-final and word-initial phones, and word intervals are systematically too tight by roughly 20–80 ms per side. Median word length is 0.22 s (p5 0.06 s), and 11 words are under 40 ms, e.g. indicvoices_025 "च" 8.14–8.16 and indicvoices_015 "भी"/"है" at 40 ms. Only frame quantisation (20 ms) is inherent; the 0.01 s rounding is harmless.

Fix: assign the delimiter frames between two words to the words on each side, splitting at the minimum-energy frame or at the midpoint. Extend each word end by one frame (+20 ms), and enforce a minimum word length of 60 ms where the neighbouring gap allows it.

### MEDIUM-2 — Low precision on noisy indicvoices and gramvaani clips
Silence inside word time is 13.2 % for indicvoices and 10.9 % for gramvaani, against about 4 % for rasa and shrutilipi.
- Worst clips: indicvoices_012 (31 %), indicvoices_019 (28 %), indicvoices_038 (27 %), indicvoices_013 (27 %), gramvaani_017 (24 %), gramvaani_002 (22 %).
- Low-SNR clips where the VAD cannot judge the alignment well: indicvoices_003/010/014/015/034/039 and shrutilipi_001/004/005/008/009/010/011/012/014. These should get a listening check.

Fix: per-word confidence (see LOW-1). Send clips with a mean log-posterior below a threshold, or with > 20 % silence-in-words, to manual review.

### MEDIUM-3 — Fallback is silent and leaves no trace; it would produce fake timestamps
`vakyansh.py:69-75`: if the word counts mismatch, or on any exception, the aligner falls back to `_fallback_align` (evenly spaced 0→duration). It only logs a warning. Nothing in the record or the manifest marks the clip, so a re-run on new clips (e.g. for the 200 h scale-up) could quietly ship uniform times that still pass the validator.

The current dataset has 0 such clips. However, the archive records were not regenerated by `rebuild.py`, so this rests on the stored files, not on a reproducible run.

Fix:
- Write `alignment_method: "ctc" | "uniform_fallback"` and an alignment score into each record, or into a side-car QC CSV.
- Make `rebuild.py`/CI refuse to export fallback clips, or route them to manual alignment.
- Log the clip id in `failed_clips.log`.

### LOW-1 — No confidence scores and no automatic alignment QC in code
`F.forced_align` returns per-frame `scores`, and `merge_tokens` returns per-token scores, but `_align_words` throws both away.

The only alignment test is `tests/test_chunking.py::test_aligner_fallback`, which tests the *fallback*. Nothing tests the real alignment for:
- edge pinning
- minimum or maximum word length
- gaps
- speech/VAD agreement

Fix:
- Store the per-word mean log-probability.
- Add a QC script that reports: words < 40 ms or > 1.5 s, first/last word against VAD onset/offset, silence-in-words %, and gaps > 1 s containing speech.
- Put the resulting statistics in the mid-term report. The report has to cover "quality checks (alignments)".

### LOW-2 — Clips over 30 s (chunked ASR) are untested
The longest clip in the manifest is 26.21 s (rasa_015), so the >30 s RMS-chunked ASR path never ran for this dataset. In code, the aligner always aligns the whole clip in one pass with the concatenated transcript, whatever chunking the ASR used. That is sound in principle, but:
- 60 s clips get one full emission (fine on CPU/GPU).
- A word-count mismatch caused by chunk-boundary duplication would trigger the silent uniform fallback (MEDIUM-3).

Fix: before scaling up, run 3–5 clips of 45–60 s and apply the QC checks above.

### LOW-3 — Stray non-record file in outputs/
`outputs/translation_comparison.json` is a JSON list, not a record (it has no `hi_words`). A manifest builder that globs `outputs/*.json` would crash on it or emit a bad line.

Fix: move it out of `outputs/`, or filter files by the schema.

## Finding counts
GATE-FAIL 0 · HIGH 2 · MEDIUM 3 · LOW 3
