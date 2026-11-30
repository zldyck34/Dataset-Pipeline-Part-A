# Fixed Hindi aligner — analysis and 2.5 h real-audio test

## What was wrong in the original `vakyansh.py`

| # | Original behaviour | Consequence |
|---|---|---|
| 1 | `blank_id = tokenizer.pad_token_id` | Fragile; only works because pad happens to be 0 for this checkpoint. |
| 2 | `ratio = audio_duration / emission.shape[1]` | Frame time depends on clip length and ignores the Wav2Vec2 receptive-field centre. |
| 3 | Word grouping by counting `\|` spans | Any tokenizer/merge irregularity changes the word count and triggers a fallback. |
| 4 | All-or-nothing uniform fallback | One OOV/exception replaces **every** word with `duration/n`; nothing is acoustic. |
| 5 | No text normalization | Danda/punctuation/Latin/digits become tokens or `<unk>`. |
| 6 | Word end = last character frame | Ends stop at the last CTC spike, before the final sound. |
| 7 | Word start = first character frame | Starts land after the acoustic onset, at the first spike. |
| 8 | No monotonic/non-overlap clamp | Rounded spans can overlap. |

## What the fixed `VakyanshAligner` does

* Calibrated CTC blank (`blank.py`) instead of assuming `pad_token_id`.
* Exact token-to-word index slices from the target sequence, so the word count
  always matches the transcript.
* Frame time = `stride * frame + (receptive_field - 1) / 2 / sr`
  (= 20 ms + 12.47 ms for this checkpoint).
* Optional acoustic refinement (`refinement="acoustic"`, now the default):
  start/end are snapped to the voiced RMS onset/offset, bounded by the midpoint
  of the gap to the neighbouring word. RMS envelope is computed once per clip.
* Per-word fallback for unsupported words (OOV / Latin / digits): the supported
  words are still aligned; unsupported words get explicitly labelled
  `status="fallback"` spans with the offending characters in `diagnostics`.
  The clip status becomes `partial`, never a silent uniform rewrite.
* Unicode NFC/NFD variant handling (nukta), punctuation/danda stripping,
  zero-width and variation-selector removal, and logging of every dropped or
  unknown character.
* Final monotonic/range clamp.

Public interface is unchanged: `load(device)` and `align(path, Transcript)`.
Output schema is unchanged.

## 2.5 h shuffled real-audio benchmark

* Source: `team2-2-59/sarvam-midterm-dataset` manifest.
* 518 clips, 9,072.8 s (2.52 h), duration-proportional across all 12 corpora,
  shuffled with seed 20261130.
* Audio: original 24 kHz WAV, resampled to 16 kHz by the shared loader.
* Both systems: same model `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200`,
  same transcripts, same clips.

### Coverage

Both systems emitted 100 % of transcript words on this set, with no failures,
zero-duration words, out-of-range times or overlaps. The dataset transcripts are
Devanagari, so the original all-or-nothing OOV fallback was not triggered here.
The OOV improvement is covered by unit tests instead.

### Audio-grounded boundary quality

Metric: for each word, use its own timeline partition (Voronoi cell between
neighbours). Voiced frames use a fixed **−30 dB relative to the clip's 95th
percentile RMS** threshold, independent of the aligner parameters.

| metric | original | fixed | paired change (95 % bootstrap CI) |
|---|---:|---:|---:|
| voiced-frame F1 | 0.777 | **0.938** | **+0.161** [+0.158, +0.165] |
| voiced precision | 0.896 | **0.930** | — |
| voiced recall | 0.712 | **0.955** | — |
| speech missed before start | 34.7 ms | **4.8 ms** | **−29.9 ms** [−30.9, −28.9] |
| speech missed after end | 43.8 ms | **8.7 ms** | **−35.2 ms** [−36.5, −33.7] |
| silence inside word spans | 31.7 ms | **22.9 ms** | improved |
| distance to voiced-run start | 279.3 ms | **261.4 ms** | −17.9 ms [−19.0, −16.8] |
| distance to voiced-run end | 286.8 ms | **260.8 ms** | −25.4 ms [−26.6, −24.1] |

Cluster bootstrap resamples clips (1,000 draws). The F1 and both speech-miss
reductions favoured the fixed aligner in **100 % of draws**.

### Ablation: where the gain comes from

| configuration | voiced F1 |
|---|---:|
| original `vakyansh.py` | 0.777 |
| fixed code, `refinement="separator"` (no VAD) | 0.853 |
| fixed code, `refinement="acoustic"` | **0.938** |

Structural fixes (token-index mapping, calibrated blank, frame offset, no
uniform fallback) give +0.076 F1; acoustic onset/offset adds another +0.085.

### Independent CTC model (MMS_FA)

MMS_FA (torchaudio, uroman tokenizer) is a different model but also a CTC
aligner. On the same 518 clips:

| distance to MMS_FA | original | fixed |
|---|---:|---:|
| start MAE | 34.5 ms | 37.3 ms |
| end MAE | 44.7 ms | 46.0 ms |
| word IoU | 0.752 | 0.739 |

The original is slightly *closer* to MMS_FA. This is expected: both CTC
aligners place boundaries at character spikes, so they share the same
late-start/early-end bias. Agreement with another CTC aligner therefore rewards
the defect the organiser reported. It is not evidence of correctness.

### Small controlled gold set

Seven concatenation clips with construction-layout word times (71 words):
start MAE 39.1 → **14.2 ms**, end MAE 54.6 → **8.6 ms**, IoU 0.729 → **0.942**.
This set is synthetic, not human-annotated, so it is supporting evidence only.

## Tests

`pytest -q tests` on the H100 host: **37 passed** in 11.7 s. This includes
contract checks for all 7 controlled clips, leading/trailing silence, empty
transcript, silent/very short audio, OOV fallback, and the gold-metric
regression guard (start MAE <= 20 ms, end MAE <= 15 ms).

## Limitations

* **No human word-level gold for the 2.5 h set.** The real-audio metrics are
  audio-grounded proxies for "capture each word from onset to final sound",
  not human judgments.
* Both the metric threshold and the aligner's VAD use RMS energy; the fixed
  aligner is designed to land on energy transitions, so part of the advantage
  is by construction. The separator-only ablation and the lower silence leakage
  show the gain is not only a longer-span artefact.
* MMS_FA covers only words whose uroman transliteration maps into its 29-symbol
  dictionary, and it is another CTC aligner, not ground truth.
* The 2.5 h sample did not trigger OOV fallbacks; that path is tested by unit
  tests and synthetic OOV cases, not by this benchmark.
* Not evaluated on the organisers' hidden test clips.
