# Audit 05: Licences, hours accounting, reproducibility, submission readiness

**Summary**
1. The dataset is **0.358 h (1289.0 s, 100 clips)**. 20 Gram Vaani clips come from an **academic-use-only** corpus with no redistribution grant, and the clip→source-row mapping was **never recorded**, so §5.2 `source.source_file` cannot be filled. Both problems block the gate.
2. `scripts/rebuild.py` only re-serialises `archive/records/*.json`, and that archive is **stale**: `hi_punctuated` differs from `outputs/` in 100/100 records. Its "verification" cannot fail. No `manifest.jsonl`, `data_card.md`, `model_card.md`, HF link or report exist.
3. In good shape: `uv.lock` is committed, there are no hard-coded local paths in `src/`, and the work tree is clean. Still missing: HF model and dataset revisions are unpinned, the LLM runs at temperature=1, and there is no single documented end-to-end command.

Counts: GATE-FAIL 3 · HIGH 5 · MEDIUM 5 · LOW 4

## Evidence: sources, licences, hours
Where the clips came from: `scripts/fetch_hf_clips.py` TARGETS (HF streaming, `shuffle(seed=42, buffer_size=100)`, rows of 10–30 s kept whole).

| source | HF repo | licence (HF API, checked 2026-11-07) | clips | seconds | hours | native SR |
|---|---|---|---|---|---|---|
| indicvoices | ai4bharat/IndicVoices (`hindi`, train) | CC-BY-4.0, gated auto | 40 | 555.0 | 0.1542 | 16 k |
| gramvaani | Trelis/vistaar-hi-gramvaani-test (test) | `other` / gramvaani-asr-2022 (OpenSLR-118): "can be used freely for academic purposes, but permission for any commercial use… should be sought" | 20 | 232.6 | 0.0646 | 16 k |
| shrutilipi | ai4bharat/Shrutilipi (`hindi`, train) | CC-BY-4.0, gated auto | 20 | 247.5 | 0.0687 | 16 k |
| rasa | ai4bharat/Rasa (`Hindi`, train) | CC-BY-4.0, gated auto | 20 | 253.9 | 0.0705 | 48 k |
| **total** | | | 100 | 1289.0 | **0.3581** | |

- Rasa is **real human speech**: an expressive studio corpus recorded to *train* TTS, with 2 Hindi speakers (F 27.05 h, M 23.78 h). It is not TTS output, so it counts as real recordings (union of intervals), and `source.model`/`source.voice` do not apply. With only 2 speakers, `speaker_id` would be cheap to add.
- In all 100 manifest entries `slice_start=0` and `slice_end=duration`: no clip was cut from a longer row. The manifest durations match the WAV files to within 0.05 s, and the MD5s of the 100 WAVs are all distinct, so no duplicate clips are visible. Overlap within one source row is impossible (one clip per row). The real double-count risk is *two rows from the same long source recording*, and that cannot be checked because the row ids are unknown (G2).
- Clip length ranges from 10.0 to 26.21 s, under the 60 s limit.

## GATE-FAIL
**G1. Gram Vaani has no redistribution right.** The OpenSLR-118 and Trelis cards grant academic *use* only and say nothing about redistribution. Commercial use needs permission (contact@gramvaani.org). The rule is "Real recordings only from datasets whose licence allows redistribution" (§3). Also note the source is a public *test split* (Vistaar benchmark), which risks contaminating evaluation.
*Fix:* drop the 20 `gramvaani_*` clips, or get written permission from Gram Vaani and archive it. Replace them with CC-BY sources (more IndicVoices or Shrutilipi rows, or Kathbath, CC-BY-4.0).

**G2. Source traceability is missing, so `source.source_file`, `start` and `end` cannot be filled.** `fetch_hf_clips.py` writes only `clip, dataset, style, duration, slice_start, slice_end` (line ~170). No HF row id, `audio.path`, utterance id or dataset revision is stored. `prepare_test_clips.py` does store `source_file`, but it was not the script used: the manifest has no `source_file` key. "No source field may be empty" (§5.2), and unique hours must be the union over source files. Replaying the stream does not reliably recover rows either: `shuffle(buffer_size=100)` over a streamed dataset depends on shard order and dataset revision, and neither is pinned.
*Fix:* re-fetch with a fixed `revision=<sha>` and record, per clip, the `repo@revision`, split, config, row key (`audio.path` / utterance id / shard + index), the original file's duration, and start/end. Match the current 100 WAVs back to their rows by audio fingerprint (sha256 of the decoded PCM) if they must be kept. Emit `source: {corpus, source_file, start, end}` in manifest.jsonl and compute hours as the union per `source_file`.

**G3. No `dataset/manifest.jsonl` (§5.2) exists, and nothing generates one.** `src/schema.py` `ClipResult` is the internal per-clip JSON (`audio`, `duration`, `sentences`, `hi_words`, `translation_method`). It has no `id`, no `source{}` block and no `speaker_id`. No script writes JSONL; I grepped the repo for `manifest.jsonl`, `jsonl` and `hf_link` and found nothing.
*Fix:* add an export step that maps `outputs/*.json` plus the provenance from G2 into one JSONL line per record. Run the official `validate_part_a.py` on it (it is not on disk; get it from `part_a_validator_and_samples.zip`).

## HIGH
**H1. The rebuild archive is stale, so rebuilding does not reproduce the dataset.** `archive/records/*.json` was committed in cf04c94 (2026-11-04) and still has the old root-level `hi_punctuated` (100/100). Compared field by field against `outputs/`, every record differs in `sentences[0].hi_punctuated` (100/100). Example `gramvaani_001`: the archive's "शहर के लिए निकल। जब दोनो भाई, कुछ पैसा, बचत करके। …" against the current outputs' cleaner single-sentence text. The existing `rebuilt_outputs/` likewise differs from `outputs/` in all 100 records. `hi_text`, `en_text` and `hi_words` do match.
*Fix:* regenerate the archive from the final outputs, commit it, and make "archive == shipped manifest" a CI test.

**H2. `rebuild.py` verification is vacuous.** It mutates `arch_data["duration"]` and then compares the rebuilt JSON against that same mutated dict, so the result is always equal. It also counts `equivalent_count` (any mismatch) as PASS (`return (identical + equivalent) == total`). It never re-derives anything from audio except duration, it never writes manifest.jsonl, and the `audio` field still points to `outputs/preprocessed/...` while it writes to `rebuilt_outputs/preprocessed/`.
*Fix:* compare against the *shipped* manifest. Fail on any non-identical record. Optionally re-run the deterministic stages (preprocessing, CTC alignment on archived `hi_text`) and diff the word times within a tolerance, and checksum the preprocessed WAVs.

**H3. Source audio is not reproducible from the repo.** `data/` and `outputs/` are gitignored, which is correct for size. But the only route back to the audio is G2's unpinned streaming fetch, which needs gated-HF tokens and does not record revisions. §3 requires rebuilding "from source audio".
*Fix:* host the source WAVs (or 24 kHz clips) in the private HF dataset at a fixed commit, which hf_link.txt needs anyway. Have rebuild.py download them by that commit and verify sha256.

**H4. No data_card.md or model_card.md, and the closed API is undeclared.** No `*card*` file exists anywhere. The English targets come from the **NVIDIA NIM API, `nvidia/nemotron-3-ultra-550b-a55b`** (`src/t2t/llm/client.py:17-18`, `translation_method: "llm"` in every record). Closed or paid APIs are allowed only "if DECLARED".
*Fix:* write the cards. List every model with its HF id, revision and licence:
- bodhan-ai/indic-transcribe-core, under the Indic Open Model License.
- Harveenchadha/vakyansh-wav2vec2-hindi-him-4200.
- ARTPARK-IISc/whisper-large-v3-vaani-hindi (it produces `hi_text_whisper`).
- ai4bharat/Cadence (via `cadence-punctuation`).
- ai4bharat/indictrans2-indic-en-1B.
- NVIDIA Nemotron via the NIM API, with endpoint, prompt version, temperature and dates.

Also list each source licence, the attribution required by CC-BY, and any manual corrections.

**H5. Scale: 0.36 h is about 0.18 % of the 200 h cap.** That is far too small for meaningful training, and it is a weak story for the report's dataset statistics. Nothing in the code hard-blocks scaling: there are `--num-shards/--shard-id` and `--staged` modes. But `fetch_hf_clips.py` hard-codes `needed` counts (40/20/20/20), drops rows shorter than 10 s, and loses provenance. The LLM path is rate-limited to 38 req/min (`config.yaml`), so translation throughput caps at roughly 2,300 sentences an hour.
*Fix:* fix G2 first, then fetch by hour budget per source. Plan the LLM budget, for example with IndicTrans2 as the primary and the LLM only for refinement. (The separate `OneDrive\Desktop\INTER IIT SARVAM\` folder holds other pipeline notebooks and zips such as `asr-hi.zip` and `Mr-Meeseks.zip`. I did not audit it, but if it has a larger-scale fetcher it should be merged into `code/`.)

## MEDIUM
**M1. LLM non-determinism is handled only by replay.** `client.py:77` uses `temperature: 1` with no seed, so re-running T2T will not reproduce `en_text`. That is acceptable under §3 *only if* the archived translations are the shipped ones. Today they are (`en_text` matches 100/100), but see H1.
*Fix:* set temperature 0 (or a low value) with a seed where the API allows. Store the raw LLM responses, prompt hash and model id per sentence in the archive. Document that rebuild replays them.

**M2. Model revisions are not pinned.** There is no `revision=` anywhere in `src/` or `scripts/`. `download_models.py` calls `snapshot_download` without a revision. IndicTrans2 and Cadence load from HF at runtime, and IndicTrans2 uses `trust_remote_code=True`, so upstream code changes would run silently. `uv.lock` pins Python packages, which is good. `pyproject` uses the torch `cu130` index, which needs CUDA 13 wheels on any other machine.
*Fix:* pin a commit sha for each HF model in `config.yaml` and pass it through. Record the GPU, driver and torch version in model_card.md, because the fp16/bf16 batched outputs (Cadence bf16, IndicTrans2 batch 16) depend on the hardware.

**M3. No single documented rebuild command.** README documents the commands separately: `download_models.py` (which omits the whisper model; that one comes from `download_whisper.py`), `fetch_hf_clips.py` (not in README), `bill-cipher ...`, and `rebuild.py`. `CLAUDE.md` uses yet another form (`-m src.cli --input-dir`). Nothing ties them together or produces manifest.jsonl.
*Fix:* add one entry point, for example `uv run python scripts/build_dataset.py --from-archive` (fetch pinned audio → preprocess → replay archive → export JSONL → validate), and document it as the reproduction command.

**M4. The ASR licence has conditions on Output that the cards must carry.** The Indic Open Model License (`models/indic-transcribe-core/Bodhan_AI_Open_Model_License.md`) defines Output as including transcriptions. A model "trained substantially on Output" counts as a Derivative (§0), which must carry the same licence when made available (§5). The attribution "Built with [Model Name] from Bodhan AI / AI4Bharat." is also required (§2).
*Fix:* declare this in the data card and model card, and check whether the downstream S2ST model would inherit the licence.

**M5. Shrutilipi has residual upstream rights.** It is CC-BY-4.0 from AI4Bharat, but the audio is All India Radio news (Prasar Bharati) content.
*Fix:* attribute it, note the upstream origin in data_card.md, and keep CC-BY attribution for IndicVoices, Shrutilipi and Rasa (author, licence link, changes made: resampling to 24 kHz).

## LOW
**L1. Studio files are excluded from git without notice.** `scripts/serve_studio.py`, `generate_player.py`, `serve_player.py` and `player.html` are excluded via `.git/info/exclude`, not `.gitignore`. Yet `CLAUDE.md` and README tell users to run `serve_studio.py`, so a `code/` ZIP built from git will not contain them.
*Fix:* commit them, or remove the references.

**L2. A test-split source is used as training data.** Gram Vaani rows come from the Vistaar *test* split. Even with permission, avoid evaluation leakage (see G1).

**L3. The code has no hard-coded paths, but the archive does.** Grepping `src/`, `scripts/`, `tests/` and `config.yaml` for `C:\`, `.gemini`, `Users/naman`, `D:\` and `OneDrive` found nothing. Paths are repo-relative. The `audio` field (`outputs/preprocessed/x.wav`) is relative, but it points to a gitignored folder.
*Fix:* in manifest.jsonl, use paths relative to the HF dataset root.

**L4. The test count in CLAUDE.md is stale.** It says "56 tests". The `tests/` directory has 50 `def test` functions (parametrisation may account for the difference). The work tree is clean on `master`. `.mcp.json` is committed but holds no secrets. `.env` is ignored.

## Submission ZIP readiness
| required item | status |
|---|---|
| report/<IIT>_midterm_report.pdf | **missing** |
| code/ | the repo exists; L1 files excluded; no build-manifest script |
| dataset/manifest.jsonl | **missing** (G3) |
| dataset/hf_link.txt (private HF URL + commit) | **missing**: no HF dataset repo is referenced anywhere in the code or docs |
| data_card.md / model_card.md | **missing** (H4) |
