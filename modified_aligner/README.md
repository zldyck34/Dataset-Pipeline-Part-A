# Fixed Hindi aligner — usage and reproduction

This folder is a standalone copy of the corrected Vakyansh Hindi aligner
(VAD onset/offset refinement, token-index word mapping, per-word OOV fallback).
The organisation's original aligner is still available in the repository root.



## Files

```
src/aligner/vakyansh.py      # public VakyanshAligner (load / align unchanged)
src/aligner/boundaries.py    # CTC spans -> word spans + VAD onset/offset
src/aligner/text.py          # Unicode normalisation, nukta variants, OOV logging
src/aligner/ctc.py           # torchaudio forced_align + fallback Viterbi
src/aligner/blank.py         # calibrated CTC blank
src/schema.py                # unchanged Alignment / WordSpan

eval/                        # measurement harness (not imported by the aligner)
tests/test_output_contract.py
FIX_REPORT.md                # measured before/after results
```

## Use

```python
from pathlib import Path
from src.aligner.vakyansh import VakyanshAligner
from src.schema import Transcript

aligner = VakyanshAligner(refinement="acoustic")   # default
aligner.load("cuda")
res = aligner.align(Path("clip.wav"), Transcript(text="नमस्ते दुनिया"))
for w in res.words:
    print(w.word, w.start, w.end, w.status)
print(res.status, res.diagnostics["vad_start_applied"],
      res.diagnostics["fallback_word_count"])
```

`refinement` choices: `none`, `separator` (legacy CTC-only), `acoustic`
(default). The public methods and the `Alignment` / `WordSpan` schema are
unchanged.

## Reproduce the 2.5 h comparison

The benchmark scripts expect the dataset manifest and a Hugging Face token in
`~/.hf_token_aligners`; the token is never printed or written by the scripts.

```bash
python eval/select_real_benchmark.py \
    --manifest data/manifest.jsonl --hours 2.5 \
    --ids-out eval/real_ids.json --meta-out eval/real_meta.csv

python eval/download_benchmark.py \
    --manifest data/manifest.jsonl --ids eval/real_ids.json \
    --out-dir data/real

python eval/run_real_compare.py --impl baseline --manifest data/manifest.jsonl \
    --audio-root data/real --ids eval/real_ids.json --device cuda \
    --out eval/real_baseline.jsonl

python eval/run_real_compare.py --impl final --manifest data/manifest.jsonl \
    --audio-root data/real --ids eval/real_ids.json --device cuda \
    --out eval/real_final.jsonl

python eval/eval_real.py --baseline eval/real_baseline.jsonl \
    --final eval/real_final.jsonl --manifest data/manifest.jsonl \
    --audio-root data/real --out eval/real_results.json

# optional independent CTC reference
pip install uroman
python eval/mms_fa_compare.py --baseline eval/real_baseline.jsonl \
    --final eval/real_final.jsonl --manifest data/manifest.jsonl \
    --audio-root data/real --out eval/mms_full.json
```

## Tests

```bash
VAKYANSH_MODEL_DIR=/path/to/vakyansh-snapshot pytest -q tests
```

The regression test asserts start MAE <= 20 ms and end MAE <= 15 ms on the
controlled 7-clip / 71-word set (measured: 14.2 ms / 8.6 ms).
