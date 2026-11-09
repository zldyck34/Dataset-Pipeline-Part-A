# Model card: Bill-Cipher Part A data engine

Every model and API used to build the Part A dataset (PS §10 rules 1 and 2). None of
them is part of the submitted Part B system.

## Open-weight models

| Stage | Model | Used for | Licence |
| --- | --- | --- | --- |
| ASR | `bodhan-ai/indic-transcribe-core` (Canary-CTC) | Hindi verbatim transcript | TODO: confirm from model page |
| Forced alignment | `Harveenchadha/vakyansh-wav2vec2-hindi-him-4200` (wav2vec2 CTC, torchaudio `forced_align`) | Hindi word start/end times | TODO: confirm from model page |
| Punctuation | `ai4bharat/Cadence` (falls back to `ai4bharat/Cadence-Fast` when the full model is not available locally; the run log says which loaded) | Sentence-final punctuation and sentence splitting | TODO: confirm from model page |
| Machine translation | `ai4bharat/indictrans2-indic-en-1B` | Draft English translation | MIT (IndicTrans2), confirm |
| Word alignment | SimAlign with `bert-base-multilingual-cased` | Hindi–English alignment hint and candidate ranking | Apache-2.0 / MIT, confirm |
| TTS (synthetic Hindi, upstream) | `k2-fsa/OmniVoice` (zero-shot voice cloning) | Synthetic Hindi audio in `namang34/hindi-voice-cloning-s2st` | TODO: confirm; list reference-voice consent in data_card.md |

## Closed / paid APIs (declared per PS §10 rule 2)

| API | Model | Used for | Settings |
| --- | --- | --- | --- |
| NVIDIA NIM (`https://integrate.api.nvidia.com/v1`) | `nvidia/nemotron-3-ultra-550b-a55b` | LLM-1 entity / number correction of the NMT draft (`en_text`); LLM-2 streaming-friendly alternatives (`en_alt`) | temperature 1, thinking disabled, max 8192 tokens, 38 requests/min. Prompts: `src/t2t/prompt/`. Every response is archived in `outputs/llm_archive.jsonl` (keyed by a hash of the request) so translations can be rebuilt exactly. |
| Upstream text source of the synthetic set (`source.corpus` = `llm-written`) | Anthropic Claude | Writing the Hindi seed texts that OmniVoice spoke | Declare the model and dates used. |

No Sarvam API output is in the dataset at present. If any is added, it must stay in
the private repo (PS §10 rule 3).

## Pipeline settings that affect outputs

- Audio: 24 kHz mono PCM_16, anti-phase-safe downmix, −45 dBFS silence pre-filter.
- Staged mode keeps every phase under 5.1 GB VRAM.
- IndicTrans2: beam search, 5 beams, batches of 16 sentences.
- `translation_method`: `nmt+llm` when LLM-1 succeeded for every sentence of the
  record, otherwise `nmt` (raw IndicTrans2). `nmt` records are retried on the next run.
