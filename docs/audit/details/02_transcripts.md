# 02 — Verbatim Hindi transcripts audit

**Summary.** The 100 `hi_punctuated` transcripts pass every mechanical rule I checked: no Latin, no digits, none empty, every sentence ends in । or ?, and the words match `hi_text` and `hi_words` one-to-one (with one hyphen caveat).
Accuracy is the weak point. About 10 GramVaani/IndicVoices clips have clearly misrecognised words or nonsense, including an 11-digit phone number. Nothing on disk to compute a true WER against, and the pipeline has no automated transcript QC gate.
Cross-ASR disagreement (vs `hi_text_whisper`): median WER 0.18 (normalised); 28 clips >0.30, 11 >0.50. Most extreme cases are Whisper hallucination loops, not primary-ASR errors.

Scripts and data: `work_transcripts/analyze.py`, `work_transcripts/nwer.py`, `work_transcripts/rows.json`.

## Rule checks (all 100 records, `sentences[0]`)
| Check | hi_text | hi_punctuated |
|---|---|---|
| Empty | 0 | 0 |
| Latin letters A–Z/a–z | 0 | 0 |
| Digits 0-9 / ०-९ | 0 | 0 |
| Clip ends with । ? ! . ॥ | n/a | 100/100 |
| Each internal sentence ends with terminator | n/a | 159 sentences, all terminated (split on ।?!॥) |
| Brackets / noise tags / other symbols | 0 | only `,` (122), `?` (9), `-` (21 in 17 clips) |
| Root-level `hi_punctuated` | — | 0 (correctly nested) |
| Words(hi_punctuated) == words(hi_text) | — | 100/100 (punctuation and hyphen stripped) |
| hi_words == transcript tokens | 100/100 (same count, same order, no missing timings) | |
| Uniform-timeline aligner fallback detected | 0 | |
| Phrase loops in primary ASR (3-gram ≥3×) | 2, both genuine speech: rasa_015 (temperature list), indicvoices_018 (dialect filler "जौन बा कि") | |

## Findings

### GATE-FAIL
None found in my area. Transcripts as they stand meet the §3 writing rules.

### HIGH
**H1. Misrecognised or nonsense words in real-speech clips (accuracy is scored at mid-term).** Ten worst, judged by reading the primary transcript (cross-ASR WER in brackets):
1. indicvoices_029 [0.09]: "फ़ोन नंबर छः नौ आठ पाँच सात **सात** दो चार एक छः पाँच" has 11 digits, so not a valid phone number. Whisper has 10 digits with a single "सात". A phone number is a KPI item.
2. gramvaani_002 [0.36]: "आज कल आषाढ़ शरफ कहते हैं … शरफों ने मेरा समय समय नष्ट" makes no sense. Whisper's "अच्चाई चरस" also differs.
3. gramvaani_017 [0.27]: "अब प्रकृति आत्मा मानव जीवन में चार दोषी चार होना पड़ता है" is ungrammatical nonsense.
4. indicvoices_001 [0.0]: "बे प्रोस्वेरा प्लस में केलोना ब्रिटिश कोलंबिया…" Only 1.13 words/s over 11.5 s, the slowest clip, and the first phrase is unintelligible. Both ASRs agree, so it needs a listen.
5. gramvaani_006 [0.31]: "बाइटिंग चलाते हैं", "दसने का वाला भी है। कहीं बैठे समय दस जाएगा". Probably डसने/डस (snake bite) and मीटिंग, so misrecognised.
6. gramvaani_020 [0.27]: "मैं कुछ भी कर सकती हूँ। एपिसोड सुनूँगा बिहार मोबाइल वाले". The speaker's gender flips within the clip and "वाले" should be "वाणी".
7. gramvaani_011: "चर्च में राधो राई।" Probably "चर्चा में …" plus a mangled sign-off name. Compare "राधू राय" in gramvaani_003.
8. indicvoices_028: "उसमें हमको थूकने जाकर … बजाते हैं शंख को". Likely "फूँकने" (blowing a conch); "spitting" is wrong.
9. gramvaani_015 [0.69]: "नीचे उतरने का अभी तक कोई रास्ता नहीं गया है" (probably बनाया). The ASRs disagree heavily.
10. gramvaani_003 [0.68], gramvaani_005 [0.75]: name list ("फर्तेश्वर महतो … गुलाम") and "जरी कुटी". Both ASRs disagree on most proper nouns.
Also suspicious: indicvoices_008 "ब्रश भोजन कराते हैं", indicvoices_017 "एक बीत जो है", gramvaani_016 "यदि वही मोबाइल से भी जाए".
By source, GramVaani is the noisiest (normalised cross-WER median 0.33). Shrutilipi (0.10) and Rasa (0.11, excluding Whisper loops) read cleanly.
*Fix:* listen to and hand-correct (manual correction is allowed) every clip with cross-WER >0.3 (28 clips) and all GramVaani clips. For numbers, apply a digit-count sanity rule (Indian mobile numbers have 10 digits). Record a `transcript_reviewed` flag.

**H2. No ground-truth references on disk, and no traceability to them.** `scripts/fetch_hf_clips.py` streams IndicVoices, Trelis/vistaar-hi-gramvaani-test, Shrutilipi and Rasa. It saves only audio plus `{clip, dataset, style, duration, slice_start, slice_end}` and discards each sample's reference text and source id. The HF cache holds only README files for these datasets (Lahaja and skesiraju/Shrutilipi shards are cached but unused). `archive/records/` has the same ASR `hi_text` (identical in 100/100), not references. So **WER vs ground truth cannot be computed**, and the report cannot claim measured transcript accuracy. All manifest entries have `slice_start=0`, so the clips are whole source utterances, and their official human transcripts exist upstream.
*Fix:* re-fetch with the same seed and store `source_id` plus the reference `text` per clip. Compute WER/CER per source and report it. Use the human references directly (after digit→word and Latin→Devanagari normalisation) where the licence allows, which also supplies the §5.2 `source.source_file`.

**H3. No automated transcript QC gate in the pipeline.** What exists:
- ASR loop guard in `src/asr/indic_transcribe.py:195` (`_repetition` >0.5 over ≥20 words, then re-split or `_collapse_repeats`).
- Aligner word-count reconciliation in `src/aligner/vakyansh.py:71`. It falls back to a *uniform timeline* with only a warning and no flag in the record.
- Sentence splitting for MT in `src/t2t/translation/indictrans.py:45`.

What is missing:
- No check for Latin, digits, final punctuation or empty text in any output path.
- `src/punctuation/cadence.py` returns raw model output and never enforces a final ।. Today's 100/100 pass is luck.
- No ASR confidence or logprob is stored, and no cross-ASR WER filter even though Whisper runs.
- `src/asr2/normalizer.py:23` `to_devanagari_numerals` converts 0-9 to **०-९**, which still breaks the "numbers as words" rule if that path is ever used (tests in `tests/test_asr2.py:12` assert the violation).

*Fix:* add `scripts/validate_transcripts.py` that runs on every rebuild and fails on any Latin, digit, missing terminator, word mismatch with hi_words, hyphen-space or uniform-fallback flag. Append "।" when Cadence omits it. Replace `to_devanagari_numerals` with num-to-words (e.g. `num2words(lang='hi')`). Store `asr_xwer` per clip.

### MEDIUM
**M1. Hyphen followed by a space: Cadence inserts `-` inside compounds (17 clips, 21 cases).** Examples: gramvaani_001 "माता- पिता", indicvoices_003 "समय- समय" ×2, indicvoices_018 "साफ- सफाई / पूजा- पाठ / कभी- कभी", shrutilipi_016 "भू- विज्ञान". Others affected: gramvaani_019, indicvoices_007/014/015/019/023/025/034/039, rasa_002/004/007/019. A whitespace tokenizer then produces "माता-", which does not equal the `hi_words` entry "माता", so a strict validator would see words without timing.
*Fix:* post-process `re.sub(r"(\S)-\s+(\S)", r"\1-\2")`, or drop the hyphen, so the transcript keeps the two words exactly as `hi_words` has them ("माता पिता").

**M2. Wrong sentence breaks from Cadence.** rasa_017 "दूरदर्शन के डी। डी साइंस" splits the abbreviation डी डी. shrutilipi_005 "दैनिक प्रभात खबर। रांची एक्सप्रेस और हिन्दुस्तान ने…" breaks a list item off as its own sentence. These boundaries feed the sentence split for MT and streaming S2ST.
*Fix:* never break after a single-akshara token or inside a list. Hand-check the 43 clips with 2 or more sentences.

**M3. Several Hindi sentences sit inside one `sentences[]` entry.** 43/100 clips hold 2–8 terminated sentences (one clip has 8) in a single `sentences[0]` with a single `hi_start/hi_end/en_text`. The rules ask for sentence-level translations, so each Hindi sentence should be its own entry with its own times and en_text. (Raised for the schema and translation auditors.)

**M4. `hi_text_whisper` holds junk.** rasa_001 has "इसाल इसाल … इ इ इ …" plus U+FFFD replacement characters (cross-WER 8.6). rasa_015 has "ती ती ती …" plus U+FFFD (cross-WER 2.5). rasa_011, rasa_016 and indicvoices_012 also loop.
*Fix:* keep this field out of `manifest.jsonl`, or blank it when it loops; use it only as a QC signal.

**M5. Clips start and end mid-sentence, and the punctuation hides it.** Examples: gramvaani_009 starts "की कौन से बच्चा…", indicvoices_003 starts "के अंग भोजन…", indicvoices_005 ends "इसके लिए हमें।", and gramvaani_001 ends "दूसरी बार जब घर।". Fragments get a । although they are not sentences, so translations of them are guesses.
*Fix:* note it in the report as a failure mode, or trim to clause boundaries using the aligner's word times.

### LOW
**L1. Number spelling is inconsistent.** indicvoices_029 uses "छः" while rasa_015, rasa_016 and others use "छह". indicvoices_040 has "जीरो", which is acceptable as spoken but inconsistent with "शून्य".
*Fix:* normalise to one form in a lexicon pass.

**L2. Minor orthography.** "दोनो" (gramvaani_001), "की" used for "कि" (gramvaani_002 "अच्छा हुआ की", gramvaani_009, gramvaani_019), "अधिकारियो" (gramvaani_004).
*Fix:* optional spelling pass; not scored if the audio supports it.

**L3. `archive/records` differs from `outputs/`.** `hi_punctuated` differs in 100/100 records: the archive holds an older comma-heavy Cadence output. `hi_text` matches in all 100. This affects reproducibility claims (see the reproducibility auditor).

## Counts
GATE-FAIL 0 · HIGH 3 · MEDIUM 5 · LOW 3
