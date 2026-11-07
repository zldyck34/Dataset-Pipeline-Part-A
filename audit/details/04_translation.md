# 04 — Sentence-level English translations (audit)

**Summary.**
1. All 100 clips have a single `sentences[]` entry; 43 clips hold 2–8 Hindi sentences, and in 38 of them `en_text` merges those sentences into fewer English sentences (39 for `en_alt[0]`). So the data is clip-level, not sentence-level, and the questions in 6 clips lose their "?".
2. Numbers, lakh/crore and phone digits are clean in every field. Meaning is good on the read-speech sources (shrutilipi 4.6/5, rasa 4.4/5) and weak on gramvaani (2.9/5) and IndicVoices (3.7/5). The weak ones contain hallucinated completions of cut-off Hindi, omissions, one entity mistranslation, and ungrammatical "monotonic" targets.
3. The stored `en_text` is not what the current IndicTrans2 step produces, and nothing records where it came from. The only automated check (`passes_basic_checks`) does nothing on this data, and the NVIDIA Nemotron API is not declared anywhere (there is no model_card/data_card).

Method: I read all 100 records by hand (Hindi `hi_punctuated`, `en_text`, both `en_alt`), plus scripted checks (`work_translation/checks.py`, `scores.py`). No models or APIs were called.

## Counts at a glance
| Check | Result |
|---|---|
| Clips / sentence entries | 100 / 100 (one entry per clip, every clip) |
| Clips with ≥2 Hindi sentences | 43 (up to 8: indicvoices_011) |
| …where `en_text` has fewer sentences than the Hindi | 38 (boundaries kept only in gramvaani_008, 019, indicvoices_023, rasa_017, gramvaani_013 en_text) |
| `en_alt` length | exactly 2 in all 100 (the prompt asks for 3); none empty; no duplicates |
| `en_text` ∈ `en_alt` | 0/100 |
| `translation_method` | "llm" in all 100 |
| Devanagari left in English | 0 |
| Digits in English | 0 (all numbers written in words, consistent with the Hindi) |
| million/billion conversions | 0; lakh/crore kept (shrutilipi_015) |
| Question mark lost (Hindi has "?", English has none) | 6 clips × all 3 fields: gramvaani_009, gramvaani_016, indicvoices_011 (3 "?"), indicvoices_020, indicvoices_037, indicvoices_040 |
| No sentence-final punctuation | 5 clips × all 3 fields: gramvaani_006, indicvoices_030, 034, 038, 040 |
| TTS-unsafe symbols | gramvaani_001 en_text "[going back]"; shrutilipi_012 "I&B" in all 3 fields |

## Score distribution (1–5, my judgement; 5 = faithful and fluent)
| Field | 5 | 4 | 3 | 2 | 1 | mean |
|---|---|---|---|---|---|---|
| en_text | 32 | 36 | 17 | 12 | 3 | 3.82 |
| en_alt[0] (top-ranked) | 38 | 31 | 16 | 13 | 2 | 3.90 |

By source (en_text / en_alt[0]): gramvaani 2.90/2.85, indicvoices 3.65/3.68, rasa 4.35/4.45, shrutilipi 4.55/4.85. Most low scores come from cut-off or garbled ASR Hindi (see auditors 01/02). The translator still made up or invented content on top of that input.

## Findings

### GATE-FAIL
**G1. Paid closed API used to build data but not declared.** `src/t2t/llm/client.py` sets `DEFAULT_GEN_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"` at `https://integrate.api.nvidia.com/v1`. All 100 records have `translation_method: "llm"`, and all 200 `en_alt` strings come from this API. The repo has no model_card.md or data_card.md, and README/CLAUDE.md never mention Nemotron or NVIDIA NIM (README only says "LLM candidate generation", with `openai` listed as an optional package). The rules require closed or paid APIs to be declared, so as things stand this is a rules violation. *Fix:* add data_card.md and model_card.md naming IndicTrans2-indic-en-1B and Nemotron-3-Ultra (endpoint, temperature=1, `enable_thinking=False`, prompt file and hash, run date). Also store a per-record `en_alt` provenance field, or keep it in the archive.

### HIGH
**H1. Clip-level, not sentence-level, translations.** There is one `sentences[]` entry per clip even where the Hindi has several sentences, and `hi_start`/`hi_end` span the whole clip. English merges the boundaries with commas or semicolons. Examples:
- indicvoices_011 has 8 Hindi sentences, 3 of them questions ("बड़ों को सम्मान कैसे करना चाहिए? छोटों का कैसे करना चाहिए? …"). The English is a single sentence: "How to respect elders, how to treat younger ones, we explain to them; …".
- gramvaani_015: "…कोई रास्ता नहीं गया है। वहाँ पर बहुत झाड़ जरूर रहता है। इसीलिए…" becomes "…has not yet been made, there are many bushes over there for sure, so I wish…".

This breaks the system prompt's own Rule 2a ("Keep each Hindi sentence as its own English sentence"). For streaming S2ST it removes the sentence-level timing anchors. *Fix:* split `hi_punctuated` on `।?!` into separate `sentences[]` entries, using the word times for `hi_start`/`hi_end`. Translate each sentence on its own, or translate the whole clip and keep a 1:1 sentence mapping that is checked by counting terminal punctuation.

**H2. Sentence merges change meaning.**
- indicvoices_018: "मैंने अपने मम्मी से सीखे थे। कभी-कभी भी गलती हो जाता है तो गलती का माफ़ भी कर देता हूँ।" becomes "I learnt from my mother that if a mistake happens at times, I forgive that mistake." She learnt idol-making from her mother. The forgiving is a separate statement.
- gramvaani_009: the question "…कौन से बच्चा हमारे देश का कर्णधार होगा?" is folded into a statement: "Which child of ours will become the country's captain is a matter of birth".
- gramvaani_012: the final "कौन जानता है।" is moved to the front. A0 "Who knows the number of baby-takers" makes it the object.
- gramvaani_010 A0: "सभी जगह" is moved across the sentence boundary ("Corruption has turned into etiquette everywhere").

*Fix:* the per-sentence translation from H1, plus a check that the counts of "?" and of sentences match.

**H3. Hallucinated completions of cut-off Hindi.**
- gramvaani_014: "…सरकार ने महिलाओं के प्रति।" becomes "…the government has taken a stand towards women" (all 3 fields; "taken a stand" is invented).
- indicvoices_014: "…कोई भी लक कोई भी हानिकारक।" becomes "any lump in their body is harmful" ("lump" is invented from the fragment "लक").
- indicvoices_027: "using Hindi … language" is supplied.
- gramvaani_001: en_text adds "[going back]".

*Fix:* tell the prompt to leave fragments unfinished (e.g. "towards women,"), drop brackets, and check for added content words (see M3).

**H4. Omissions.**
- indicvoices_006: the final clause "बोलता है कि नहीं हमारा ज़मीन है" (he says no, it's our land) is missing from en_text and both alts. "पुलिस के बारे में बोले" is also rendered as "regarding the police said".
- gramvaani_020: "कि मैं मैं कुछ भी कर सकती हूँ" (that I, I can do anything) is missing from all 3 fields.

*Fix:* a back-translation or alignment-coverage check. Flag any record where more than about 15% of Hindi content tokens have no alignment link (SimAlign is already loaded for the tau score).

**H5. Entity / KPI mistranslation.**
- indicvoices_021: "…जिनका नाम मुंबई में बम बम विस्फोट।" becomes "whose name is Bomb Bomb Blast in Mumbai" in all 3 fields. It should be "…whose name [came up] in the Mumbai bomb, bomb blast".
- shrutilipi_012: "सूचना और प्रसारण मंत्री" becomes "I&B Minister" in all 3 fields. That is an abbreviation not in the source, and "&" breaks TTS. It should be "Information and Broadcasting Minister".
- gramvaani_008: the name "शांति क्लब" is translated as "Peace Club"; it should be "Shanti Club".
- shrutilipi_018 alts use "PIL" for "जनहित याचिका". The source spells nothing out, so "public interest litigation" is correct.

*Fix:* an entity-consistency pass (NER or a transliteration lexicon) and a rule against translating proper names.

**H6. `en_text` provenance is not reproducible.** `outputs/translation_comparison.json` (10 clips) shows the current IndicTrans2 output on the punctuated Hindi. That output differs from the stored `en_text` (stored there as `reference_english`). For indicvoices_002, IndicTrans2 gives two sentences ("…I wouldn't be able to talk so much. I can't open up…"), while `en_text` is a single merged sentence with different wording. rasa_016 `en_text` ("…crossed and six wickets by victory achieved.") is not output IndicTrans2 would plausibly produce. The pipeline sets `en_text = IndicTrans2 output`, so re-running would not reproduce the archive. *Fix:* record which system produced `en_text` and archive the raw IndicTrans2 output separately. If an LLM rewrote `en_text`, declare it (G1).

**H7. Ungrammatical "monotonic" targets: the model would learn to speak broken English.**
- rasa_016 en_text: "India today against Australia in the second ODI match the host team's two hundred ninety-eight score with four balls remaining crossed and six wickets by victory achieved."
- indicvoices_009 A1: "…then police also that same man to said that no, land then this sister's is, why you forcibly doing are."
- indicvoices_040 en_text: "my username Priya Sharma Priya Sharma is and phone number … is, how to change it".
- rasa_015 A0: "…seven point eight degrees Celsius minimum temperature was."
- indicvoices_031 A0: "The country is also recognized as the major locations…".

This comes from ranking purely by Kendall tau, with no fluency gate. *Fix:* keep a candidate only if an LM-perplexity or grammaticality score and a faithfulness check both pass. Then rank by tau, or by tau × fluency. Never ship a field you would not want spoken.

### MEDIUM
**M1. Which field is the training target is undefined.** README says `en_text` is the "Primary monotonic English translation", but `en_text` is the IndicTrans2 base, and the monotonic outputs live in `en_alt` (ranked best-first by tau). `en_alt[0]` scored slightly better (3.90 vs 3.82), but it is the field with the garbling in H7. *Fix:* state it in the data card, e.g. "target = `en_text`; `en_alt` = optional monotonic variants", or promote a validated `en_alt[0]`.

**M2. Questions and sentence type lost** in 6 clips (see the table). indicvoices_020 "…खोजने में मेरी सहायता कर सकते हैं?" becomes "Can you help me find a suitable P-M-K-V-Y course, I want to enroll…" with no "?". indicvoices_040 "मैं इसे कैसे बदल सकता हूँ?" becomes "how to change it". *Fix:* reject a candidate if its "?" count is below the Hindi count.

**M3. The quality check in code does almost nothing.** `passes_basic_checks` (`src/t2t/llm/generator.py`) only (a) checks that each Hindi digit run `\d+` appears in the candidate, and (b) requires a word-count ratio of 0.7–1.5 against `en_txt`. All the Hindi here writes numbers as words, so (a) never fires on any of the 100 clips. It is also a substring test ("5" matches "15"), and it ignores Devanagari digits. It is only applied to LLM candidates, never to `en_text`. It has no entity, lakh/crore, number-word, negation (नहीं/न/मत → not/no/never), question, Devanagari-leak, TTS-symbol, sentence-count or back-translation check. Also, in `pipeline.run_pipeline` the line `cands = [c for c in raw_cands]` filters nothing. *Fix:* add a validator that maps Hindi number words to values and compares them with the English number words, checks lakh/crore/rupees, negation parity, "?" parity, sentence count, `[ऀ-ॿ]`, `[&/()\[\]]`, a length ratio against the Hindi, and named-entity transliteration. Run it on every field, write the failures to a report, and send them for manual review.

**M4. Prompt defects that bias the data.**
- The system prompt's few-shot example renders "100 लाख करोड़ रुपए से 65 सौ प्रोजेक्ट्स" as "100 crore worth of 65 hundred projects". That drops "lakh" (and "rupees") in the very example that teaches number fidelity.
- The output schema is stated three ways: `candidate_1..3`, `en_txt`/`en`, and in the user message `{"candidates": [...]}`.
- There are two rules numbered "RULE 3".
- Rule 3 (dashed abbreviations) is applied inconsistently: "ओ टी पी" → "OTP" (indicvoices_029), but "पी एम के वी वाई" → "P-M-K-V-Y".
- It asks for 3 candidates, but every record has exactly 2. Either one candidate is always filtered out or the third is dropped somewhere, and nothing logs why.

*Fix:* correct the example, use one schema, and log rejected candidates with the reason.

**M5. ASR errors carried straight into the English (translator fidelity is fine, the target is wrong).**
- indicvoices_001: "बे प्रोस्वेरा प्लस" becomes "Bay Prosvera Plus" (should be Prospera Place).
- shrutilipi_018: "Varia Institute" vs shrutilipi_016 "Wadia Institute". The same entity is spelled differently.
- gramvaani_020: "Bihar Mobile Waale" (should be Vani).
- gramvaani_006: "बाइटिंग"/"दसने" become "biting"/"tenning" (should be meeting / snake bite).

*Fix:* correct the Hindi first (auditor 01). Then add an entity gazetteer check across clips.

**M6. Messy fragments sent to the model as targets.** gramvaani_006, 007 ("the government dies for BPL poor people"), 016 and 017 ("four guilty four it becomes") are untranslatable because the Hindi is ASR word salad. *Fix:* filter the clip out, or re-transcribe it. Do not train S2ST on it.

### LOW
**L1.** 5 clips have no final punctuation in any field (gramvaani_006, indicvoices_030, 034, 038, 040), although the rules want sentence-final punctuation and the prompt's Rule 6 asks for it.
**L2.** Repetitions are dropped or changed. indicvoices_003 turns 4× "अन्य" into 3× "other". This is allowed, since disfluencies are not scored, but it is inconsistent with the prompt's Rule 6.
**L3.** Small entity and spelling inconsistencies: "चंद्रमा ऋषि आश्रम" becomes "Chandra Rishi Ashram" (indicvoices_025, 031); "दुर्भाषा" becomes "Durbhasha" (likely Durvasa); "K-M Joseph" is dashed although it is a person's initials.
**L4.** shrutilipi_013 en_text attaches "Under the National Food Security Programme…" to the recipients. That suggests the distribution happens under that scheme, when the Hindi says these people are *not covered* by it. A0 is correct.

## What is correct (no action needed)
- Numbers are exact in all fields. Examples: indicvoices_029 phone "six nine eight five seven seven two four one six five"; indicvoices_040 "five four five five one seven zero five four five"; indicvoices_024 "sixteen hundred sixty-five CE"; rasa_015 has all 8 decimal temperatures right; rasa_016 "two hundred ninety-eight", "four balls", "six wickets"; shrutilipi_015 "eight crore … eight lakh tonnes"; shrutilipi_013 "one kilogram … May and June".
- Negations are kept everywhere I checked, e.g. rasa_003 "never could reach", shrutilipi_016 "तो नहीं बन रही" → "if a lake is forming", and rasa_014 (the 2 women vs 3 men + 1 woman contrast).
- No Devanagari leaks into the English, and no answer was given in place of a translation.

## 10 worst clips (en_text / best en_alt score), with suggested English
| Clip | Score | Reason | Suggested English |
|---|---|---|---|
| indicvoices_021 | 1/1 | entity meaning inverted | "They are here, residents of Sarai Mir, Sarai Mir district of Azamgarh, whose name, in the Mumbai bomb, bomb blast," |
| gramvaani_006 | 1/1 | word salad, no punctuation | "So whatever it is, the old panchayat building, total, total, we hold meetings in it, and in the rainy season water gets in, and there are biting creatures too. If something bites while sitting, then people's" |
| rasa_016 | 1/2 | ungrammatical target | "India today, against Australia in the second ODI, chased the host team's score of two hundred ninety-eight with four balls remaining and won by six wickets." |
| indicvoices_006 | 2/2 | final clause omitted; "regarding the police" | "…we went to the police station, and told the police, brother, look, they have built a house on our land, and he says no, it's our land." |
| gramvaani_014 | 2/2 | made-up ending | "The problem will be heard, and women can understand women's problems. Keeping this idea in mind, the government, towards women," |
| indicvoices_014 | 2/2 | made-up "lump" | "Care should be taken, and from time to time those people should also eat, because in their body any, any harmful" |
| gramvaani_020 | 2/2 | clause omitted, merged | "From these, clearly, I keep waiting very eagerly, that I, I can do anything. I will listen to the episode, Bihar Mobile Vani." |
| indicvoices_018 | 2/2 | boundary merge changes meaning | "…I told him that a Ganesha idol has to be made. I had learnt it from my mother. Sometimes mistakes happen too, and then I forgive the mistake." |
| gramvaani_009 | 2/2 | question lost and folded | "…which child will be the helmsman of our country? It is a matter of birth that after six years, children are sent to work, from people's kitchens…" |
| gramvaani_007 | 2/2 | "government dies" | "When it can do nothing, then better than this, the government, for the BPL poor, at ward, panchayat, village, block and district level, dying" (Hindi itself is broken; better to drop the clip) |

Runners-up: indicvoices_040 (question and grammar), gramvaani_012 (reordered "who knows"), indicvoices_009 A1 (garbled), shrutilipi_012 ("I&B").
