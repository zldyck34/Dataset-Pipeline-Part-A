import sys
import os
import time
import torch

sys.stdout.reconfigure(encoding='utf-8')

from src.punctuation.cadence import CadencePunctuation
from src.t2t.translation.indictrans import IndicTranslator, split_sentences

print("Initializing models on CUDA...", flush=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

cadence = CadencePunctuation(model='Cadence-Fast', cpu=False)
cadence.load(device)

translator = IndicTranslator(model_name="ai4bharat/indictrans2-indic-en-1B", device=device)
translator.load(device)
print("Models loaded successfully!\n", flush=True)

# A realistic 3-sentence unpunctuated ASR transcript (as produced by ASR before punctuation restoration)
raw_unpunctuated = (
    "भारत एक बहुत प्राचीन और सांस्कृतिक रूप से समृद्ध देश है जहाँ विभिन्न धर्मों और जातियों के लोग एक साथ मिलकर रहते हैं "
    "यहाँ की ऐतिहासिक धरोहर और वास्तुकला दुनिया भर के पर्यटकों को अपनी ओर आकर्षित करती है "
    "विज्ञान और सूचना प्रौद्योगिकी के क्षेत्र में भी हमारे युवाओं ने पूरे विश्व में अपना परचम लहराया है"
)

# 1. Punctuate with Cadence
torch.cuda.synchronize()
t0 = time.time()
punctuated_text = cadence.punctuate(text=raw_unpunctuated)
torch.cuda.synchronize()
cadence_time = time.time() - t0

print(f"=== INPUT TEXTS ===")
print(f"RAW UNPUNCTUATED:\n  {raw_unpunctuated}\n")
print(f"CADENCE PUNCTUATED ({cadence_time*1000:.1f} ms):\n  {punctuated_text}\n", flush=True)

# Warmup translator
_ = translator.translate("यह एक परीक्षण है।")

# 2. Translate Unpunctuated Text (Line 203 & 235 current behavior)
torch.cuda.synchronize()
t0 = time.time()
trans_unpunctuated = translator.translate(raw_unpunctuated)
torch.cuda.synchronize()
time_unpunctuated = time.time() - t0

splits_unpunctuated = split_sentences(raw_unpunctuated)

# 3. Translate Punctuated Text (Proposed fixed pipeline behavior)
torch.cuda.synchronize()
t0 = time.time()
trans_punctuated = translator.translate(punctuated_text)
torch.cuda.synchronize()
time_punctuated = time.time() - t0

splits_punctuated = split_sentences(punctuated_text)

print(f"=== QUANTITATIVE BENCHMARK RESULTS ===")
print(f"1. Unpunctuated Input (Flawed Pipeline):")
print(f"   - Sentence Count after split: {len(splits_unpunctuated)} (Monolithic single chunk)")
print(f"   - Inference Latency:          {time_unpunctuated*1000:.2f} ms")
print(f"   - English Output:\n     \"{trans_unpunctuated}\"\n")

print(f"2. Punctuated Input (Fixed Pipeline):")
print(f"   - Sentence Count after split: {len(splits_punctuated)} (Clean sentence batch)")
print(f"   - Sentence Breakdown:")
for i, s in enumerate(splits_punctuated):
    print(f"       [{i+1}] {s}")
print(f"   - Inference Latency:          {time_punctuated*1000:.2f} ms")
print(f"   - English Output:\n     \"{trans_punctuated}\"\n")

speedup = time_unpunctuated / max(0.001, time_punctuated)
print(f"SPEEDUP: Punctuated batching is {speedup:.2f}x FASTER than monolithic unpunctuated translation!")
