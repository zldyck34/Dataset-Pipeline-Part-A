import sys
import os
import re
import time
import string
import threading
from typing import List

sys.stdout.reconfigure(encoding='utf-8')

import torch
from src.punctuation.cadence import CadencePunctuation
from src.t2t.translation.indictrans import IndicTranslator, split_sentences
from src.t2t.translation.processor import IndicProcessor

def clean_words(s):
    punct_chars = string.punctuation + "।॥“”‘’…—–"
    cleaned = "".join(c if c not in punct_chars else " " for c in s)
    return [w for w in cleaned.split() if w]

def run_cadence_tests():
    print("=" * 70)
    print("PART 1: CADENCE VOCABULARY PRESERVATION & ALIGNMENT AUDIT")
    print("=" * 70)
    
    cp = CadencePunctuation(model='Cadence-Fast', cpu=False)
    cp.load('cuda' if torch.cuda.is_available() else 'cpu')
    
    test_cases = [
        ("Pure Hindi Short", "आज मौसम बहुत अच्छा है"),
        ("Pure Hindi Compound", "भारत एक विशाल देश है और यहाँ अनेक भाषाएँ बोली जाती हैं"),
        ("Single word", "धन्यवाद"),
        ("Single word English", "Welcome"),
        ("Empty string", ""),
        ("Whitespace only", "   \t\n  "),
        ("Numerals & Currency", "इसकी कीमत 450 रुपये और 50 पैसे है"),
        ("Decimals & Math", "पाई का मान 3.14159 होता है"),
        ("Phone Number", "मेरा फोन नंबर 9876543210 है"),
        ("English Code-Switching", "हम कल meeting में new project present करेंगे"),
        ("Acronyms", "ISRO और DRDO भारत की प्रमुख संस्थाएं हैं"),
        ("Social Handles/URLs", "आप मुझे contact@sarvam.ai पर ईमेल करें"),
        ("Emojis", "बहुत बढ़िया काम किया 👍 🎉"),
        ("Pre-existing Punctuation", "क्या आप तैयार हैं? हाँ, मैं तैयार हूँ।"),
        ("Redundant Punctuation", "अरे वाह!! क्या बात है??"),
        ("Mixed Hindi-English Punct", "Hello world. यह एक test है!"),
    ]
    
    preserved_count = 0
    total_valid = 0
    
    for name, text in test_cases:
        punctuated = cp.punctuate(text=text)
        src_words = clean_words(text)
        punct_words = clean_words(punctuated)
        
        is_exact = (src_words == punct_words)
        if src_words:
            total_valid += 1
            if is_exact:
                preserved_count += 1
                
        print(f"\n[{name}]")
        print(f"  Input:      {text}")
        print(f"  Punctuated: {punctuated}")
        print(f"  Preserved:  {is_exact} (src={len(src_words)}, punct={len(punct_words)})")
        if not is_exact:
            print(f"  MISMATCH -> src: {src_words} vs punct: {punct_words}")

    print(f"\nVocabulary Preservation Rate: {preserved_count}/{total_valid} ({preserved_count/max(1,total_valid)*100:.1f}%)")

def run_pipeline_t2t_comparison():
    print("\n" + "=" * 70)
    print("PART 2: PIPELINE UNPUNCTUATED VS PUNCTUATED TRANSLATION BENCHMARK")
    print("=" * 70)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    translator = IndicTranslator(model_name="ai4bharat/indictrans2-indic-en-1B", device=device)
    translator.load()
    
    cp = CadencePunctuation(model='Cadence-Fast', cpu=False)
    cp.load(device)
    
    # A realistic multi-sentence unpunctuated ASR transcript (3 sentences run together)
    raw_unpunctuated = (
        "भारत एक बहुत प्राचीन देश है जहाँ विभिन्न संस्कृतियों का संगम देखने को मिलता है "
        "यहाँ के लोग विभिन्न त्योहार बड़े धूमधाम से मनाते हैं "
        "विज्ञान और प्रौद्योगिकी के क्षेत्र में भी देश ने बहुत प्रगति की है"
    )
    
    # Punctuated version via Cadence
    t0 = time.time()
    punctuated_text = cp.punctuate(text=raw_unpunctuated)
    cadence_time = time.time() - t0
    
    print(f"\nRaw Unpunctuated ASR Text:\n  '{raw_unpunctuated}'")
    print(f"\nCadence Punctuated Text ({cadence_time*1000:.1f} ms):\n  '{punctuated_text}'")
    
    # Test 1: Translate unpunctuated text (Current flawed pipeline behavior)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.time()
    trans_unpunctuated = translator.translate(raw_unpunctuated)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    time_unpunctuated = time.time() - t0
    
    # Test 2: Translate punctuated text (Proposed fixed pipeline behavior)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.time()
    trans_punctuated = translator.translate(punctuated_text)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    time_punctuated = time.time() - t0
    
    splits_unpunctuated = split_sentences(raw_unpunctuated)
    splits_punctuated = split_sentences(punctuated_text)
    
    print("\n--- RESULTS ---")
    print(f"1. Unpunctuated Input (Flawed Pipeline):")
    print(f"   Sentences Split: {len(splits_unpunctuated)}")
    print(f"   Latency:        {time_unpunctuated*1000:.2f} ms")
    print(f"   Translation:    '{trans_unpunctuated}'")
    
    print(f"\n2. Punctuated Input (Fixed Pipeline):")
    print(f"   Sentences Split: {len(splits_punctuated)}")
    print(f"   Latency:        {time_punctuated*1000:.2f} ms")
    print(f"   Translation:    '{trans_punctuated}'")
    
    speedup = time_unpunctuated / max(0.001, time_punctuated)
    print(f"\nSpeedup from sentence batching: {speedup:.2f}x faster")

def run_sentence_splitting_audit():
    print("\n" + "=" * 70)
    print("PART 3: SENTENCE SPLITTING & DELIMITER EDGE CASES AUDIT")
    print("=" * 70)
    
    cases = [
        ("Double Dandas (।।)", "पहला श्लोक समाप्त।। दूसरा श्लोक शुरू।"),
        ("Sanskrit Double Danda (॥)", "विद्या ददाति विनयं॥ विनयाद्याति पात्रताम्॥"),
        ("Abbreviation Dr. (डॉ.)", "डॉ. कलाम भारत के राष्ट्रपति थे।"),
        ("Abbreviation Pt. (पं.)", "पं. जवाहरलाल नेहरू प्रथम प्रधानमंत्री थे।"),
        ("Decimals in currency/math", "वस्तु की कीमत 12.50 रुपये है और पाई 3.14 है।"),
        ("Clustered Punctuation (?!?!?)", "क्या सच में?!?!? हाँ बिल्कुल!"),
        ("Trailing & Leading Whitespace", "  । यह एक वाक्य है।   "),
        ("Mixed English Period", "We are testing this. यह दूसरा वाक्य है।"),
        ("Double Dand + Space", "सत्यमेव जयते ।। नानृतम् ।।"),
    ]
    
    for name, text in cases:
        current_splits = split_sentences(text)
        print(f"\n[{name}]")
        print(f"  Input:   {repr(text)}")
        print(f"  Current: {current_splits}")
        
        # Check for anomalies:
        has_isolated_punct = any(s in ["।", "॥", "?", "!", "|", "."] for s in current_splits)
        if has_isolated_punct:
            print(f"  ANOMALY: Isolated delimiter token created: {[s for s in current_splits if s in ['।', '॥', '?', '!', '|', '.']]}")

def run_processor_concurrency_audit():
    print("\n" + "=" * 70)
    print("PART 4: INDICPROCESSOR THREAD SAFETY & LEAK AUDIT")
    print("=" * 70)
    
    proc = IndicProcessor(inference=True)
    errors = []
    
    def worker(worker_id):
        try:
            email = f"user_{worker_id}@company{worker_id}.com"
            src_text = f"मेरा ईमेल {email} है।"
            pre = proc.preprocess_batch([src_text], "hin_Deva", "eng_Latn")
            
            # Simulate slight thread interleaving
            time.sleep(0.01)
            
            # Simulated model translation output containing placeholder
            hyp = f"My email is <ID1>."
            post = proc.postprocess_batch([hyp], "eng_Latn")
            
            # The email should be restored
            if email not in post[0]:
                errors.append(f"Worker {worker_id} expected '{email}' in '{post[0]}'")
        except Exception as e:
            errors.append(f"Worker {worker_id} crashed with {type(e).__name__}: {e}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
        
    print(f"Concurrency Test with 5 concurrent threads:")
    if errors:
        print(f"  FAILED with {len(errors)} errors / corruptions:")
        for err in errors[:5]:
            print(f"    - {err}")
    else:
        print("  PASSED: No concurrency race conditions detected.")

if __name__ == "__main__":
    run_cadence_tests()
    run_sentence_splitting_audit()
    run_processor_concurrency_audit()
    run_pipeline_t2t_comparison()
