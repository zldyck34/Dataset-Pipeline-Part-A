import sys
import os
import re
import string

# Set UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')

from src.punctuation.cadence import CadencePunctuation
from src.t2t.translation.indictrans import split_sentences
from src.t2t.translation.processor import IndicProcessor

def clean_words(s):
    # Remove all punctuation and lowercase for alignment check
    punct_chars = string.punctuation + "।॥“”‘’…—–"
    cleaned = "".join(c if c not in punct_chars else " " for c in s)
    return [w for w in cleaned.split() if w]

def audit_punctuation():
    print("=" * 60)
    print("AUDIT AREA 1: CADENCE PUNCTUATION FIDELITY & PRESERVATION")
    print("=" * 60)
    
    cp = CadencePunctuation(model='Cadence-Fast', cpu=True)
    cp.load('cpu')
    
    test_cases = [
        ("Standard Hindi", "यह एक बहुत सुंदर दिन है और हम सब मिलकर काम करेंगे"),
        ("Single word", "नमस्ते"),
        ("Single word English", "hello"),
        ("Empty string", ""),
        ("Whitespace only", "   \t\n  "),
        ("Numbers & Decimals", "मेरे पास 15 सेब और 3.14 पाई का मान है"),
        ("English Code-Switching", "मैं कल office जाऊंगा और presentation दूंगा"),
        ("Acronyms", "ISRO और NASA ने एक नया satellite launch किया"),
        ("Emojis", "वाह क्या बात है 😀 🎉 बहुत सुंदर"),
        ("Pre-existing punctuation", "क्या आप आ रहे हैं? हाँ, मैं आ रहा हूँ।"),
        ("Pre-existing mixed punct", "यह... सच! है? हाँ बिल्कुल!"),
        ("Long paragraph (repeated)", "यह भारत का एक सुंदर शहर है जहाँ लोग खुशी से रहते हैं " * 15),
    ]

    for name, text in test_cases:
        punctuated = cp.punctuate(text=text)
        src_words = clean_words(text)
        punct_words = clean_words(punctuated)
        
        # Check alignment:
        is_exact = (src_words == punct_words)
        print(f"\n--- Case: {name} ---")
        print(f"INPUT:       {text[:80]}{'...' if len(text)>80 else ''}")
        print(f"PUNCTUATED:  {punctuated[:80]}{'...' if len(punctuated)>80 else ''}")
        print(f"Src word count: {len(src_words)}, Punct word count: {len(punct_words)}")
        print(f"1:1 Words Preserved: {is_exact}")
        if not is_exact:
            # find diffs
            print(f"  DIFFERENCE DETECTED!")
            print(f"  Src words:   {src_words[:10]}")
            print(f"  Punct words: {punct_words[:10]}")
            # Check for dropped / mutated / added words
            import difflib
            matcher = difflib.SequenceMatcher(None, src_words, punct_words)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag != 'equal':
                    print(f"    Op: {tag} | src[{i1}:{i2}]={src_words[i1:i2]} -> punct[{j1}:{j2}]={punct_words[j1:j2]}")

if __name__ == "__main__":
    audit_punctuation()
