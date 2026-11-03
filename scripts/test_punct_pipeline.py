"""Generate a short test WAV using Windows SAPI and run the full punctuation pipeline on it."""
import subprocess, sys, wave, struct, json
from pathlib import Path

OUT_DIR = Path("test_output")
AUDIO_DIR = Path("test_audio")
AUDIO_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

wav_path = AUDIO_DIR / "test_en.wav"

# Generate speech using Windows SAPI via PowerShell (English only voice available)
ps = (
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "$s.Rate = -3; "
    f"$s.SetOutputToWaveFile('{wav_path.as_posix()}'); "
    "$s.Speak('Hello, I am going to the market. "
    "Wait. Do not go. Call Ram. When are you coming?'); "
    "$s.Dispose()"
)
subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
print(f"Generated audio: {wav_path}")

# Run the bill-cipher pipeline programmatically (no model load needed for unit test)
# Instead demo the ProsodyPunctuation module on mock alignment of the spoken text
from src.punctuation.prosody import ProsodyPunctuation
from src.schema import Alignment, Transcript, WordSpan
import soundfile as sf
import numpy as np

info = sf.info(str(wav_path))
dur = info.duration
print(f"Duration: {dur:.2f}s, SR: {info.samplerate}")

# Simulate approximate word-level timestamps for the spoken sentence
# "Hello,I am going to the market. Wait. Do not go. Call Ram. When are you coming?"
words_approx = [
    ("Hello",     0.00, 0.40),
    ("I",         0.60, 0.75),
    ("am",        0.78, 0.90),
    ("going",     0.92, 1.15),
    ("to",        1.18, 1.28),
    ("the",       1.30, 1.40),
    ("market",    1.42, 1.90),
    ("Wait",      2.10, 2.50),
    ("Do",        2.80, 2.95),
    ("not",       2.97, 3.15),
    ("go",        3.17, 3.40),
    ("Call",      3.70, 3.90),
    ("Ram",       3.92, 4.20),
    ("When",      4.50, 4.70),
    ("are",       4.72, 4.85),
    ("you",       4.87, 5.00),
    ("coming",    5.02, 5.50),
]

word_spans = [WordSpan(word=w, start=s, end=e) for w, s, e in words_approx]
transcript = Transcript(text=" ".join(w for w, _, _ in words_approx))
alignment  = Alignment(start=0.0, end=word_spans[-1].end, words=word_spans)

punct = ProsodyPunctuation()
result = punct.punctuate(wav_path, transcript, alignment)

print("\n=== Pipeline Test Results ===")
print(f"Raw transcript:  {transcript.text}")
print(f"Punctuated:      {result}")

output = {
    "audio": str(wav_path),
    "duration": dur,
    "hi_text": transcript.text,
    "hi_punctuated": result,
}
out_file = OUT_DIR / "test_en.json"
out_file.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nWrote result to: {out_file}")
