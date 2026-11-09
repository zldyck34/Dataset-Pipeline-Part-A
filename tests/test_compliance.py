"""Regression tests for the Part A compliance fixes."""
from types import SimpleNamespace

from src.hours import count_hours
from src.pipeline import (
    clamp_words,
    combined_method,
    needs_translation,
    resplit_if_needed,
    split_sentences,
)
from src.schema import ClipResult, SentenceOut, SourceMetadata, WordOut
from src.t2t.llm.client import ResponseArchive

W = [WordOut(w=w, start=s, end=e) for w, s, e in [
    ("मैं", 0.2, 0.4), ("घर", 0.5, 0.8), ("गया", 0.9, 1.2),
    ("तुम", 1.6, 1.8), ("कहाँ", 1.9, 2.3), ("थे", 2.4, 2.6),
]]


def _rec(sentences, method="nmt+llm"):
    return ClipResult(
        id="c", audio="audio/c.wav", duration=3.0,
        source=SourceMetadata(corpus="t", source_file="f.wav", start=0, end=3.0),
        sentences=sentences, hi_words=W, translation_method=method,
    )


def test_split_sentences_uses_word_times():
    out = split_sentences("मैं घर गया। तुम कहाँ थे?", W, 3.0)
    assert [s.hi_text for s in out] == ["मैं घर गया।", "तुम कहाँ थे?"]
    assert (out[0].hi_start, out[0].hi_end) == (0.2, 1.2)
    assert (out[1].hi_start, out[1].hi_end) == (1.6, 2.6)


def test_split_sentences_attaches_stray_punctuation():
    out = split_sentences("मैं घर गया । तुम कहाँ थे ?", W, 3.0)
    assert [s.hi_text for s in out] == ["मैं घर गया।", "तुम कहाँ थे?"]


def test_split_sentences_falls_back_on_token_mismatch():
    out = split_sentences("मैं घर गया। तुम थे?", W, 3.0)
    assert len(out) == 1 and out[0].hi_start == 0.2 and out[0].hi_end == 2.6


def test_resplit_old_single_sentence_record_clears_translation():
    rec = _rec([SentenceOut(hi_text="मैं घर गया। तुम कहाँ थे?", hi_start=0.2, hi_end=2.6, en_text="x")])
    assert resplit_if_needed(rec) is True
    assert len(rec.sentences) == 2 and rec.sentences[0].en_text is None
    assert needs_translation(rec)


def test_clamp_words_keeps_times_inside_clip():
    out = clamp_words([WordOut(w="a", start=2.99, end=3.004)], 3.0)
    assert out[0].end == 3.0 and out[0].start <= out[0].end


def test_needs_translation_rules():
    done = _rec([SentenceOut(hi_text="मैं घर गया।", hi_start=0.2, hi_end=1.2, en_text="I went home.")])
    assert not needs_translation(done)
    assert needs_translation(_rec(done.sentences, method="nmt"))     # LLM fell back: retry
    assert needs_translation(_rec(done.sentences, method="llm"))     # older flow: redo
    empty = _rec([SentenceOut(hi_text="मैं घर गया।", hi_start=0.2, hi_end=1.2, en_text="")])
    assert needs_translation(empty)
    unpunct = _rec([SentenceOut(hi_text="मैं घर गया", hi_start=0.2, hi_end=1.2)], method=None)
    assert not needs_translation(unpunct)                           # wait for Phase 2


def test_combined_method_is_honest():
    assert combined_method(["nmt+llm", "nmt+llm"]) == "nmt+llm"
    assert combined_method(["nmt+llm", "nmt"]) == "nmt"
    assert combined_method([]) == "nmt"


def test_hours_union_of_real_intervals_and_distinct_synthetic():
    recs = [
        {"source": {"source_file": "a.wav", "start": 0, "end": 1800, "synthetic": False}},
        {"source": {"source_file": "a.wav", "start": 900, "end": 2700, "synthetic": False}},  # overlap
        {"source": [{"source_file": "b.wav", "start": 0, "end": 3600, "synthetic": False}]},
        {"source": {"source_file": "s1.wav", "start": 0, "end": 1800, "synthetic": True}},
        {"source": {"source_file": "s2.wav", "start": 0, "end": 1800, "synthetic": True}},
    ]
    h = count_hours(recs)
    assert h["real_h"] == 1.75 and h["synthetic_h"] == 1.0 and h["total_h"] == 2.75


def test_llm_archive_replays_by_request_and_attempt(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_ARCHIVE", raising=False)
    arc = ResponseArchive(tmp_path / "a.jsonl")
    k0 = ResponseArchive.key("m", "sys", "user", 10, 1, 0)
    k1 = ResponseArchive.key("m", "sys", "user", 10, 1, 1)
    assert k0 != k1
    arc.put(k0, "m", "answer")
    again = ResponseArchive(tmp_path / "a.jsonl")      # fresh process
    assert again.get(k0) == "answer" and again.get(k1) is None


def test_export_gate_rejects_bad_records():
    from scripts.export_manifest import gate
    info = SimpleNamespace(samplerate=24000, channels=1, subtype="PCM_16", duration=3.0)
    args = SimpleNamespace(exclude_corpus=["gramvaani"], max_tts_wer=0.3)
    good = _rec([SentenceOut(hi_text="मैं घर गया।", hi_start=0.2, hi_end=1.2, en_text="I went home.")])
    assert gate(good, info, {}, args) is None
    no_en = _rec([SentenceOut(hi_text="मैं घर गया।", hi_start=0.2, hi_end=1.2)])
    assert "translation" in gate(no_en, info, {}, args)
    long = SimpleNamespace(**{**vars(info), "duration": 61.0})
    assert "60 s" in gate(good, long, {}, args)
    synth = good.model_copy(deep=True)
    synth.source.synthetic = True
    assert "model" in gate(synth, info, {}, args)
    synth.source.model, synth.source.voice = "omnivoice", "v1"
    assert gate(synth, info, {"c": "मैं घर गया"}, args) is None
    assert "TTS check" in gate(synth, info, {"c": "तुम कहाँ थे बिलकुल नहीं"}, args)
    gv = good.model_copy(deep=True)
    gv.source.corpus = "gramvaani"
    assert "excluded" in gate(gv, info, {}, args)
