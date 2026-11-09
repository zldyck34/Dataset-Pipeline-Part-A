"""Export the Part A dataset in the Sarvam §5.2 format.

Reads per-clip records in outputs/<stem>.json and writes:
  dataset/manifest.jsonl   one §5.2 record per line
  dataset/audio/<id>.wav   the 24 kHz mono PCM_16 clip each record points to

Records that fail a gate are SKIPPED (listed in dataset/excluded.json) instead of
stopping the export, so one bad clip never blocks the rest:
- audio not 24 kHz / mono / PCM_16, or longer than 60 s
- an empty Hindi sentence, no word timings, or a missing English translation
- a synthetic clip without source.model / source.voice
- a synthetic (TTS) clip whose ASR transcript is far from its reference text
  (the PS requires bad TTS output to be filtered): --max-tts-wer, default 0.3
- a corpus listed in --exclude-corpus (e.g. one without redistribution rights)
The export fails if the dataset exceeds the 200 h cap counted per the PS.

usage: uv run python -m scripts.export_manifest [--outputs outputs] [--dest dataset]
"""
from __future__ import annotations

import argparse
import filecmp
import json
import shutil
import sys
from pathlib import Path

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import soundfile as sf

from src.hours import CAP_HOURS, count_hours
from src.metrics import wer_cer
from src.normalizer import ensure_sentence_final_punctuation, normalize_indic_verbatim
from src.pipeline import _get_source_metadata, _load_manifest_cache
from src.schema import ClipResult

MAX_CLIP_S = 60.0


def load_references(manifest: Path = Path("data/dataset_manifest.json")) -> dict[str, str]:
    """Reference Hindi text per clip stem, where a source supplied one."""
    if not manifest.exists():
        return {}
    items = json.loads(manifest.read_text(encoding="utf-8"))
    return {Path(i["clip"]).stem: i["reference_text"] for i in items if i.get("reference_text")}


def refresh_provenance(record: ClipResult) -> None:
    """Take source/speaker from the fetch manifests (metadata, not model output), so
    records written before a provenance fix ship the current values. A per-corpus
    placeholder speaker id ("spk-<corpus>") is dropped: speaker_id is optional, and
    a shared fake id would claim every clip of a corpus is one speaker."""
    if record.id in _load_manifest_cache():
        _, record.source, record.speaker_id = _get_source_metadata(record.id, record.id, record.duration)
    if record.speaker_id and record.speaker_id.startswith("spk-") and record.speaker_id[4:] in (
        record.source.corpus, record.id.rsplit("_", 1)[0],
    ):
        record.speaker_id = None


def gate(record: ClipResult, info, refs: dict[str, str], args) -> str | None:
    """Return the reason a record must be excluded, or None if it passes."""
    if info.samplerate != 24000 or info.channels != 1 or info.subtype != "PCM_16":
        return f"audio {info.samplerate} Hz / {info.channels} ch / {info.subtype}"
    if info.duration > MAX_CLIP_S + 0.01:
        return f"clip {info.duration:.2f} s > 60 s"
    if record.source.corpus in args.exclude_corpus:
        return f"corpus {record.source.corpus} excluded"
    if not record.sentences or any(not s.hi_text.strip() for s in record.sentences):
        return "empty Hindi sentence"
    if not record.hi_words:
        return "no word timings"
    if any(not (s.en_text or "").strip() for s in record.sentences):
        return "missing English translation"
    if record.source.synthetic:
        if not record.source.model or not record.source.voice:
            return "synthetic clip without source.model / source.voice"
        ref = refs.get(record.id)
        if ref and args.max_tts_wer is not None:
            hyp = " ".join(s.hi_text for s in record.sentences)
            wer, _ = wer_cer(ref, hyp)
            if wer is not None and wer > args.max_tts_wer:
                return f"TTS check failed: ASR vs reference WER {wer:.2f} > {args.max_tts_wer}"
    return None


def to_manifest_record(record: ClipResult, duration: float) -> dict:
    rec = record.model_dump(exclude_none=True)   # no null source.model/voice/speaker_id
    rec["audio"] = f"audio/{record.id}.wav"
    for sent in rec["sentences"]:
        sent["hi_text"] = ensure_sentence_final_punctuation(normalize_indic_verbatim(sent["hi_text"]))
        sent["hi_start"] = min(sent["hi_start"], duration)
        sent["hi_end"] = min(sent["hi_end"], duration)
    for w in rec["hi_words"]:
        # 2-decimal rounding can put the last word a few ms past the end of the audio.
        w["start"] = min(w["start"], duration)
        w["end"] = min(w["end"], duration)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--dest", type=Path, default=Path("dataset"))
    ap.add_argument("--exclude-corpus", action="append", default=[],
                    help="corpus name to leave out (repeatable)")
    ap.add_argument("--max-tts-wer", type=float, default=0.3,
                    help="drop synthetic clips whose ASR-vs-reference WER exceeds this (default 0.3)")
    args = ap.parse_args()

    audio_dir = args.dest / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    refs = load_references()

    lines: list[str] = []
    records: list[dict] = []
    excluded: dict[str, str] = {}
    for p in sorted(args.outputs.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            excluded[p.stem] = f"unreadable JSON: {e}"
            continue
        if not isinstance(data, dict) or not data.get("sentences"):
            continue  # not a clip record
        try:
            record = ClipResult.model_validate(data)
        except Exception as e:
            excluded[p.stem] = f"schema: {e}"
            continue
        if record.id != p.stem:
            excluded[p.stem] = f"id {record.id!r} does not match file name"
            continue
        refresh_provenance(record)
        src_audio = args.outputs / "preprocessed" / f"{p.stem}.wav"
        if not src_audio.exists():
            excluded[p.stem] = "preprocessed audio missing"
            continue
        info = sf.info(str(src_audio))
        reason = gate(record, info, refs, args)
        if reason:
            excluded[p.stem] = reason
            continue

        dst_audio = audio_dir / f"{record.id}.wav"
        if not dst_audio.exists() or not filecmp.cmp(src_audio, dst_audio, shallow=False):
            shutil.copyfile(src_audio, dst_audio)
        rec = to_manifest_record(record, round(info.duration, 3))
        records.append(rec)
        lines.append(json.dumps(rec, ensure_ascii=False))

    # Drop audio left over from records no longer exported.
    keep = {f"{r['id']}.wav" for r in records}
    for f in audio_dir.glob("*.wav"):
        if f.name not in keep:
            f.unlink()

    hours = count_hours(records)
    (args.dest / "manifest.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    (args.dest / "excluded.json").write_text(json.dumps(excluded, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {len(records)} records ({hours['total_h']:.3f} h: {hours['real_h']:.3f} real, "
          f"{hours['synthetic_h']:.3f} synthetic); excluded {len(excluded)} (see {args.dest / 'excluded.json'})")
    if hours["total_h"] > CAP_HOURS:
        print(f"Error: {hours['total_h']:.2f} h exceeds the {CAP_HOURS:.0f} h cap", file=sys.stderr)
        return 1
    return 0 if records else 1


if __name__ == "__main__":
    sys.exit(main())
