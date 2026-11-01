from __future__ import annotations

import io
import json
import logging
import random
import sys
from pathlib import Path

import soundfile as sf
from datasets import Audio, load_dataset
from huggingface_hub import get_token

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("fetch_clips")

TARGETS = [
    {
        "name": "indicvoices",
        "dataset_id": "ai4bharat/IndicVoices",
        "config": "hindi",
        "split": "train",
        "needed": 40,
        "style": "extempore",
    },
    {
        "name": "gramvaani",
        "dataset_id": "Trelis/vistaar-hi-gramvaani-test",
        "config": None,
        "split": "test",
        "needed": 20,
        "style": "extempore",
    },
    {
        "name": "shrutilipi",
        "dataset_id": "ai4bharat/Shrutilipi",
        "fallback_id": "skesiraju/Shrutilipi",
        "config": "hindi",
        "split": "train",
        "needed": 20,
        "style": "extempore",
    },
    {
        "name": "rasa",
        "dataset_id": "ai4bharat/Rasa",
        "config": "Hindi",
        "split": "train",
        "needed": 20,
        "style": "read",
    },
]


def slice_audio_bytes(
    audio_bytes: bytes,
    min_dur: float = 10.0,
    max_dur: float = 30.0,
) -> tuple[object, int, float, float, float] | None:
    """Decode and extract random 10-30s slice from audio bytes."""
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes))
    except Exception as e:
        log.debug("Decode error: %s", e)
        return None

    duration = len(data) / sr
    if duration < min_dur:
        return None

    clip_len = random.uniform(min_dur, min(max_dur, duration))
    max_start = max(0.0, duration - clip_len)
    start_sec = random.uniform(0.0, max_start)
    end_sec = start_sec + clip_len

    start_frame = int(start_sec * sr)
    stop_frame = int(end_sec * sr)
    sliced = data[start_frame:stop_frame]

    return sliced, sr, round(start_sec, 2), round(end_sec, 2), round(clip_len, 2)


def fetch_dataset_clips(
    target: dict,
    output_dir: Path,
    min_dur: float = 10.0,
    max_dur: float = 30.0,
) -> list[dict]:
    name = target["name"]
    needed = target["needed"]
    style = target["style"]
    dataset_id = target["dataset_id"]
    config = target.get("config")
    split = target.get("split", "train")

    log.info("Streaming %s (%s, target: %d clips)...", name, style, needed)

    ds = None
    try:
        if config:
            ds = load_dataset(dataset_id, config, split=split, streaming=True)
        else:
            ds = load_dataset(dataset_id, split=split, streaming=True)
    except Exception as e:
        fallback = target.get("fallback_id")
        if fallback:
            log.warning("Primary %s failed (%s), trying fallback %s...", dataset_id, e, fallback)
            try:
                ds = load_dataset(fallback, split=split, streaming=True)
            except Exception as e2:
                log.error("Failed to load fallback %s: %s", fallback, e2)
                return []
        else:
            log.error("Failed to load dataset %s: %s", dataset_id, e)
            return []

    try:
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception:
        pass

    results = []
    clip_num = 1

    for sample in iter(ds):
        if len(results) >= needed:
            break

        audio_obj = sample.get("audio")
        if not audio_obj:
            continue

        raw_bytes = audio_obj.get("bytes")
        if not raw_bytes:
            continue

        sliced_result = slice_audio_bytes(raw_bytes, min_dur, max_dur)
        if sliced_result is None:
            continue

        data, sr, start_s, end_s, dur_s = sliced_result
        dst_filename = f"{name}_{clip_num:03d}.wav"
        dst_path = output_dir / dst_filename

        sf.write(str(dst_path), data, sr)

        results.append({
            "clip": dst_filename,
            "dataset": name,
            "style": style,
            "duration": dur_s,
            "slice_start": start_s,
            "slice_end": end_s,
        })
        log.info("[%d/%d] Saved %s (%.2fs)", len(results), needed, dst_filename, dur_s)
        clip_num += 1

    return results


def main() -> None:
    token = get_token()
    if not token:
        log.warning(
            "No Hugging Face token found. Run 'uv run huggingface-cli login' or set HF_TOKEN.\n"
            "Gated datasets (IndicVoices, Rasa, Shrutilipi) will fail without authentication.",
        )

    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    manifest = []

    for target in TARGETS:
        entries = fetch_dataset_clips(target, output_dir)
        manifest.extend(entries)

    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info(
        "Finished! Extracted %d total clips into %s. Manifest: %s",
        len(manifest), output_dir, manifest_path,
    )


if __name__ == "__main__":
    main()
