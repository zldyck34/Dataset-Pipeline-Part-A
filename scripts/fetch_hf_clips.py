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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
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
    """Decode and extract a 10-30s audio segment from raw audio bytes.

    If 10.0 <= duration <= 30.0, the whole clip is preserved.
    If duration > 30.0, a random 10-30s window is sliced.
    If duration < 10.0, returns None to skip.
    """
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes))
    except Exception as e:
        log.debug("Audio decode error: %s", e)
        return None

    duration = len(data) / sr
    if duration < min_dur:
        return None

    if duration <= max_dur:
        # Keep the entire clip intact
        return data, sr, 0.0, round(duration, 2), round(duration, 2)

    # Audio is longer than max_dur; randomly slice between min_dur and max_dur
    clip_len = random.uniform(min_dur, max_dur)
    max_start = duration - clip_len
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

    log.info("Loading %s (%s, target: %d clips from %s)...", name, style, needed, dataset_id)

    kwargs = {"split": split, "streaming": True}
    if config:
        ds = load_dataset(dataset_id, config, **kwargs)
    else:
        ds = load_dataset(dataset_id, **kwargs)

    audio_col_name = None
    for col, feat in ds.features.items():
        if isinstance(feat, Audio):
            ds = ds.cast_column(col, Audio(decode=False))
            audio_col_name = col

    # Random shuffle buffer for randomized selection
    try:
        ds = ds.shuffle(seed=42, buffer_size=100)
    except Exception as e:
        log.warning("Buffer shuffle not supported for %s: %s", name, e)

    results = []
    clip_num = 1
    scanned = 0

    for sample in iter(ds):
        if len(results) >= needed:
            break

        scanned += 1
        audio_obj = None
        if audio_col_name and audio_col_name in sample:
            audio_obj = sample[audio_col_name]
        elif "audio" in sample:
            audio_obj = sample["audio"]
        elif "audio_filepath" in sample:
            audio_obj = sample["audio_filepath"]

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
        log.info("[%d/%d] Saved %s (%.2fs, scanned %d)", len(results), needed, dst_filename, dur_s, scanned)
        clip_num += 1

    return results


def main() -> None:
    token = get_token()
    if not token:
        log.warning(
            "No Hugging Face token found. Gated datasets will fail without authentication.",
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
