"""Migrate historical output JSON records to canonical Part A schema."""
from __future__ import annotations

import json
from pathlib import Path

from src.normalizer import ensure_sentence_final_punctuation, normalize_indic_verbatim
from src.schema import ClipResult


def migrate_outputs() -> None:
    """Normalize sentences and attach provenance metadata across all output records."""
    manifest_path = Path("data/dataset_manifest.json")
    prov_map: dict[str, dict] = {}
    if manifest_path.exists():
        for item in json.loads(manifest_path.read_text(encoding="utf-8")):
            stem = Path(item["clip"]).stem
            dataset = item.get("dataset", stem.split("_")[0])
            prov_map[stem] = {
                "corpus": dataset,
                "source_file": item.get("clip", f"{stem}.wav"),
                "start": float(item.get("slice_start", 0.0)),
                "end": float(item.get("slice_end", item.get("duration", 0.0))),
                "synthetic": False,
                "speaker_id": f"spk-{dataset}",
            }

    outputs_dir = Path("outputs")
    migrated = 0
    for p in sorted(outputs_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if "sentences" not in data:
            continue
        stem = p.stem
        src_info = prov_map.get(stem, {
            "corpus": stem.split("_")[0],
            "source_file": f"{stem}.wav",
            "start": 0.0,
            "end": round(float(data.get("duration", 0.0)), 3),
            "synthetic": False,
            "speaker_id": f"spk-{stem.split('_')[0]}",
        })

        clean_sentences = []
        for s in data["sentences"]:
            raw_text = s.get("hi_punctuated") or s.get("hi_text", "")
            final_hi = ensure_sentence_final_punctuation(normalize_indic_verbatim(raw_text))
            sent = {
                "hi_text": final_hi,
                "hi_start": s["hi_start"],
                "hi_end": s["hi_end"],
                "en_text": s.get("en_text"),
                "en_alt": s.get("en_alt", []),
            }
            clean_sentences.append(sent)

        out_rec = {
            "id": stem,
            "audio": data.get("audio", f"outputs/preprocessed/{stem}.wav"),
            "duration": round(float(data.get("duration", 0.0)), 3),
            "speaker_id": src_info.get("speaker_id"),
            "source": {
                "corpus": src_info["corpus"],
                "source_file": src_info["source_file"],
                "start": src_info["start"],
                "end": src_info["end"],
                "synthetic": src_info["synthetic"],
            },
            "sentences": clean_sentences,
            "hi_words": [{"w": w["w"], "start": w["start"], "end": w["end"]} for w in data.get("hi_words", [])],
            "translation_method": data.get("translation_method", "indictrans2"),
        }

        # Validate with ClipResult model
        valid_obj = ClipResult.model_validate(out_rec)
        p.write_text(valid_obj.model_dump_json(indent=2), encoding="utf-8")
        migrated += 1

    print(f"Successfully migrated and validated {migrated} clips in outputs/ to Section 5.2 schema.")


if __name__ == "__main__":
    migrate_outputs()
