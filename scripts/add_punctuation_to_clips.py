from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# Fix Windows cp1252 output
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.punctuation.cadence import CadencePunctuation
from src.schema import Alignment, Transcript, WordSpan

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("add_punctuation")


def main() -> None:
    outputs_dir = Path("outputs")
    preproc_dir = outputs_dir / "preprocessed"
    data_dir = Path("data")

    json_files = sorted(outputs_dir.glob("*.json"))
    manifest_path = Path("data/dataset_manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        json_stems = [Path(m["clip"]).stem for m in manifest]
        json_files = [outputs_dir / f"{stem}.json" for stem in json_stems if (outputs_dir / f"{stem}.json").exists()]

    total = len(json_files)
    log.info("Applying CadencePunctuation to %d clips...", total)

    punct_model = CadencePunctuation()
    updated_count = 0

    for idx, jpath in enumerate(json_files, 1):
        try:
            data = json.loads(jpath.read_text(encoding="utf-8"))
            stem = jpath.stem
            
            # Find audio wav
            wav_path = preproc_dir / f"{stem}.wav"
            if not wav_path.exists():
                wav_path = data_dir / f"{stem}.wav"
            if not wav_path.exists():
                # Check for extensions like .mp3 or in data
                candidates = list(data_dir.glob(f"{stem}.*"))
                if candidates:
                    wav_path = candidates[0]

            sentences = data.get("sentences", [])
            hi_text = sentences[0].get("hi_text", "") if sentences else ""
            hi_words = data.get("hi_words", [])

            if not hi_text or not hi_words:
                log.warning("[%d/%d] Skipping %s: no hi_text or hi_words", idx, total, stem)
                continue

            words = [WordSpan(word=w["w"], start=w["start"], end=w["end"]) for w in hi_words]
            alignment = Alignment(words=words, start=words[0].start, end=words[-1].end)
            transcript = Transcript(text=hi_text)

            punctuated = punct_model.punctuate(wav_path, transcript, alignment)

            data["hi_punctuated"] = punctuated
            if sentences:
                sentences[0]["hi_punctuated"] = punctuated

            jpath.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            updated_count += 1
            if idx % 20 == 0 or idx == total:
                log.info("[%d/%d] Punctuated %s -> %s", idx, total, stem, punctuated[:60])

        except Exception as e:
            log.warning("Failed to punctuate %s: %s", jpath.name, e)

    log.info("Successfully updated %d/%d clip JSON files with hi_punctuated!", updated_count, total)


if __name__ == "__main__":
    main()
