from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from src.asr2.whisper_vaani import WhisperVaaniASR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("transcribe_whisper")


def main() -> None:
    manifest_path = Path("data/dataset_manifest.json")
    if not manifest_path.exists():
        log.error("data/dataset_manifest.json not found!")
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize Whisper Vaani Large v3 model
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    log.info("Initializing Whisper Vaani Large v3 on %s...", device)
    asr2 = WhisperVaaniASR()
    asr2.load(device)

    total = len(manifest)
    log.info("Starting Whisper Vaani Large v3 transcription on %d clips...", total)

    t_start = time.time()
    for idx, item in enumerate(manifest, 1):
        clip_name = item["clip"]
        stem = Path(clip_name).stem
        json_path = outputs_dir / f"{stem}.json"

        # Check existing JSON
        clip_data = {}
        if json_path.exists():
            try:
                clip_data = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception as e:
                log.warning("Could not parse existing %s: %s", json_path, e)

        # Audio source: prefer preprocessed 24k audio, fallback to data/
        preproc_path = outputs_dir / "preprocessed" / clip_name
        wav_path = preproc_path if preproc_path.exists() else Path("data") / clip_name

        if not wav_path.exists():
            log.warning("[%d/%d] Skipping %s: Audio file not found", idx, total, clip_name)
            continue

        log.info("[%d/%d] Transcribing %s with Whisper Vaani Large v3...", idx, total, clip_name)
        try:
            transcript = asr2.transcribe(wav_path)
            whisper_text = transcript.text

            # Update json data
            if "sentences" not in clip_data or not clip_data["sentences"]:
                clip_data["sentences"] = [{
                    "hi_text": "",
                    "hi_start": 0.0,
                    "hi_end": item.get("duration", 0.0),
                    "en_text": None,
                    "en_alt": [],
                }]

            # Add whisper transcript
            clip_data["sentences"][0]["hi_text_whisper"] = whisper_text
            clip_data["hi_text_whisper"] = whisper_text

            json_path.write_text(json.dumps(clip_data, ensure_ascii=False, indent=2), encoding="utf-8")
            log.info("   -> Whisper: %s", whisper_text[:80])

        except Exception as e:
            log.exception("Error transcribing %s: %s", clip_name, e)

    elapsed = time.time() - t_start
    log.info("Finished transcribing all clips in %.2fs!", elapsed)

    # 2. Regenerate player with both transcripts
    log.info("Regenerating player.html to display dual transcripts...")
    from scripts.generate_player import main as gen_player_main
    gen_player_main()
    log.info("Player updated successfully!")


if __name__ == "__main__":
    main()
