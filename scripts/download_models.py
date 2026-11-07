"""Download open-weight model checkpoints from Hugging Face Hub."""
from __future__ import annotations

import logging
from pathlib import Path
from huggingface_hub import snapshot_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("download_models")

MODELS = [
    {
        "repo_id": "bodhan-ai/indic-transcribe-core",
        "local_dir": "models/indic-transcribe-core",
        "description": "IndicTranscribe Core ASR Model (Hindi)",
    },
    {
        "repo_id": "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
        "local_dir": "models/vakyansh-wav2vec2-hindi-him-4200",
        "description": "Vakyansh Wav2Vec2 CTC Hindi Aligner Model",
    },
]


def main() -> None:
    """Download required open-weight models into the models/ directory."""
    for m in MODELS:
        repo_id = m["repo_id"]
        local_dir = Path(m["local_dir"])
        log.info("Checking %s -> %s...", repo_id, local_dir)
        
        local_dir.mkdir(parents=True, exist_ok=True)
        path = snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
        )
        log.info("Saved open weights to %s", path)

    log.info("All open model weights are present in models/ directory!")


if __name__ == "__main__":
    main()
