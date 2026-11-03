from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("download_whisper")

FILES = [
    {
        "filename": "model-00002-of-00002.safetensors",
        "size": 1_180_663_192,
        "url": "https://huggingface.co/ARTPARK-IISc/whisper-large-v3-vaani-hindi/resolve/main/model-00002-of-00002.safetensors",
    },
    {
        "filename": "model-00001-of-00002.safetensors",
        "size": 4_993_448_880,
        "url": "https://huggingface.co/ARTPARK-IISc/whisper-large-v3-vaani-hindi/resolve/main/model-00001-of-00002.safetensors",
    },
]

METADATA_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "normalizer.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "model.safetensors.index.json",
]


def download_with_resume(url: str, dest_path: Path, expected_size: int, max_retries: int = 50) -> bool:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    retries = 0

    while retries < max_retries:
        current_size = dest_path.stat().st_size if dest_path.exists() else 0
        if current_size >= expected_size:
            log.info("File %s already complete (%d bytes)", dest_path.name, current_size)
            return True

        log.info(
            "Downloading %s (got %d / %d bytes, %.1f%%)...",
            dest_path.name,
            current_size,
            expected_size,
            (current_size / expected_size) * 100,
        )

        cmd = [
            "curl.exe",
            "-L",
            "--retry", "5",
            "--retry-delay", "2",
            "-C", "-",
            "-o", str(dest_path),
            url,
        ]

        res = subprocess.run(cmd)
        if res.returncode == 0:
            final_size = dest_path.stat().st_size if dest_path.exists() else 0
            if final_size >= expected_size:
                log.info("Successfully finished %s (%d bytes)", dest_path.name, final_size)
                return True

        retries += 1
        log.warning("Download interrupted; retrying in 3s (attempt %d/%d)...", retries, max_retries)
        time.sleep(3)

    return False


def main() -> None:
    dest_dir = Path("models/whisper-large-v3-vaani-hindi")
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ensure small metadata files are present
    for meta_file in METADATA_FILES:
        meta_path = dest_dir / meta_file
        if not meta_path.exists():
            log.info("Fetching metadata %s...", meta_file)
            url = f"https://huggingface.co/ARTPARK-IISc/whisper-large-v3-vaani-hindi/resolve/main/{meta_file}"
            subprocess.run(["curl.exe", "-L", "-o", str(meta_path), url], capture_output=True)

    # 2. Download large weights with resume
    for f in FILES:
        dest_path = dest_dir / f["filename"]
        success = download_with_resume(f["url"], dest_path, f["size"])
        if not success:
            log.error("Failed to download %s", f["filename"])
            return

    log.info("All Whisper Vaani Large v3 model files are ready in %s!", dest_dir)


if __name__ == "__main__":
    main()
