"""Upload the finished run to a private Hugging Face dataset repo.

Builds dataset/manifest.jsonl (via export_manifest) and dataset/metrics.csv
(one row per clip, from outputs/*.json), creates the repo if needed (private),
and uploads both files. Audio is uploaded only with --with-audio.

usage: uv run python -m scripts.push_to_hf [--repo owner/name] [--with-audio]
Needs HF_TOKEN (write access) in the environment or .env.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

load_dotenv()

from src.metrics import COLUMNS, compute_all, summarize

DEFAULT_REPO = "namang34/final_submission_main"

log = logging.getLogger("push_to_hf")


def load_references(manifest: Path = Path("data/dataset_manifest.json")) -> dict[str, str]:
    """Reference Hindi text per clip stem, where a source supplied one (else no WER)."""
    if not manifest.exists():
        return {}
    items = json.loads(manifest.read_text(encoding="utf-8"))
    return {Path(i["clip"]).stem: i["reference_text"] for i in items if i.get("reference_text")}


def build_metrics(outputs: Path, dest: Path) -> int:
    rows = compute_all(outputs, load_references(), outputs / "metrics_cache.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (dest.parent / "metrics_summary.json").write_text(
        json.dumps(summarize(rows), indent=2, ensure_ascii=False), encoding="utf-8")
    return len(rows)


def push(repo: str, outputs: Path, dest: Path, with_audio: bool = False) -> None:
    token = os.getenv("HF_TOKEN") or None
    r = subprocess.run(
        [sys.executable, "-m", "scripts.export_manifest", "--outputs", str(outputs), "--dest", str(dest)],
    )
    if r.returncode:
        raise RuntimeError("export_manifest failed; nothing uploaded")
    n = build_metrics(outputs, dest / "metrics.csv")
    log.info("metrics.csv: %d rows", n)

    api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    for name in ("manifest.jsonl", "metrics.csv", "metrics_summary.json"):
        api.upload_file(path_or_fileobj=str(dest / name), path_in_repo=name,
                        repo_id=repo, repo_type="dataset")
    if with_audio:
        api.upload_folder(folder_path=str(dest / "audio"), path_in_repo="audio",
                          repo_id=repo, repo_type="dataset")
    log.info("Uploaded to https://huggingface.co/datasets/%s (private)", repo)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.getenv("HF_OUTPUT_REPO", DEFAULT_REPO))
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--dest", type=Path, default=Path("dataset"))
    ap.add_argument("--with-audio", action="store_true")
    a = ap.parse_args()
    push(a.repo, a.outputs, a.dest, a.with_audio)
    return 0


if __name__ == "__main__":
    sys.exit(main())
