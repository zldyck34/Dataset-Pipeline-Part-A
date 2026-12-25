"""Upload the finished run to a private Hugging Face dataset repo.

Builds dataset/manifest.jsonl (via export_manifest) and dataset/metrics.csv
(one row per exported clip), creates the repo if needed (private), and uploads
the manifest, the audio and the metrics in one commit. The commit hash (the
revision Sarvam needs) is printed and saved to dataset/hf_revision.txt.

usage: uv run python -m scripts.push_to_hf [--repo owner/name] [--no-audio] [--no-metrics]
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

from scripts.export_manifest import load_references
from src.metrics import COLUMNS, compute_all, summarize

DEFAULT_REPO = "namang34/final_submission_main"

log = logging.getLogger("push_to_hf")


def build_metrics(outputs: Path, dest: Path, only_ids: set[str] | None = None) -> int:
    rows = compute_all(outputs, load_references(), outputs / "metrics_cache.json")
    if only_ids is not None:
        rows = [r for r in rows if r.get("id") in only_ids]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (dest.parent / "metrics_summary.json").write_text(
        json.dumps(summarize(rows), indent=2, ensure_ascii=False), encoding="utf-8")
    return len(rows)


def push(repo: str, outputs: Path, dest: Path, with_audio: bool = True, with_metrics: bool = True) -> str:
    """Export, then upload manifest (+ audio, + metrics) in ONE commit. Returns the revision."""
    token = os.getenv("HF_TOKEN") or None
    r = subprocess.run(
        [sys.executable, "-m", "scripts.export_manifest", "--outputs", str(outputs), "--dest", str(dest)],
    )
    if r.returncode:
        raise RuntimeError("export_manifest failed; nothing uploaded")

    ids = {json.loads(line)["id"] for line in (dest / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line}
    patterns = ["manifest.jsonl"]
    if with_audio:
        patterns.append("audio/*.wav")       # §5.2: the dataset is the audio plus the manifest
    if with_metrics:
        n = build_metrics(outputs, dest / "metrics.csv", ids)
        log.info("metrics.csv: %d rows", n)
        patterns += ["metrics.csv", "metrics_summary.json"]

    api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(repo).private:
        raise RuntimeError(f"{repo} is public; refusing to upload (the dataset must stay private)")
    commit = api.upload_folder(
        folder_path=str(dest), repo_id=repo, repo_type="dataset",
        allow_patterns=patterns,
        # Remove remote audio of records that are no longer in the manifest.
        delete_patterns=["audio/*.wav"] if with_audio else None,
        commit_message=f"Part A dataset: {len(ids)} records",
    )
    revision = commit.oid
    (dest / "hf_revision.txt").write_text(f"https://huggingface.co/datasets/{repo}\n{revision}\n", encoding="utf-8")
    log.info("Uploaded to https://huggingface.co/datasets/%s (private) at revision %s", repo, revision)
    return revision


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.getenv("HF_OUTPUT_REPO", DEFAULT_REPO))
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    ap.add_argument("--dest", type=Path, default=Path("dataset"))
    ap.add_argument("--no-audio", action="store_true", help="upload only the manifest (not a valid deliverable)")
    ap.add_argument("--no-metrics", action="store_true", help="do not upload metrics.csv / metrics_summary.json")
    a = ap.parse_args()
    push(a.repo, a.outputs, a.dest, with_audio=not a.no_audio, with_metrics=not a.no_metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
