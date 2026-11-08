"""Download audio from the Hugging Face dataset repos listed in hf_sources.json.

Each source is {name, repo_id, audio_prefix, synthetic, revision}. To add a repo,
append an entry to hf_sources.json (or pass --repo owner/name for a one-off).
Files land in data/<name>_<original stem>.<ext> so clips from different repos
never collide, and provenance is appended to data/dataset_manifest.json, which
the pipeline reads to fill each record's `source` block.

usage: uv run python scripts/fetch_hf_audio.py [--source NAME] [--repo ID] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"}
REGISTRY = Path("hf_sources.json")
MANIFEST = Path("data/dataset_manifest.json")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fetch_hf_audio")


def fetch_source(src: dict, out_dir: Path, limit: int | None) -> list[dict]:
    api = HfApi()
    repo_id = src["repo_id"]
    name = src["name"]
    revision = src.get("revision") or api.dataset_info(repo_id).sha  # pin the commit
    log.info("%s: %s @ %s", name, repo_id, revision)

    prefix = src.get("audio_prefix") or ""
    files = sorted(
        f for f in api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
        if f.startswith(prefix) and Path(f).suffix.lower() in AUDIO_EXT
    )
    if limit:
        files = files[:limit]
    log.info("%s: %d audio files to fetch", name, len(files))

    # Seed/reference Hindi text, if the repo ships a manifest.jsonl: enables WER/CER.
    refs: dict[str, str] = {}
    try:
        mp = hf_hub_download(repo_id, "manifest.jsonl", repo_type="dataset", revision=revision)
        for line in Path(mp).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            refs[Path(r.get("audio", "")).stem] = " ".join(s_.get("hi_text", "") for s_ in r.get("sentences", []))
    except Exception:
        log.info("%s: no manifest.jsonl, so no reference text", name)

    tmp = out_dir / ".hf_tmp" / name
    entries: list[dict] = []
    for i, rel in enumerate(files, 1):
        dst = out_dir / f"{name}_{Path(rel).stem}{Path(rel).suffix.lower()}"
        if not dst.exists():
            got = hf_hub_download(repo_id, rel, repo_type="dataset", revision=revision, local_dir=tmp)
            shutil.move(got, dst)
        dur = round(sf.info(str(dst)).duration, 2)
        entries.append({
            "clip": dst.name,
            "dataset": name,
            "style": "synthetic" if src.get("synthetic") else "natural",
            "duration": dur,
            "slice_start": 0.0,
            "slice_end": dur,
            "synthetic": bool(src.get("synthetic", False)),
            "reference_text": refs.get(Path(rel).stem),
            "source_file": f"hf://datasets/{repo_id}@{revision}/{rel}",
        })
        if i % 100 == 0 or i == len(files):
            log.info("%s: %d/%d", name, i, len(files))
    shutil.rmtree(tmp, ignore_errors=True)
    return entries


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", help="name from hf_sources.json (repeatable); default all")
    ap.add_argument("--repo", help="one-off dataset repo id, not in the registry")
    ap.add_argument("--synthetic", action="store_true", help="with --repo: mark clips as synthetic")
    ap.add_argument("--limit", type=int, help="max files per source (for trials)")
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    sources = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else []
    if args.repo:
        sources = [{"name": args.repo.split("/")[-1][:12], "repo_id": args.repo,
                    "audio_prefix": "", "synthetic": args.synthetic}]
    elif args.source:
        sources = [s for s in sources if s["name"] in args.source]
    if not sources:
        log.error("No sources selected (check hf_sources.json).")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else []
    known = {e["clip"] for e in manifest}
    for src in sources:
        for e in fetch_source(src, args.out, args.limit):
            if e["clip"] not in known:
                manifest.append(e)
                known.add(e["clip"])
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Manifest now lists %d clips: %s", len(manifest), MANIFEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
