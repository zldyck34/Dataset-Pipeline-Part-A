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
import fnmatch
import json
import logging
import os
import shutil
import sys
from pathlib import Path

import soundfile as sf
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

load_dotenv()

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus"}
REGISTRY = Path("hf_sources.json")
MANIFEST = Path("data/dataset_manifest.json")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fetch_hf_audio")


def map_corpus(label: str | None, mapping: dict | None) -> str | None:
    """Rename an upstream corpus label using exact or glob keys from hf_sources.json."""
    if not label or not mapping:
        return label
    for pattern, new in mapping.items():
        if fnmatch.fnmatchcase(label, pattern):
            return new
    return label


def fetch_source(src: dict, out_dir: Path, limit: int | None) -> list[dict]:
    api = HfApi(token=os.getenv("HF_TOKEN") or None)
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

    # The repo's own manifest.jsonl (if any): reference Hindi text for WER/CER and,
    # for synthetic sets, the §5.2 provenance (text corpus, TTS model, voice, speaker).
    meta: dict[str, dict] = {}
    try:
        mp = hf_hub_download(repo_id, "manifest.jsonl", repo_type="dataset", revision=revision)
        for line in Path(mp).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                meta[r.get("audio", "")] = r
    except Exception:
        log.info("%s: no manifest.jsonl, so no reference text or upstream provenance", name)

    # Local names: <name>_<stem>, or <name>_<sub__dir__stem> if stems would collide.
    stems = [Path(f).stem for f in files]
    flat = len(set(stems)) != len(stems)

    def local_name(rel: str) -> str:
        p = Path(rel)
        base = rel[len(prefix):].lstrip("/\\") if flat else p.name
        return f"{name}_{Path(base).with_suffix('').as_posix().replace('/', '__')}{p.suffix.lower()}"

    todo = [rel for rel in files if not (out_dir / local_name(rel)).exists()]
    tmp = out_dir / ".hf_tmp" / name
    if todo:
        # One snapshot call fetches in parallel; far faster than one request per file.
        for c0 in range(0, len(todo), 500):
            chunk = todo[c0 : c0 + 500]
            snapshot_download(repo_id, repo_type="dataset", revision=revision,
                              allow_patterns=chunk, local_dir=tmp, max_workers=8)
            for rel in chunk:
                shutil.move(str(tmp / rel), out_dir / local_name(rel))
            log.info("%s: downloaded %d/%d", name, min(c0 + 500, len(todo)), len(todo))

    entries: list[dict] = []
    for rel in files:
        dst = out_dir / local_name(rel)
        dur = round(sf.info(str(dst)).duration, 2)
        up = meta.get(rel) or {}
        up_src = up.get("source") if isinstance(up.get("source"), dict) else {}
        ref = " ".join(s_.get("hi_text", "") for s_ in up.get("sentences", [])).strip() or None
        synthetic = bool(up_src.get("synthetic", src.get("synthetic", False)))
        entries.append({
            "clip": dst.name,
            "dataset": name,
            "style": "synthetic" if synthetic else "natural",
            "duration": dur,
            "slice_start": float(up_src.get("start", 0.0)) if not synthetic else 0.0,
            "slice_end": float(up_src.get("end", dur)) if not synthetic else dur,
            "synthetic": synthetic,
            # §5.2: for synthetic Hindi, corpus = where the TEXT came from, source_file =
            # the generated audio file, plus the generating model and voice.
            # corpus_map (hf_sources.json) renames upstream labels; keys may be globs ("llm:*").
            "corpus": map_corpus(up_src.get("corpus"), src.get("corpus_map")) or src.get("corpus") or name,
            "model": up_src.get("model") or src.get("model"),
            "voice": up_src.get("voice") or src.get("voice"),
            "speaker_id": up.get("speaker_id"),
            "reference_text": ref,
            "source_file": f"hf://datasets/{repo_id}@{revision}/{rel}",
        })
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
    index = {e["clip"]: i for i, e in enumerate(manifest)}
    for src in sources:
        for e in fetch_source(src, args.out, args.limit):
            if e["clip"] in index:
                manifest[index[e["clip"]]] = e      # refresh provenance
            else:
                index[e["clip"]] = len(manifest)
                manifest.append(e)
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Manifest now lists %d clips: %s", len(manifest), MANIFEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
