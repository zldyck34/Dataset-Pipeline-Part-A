"""Package the mid-term deliverables into <IITcode>_midterm_submission.zip.

Per Mid-Term Submission Guidelines Section 2:
The ZIP archive must contain exactly:
  report/<IITcode>_midterm_report.pdf
  code/
  dataset/manifest.jsonl
  dataset/hf_link.txt

Usage:
  uv run python scripts/package_submission.py --iit-code IITD --password <password>
"""
from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path


def package_submission(iit_code: str, password: str | None = None, output_zip: Path | None = None) -> int:
    """Package midterm report, source code, and dataset into delivery archive."""
    iit_code = iit_code.upper().strip()
    root_dir = Path.cwd()
    output_zip = output_zip or root_dir / f"{iit_code}_midterm_submission.zip"
    print(f"=== PACKAGING MID-TERM SUBMISSION: {iit_code} ===")

    report = find_report(root_dir, iit_code)
    manifest = root_dir / "dataset" / "manifest.jsonl"
    if not manifest.exists():
        print(f"[ERROR] manifest.jsonl not found at {manifest}!", file=sys.stderr)
        print("        Run 'uv run python scripts/export_manifest.py' first.", file=sys.stderr)
        return 1
    hf_link = ensure_hf_link(root_dir / "dataset")

    with tempfile.TemporaryDirectory() as tmp_dir:
        staging = Path(tmp_dir)
        for folder in ("report", "code", "dataset"):
            (staging / folder).mkdir()
        if report:
            shutil.copyfile(report, staging / "report" / f"{iit_code}_midterm_report.pdf")
        shutil.copyfile(manifest, staging / "dataset" / "manifest.jsonl")
        shutil.copyfile(hf_link, staging / "dataset" / "hf_link.txt")
        copy_committed_code(root_dir, staging / "code")
        contents = write_zip(staging, output_zip, password)

    print(f"\n[SUCCESS] Packaged submission archive: {output_zip} ({output_zip.stat().st_size / (1024*1024):.2f} MB)")
    print("\nContents of archive:")
    for info in contents[:15]:
        print(f"  {info.filename} ({info.file_size} bytes)")
    if len(contents) > 15:
        print(f"  ... and {len(contents) - 15} more files.")
    return 0


def find_report(root_dir: Path, iit_code: str) -> Path | None:
    named = root_dir / "report" / f"{iit_code}_midterm_report.pdf"
    for path in (named, root_dir / "report" / "midterm_report.pdf"):
        if path.exists():
            return path
    print(f"[WARNING] Report PDF not found at {named} (or report/midterm_report.pdf).", file=sys.stderr)
    print("          Ensure you place your 4-page report PDF in report/ before final upload.", file=sys.stderr)
    return None


def ensure_hf_link(dataset_dir: Path) -> Path:
    """Return hf_link.txt, creating it from the last upload, or as a template to fill in."""
    link = dataset_dir / "hf_link.txt"
    revision = dataset_dir / "hf_revision.txt"
    if link.exists():
        return link
    if revision.exists():
        # Written by scripts/push_to_hf.py after the upload: URL, then commit hash.
        url, commit = (revision.read_text(encoding="utf-8").split() + ["", ""])[:2]
        link.write_text(f"URL: {url}\nRevision: {commit}\n", encoding="utf-8")
        return link

    print(f"[WARNING] hf_link.txt not found at {link}.", file=sys.stderr)
    print("          Creating a template at dataset/hf_link.txt. Please update with your HF repo URL and commit hash.", file=sys.stderr)
    link.write_text(
        "# Private Hugging Face Dataset repository shared with Sarvam\n"
        "URL: https://huggingface.co/datasets/<your-org>/<dataset-repo>\n"
        "Revision: <commit-hash>\n",
        encoding="utf-8",
    )
    return link


def copy_committed_code(root_dir: Path, dest: Path) -> None:
    """Copy only what is committed, so local data and secrets can never slip in."""
    archive = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"], cwd=root_dir, check=True, capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")


def open_zip(path: Path, password: str | None) -> zipfile.ZipFile:
    if password:
        try:
            import pyzipper
        except ImportError:
            print("[WARNING] pyzipper not installed; falling back to unencrypted zip.", file=sys.stderr)
        else:
            zf = pyzipper.AESZipFile(path, "w", compression=pyzipper.ZIP_DEFLATED, encryption=pyzipper.WZ_AES)
            zf.setpassword(password.encode("utf-8"))
            print("\n[ENCRYPTED] Archive secured with AES-256 password encryption.")
            return zf
    return zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED)


def write_zip(folder: Path, output_zip: Path, password: str | None) -> list[zipfile.ZipInfo]:
    """Zip everything in the folder; return the list of files written."""
    output_zip.unlink(missing_ok=True)
    with open_zip(output_zip, password) as zf:
        for path in folder.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(folder))
        return zf.infolist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iit-code", type=str, default="IITX", help="Your contingent IIT code (e.g. IITB, IITD, IITKGP, IITM)")
    ap.add_argument("--password", type=str, default=None, help="Password for submission ZIP archive")
    ap.add_argument("--output", type=Path, default=None, help="Destination zip path")
    args = ap.parse_args()
    return package_submission(args.iit_code, args.password, args.output)


if __name__ == "__main__":
    sys.exit(main())
