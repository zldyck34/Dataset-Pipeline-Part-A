"""Run the aligner over tests/data/*.json controlled clips.

Each JSON carries the construction layout (``true``) of a concatenated clip:
word audio chunks separated by inserted silence. That layout is acoustic
ground truth for onset/offset experiments; it is *synthetic*, not human.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aligner.vakyansh import VakyanshAligner  # noqa: E402
from src.schema import Transcript  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "tests" / "data"))
    ap.add_argument("--model-id", default="Harveenchadha/vakyansh-wav2vec2-hindi-him-4200")
    ap.add_argument("--refinement", default="separator",
                    choices=["none", "separator", "acoustic"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    aligner = VakyanshAligner(model_id=args.model_id, refinement=args.refinement,
                              device=args.device)
    aligner.load(args.device)
    print(f"loaded {args.model_id} refinement={args.refinement} device={args.device}")

    out = open(args.out, "w", encoding="utf-8")
    for meta_path in sorted(Path(args.data_dir).glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        audio_path = meta_path.with_suffix(".wav")
        words = meta["words"]
        tr = Transcript(text=" ".join(words))
        alignment = aligner.align(audio_path, tr)
        rec = {
            "clip": meta_path.stem,
            "duration": meta.get("duration"),
            "n_transcript_words": len(words),
            "words": [
                {"word": w.word, "start": w.start, "end": w.end,
                 "score": w.score, "index": w.index, "status": w.status}
                for w in alignment.words
            ],
            "status": alignment.status,
            "reason": alignment.reason,
            "method": alignment.method,
            "score": alignment.score,
            "failed_words": alignment.failed_words,
            "diagnostics": alignment.diagnostics,
        }
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{meta_path.stem}: status={alignment.status} words={len(alignment.words)}/"
              f"{len(words)} reason={alignment.reason}")
    out.close()


if __name__ == "__main__":
    main()
