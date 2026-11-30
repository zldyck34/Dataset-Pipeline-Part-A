import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

DATA_DIR = ROOT / "tests" / "data"


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: tests requiring model download/load")


@pytest.fixture(scope="session")
def model_dir():
    import os
    env = os.environ.get("VAKYANSH_MODEL_DIR", "")
    if env:
        cand = Path(env)
        if cand.is_dir():
            return str(cand)
    default = Path.home() / ".cache" / "huggingface" / "hub" / "models--Harveenchadha--vakyansh-wav2vec2-hindi-him-4200" / "snapshots"
    if default.is_dir():
        snaps = sorted(default.iterdir())
        if snaps:
            return str(snaps[-1])
    return "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200"


@pytest.fixture(scope="session")
def aligner(model_dir):
    from src.aligner.vakyansh import VakyanshAligner
    a = VakyanshAligner(model_id=model_dir, refinement="acoustic")
    a.load("cpu")
    return a
