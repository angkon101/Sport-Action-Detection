"""Shared helpers for the apps."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_CKPT = ROOT / "checkpoints" / "cmat_hoi_final.pt"


def load_recognizer(ckpt=None):
    from cmat_hoi.inference import ActionRecognizer
    path = Path(ckpt) if ckpt else DEFAULT_CKPT
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run: python scripts/export_model.py")
    return ActionRecognizer(path)
