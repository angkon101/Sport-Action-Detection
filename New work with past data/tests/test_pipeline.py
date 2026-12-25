"""Regression tests for the properties the paper's claims depend on.

    python -m pytest tests -q
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cmat_hoi.data.splits import clip_group, group_protocol, leakage_report  # noqa: E402
from cmat_hoi.features.derive import derive_streams                         # noqa: E402
from cmat_hoi.models import build_model                                     # noqa: E402
from cmat_hoi.training.losses import FocalLossWithSmoothing                 # noqa: E402

SPLITS = ROOT / "data" / "splits"


@pytest.mark.skipif(not (SPLITS / "manifest.json").exists(), reason="run scripts/make_splits.py first")
def test_group_protocol_has_no_leakage():
    clips = json.loads((SPLITS / "manifest.json").read_text())
    assign = json.loads((SPLITS / "protocol_group.json").read_text())
    assert len(assign) == len(clips) == 9151
    assert leakage_report(clips, assign)["test_clips_with_group_in_train"] == 0
    val_groups = {c["group"] for c in clips if assign[c["id"]] == "val"}
    test_groups = {c["group"] for c in clips if assign[c["id"]] == "test"}
    assert not (val_groups & test_groups)


def test_group_assignment_rules():
    clips = [{"id": f"A/v_A_g{g:02d}_c01", "class": "A", "stem": f"v_A_g{g:02d}_c01"} for g in range(1, 26)]
    a = group_protocol(clips)
    assert a["A/v_A_g07_c01"] == "test" and a["A/v_A_g08_c01"] == "val" and a["A/v_A_g11_c01"] == "train"
    assert clip_group("Diving-Side", "2538-12_70246") == "ucfsports:Diving-Side:2538"


def _raw(person=True, obj=True, T=4):
    kp = np.tile(np.linspace(10, 100, 17)[:, None], (1, 2)).astype(np.float32)
    P = {"boxes": np.zeros((1, 4), np.float32), "scores": np.array([0.9], np.float32),
         "keypoints": kp[None], "kp_scores": np.ones((1, 17), np.float32)}
    E = {"boxes": np.zeros((0, 4), np.float32), "scores": np.zeros(0, np.float32), "keypoints": np.zeros((0, 17, 2), np.float32),
         "kp_scores": np.zeros((0, 17), np.float32)}
    O = {"boxes": np.array([[50, 50, 70, 70]], np.float32), "labels": np.array([37], np.int16), "scores": np.array([0.9], np.float32)}
    EO = {"boxes": np.zeros((0, 4), np.float32), "labels": np.zeros(0, np.int16), "scores": np.zeros(0, np.float32)}
    return {"frame_hw": (240, 320), "persons": [P if person else E] * T, "objects": [O if obj else EO] * T}


def test_derive_shapes_and_missing_handling():
    s, m = derive_streams(_raw())
    assert s["pose"].shape == (4, 85) and s["object"].shape == (4, 7) and s["hoi"].shape == (4, 16)
    assert m["person"].all() and m["object"].all() and s["hoi"].abs().sum() > 0
    s, m = derive_streams(_raw(person=False))
    assert not m["person"].any() and s["pose"].abs().sum() == 0
    assert s["hoi"].abs().sum() == 0, "HOI must be zero without a person (v1 bug: distance to image corner)"


def test_all_model_variants_forward_backward():
    x = {"visual": torch.randn(2, 16, 2048), "pose": torch.randn(2, 16, 85), "object": torch.randn(2, 16, 7),
         "hoi": torch.randn(2, 16, 16)}
    import yaml
    cfg = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text())
    for name, mc in cfg["experiments"].items():
        m = build_model(mc, 82).train()
        out = m(x)
        assert out["logits"].shape == (2, 82), name
        out["logits"].sum().backward()


def test_focal_loss_reduces_to_ce():
    logits, y = torch.randn(8, 5), torch.randint(0, 5, (8,))
    ce = torch.nn.functional.cross_entropy(logits, y)
    assert torch.allclose(FocalLossWithSmoothing(gamma=0, smoothing=0)(logits, y), ce, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
def test_fp32_detector_returns_detections():
    """Guards the v1 failure: FP16 autocast made torchvision detectors return nothing."""
    import glob
    vids = sorted(glob.glob(str(ROOT.parent / "Model Data" / "Train" / "Archery" / "*.avi")))
    if not vids:
        pytest.skip("videos not available")
    from cmat_hoi.features.extractor import FourStreamExtractor, sample_frames
    ex = FourStreamExtractor()
    raw = ex.detections(sample_frames(vids[0])[:4])
    assert sum(len(p["scores"]) for p in raw["persons"]) > 0
