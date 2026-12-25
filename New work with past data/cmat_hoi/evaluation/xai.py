"""Post-hoc analyses / explainability for a trained CMAT-HOI checkpoint.

* modality masking    : replace streams by the learned missing token at test time
* gate statistics     : GMFU gate means per class
* joint saliency      : |d logit_pred / d pose| aggregated per COCO joint
* temporal attention  : attention-pooling weights per frame
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List

import numpy as np
import torch

from ..data.dataset import SplitDataset
from ..training.engine import predict
from .metrics import summarize

COCO_JOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
               "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]


def masking_table(model, ds: SplitDataset) -> List[Dict]:
    """Accuracy when every subset of streams is withheld at inference."""
    streams = model.streams
    dev = ds.y.device
    n = len(ds.y)
    rows = []
    for r in range(len(streams)):
        for drop in combinations(streams, r):
            present = {s: torch.full((n,), s not in drop, dtype=torch.bool, device=dev) for s in streams}
            m = summarize(predict(model, ds, present=present)["logits"], ds.y.cpu().numpy())
            rows.append({"withheld": "+".join(drop) or "none", "kept": "+".join(s for s in streams if s not in drop),
                         "top1": m["top1"], "top5": m["top5"], "macro_f1": m["macro_f1"]})
    return rows


def gate_stats(gates: np.ndarray, y: np.ndarray, classes, streams) -> Dict:
    g = gates.mean(1)                                          # [N, M] frame-averaged
    per_class = {classes[c]: dict(zip(streams, g[y == c].mean(0).round(4).tolist())) for c in np.unique(y)}
    return {"global_mean": dict(zip(streams, g.mean(0).round(4).tolist())),
            "global_std": dict(zip(streams, g.std(0).round(4).tolist())), "per_class": per_class}


def joint_saliency(model, ds: SplitDataset, batch_size: int = 64) -> np.ndarray:
    """Per-sample normalised saliency over 17 joints (position+visibility+velocity grads). [N,17]"""
    model.eval()
    out = []
    for s in range(0, len(ds.y), batch_size):
        xb = {k: v[s:s + batch_size].float().clone() for k, v in ds.x.items()}
        xb["pose"].requires_grad_(True)
        logits = model(xb)["logits"]
        pred = logits.argmax(-1)
        logits.gather(1, pred[:, None]).sum().backward()
        g = xb["pose"].grad.abs().sum(1)                       # [B,85]
        pos = g[:, :51].reshape(-1, 17, 3).sum(-1)
        vel = g[:, 51:].reshape(-1, 17, 2).sum(-1)
        sj = pos + vel
        out.append((sj / sj.sum(1, keepdim=True).clamp_min(1e-12)).detach().cpu())
    return torch.cat(out).numpy()


def detection_coverage_breakdown(pred: np.ndarray, y: np.ndarray, person_mask: np.ndarray,
                                 object_mask: np.ndarray) -> List[Dict]:
    """Accuracy as a function of how many frames had a person / object detected."""
    rows = []
    cov = (person_mask.mean(1) + object_mask.mean(1)) / 2
    for lo, hi, name in [(0, 0.25, "<25%"), (0.25, 0.75, "25-75%"), (0.75, 1.01, ">=75%")]:
        m = (cov >= lo) & (cov < hi)
        if m.any():
            rows.append({"coverage": name, "n": int(m.sum()), "top1": float(100 * (pred[m] == y[m]).mean())})
    return rows
