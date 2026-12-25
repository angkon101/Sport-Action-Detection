"""Classification metrics with bootstrap confidence intervals."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def topk(logits: np.ndarray, y: np.ndarray, k: int) -> float:
    return float(100 * (np.argsort(-logits, 1)[:, :k] == y[:, None]).any(1).mean())


def bootstrap_ci(correct: np.ndarray, n: int = 2000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    stats = correct[rng.integers(0, len(correct), (n, len(correct)))].mean(1) * 100
    return float(np.percentile(stats, 100 * alpha / 2)), float(np.percentile(stats, 100 * (1 - alpha / 2)))


def summarize(logits: np.ndarray, y: np.ndarray, ucf101_mask: Optional[np.ndarray] = None,
              ci: bool = False) -> Dict[str, float]:
    pred = logits.argmax(1)
    p = _softmax(logits.astype(np.float64))
    labels = np.unique(y)
    pw, rw, fw, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    per_class_recall = np.array([(pred[y == c] == c).mean() for c in labels])
    out = {
        "n": int(len(y)),
        "top1": float(100 * (pred == y).mean()),
        "top5": topk(logits, y, 5),
        "ce_loss": float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()),
        "macro_f1": float(100 * f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(100 * fw),
        "weighted_precision": float(100 * pw),
        "weighted_recall": float(100 * rw),
        "balanced_acc": float(100 * per_class_recall.mean()),
    }
    if ucf101_mask is not None:
        m = ucf101_mask.astype(bool)
        out["top1_ucf101_subset"] = float(100 * (pred[m] == y[m]).mean())
        out["top1_ucfsports_subset"] = float(100 * (pred[~m] == y[~m]).mean()) if (~m).any() else float("nan")
        out["n_ucfsports"] = int((~m).sum())
    if ci or ucf101_mask is not None:
        lo, hi = bootstrap_ci((pred == y).astype(float))
        out["top1_ci95"] = [lo, hi]
    return out


def per_class_table(logits: np.ndarray, y: np.ndarray, classes) -> list:
    pred = logits.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=np.arange(len(classes)), zero_division=0)
    return [{"class": c, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(classes)]
