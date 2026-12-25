"""Publication figures (matplotlib, print-oriented, light surface).

Colour roles follow a validated categorical order (blue, orange, aqua, yellow,
magenta, green, violet, red) assigned by entity, never by rank; magnitudes use
a single-hue sequential map; no dual axes; thin marks; direct labels sparingly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
STREAM_COLOR = {"visual": CAT[0], "pose": CAT[1], "object": CAT[2], "hoi": CAT[3]}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300,
    "savefig.bbox": "tight", "figure.dpi": 110})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def training_curves(histories: Dict[str, List[List[dict]]], path: Path):
    """histories: {label: [history_seed0, history_seed1, ...]} -> val top-1 & train loss (mean +/- sd)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for i, (label, hs) in enumerate(histories.items()):
        c = CAT[i % len(CAT)]
        E = min(len(h) for h in hs)
        ep = np.arange(1, E + 1)
        for ax, key in zip(axes, ("train_loss", "val_top1")):
            a = np.array([[r[key] for r in h[:E]] for h in hs])
            m, s = a.mean(0), a.std(0)
            ax.plot(ep, m, color=c, lw=1.5, label=label)
            ax.fill_between(ep, m - s, m + s, color=c, alpha=0.15, lw=0)
    axes[0].set(xlabel="Epoch", ylabel="Training loss (focal)", title="(a) Training loss")
    axes[1].set(xlabel="Epoch", ylabel="Validation top-1 (%)", title="(b) Validation accuracy")
    axes[1].legend(loc="lower right", fontsize=7)
    _save(fig, path)


def bar_with_error(labels: Sequence[str], means, stds, path: Path, ylabel: str, title: str = "",
                   highlight: Sequence[int] = (), ref: float = None, ref_label: str = "", ylim=None):
    fig, ax = plt.subplots(figsize=(max(3.4, 0.42 * len(labels) + 1), 2.6))
    x = np.arange(len(labels))
    colors = [CAT[1] if i in highlight else CAT[0] for i in range(len(labels))]
    ax.bar(x, means, width=0.62, color=colors, edgecolor="white", linewidth=1)
    ax.errorbar(x, means, yerr=stds, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    for xi, m, sd in zip(x, means, stds):
        ax.text(xi, m + sd + 1.0, f"{m:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    if ref is not None:
        ax.axhline(ref, color=INK2, lw=0.8, ls="--")
        ax.text(len(labels) - 0.5, ref, ref_label, ha="right", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set(ylabel=ylabel, title=title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def grouped_bars(groups: Sequence[str], series: Dict[str, Sequence[float]], path: Path, ylabel: str,
                 title: str = "", errors: Dict[str, Sequence[float]] = None, ylim=None):
    fig, ax = plt.subplots(figsize=(max(3.4, 0.9 * len(groups) + 1.2), 2.6))
    k = len(series)
    w = 0.8 / k
    x = np.arange(len(groups))
    for i, (name, vals) in enumerate(series.items()):
        xs = x - 0.4 + w / 2 + i * w
        ax.bar(xs, vals, width=w * 0.92, color=CAT[i], label=name, edgecolor="white", linewidth=0.8)
        if errors and name in errors:
            ax.errorbar(xs, vals, yerr=errors[name], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
        errs = errors[name] if errors and name in errors else [0] * len(vals)
        for xi, v, e in zip(xs, vals, errs):
            ax.text(xi, v + e + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(x, groups)
    ax.set(ylabel=ylabel, title=title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=7, ncol=min(k, 4), loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def heatmap(mat: np.ndarray, rows: Sequence[str], cols: Sequence[str], path: Path, title: str = "",
            cbar_label: str = "", fmt: str = "{:.2f}", annotate: bool = True, figsize=None, cmap="Blues",
            vmin=0):
    fig, ax = plt.subplots(figsize=figsize or (0.5 * len(cols) + 2.2, 0.22 * len(rows) + 1.0))
    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=vmin)
    short = max(len(c) for c in cols) <= 2
    ax.set_xticks(range(len(cols)), cols, rotation=0 if short else 45, ha="center" if short else "right")
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    if annotate:
        lo = mat.min() if vmin is None else vmin
        thr = lo + (mat.max() - lo) * 0.6
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=5.5,
                        color="white" if mat[i, j] > thr else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(cbar_label)
    cb.outline.set_visible(False)
    ax.set_title(title)
    _save(fig, path)


def confusion(cm: np.ndarray, classes: Sequence[str], path: Path):
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=3.6)
    ax.set_yticks(range(len(classes)), classes, fontsize=3.6)
    ax.set(xlabel="Predicted class", ylabel="True class")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01)
    cb.set_label("Row-normalised rate")
    cb.outline.set_visible(False)
    _save(fig, path)


def sorted_per_class(values: Sequence[float], classes: Sequence[str], path: Path, xlabel: str,
                     mark: Sequence[bool] = None, mark_label: str = ""):
    order = np.argsort(values)
    v = np.asarray(values)[order]
    c = [classes[i] for i in order]
    fig, ax = plt.subplots(figsize=(3.5, 9.5))
    colors = [CAT[1] if (mark is not None and mark[i]) else CAT[0] for i in order]
    ax.barh(range(len(v)), v, color=colors, height=0.75)
    ax.set_yticks(range(len(v)), c, fontsize=4.6)
    ax.set(xlabel=xlabel, ylim=(-0.6, len(v) - 0.4))
    ax.grid(axis="y", visible=False)
    if mark is not None:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=CAT[0], label="UCF101"), Patch(color=CAT[1], label=mark_label)],
                  loc="lower right", fontsize=6)
    _save(fig, path)


def dataset_distribution(counts: Dict[str, Dict[str, int]], classes, is_sports, path: Path):
    """counts: {split: {class: n}} -> stacked horizontal bars per class (log not needed: show actual)."""
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x = np.arange(len(classes))
    bottom = np.zeros(len(classes))
    for i, s in enumerate(("train", "val", "test")):
        vals = np.array([counts[s].get(c, 0) for c in classes])
        ax.bar(x, vals, bottom=bottom, color=CAT[i], width=0.8, label=s, edgecolor="white", linewidth=0.3)
        bottom += vals
    ax.set_xticks(x, classes, rotation=90, fontsize=3.8)
    for t, sp in zip(ax.get_xticklabels(), is_sports):
        if sp:
            t.set_color(CAT[7])
    ax.set(ylabel="Clips")
    ax.legend(ncol=3, fontsize=7, loc="upper right")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def temporal_attention(att: np.ndarray, labels: Sequence[str], path: Path):
    heatmap(att, labels, [str(i + 1) for i in range(att.shape[1])], path, title="",
            cbar_label="Attention weight", annotate=False, figsize=(4.2, 0.26 * len(labels) + 0.9))
