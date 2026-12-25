"""Vector architecture diagram for the paper (no result numbers baked in).

    python scripts/draw_architecture.py   -> paper/figures/architecture.{pdf,png}
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, INK2 = "#0b0b0b", "#52514e"
S = {"visual": "#2a78d6", "pose": "#eb6834", "object": "#1baf7a", "hoi": "#eda100"}
NEUTRAL = "#f3f2ef"


def box(ax, x, y, w, h, title, sub="", edge=INK2, fill="white", lw=1.0, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fill, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), title, ha="center", va="center", fontsize=fs,
            fontweight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fs - 1.4, color=INK2)


def arrow(ax, x0, y0, x1, y1, color=INK2, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.9,
                                 color=color, linestyle=ls, shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(7.16, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.27, 0.925, 0.46, 0.06, "Video clip: T = 16 uniformly sampled frames", fill=NEUTRAL)
    cols = [("visual", 0.02, "Visual", "ResNet-50  [16 x 2048]"),
            ("pose", 0.265, "Pose", "Keypoint R-CNN  [16 x 85]"),
            ("object", 0.51, "Object", "Faster R-CNN  [16 x 7]"),
            ("hoi", 0.755, "HOI geometry", "limb-object  [16 x 16]")]
    w = 0.225
    for k, x, t, s in cols:
        arrow(ax, 0.5, 0.925, x + w / 2, 0.865)
        box(ax, x, 0.79, w, 0.075, t, s, edge=S[k], lw=1.4)
        arrow(ax, x + w / 2, 0.79, x + w / 2, 0.745)
        box(ax, x, 0.675, w, 0.07, "Stem (d = 256)", "Linear, LN, +Conv1D, GELU", edge=S[k])
    ax.text(0.5, 0.645, "missing / dropped stream  ->  learned missing-token sequence (modality dropout, p = 0.2)",
            ha="center", va="center", fontsize=5.8, color=INK2, style="italic",
            bbox=dict(fc="white", ec="none", pad=1.2))

    box(ax, 0.265, 0.545, 0.47, 0.07, "Bi-directional cross-attention (4 heads)",
        "pose queries object  |  object queries pose  (residual + LN)", edge=INK2)
    for k, x, *_ in cols[1:3]:
        arrow(ax, x + w / 2, 0.675, x + w / 2 if k == "pose" else x + w / 2, 0.615, color=S[k])
    box(ax, 0.10, 0.425, 0.80, 0.07, "Gated multimodal fusion unit (GMFU)",
        "g_t = softmax(MLP[V_t; P_t; O_t; H_t]) in R^4,   F_t = LN(sum_m g_t,m  X_m,t)", edge=INK2)
    arrow(ax, cols[0][1] + w / 2, 0.675, cols[0][1] + w / 2, 0.495, color=S["visual"])
    arrow(ax, cols[3][1] + w / 2, 0.675, cols[3][1] + w / 2, 0.495, color=S["hoi"])
    arrow(ax, 0.39, 0.545, 0.39, 0.495, color=S["pose"])
    arrow(ax, 0.61, 0.545, 0.61, 0.495, color=S["object"])

    arrow(ax, 0.5, 0.425, 0.5, 0.385)
    box(ax, 0.10, 0.305, 0.80, 0.08, "Temporal Transformer encoder (3 Pre-LN layers, 8 heads, d_ff = 1024)",
        "[CLS] + sinusoidal positional encoding, 17 tokens, final LayerNorm", edge=INK2)
    pools = ["[CLS] token", "attention pool", "average pool", "max pool"]
    for i, p in enumerate(pools):
        x = 0.10 + i * 0.205
        arrow(ax, 0.5, 0.305, x + 0.0975, 0.255)
        box(ax, x, 0.20, 0.185, 0.055, p, fs=6.6, fill=NEUTRAL, edge=NEUTRAL)
        arrow(ax, x + 0.0975, 0.20, 0.5, 0.145)
    box(ax, 0.22, 0.06, 0.56, 0.085, "MLP head 1024 - 512 - 256 - 82",
        "LN, GELU, dropout 0.3 / 0.2;  focal loss (gamma 1.5) + label smoothing 0.08", edge=INK2)

    out = ROOT / "paper" / "figures" / "architecture"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
