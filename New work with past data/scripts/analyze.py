"""Aggregate all runs, run post-hoc analyses, write tables (CSV/JSON/LaTeX) and figures.

    python scripts/analyze.py --features v2 --protocol group

Every number used in the paper is written to results/<features>/<protocol>/analysis/paper_numbers.json.
The final model variant is chosen by mean *validation* top-1 across seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cmat_hoi.data.dataset import FeatureStore                 # noqa: E402
from cmat_hoi.evaluation import xai                             # noqa: E402
from cmat_hoi.evaluation.metrics import per_class_table, summarize  # noqa: E402
from cmat_hoi.models import build_model                         # noqa: E402
from cmat_hoi.training.engine import predict                    # noqa: E402
from cmat_hoi.viz import plots                                  # noqa: E402

PRETTY = {
    "visual_meanpool": "ResNet-50 + temporal avg-pool (visual)",
    "allstreams_meanpool": "Temporal avg-pool, 4 streams",
    "hoi_bilstm": "HOI-BiLSTM (thesis baseline)",
    "cmat_hoi": "CMAT-HOI",
    "cmat_hoi_md": "CMAT-HOI + modality dropout",
    "streams_V": "V", "streams_P": "P", "streams_O": "O", "streams_H": "H", "streams_POH": "P+O+H",
    "streams_VP": "V+P", "streams_VPO": "V+P+O",
    "no_cross_attention": "w/o cross-attention", "fusion_concat": "GMFU -> concat+linear",
    "fusion_mean": "GMFU -> mean", "no_transformer": "w/o temporal Transformer",
    "pooling_cls": "pooling: CLS only", "pooling_avg": "pooling: avg only",
}
METRICS = ["top1", "top5", "macro_f1", "weighted_f1", "balanced_acc", "top1_ucf101_subset", "top1_ucfsports_subset"]


def load_runs(base: Path):
    runs = {}
    for rj in sorted(base.glob("*/seed*/result.json")):
        exp = rj.parent.parent.name
        r = json.loads(rj.read_text())
        r["history"] = json.loads((rj.parent / "history.json").read_text())
        r["dir"] = rj.parent
        runs.setdefault(exp, []).append(r)
    return runs


def aggregate(runs):
    rows = {}
    for exp, rs in runs.items():
        row = {"experiment": exp, "name": PRETTY.get(exp, exp), "seeds": len(rs), "params": rs[0]["params"],
               "best_epoch_mean": float(np.mean([r["best_epoch"] for r in rs])),
               "val_top1_mean": float(np.mean([r["val"]["top1"] for r in rs])),
               "last_epoch_val_top1_mean": float(np.mean([r["last_epoch_val_top1"] for r in rs])),
               "train_min_mean": float(np.mean([r["train_time_s"] for r in rs]) / 60),
               "clips_per_s_mean": float(np.mean([r["test_infer_clips_per_s"] for r in rs]))}
        for m in METRICS:
            v = [r["test"].get(m, np.nan) for r in rs]
            row[f"{m}_mean"], row[f"{m}_std"] = float(np.nanmean(v)), float(np.nanstd(v))
        row["top1_seed_values"] = [r["test"]["top1"] for r in rs]
        rows[exp] = row
    return rows


def write_csv(rows, path):
    keys = list(next(iter(rows.values())).keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows.values():
            w.writerow(r)


def pm(row, m, d=2):
    return f"{row[f'{m}_mean']:.{d}f} $\\pm$ {row[f'{m}_std']:.{d}f}"


def latex_table(rows, exps, cols, caption, label, path, bold_best=True):
    exps = [e for e in exps if e in rows]
    if not exps:
        return
    head = {"top1": "Top-1", "top5": "Top-5", "macro_f1": "Macro-F1", "weighted_f1": "W-F1",
            "balanced_acc": "Bal. Acc.", "top1_ucf101_subset": "UCF101 (69)", "top1_ucfsports_subset": "UCF Sports (13)"}
    best = {c: max(rows[e][f"{c}_mean"] for e in exps) for c in cols}
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\columnwidth}{!}{%",
             "\\begin{tabular}{@{}l" + "r" + "c" * len(cols) + "@{}}", "\\toprule",
             "Model & Params & " + " & ".join(head[c] for c in cols) + " \\\\", "\\midrule"]
    for e in exps:
        r = rows[e]
        cells = []
        for c in cols:
            s = pm(r, c, 1)
            if bold_best and abs(r[f"{c}_mean"] - best[c]) < 1e-9:
                s = "\\textbf{" + s + "}"
            cells.append(s)
        lines.append(f"{r['name']} & {r['params'] / 1e6:.2f}M & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    path.write_text("\n".join(lines).replace("->", "$\\rightarrow$"), encoding="utf-8")


def mcnemar(a_correct, b_correct):
    b = int((a_correct & ~b_correct).sum())
    c = int((~a_correct & b_correct).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"a_only": b, "b_only": c, "p_value": float(p)}


def load_model(run_dir, device):
    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    m = build_model(ck["model_cfg"], len(ck["classes"])).to(device)
    m.load_state_dict(ck["model_state"])
    m.use_presence = ck.get("use_presence", False)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="v1")
    ap.add_argument("--run-name", default="robust", help="results/<run-name>/<protocol>")
    ap.add_argument("--protocol", default="group")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from cmat_hoi.system import keep_awake
    keep_awake()                      # block idle sleep while this job runs
    base = ROOT / "results" / args.run_name / args.protocol
    out = base / "analysis"
    fig_dir = ROOT / "paper" / "figures"
    tab_dir = ROOT / "paper" / "tables"
    for d in (out, fig_dir, tab_dir):
        d.mkdir(parents=True, exist_ok=True)
    tag = f"{args.run_name}_{args.protocol}"

    runs = load_runs(base)
    rows = aggregate(runs)
    write_csv(rows, out / "summary.csv")
    numbers = {"summary": rows}
    print(f"[analyze] {len(runs)} experiments:", ", ".join(f"{k}({len(v)})" for k, v in runs.items()))

    store = FeatureStore(ROOT, args.protocol, f"features_{args.features}_packed.pt")
    classes = store.classes
    test = store.split("test").to(args.device)
    y = test.y.cpu().numpy()
    is_sports = [not c.startswith("v_") for c in []]  # placeholder (overwritten below)
    sports_cls = sorted({c["class"] for c in store.manifest if c["source"] == "ucfsports"})
    is_sports = [c in sports_cls for c in classes]

    # ---------------- final-model choice (validation only) ----------------
    cands = [e for e in ("cmat_hoi", "cmat_hoi_md") if e in rows]
    final = max(cands, key=lambda e: rows[e]["val_top1_mean"]) if cands else None
    numbers["final_model"] = final
    numbers["final_model_rule"] = "argmax mean validation top-1 over {cmat_hoi, cmat_hoi_md}"

    # ---------------- tables ----------------
    main_cols = ["top1", "top5", "macro_f1", "top1_ucf101_subset", "top1_ucfsports_subset"]
    latex_table(rows, ["visual_meanpool", "allstreams_meanpool", "hoi_bilstm", "cmat_hoi", "cmat_hoi_md"], main_cols,
                f"Test results ({args.protocol} protocol, mean $\\pm$ s.d. over {len(next(iter(runs.values())))} seeds).",
                f"tab:main_{tag}", tab_dir / f"main_{tag}.tex")
    latex_table(rows, ["streams_V", "streams_P", "streams_O", "streams_H", "streams_POH", "streams_VP", "streams_VPO", "cmat_hoi"],
                ["top1", "top5", "macro_f1"], "Stream ablation with the full CMAT-HOI architecture (test).",
                f"tab:streams_{tag}", tab_dir / f"streams_{tag}.tex")
    latex_table(rows, ["cmat_hoi", "no_cross_attention", "fusion_concat", "fusion_mean", "no_transformer", "pooling_cls", "pooling_avg"],
                ["top1", "top5", "macro_f1"], "Component ablation, all four streams (test).",
                f"tab:components_{tag}", tab_dir / f"components_{tag}.tex", bold_best=True)

    # ---------------- figures from aggregates ----------------
    hist = {PRETTY[e]: [r["history"] for r in runs[e]] for e in ("visual_meanpool", "hoi_bilstm", "cmat_hoi", "cmat_hoi_md") if e in runs}
    if hist:
        plots.training_curves(hist, fig_dir / f"curves_{tag}")
    for name, exps in [("streams", ["streams_V", "streams_P", "streams_O", "streams_H", "streams_POH", "streams_VP", "streams_VPO", "cmat_hoi"]),
                       ("components", ["cmat_hoi", "no_cross_attention", "fusion_concat", "fusion_mean", "no_transformer", "pooling_cls", "pooling_avg"])]:
        ex = [e for e in exps if e in rows]
        if len(ex) > 1:
            lab = ["V+P+O+H (full)" if e == "cmat_hoi" and name == "streams" else
                   ("full model" if e == "cmat_hoi" else PRETTY[e]) for e in ex]
            plots.bar_with_error(lab, [rows[e]["top1_mean"] for e in ex], [rows[e]["top1_std"] for e in ex],
                                 fig_dir / f"ablation_{name}_{tag}", "Test top-1 (%)",
                                 highlight=[ex.index("cmat_hoi")], ylim=(0, 100))

    # ---------------- per-model analyses ----------------
    if final:
        fr = runs[final]
        preds = [np.load(r["dir"] / "test_predictions.npz") for r in fr]
        for p in preds:
            assert (p["y"] == y).all()
        logits0 = preds[0]["logits"]
        pred0 = logits0.argmax(1)

        # significance vs strongest baseline, per seed (paired by seed)
        sig = {}
        for b in ("visual_meanpool", "hoi_bilstm", "allstreams_meanpool"):
            if b in runs:
                bp = {r["seed"]: np.load(r["dir"] / "test_predictions.npz")["logits"].argmax(1) for r in runs[b]}
                sig[b] = {f"seed{r['seed']}": mcnemar(np.load(r["dir"] / "test_predictions.npz")["logits"].argmax(1) == y,
                                                      bp[r["seed"]] == y) for r in fr if r["seed"] in bp}
        numbers["mcnemar_final_vs_baseline"] = sig

        # per-class (mean over seeds)
        pcs = [per_class_table(p["logits"], y, classes) for p in preds]
        f1 = np.mean([[r["f1"] for r in pc] for pc in pcs], 0)
        numbers["per_class_f1_mean"] = dict(zip(classes, f1.round(4).tolist()))
        plots.sorted_per_class(100 * f1, classes, fig_dir / f"per_class_f1_{tag}", "Test F1 (%)",
                               mark=is_sports, mark_label="UCF Sports subclass")
        cm = confusion_matrix(y, pred0, labels=np.arange(len(classes)))
        plots.confusion(cm, classes, fig_dir / f"confusion_{tag}")
        off = [(classes[i], classes[j], int(cm[i, j]), int(cm[i].sum())) for i in range(len(classes))
               for j in range(len(classes)) if i != j and cm[i, j] > 0]
        numbers["top_confusions_seed0"] = sorted(off, key=lambda t: -t[2])[:15]

        # modality masking (all seeds), gates, saliency, attention, coverage
        mask_rows = {}
        for e in ("cmat_hoi", "cmat_hoi_md"):
            if e not in runs:
                continue
            per_seed = [xai.masking_table(load_model(r["dir"], args.device), test) for r in runs[e]]
            agg = []
            for i, row in enumerate(per_seed[0]):
                v = [ps[i]["top1"] for ps in per_seed]
                agg.append({"withheld": row["withheld"], "kept": row["kept"], "top1_mean": float(np.mean(v)),
                            "top1_std": float(np.std(v))})
            mask_rows[e] = agg
        numbers["masking"] = mask_rows
        if mask_rows:
            keep_sets = ["visual+pose+object+hoi", "visual", "pose+object+hoi", "visual+pose", "visual+object+hoi", "pose"]
            series, errs = {}, {}
            for e, agg in mask_rows.items():
                d = {r["kept"]: r for r in agg}
                series[PRETTY[e]] = [d[k]["top1_mean"] for k in keep_sets if k in d]
                errs[PRETTY[e]] = [d[k]["top1_std"] for k in keep_sets if k in d]
            lab = {"visual+pose+object+hoi": "all", "visual": "V only", "pose+object+hoi": "P+O+H\n(no V)",
                   "visual+pose": "V+P", "visual+object+hoi": "V+O+H\n(no P)", "pose": "P only"}
            plots.grouped_bars([lab[k] for k in keep_sets], series, fig_dir / f"masking_{tag}",
                               "Test top-1 (%)", errors=errs, ylim=(0, 100))

        model = load_model(fr[0]["dir"], args.device)
        out0 = predict(model, test)
        if "gates" in out0:
            g = xai.gate_stats(out0["gates"], y, classes, model.streams)
            numbers["gates_seed0"] = g
            gm = np.array([[g["per_class"][c][s] for s in model.streams] for c in classes])
            order = np.argsort(-gm[:, 0])
            pick = list(order[:8]) + list(order[-12:])
            plots.heatmap(gm[pick], [classes[i] for i in pick], [s.upper()[0] for s in model.streams],
                          fig_dir / f"gates_{tag}", cbar_label="Mean gate weight", figsize=(2.8, 4.6))
        sal = xai.joint_saliency(model, test)
        show = [c for c in ("PullUps", "PushUps", "WallPushups", "TennisSwing", "GolfSwing", "SoccerPenalty",
                            "JumpRope", "Punch", "BoxingPunchingBag", "BasketballDunk", "Bowling", "TaiChi") if c in classes]
        sm = np.array([sal[y == classes.index(c)].mean(0) for c in show])
        numbers["joint_saliency_seed0"] = {c: dict(zip(xai.COCO_JOINTS, (100 * r).round(2).tolist())) for c, r in zip(show, sm)}
        plots.heatmap(100 * sm, show, xai.COCO_JOINTS, fig_dir / f"joint_saliency_{tag}", cbar_label="Share of pose gradient (%)",
                      fmt="{:.1f}", figsize=(6.8, 3.4), cmap="Oranges", vmin=None)
        if "temporal_attention" in out0:
            att_cls = [c for c in ("BasketballDunk", "CliffDiving", "HighJump", "JavelinThrow", "LongJump", "PoleVault",
                                   "Rowing", "TaiChi") if c in classes]
            am = np.array([out0["temporal_attention"][y == classes.index(c)].mean(0) for c in att_cls])
            plots.temporal_attention(am, att_cls, fig_dir / f"temporal_attention_{tag}")
            numbers["temporal_attention_entropy_mean"] = float(
                (-(out0["temporal_attention"] * np.log(out0["temporal_attention"] + 1e-12)).sum(1)).mean())
        numbers["coverage_breakdown_seed0"] = xai.detection_coverage_breakdown(
            pred0, y, test.person_mask.numpy(), test.object_mask.numpy())

    # ---------------- dataset / feature audit ----------------
    counts = {s: Counter(store.manifest[i]["class"] for i in store.index[s].tolist()) for s in ("train", "val", "test")}
    plots.dataset_distribution(counts, classes, is_sports, fig_dir / f"dataset_{args.protocol}")
    numbers["split_counts"] = {s: int(len(store.index[s])) for s in store.index}
    audit = {}
    for s in ("train", "val", "test"):
        idx = store.index[s]
        audit[s] = {"clips": int(len(idx)),
                    "pose_nonzero_clips_pct": float(100 * (store.x["pose"][idx].abs().sum((1, 2)) > 0).float().mean()),
                    "object_nonzero_clips_pct": float(100 * (store.x["object"][idx].abs().sum((1, 2)) > 0).float().mean()),
                    "person_frame_coverage_pct": float(100 * store.person_mask[idx].float().mean()),
                    "object_frame_coverage_pct": float(100 * store.object_mask[idx].float().mean())}
    numbers["feature_audit"] = audit

    (out / "paper_numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
    print(json.dumps({k: rows[k]["top1_mean"] for k in rows}, indent=1))
    print("[analyze] final model:", final)
    print("[analyze] audit:", json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
