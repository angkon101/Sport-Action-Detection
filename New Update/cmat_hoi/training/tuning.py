"""Validation-only hyper-parameter selection.

For each model family a small grid over learning rate, weight decay and dropout
is trained with seed 0 and ranked by best validation top-1. The test split is
never evaluated (``evaluate_test=False``). The winning settings are written to
``configs/tuned_<features>_<protocol>.yaml`` and applied by run_experiments.py
to every experiment of that family (including ablations).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Dict

import yaml

from .engine import train_and_evaluate

GRID = {"lr": [4e-4, 2e-4, 1e-4], "weight_decay": [1e-4, 5e-2], "dropout": [0.2, 0.3]}
FAMILIES = {  # family -> (representative experiment config, baseline dropout value in the grid's place)
    "cmat_hoi": {"model": "cmat_hoi"},
    "meanpool_mlp": {"model": "meanpool_mlp", "streams": ["visual"]},
    "hoi_bilstm": {"model": "hoi_bilstm"},
}
DROPOUT_SCALE = {"cmat_hoi": 1.0, "meanpool_mlp": 2.5, "hoi_bilstm": 1.5}   # family defaults: 0.2 / 0.5 / 0.3


def tune(store, out_root: Path, tuned_path: Path, use_presence: bool, log=print) -> Dict:
    chosen, table = {}, {}
    for fam, base in FAMILIES.items():
        streams = base.get("streams", ["visual", "pose", "object", "hoi"])
        tr, va, te = store.split("train", streams), store.split("val", streams), store.split("test", streams)
        rows = []
        for lr, wd, dp in itertools.product(GRID["lr"], GRID["weight_decay"], GRID["dropout"]):
            mcfg = {**base, "dropout": round(dp * DROPOUT_SCALE[fam], 3)}
            tcfg = {"lr": lr, "weight_decay": wd}
            out = out_root / fam / f"lr{lr:g}_wd{wd:g}_dp{mcfg['dropout']:g}"
            rj = out / "result.json"
            if rj.exists():
                r = json.loads(rj.read_text())
            else:
                log(f"[tune] {fam} lr={lr:g} wd={wd:g} dropout={mcfg['dropout']:g}")
                r = train_and_evaluate(mcfg, tcfg, tr, va, te, store.classes, out, seed=0, log=lambda *_: None,
                                       use_presence=use_presence, evaluate_test=False)
            rows.append({"lr": lr, "weight_decay": wd, "dropout": mcfg["dropout"], "val_top1": r["val"]["top1"],
                         "val_macro_f1": r["val"]["macro_f1"], "best_epoch": r["best_epoch"]})
            log(f"[tune] {fam} lr={lr:g} wd={wd:g} dp={mcfg['dropout']:g} -> val top1 {r['val']['top1']:.2f}")
        best = max(rows, key=lambda r: (r["val_top1"], r["val_macro_f1"]))
        chosen[fam] = {"lr": best["lr"], "weight_decay": best["weight_decay"], "dropout": best["dropout"]}
        table[fam] = rows
        log(f"[tune] {fam} SELECTED {chosen[fam]} (val top1 {best['val_top1']:.2f})")
    tuned_path.write_text(yaml.safe_dump({"selected_on": "validation top-1 (seed 0)", "grid": GRID,
                                          "families": chosen}, sort_keys=False))
    (out_root / "tuning_table.json").write_text(json.dumps(table, indent=1))
    return chosen


def apply_tuned(mcfg: Dict, tcfg: Dict, tuned: Dict):
    fam = mcfg.get("model", "cmat_hoi")
    if not tuned or fam not in tuned["families"]:
        return mcfg, tcfg
    t = tuned["families"][fam]
    mcfg = {**mcfg, "dropout": t["dropout"]}
    tcfg = {"lr": t["lr"], "weight_decay": t["weight_decay"], **tcfg}     # explicit per-experiment overrides win
    return mcfg, tcfg
