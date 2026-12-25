"""Run named experiments x seeds; results go to results/<features>/<protocol>/<exp>/seed<k>/.

    python scripts/run_experiments.py --set main
    python scripts/run_experiments.py --set leakage --protocol random
    python scripts/run_experiments.py --exp cmat_hoi --seeds 0 --epochs 3     # smoke test
Completed runs (result.json present) are skipped, so the script is resumable.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cmat_hoi.data.dataset import FeatureStore            # noqa: E402
from cmat_hoi.training.engine import train_and_evaluate   # noqa: E402
from cmat_hoi.training.tuning import apply_tuned, tune    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=None)
    ap.add_argument("--exp", nargs="*", default=None)
    ap.add_argument("--protocol", default="group", choices=["group", "random"])
    ap.add_argument("--features", default="v2", choices=["v1", "v2"])
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--tag", default="", help="suffix for the results folder (e.g. smoke)")
    ap.add_argument("--tune", default="auto", choices=["auto", "on", "off"],
                    help="validation-only hyper-parameter selection (auto: on for v2); tuned on the group protocol")
    ap.add_argument("--presence", default="auto", choices=["auto", "on", "off"],
                    help="detection-based stream presence -> missing tokens (auto: on for v2 features)")
    args = ap.parse_args()
    from cmat_hoi.system import keep_awake
    keep_awake()                      # block idle sleep while this job runs
    use_presence = args.presence == "on" or (args.presence == "auto" and args.features == "v2")

    cfg = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text())
    names = args.exp or cfg["sets"][args.set]
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    store = FeatureStore(ROOT, args.protocol, f"features_{args.features}_packed.pt")
    print(f"[data] features={args.features} protocol={args.protocol} "
          f"train={len(store.index['train'])} val={len(store.index['val'])} test={len(store.index['test'])}")

    base = args.out / f"{args.features}{args.tag}" / args.protocol
    log_f = open(base.mkdir(parents=True, exist_ok=True) or base / "run_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    tuned = None
    if args.tune == "on" or (args.tune == "auto" and args.features == "v2"):
        tuned_path = ROOT / "configs" / f"tuned_{args.features}{args.tag}.yaml"
        if not tuned_path.exists():
            if args.protocol != "group":
                raise SystemExit(f"{tuned_path} missing: run the group protocol first (tuning uses its validation split)")
            log(f"[tune] no {tuned_path.name}: running validation-only hyper-parameter search")
            tune(store, args.out / f"{args.features}{args.tag}" / "tuning", tuned_path, use_presence, log)
        tuned = yaml.safe_load(tuned_path.read_text())
        log(f"[tune] using {tuned_path.name}: {tuned['families']}")

    for name in names:
        mcfg = dict(cfg["experiments"][name])
        tcfg = mcfg.pop("train", {}) or {}
        mcfg, tcfg = apply_tuned(mcfg, tcfg, tuned)
        if args.epochs:
            tcfg["epochs"] = args.epochs
            tcfg["mixup_off_last"] = min(8, max(0, args.epochs // 5))
        streams = mcfg.get("streams", ["visual", "pose", "object", "hoi"])
        for seed in seeds:
            out = base / name / f"seed{seed}"
            if (out / "result.json").exists():
                log(f"[skip] {name} seed{seed} (done)")
                continue
            log(f"[run] {name} seed{seed} cfg={mcfg} train={tcfg}  {time.strftime('%H:%M:%S')}")
            r = train_and_evaluate(mcfg, tcfg, store.split("train", streams), store.split("val", streams),
                                   store.split("test", streams), store.classes, out, seed=seed, log=log, norm_stats=store.stats, use_presence=use_presence)
            t = r["test"]
            log(f"[done] {name} seed{seed}: best_ep {r['best_epoch']} val {r['val']['top1']:.2f} | TEST top1 "
                f"{t['top1']:.2f} top5 {t['top5']:.2f} macroF1 {t['macro_f1']:.2f} ({r['train_time_s'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
