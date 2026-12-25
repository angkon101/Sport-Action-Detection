"""Export the selected final model as a single deployable checkpoint.

    python scripts/export_model.py                      # picks results/robust/group/analysis -> final model, best seed by val
    python scripts/export_model.py --run results/robust/group/cmat_hoi_md/seed0
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "cmat_hoi_final.pt")
    args = ap.parse_args()
    run = args.run
    if run is None:
        base = ROOT / "results/robust/group"
        final = json.loads((base / "analysis/paper_numbers.json").read_text())["final_model"]
        # among seeds, pick the best *validation* run (test is never used for selection)
        seeds = sorted((base / final).glob("seed*/result.json"))
        run = max(seeds, key=lambda p: json.loads(p.read_text())["val"]["top1"]).parent
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    assert ck.get("norm_stats"), "run has no norm_stats (trained with an older script)"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(run / "best.pt", args.out)
    (args.out.with_suffix(".json")).write_text(json.dumps({"source_run": str(run.relative_to(ROOT)),
                                                           "result": json.loads((run / "result.json").read_text())}, indent=1))
    print(f"exported {run} -> {args.out}")


if __name__ == "__main__":
    main()
