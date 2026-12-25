"""Pack per-clip feature files into one tensor file ordered by the manifest.

    python scripts/pack_features.py --version v2                      # data/features_v2 -> data/features_v2_packed.pt
    python scripts/pack_features.py --version v1 --v1-dir ../data/features   # original thesis features
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cmat_hoi.data.dataset import pack_features  # noqa: E402


def pack_v1(v1_dir: Path, manifest, out: Path):
    """v1 layout: <v1>/{Train,Test}/<Class>/<stem>.pt with visual/pose/object/hoi only."""
    N = len(manifest)
    packed = {"visual": torch.zeros(N, 16, 2048, dtype=torch.float16), "pose": torch.zeros(N, 16, 85),
              "object": torch.zeros(N, 16, 7), "hoi": torch.zeros(N, 16, 16),
              "person_mask": torch.zeros(N, 16, dtype=torch.bool), "object_mask": torch.zeros(N, 16, dtype=torch.bool),
              "ids": [], "missing": []}
    for i, c in enumerate(manifest):
        packed["ids"].append(c["id"])
        split = c["video"].split("/")[0]
        f = v1_dir / split / c["class"] / f"{c['stem']}.pt"
        if not f.exists():
            packed["missing"].append(c["id"])
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        packed["visual"][i] = torch.nan_to_num(d["visual"].float()).half()
        for k in ("pose", "object", "hoi"):
            packed[k][i] = torch.nan_to_num(d[k].float())
        packed["person_mask"][i] = d["pose"][:, :51].abs().sum(1) > 0
        packed["object_mask"][i] = d["object"][:, 6] > 0
    torch.save(packed, out)
    return packed["missing"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["v1", "v2"], default="v2")
    ap.add_argument("--v1-dir", type=Path, default=ROOT.parent / "data" / "features")
    args = ap.parse_args()
    manifest = json.loads((ROOT / "data/splits/manifest.json").read_text())
    out = ROOT / "data" / f"features_{args.version}_packed.pt"
    if args.version == "v1":
        missing = pack_v1(args.v1_dir, manifest, out)
    else:
        pack_features(ROOT / "data" / "features_v2", manifest, out)
        missing = torch.load(out, weights_only=False)["missing"]
    print(f"packed {len(manifest)} clips -> {out}  (missing: {len(missing)})")


if __name__ == "__main__":
    main()
