"""Extract v2 four-stream features for every clip under a video root.

Resumable: clips whose output file exists are skipped. Writes one ``.pt`` per
clip to ``<out>/<Class>/<stem>.pt`` containing visual [16,2048], pose [16,85],
object [16,7], hoi [16,16], masks, and the raw detections.

    python scripts/extract_features.py --video-root "../Model Data" --out data/features_v2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cmat_hoi.features.derive import derive_streams           # noqa: E402
from cmat_hoi.features.extractor import FourStreamExtractor    # noqa: E402


def list_videos(video_root: Path):
    """Returns [(class_name, path)] for <root>/<split>/<Class>/**/*.avi (or <root>/<Class>/...)."""
    vids = []
    for p in sorted(video_root.rglob("*")):
        if p.suffix.lower() not in {".avi", ".mp4", ".mov", ".mkv"}:
            continue
        rel = p.relative_to(video_root).parts
        cls = rel[1] if rel[0] in {"Train", "Test"} else rel[0]
        vids.append((cls, p))
    return vids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "features_v2")
    ap.add_argument("--limit", type=int, default=None, help="process only N clips (smoke test)")
    ap.add_argument("--shard", type=str, default="0/1", help="i/n: process every n-th clip starting at i")
    args = ap.parse_args()
    from cmat_hoi.system import keep_awake
    keep_awake()                      # block idle sleep while this job runs

    si, sn = map(int, args.shard.split("/"))
    vids = list_videos(args.video_root)[si::sn]
    if args.limit:
        vids = vids[: args.limit]
    todo = [(c, p) for c, p in vids if not (args.out / c / f"{p.stem}.pt").exists()]
    print(f"[extract] {len(vids)} clips in shard, {len(todo)} to do, device="
          f"{'cuda:' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

    ex = FourStreamExtractor()
    errors = []
    t0 = time.time()
    for i, (cls, path) in enumerate(todo, 1):
        out = args.out / cls / f"{path.stem}.pt"
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            r = ex.extract(path)
            streams, masks = derive_streams(r["raw"])
            rec = {"visual": r["visual"], **streams, "masks": masks, "raw": r["raw"],
                   "meta": {"class": cls, "video": str(path.relative_to(args.video_root)).replace("\\", "/"),
                            "extractor": "v2-fp32", "detector_min_size": ex.detector_min_size}}
            tmp = out.with_suffix(".tmp")
            torch.save(rec, tmp)
            tmp.replace(out)                                    # atomic: never leaves half-written .pt
        except Exception as e:                                  # keep going; log failures
            errors.append({"video": str(path), "error": repr(e)})
            traceback.print_exc()
        if i % 25 == 0 or i == len(todo):
            el = time.time() - t0
            eta = el / i * (len(todo) - i)
            print(f"[extract] {i}/{len(todo)}  {el / i:.2f}s/clip  elapsed {el / 3600:.2f}h  "
                  f"eta {eta / 3600:.2f}h  errors {len(errors)}", flush=True)

    if errors:
        (args.out / f"errors_shard{si}.json").write_text(json.dumps(errors, indent=1))
    print(f"[extract] done. errors={len(errors)}", flush=True)


if __name__ == "__main__":
    main()
