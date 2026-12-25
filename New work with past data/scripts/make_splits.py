"""Build the clip manifest and both evaluation protocols from the video folders.

    python scripts/make_splits.py --video-root "../Model Data" \
        --orig-train ../data/splits/train_split_70.json --orig-test ../data/splits/test_split_30.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cmat_hoi.data.splits import (clip_group, group_protocol, is_ucf101,  # noqa: E402
                                  leakage_report, random_protocol)
from scripts.extract_features import list_videos                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-root", type=Path, required=True)
    ap.add_argument("--orig-train", type=Path, required=True)
    ap.add_argument("--orig-test", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "splits")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    clips = []
    for cls, p in list_videos(args.video_root):
        clips.append({"id": f"{cls}/{p.stem}", "class": cls, "stem": p.stem,
                      "group": clip_group(cls, p.stem), "source": "ucf101" if is_ucf101(p.stem) else "ucfsports",
                      "video": str(p.relative_to(args.video_root)).replace("\\", "/")})
    classes = sorted({c["class"] for c in clips})
    (args.out / "classes.json").write_text(json.dumps(classes, indent=1))
    (args.out / "manifest.json").write_text(json.dumps(clips, indent=1))

    summary = {"num_clips": len(clips), "num_classes": len(classes),
               "ucf101_classes": sorted({c["class"] for c in clips if c["source"] == "ucf101"}),
               "ucfsports_classes": sorted({c["class"] for c in clips if c["source"] == "ucfsports"})}
    for name, assign in [("group", group_protocol(clips)),
                         ("random", random_protocol(clips, args.orig_train, args.orig_test))]:
        (args.out / f"protocol_{name}.json").write_text(json.dumps(assign, indent=0))
        cnt = Counter(assign.values())
        per_cls = {s: Counter(c["class"] for c in clips if assign.get(c["id"]) == s) for s in ("train", "val", "test")}
        summary[name] = {"counts": dict(cnt), "unassigned": len(clips) - len(assign),
                         "classes_missing_in": {s: sorted(set(classes) - set(per_cls[s])) for s in per_cls},
                         "leakage": leakage_report(clips, assign)}
    (args.out / "split_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k in ("num_clips", "num_classes", "group", "random")}, indent=1))


if __name__ == "__main__":
    main()
