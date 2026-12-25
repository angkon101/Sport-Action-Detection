"""Evaluation protocols.

Protocol ``group`` (primary, leakage-free)
    UCF101 classes: clips are grouped by ``gXX`` (same actor / scene / session).
    Following the official UCF101 split-1 convention, groups 01-07 form the
    test set; groups 08-10 form a validation set used *only* for model
    selection; groups 11-25 are used for training.
    UCF Sports subclasses: clips are grouped by their source-video prefix
    (e.g. ``2538-12_70246`` -> ``2538``); whole groups are assigned to test
    (>= ~30 % of clips), then validation (if >= 3 groups remain), rest train.

Protocol ``random`` (secondary, reproduces the original thesis split)
    The original clip-level stratified 70/30 split (``train_split_70.json`` /
    ``test_split_30.json``), with 10 % of each class's training clips held out
    for validation. Clips from the same UCF101 group appear on both sides, so
    this protocol measures *leaky* performance and is reported only to quantify
    the leakage effect.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

UCF101_GROUP = re.compile(r"_g(\d+)_c\d+$")


def clip_group(cls: str, stem: str) -> str:
    m = UCF101_GROUP.search(stem)
    if m:
        return f"ucf101:g{int(m.group(1)):02d}"
    src = re.split(r"[-_]", stem)[0]
    return f"ucfsports:{cls}:{src}"


def is_ucf101(stem: str) -> bool:
    return UCF101_GROUP.search(stem) is not None


def group_protocol(clips: List[Dict], seed: int = 0) -> Dict[str, str]:
    """clips: [{'id','class','stem'}] -> {id: 'train'|'val'|'test'}"""
    out = {}
    sports_by_class = defaultdict(lambda: defaultdict(list))
    for c in clips:
        m = UCF101_GROUP.search(c["stem"])
        if m:
            g = int(m.group(1))
            out[c["id"]] = "test" if g <= 7 else ("val" if g <= 10 else "train")
        else:
            sports_by_class[c["class"]][clip_group(c["class"], c["stem"])].append(c["id"])

    rng = random.Random(seed)
    for cls in sorted(sports_by_class):
        groups = sports_by_class[cls]
        keys = sorted(groups)
        rng.shuffle(keys)
        n = sum(len(v) for v in groups.values())
        # smallest groups first for test so that train keeps the most data
        keys.sort(key=lambda k: len(groups[k]))
        test, rest, n_test = [], [], 0
        for k in keys:
            if n_test < 0.3 * n and len(keys) - len(test) > 1:
                test.append(k)
                n_test += len(groups[k])
            else:
                rest.append(k)
        val = [rest.pop(0)] if len(rest) >= 3 else []
        for k in test:
            for i in groups[k]:
                out[i] = "test"
        for k in val:
            for i in groups[k]:
                out[i] = "val"
        for k in rest:
            for i in groups[k]:
                out[i] = "train"
    return out


def random_protocol(clips: List[Dict], train_json: Path, test_json: Path, val_frac: float = 0.1,
                    seed: int = 42) -> Dict[str, str]:
    tr = json.loads(Path(train_json).read_text())
    te = json.loads(Path(test_json).read_text())
    stem_of = lambda p: Path(p).stem                                   # noqa: E731
    test_ids = {f"{c}/{stem_of(p)}" for c, ps in te.items() for p in ps}
    train_ids = {f"{c}/{stem_of(p)}" for c, ps in tr.items() for p in ps}
    rng = random.Random(seed)
    out = {}
    by_cls = defaultdict(list)
    for c in clips:
        if c["id"] in test_ids:
            out[c["id"]] = "test"
        elif c["id"] in train_ids:
            by_cls[c["class"]].append(c["id"])
    for cls, ids in by_cls.items():
        ids = sorted(ids)
        rng.shuffle(ids)
        n_val = max(1, round(val_frac * len(ids))) if len(ids) >= 5 else 0
        for i, cid in enumerate(ids):
            out[cid] = "val" if i < n_val else "train"
    return out


def leakage_report(clips: List[Dict], assign: Dict[str, str]) -> Dict[str, float]:
    """Fraction of test clips whose group also occurs in train."""
    train_groups = {(c["class"], clip_group(c["class"], c["stem"])) for c in clips if assign.get(c["id"]) == "train"}
    test = [c for c in clips if assign.get(c["id"]) == "test"]
    leaked = sum((c["class"], clip_group(c["class"], c["stem"])) in train_groups for c in test)
    return {"test_clips": len(test), "test_clips_with_group_in_train": leaked,
            "leak_rate": leaked / max(1, len(test))}
