"""In-memory four-stream feature store.

All 9,151 clips are packed once into a single tensor file
(``data/features_v2_packed.pt``, visual stored as FP16) so every experiment
loads in ~2 s. Streams are z-normalised with statistics computed on the
*training* split of the active protocol only (no test statistics leak in).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from torch.utils.data import Dataset

STREAMS = ("visual", "pose", "object", "hoi")


def pack_features(features_dir: Path, manifest: List[Dict], out: Path) -> None:
    """Pack per-clip .pt files (ordered as the manifest) into one file."""
    N = len(manifest)
    packed = {"visual": torch.zeros(N, 16, 2048, dtype=torch.float16),
              "pose": torch.zeros(N, 16, 85), "object": torch.zeros(N, 16, 7), "hoi": torch.zeros(N, 16, 16),
              "person_mask": torch.zeros(N, 16, dtype=torch.bool),
              "object_mask": torch.zeros(N, 16, dtype=torch.bool), "ids": [], "missing": []}
    for i, c in enumerate(manifest):
        f = features_dir / c["class"] / f"{c['stem']}.pt"
        packed["ids"].append(c["id"])
        if not f.exists():
            packed["missing"].append(c["id"])
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        packed["visual"][i] = d["visual"].half()
        for k in ("pose", "object", "hoi"):
            packed[k][i] = d[k]
        packed["person_mask"][i] = d["masks"]["person"]
        packed["object_mask"][i] = d["masks"]["object"]
    torch.save(packed, out)


class FeatureStore:
    """Holds packed features, labels and protocol assignment."""

    def __init__(self, root: Path, protocol: str = "group", packed_name: str = "features_v2_packed.pt"):
        root = Path(root)
        self.classes: List[str] = json.loads((root / "data/splits/classes.json").read_text())
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.manifest: List[Dict] = json.loads((root / "data/splits/manifest.json").read_text())
        self.assign: Dict[str, str] = json.loads((root / f"data/splits/protocol_{protocol}.json").read_text())
        p = torch.load(root / "data" / packed_name, map_location="cpu", weights_only=False)
        assert p["ids"] == [c["id"] for c in self.manifest], "packed file out of sync with manifest"
        if p["missing"]:
            raise RuntimeError(f"{len(p['missing'])} clips have no features, e.g. {p['missing'][:3]}")
        self.x = {k: p[k] for k in STREAMS}
        self.person_mask, self.object_mask = p["person_mask"], p["object_mask"]
        self.y = torch.tensor([self.class_to_idx[c["class"]] for c in self.manifest])
        self.is_ucf101 = torch.tensor([c["source"] == "ucf101" for c in self.manifest])
        self.ids = p["ids"]
        self.index = {s: torch.tensor([i for i, c in enumerate(self.manifest) if self.assign.get(c["id"]) == s])
                      for s in ("train", "val", "test")}
        self.stats = self._fit_norm(self.index["train"])

    def _fit_norm(self, idx: torch.Tensor) -> Dict[str, Dict[str, torch.Tensor]]:
        """Per-dimension mean/std over all training frames, accumulated in chunks (float64)."""
        stats = {}
        for k in STREAMS:
            D = self.x[k].shape[-1]
            s1, s2, n = torch.zeros(D, dtype=torch.float64), torch.zeros(D, dtype=torch.float64), 0
            for a in range(0, len(idx), 512):
                x = self.x[k][idx[a:a + 512]].double().reshape(-1, D)
                s1 += x.sum(0)
                s2 += (x * x).sum(0)
                n += x.shape[0]
            mean = s1 / n
            std = ((s2 / n - mean ** 2).clamp_min(0) * n / max(n - 1, 1)).sqrt()
            stats[k] = {"mean": mean.float(), "std": std.float().clamp_min(1e-3)}
        return stats

    def split(self, name: str, streams: Sequence[str] = STREAMS) -> "SplitDataset":
        return SplitDataset(self, self.index[name], streams)


class SplitDataset(Dataset):
    def __init__(self, store: FeatureStore, idx: torch.Tensor, streams: Sequence[str]):
        self.idx = idx
        self.y = store.y[idx]
        self.is_ucf101 = store.is_ucf101[idx]
        self.ids = [store.ids[i] for i in idx.tolist()]
        self.x = {}
        for k in STREAMS:
            s = store.stats[k]
            src = store.x[k]
            # visual kept FP16 (4 GB GPU); normalise in chunks so peak RAM stays ~1 chunk of FP32
            out = torch.empty((len(idx),) + tuple(src.shape[1:]), dtype=torch.float16 if k == "visual" else torch.float32)
            for a in range(0, len(idx), 512):
                b = idx[a:a + 512]
                out[a:a + len(b)] = ((src[b].float() - s["mean"]) / s["std"]).to(out.dtype)
            self.x[k] = out
        self.person_mask = store.person_mask[idx]
        self.object_mask = store.object_mask[idx]
        # clip-level stream presence (a stream with no detection in any frame is "missing")
        has_p, has_o = self.person_mask.any(1), self.object_mask.any(1)
        self.present = {"visual": torch.ones(len(idx), dtype=torch.bool), "pose": has_p,
                        "object": has_o, "hoi": has_p & has_o}

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i):
        return {k: v[i].float() for k, v in self.x.items()}, self.y[i]

    def to(self, device) -> "SplitDataset":
        """Move everything to GPU once; batches are then sliced on-device (fast)."""
        self.x = {k: v.to(device) for k, v in self.x.items()}
        self.y = self.y.to(device)
        self.present = {k: v.to(device) for k, v in self.present.items()}
        return self

    def batches(self, batch_size: int, shuffle: bool, generator: Optional[torch.Generator] = None,
                with_presence: bool = False):
        n = len(self.y)
        order = torch.randperm(n, generator=generator).to(self.y.device) if shuffle else torch.arange(n, device=self.y.device)
        for s in range(0, n, batch_size):
            b = order[s:s + batch_size]
            xb = {k: v[b].float() for k, v in self.x.items()}
            if with_presence:
                yield xb, self.y[b], {k: v[b] for k, v in self.present.items()}
            else:
                yield xb, self.y[b]
