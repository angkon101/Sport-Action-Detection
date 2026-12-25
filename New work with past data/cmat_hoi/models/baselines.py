"""Baselines.

* ``MeanPoolMLP``  — temporal average of each selected stream, concatenated,
  2-layer MLP. With ``streams=("visual",)`` this is the standard frozen
  ResNet-50 + temporal-average-pooling (TSN-style) baseline; it measures how
  much of the accuracy is already available from scene appearance alone.
* ``HOIBiLSTM``    — the thesis's original 4-stream concatenation + 2-layer
  BiLSTM + temporal attention model, re-implemented unchanged.
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cmat_hoi import DIMS, ORDER


class MeanPoolMLP(nn.Module):
    def __init__(self, num_classes: int = 82, streams: Sequence[str] = ("visual",), hidden: int = 512,
                 dropout: float = 0.5):
        super().__init__()
        self.streams = [s for s in ORDER if s in streams]
        d = sum(DIMS[s] for s in self.streams)
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x: Dict[str, torch.Tensor], present=None):
        z = torch.cat([x[s].mean(1) for s in self.streams], -1)
        return {"logits": self.net(z), "temporal_attention": None, "gates": None}


class HOIBiLSTM(nn.Module):
    PROJ = {"visual": 256, "pose": 128, "object": 64, "hoi": 64}

    def __init__(self, num_classes: int = 82, streams: Sequence[str] = ORDER, hidden: int = 256,
                 layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.streams = [s for s in ORDER if s in streams]
        self.branches = nn.ModuleDict({s: nn.Sequential(nn.Linear(DIMS[s], self.PROJ[s]), nn.LayerNorm(self.PROJ[s]),
                                                        nn.GELU(), nn.Dropout(dropout)) for s in self.streams})
        fin = sum(self.PROJ[s] for s in self.streams)
        self.fusion = nn.Sequential(nn.Linear(fin, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(512, hidden, layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.att = nn.Sequential(nn.Linear(2 * hidden, 128), nn.Tanh(), nn.Linear(128, 1, bias=False))
        self.head = nn.Sequential(nn.Linear(2 * hidden, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(256, num_classes))

    def forward(self, x: Dict[str, torch.Tensor], present=None):
        z = self.fusion(torch.cat([self.branches[s](x[s]) for s in self.streams], -1))
        h, _ = self.lstm(z)
        a = F.softmax(self.att(h).squeeze(-1), -1)
        return {"logits": self.head(torch.bmm(a.unsqueeze(1), h).squeeze(1)), "temporal_attention": a, "gates": None}


def build_model(cfg: Dict, num_classes: int) -> nn.Module:
    from .cmat_hoi import CMATHOI
    cfg = dict(cfg)
    kind = cfg.pop("model", "cmat_hoi")
    if kind == "cmat_hoi":
        return CMATHOI(num_classes=num_classes, **cfg)
    if kind == "meanpool_mlp":
        return MeanPoolMLP(num_classes=num_classes, **cfg)
    if kind == "hoi_bilstm":
        return HOIBiLSTM(num_classes=num_classes, **cfg)
    raise ValueError(kind)
