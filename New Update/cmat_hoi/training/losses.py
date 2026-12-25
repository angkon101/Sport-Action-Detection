"""Focal loss with label smoothing (thesis objective; gamma=1.5, eps=0.08)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLossWithSmoothing(nn.Module):
    def __init__(self, gamma: float = 1.5, smoothing: float = 0.08):
        super().__init__()
        self.gamma, self.smoothing = gamma, smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        C = logits.size(-1)
        logp = F.log_softmax(logits.float(), -1)
        if target.dim() == 1:
            q = torch.full_like(logp, self.smoothing / (C - 1))
            q.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        else:                                               # soft (Mixup) targets
            q = target * (1.0 - self.smoothing) + self.smoothing / C
        pt = (logp.exp() * q).sum(-1)
        w = (1.0 - pt).clamp_min(1e-6) ** self.gamma
        return (-w * (q * logp).sum(-1)).mean()
