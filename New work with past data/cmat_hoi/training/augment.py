"""Feature-space augmentation (operates on normalised GPU batches).

* kinematic jitter  — Gaussian noise on pose / object streams
* temporal masking  — 1-2 frames replaced by their predecessor, *per sample*
                      (v1 masked the same frame indices for the whole batch)
* feature Mixup     — convex combination of two clips and their one-hot labels
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch


class FeatureAugmentor:
    def __init__(self, mixup_prob=0.4, mixup_alpha=0.4, mask_prob=0.2, jitter_std=0.05):
        self.mixup_prob, self.mixup_alpha = mixup_prob, mixup_alpha
        self.mask_prob, self.jitter_std = mask_prob, jitter_std
        # jitter is in z-score units here (inputs are normalised); 0.05 sd ~ small perturbation

    def __call__(self, x: Dict[str, torch.Tensor], y: torch.Tensor, num_classes: int,
                 use_mixup: bool = True, present: Dict[str, torch.Tensor] = None):
        """Returns (x, soft_target) or, if ``present`` is given, (x, soft_target, present)."""
        x = {k: v.clone() for k, v in x.items()}
        B, T = y.size(0), next(iter(x.values())).size(1)
        dev = y.device
        if self.jitter_std > 0:
            for k in ("pose", "object"):
                if k in x:
                    x[k] += torch.randn_like(x[k]) * self.jitter_std
        if self.mask_prob > 0:
            rows = torch.rand(B, device=dev) < self.mask_prob
            if rows.any():
                for _ in range(2):
                    t = torch.randint(1, T, (B,), device=dev)
                    sel = rows & (torch.rand(B, device=dev) < 0.75)
                    b = sel.nonzero().squeeze(1)
                    for k in x:
                        x[k][b, t[b]] = x[k][b, t[b] - 1]
        target = torch.nn.functional.one_hot(y, num_classes).float()
        if use_mixup and self.mixup_prob > 0 and torch.rand(()) < self.mixup_prob:
            lam = float(torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha).sample())
            perm = torch.randperm(B, device=dev)
            x = {k: lam * v + (1 - lam) * v[perm] for k, v in x.items()}
            target = lam * target + (1 - lam) * target[perm]
            if present is not None:                       # mixed clip has a stream only if both do
                present = {k: v & v[perm] for k, v in present.items()}
        return (x, target) if present is None else (x, target, present)
