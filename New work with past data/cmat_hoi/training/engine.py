"""Training / evaluation loop.

Protocol hygiene (all fixed relative to v1):
* the checkpoint is selected on the **validation** split, never on test;
* the test split is evaluated exactly once, with the selected checkpoint;
* full FP32 (the model is small; FP16 autocast is not needed and v1's FP16
  path contributed to silent numerical failures);
* fully seeded; per-epoch history is written to disk.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from ..data.dataset import SplitDataset
from ..evaluation.metrics import summarize
from ..models import build_model
from .augment import FeatureAugmentor
from .losses import FocalLossWithSmoothing

DEFAULT_TRAIN = dict(epochs=45, batch_size=64, lr=4e-4, weight_decay=1e-4, warmup_frac=0.1,
                     focal_gamma=1.5, label_smoothing=0.08, mixup_prob=0.4, mixup_alpha=0.4,
                     mixup_off_last=8, mask_prob=0.2, jitter_std=0.05, grad_clip=1.0)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, ds: SplitDataset, batch_size: int = 256, present=None,
            use_presence: Optional[bool] = None) -> Dict[str, np.ndarray]:
    """Returns logits, temporal attention and gates for a split (eval mode).

    ``present`` overrides stream presence (used for masking analyses); otherwise, if the
    model was trained presence-aware (``model.use_presence``), the clip's detection-based
    presence flags are used. Masking analyses AND the two.
    """
    if use_presence is None:
        use_presence = getattr(model, "use_presence", False)
    if use_presence:
        present = ds.present if present is None else {k: present[k] & ds.present[k] for k in present}
    model.eval()
    logits, attn, gates = [], [], []
    for s in range(0, len(ds.y), batch_size):
        xb = {k: v[s:s + batch_size].float() for k, v in ds.x.items()}
        pb = None if present is None else {k: v[s:s + batch_size] for k, v in present.items()}
        out = model(xb, pb)
        logits.append(out["logits"].float().cpu())
        if out["temporal_attention"] is not None:
            attn.append(out["temporal_attention"].cpu())
        if out["gates"] is not None:
            gates.append(out["gates"].cpu())
    r = {"logits": torch.cat(logits).numpy()}
    if attn:
        r["temporal_attention"] = torch.cat(attn).numpy()
    if gates:
        r["gates"] = torch.cat(gates).numpy()
    return r


def train_and_evaluate(model_cfg: Dict, train_cfg: Dict, train_ds: SplitDataset, val_ds: SplitDataset,
                       test_ds: SplitDataset, classes, out_dir: Path, seed: int = 0,
                       device: Optional[str] = None, log=print, norm_stats: Optional[Dict] = None,
                       use_presence: bool = False, evaluate_test: bool = True) -> Dict:
    """use_presence: feed detection-based clip-level stream presence to the model (missing
    streams -> learned missing token) during training and evaluation."""
    tc = {**DEFAULT_TRAIN, **(train_cfg or {})}
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(seed)
    C = len(classes)
    model = build_model(model_cfg, C).to(device)
    model.use_presence = use_presence
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for ds in (train_ds, val_ds, test_ds):
        ds.to(device)

    crit = FocalLossWithSmoothing(tc["focal_gamma"], tc["label_smoothing"])
    aug = FeatureAugmentor(tc["mixup_prob"], tc["mixup_alpha"], tc["mask_prob"], tc["jitter_std"])
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    E = tc["epochs"]
    steps_per_epoch = math.ceil(len(train_ds) / tc["batch_size"])
    total, warm = E * steps_per_epoch, max(1, int(tc["warmup_frac"] * E * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    gen = torch.Generator().manual_seed(seed)

    history, best = [], {"val_top1": -1.0}
    t_start = time.time()
    for ep in range(1, E + 1):
        model.train()
        t0, tl, tn, tc1 = time.time(), 0.0, 0, 0
        mix = ep <= E - tc["mixup_off_last"]
        for xb, yb, pb in train_ds.batches(tc["batch_size"], shuffle=True, generator=gen, with_presence=True):
            if use_presence:
                xa, ya, pa = aug(xb, yb, C, use_mixup=mix, present=pb)
            else:
                (xa, ya), pa = aug(xb, yb, C, use_mixup=mix), None
            out = model(xa, pa)
            loss = crit(out["logits"], ya)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            sched.step()
            tl += loss.item() * len(yb)
            tn += len(yb)
            tc1 += (out["logits"].argmax(-1) == yb).sum().item()
        v = summarize(predict(model, val_ds)["logits"], val_ds.y.cpu().numpy())
        rec = {"epoch": ep, "train_loss": tl / tn, "train_top1": 100 * tc1 / tn, "val_loss": v["ce_loss"],
               "val_top1": v["top1"], "val_top5": v["top5"], "val_macro_f1": v["macro_f1"],
               "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0}
        history.append(rec)
        if v["top1"] > best["val_top1"]:
            best = {"val_top1": v["top1"], "epoch": ep}
            torch.save({"model_state": model.state_dict(), "model_cfg": model_cfg, "classes": list(classes),
                        "use_presence": use_presence,
                        "epoch": ep, "seed": seed, "norm_stats": norm_stats}, out_dir / "best.pt")
        log(f"  ep {ep:02d} loss {rec['train_loss']:.3f} tr {rec['train_top1']:5.1f} | "
            f"val {v['top1']:5.2f} top5 {v['top5']:5.2f} ce {v['ce_loss']:.3f} | {rec['sec']:.1f}s")

    train_time = time.time() - t_start
    ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    if not evaluate_test:                       # hyper-parameter tuning: the test split is never touched
        final_val = summarize(predict(model, val_ds)["logits"], val_ds.y.cpu().numpy())
        result = {"model_cfg": model_cfg, "train_cfg": tc, "seed": seed, "params": n_params,
                  "use_presence": use_presence, "best_epoch": best["epoch"], "val": final_val,
                  "train_time_s": train_time, "last_epoch_val_top1": history[-1]["val_top1"]}
        (out_dir / "result.json").write_text(json.dumps(result, indent=1))
        (out_dir / "best.pt").unlink()          # save disk; tuning checkpoints are not needed
        return result
    t0 = time.time()
    pred = predict(model, test_ds)
    infer_time = time.time() - t0
    y = test_ds.y.cpu().numpy()
    test = summarize(pred["logits"], y, ucf101_mask=test_ds.is_ucf101.cpu().numpy())
    final_val = summarize(predict(model, val_ds)["logits"], val_ds.y.cpu().numpy())

    np.savez_compressed(out_dir / "test_predictions.npz", y=y, ids=np.array(test_ds.ids), **pred)
    result = {"model_cfg": model_cfg, "train_cfg": tc, "seed": seed, "params": n_params, "use_presence": use_presence,
              "best_epoch": best["epoch"], "val": final_val, "test": test,
              "train_time_s": train_time, "test_infer_clips_per_s": len(y) / max(infer_time, 1e-9),
              "last_epoch_val_top1": history[-1]["val_top1"]}
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    (out_dir / "result.json").write_text(json.dumps(result, indent=1))
    return result
