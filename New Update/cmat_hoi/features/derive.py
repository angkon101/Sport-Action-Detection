"""Derive the fixed-width pose / object / HOI streams from cached raw detections.

Stream definitions keep the thesis dimensionality (85 / 7 / 16) so the
architecture is unchanged, but fix four v1 defects:

* v1 kept the top person even at very low confidence; v2 requires score >= 0.5.
* v1 used a constant visibility channel (torchvision always returns 1); v2 uses
  sigmoid(keypoint heat-map score), which actually varies with occlusion.
* v1 computed HOI geometry from an all-zero skeleton when no person was found
  (i.e. distances to the image corner); v2 emits zeros unless *both* a person
  and an object are present.
* v1 computed velocities / distance-rates against a missing previous frame,
  creating spurious spikes; v2 sets them to zero unless both frames are valid.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

PERSON_SELECT_THRESHOLD = 0.50
SPORTS_COCO_IDS = {2, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43}   # bicycle, frisbee, skis, snowboard,
#   sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket
SPORTS_SELECT_THRESHOLD = 0.25
FALLBACK_SELECT_THRESHOLD = 0.35
HOI_JOINTS = (9, 10, 15, 16)   # COCO: L-wrist, R-wrist, L-ankle, R-ankle


def _select_person(p: Dict[str, np.ndarray]):
    if len(p["scores"]) == 0 or p["scores"][0] < PERSON_SELECT_THRESHOLD:
        return None
    i = int(np.argmax(p["scores"]))
    return p["keypoints"][i], p["kp_scores"][i]


def _select_object(o: Dict[str, np.ndarray]):
    best, best_s = None, SPORTS_SELECT_THRESHOLD
    for b, l, s in zip(o["boxes"], o["labels"], o["scores"]):
        if int(l) in SPORTS_COCO_IDS and s > best_s:
            best, best_s = b, s
    if best is None and len(o["scores"]) and o["scores"].max() > FALLBACK_SELECT_THRESHOLD:
        best = o["boxes"][int(np.argmax(o["scores"]))]
    return best


def derive_streams(raw: Dict) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Returns (streams, masks); streams = pose[T,85], object[T,7], hoi[T,16]."""
    h, w = raw["frame_hw"]
    T = len(raw["persons"])
    kpts = np.zeros((T, 17, 2), np.float32)
    vis = np.zeros((T, 17), np.float32)
    pmask = np.zeros(T, bool)
    obj = np.zeros((T, 7), np.float32)
    omask = np.zeros(T, bool)

    for t in range(T):
        sel = _select_person(raw["persons"][t])
        if sel is not None:
            k, ks = sel
            kpts[t, :, 0] = k[:, 0] / w
            kpts[t, :, 1] = k[:, 1] / h
            vis[t] = 1.0 / (1.0 + np.exp(-ks))
            pmask[t] = True
        box = _select_object(raw["objects"][t])
        if box is not None:
            x1, y1, x2, y2 = box
            obj[t, :4] = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
            obj[t, 6] = 1.0
            omask[t] = True

    vel = np.zeros((T, 17, 2), np.float32)
    for t in range(1, T):
        if pmask[t] and pmask[t - 1]:
            vel[t] = kpts[t] - kpts[t - 1]
        if omask[t] and omask[t - 1]:
            obj[t, 4:6] = obj[t, :2] - obj[t - 1, :2]

    pose = np.concatenate([np.concatenate([kpts, vis[..., None]], -1).reshape(T, 51),
                           vel.reshape(T, 34)], 1)

    hoi = np.zeros((T, 16), np.float32)
    prev_d = None
    for t in range(T):
        if not (pmask[t] and omask[t]):
            prev_d = None
            continue
        c = obj[t, :2]
        d_now = []
        for j, jid in enumerate(HOI_JOINTS):
            diff = c - kpts[t, jid]
            d = float(np.linalg.norm(diff))
            u = diff / (d + 1e-6)
            dd = d - prev_d[j] if prev_d is not None else 0.0
            hoi[t, 4 * j:4 * j + 4] = [d, u[0], u[1], dd]
            d_now.append(d)
        prev_d = d_now

    streams = {"pose": torch.from_numpy(pose), "object": torch.from_numpy(obj), "hoi": torch.from_numpy(hoi)}
    masks = {"person": torch.from_numpy(pmask), "object": torch.from_numpy(omask)}
    return streams, masks
