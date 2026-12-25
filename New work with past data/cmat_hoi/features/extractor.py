"""Four-stream feature extraction (visual, pose, object, HOI) — corrected v2.

Differences from the v1 extractor (``src/extractors/hoi_feature_extractor.py``):

1. **FP32 detection.** v1 ran Keypoint R-CNN / Faster R-CNN under FP16 autocast.
   On Turing GPUs (GTX 1650) with recent PyTorch builds this silently returns
   *zero detections*, which is why 94% of the v1 test clips had all-zero pose,
   object and HOI tensors. v2 runs every network in FP32.
2. **Detector input size 480 px** (torchvision default: 800). UCF clips are
   320x240, so 800 px is a 3.3x up-sample; 480 px halves runtime with
   near-identical detections (verified on a held-out sample).
3. **Raw detections are cached** (all persons/keypoints/objects above a low
   threshold), so stream features can be re-derived on CPU in seconds when the
   feature definition changes — no second GPU pass.
4. **Sequential decoding** instead of ``cap.set`` seeking (seeking in AVI/XviD is
   keyframe-approximate and can return duplicated frames).
5. **Correct missing-data handling** in derived features (see ``derive.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torchvision.models as tvm
import torchvision.models.detection as det
import torchvision.transforms.functional as TF

NUM_FRAMES = 16
DETECTOR_MIN_SIZE = 480
PERSON_KEEP_THRESHOLD = 0.30   # raw cache threshold (selection threshold lives in derive.py)
OBJECT_KEEP_THRESHOLD = 0.20
MAX_PERSONS = 5
MAX_OBJECTS = 15
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def sample_frames(video_path: str | Path, num_frames: int = NUM_FRAMES) -> List[np.ndarray]:
    """Uniformly sample ``num_frames`` RGB frames by sequential decoding.

    Indices are ``linspace(0, n-1, num_frames)`` over the frames that actually
    decode (frame counts in AVI headers are unreliable).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    n_header = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_header > 0:
        wanted = set(np.linspace(0, n_header - 1, num_frames).round().astype(int).tolist())
    else:
        wanted = None
    frames: Dict[int, np.ndarray] = {}
    all_frames: List[np.ndarray] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if wanted is None:
            all_frames.append(frame)
        elif idx in wanted:
            frames[idx] = frame
        idx += 1
    cap.release()
    n_decoded = idx
    if n_decoded == 0:
        raise ValueError(f"no decodable frames: {video_path}")

    if wanted is None or len(frames) < len(wanted):
        # header lied (or no header): re-decode with the true count
        if wanted is not None:
            return _sample_with_count(video_path, n_decoded, num_frames)
        sel = np.linspace(0, n_decoded - 1, num_frames).round().astype(int)
        return [cv2.cvtColor(all_frames[i], cv2.COLOR_BGR2RGB) for i in sel]

    sel = np.linspace(0, n_header - 1, num_frames).round().astype(int)
    return [cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB) for i in sel]


def _sample_with_count(video_path, n, num_frames):
    sel = np.linspace(0, n - 1, num_frames).round().astype(int)
    wanted = set(sel.tolist())
    cap = cv2.VideoCapture(str(video_path))
    got, idx = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            got[idx] = frame
        idx += 1
    cap.release()
    return [cv2.cvtColor(got[i], cv2.COLOR_BGR2RGB) for i in sel]


class FourStreamExtractor:
    """Runs ResNet-50, Keypoint R-CNN and Faster R-CNN (all FP32) on sampled frames."""

    def __init__(self, device: Optional[str] = None, detector_min_size: int = DETECTOR_MIN_SIZE,
                 det_batch: int = 4):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.det_batch = det_batch

        resnet = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        self.visual = torch.nn.Sequential(*list(resnet.children())[:-1]).to(self.device).eval()

        self.kpt = det.keypointrcnn_resnet50_fpn(
            weights=det.KeypointRCNN_ResNet50_FPN_Weights.COCO_V1,
            box_score_thresh=PERSON_KEEP_THRESHOLD,
        ).to(self.device).eval()
        self.obj = det.fasterrcnn_resnet50_fpn(
            weights=det.FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
            box_score_thresh=OBJECT_KEEP_THRESHOLD,
        ).to(self.device).eval()
        for m in (self.kpt, self.obj):
            m.transform.min_size = (detector_min_size,)
        self.detector_min_size = detector_min_size

    @torch.inference_mode()
    def visual_features(self, frames: List[np.ndarray]) -> torch.Tensor:
        x = torch.stack([TF.to_tensor(f) for f in frames])                 # [T,3,H,W] in [0,1]
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear",
                                            align_corners=False, antialias=True)
        x = ((x - IMAGENET_MEAN) / IMAGENET_STD).to(self.device)
        return self.visual(x).flatten(1).float().cpu()                     # [T,2048]

    @torch.inference_mode()
    def detections(self, frames: List[np.ndarray]) -> Dict[str, list]:
        xs = [TF.to_tensor(f).to(self.device) for f in frames]
        persons, objects = [], []
        for i in range(0, len(xs), self.det_batch):
            chunk = xs[i:i + self.det_batch]
            for k in self.kpt(chunk):
                top = k["scores"].argsort(descending=True)[:MAX_PERSONS]
                persons.append({
                    "boxes": k["boxes"][top].cpu().numpy().astype(np.float32),
                    "scores": k["scores"][top].cpu().numpy().astype(np.float32),
                    "keypoints": k["keypoints"][top, :, :2].cpu().numpy().astype(np.float32),
                    "kp_scores": k["keypoints_scores"][top].cpu().numpy().astype(np.float32),
                })
            for o in self.obj(chunk):
                keep = (o["labels"] != 1)                                   # drop 'person'
                sc = o["scores"][keep]
                top = sc.argsort(descending=True)[:MAX_OBJECTS]
                objects.append({
                    "boxes": o["boxes"][keep][top].cpu().numpy().astype(np.float32),
                    "labels": o["labels"][keep][top].cpu().numpy().astype(np.int16),
                    "scores": sc[top].cpu().numpy().astype(np.float32),
                })
        return {"persons": persons, "objects": objects}

    def extract(self, video_path: str | Path, num_frames: int = NUM_FRAMES) -> Dict[str, object]:
        frames = sample_frames(video_path, num_frames)
        h, w = frames[0].shape[:2]
        raw = self.detections(frames)
        raw["frame_hw"] = (int(h), int(w))
        return {"visual": self.visual_features(frames), "raw": raw}
