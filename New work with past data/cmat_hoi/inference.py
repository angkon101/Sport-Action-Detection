"""Video-level inference + visual annotation, shared by every app.

    rec = ActionRecognizer("checkpoints/cmat_hoi_final.pt")
    out = rec.predict_video("clip.avi")          # top-k, probabilities, gates, attention, detections
    rec.save_annotated(out, "clip_annotated.mp4")
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from .features.derive import _select_object, _select_person, derive_streams
from .features.extractor import FourStreamExtractor, sample_frames
from .models import build_model

COCO_BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
              (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
HOI_JOINTS = (9, 10, 15, 16)
# BGR
C_BONE, C_JOINT, C_OBJ, C_HOI, C_BG = (214, 120, 42), (255, 255, 255), (122, 175, 27), (0, 161, 237), (25, 25, 25)


class ActionRecognizer:
    def __init__(self, checkpoint: str | Path, device: Optional[str] = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not ck.get("norm_stats"):
            raise ValueError("checkpoint has no normalisation statistics; export it with scripts/export_model.py")
        self.classes: List[str] = ck["classes"]
        self.stats = ck["norm_stats"]
        self.model = build_model(ck["model_cfg"], len(self.classes)).to(self.device).eval()
        self.model.load_state_dict(ck["model_state"])
        self.use_presence = ck.get("use_presence", False)
        self.streams = getattr(self.model, "streams", ["visual", "pose", "object", "hoi"])
        self._extractor = None

    @property
    def extractor(self) -> FourStreamExtractor:
        if self._extractor is None:                      # heavy: load on first use
            self._extractor = FourStreamExtractor(device=str(self.device))
        return self._extractor

    @torch.no_grad()
    def predict_frames(self, frames: List[np.ndarray], topk: int = 5) -> Dict:
        """frames: list of RGB uint8 arrays (16 are used, uniformly re-sampled if more)."""
        if len(frames) != 16:
            sel = np.linspace(0, len(frames) - 1, 16).round().astype(int)
            frames = [frames[i] for i in sel]
        t0 = time.time()
        visual = self.extractor.visual_features(frames)
        raw = self.extractor.detections(frames)
        raw["frame_hw"] = frames[0].shape[:2]
        streams, masks = derive_streams(raw)
        streams["visual"] = visual
        t_feat = time.time() - t0
        x = {k: ((streams[k].float() - self.stats[k]["mean"]) / self.stats[k]["std"]).unsqueeze(0).to(self.device)
             for k in self.streams}
        present = None
        if self.use_presence:
            hp, ho = bool(masks["person"].any()), bool(masks["object"].any())
            flags = {"visual": True, "pose": hp, "object": ho, "hoi": hp and ho}
            present = {k: torch.tensor([flags[k]], device=self.device) for k in self.streams}
        out = self.model(x, present)
        prob = torch.softmax(out["logits"], -1)[0].cpu().numpy()
        order = np.argsort(-prob)[:topk]
        return {
            "top": [(self.classes[i], float(prob[i])) for i in order], "probs": prob,
            "gates": None if out["gates"] is None else dict(zip(self.streams, out["gates"][0].mean(0).cpu().numpy().tolist())),
            "temporal_attention": None if out["temporal_attention"] is None else out["temporal_attention"][0].cpu().numpy(),
            "person_frames": int(masks["person"].sum()), "object_frames": int(masks["object"].sum()),
            "frames": frames, "raw": raw, "seconds_features": t_feat, "seconds_total": time.time() - t0,
        }

    def predict_video(self, path: str | Path, topk: int = 5) -> Dict:
        return self.predict_frames(sample_frames(path, 16), topk)

    # ------------------------------------------------------------------ drawing
    @staticmethod
    def annotate_frame(rgb: np.ndarray, persons: Dict, objects: Dict, label: str = "", conf: float = 0.0) -> np.ndarray:
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        sel = _select_person(persons)
        box = _select_object(objects)
        if sel is not None:
            k, ks = sel
            for a, b in COCO_BONES:
                if ks[a] > 0 and ks[b] > 0:
                    cv2.line(img, tuple(map(int, k[a])), tuple(map(int, k[b])), C_BONE, 2, cv2.LINE_AA)
            for j in range(17):
                if ks[j] > 0:
                    cv2.circle(img, tuple(map(int, k[j])), 3, C_JOINT, -1, cv2.LINE_AA)
        if box is not None:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(img, (x1, y1), (x2, y2), C_OBJ, 2)
            if sel is not None:
                c = ((x1 + x2) // 2, (y1 + y2) // 2)
                for j in HOI_JOINTS:
                    cv2.line(img, tuple(map(int, sel[0][j])), c, C_HOI, 1, cv2.LINE_AA)
        if label:
            h, w = img.shape[:2]
            cv2.rectangle(img, (0, 0), (w, 26), C_BG, -1)
            cv2.putText(img, f"{label}  {100 * conf:.1f}%", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def annotated_frames(self, result: Dict) -> List[np.ndarray]:
        lab, conf = result["top"][0]
        return [self.annotate_frame(f, p, o, lab, conf)
                for f, p, o in zip(result["frames"], result["raw"]["persons"], result["raw"]["objects"])]

    def save_annotated(self, result: Dict, out_path: str | Path, fps: int = 4) -> Path:
        frames = self.annotated_frames(result)
        h, w = frames[0].shape[:2]
        out_path = Path(out_path)
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in frames:
            vw.write(f)
        vw.release()
        return out_path
