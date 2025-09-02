import os
import cv2
import numpy as np
from config import FASTREID_CFG, FASTREID_WEIGHTS, USE_HSV_FALLBACK, HIST_BINS
from utils import l2norm, cosine_sim
try:
    import torch
    TORCH_OK = True
except Exception:
    TORCH_OK = False

"""
FastReID wrapper with HSV fallback.
"""

class FastReIDExtractor:
    def __init__(self, cfg=FASTREID_CFG, weights=FASTREID_WEIGHTS, use_hsv_fallback=USE_HSV_FALLBACK):
        self.predictor = None
        self.ok = False
        self.use_hsv_fallback = use_hsv_fallback
        if cfg and weights and TORCH_OK:
            try:
                from fastreid.config import get_cfg
                from fastreid.engine import DefaultPredictor
                cfg_obj = get_cfg()
                cfg_obj.merge_from_file(cfg)
                cfg_obj.MODEL.WEIGHTS = weights
                cfg_obj.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
                cfg_obj.freeze()
                self.predictor = DefaultPredictor(cfg_obj)
                self.ok = True
                print("[FastReID] initialized.")
            except Exception as e:
                print("[FastReID] init failed:", e, "Falling back to HSV")
                self.ok = False
        else:
            if not TORCH_OK:
                print("[FastReID] PyTorch not available. Using HSV fallback.")
            else:
                print("[FastReID] FastReID cfg/weights not set. Using HSV fallback.")

    def _crop(self, frame, bbox):
        x1,y1,x2,y2 = [int(v) for v in bbox[:4]]
        H,W = frame.shape[:2]
        x1 = max(0, min(W-1, x1)); x2 = max(0, min(W-1, x2))
        y1 = max(0, min(H-1, y1)); y2 = max(0, min(H-1, y2))
        if x2<=x1 or y2<=y1:
            return None
        return frame[y1:y2, x1:x2]

    def extract(self, frame, bbox):
        crop = self._crop(frame, bbox)
        if crop is None:
            return None
        if self.ok and self.predictor is not None:
            try:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                out = self.predictor(rgb)
                feat = out.get("feat", None)
                if feat is None:
                    return None
                feat = feat.detach().cpu().numpy().reshape(-1).astype(np.float32)
                return l2norm(feat)
            except Exception:
                pass
        if self.use_hsv_fallback:
            try:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0,1,2], None, list(HIST_BINS), [0,180,0,256,0,256])
                hist = cv2.normalize(hist, hist).flatten().astype(np.float32)
                return l2norm(hist)
            except Exception:
                return None
        return None
