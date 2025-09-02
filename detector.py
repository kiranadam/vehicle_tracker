import time
import numpy as np
import cv2
from config import YOLO_PT, YOLO_ONNX, CONF_THRESH, VEHICLE_CLASS_IDS, NMS_IOU_THRESH, KEEP_TOPK
from utils import non_max_suppression

"""Detector wrapper: tries Ultralytics YOLO (PyTorch) first, then ONNX fallback.
Supports mid-run switching: if detections are missing for many frames,
automatically attempts to switch backend.
"""

try:
    from ultralytics import YOLO
    ULTRALYTICS = True
except Exception:
    ULTRALYTICS = False

try:
    import onnxruntime as ort
    ONNXRT = True
except Exception:
    ONNXRT = False

class Detector:
    def __init__(self, pt_path=YOLO_PT, onnx_path=YOLO_ONNX, conf_thr=CONF_THRESH):
        self.pt_path = pt_path
        self.onnx_path = onnx_path
        self.conf_thr = conf_thr
        self.backend = None
        self.pt_model = None
        self.onnx_sess = None
        self._init_try_order()
        self.consecutive_empty = 0  # consecutive frames with no detections

    def _init_try_order(self):
        # prefer PT if available and ultralytics present
        if self.pt_path and ULTRALYTICS:
            try:
                self.pt_model = YOLO(self.pt_path)
                self.backend = 'pytorch'
                print("[Detector] Using Ultralytics PyTorch:", self.pt_path)
                return
            except Exception as e:
                print("[Detector] PyTorch init failed:", e)
        # fallback to ONNX if available
        if self.onnx_path and ONNXRT:
            try:
                self.onnx_sess = ort.InferenceSession(self.onnx_path, providers=['CPUExecutionProvider'])
                self.backend = 'onnx'
                print("[Detector] Using ONNX Runtime:", self.onnx_path)
                return
            except Exception as e:
                print("[Detector] ONNX init failed:", e)
        # no valid backend
        raise RuntimeError("No detector backend available. Provide YOLO_PT or YOLO_ONNX and required libs.")

    def try_switch_to_onnx(self):
        if self.backend == 'onnx': return False
        if self.onnx_path and ONNXRT:
            try:
                self.onnx_sess = ort.InferenceSession(self.onnx_path, providers=['CPUExecutionProvider'])
                self.backend = 'onnx'
                print("[Detector] Switched to ONNX runtime backend.")
                return True
            except Exception as e:
                print("[Detector] ONNX switch failed:", e)
        return False

    def try_switch_to_pytorch(self):
        if self.backend == 'pytorch': return False
        if self.pt_path and ULTRALYTICS:
            try:
                self.pt_model = YOLO(self.pt_path)
                self.backend = 'pytorch'
                print("[Detector] Switched to PyTorch backend.")
                return True
            except Exception as e:
                print("[Detector] PyTorch switch failed:", e)
        return False

    def _postprocess(self, raw_dets, frame_shape):
        """
        raw_dets -> list of [x1,y1,x2,y2,score,class] (some fields may be None)
        apply class filtering and NMS
        """
        if len(raw_dets) == 0:
            return []
        # optional class filter
        dets = []
        for d in raw_dets:
            x1,y1,x2,y2,conf,cls = d
            if conf < self.conf_thr:
                continue
            if VEHICLE_CLASS_IDS is not None and cls is not None:
                if cls not in VEHICLE_CLASS_IDS:
                    continue
            dets.append([int(x1),int(y1),int(x2),int(y2),float(conf),cls])
        if len(dets) == 0:
            return []
        boxes = [d[:4] for d in dets]
        scores = [d[4] for d in dets]
        keep = non_max_suppression(boxes, scores, iou_threshold=NMS_IOU_THRESH, top_k=KEEP_TOPK)
        kept = [dets[i] for i in keep]
        return kept

    def detect(self, frame):
        """
        Returns list of detections: [x1,y1,x2,y2,score,class]
        """
        H,W = frame.shape[:2]
        try:
            
            if self.backend == 'onnx' and self.onnx_sess is not None:
                blob = cv2.dnn.blobFromImage(frame, 1/255.0, (640,640), swapRB=True, crop=False)
                self.onnx_sess.run(None, {self.onnx_sess.get_inputs()[0].name: blob})
                # NOTE: ONNX output parsing can be model-dependent. Try a generic fallback:
                outs = self.onnx_sess.run(None, {self.onnx_sess.get_inputs()[0].name: blob})
                # attempt to parse flatten format
                try:
                    outs_arr = np.array(outs[0])
                    flat = outs_arr.reshape(-1, outs_arr.shape[-1])
                    raw = []
                    for det in flat:
                        if det.shape[0] < 6: continue
                        conf = float(det[4])
                        if conf < self.conf_thr: continue
                        coords = det[0:4]
                        if np.max(coords) <= 1.0:
                            cx = coords[0]*W; cy = coords[1]*H; bw = coords[2]*W; bh = coords[3]*H
                            x1 = cx - bw/2; y1 = cy - bh/2; x2 = cx + bw/2; y2 = cy + bh/2
                        else:
                            x1,y1,x2,y2 = coords[0:4]
                        raw.append([x1,y1,x2,y2,conf,None])
                    dets = self._postprocess(raw, frame.shape)
                except Exception:
                    dets = []
            elif self.backend == 'pytorch' and self.pt_model is not None:
                res = self.pt_model(frame, imgsz=640, conf=self.conf_thr)[0]
                raw = []
                if hasattr(res, 'boxes') and res.boxes is not None:
                    for b in res.boxes:
                        try:
                            xyxy = b.xyxy[0].cpu().numpy()
                        except Exception:
                            xyxy = np.array(b.xyxy).astype(float)
                        try:
                            conf = float(b.conf[0].cpu().numpy()) if hasattr(b,'conf') else float(b.conf)
                        except Exception:
                            conf = float(getattr(b,'conf',0.0))
                        try:
                            cls = int(b.cls[0].cpu().numpy()) if hasattr(b,'cls') else int(b.cls)
                        except Exception:
                            cls = None
                        raw.append([xyxy[0], xyxy[1], xyxy[2], xyxy[3], conf, cls])
                dets = self._postprocess(raw, frame.shape)

            else:
                dets = []
        except Exception as e:
            print("[Detector] detection error:", e)
            dets = []

        if len(dets) == 0:
            self.consecutive_empty += 1
        else:
            self.consecutive_empty = 0
        return dets
