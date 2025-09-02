import numpy as np
from typing import List, Tuple

def cxcy_from_bbox(bbox):
    x1,y1,x2,y2 = bbox[:4]
    w = float(x2) - float(x1)
    h = float(y2) - float(y1)
    return (x1 + w/2.0, y1 + h/2.0), (w,h)

def bbox_area(b):
    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])

def iou(a,b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    w = max(0, x2-x1); h = max(0, y2-y1)
    inter = w*h
    A = bbox_area(a); B = bbox_area(b)
    union = A + B - inter
    return inter/union if union>0 else 0.0

def l2norm(x, eps=1e-9):
    if x is None:
        return None
    v = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(v)
    return v if n < eps else (v / n)

def cosine_sim(a,b):
    if a is None or b is None:
        return 0.0
    a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a,b) / (na*nb))

def non_max_suppression(boxes: List[Tuple[int,int,int,int]],
                        scores: List[float],
                        iou_threshold: float = 0.5,
                        top_k: int = 200):
    """
    Greedy NMS. Returns indices of kept boxes.
    """
    if len(boxes) == 0:
        return []
    boxes_arr = np.array(boxes, dtype=np.float32)
    scores_arr = np.array(scores, dtype=np.float32)
    x1 = boxes_arr[:,0]; y1 = boxes_arr[:,1]
    x2 = boxes_arr[:,2]; y2 = boxes_arr[:,3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores_arr.argsort()[::-1][:top_k]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        rem_areas = areas[order[1:]]
        union = (areas[i] + rem_areas - inter)
        iou_vals = inter / (union + 1e-9)
        inds = np.where(iou_vals <= iou_threshold)[0]
        order = order[inds + 1]
    return keep
