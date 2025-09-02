from collections import deque
from ekf import EKF4
from utils import cxcy_from_bbox, bbox_area
import math
from config import TRACK_CONFIDENCE_DECAY, MIN_TRACK_AREA

class Track:
    """
    Per-track object with EKF, appearance feature, confidence and miss logic.
    """
    def __init__(self, gid, bbox, feature, frame_idx, fps, history_len=10, init_conf=1.0):
        self.id = gid
        self.bbox = bbox[:4]
        (cx,cy), (bw,bh) = cxcy_from_bbox(bbox)
        self.box_wh = (bw,bh)
        self.kf = EKF4(dt=1.0, process_var=1.0, meas_var=10.0)
        self.kf.initiate(cx, cy, vx=0.0, vy=0.0)
        self.feature = feature
        self.history = deque(maxlen=history_len)
        self.fps = fps if fps > 0 else 1.0
        self.history.append((cx, cy, frame_idx / self.fps))
        self.hits = 1
        self.age = 1
        self.misses = 0
        self.time_since_update = 0
        self.last_update_frame = frame_idx
        self.speed = 0.0
        self.smoothed_speed = 0.0
        self.static_frames = 0
        self.score = float(bbox[4]) if len(bbox)>4 else 0.0
        # A track confidence score that decays on misses; high=likely real
        self.confidence = float(init_conf)

    def predict(self):
        """
        Predict forward one step (KF predict). Returns predicted center (cx, cy).
        """
        self.kf.predict()
        self.age += 1
        z_hat, _ = self.kf.z_pred_and_S()
        return float(z_hat[0]), float(z_hat[1])

    def update(self, bbox, frame_idx, feature=None):
        """
        Update with a detection measurement. Reset miss counters and boost confidence.
        """
        self.misses = 0
        self.time_since_update = 0
        self.last_update_frame = frame_idx
        self.hits += 1
        self.bbox = bbox[:4]
        (cx,cy), (bw,bh) = cxcy_from_bbox(bbox[:4])
        self.box_wh = (bw,bh)
        if feature is not None:
            if self.feature is None:
                self.feature = feature
            else:
                # EMA smoothing for feature
                self.feature = 0.85 * self.feature + 0.15 * feature
        # KF update uses center measurement
        self.kf.update(cx, cy)
        ts = frame_idx / self.fps
        self.history.append((cx, cy, ts))
        vx = float(self.kf.x[2,0]); vy = float(self.kf.x[3,0])
        inst_speed = math.hypot(vx, vy) * self.fps
        # speed smoothing
        self.smoothed_speed = 0.6 * self.smoothed_speed + 0.4 * inst_speed
        self.speed = self.smoothed_speed
        # reset static frames counter on movement
        self.static_frames = 0 if self.speed >= 1.0 else (self.static_frames + 1)
        # increase confidence up to 1.0 on successful updates
        self.confidence = min(1.0, self.confidence + 0.1)

    def mark_missed(self, frame_idx):
        """
        Called when track was not assigned any detection this frame.
        We increment miss counters, synthesize bbox based on predicted KF, and decay confidence.
        """
        self.misses += 1
        self.time_since_update += 1
        # predict is expected to have been called already upstream; use predicted z_hat
        z_hat, _ = self.kf.z_pred_and_S()
        cx, cy = float(z_hat[0]), float(z_hat[1])
        bw, bh = self.box_wh
        x1 = int(cx - bw/2); y1 = int(cy - bh/2); x2 = int(cx + bw/2); y2 = int(cy + bh/2)
        self.bbox = [x1, y1, x2, y2]
        ts = frame_idx / self.fps
        self.history.append((cx, cy, ts))
        vx = float(self.kf.x[2,0]); vy = float(self.kf.x[3,0])
        inst_speed = math.hypot(vx, vy) * self.fps
        self.smoothed_speed = 0.6 * self.smoothed_speed + 0.4 * inst_speed
        self.speed = self.smoothed_speed
        if self.speed < 1.0:
            self.static_frames += 1
        # decay confidence multiplicatively
        try:
            decay = float(TRACK_CONFIDENCE_DECAY)
        except Exception:
            decay = 0.75
        self.confidence = max(0.0, self.confidence * decay)

    def is_deleted(self, max_misses, static_threshold, min_confidence, min_area):
        """
        Decide if the track should be removed (ghost deletion).
        Conditions:
         - exceeded consecutive misses
         - low confidence
         - very small bbox area (likely noise)
         - too many static frames
        """
        # 1) too many misses
        if self.misses > max_misses:
            return True
        # 2) too low confidence
        if self.confidence < min_confidence:
            return True
        # 3) very small bbox area (sensor noise)
        try:
            area = bbox_area(self.bbox)
            if area < min_area:
                return True
        except Exception:
            pass
        # 4) static for too long
        if self.static_frames >= static_threshold:
            return True
        return False

    def get_bbox(self):
        return self.bbox
