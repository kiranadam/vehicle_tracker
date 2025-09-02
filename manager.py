import numpy as np
from scipy.optimize import linear_sum_assignment
from track import Track
from utils import cosine_sim, cxcy_from_bbox, iou, bbox_area
from config import (MAHALANOBIS_GATE, MIN_REID_SIM, FUSE_W_EKF,
                    MAX_MISSES, STATIC_FRAMES_TO_DELETE, NEW_TRACK_IOU_THRESHOLD,
                    MIN_CONF_FOR_NEW_TRACK, TRACK_CONFIDENCE_DECAY, MIN_TRACK_CONFIDENCE, MIN_TRACK_AREA)

class TrackManager:
    """
    Manages tracks: predict, associate (Hungarian), create, prune (ghost deletion).
    """
    def __init__(self):
        self.tracks = {}   # gid -> Track
        self.next_id = 1

    def create(self, bbox, feature, frame_idx, fps):
        gid = self.next_id; self.next_id += 1
        tr = Track(gid, bbox, feature, frame_idx, fps)
        self.tracks[gid] = tr
        return tr

    def delete(self, gid):
        if gid in self.tracks:
            del self.tracks[gid]

    def propagate_and_associate(self, dets, det_feats, frame_idx, fps):
        """
        dets: list of [x1,y1,x2,y2,conf,class]
        det_feats: list of features (or None) aligned with dets
        Updates tracks in-place; does not call prune.
        """
        track_ids = list(self.tracks.keys())
        tracks_list = [ self.tracks[tid] for tid in track_ids ]

        # 1) predict all tracks
        for tr in tracks_list:
            tr.predict()

        # 2) if no existing tracks -> create for each detection above threshold
        if len(tracks_list) == 0:
            for j,d in enumerate(dets):
                if float(d[4]) >= MIN_CONF_FOR_NEW_TRACK:
                    self.create(d, det_feats[j], frame_idx, fps)
            return

        # 3) compute fused cost matrix (EKF Mahalanobis + appearance)
        T = len(tracks_list); M = len(dets)
        cost = np.full((T, M), 1e6, dtype=float)  # blocked default

        for i, tr in enumerate(tracks_list):
            for j, d in enumerate(dets):
                (dcx,dcy), _ = cxcy_from_bbox(d[:4])
                # EKF distance gating (hard gate)
                d2 = tr.kf.mahalanobis2(dcx, dcy)
                if d2 > MAHALANOBIS_GATE:
                    continue
                ekf_cost = min(d2, MAHALANOBIS_GATE) / MAHALANOBIS_GATE
                # appearance gating (hard gate)
                sim = cosine_sim(tr.feature, det_feats[j]) if (tr.feature is not None and det_feats[j] is not None) else 0.0
                if sim < MIN_REID_SIM:
                    continue
                app_cost = 1.0 - sim
                c = FUSE_W_EKF * ekf_cost + (1.0 - FUSE_W_EKF) * app_cost
                cost[i,j] = max(float(c), 1e-9)

        # 4) Hungarian assignment
        assigned_tracks = set(); assigned_dets = set()
        if cost.size > 0:
            try:
                row_ind, col_ind = linear_sum_assignment(cost)
            except Exception:
                row_ind, col_ind = np.array([], dtype=int), np.array([], dtype=int)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < 1e5:  # matched
                    assigned_tracks.add(r); assigned_dets.add(c)
                    gid = track_ids[r]
                    tr = self.tracks[gid]
                    tr.update(dets[c], frame_idx, feature=det_feats[c])

        # 5) mark missed tracks (only those not in assigned_tracks)
        for idx, tr in enumerate(tracks_list):
            if idx not in assigned_tracks:
                tr.mark_missed(frame_idx)

        # 6) create new tracks for unassigned detections — but avoid noisy duplication:
        for j in range(M):
            if j in assigned_dets:
                continue
            bbox_j = dets[j][:4]
            conf_j = float(dets[j][4]) if len(dets[j]) > 4 else 0.0
            # check IoU with predicted boxes — if high, prefer refreshing that track
            max_iou = 0.0; best_tr = None
            for tr in self.tracks.values():
                # use predicted bbox for comparison (tr.bbox already synthesized in mark_missed or latest)
                cur_iou = iou(tr.bbox, bbox_j)
                if cur_iou > max_iou:
                    max_iou = cur_iou; best_tr = tr
            # if the detection highly overlaps an existing (predicted) track, update that track
            if max_iou >= NEW_TRACK_IOU_THRESHOLD and best_tr is not None:
                best_tr.update(dets[j], frame_idx, feature=det_feats[j])
            else:
                # ensure detection has reasonable confidence before creating new track
                if conf_j >= MIN_CONF_FOR_NEW_TRACK:
                    self.create(dets[j], det_feats[j], frame_idx, fps)

    def prune(self,
              max_misses=MAX_MISSES,
              static_threshold=STATIC_FRAMES_TO_DELETE,
              min_confidence=MIN_TRACK_CONFIDENCE,
              min_area=MIN_TRACK_AREA):
        """
        Remove ghost tracks based on multiple heuristics.
        """
        to_delete = []
        for gid, tr in list(self.tracks.items()):
            if tr.is_deleted(max_misses, static_threshold, min_confidence, min_area):
                to_delete.append(gid)
        for gid in to_delete:
            # optionally log or store deleted track info here
            del self.tracks[gid]
