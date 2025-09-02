import argparse
import time
import cv2
from utils import cxcy_from_bbox
from detector import Detector
from reid import FastReIDExtractor
from manager import TrackManager
from config import INPUT_VIDEO, OUTPUT_VIDEO, DETECTION_EMPTY_SWITCH_THRESHOLD, DETECTION_BAD_SWITCH_THRESHOLD
from config import BOX_COLOR, PREDICTED_COLOR, TRACE_COLOR, DETECTION_COLOR, FONT, FONT_SCALE, THICKNESS


def draw(frame, dets, manager):
    vis = frame.copy()
    # draw detections
    for d in dets:
        x1,y1,x2,y2 = map(int, d[:4])
        cv2.rectangle(vis, (x1,y1), (x2,y2), DETECTION_COLOR, 1)
    # draw tracks
    for gid, tr in manager.tracks.items():
        x1,y1,x2,y2 = map(int, tr.get_bbox())
        color = BOX_COLOR if tr.misses == 0 else PREDICTED_COLOR
        cv2.rectangle(vis, (x1,y1), (x2,y2), color, 2)
        label = f"ID:{gid} {tr.speed:.1f}px/s m:{tr.misses}"
        cv2.putText(vis, label, (x1, max(12, y1-6)), FONT, FONT_SCALE, color, THICKNESS, cv2.LINE_AA)
        pts = list(tr.history)
        for k in range(1, len(pts)):
            p1 = (int(pts[k-1][0]), int(pts[k-1][1])); p2 = (int(pts[k][0]), int(pts[k][1]))
            cv2.line(vis, p1, p2, TRACE_COLOR, 2)
    return vis



"""
Entry point. Usage:
python main.py --video input.mp4 --output out.mp4 [--no-reid]
"""

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=str, default=INPUT_VIDEO)
    p.add_argument("--output", type=str, default=OUTPUT_VIDEO)
    p.add_argument("--no-reid", action="store_true", help="Disable FastReID (use HSV fallback)")
    return p.parse_args()

    

def run(video_path=INPUT_VIDEO, out_path=OUTPUT_VIDEO, no_reid=False):
    detector = Detector()
    reid = FastReIDExtractor() if not no_reid else FastReIDExtractor(use_hsv_fallback=True)
    manager = TrackManager()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video: " + str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W,H))
    frame_idx = 0
    t0 = time.time()
    last_successful_detect_frame = 0
    print("[Tracker] start. press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        dets = detector.detect(frame)
        # mid-run switching logic: if many consecutive empties, try switching backend
        if detector.consecutive_empty >= DETECTION_EMPTY_SWITCH_THRESHOLD:
            # if using pytorch, try switching to onnx
            if detector.backend == 'pytorch':
                switched = detector.try_switch_to_onnx()
                if switched:
                    detector.consecutive_empty = 0
            elif detector.backend == 'onnx':
                # maybe try switching back to pytorch if available
                detector.try_switch_to_pytorch()
        # compute features
        det_feats = [ reid.extract(frame, d[:4]) for d in dets ]

        manager.propagate_and_associate(dets, det_feats, frame_idx, fps)
        manager.prune()

        frame = draw(frame, dets, manager)
        writer.write(frame)
        cv2.imshow("Tracker", frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break

    elapsed = time.time() - t0
    print(f"[Tracker] Done. Frames: {frame_idx}, elapsed: {elapsed:.2f}s, ~{frame_idx/max(1e-6,elapsed):.2f} FPS")
    cap.release(); writer.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    args = parse_args()
    run(args.video, args.output, args.no_reid)
    #run()
