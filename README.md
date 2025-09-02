# Vehicle Tracker — EKF + Hungarian + FastReID + Ghost Deletion

This is a pure-Python, multi-file vehicle tracking pipeline:

- YOLOv11 detector (PyTorch `.pt` via ultralytics preferred; ONNX runtime fallback)
- EKF (4D) per-track [x, y, vx, vy]
- Hungarian assignment using fused cost: EKF Mahalanobis + FastReID (cosine)
- FastReID vehicle embeddings; HSV histogram fallback if FastReID not configured
- Motion gating (Mahalanobis χ²) and appearance hard gate to reduce ID swaps
- Global IDs (never reassigned), miss counter, skip-update on misses, ghost deletion
- NMS to remove duplicate detections
- Mid-run detector switching when detection failures happen

## Quick start

1. Put files into a folder, e.g. `vehicle_tracker/`.
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
  
3. Provide YOLO weights (optional):
   - Set environment variables `YOLO_PT` and/or `YOLO_ONNX` or edit `config.py`.
   - [Download yolo11l.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11l.pt)
4. (Optional) Provide FastReID config & weights via environment:
   - `FASTREID_CFG` and `FASTREID_WEIGHTS`
   - [Download FASTREID_CFG](https://github.com/JDAI-CV/fast-reid/blob/master/configs/VehicleID/bagtricks_R50-ibn.yml)
   - [Downlaod FASTREID_WEIGHTS](https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/vehicleid_bot_R50-ibn.pth)
5. Run:
   ```bash
   python main.py --video Video.mp4 --output tracked.mp4 
   ```
   Add `--no-reid` to force HSV fallback for all embeddings.

## Notes and tuning
- Tune `MAHALANOBIS_GATE`, `MIN_REID_SIM`, `FUSE_W_EKF` and `FUSE_W_APP` in `config.py`.
- `DETECTION_EMPTY_SWITCH_THRESHOLD` controls mid-run YOLO backend switching when detections are missing.

## Files
- `detector.py` — loader + PT↔ONNX switching + NMS
- `reid.py` — FastReID wrapper + HSV fallback
- `ekf.py` — EKF logic
- `track.py` — per-track state (confidence + miss logic)
- `manager.py` — association + ghost deletion
- `visualize.py` — drawing
- `main.py` — orchestrator
