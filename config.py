import os

"""
Configuration for the tracker. Edit paths and thresholds here.
"""

# I/O input and output video 
INPUT_VIDEO = "Video.mp4"
OUTPUT_VIDEO = "output_tracked.mp4"

# Detector weights (point to your files or set env vars)
YOLO_PT = os.environ.get("YOLO_PT", "yolo11l.pt")   # set to None to disable PT attempt
YOLO_ONNX = os.environ.get("YOLO_ONNX", "YOLOv11.onnx")

# Detection thresholds
CONF_THRESH = 0.25         
NMS_IOU_THRESH = 0.5        
KEEP_TOPK = 200    # max detection to keep in a frame

# Optionally only keep certain class ids (COCO default): None means keep all
VEHICLE_CLASS_IDS = [2, 3, 5, 7]  # car, motorcycle, bus, truck. Set None to disable not diaplayed class

# EKF + gating + fusion
MAHALANOBIS_GATE = 9.21    # chi2(2) ~ 9.21
MIN_REID_SIM = 0.15
FUSE_W_EKF = 0.0
#FUSE_W_APP = 0.3

# Track lifecycle (ghost deletion)
MAX_MISSES = 6
STATIC_FRAMES_TO_DELETE = 30

# Appearance
USE_HSV_FALLBACK = True
HIST_BINS = (16, 8, 8)

# FastReID config/weights (optional)
FASTREID_CFG = os.environ.get("FASTREID_CFG", "bagtricks_R50-ibn.yml")
FASTREID_WEIGHTS = os.environ.get("FASTREID_WEIGHTS", "vehicleid_bot_R50-ibn.pth")

# YOLO switching / mid-run failover
DETECTION_EMPTY_SWITCH_THRESHOLD = 8   # consecutive frames with no detections before attempting switch
DETECTION_BAD_SWITCH_THRESHOLD = 15    # larger threshold for further action

# Visualization
BOX_COLOR = (0, 200, 0)
PREDICTED_COLOR = (80, 160, 255)
TRACE_COLOR = (255, 255, 0)
DETECTION_COLOR = (200, 200, 200)
FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.45
THICKNESS = 1

# Ghost deletion tuning
TRACK_CONFIDENCE_DECAY = 0.75
MIN_TRACK_CONFIDENCE = 0.2
MIN_TRACK_AREA = 50.0

# New track IoU threshold (duplicate prevention)
NEW_TRACK_IOU_THRESHOLD = 0.5
MIN_CONF_FOR_NEW_TRACK = 0.2

