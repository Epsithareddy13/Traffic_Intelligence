"""
Configuration Module for AI-Based Vehicle Traffic Management System
Defines all settings, parameters, threshold limits, and file paths.
"""
import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "traffic.db"
UPLOADS_DIR = BASE_DIR / "uploads"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"
SNAPSHOT_DIR = BASE_DIR / "snapshots"
AUDIO_SAMPLES_DIR = BASE_DIR / "audio_samples"
SAMPLE_VIDEO_PATH = BASE_DIR / "sample_traffic.mp4"

# Ensure essential directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Computer Vision & YOLO Object Detection Settings
# ---------------------------------------------------------------------------
DETECTION_CONFIG = {
    "MODEL_NAME": "yolov8n.pt",          # Default ultralytics YOLO model
    "CONFIDENCE_THRESHOLD": 0.35,        # Detection confidence cutoff
    "IOU_THRESHOLD": 0.45,               # NMS IoU threshold
    "DEVICE": "cpu",                     # 'cpu' or 'cuda' (auto-selected)
    "IMAGE_SIZE": 640,                   # Inference frame dimension
    "TRACKER_TYPE": "bytetrack",         # Tracking algorithm
}

# COCO vehicle class IDs
# 2: car, 3: motorcycle, 5: bus, 7: truck
COCO_VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# Passenger Car Equivalent (PCE) weights for accurate traffic load measurement
PCE_WEIGHTS = {
    "motorcycle": 0.5,
    "car": 1.0,
    "bus": 2.5,
    "truck": 3.0,
    "ambulance": 2.0,
    "fire_engine": 3.0
}

# Recognized emergency vehicle classes
EMERGENCY_CLASSES = {"ambulance", "fire_engine"}

# ---------------------------------------------------------------------------
# 2. Four-Way Intersection Geometry (North, South, East, West)
# ---------------------------------------------------------------------------
# Coordinates designed for 1280 x 720 video frames
# Each approach defines:
#   - polygon: 4 vertices defining the entry lane ROI where queuing occurs
#   - stop_line: [(x1, y1), (x2, y2)] segment crossing which indicates departure
#   - flow_direction: 'down' (North), 'up' (South), 'right' (West), 'left' (East)
DEFAULT_LANE_REGIONS = {
    "north": {
        "name": "North Approach",
        "polygon": [[530, 20], [670, 20], [670, 260], [530, 260]],
        "stop_line": [[520, 265], [680, 265]],
        "flow_direction": "down"
    },
    "south": {
        "name": "South Approach",
        "polygon": [[610, 460], [750, 460], [750, 700], [610, 700]],
        "stop_line": [[600, 455], [760, 455]],
        "flow_direction": "up"
    },
    "east": {
        "name": "East Approach",
        "polygon": [[750, 240], [1200, 240], [1200, 370], [750, 370]],
        "stop_line": [[745, 235], [745, 375]],
        "flow_direction": "left"
    },
    "west": {
        "name": "West Approach",
        "polygon": [[80, 350], [530, 350], [530, 480], [80, 480]],
        "stop_line": [[535, 345], [535, 485]],
        "flow_direction": "right"
    }
}

# ---------------------------------------------------------------------------
# 3. Congestion Thresholds
# ---------------------------------------------------------------------------
CONGESTION_LEVELS = {
    "LOW_MAX": 3,                        # 0 - 3 queued vehicles: Low
    "MEDIUM_MAX": 7,                     # 4 - 7 queued vehicles: Medium
    "HIGH_MIN": 8,                       # 8+ queued vehicles: High
    "STATIONARY_SPEED_PX": 1.2           # Speed below this is considered waiting/queued
}

# ---------------------------------------------------------------------------
# 4. Adaptive Traffic Signal Algorithm Parameters
# ---------------------------------------------------------------------------
SIGNAL_TIMING = {
    "MIN_GREEN_SEC": 8.0,                # Minimum green signal duration
    "MAX_GREEN_SEC": 45.0,               # Maximum green signal limit
    "YELLOW_SEC": 3.0,                   # Amber/yellow caution transition
    "ALL_RED_SEC": 2.0,                  # Safety clearance interval
    "DEFAULT_FIXED_GREEN_SEC": 20.0,     # Fixed-time cycle green duration
    
    # Priority Score Weights: P_i = w_q * Queue + w_w * Wait + w_c * Congestion + E
    "WEIGHT_QUEUE": 1.8,                 # Weight given to current queue size (or PCE)
    "WEIGHT_WAIT": 0.25,                 # Weight given to elapsed wait time (seconds)
    "WEIGHT_CONGESTION": 2.5,            # Weight given to congestion index (1=Low, 2=Med, 3=High)
    "WEIGHT_EMERGENCY": 100.0,           # Massive priority boost for emergency vehicle
    
    # Starvation Prevention
    "STARVATION_THRESHOLD_SEC": 55.0,    # Max waiting seconds before emergency priority boost
    "STARVATION_BOOST": 30.0             # Additional priority points for starved approach
}

# ---------------------------------------------------------------------------
# 5. Video Processing & Web Streaming
# ---------------------------------------------------------------------------
VIDEO_CONFIG = {
    "DEFAULT_FPS": 25,
    "FRAME_WIDTH": 1280,
    "FRAME_HEIGHT": 720,
    "JPEG_QUALITY": 80,
    "PROCESS_EVERY_N_FRAMES": 2          # Process 1 out of 2 frames for smooth CPU speed
}

# ---------------------------------------------------------------------------
# 6. Advanced Subsystem Configurations
# ---------------------------------------------------------------------------
CONGESTION_CONFIG = {
    "STATIONARY_SPEED_THRESHOLD": 1.2,
    "GRIDLOCK_TIME_SEC": 8.0,
    "MIN_CONGESTED_VEHICLES": 4,
    "GRIDLOCK_ALARM_INTERVAL": 15.0
}

AUDIO_CONFIG = {
    "SAMPLE_RATE": 22050,
    "FREQ_MIN": 600,
    "FREQ_MAX": 1800,
    "CONFIDENCE_THRESHOLD": 0.55
}

GREEN_WAVE_CONFIG = {
    "INTERSECTION_DISTANCE_PX": 520,
    "SPEED_PX_PER_SEC": 90.0,
    "LEAD_TIME_BUFFER_SEC": 3.0
}

VIOLATION_CONFIG = {
    "LOG_FILE": BASE_DIR / "violations_log.json",
    "SNAPSHOT_DIR": BASE_DIR / "snapshots",
    "RED_LIGHT_SPEED_MIN": 2.0,
    "WRONG_WAY_COSINE_MIN": -0.4,
    "SAVE_SNAPSHOTS": True
}

