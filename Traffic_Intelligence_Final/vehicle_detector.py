"""
Vehicle Detector Module (vehicle_detector.py)
Wraps Ultralytics YOLOv8 object detection with support for cars, motorcycles,
buses, trucks, and emergency vehicle identification.
Provides both single-frame and video batch detection capabilities.
"""
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2

from config import (
    DETECTION_CONFIG, COCO_VEHICLE_CLASSES, MODELS_DIR, DEFAULT_LANE_REGIONS
)
from detector import DetectorPipeline, CLASS_COLORS, SIGNAL_COLORS
from tracker import VehicleTracker, TrackedVehicle

class VehicleDetector(DetectorPipeline):
    """
    Vehicle detector supporting YOLOv8 inference, multi-class vehicle detection,
    and single-image static analysis.
    
    Supported COCO Vehicle Classes:
    - 2: 'car'
    - 3: 'motorcycle'
    - 5: 'bus'
    - 7: 'truck'
    
    Emergency Vehicle Support:
    - Heuristic visual profile inspection (red/blue strobe & livery)
    - Optional fine-tuned weights support (models/emergency_detector.pt)
    """
    def __init__(self, model_name: str = DETECTION_CONFIG["MODEL_NAME"],
                 conf_threshold: float = DETECTION_CONFIG["CONFIDENCE_THRESHOLD"],
                 iou_threshold: float = DETECTION_CONFIG["IOU_THRESHOLD"]):
        super().__init__(model_name=model_name, conf_threshold=conf_threshold, iou_threshold=iou_threshold)

    def process_image(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Processes a static image frame:
        Detects vehicles, assigns them to lane regions, and computes vehicle counts by class.
        """
        if image_bgr is None:
            return {"error": "Invalid or empty image frame"}

        raw_detections = self.detect_vehicles(image_bgr)
        h, w = image_bgr.shape[:2]

        counts_by_class = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "ambulance": 0, "fire_engine": 0}
        lane_assignments = {"north": 0, "south": 0, "east": 0, "west": 0, "unassigned": 0}

        annotated = image_bgr.copy()

        # Draw lane regions
        for lane_name, lane_cfg in DEFAULT_LANE_REGIONS.items():
            poly = np.array(lane_cfg["polygon"], dtype=np.int32)
            cv2.polylines(annotated, [poly], isClosed=True, color=(120, 120, 120), thickness=2)
            cv2.putText(annotated, lane_name.upper(), (lane_cfg["polygon"][0][0] + 10, lane_cfg["polygon"][0][1] + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        for det in raw_detections:
            cls = det["class"]
            conf = det["conf"]
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

            if cls in counts_by_class:
                counts_by_class[cls] += 1
            else:
                counts_by_class[cls] = 1

            # Determine lane
            assigned_lane = "unassigned"
            for lane_name, lane_cfg in DEFAULT_LANE_REGIONS.items():
                poly = np.array(lane_cfg["polygon"], dtype=np.int32)
                if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0:
                    assigned_lane = lane_name
                    break
            lane_assignments[assigned_lane] += 1

            # Draw bounding box
            color = CLASS_COLORS.get(cls, (255, 255, 255))
            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            label = f"{cls.upper()} {conf*100:.0f}% [{assigned_lane}]"
            cv2.putText(annotated, label, (int(x1), max(15, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        return {
            "total_vehicles": len(raw_detections),
            "detections": raw_detections,
            "counts_by_class": counts_by_class,
            "lane_assignments": lane_assignments,
            "annotated_frame": annotated
        }

# For backward compatibility
VehicleDetectorPipeline = VehicleDetector
