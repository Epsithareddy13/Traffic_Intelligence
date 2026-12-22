"""
Vehicle Detector Module
Wraps Ultralytics YOLOv8 object detection with support for cars, motorcycles,
buses, trucks, and specialized emergency vehicle identification.
Draws visual annotations, bounding boxes, labels, tracking IDs, lane ROIs, and stop lines.
"""
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2

from config import (
    DETECTION_CONFIG, COCO_VEHICLE_CLASSES, MODELS_DIR, DEFAULT_LANE_REGIONS
)
from tracker import VehicleTracker, TrackedVehicle

# Color palettes for visualization (BGR format)
CLASS_COLORS = {
    "car": (245, 175, 35),           # Blue / Cyan
    "motorcycle": (0, 215, 255),     # Yellow / Gold
    "bus": (205, 50, 205),           # Purple / Magenta
    "truck": (50, 150, 255),         # Orange
    "ambulance": (0, 0, 255),        # Bright Red
    "fire_engine": (0, 70, 255),     # Deep Red
    "default": (180, 180, 180)
}

SIGNAL_COLORS = {
    "GREEN": (0, 220, 100),
    "YELLOW": (0, 215, 255),
    "RED": (50, 50, 240)
}

class DetectorPipeline:
    """
    Integrates YOLOv8 object detection with VehicleTracker
    and visual frame annotation rendering.
    """
    def __init__(self, model_name: str = DETECTION_CONFIG["MODEL_NAME"],
                 conf_threshold: float = DETECTION_CONFIG["CONFIDENCE_THRESHOLD"],
                 iou_threshold: float = DETECTION_CONFIG["IOU_THRESHOLD"]):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model = None
        self.custom_emergency_model = None
        self.tracker = VehicleTracker()

        # Try to load Ultralytics YOLOv8
        try:
            from ultralytics import YOLO
            custom_weights = MODELS_DIR / "emergency_detector.pt"
            if custom_weights.exists():
                print(f"[Detector] Loading custom emergency model: {custom_weights}")
                self.custom_emergency_model = YOLO(str(custom_weights))

            print(f"[Detector] Initializing YOLO model: {model_name}...")
            self.model = YOLO(model_name)
            print("[Detector] YOLO model initialized successfully.")
        except Exception as e:
            print(f"[Detector] Warning: Could not initialize Ultralytics YOLO ({e}). Running in simulation/fallback mode.")
            self.model = None

    def update_confidence_threshold(self, conf: float):
        """Updates minimum detection confidence threshold."""
        self.conf_threshold = max(0.1, min(0.95, conf))

    def detect_vehicles(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Runs YOLO inference on video frame and extracts vehicle bounding boxes,
        classes, and confidence scores.
        """
        detections: List[Dict[str, Any]] = []
        if self.model is None or frame_bgr is None:
            return detections

        try:
            # Ultralytics inference
            results = self.model(
                frame_bgr,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                classes=list(COCO_VEHICLE_CLASSES.keys()),
                verbose=False
            )[0]

            for box in results.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                if cls_id in COCO_VEHICLE_CLASSES:
                    class_name = COCO_VEHICLE_CLASSES[cls_id]

                    # Emergency vehicle check
                    # 1. Custom fine-tuned weights check if available
                    if self.custom_emergency_model is not None:
                        try:
                            crop = frame_bgr[int(y1):int(y2), int(x1):int(x2)]
                            c_res = self.custom_emergency_model(crop, conf=0.6, verbose=False)[0]
                            if len(c_res.boxes) > 0:
                                class_name = "ambulance"
                        except Exception:
                            pass

                    # 2. Heuristic visual strobe check for larger vehicles (buses/trucks/vans)
                    if class_name in ("bus", "truck"):
                        roi = frame_bgr[max(0, int(y1)):min(frame_bgr.shape[0], int(y2)),
                                        max(0, int(x1)):min(frame_bgr.shape[1], int(x2))]
                        if self._is_emergency_color(roi):
                            class_name = "ambulance"

                    detections.append({
                        "bbox": (x1, y1, x2, y2),
                        "class": class_name,
                        "conf": conf
                    })
        except Exception as e:
            print(f"[Detector Error] Inference failed: {e}")

        return detections

    def _is_emergency_color(self, roi: np.ndarray) -> bool:
        """Heuristic check for prominent red flashing cross or emergency color ratio."""
        if roi.size == 0 or roi.shape[0] < 20 or roi.shape[1] < 20:
            return False
        try:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            mask1 = cv2.inRange(hsv, np.array([0, 130, 130]), np.array([10, 255, 255]))
            mask2 = cv2.inRange(hsv, np.array([170, 130, 130]), np.array([180, 255, 255]))
            red_ratio = (np.count_nonzero(mask1) + np.count_nonzero(mask2)) / float(roi.shape[0] * roi.shape[1])
            return red_ratio > 0.16
        except Exception:
            return False

    def process_and_track(self, frame_bgr: np.ndarray) -> List[TrackedVehicle]:
        """Detects objects and updates tracker."""
        raw_dets = self.detect_vehicles(frame_bgr)
        tracked = self.tracker.update(raw_dets)
        return tracked

    def annotate_frame(self, frame_bgr: np.ndarray, tracked_vehicles: List[TrackedVehicle],
                       lane_manager: Any, signal_states: Dict[str, str],
                       show_polygons: bool = True, show_stop_lines: bool = True) -> np.ndarray:
        """
        Draws professional visual overlays:
        - Semi-transparent lane polygons
        - Colored virtual stop lines matching signal states
        - Bounding boxes with tracking IDs, class names, and confidence %
        - Trajectory motion tails
        """
        annotated = frame_bgr.copy()
        h, w = annotated.shape[:2]

        # 1. Draw Lane Polygons (Semi-transparent overlay)
        if show_polygons and lane_manager:
            overlay = annotated.copy()
            for key, lane in lane_manager.lanes.items():
                sig = signal_states.get(key, "RED")
                poly_color = SIGNAL_COLORS.get(sig, (80, 80, 80))
                # Fill polygon with low opacity
                cv2.fillPoly(overlay, [lane.polygon], poly_color)
                # Draw outline
                cv2.polylines(annotated, [lane.polygon], isClosed=True, color=poly_color, thickness=2)

                # Label approach name and queue count near lane centroid
                M = cv2.moments(lane.polygon)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    txt = f"{key.upper()}: Q={lane.current_queue_count}"
                    cv2.putText(annotated, txt, (cx - 40, cy),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.addWeighted(overlay, 0.20, annotated, 0.80, 0, annotated)

        # 2. Draw Virtual Stop Lines
        if show_stop_lines and lane_manager:
            for key, lane in lane_manager.lanes.items():
                sig = signal_states.get(key, "RED")
                line_color = SIGNAL_COLORS.get(sig, (0, 0, 255))
                pt1 = (int(lane.stop_line[0][0]), int(lane.stop_line[0][1]))
                pt2 = (int(lane.stop_line[1][0]), int(lane.stop_line[1][1]))
                # Glowing stop line
                cv2.line(annotated, pt1, pt2, line_color, 4, cv2.LINE_AA)
                cv2.circle(annotated, pt1, 5, line_color, -1)
                cv2.circle(annotated, pt2, 5, line_color, -1)

        # 3. Draw Tracked Vehicles
        for v in tracked_vehicles:
            x1, y1, x2, y2 = [int(val) for val in v.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            color = CLASS_COLORS.get(v.class_name, CLASS_COLORS["default"])

            # Flashing border for emergency vehicle
            thickness = 3 if v.is_emergency else 2
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Draw trajectory tail (past positions)
            if len(v.trajectory) > 2:
                pts = np.array(v.trajectory, np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

            # Label banner
            emer_badge = " [EMERGENCY!]" if v.is_emergency else ""
            status_txt = " (Queued)" if v.is_waiting_in_queue else ""
            label = f"ID:{v.track_id} {v.class_name.upper()} {v.confidence*100:.0f}%{emer_badge}{status_txt}"

            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            label_y1 = max(0, y1 - th - 6)
            label_y2 = y1

            # Background rectangle for text readability
            cv2.rectangle(annotated, (x1, label_y1), (x1 + tw + 6, label_y2), (20, 24, 33), -1)
            cv2.rectangle(annotated, (x1, label_y1), (x1 + tw + 6, label_y2), color, 1)
            cv2.putText(annotated, label, (x1 + 3, label_y2 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        return annotated

    def reset(self):
        """Resets tracker state."""
        self.tracker.reset()
