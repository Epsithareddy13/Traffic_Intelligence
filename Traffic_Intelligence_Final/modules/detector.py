"""
Detector & Tracker Module
Wraps YOLO object detection (COCO classes for vehicles & emergency vehicle recognition)
and maintains persistent tracking (track ID, centroid trajectory, speed).
"""
import math
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

# Mapping COCO class IDs to standard vehicle names
COCO_VEHICLE_MAP = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

class CentroidTracker:
    """
    Lightweight tracker that tracks bounding boxes/centroids across frames,
    assigning persistent track_ids and maintaining trajectory histories.
    """
    def __init__(self, max_disappeared: int = 25, max_distance_px: float = 85.0):
        self.next_track_id = 1
        self.objects: Dict[int, Tuple[float, float]] = {}
        self.trajectories: Dict[int, List[Tuple[float, float]]] = {}
        self.class_types: Dict[int, str] = {}
        self.disappeared: Dict[int, int] = {}
        self.max_disappeared = max_disappeared
        self.max_distance_px = max_distance_px

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Detections format: [{'bbox': (x1, y1, x2, y2), 'class': str, 'conf': float}, ...]
        Returns tracked objects list: [{'track_id', 'class', 'x', 'y', 'bbox'}, ...]
        """
        if len(detections) == 0:
            for track_id in list(self.disappeared.keys()):
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    self._deregister(track_id)
            return self._build_results()

        input_centroids = []
        input_classes = []
        input_bboxes = []

        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            input_centroids.append((cx, cy))
            input_classes.append(d.get("class", "car"))
            input_bboxes.append((x1, y1, x2, y2))

        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self._register(input_centroids[i], input_classes[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            # Distance matrix between current object centroids and input centroids
            D = np.zeros((len(object_ids), len(input_centroids)))
            for i, (ox, oy) in enumerate(object_centroids):
                for j, (ix, iy) in enumerate(input_centroids):
                    D[i, j] = math.hypot(ox - ix, oy - iy)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance_px:
                    continue

                track_id = object_ids[row]
                self.objects[track_id] = input_centroids[col]
                self.trajectories[track_id].append(input_centroids[col])
                if len(self.trajectories[track_id]) > 40:
                    self.trajectories[track_id].pop(0)

                # Keep class or update if more specific (like emergency)
                new_class = input_classes[col]
                if new_class in ("ambulance", "fire_engine") or self.class_types[track_id] == "car":
                    self.class_types[track_id] = new_class

                self.disappeared[track_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            for row in unused_rows:
                track_id = object_ids[row]
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    self._deregister(track_id)

            unused_cols = set(range(0, D.shape[1])).difference(used_cols)
            for col in unused_cols:
                self._register(input_centroids[col], input_classes[col])

        return self._build_results()

    def _register(self, centroid: Tuple[float, float], vehicle_class: str):
        self.objects[self.next_track_id] = centroid
        self.trajectories[self.next_track_id] = [centroid]
        self.class_types[self.next_track_id] = vehicle_class
        self.disappeared[self.next_track_id] = 0
        self.next_track_id += 1

    def _deregister(self, track_id: int):
        if track_id in self.objects:
            del self.objects[track_id]
        if track_id in self.trajectories:
            del self.trajectories[track_id]
        if track_id in self.class_types:
            del self.class_types[track_id]
        if track_id in self.disappeared:
            del self.disappeared[track_id]

    def _build_results(self) -> List[Dict[str, Any]]:
        results = []
        for track_id, (cx, cy) in self.objects.items():
            results.append({
                "track_id": track_id,
                "class": self.class_types.get(track_id, "car"),
                "x": cx,
                "y": cy,
                "is_emergency": self.class_types.get(track_id, "car") in ("ambulance", "fire_engine", "police"),
                "trajectory": list(self.trajectories.get(track_id, []))
            })
        return results


class VehicleDetector:
    """
    Integrates YOLOv8 deep learning detection with tracker.
    Gracefully falls back to heuristic/simulation tracking if YOLO weights are loading.
    """
    def __init__(self, model_name: str = "yolov8n.pt", use_yolo: bool = True):
        self.tracker = CentroidTracker()
        self.model = None
        self.use_yolo = use_yolo
        if self.use_yolo:
            try:
                from ultralytics import YOLO
                self.model = YOLO(model_name)
                print(f"[Detector] YOLO model {model_name} initialized successfully.")
            except Exception as e:
                print(f"[Detector] Ultralytics YOLO not ready or failed ({e}). Using native tracker.")
                self.model = None

    def detect_and_track_frame(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Runs YOLO detection on frame_bgr and returns tracked vehicles with track IDs.
        """
        detections = []
        if self.model is not None and frame_bgr is not None:
            results = self.model(frame_bgr, verbose=False)[0]
            for box in results.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                if conf < 0.35:
                    continue

                if cls_id in COCO_VEHICLE_MAP:
                    v_name = COCO_VEHICLE_MAP[cls_id]
                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    # Heuristic color check for ambulance (high red/white contrast in upper portion)
                    if v_name in ("van", "bus", "truck"):
                        roi = frame_bgr[int(max(0, y1)):int(min(frame_bgr.shape[0], y2)),
                                        int(max(0, x1)):int(min(frame_bgr.shape[1], x2))]
                        if self._is_emergency_color_profile(roi):
                            v_name = "ambulance"

                    detections.append({
                        "bbox": (x1, y1, x2, y2),
                        "class": v_name,
                        "conf": conf
                    })

        return self.tracker.update(detections)

    def _is_emergency_color_profile(self, roi: np.ndarray) -> bool:
        """Helper to spot red flashing lights / cross markings on vehicles."""
        if roi.size == 0:
            return False
        hsv = np.zeros_like(roi)
        try:
            import cv2
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            # Red color ranges in HSV
            mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
            mask2 = cv2.inRange(hsv, np.array([170, 100, 100]), np.array([180, 255, 255]))
            red_ratio = (np.count_nonzero(mask1) + np.count_nonzero(mask2)) / float(roi.shape[0] * roi.shape[1])
            return red_ratio > 0.12 # Significant red cross/stripe
        except Exception:
            return False
