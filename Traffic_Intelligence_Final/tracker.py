"""
Vehicle Tracker Module
Provides robust object tracking across video frames using centroid & IoU distance matching.
Maintains persistent track IDs, vehicle trajectory, speed estimation, queue wait time,
and prevents duplicate counting across virtual stop lines.
"""
import math
import time
from typing import List, Dict, Any, Tuple, Optional
import numpy as np

def calculate_iou(boxA: Tuple[float, float, float, float],
                  boxB: Tuple[float, float, float, float]) -> float:
    """Computes Intersection over Union (IoU) between two bounding boxes (x1, y1, x2, y2)."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0.0, xB - xA) * max(0.0, yB - yA)
    boxAArea = max(1.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxBArea = max(1.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    return interArea / float(boxAArea + boxBArea - interArea)


class TrackedVehicle:
    """Represents a single vehicle tracked across multiple video frames."""
    def __init__(self, track_id: int, bbox: Tuple[float, float, float, float],
                 class_name: str, confidence: float):
        self.track_id = track_id
        self.bbox = bbox
        self.class_name = class_name
        self.confidence = confidence
        
        # Centroid
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        self.centroid = (cx, cy)
        self.trajectory: List[Tuple[float, float]] = [(cx, cy)]
        
        # State tracking
        self.speed: float = 0.0                      # Pixels per second
        self.last_update_time: float = time.time()
        self.first_seen_time: float = time.time()
        self.disappeared_frames: int = 0
        
        # Lane & counting flags
        self.approach: Optional[str] = None
        self.is_waiting_in_queue: bool = False
        self.queue_enter_time: Optional[float] = None
        self.total_wait_time: float = 0.0            # Seconds spent queued
        self.has_crossed_stop_line: bool = False     # Prevents duplicate counting
        self.is_emergency: bool = class_name in ("ambulance", "fire_engine")
        self.emergency_alert_dispatched: bool = False

    def update_position(self, bbox: Tuple[float, float, float, float],
                        class_name: str, confidence: float):
        """Updates vehicle bounding box, computes speed, and updates trajectory."""
        now = time.time()
        dt = max(0.001, now - self.last_update_time)
        
        old_cx, old_cy = self.centroid
        new_cx = (bbox[0] + bbox[2]) / 2.0
        new_cy = (bbox[1] + bbox[3]) / 2.0
        
        dist_px = math.hypot(new_cx - old_cx, new_cy - old_cy)
        self.speed = dist_px / dt
        
        self.bbox = bbox
        self.centroid = (new_cx, new_cy)
        self.trajectory.append((new_cx, new_cy))
        if len(self.trajectory) > 50:
            self.trajectory.pop(0)
            
        # Upgrade class if more specific (e.g. emergency)
        if class_name in ("ambulance", "fire_engine") or self.class_name == "car":
            self.class_name = class_name
            self.is_emergency = class_name in ("ambulance", "fire_engine")
            
        self.confidence = max(self.confidence, confidence)
        self.last_update_time = now
        self.disappeared_frames = 0

    def update_queue_status(self, is_in_lane_roi: bool, stationary_threshold_px: float = 2.0):
        """Updates queue waiting time based on location and motion speed."""
        now = time.time()
        is_stationary = self.speed < (stationary_threshold_px * 25.0) # Scaled for fps
        
        if is_in_lane_roi and is_stationary and not self.has_crossed_stop_line:
            if not self.is_waiting_in_queue:
                self.is_waiting_in_queue = True
                self.queue_enter_time = now
            else:
                self.total_wait_time = now - (self.queue_enter_time or now)
        else:
            if self.is_waiting_in_queue and not is_in_lane_roi:
                self.is_waiting_in_queue = False


class VehicleTracker:
    """
    Centroid and IoU hybrid tracker designed for multi-approach traffic monitoring.
    Assures persistent vehicle identification and prevents duplicate counting.
    """
    def __init__(self, max_disappeared: int = 30, max_distance_px: float = 90.0):
        self.next_track_id: int = 1
        self.vehicles: Dict[int, TrackedVehicle] = {}
        self.max_disappeared: int = max_disappeared
        self.max_distance_px: float = max_distance_px
        self.crossed_ids: set = set()

    def update(self, raw_detections: List[Dict[str, Any]]) -> List[TrackedVehicle]:
        """
        raw_detections: List of dicts with keys 'bbox': (x1, y1, x2, y2), 'class': str, 'conf': float
        Returns list of active TrackedVehicle instances.
        """
        # If no detections in current frame, increment disappeared frames for all
        if len(raw_detections) == 0:
            for track_id in list(self.vehicles.keys()):
                self.vehicles[track_id].disappeared_frames += 1
                if self.vehicles[track_id].disappeared_frames > self.max_disappeared:
                    self._deregister(track_id)
            return list(self.vehicles.values())

        # If currently tracking 0 vehicles, register all current detections
        if len(self.vehicles) == 0:
            for det in raw_detections:
                self._register(det["bbox"], det.get("class", "car"), det.get("conf", 0.5))
            return list(self.vehicles.values())

        # Pair existing tracked vehicles with new detections
        tracked_ids = list(self.vehicles.keys())
        tracked_vehicles = [self.vehicles[tid] for tid in tracked_ids]

        num_tracked = len(tracked_vehicles)
        num_dets = len(raw_detections)

        # Build distance cost matrix combining Euclidean distance and IoU overlap
        cost_matrix = np.zeros((num_tracked, num_dets), dtype=np.float32)

        for i, tv in enumerate(tracked_vehicles):
            for j, det in enumerate(raw_detections):
                cx = (det["bbox"][0] + det["bbox"][2]) / 2.0
                cy = (det["bbox"][1] + det["bbox"][3]) / 2.0
                euc_dist = math.hypot(tv.centroid[0] - cx, tv.centroid[1] - cy)
                iou_overlap = calculate_iou(tv.bbox, det["bbox"])
                
                # Hybrid cost: lower is better match
                # IoU bonus reduces distance
                cost = euc_dist - (iou_overlap * 50.0)
                cost_matrix[i, j] = cost

        # Greedy assignment based on smallest cost
        assigned_tracked = set()
        assigned_dets = set()

        rows = cost_matrix.min(axis=1).argsort()
        for r in rows:
            c = cost_matrix[r].argmin()
            if r in assigned_tracked or c in assigned_dets:
                continue
            
            # If distance exceeds threshold, do not match
            if cost_matrix[r, c] > self.max_distance_px:
                continue

            track_id = tracked_ids[r]
            det = raw_detections[c]
            self.vehicles[track_id].update_position(
                det["bbox"], det.get("class", "car"), det.get("conf", 0.5)
            )
            assigned_tracked.add(r)
            assigned_dets.add(c)

        # Unmatched tracked vehicles -> increment disappeared count
        for r in range(num_tracked):
            if r not in assigned_tracked:
                track_id = tracked_ids[r]
                self.vehicles[track_id].disappeared_frames += 1
                if self.vehicles[track_id].disappeared_frames > self.max_disappeared:
                    self._deregister(track_id)

        # Unmatched new detections -> register new vehicles
        for c in range(num_dets):
            if c not in assigned_dets:
                det = raw_detections[c]
                self._register(det["bbox"], det.get("class", "car"), det.get("conf", 0.5))

        return list(self.vehicles.values())

    def _register(self, bbox: Tuple[float, float, float, float], class_name: str, confidence: float):
        vehicle = TrackedVehicle(self.next_track_id, bbox, class_name, confidence)
        self.vehicles[self.next_track_id] = vehicle
        self.next_track_id += 1

    def _deregister(self, track_id: int):
        if track_id in self.vehicles:
            del self.vehicles[track_id]

    def reset(self):
        """Resets tracker state."""
        self.vehicles.clear()
        self.crossed_ids.clear()
        self.next_track_id = 1
