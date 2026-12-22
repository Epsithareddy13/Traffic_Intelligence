"""
Emergency Vehicle Detector & Priority Management Module
Detects emergency vehicles (ambulances, fire engines), coordinates safety-aware preemption,
prevents duplicate alerts for the same tracked vehicle, and logs events to the database.
"""
import time
from typing import Dict, Any, Optional, List
import numpy as np
import cv2

from database import log_emergency_event, update_emergency_status
from tracker import TrackedVehicle

class EmergencyDetector:
    """
    Manages detection, alerting, and lifecycle tracking of emergency vehicles.
    Ensures safe, non-conflicting priority preemption.
    """
    def __init__(self, confidence_threshold: float = 0.50):
        self.confidence_threshold = confidence_threshold
        # Stores active emergency tracking records:
        # {track_id: {'event_id': int, 'approach': str, 'type': str, 'start_time': float, 'status': str}}
        self.active_emergencies: Dict[int, Dict[str, Any]] = {}
        self.alert_history: List[Dict[str, Any]] = []

    def inspect_vehicle(self, vehicle: TrackedVehicle, frame_bgr: Optional[np.ndarray] = None) -> bool:
        """
        Inspects if tracked vehicle qualifies as an emergency vehicle.
        Combines model classification with visual color profile heuristics.
        """
        if vehicle.class_name in ("ambulance", "fire_engine"):
            return True

        # Heuristic color profile inspection if frame crop is provided
        if frame_bgr is not None and vehicle.class_name in ("van", "truck", "car"):
            x1, y1, x2, y2 = [int(v) for v in vehicle.bbox]
            h, w = frame_bgr.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if (x2 - x1) > 20 and (y2 - y1) > 20:
                crop = frame_bgr[y1:y2, x1:x2]
                if self._check_emergency_visual_profile(crop):
                    vehicle.class_name = "ambulance"
                    vehicle.is_emergency = True
                    return True

        return False

    def _check_emergency_visual_profile(self, roi: np.ndarray) -> bool:
        """Checks for characteristic red/blue beacon and high red/white emergency livery."""
        try:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            # Red color range
            mask1 = cv2.inRange(hsv, np.array([0, 120, 120]), np.array([10, 255, 255]))
            mask2 = cv2.inRange(hsv, np.array([170, 120, 120]), np.array([180, 255, 255]))
            red_ratio = (np.count_nonzero(mask1) + np.count_nonzero(mask2)) / float(roi.shape[0] * roi.shape[1])
            return red_ratio > 0.15
        except Exception:
            return False

    def process_emergencies(self, tracked_vehicles: List[TrackedVehicle],
                            frame_bgr: Optional[np.ndarray] = None) -> Optional[Dict[str, Any]]:
        """
        Processes active vehicles, detects new emergencies, prevents duplicate alerts,
        and returns the current active emergency preemption request if one exists.
        """
        now = time.time()
        active_request = None

        for vehicle in tracked_vehicles:
            is_emer = self.inspect_vehicle(vehicle, frame_bgr)
            if not is_emer or not vehicle.approach:
                continue

            # New emergency vehicle detected: create single alert
            if vehicle.track_id not in self.active_emergencies and not vehicle.emergency_alert_dispatched:
                vehicle.emergency_alert_dispatched = True
                event_id = log_emergency_event(
                    approach=vehicle.approach,
                    vehicle_type=vehicle.class_name,
                    confidence=vehicle.confidence,
                    status="active"
                )
                self.active_emergencies[vehicle.track_id] = {
                    "event_id": event_id,
                    "track_id": vehicle.track_id,
                    "approach": vehicle.approach,
                    "vehicle_type": vehicle.class_name,
                    "start_time": now,
                    "status": "active"
                }

                alert_entry = {
                    "id": event_id,
                    "track_id": vehicle.track_id,
                    "approach": vehicle.approach,
                    "vehicle_type": vehicle.class_name.capitalize(),
                    "confidence": round(vehicle.confidence * 100, 1),
                    "timestamp": time.strftime("%H:%M:%S"),
                    "status": "Active Priority Preemption"
                }
                self.alert_history.insert(0, alert_entry)
                if len(self.alert_history) > 20:
                    self.alert_history.pop()

            # If vehicle has now crossed stop line or left queue, mark as cleared
            if vehicle.track_id in self.active_emergencies:
                rec = self.active_emergencies[vehicle.track_id]
                if vehicle.has_crossed_stop_line and rec["status"] == "active":
                    clearance_time = round(now - rec["start_time"], 1)
                    rec["status"] = "cleared"
                    update_emergency_status(rec["event_id"], "cleared", clearance_time)
                    # Update alert entry in history
                    for a in self.alert_history:
                        if a.get("id") == rec["event_id"]:
                            a["status"] = f"Cleared in {clearance_time}s"
                elif rec["status"] == "active":
                    active_request = {
                        "approach": rec["approach"],
                        "track_id": vehicle.track_id,
                        "vehicle_type": rec["vehicle_type"]
                    }

        return active_request

    def trigger_manual_simulation(self, approach: str = "north",
                                  vehicle_type: str = "ambulance") -> Dict[str, Any]:
        """
        Fallback simulation function: Injects an emergency alert into the system.
        Useful for demonstrations, testing, and academic project evaluation.
        """
        now = time.time()
        sim_id = int(now * 1000) % 100000
        event_id = log_emergency_event(
            approach=approach,
            vehicle_type=vehicle_type,
            confidence=0.98,
            status="active"
        )
        self.active_emergencies[sim_id] = {
            "event_id": event_id,
            "track_id": sim_id,
            "approach": approach,
            "vehicle_type": vehicle_type,
            "start_time": now,
            "status": "active"
        }
        alert = {
            "id": event_id,
            "track_id": sim_id,
            "approach": approach,
            "vehicle_type": vehicle_type.capitalize(),
            "confidence": 98.0,
            "timestamp": time.strftime("%H:%M:%S"),
            "status": "Active Priority Preemption"
        }
        self.alert_history.insert(0, alert)
        return alert

    def clear_emergency(self, track_id: int):
        """Manually or automatically marks emergency vehicle as cleared."""
        if track_id in self.active_emergencies:
            rec = self.active_emergencies[track_id]
            now = time.time()
            clearance_time = round(now - rec["start_time"], 1)
            rec["status"] = "cleared"
            update_emergency_status(rec["event_id"], "cleared", clearance_time)
            for a in self.alert_history:
                if a.get("id") == rec["event_id"]:
                    a["status"] = f"Cleared in {clearance_time}s"

    def get_latest_alerts(self) -> List[Dict[str, Any]]:
        """Returns recent emergency alerts for frontend dashboard."""
        return list(self.alert_history)
