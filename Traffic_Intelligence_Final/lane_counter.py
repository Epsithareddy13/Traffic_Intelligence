"""
Lane Counter & Intersection Geometry Module
Manages the 4-way intersection approaches (North, South, East, West).
Handles point-in-polygon assignment, virtual stop-line crossing detection,
duplicate-count prevention, queue vs crossed vehicle separation, and class breakdown.
"""
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2

from config import DEFAULT_LANE_REGIONS, PCE_WEIGHTS, CONGESTION_LEVELS
from tracker import TrackedVehicle

def ccw(A: Tuple[float, float], B: Tuple[float, float], C: Tuple[float, float]) -> bool:
    """Tests if three points are listed in counterclockwise order."""
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

def segments_intersect(p1: Tuple[float, float], p2: Tuple[float, float],
                       q1: Tuple[float, float], q2: Tuple[float, float]) -> bool:
    """Returns True if line segment (p1, p2) intersects with (q1, q2)."""
    return (ccw(p1, q1, q2) != ccw(p2, q1, q2)) and (ccw(p1, p2, q1) != ccw(p1, p2, q2))


class ApproachLane:
    """Represents a single directional approach of the four-way intersection."""
    def __init__(self, key: str, config: Dict[str, Any]):
        self.key = key                                # 'north', 'south', 'east', 'west'
        self.name = config.get("name", key.capitalize() + " Approach")
        self.polygon = np.array(config["polygon"], dtype=np.int32)
        self.stop_line = config["stop_line"]          # [[x1, y1], [x2, y2]]
        self.flow_direction = config.get("flow_direction", "down")
        
        # Live vehicle stats
        self.current_queue_count: int = 0
        self.total_crossed_count: int = 0
        self.pce_score: float = 0.0
        self.average_wait_time: float = 0.0
        self.class_counts: Dict[str, int] = {
            "car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "ambulance": 0, "fire_engine": 0
        }
        self.crossed_track_ids: set = set()
        self.active_emergency: bool = False
        self.active_emergency_id: Optional[int] = None

    def update_geometry(self, polygon: List[List[int]], stop_line: List[List[int]]):
        """Allows dynamically configuring lane boundary polygon and stop line."""
        self.polygon = np.array(polygon, dtype=np.int32)
        self.stop_line = stop_line

    def contains_point(self, point: Tuple[float, float]) -> bool:
        """Checks if a centroid (x, y) falls inside this approach's entry polygon."""
        pt = (float(point[0]), float(point[1]))
        return cv2.pointPolygonTest(self.polygon, pt, False) >= 0

    def check_stop_line_crossing(self, prev_pt: Tuple[float, float],
                                curr_pt: Tuple[float, float]) -> bool:
        """Checks if vehicle trajectory segment crossed this approach's stop line."""
        sl_p1 = (float(self.stop_line[0][0]), float(self.stop_line[0][1]))
        sl_p2 = (float(self.stop_line[1][0]), float(self.stop_line[1][1]))
        return segments_intersect(prev_pt, curr_pt, sl_p1, sl_p2)


class IntersectionLaneManager:
    """Coordinates all 4 approaches of the intersection."""
    def __init__(self, lane_regions: Optional[Dict[str, Any]] = None):
        cfg = lane_regions or DEFAULT_LANE_REGIONS
        self.lanes: Dict[str, ApproachLane] = {
            k: ApproachLane(k, v) for k, v in cfg.items()
        }

    def process_vehicles(self, tracked_vehicles: List[TrackedVehicle]):
        """
        Updates lane assignments, detects stop-line crossings, calculates
        queue sizes, waiting times, and vehicle class breakdowns.
        """
        # Reset current frame counts for each lane
        queue_vehicles_by_lane: Dict[str, List[TrackedVehicle]] = {k: [] for k in self.lanes}
        emergency_by_lane: Dict[str, Optional[int]] = {k: None for k in self.lanes}

        for vehicle in tracked_vehicles:
            curr_pos = vehicle.centroid
            prev_pos = vehicle.trajectory[-2] if len(vehicle.trajectory) >= 2 else curr_pos

            # Determine which lane polygon the vehicle is in
            matched_lane_key = None
            for key, lane in self.lanes.items():
                if lane.contains_point(curr_pos):
                    matched_lane_key = key
                    break

            if matched_lane_key:
                vehicle.approach = matched_lane_key

            lane_key = vehicle.approach
            if not lane_key or lane_key not in self.lanes:
                continue

            lane = self.lanes[lane_key]

            # 1. Stop Line Crossing Detection (Vehicle passing through intersection)
            if not vehicle.has_crossed_stop_line:
                if lane.check_stop_line_crossing(prev_pos, curr_pos):
                    # Prevent duplicate counting with track ID
                    if vehicle.track_id not in lane.crossed_track_ids:
                        vehicle.has_crossed_stop_line = True
                        vehicle.is_waiting_in_queue = False
                        lane.crossed_track_ids.add(vehicle.track_id)
                        lane.total_crossed_count += 1
                        
                        # Increment class breakdown count for this lane
                        cls_name = vehicle.class_name
                        lane.class_counts[cls_name] = lane.class_counts.get(cls_name, 0) + 1

            # 2. Queue Status (Vehicle waiting before the stop line)
            is_in_roi = lane.contains_point(curr_pos)
            vehicle.update_queue_status(is_in_roi, CONGESTION_LEVELS["STATIONARY_SPEED_PX"])

            if vehicle.is_waiting_in_queue and not vehicle.has_crossed_stop_line:
                queue_vehicles_by_lane[lane_key].append(vehicle)
                if vehicle.is_emergency:
                    emergency_by_lane[lane_key] = vehicle.track_id

        # Aggregate stats per lane
        for key, lane in self.lanes.items():
            queued = queue_vehicles_by_lane[key]
            lane.current_queue_count = len(queued)
            lane.active_emergency = emergency_by_lane[key] is not None
            lane.active_emergency_id = emergency_by_lane[key]

            # Compute Passenger Car Equivalent (PCE) score
            total_pce = 0.0
            total_wait = 0.0
            for v in queued:
                pce_weight = PCE_WEIGHTS.get(v.class_name, 1.0)
                total_pce += pce_weight
                total_wait += v.total_wait_time

            lane.pce_score = round(total_pce, 1)
            lane.average_wait_time = round(total_wait / max(1, len(queued)), 1)

    def get_summary(self) -> Dict[str, Any]:
        """Returns consolidated dictionary of intersection approach states."""
        summary = {}
        for key, lane in self.lanes.items():
            summary[key] = {
                "name": lane.name,
                "queue_count": lane.current_queue_count,
                "crossed_count": lane.total_crossed_count,
                "pce_score": lane.pce_score,
                "average_wait_time": lane.average_wait_time,
                "class_counts": dict(lane.class_counts),
                "has_emergency": lane.active_emergency,
                "emergency_id": lane.active_emergency_id
            }
        return summary

    def reset_counts(self):
        """Resets cumulative counts for new simulation or video."""
        for lane in self.lanes.values():
            lane.current_queue_count = 0
            lane.total_crossed_count = 0
            lane.pce_score = 0.0
            lane.average_wait_time = 0.0
            lane.crossed_track_ids.clear()
            lane.active_emergency = False
            lane.active_emergency_id = None
            lane.class_counts = {k: 0 for k in lane.class_counts}
