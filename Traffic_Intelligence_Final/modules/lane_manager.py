"""
Lane Manager Module
Defines Lane Region of Interest (ROI) polygons, virtual stop lines,
lane heading vectors, vehicle assignment, and Passenger Car Equivalent (PCE) calculations.
"""
from typing import List, Tuple, Dict, Any, Optional
import math
from config import PCE_WEIGHTS, EMERGENCY_CLASSES

def point_in_polygon(x: float, y: float, polygon: List[Tuple[float, float]]) -> bool:
    """Ray-casting algorithm to test whether a point (x, y) is inside a 2D polygon."""
    n = len(polygon)
    inside = False
    p1x, p1y = polygon[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside

def line_segment_intersection(
    p1: Tuple[float, float], p2: Tuple[float, float],
    q1: Tuple[float, float], q2: Tuple[float, float]
) -> bool:
    """Returns True if segment (p1->p2) crosses segment (q1->q2)."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return (ccw(p1, q1, q2) != ccw(p2, q1, q2)) and (ccw(p1, p2, q1) != ccw(p1, p2, q2))


class Lane:
    """
    Represents a single directional approach or lane in an intersection.
    """
    def __init__(
        self,
        lane_id: str,
        name: str,
        roi_polygon: List[Tuple[float, float]],
        stop_line: Tuple[Tuple[float, float], Tuple[float, float]],
        direction_vector: Tuple[float, float], # Allowed forward heading (dx, dy)
        intersection_id: str = "INT-1"
    ):
        self.lane_id = lane_id
        self.name = name
        self.roi_polygon = roi_polygon
        self.stop_line = stop_line
        self.direction_vector = direction_vector
        self.intersection_id = intersection_id

        # Normalize direction vector
        mag = math.hypot(direction_vector[0], direction_vector[1])
        if mag > 0:
            self.unit_direction = (direction_vector[0] / mag, direction_vector[1] / mag)
        else:
            self.unit_direction = (0.0, 1.0)

        # Dynamic state
        self.vehicles_present: Dict[int, Dict[str, Any]] = {}
        self.class_counts: Dict[str, int] = {}
        self.total_count = 0
        self.emergency_count = 0
        self.pce_score = 0.0
        self.avg_wait_time = 0.0

    def reset_frame_data(self):
        """Reset temporary per-frame aggregates."""
        self.vehicles_present.clear()
        self.class_counts.clear()
        self.total_count = 0
        self.emergency_count = 0
        self.pce_score = 0.0

    def contains_point(self, x: float, y: float) -> bool:
        """Check if vehicle coordinate is inside this lane's ROI."""
        return point_in_polygon(x, y, self.roi_polygon)

    def add_vehicle(self, track_id: int, vehicle_class: str, pos: Tuple[float, float], speed: float, wait_time: float):
        """Add vehicle detected in this lane."""
        is_emergency = vehicle_class in EMERGENCY_CLASSES
        self.vehicles_present[track_id] = {
            "track_id": track_id,
            "class": vehicle_class,
            "pos": pos,
            "speed": speed,
            "wait_time": wait_time,
            "is_emergency": is_emergency
        }

        self.class_counts[vehicle_class] = self.class_counts.get(vehicle_class, 0) + 1
        self.total_count += 1
        if is_emergency:
            self.emergency_count += 1

        weight = PCE_WEIGHTS.get(vehicle_class, 1.0)
        self.pce_score += weight


class LaneManager:
    """
    Manages all lanes across intersections.
    Handles assigning detected vehicles to their respective lanes.
    """
    def __init__(self):
        self.lanes: Dict[str, Lane] = {}

    def register_lane(self, lane: Lane):
        self.lanes[lane.lane_id] = lane

    def get_lane(self, lane_id: str) -> Optional[Lane]:
        return self.lanes.get(lane_id)

    def assign_vehicles_to_lanes(self, tracked_vehicles: List[Dict[str, Any]]):
        """
        tracked_vehicles: list of dicts with:
        {'track_id', 'class', 'x', 'y', 'speed', 'wait_time', ...}
        Assigns each vehicle to the first lane whose ROI contains its centroid.
        """
        for lane in self.lanes.values():
            lane.reset_frame_data()

        for v in tracked_vehicles:
            vx, vy = v["x"], v["y"]
            for lane in self.lanes.values():
                if lane.contains_point(vx, vy):
                    lane.add_vehicle(
                        track_id=v["track_id"],
                        vehicle_class=v.get("class", "car"),
                        pos=(vx, vy),
                        speed=v.get("speed", 0.0),
                        wait_time=v.get("wait_time", 0.0)
                    )
                    break

    def get_lane_summary(self, lane_id: str) -> Dict[str, Any]:
        lane = self.lanes.get(lane_id)
        if not lane:
            return {}
        return {
            "lane_id": lane.lane_id,
            "name": lane.name,
            "total_count": lane.total_count,
            "emergency_count": lane.emergency_count,
            "pce_score": round(lane.pce_score, 1),
            "class_counts": dict(lane.class_counts)
        }
