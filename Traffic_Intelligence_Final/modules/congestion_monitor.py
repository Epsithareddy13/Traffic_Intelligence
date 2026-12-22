"""
Feature B: Congestion & Gridlock Monitor
Tracks vehicle velocity, stationary waiting times, detects gridlocks,
and generates alerts with severity metrics.
"""
import time
import math
from typing import Dict, List, Tuple, Any
from config import CONGESTION_CONFIG

class CongestionMonitor:
    """
    Monitors lane-by-lane vehicle velocities and idle waiting times to detect
    traffic congestion and deadlock/gridlock events.
    """
    def __init__(self):
        # vehicle_id -> {"last_pos": (x, y), "last_time": t, "speed": float, "stopped_sec": float}
        self.vehicle_history: Dict[int, Dict[str, Any]] = {}
        # lane_id -> {"gridlocked": bool, "severity": float, "stopped_count": int, "max_wait": float}
        self.lane_status: Dict[str, Dict[str, Any]] = {}
        self.last_alert_time: Dict[str, float] = {}

    def update_vehicle_dynamics(self, vehicles: List[Dict[str, Any]], current_time: float):
        """
        Calculates instantaneous speeds and accumulated stopped/wait times for active vehicles.
        Expects list of dicts: [{'track_id': id, 'x': x, 'y': y}, ...]
        """
        active_ids = set()

        for v in vehicles:
            vid = v["track_id"]
            pos = (v["x"], v["y"])
            active_ids.add(vid)

            if vid not in self.vehicle_history:
                self.vehicle_history[vid] = {
                    "last_pos": pos,
                    "last_time": current_time,
                    "speed": 0.0,
                    "stopped_sec": 0.0,
                    "total_wait_sec": 0.0
                }
            else:
                hist = self.vehicle_history[vid]
                dt = max(0.001, current_time - hist["last_time"])
                dist = math.hypot(pos[0] - hist["last_pos"][0], pos[1] - hist["last_pos"][1])
                speed = dist / dt # pixels per second

                # Exponential smoothing on speed
                hist["speed"] = 0.6 * hist["speed"] + 0.4 * speed

                if hist["speed"] < (CONGESTION_CONFIG["STATIONARY_SPEED_THRESHOLD"] * 30.0): # scaled for px/sec
                    hist["stopped_sec"] += dt
                    hist["total_wait_sec"] += dt
                else:
                    hist["stopped_sec"] = max(0.0, hist["stopped_sec"] - (dt * 1.5))

                hist["last_pos"] = pos
                hist["last_time"] = current_time

            # Update vehicle record with computed speed and wait time
            v["speed"] = round(self.vehicle_history[vid]["speed"], 1)
            v["wait_time"] = round(self.vehicle_history[vid]["total_wait_sec"], 1)

        # Cleanup disappeared vehicles
        stale_ids = [vid for vid in self.vehicle_history if vid not in active_ids]
        for vid in stale_ids:
            del self.vehicle_history[vid]

    def evaluate_lane_congestion(self, lane_id: str, vehicles_in_lane: List[Dict[str, Any]], current_time: float) -> Dict[str, Any]:
        """
        Determines if a specific lane is experiencing a gridlock or high congestion.
        """
        stopped_vehicles = 0
        max_stopped_sec = 0.0
        total_pce_waiting = 0.0

        for v in vehicles_in_lane:
            vid = v["track_id"]
            if vid in self.vehicle_history:
                stopped_sec = self.vehicle_history[vid]["stopped_sec"]
                if stopped_sec >= CONGESTION_CONFIG["GRIDLOCK_TIME_SEC"]:
                    stopped_vehicles += 1
                max_stopped_sec = max(max_stopped_sec, stopped_sec)

        # Gridlock condition
        is_gridlocked = (
            stopped_vehicles >= CONGESTION_CONFIG["MIN_CONGESTED_VEHICLES"] or
            max_stopped_sec >= 25.0
        )

        # Severity score from 0.0 (smooth) to 1.0 (complete paralysis)
        severity = min(1.0, (stopped_vehicles / 6.0) * 0.6 + (max_stopped_sec / 30.0) * 0.4)

        status = {
            "lane_id": lane_id,
            "gridlocked": is_gridlocked,
            "severity": round(severity, 2),
            "stopped_vehicles": stopped_vehicles,
            "max_wait_sec": round(max_stopped_sec, 1),
            "alert": False
        }

        # Check if alert should trigger
        if is_gridlocked:
            last_alert = self.last_alert_time.get(lane_id, 0.0)
            if current_time - last_alert >= CONGESTION_CONFIG["GRIDLOCK_ALARM_INTERVAL"]:
                status["alert"] = True
                self.last_alert_time[lane_id] = current_time

        self.lane_status[lane_id] = status
        return status
