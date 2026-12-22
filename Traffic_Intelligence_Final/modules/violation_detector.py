"""
Feature C: Traffic Violation Detector
Detects:
1. Red Light Violations (crossing virtual stop line while signal is RED)
2. Wrong-Way Driving (heading vector opposite to lane direction)
Saves evidence snapshots and logs incidents to JSON.
"""
import time
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import cv2
import numpy as np

from config import VIOLATION_CONFIG, SNAPSHOT_DIR
from modules.lane_manager import line_segment_intersection, Lane

class ViolationDetector:
    """
    Monitors vehicles for traffic infractions and logs evidence.
    """
    def __init__(self, log_path: Path = VIOLATION_CONFIG["LOG_FILE"]):
        self.log_path = log_path
        self.flagged_red_light = set() # (track_id, lane_id) to avoid duplicate flags
        self.flagged_wrong_way = set() # track_id
        self.previous_positions: Dict[int, Tuple[float, float]] = {}
        self.violations_log: List[Dict[str, Any]] = []

        # Load existing log if available
        if self.log_path.exists():
            try:
                with open(self.log_path, "r") as f:
                    self.violations_log = json.load(f)
            except Exception:
                self.violations_log = []

    def check_violations(
        self,
        vehicles: List[Dict[str, Any]],
        lanes: Dict[str, Lane],
        signal_state_fn, # Callable[[str], str] -> returns 'RED', 'YELLOW', 'GREEN'
        frame_bgr: Optional[np.ndarray] = None
    ) -> List[Dict[str, Any]]:
        """
        Runs check across all active tracked vehicles.
        Returns list of new violations detected in this frame.
        """
        new_violations = []
        current_time = time.time()
        readable_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(current_time))

        for v in vehicles:
            vid = v["track_id"]
            curr_pos = (v["x"], v["y"])
            prev_pos = self.previous_positions.get(vid, curr_pos)
            self.previous_positions[vid] = curr_pos

            v_speed = v.get("speed", 0.0)
            v_class = v.get("class", "car")

            # Emergency vehicles are exempt from red light violations
            if v.get("is_emergency", False):
                continue

            for lane_id, lane in lanes.items():
                if not lane.contains_point(curr_pos[0], curr_pos[1]):
                    continue

                signal = signal_state_fn(lane_id)

                # -------------------------------------------------------------
                # 1. RED LIGHT RUNNING CHECK
                # -------------------------------------------------------------
                if signal == "RED":
                    p1, p2 = lane.stop_line
                    # Check if trajectory between prev_pos and curr_pos intersects stop line
                    if prev_pos != curr_pos:
                        crossed = line_segment_intersection(prev_pos, curr_pos, p1, p2)
                        flag_key = (vid, lane_id)

                        if crossed and flag_key not in self.flagged_red_light and v_speed >= VIOLATION_CONFIG["RED_LIGHT_SPEED_MIN"]:
                            self.flagged_red_light.add(flag_key)
                            snapshot_file = self._save_snapshot(frame_bgr, v, "red_light", vid)

                            violation = {
                                "violation_type": "RED_LIGHT_RUNNING",
                                "track_id": vid,
                                "class": v_class,
                                "lane_id": lane_id,
                                "speed": round(v_speed, 1),
                                "time": readable_time,
                                "timestamp": current_time,
                                "snapshot": str(snapshot_file) if snapshot_file else None
                            }
                            new_violations.append(violation)
                            self._append_log(violation)

                # -------------------------------------------------------------
                # 2. WRONG-WAY DRIVING CHECK
                # -------------------------------------------------------------
                dx = curr_pos[0] - prev_pos[0]
                dy = curr_pos[1] - prev_pos[1]
                disp = math.hypot(dx, dy)

                if disp > 2.0 and vid not in self.flagged_wrong_way:
                    ux, uy = dx / disp, dy / disp
                    lx, ly = lane.unit_direction
                    # Dot product / cosine similarity
                    dot = ux * lx + uy * ly

                    if dot < VIOLATION_CONFIG["WRONG_WAY_COSINE_MIN"]:
                        self.flagged_wrong_way.add(vid)
                        snapshot_file = self._save_snapshot(frame_bgr, v, "wrong_way", vid)

                        violation = {
                            "violation_type": "WRONG_WAY_DRIVING",
                            "track_id": vid,
                            "class": v_class,
                            "lane_id": lane_id,
                            "speed": round(v_speed, 1),
                            "cosine_similarity": round(dot, 2),
                            "time": readable_time,
                            "timestamp": current_time,
                            "snapshot": str(snapshot_file) if snapshot_file else None
                        }
                        new_violations.append(violation)
                        self._append_log(violation)

        return new_violations

    def _save_snapshot(self, frame_bgr: Optional[np.ndarray], vehicle: Dict[str, Any], v_type: str, vid: int) -> Optional[Path]:
        """Saves annotated evidence image of the violation."""
        if frame_bgr is None or not VIOLATION_CONFIG["SAVE_SNAPSHOTS"]:
            return None

        img = frame_bgr.copy()
        x, y = int(vehicle["x"]), int(vehicle["y"])

        # Draw red bounding circle / marker around offending vehicle
        cv2.circle(img, (x, y), 28, (0, 0, 255), 3)
        cv2.putText(
            img, f"VIOLATION: {v_type.upper()} ID:{vid}",
            (max(10, x - 60), max(20, y - 35)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
        )

        filename = f"{v_type}_id{vid}_{int(time.time())}.jpg"
        target_path = SNAPSHOT_DIR / filename
        cv2.imwrite(str(target_path), img)
        return target_path

    def _append_log(self, record: Dict[str, Any]):
        self.violations_log.append(record)
        try:
            with open(self.log_path, "w") as f:
                json.dump(self.violations_log, f, indent=2)
        except Exception as e:
            print(f"Error saving violation log: {e}")
