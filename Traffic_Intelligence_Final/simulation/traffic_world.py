"""
Traffic World Simulation Engine
Simulates a multi-lane, 2-intersection arterial road network with dynamic traffic lights,
car-following physics, vehicle generators, and OpenCV/Pygame visual rendering.
"""
import math
import random
import time
from typing import Dict, List, Tuple, Optional
import cv2
import numpy as np

from config import EMERGENCY_CLASSES, PCE_WEIGHTS, GREEN_WAVE_CONFIG
from simulation.vehicle import SimVehicle, VEHICLE_COLORS, VEHICLE_DIMENSIONS
from modules.lane_manager import Lane, LaneManager
from modules.signal_controller import TrafficSignalController
from modules.congestion_monitor import CongestionMonitor
from modules.violation_detector import ViolationDetector
from modules.green_wave import GreenWaveCorridor
from modules.audio_siren import SirenDetector, create_synthetic_siren_wav

class TrafficWorld:
    """
    Simulates the physical road network containing 2 linked intersections.
    Renders realistic graphics and passes the frame to Computer Vision pipelines.
    """
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        self.vehicles: List[SimVehicle] = []
        self.lane_manager = LaneManager()

        # Intersection centers
        self.int1_center = (360, 360)
        self.int2_center = (880, 360)
        self.road_width = 80 # 2 lanes total (40px per lane)

        # Build lanes for both intersections
        self._init_road_network()

        # Build Controllers
        self.ctrl_int1 = TrafficSignalController("INT-1", ["int1_north", "int1_south", "int1_west"])
        self.ctrl_int2 = TrafficSignalController("INT-2", ["int2_north", "int2_south", "int2_west"])
        self.controllers = {"INT-1": self.ctrl_int1, "INT-2": self.ctrl_int2}

        # Subsystems
        self.congestion_monitor = CongestionMonitor()
        self.violation_detector = ViolationDetector()
        self.green_wave = GreenWaveCorridor(self.controllers)
        self.siren_detector = SirenDetector()

        # Audio siren sample
        self.siren_wav_path = create_synthetic_siren_wav("ambulance_siren.wav", duration_sec=4.0)

        # Simulation states
        self.sim_time = 0.0
        self.spawn_timer = 0.0
        self.is_paused = False
        self.active_banner = None
        self.banner_timer = 0.0

        # Pre-populate with initial vehicles
        for _ in range(8):
            self.spawn_random_vehicle()

    def _init_road_network(self):
        """Constructs lanes, ROIs, stop-lines, and heading vectors."""
        # ----------------- INTERSECTION 1 LANES -----------------
        # North approach (going South)
        int1_north_roi = [(340, 20), (380, 20), (380, 310), (340, 310)]
        lane_i1_n = Lane("int1_north", "Int1 North Approach", int1_north_roi,
                         stop_line=((340, 310), (380, 310)), direction_vector=(0, 1), intersection_id="INT-1")

        # South approach (going North)
        int1_south_roi = [(340, 410), (380, 410), (380, 700), (340, 700)]
        lane_i1_s = Lane("int1_south", "Int1 South Approach", int1_south_roi,
                         stop_line=((340, 410), (380, 410)), direction_vector=(0, -1), intersection_id="INT-1")

        # West approach (going East)
        int1_west_roi = [(20, 340), (310, 340), (310, 380), (20, 380)]
        lane_i1_w = Lane("int1_west", "Int1 West Approach", int1_west_roi,
                         stop_line=((310, 340), (310, 380)), direction_vector=(1, 0), intersection_id="INT-1")

        # ----------------- INTERSECTION 2 LANES -----------------
        # North approach (going South)
        int2_north_roi = [(860, 20), (900, 20), (900, 310), (860, 310)]
        lane_i2_n = Lane("int2_north", "Int2 North Approach", int2_north_roi,
                         stop_line=((860, 310), (900, 310)), direction_vector=(0, 1), intersection_id="INT-2")

        # South approach (going North)
        int2_south_roi = [(860, 410), (900, 410), (900, 700), (860, 700)]
        lane_i2_s = Lane("int2_south", "Int2 South Approach", int2_south_roi,
                         stop_line=((860, 410), (900, 410)), direction_vector=(0, -1), intersection_id="INT-2")

        # West approach (Arterial connecting from Int 1 -> Int 2)
        int2_west_roi = [(410, 340), (830, 340), (830, 380), (410, 380)]
        lane_i2_w = Lane("int2_west", "Arterial Corridor (Int1->Int2)", int2_west_roi,
                         stop_line=((830, 340), (830, 380)), direction_vector=(1, 0), intersection_id="INT-2")

        for lane in [lane_i1_n, lane_i1_s, lane_i1_w, lane_i2_n, lane_i2_s, lane_i2_w]:
            self.lane_manager.register_lane(lane)

    def spawn_random_vehicle(self, lane_id: Optional[str] = None, v_class: Optional[str] = None):
        """Spawns a regular vehicle at the entrance of a lane."""
        lane_keys = ["int1_north", "int1_south", "int1_west", "int2_north", "int2_south"]
        target_lane = lane_id if lane_id else random.choice(lane_keys)
        lane = self.lane_manager.get_lane(target_lane)
        if not lane:
            return

        if v_class is None:
            v_class = random.choices(["car", "motorcycle", "truck", "bus"], weights=[0.60, 0.20, 0.12, 0.08])[0]

        # Determine start position based on lane
        p1 = lane.roi_polygon[0]
        p2 = lane.roi_polygon[1]
        start_x = (p1[0] + p2[0]) / 2.0
        start_y = (p1[1] + p2[1]) / 2.0

        vehicle = SimVehicle(
            vehicle_class=v_class,
            start_pos=(start_x, start_y),
            heading_vector=lane.unit_direction,
            lane_id=target_lane
        )
        self.vehicles.append(vehicle)

    def trigger_ambulance(self):
        """Feature A & E: Spawns an ambulance on the arterial corridor and triggers siren detection."""
        lane = self.lane_manager.get_lane("int1_west")
        p1, p2 = lane.roi_polygon[0], lane.roi_polygon[1]
        start_pos = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)

        ambulance = SimVehicle(
            vehicle_class="ambulance",
            start_pos=start_pos,
            heading_vector=lane.unit_direction,
            target_speed=85.0,
            lane_id="int1_west"
        )
        self.vehicles.append(ambulance)

        # Trigger Siren Audio detection
        is_siren, conf, freq = self.siren_detector.analyze_wav_file(self.siren_wav_path)
        self.ctrl_int1.set_audio_alert(True, duration=8.0)
        self.ctrl_int1.trigger_emergency_preemption("int1_west")

        # Trigger Multi-Intersection Green Wave coordination (Feature E)
        self.green_wave.dispatch_emergency_green_wave(
            source_intersection_id="INT-1",
            target_intersection_id="INT-2",
            target_lane_id="int2_west",
            emergency_vehicle_id=ambulance.vehicle_id,
            current_speed=85.0
        )

        self._show_banner("AMBULANCE + SIREN DETECTED! INITIATING GREEN WAVE CORRIDOR", 4.0)

    def trigger_red_light_violator(self):
        """Feature C: Spawns a reckless driver that runs the red light."""
        lane = self.lane_manager.get_lane("int1_north")
        start_x = (lane.roi_polygon[0][0] + lane.roi_polygon[1][0]) / 2.0
        start_y = 220 # Near the stopline

        violator = SimVehicle(
            vehicle_class="car",
            start_pos=(start_x, start_y),
            heading_vector=lane.unit_direction,
            target_speed=70.0,
            is_violator=True,
            lane_id="int1_north"
        )
        self.vehicles.append(violator)
        self._show_banner("SPAWNED RECKLESS DRIVER (RED LIGHT VIOLATOR)", 3.0)

    def trigger_wrong_way_driver(self):
        """Feature C: Spawns a vehicle driving opposite to lane heading."""
        lane = self.lane_manager.get_lane("int2_west")
        start_x, start_y = 750, 360 # Mid-corridor driving backwards

        wrong_way_car = SimVehicle(
            vehicle_class="car",
            start_pos=(start_x, start_y),
            heading_vector=lane.unit_direction,
            target_speed=55.0,
            is_wrong_way=True,
            lane_id="int2_west"
        )
        self.vehicles.append(wrong_way_car)
        self._show_banner("SPAWNED VEHICLE DRIVING WRONG-WAY ON ARTERIAL", 3.0)

    def trigger_gridlock_induction(self):
        """Feature B: Stops the leading vehicle in Int1 South approach to induce gridlock."""
        south_vehicles = [v for v in self.vehicles if v.lane_id == "int1_south"]
        if south_vehicles:
            south_vehicles[0].target_speed = 0.0
            south_vehicles[0].current_speed = 0.0
            self._show_banner("INDUCED TRAFFIC BLOCKAGE ON INT-1 SOUTH (TESTING GRIDLOCK ALERT)", 3.5)
        else:
            self.spawn_random_vehicle(lane_id="int1_south")
            self._show_banner("SPAWNED TEST VEHICLE IN INT-1 SOUTH FOR GRIDLOCK TEST", 2.0)

    def _show_banner(self, text: str, duration: float):
        self.active_banner = text
        self.banner_timer = duration

    def update(self, dt: float, current_frame_bgr: Optional[np.ndarray] = None):
        """Main simulation physics and logic update step."""
        if self.is_paused:
            return

        self.sim_time += dt
        self.spawn_timer += dt

        # Spawn ambient vehicles periodically
        if self.spawn_timer >= 3.2:
            self.spawn_timer = 0.0
            if len(self.vehicles) < 22:
                self.spawn_random_vehicle()

        if self.banner_timer > 0:
            self.banner_timer = max(0.0, self.banner_timer - dt)
            if self.banner_timer == 0.0:
                self.active_banner = None

        # Build vehicle dicts for detectors
        v_dicts = []
        for v in self.vehicles:
            v_dicts.append({
                "track_id": v.vehicle_id,
                "class": v.vehicle_class,
                "x": v.x,
                "y": v.y,
                "is_emergency": v.is_emergency
            })

        # Update vehicle dynamics & speeds (Feature B)
        self.congestion_monitor.update_vehicle_dynamics(v_dicts, self.sim_time)

        # Assign vehicles to lanes & compute PCE
        self.lane_manager.assign_vehicles_to_lanes(v_dicts)

        # Map lane PCE & wait times for signal controllers
        pce_map = {lid: lane.pce_score for lid, lane in self.lane_manager.lanes.items()}
        wait_map = {lid: lane.avg_wait_time for lid, lane in self.lane_manager.lanes.items()}

        # Update Signal Controllers (Adaptive Dynamic Timing)
        self.ctrl_int1.update(dt, pce_map, wait_map)
        self.ctrl_int2.update(dt, pce_map, wait_map)

        # Update Green Wave Coordinator (Feature E)
        self.green_wave.update(self.sim_time)

        # Update physical vehicles
        remaining_vehicles = []
        for i, v in enumerate(self.vehicles):
            lane = self.lane_manager.get_lane(v.lane_id)
            stop_line = lane.stop_line if lane else None
            
            # Signal state lookup
            signal = "GREEN"
            if lane:
                ctrl = self.controllers.get(lane.intersection_id)
                if ctrl:
                    signal = ctrl.get_signal_for_lane(v.lane_id)

            # Find vehicle ahead in the same lane
            ahead = None
            min_dist = float("inf")
            for other in self.vehicles:
                if other.vehicle_id != v.vehicle_id and other.lane_id == v.lane_id:
                    # Check if other is ahead along heading vector
                    dx = other.x - v.x
                    dy = other.y - v.y
                    dot = dx * v.dx + dy * v.dy
                    if dot > 0 and dot < min_dist:
                        min_dist = dot
                        ahead = other

            v.update(dt, stop_line, signal, ahead)

            # Check if vehicle has exited the canvas
            if -80 < v.x < self.width + 80 and -80 < v.y < self.height + 80:
                remaining_vehicles.append(v)
            else:
                # If ambulance exited, clear preemption
                if v.is_emergency:
                    self.ctrl_int1.clear_emergency_preemption()
                    self.ctrl_int2.clear_emergency_preemption()

        self.vehicles = remaining_vehicles

        # Check Traffic Violations (Feature C)
        def get_signal_state(lid: str) -> str:
            lane = self.lane_manager.get_lane(lid)
            if not lane:
                return "GREEN"
            ctrl = self.controllers.get(lane.intersection_id)
            return ctrl.get_signal_for_lane(lid) if ctrl else "GREEN"

        self.violation_detector.check_violations(
            vehicles=v_dicts,
            lanes=self.lane_manager.lanes,
            signal_state_fn=get_signal_state,
            frame_bgr=current_frame_bgr
        )

        # Evaluate Congestion / Gridlock on all lanes (Feature B)
        for lid, lane in self.lane_manager.lanes.items():
            vehicles_in_lane = list(lane.vehicles_present.values())
            res = self.congestion_monitor.evaluate_lane_congestion(lid, vehicles_in_lane, self.sim_time)
            if res.get("alert"):
                self._show_banner(f"WARNING: GRIDLOCK DETECTED ON {lane.name.upper()}!", 3.0)

    def render_canvas(self) -> np.ndarray:
        """
        Renders the entire 2-intersection traffic world onto an OpenCV BGR canvas.
        """
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        canvas[:] = (35, 40, 42) # Dark asphalt background

        # ----------------- DRAW ROADS -----------------
        # Horizontal arterial road
        cv2.rectangle(canvas, (0, 320), (self.width, 400), (50, 55, 58), -1)
        # Vertical roads for Intersection 1 & Intersection 2
        cv2.rectangle(canvas, (320, 0), (400, self.height), (50, 55, 58), -1)
        cv2.rectangle(canvas, (840, 0), (920, self.height), (50, 55, 58), -1)

        # Intersection junction squares
        cv2.rectangle(canvas, (320, 320), (400, 400), (60, 65, 68), -1)
        cv2.rectangle(canvas, (840, 320), (920, 400), (60, 65, 68), -1)

        # Road edges (curbs)
        cv2.line(canvas, (0, 320), (self.width, 320), (140, 150, 155), 2)
        cv2.line(canvas, (0, 400), (self.width, 400), (140, 150, 155), 2)
        cv2.line(canvas, (320, 0), (320, self.height), (140, 150, 155), 2)
        cv2.line(canvas, (400, 0), (400, self.height), (140, 150, 155), 2)
        cv2.line(canvas, (840, 0), (840, self.height), (140, 150, 155), 2)
        cv2.line(canvas, (920, 0), (920, self.height), (140, 150, 155), 2)

        # Dashed lane markings
        for x in range(0, self.width, 35):
            if not (310 < x < 410) and not (830 < x < 930):
                cv2.line(canvas, (x, 360), (x + 18, 360), (220, 220, 220), 1)
        for y in range(0, self.height, 35):
            if not (310 < y < 410):
                cv2.line(canvas, (360, y), (360, y + 18), (220, 220, 220), 1)
                cv2.line(canvas, (880, y), (880, y + 18), (220, 220, 220), 1)

        # ----------------- DRAW STOP LINES & TRAFFIC LIGHTS -----------------
        for lid, lane in self.lane_manager.lanes.items():
            ctrl = self.controllers.get(lane.intersection_id)
            sig_state = ctrl.get_signal_for_lane(lid) if ctrl else "GREEN"

            color_map = {
                "RED": (30, 30, 240),
                "YELLOW": (30, 215, 240),
                "GREEN": (40, 230, 40)
            }
            line_color = color_map.get(sig_state, (200, 200, 200))

            # Stop line bar
            p1 = (int(lane.stop_line[0][0]), int(lane.stop_line[0][1]))
            p2 = (int(lane.stop_line[1][0]), int(lane.stop_line[1][1]))
            cv2.line(canvas, p1, p2, line_color, 4)

            # Signal lamp circle near stop line
            lamp_pos = (int((p1[0] + p2[0]) / 2 + lane.unit_direction[1] * 24),
                        int((p1[1] + p2[1]) / 2 - lane.unit_direction[0] * 24))
            cv2.circle(canvas, lamp_pos, 8, (15, 15, 15), -1)
            cv2.circle(canvas, lamp_pos, 6, line_color, -1)

        # ----------------- DRAW VEHICLES -----------------
        for v in self.vehicles:
            x, y = int(v.x), int(v.y)
            w, l = v.width, v.length
            color = VEHICLE_COLORS.get(v.vehicle_class, (200, 200, 200))

            # Draw vehicle body (oriented rectangle)
            heading_angle = math.degrees(math.atan2(v.dy, v.dx))
            rect = ((x, y), (l, w), heading_angle)
            box = cv2.boxPoints(rect)
            box = np.int32(box)
            cv2.drawContours(canvas, [box], 0, color, -1)
            cv2.drawContours(canvas, [box], 0, (10, 10, 10), 1)

            # Flashing lights for ambulance / fire engine
            if v.is_emergency and v.flash_state:
                cv2.circle(canvas, (x, y), 9, (255, 50, 50), -1)
                cv2.circle(canvas, (x, y), 6, (50, 150, 255), -1)

            # Vehicle label (ID + class)
            lbl = f"{v.vehicle_id} {v.vehicle_class[:3].upper()}"
            cv2.putText(canvas, lbl, (x - 16, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (230, 230, 230), 1)

        # ----------------- DRAW HEADS-UP DISPLAY (HUD) -----------------
        self._render_hud(canvas)

        return canvas

    def _render_hud(self, canvas: np.ndarray):
        """Draws telemetry panels, countdown timers, PCE counts, and green wave status."""
        overlay = canvas.copy()

        # Top Banner for active events
        if self.active_banner:
            cv2.rectangle(overlay, (240, 12), (1040, 52), (10, 20, 180), -1)
            cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
            cv2.putText(canvas, self.active_banner, (255, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        # Top-Left: Intersection 1 Info Card
        cv2.rectangle(canvas, (15, 15), (280, 180), (20, 25, 28), -1)
        cv2.rectangle(canvas, (15, 15), (280, 180), (70, 80, 85), 1)
        cv2.putText(canvas, "INTERSECTION-1 (WEST HUB)", (25, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 215, 255), 2)
        
        c1 = self.ctrl_int1
        c1_lane = self.lane_manager.get_lane(c1.active_lane_id)
        lane_name = c1_lane.name if c1_lane else c1.active_lane_id
        cv2.putText(canvas, f"Active Phase: {lane_name[:17]}", (25, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1)
        cv2.putText(canvas, f"Signal State: {c1.state}", (25, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (100, 255, 100) if c1.state == "GREEN" else (100, 200, 255), 1)
        
        rem_sec = max(0.0, c1.allocated_duration - c1.time_in_state)
        cv2.putText(canvas, f"Timer Remaining: {rem_sec:.1f}s / {c1.allocated_duration:.1f}s", (25, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1)
        
        pce1 = self.lane_manager.lanes["int1_west"].pce_score
        cv2.putText(canvas, f"West Queue PCE: {pce1:.1f} (Count: {self.lane_manager.lanes['int1_west'].total_count})", (25, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 220, 180), 1)
        
        if c1.preemption_active:
            cv2.putText(canvas, ">>> PRIORITY PREEMPTION ACTIVE <<<", (25, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 255), 2)
        elif c1.audio_high_alert:
            cv2.putText(canvas, "! AUDIO SIREN HIGH ALERT !", (25, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 165, 255), 2)

        # Top-Right: Intersection 2 Info Card
        cv2.rectangle(canvas, (1000, 15), (1265, 180), (20, 25, 28), -1)
        cv2.rectangle(canvas, (1000, 15), (1265, 180), (70, 80, 85), 1)
        cv2.putText(canvas, "INTERSECTION-2 (EAST CIVIC)", (1010, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 215, 255), 2)
        
        c2 = self.ctrl_int2
        c2_lane = self.lane_manager.get_lane(c2.active_lane_id)
        lane2_name = c2_lane.name if c2_lane else c2.active_lane_id
        cv2.putText(canvas, f"Active Phase: {lane2_name[:17]}", (1010, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1)
        cv2.putText(canvas, f"Signal State: {c2.state}", (1010, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (100, 255, 100) if c2.state == "GREEN" else (100, 200, 255), 1)
        
        rem2_sec = max(0.0, c2.allocated_duration - c2.time_in_state)
        cv2.putText(canvas, f"Timer Remaining: {rem2_sec:.1f}s / {c2.allocated_duration:.1f}s", (1010, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 240, 240), 1)
        
        pce2 = self.lane_manager.lanes["int2_west"].pce_score
        cv2.putText(canvas, f"Arterial PCE: {pce2:.1f} (Count: {self.lane_manager.lanes['int2_west'].total_count})", (1010, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 220, 180), 1)
        
        # Bottom-Left: Feature Hotkeys Menu
        cv2.rectangle(canvas, (15, 570), (410, 705), (18, 22, 25), -1)
        cv2.rectangle(canvas, (15, 570), (410, 705), (60, 70, 75), 1)
        cv2.putText(canvas, "INTERACTIVE SYSTEM CONTROLS", (25, 592), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 180), 2)
        cv2.putText(canvas, "[A] Spawn Ambulance + Siren + Green Wave (Feat A & E)", (25, 614), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1)
        cv2.putText(canvas, "[V] Spawn Red-Light Violator (Feat C Snapshot Log)", (25, 632), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1)
        cv2.putText(canvas, "[W] Spawn Wrong-Way Driver (Feat C Direction Check)", (25, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1)
        cv2.putText(canvas, "[C] Induce Lane Gridlock (Feat B Idle Monitor)", (25, 668), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1)
        cv2.putText(canvas, "[SPACE] Pause/Resume  |  [Q/ESC] Exit System", (25, 688), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 180, 180), 1)

        # Bottom-Right: Violations & Green Wave Telemetry Feed
        cv2.rectangle(canvas, (860, 570), (1265, 705), (18, 22, 25), -1)
        cv2.rectangle(canvas, (860, 570), (1265, 705), (60, 70, 75), 1)
        cv2.putText(canvas, "LIVE VIOLATIONS & MISSIONS FEED", (870, 592), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 60), 2)
        
        recent_viols = self.violation_detector.violations_log[-2:]
        y_pos = 615
        if not recent_viols:
            cv2.putText(canvas, "No violations logged yet.", (870, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 140, 140), 1)
        else:
            for viol in recent_viols:
                v_str = f"VIOLATION: {viol['violation_type']} (ID:{viol['track_id']})"
                cv2.putText(canvas, v_str, (870, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (50, 80, 255), 1)
                y_pos += 20

        # Active Green Wave missions
        active_waves = self.green_wave.get_active_missions()
        if active_waves:
            w = active_waves[0]
            wave_str = f"GREEN WAVE: {w['mission_id']} | Status: {w['status']} (ETA: {w['eta_sec']}s)"
            cv2.putText(canvas, wave_str, (870, 675), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 180), 1)
        else:
            cv2.putText(canvas, "Green Wave Corridor: IDLE / STANDBY", (870, 675), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 150, 120), 1)
