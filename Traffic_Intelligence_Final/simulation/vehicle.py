"""
Simulation Vehicle Entity
Defines vehicle types (car, bike, truck, ambulance, fire engine) with
physics, driver behaviors (stopping at red lights, queueing, running red lights, wrong-way driving).
"""
import math
import random
from typing import Tuple, Optional

# Dimensions (width, length) in simulation pixels
VEHICLE_DIMENSIONS = {
    "motorcycle": (10, 18),
    "car": (16, 32),
    "truck": (20, 50),
    "bus": (22, 58),
    "ambulance": (18, 38),
    "fire_engine": (22, 54)
}

# Color palettes (BGR for OpenCV / RGB for Pygame)
VEHICLE_COLORS = {
    "motorcycle": (230, 160, 50), # Orange/cyan
    "car": (80, 180, 240),       # Yellow-amber
    "truck": (160, 120, 90),     # Brownish-blue
    "bus": (100, 220, 100),      # Green
    "ambulance": (245, 245, 255),# Bright White with red stripes
    "fire_engine": (40, 40, 230) # Bright Red
}

class SimVehicle:
    """
    Simulated Vehicle on the road network.
    """
    _id_counter = 100

    def __init__(
        self,
        vehicle_class: str,
        start_pos: Tuple[float, float],
        heading_vector: Tuple[float, float],
        target_speed: float = 65.0, # pixels per second
        is_violator: bool = False,
        is_wrong_way: bool = False,
        lane_id: str = "lane_1"
    ):
        SimVehicle._id_counter += 1
        self.vehicle_id = SimVehicle._id_counter
        self.vehicle_class = vehicle_class
        self.x, self.y = float(start_pos[0]), float(start_pos[1])
        self.lane_id = lane_id

        # Normalize heading vector
        mag = math.hypot(heading_vector[0], heading_vector[1])
        if mag > 0:
            self.dx, self.dy = heading_vector[0] / mag, heading_vector[1] / mag
        else:
            self.dx, self.dy = (0.0, 1.0)

        self.is_wrong_way = is_wrong_way
        if self.is_wrong_way:
            # Invert direction
            self.dx, self.dy = -self.dx, -self.dy

        self.width, self.length = VEHICLE_DIMENSIONS.get(vehicle_class, (16, 32))
        self.target_speed = target_speed
        self.current_speed = target_speed * 0.8
        self.acceleration = 45.0 # px/s^2
        self.braking = 95.0     # px/s^2

        self.is_emergency = vehicle_class in ("ambulance", "fire_engine")
        self.is_violator = is_violator # Will run red lights!
        self.has_cleared_stopline = False

        # Visual flashing state for emergency vehicles
        self.flash_timer = 0.0
        self.flash_state = False

    def get_bbox(self) -> Tuple[float, float, float, float]:
        """Returns (x1, y1, x2, y2) bounding box."""
        half_w = self.width / 2.0
        half_l = self.length / 2.0
        return (self.x - half_w, self.y - half_l, self.x + half_w, self.y + half_l)

    def update(
        self,
        dt: float,
        stop_line: Optional[Tuple[Tuple[float, float], Tuple[float, float]]],
        signal_state: str, # "GREEN", "YELLOW", "RED"
        vehicle_ahead: Optional["SimVehicle"] = None
    ):
        """
        Update vehicle physics with realistic car-following and traffic signal response.
        """
        if self.is_emergency:
            self.flash_timer += dt
            if self.flash_timer >= 0.15:
                self.flash_timer = 0.0
                self.flash_state = not self.flash_state

        desired_speed = self.target_speed
        if self.is_emergency:
            desired_speed *= 1.35 # Emergency vehicles drive faster

        # -------------------------------------------------------------
        # 1. Traffic Signal & Stop Line Behavior
        # -------------------------------------------------------------
        must_stop_for_signal = False
        if stop_line and not self.has_cleared_stopline and not self.is_emergency:
            # Check distance to stop line along movement vector
            p1, p2 = stop_line
            stop_center_x = (p1[0] + p2[0]) / 2.0
            stop_center_y = (p1[1] + p2[1]) / 2.0

            # Vector to stop line
            to_stop_x = stop_center_x - self.x
            to_stop_y = stop_center_y - self.y
            dist_to_stop = to_stop_x * self.dx + to_stop_y * self.dy

            # If approaching stopline from upstream
            if dist_to_stop > -5.0:
                if dist_to_stop < 5.0:
                    self.has_cleared_stopline = True
                else:
                    if signal_state == "RED":
                        if not self.is_violator:
                            must_stop_for_signal = True
                            if dist_to_stop < 40.0:
                                desired_speed = min(desired_speed, max(0.0, (dist_to_stop - 8.0) * 2.5))
                    elif signal_state == "YELLOW":
                        if dist_to_stop > 60.0 and not self.is_violator:
                            must_stop_for_signal = True
                            desired_speed = min(desired_speed, max(0.0, (dist_to_stop - 10.0) * 2.0))

        # -------------------------------------------------------------
        # 2. Car-Following Behavior (Don't crash into car ahead)
        # -------------------------------------------------------------
        if vehicle_ahead:
            dist_to_ahead = math.hypot(vehicle_ahead.x - self.x, vehicle_ahead.y - self.y)
            min_gap = (self.length + vehicle_ahead.length) / 2.0 + 8.0
            safe_distance = min_gap + (self.current_speed * 0.45)

            if dist_to_ahead < safe_distance:
                # Slow down or match ahead vehicle's speed
                desired_speed = min(desired_speed, vehicle_ahead.current_speed * 0.9)
                if dist_to_ahead < min_gap:
                    desired_speed = 0.0

        if must_stop_for_signal and desired_speed == 0.0:
            self.current_speed = max(0.0, self.current_speed - self.braking * dt)
        elif self.current_speed < desired_speed:
            self.current_speed = min(desired_speed, self.current_speed + self.acceleration * dt)
        elif self.current_speed > desired_speed:
            self.current_speed = max(desired_speed, self.current_speed - self.braking * dt)

        # Update position
        self.x += self.dx * self.current_speed * dt
        self.y += self.dy * self.current_speed * dt
