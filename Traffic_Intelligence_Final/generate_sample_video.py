"""
Sample Traffic Video Generator
Procedurally generates a realistic 1280x720 video of a 4-way intersection
with moving cars, buses, motorcycles, trucks, and an ambulance.
Saves to sample_traffic.mp4 so the system is immediately testable without any external video.
"""
import random
import cv2
import numpy as np
from config import BASE_DIR, SAMPLE_VIDEO_PATH

WIDTH, HEIGHT = 1280, 720
FPS = 25
DURATION_SEC = 24  # 600 frames total
TOTAL_FRAMES = FPS * DURATION_SEC

# Visual constants
ROAD_COLOR = (42, 44, 48)            # Dark asphalt BGR
GRASS_COLOR = (35, 75, 45)           # Dark green lawn
MARKING_COLOR = (220, 220, 220)      # White line
CENTER_LINE_COLOR = (20, 210, 255)   # Yellow double line
SIDEWALK_COLOR = (90, 95, 100)       # Concrete curb

def draw_static_intersection() -> np.ndarray:
    """Draws background 4-way intersection geometry."""
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    canvas[:] = GRASS_COLOR

    # Vertical Road (North - South)
    cv2.rectangle(canvas, (510, 0), (770, HEIGHT), SIDEWALK_COLOR, -1)
    cv2.rectangle(canvas, (530, 0), (750, HEIGHT), ROAD_COLOR, -1)

    # Horizontal Road (West - East)
    cv2.rectangle(canvas, (0, 220), (WIDTH, 500), SIDEWALK_COLOR, -1)
    cv2.rectangle(canvas, (0, 240), (WIDTH, 480), ROAD_COLOR, -1)

    # Intersection Center Box
    cv2.rectangle(canvas, (530, 240), (750, 480), ROAD_COLOR, -1)

    # Yellow double lines
    # North center line
    cv2.line(canvas, (638, 0), (638, 240), CENTER_LINE_COLOR, 2)
    cv2.line(canvas, (642, 0), (642, 240), CENTER_LINE_COLOR, 2)
    # South center line
    cv2.line(canvas, (638, 480), (638, HEIGHT), CENTER_LINE_COLOR, 2)
    cv2.line(canvas, (642, 480), (642, HEIGHT), CENTER_LINE_COLOR, 2)
    # West center line
    cv2.line(canvas, (0, 358), (530, 358), CENTER_LINE_COLOR, 2)
    cv2.line(canvas, (0, 362), (530, 362), CENTER_LINE_COLOR, 2)
    # East center line
    cv2.line(canvas, (750, 358), (WIDTH, 358), CENTER_LINE_COLOR, 2)
    cv2.line(canvas, (750, 362), (WIDTH, 362), CENTER_LINE_COLOR, 2)

    # Stop Lines (Thick White Lines)
    # North stop line
    cv2.line(canvas, (530, 255), (640, 255), MARKING_COLOR, 5)
    # South stop line
    cv2.line(canvas, (640, 465), (750, 465), MARKING_COLOR, 5)
    # West stop line
    cv2.line(canvas, (520, 360), (520, 480), MARKING_COLOR, 5)
    # East stop line
    cv2.line(canvas, (760, 240), (760, 360), MARKING_COLOR, 5)

    # Zebra Pedestrian Crossings
    for y in range(242, 254, 3):
        cv2.line(canvas, (530, y), (750, y), (180, 180, 180), 2)
    for y in range(468, 478, 3):
        cv2.line(canvas, (530, y), (750, y), (180, 180, 180), 2)
    for x in range(515, 528, 3):
        cv2.line(canvas, (x, 240), (x, 480), (180, 180, 180), 2)
    for x in range(752, 765, 3):
        cv2.line(canvas, (x, 240), (x, 480), (180, 180, 180), 2)

    return canvas


class SimVehicle:
    """Vehicle state for synthetic video rendering."""
    def __init__(self, v_type: str, approach: str, start_pos: float, speed: float, color: tuple):
        self.v_type = v_type
        self.approach = approach          # 'north', 'south', 'east', 'west'
        self.pos = start_pos              # coordinate along primary motion axis
        self.speed = speed
        self.color = color
        
        # Dimensions (length, width)
        if v_type == "car":
            self.dims = (65, 36)
        elif v_type == "motorcycle":
            self.dims = (35, 18)
        elif v_type == "bus":
            self.dims = (110, 44)
        elif v_type == "truck":
            self.dims = (95, 42)
        elif v_type == "ambulance":
            self.dims = (80, 38)
        else:
            self.dims = (60, 35)

    def update(self, signal_state: str, lead_vehicle_pos: float):
        """Moves vehicle according to signal and lead vehicle distance."""
        # Stop line positions
        stop_targets = {
            "north": 230,
            "south": 490,
            "west": 500,
            "east": 780
        }
        target = stop_targets[self.approach]
        effective_stop = target

        if self.approach in ("north", "west"):
            # Moving in positive direction (increasing coordinate)
            if lead_vehicle_pos is not None:
                effective_stop = min(target, lead_vehicle_pos - self.dims[0] - 12)
            
            # If red/yellow and near stop line, brake
            if signal_state in ("RED", "YELLOW") and self.pos < effective_stop:
                dist = effective_stop - self.pos
                if dist < 120:
                    current_spd = max(0.0, self.speed * (dist / 120.0))
                else:
                    current_spd = self.speed
            elif lead_vehicle_pos is not None and (lead_vehicle_pos - self.pos) < (self.dims[0] + 15):
                current_spd = 0.0
            else:
                current_spd = self.speed

            self.pos += current_spd

        else:
            # Moving in negative direction (decreasing coordinate: south moves up, east moves left)
            if lead_vehicle_pos is not None:
                effective_stop = max(target, lead_vehicle_pos + self.dims[0] + 12)

            if signal_state in ("RED", "YELLOW") and self.pos > effective_stop:
                dist = self.pos - effective_stop
                if dist < 120:
                    current_spd = max(0.0, self.speed * (dist / 120.0))
                else:
                    current_spd = self.speed
            elif lead_vehicle_pos is not None and (self.pos - lead_vehicle_pos) < (self.dims[0] + 15):
                current_spd = 0.0
            else:
                current_spd = self.speed

            self.pos -= current_spd


def draw_vehicle(canvas: np.ndarray, v: SimVehicle, frame_idx: int):
    """Renders vehicle with realistic windshields, wheels, and emergency flashing light."""
    L, W = v.dims

    if v.approach == "north":
        cx = 585
        cy = int(v.pos)
        x1, y1 = cx - W // 2, cy - L // 2
        x2, y2 = cx + W // 2, cy + L // 2
    elif v.approach == "south":
        cx = 695
        cy = int(v.pos)
        x1, y1 = cx - W // 2, cy - L // 2
        x2, y2 = cx + W // 2, cy + L // 2
    elif v.approach == "west":
        cy = 420
        cx = int(v.pos)
        x1, y1 = cx - L // 2, cy - W // 2
        x2, y2 = cx + L // 2, cy + W // 2
    else: # east
        cy = 300
        cx = int(v.pos)
        x1, y1 = cx - L // 2, cy - W // 2
        x2, y2 = cx + L // 2, cy + W // 2

    # Draw shadow
    cv2.rectangle(canvas, (x1 + 4, y1 + 4), (x2 + 4, y2 + 4), (20, 20, 20), -1)
    # Draw body
    cv2.rectangle(canvas, (x1, y1), (x2, y2), v.color, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 1)

    # Windshield
    if v.approach in ("north", "south"):
        wy = y1 + 10 if v.approach == "north" else y2 - 16
        cv2.rectangle(canvas, (x1 + 4, wy), (x2 - 4, wy + 8), (40, 50, 60), -1)
    else:
        wx = x2 - 16 if v.approach == "west" else x1 + 10
        cv2.rectangle(canvas, (wx, y1 + 4), (wx + 8, y2 - 4), (40, 50, 60), -1)

    # Special rendering for Ambulance: White cross + flashing beacon
    if v.v_type == "ambulance":
        cv2.putText(canvas, "+", (cx - 7, cy + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 240), 2)
        # Flashing roof beacon: alternates red and blue every 6 frames
        beacon_color = (0, 0, 255) if (frame_idx // 6) % 2 == 0 else (255, 120, 0)
        cv2.circle(canvas, (cx, cy), 6, beacon_color, -1)


def generate_sample_traffic_video(output_path: str = str(SAMPLE_VIDEO_PATH)):
    """Generates the full mp4 traffic intersection video."""
    print(f"[Video Generator] Generating high-quality intersection video: {output_path}...")
    base_bg = draw_static_intersection()

    # Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, FPS, (WIDTH, HEIGHT))

    if not out.isOpened():
        print(f"[Video Generator Error] Could not open VideoWriter for {output_path}")
        return False

    # Seed vehicles on all 4 approaches
    vehicles = [
        # North approach (moving down)
        SimVehicle("car", "north", start_pos=50, speed=3.2, color=(220, 100, 30)),
        SimVehicle("motorcycle", "north", start_pos=-60, speed=3.8, color=(40, 210, 240)),
        SimVehicle("ambulance", "north", start_pos=-200, speed=4.5, color=(245, 245, 245)),
        
        # South approach (moving up)
        SimVehicle("bus", "south", start_pos=680, speed=2.6, color=(180, 40, 180)),
        SimVehicle("car", "south", start_pos=820, speed=3.4, color=(60, 180, 70)),
        SimVehicle("car", "south", start_pos=960, speed=3.2, color=(210, 190, 40)),

        # West approach (moving right)
        SimVehicle("truck", "west", start_pos=80, speed=2.8, color=(40, 120, 230)),
        SimVehicle("car", "west", start_pos=-40, speed=3.5, color=(200, 70, 70)),

        # East approach (moving left)
        SimVehicle("car", "east", start_pos=1200, speed=3.3, color=(230, 220, 50)),
        SimVehicle("motorcycle", "east", start_pos=1320, speed=3.9, color=(20, 180, 230)),
        SimVehicle("car", "east", start_pos=1450, speed=3.1, color=(120, 120, 220)),
    ]

    # Pre-program signal phases for the sample video clip
    # 0-8s: North GREEN | 8-11s: North YELLOW | 11-13s: ALL-RED
    # 13-20s: South/West | 20-24s: North Ambulance Priority Clearance
    for frame_idx in range(TOTAL_FRAMES):
        canvas = base_bg.copy()
        time_sec = frame_idx / float(FPS)

        # Signal state determination for sample clip
        if time_sec < 8.0:
            signals = {"north": "GREEN", "south": "RED", "east": "RED", "west": "RED"}
        elif time_sec < 11.0:
            signals = {"north": "YELLOW", "south": "RED", "east": "RED", "west": "RED"}
        elif time_sec < 13.0:
            signals = {"north": "RED", "south": "RED", "east": "RED", "west": "RED"}
        elif time_sec < 19.0:
            signals = {"north": "RED", "south": "RED", "east": "GREEN", "west": "RED"}
        elif time_sec < 21.0:
            signals = {"north": "RED", "south": "RED", "east": "YELLOW", "west": "RED"}
        else:
            # North green wave for ambulance!
            signals = {"north": "GREEN", "south": "RED", "east": "RED", "west": "RED"}

        # Sort vehicles by coordinate to handle lead vehicle following
        vehicles_by_approach = {"north": [], "south": [], "east": [], "west": []}
        for v in vehicles:
            vehicles_by_approach[v.approach].append(v)

        for app, v_list in vehicles_by_approach.items():
            if app in ("north", "west"):
                v_list.sort(key=lambda x: x.pos, reverse=True)
            else:
                v_list.sort(key=lambda x: x.pos)

            for i, v in enumerate(v_list):
                lead_pos = v_list[i - 1].pos if i > 0 else None
                v.update(signals[app], lead_pos)
                draw_vehicle(canvas, v, frame_idx)

        # Timestamp and mode overlay in corner
        cv2.putText(canvas, f"TRAFFIC SIM RECORDER | T={time_sec:.1f}s", (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        out.write(canvas)

    out.release()
    print(f"[Video Generator] Successfully generated {TOTAL_FRAMES} frames ({DURATION_SEC}s) at: {output_path}")
    return True

if __name__ == "__main__":
    generate_sample_traffic_video()
