"""
Video Processor & Pipeline Coordinator Module
Runs the real-time computer vision detection, tracking, counting, congestion classification,
emergency priority coordination, and adaptive signal timing in a thread-safe background worker.
Supports: Sample video, uploaded video, live webcam, and interactive synthetic simulation.
"""
import time
import threading
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import cv2
import numpy as np

from config import (
    VIDEO_CONFIG, SAMPLE_VIDEO_PATH, UPLOADS_DIR
)
from detector import DetectorPipeline
from lane_counter import IntersectionLaneManager
from congestion import CongestionMonitor
from signal_controller import TrafficSignalController
from emergency_detector import EmergencyDetector
from analytics import TrafficAnalytics
from database import log_traffic_state
from generate_sample_video import draw_static_intersection, SimVehicle, draw_vehicle

class VideoProcessor:
    """
    Coordinates end-to-end Computer Vision pipeline and signal management.
    Runs asynchronously in a background daemon thread so Flask requests are non-blocking.
    """
    def __init__(self):
        self.lock = threading.Lock()
        self.is_running = False
        self.is_paused = False
        self.source_type = "sample"          # 'sample', 'synthetic', 'upload', 'webcam'
        self.current_video_file: Optional[Path] = SAMPLE_VIDEO_PATH

        # Core Subsystems
        self.detector = DetectorPipeline()
        self.lane_manager = IntersectionLaneManager()
        self.congestion_monitor = CongestionMonitor()
        self.signal_controller = TrafficSignalController(mode="adaptive")
        self.emergency_detector = EmergencyDetector()
        self.analytics = TrafficAnalytics()

        # Visual overlay toggles
        self.show_polygons = True
        self.show_stop_lines = True

        # Frame buffers
        self.latest_frame_bgr: Optional[np.ndarray] = None
        self.latest_jpeg_bytes: Optional[bytes] = None
        self.frame_index = 0
        self.fps = VIDEO_CONFIG["DEFAULT_FPS"]

        # Synthetic simulation entities (for live procedural mode)
        self.sim_vehicles: list = []
        self._init_synthetic_vehicles()

        # Thread handle
        self.thread: Optional[threading.Thread] = None

    def _init_synthetic_vehicles(self):
        """Initializes simulated vehicles for continuous synthetic mode."""
        self.sim_vehicles = [
            SimVehicle("car", "north", start_pos=60, speed=3.2, color=(220, 100, 30)),
            SimVehicle("motorcycle", "north", start_pos=-60, speed=3.8, color=(40, 210, 240)),
            SimVehicle("bus", "south", start_pos=680, speed=2.6, color=(180, 40, 180)),
            SimVehicle("car", "south", start_pos=830, speed=3.4, color=(60, 180, 70)),
            SimVehicle("truck", "west", start_pos=100, speed=2.8, color=(40, 120, 230)),
            SimVehicle("car", "west", start_pos=-40, speed=3.5, color=(200, 70, 70)),
            SimVehicle("car", "east", start_pos=1180, speed=3.3, color=(230, 220, 50)),
            SimVehicle("motorcycle", "east", start_pos=1300, speed=3.9, color=(20, 180, 230)),
        ]

    def start(self):
        """Starts background processing thread."""
        with self.lock:
            if self.is_running:
                self.is_paused = False
                return
            self.is_running = True
            self.is_paused = False
            self.thread = threading.Thread(target=self._worker_loop, daemon=True)
            self.thread.start()
            print("[VideoProcessor] Background video processor started.")

    def pause(self):
        """Toggles pause status."""
        with self.lock:
            self.is_paused = not self.is_paused

    def stop(self):
        """Stops background video processor."""
        with self.lock:
            self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        print("[VideoProcessor] Video processor stopped.")

    def set_source(self, source_type: str, file_path: Optional[str] = None):
        """Switches video input source."""
        with self.lock:
            self.source_type = source_type
            if source_type == "upload" and file_path:
                self.current_video_file = Path(file_path)
            elif source_type == "sample":
                self.current_video_file = SAMPLE_VIDEO_PATH
            elif source_type == "synthetic":
                self._init_synthetic_vehicles()
            self.detector.reset()
            self.lane_manager.reset_counts()
            print(f"[VideoProcessor] Video source switched to: {source_type}")

    def spawn_synthetic_vehicle(self, v_type: str = "car", approach: str = "north"):
        """Adds a vehicle into the synthetic simulator."""
        colors = {
            "car": (220, 100, 30), "motorcycle": (40, 210, 240),
            "bus": (180, 40, 180), "truck": (40, 120, 230), "ambulance": (245, 245, 245)
        }
        start_p = -80 if approach in ("north", "west") else 1350
        v = SimVehicle(v_type, approach, start_pos=start_p, speed=3.4, color=colors.get(v_type, (200, 200, 200)))
        with self.lock:
            self.sim_vehicles.append(v)

    def trigger_emergency(self, approach: str = "north", vehicle_type: str = "ambulance"):
        """Requests emergency vehicle injection and priority preemption."""
        alert = self.emergency_detector.trigger_manual_simulation(approach, vehicle_type)
        self.signal_controller.request_emergency_priority(approach)
        if self.source_type == "synthetic":
            self.spawn_synthetic_vehicle(vehicle_type, approach)
        return alert

    def _worker_loop(self):
        """Main background frame processing loop."""
        cap = None
        current_opened_source = None
        base_bg = draw_static_intersection()

        while self.is_running:
            if self.is_paused:
                time.sleep(0.05)
                continue

            frame_start = time.time()
            frame = None

            # -------------------------------------------------------------
            # Step 1: Acquire Video Frame from Selected Source
            # -------------------------------------------------------------
            if self.source_type in ("sample", "upload"):
                target_file = str(self.current_video_file)
                if cap is None or current_opened_source != target_file:
                    if cap:
                        cap.release()
                    cap = cv2.VideoCapture(target_file)
                    current_opened_source = target_file

                if cap.isOpened():
                    ret, raw = cap.read()
                    if not ret:
                        # Video ended: loop back to beginning
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, raw = cap.read()
                    if ret and raw is not None:
                        frame = cv2.resize(raw, (VIDEO_CONFIG["FRAME_WIDTH"], VIDEO_CONFIG["FRAME_HEIGHT"]))
                else:
                    # Video file error fallback
                    frame = None

            elif self.source_type == "webcam":
                if cap is None or current_opened_source != "webcam":
                    if cap:
                        cap.release()
                    cap = cv2.VideoCapture(0)
                    current_opened_source = "webcam"

                if cap.isOpened():
                    ret, raw = cap.read()
                    if ret and raw is not None:
                        frame = cv2.resize(raw, (VIDEO_CONFIG["FRAME_WIDTH"], VIDEO_CONFIG["FRAME_HEIGHT"]))

            # Fallback or Synthetic Simulation Mode
            if frame is None or self.source_type == "synthetic":
                frame = self._render_synthetic_frame(base_bg)

            # -------------------------------------------------------------
            # Step 2: Computer Vision Detection & Tracking
            # -------------------------------------------------------------
            tracked_vehicles = self.detector.process_and_track(frame)

            # -------------------------------------------------------------
            # Step 3: Lane-Wise Vehicle Counting & Stop-Line Analysis
            # -------------------------------------------------------------
            self.lane_manager.process_vehicles(tracked_vehicles)
            lane_summary = self.lane_manager.get_summary()

            # -------------------------------------------------------------
            # Step 4: Congestion Monitoring & Classification
            # -------------------------------------------------------------
            congestion_report = self.congestion_monitor.evaluate_intersection(lane_summary)

            # -------------------------------------------------------------
            # Step 5: Emergency Vehicle Detection & Priority Preemption
            # -------------------------------------------------------------
            emer_req = self.emergency_detector.process_emergencies(tracked_vehicles, frame)
            if emer_req:
                self.signal_controller.request_emergency_priority(emer_req["approach"])

            # -------------------------------------------------------------
            # Step 6: Adaptive Traffic Signal Decision Algorithm
            # -------------------------------------------------------------
            signal_telemetry = self.signal_controller.tick(lane_summary, congestion_report)
            signal_states = signal_telemetry["signals"]

            # -------------------------------------------------------------
            # Step 7: Analytics & KPI Telemetry
            # -------------------------------------------------------------
            total_q = congestion_report["total_queued_vehicles"]
            total_crossed = sum([s["crossed_count"] for s in lane_summary.values()])
            
            # Compute average wait time across queued vehicles
            wait_times = [s["average_wait_time"] for s in lane_summary.values() if s["queue_count"] > 0]
            avg_wait = round(sum(wait_times) / max(1, len(wait_times)), 1)
            
            # Approximate vehicles served per minute
            throughput = round((total_crossed / max(1.0, (self.frame_index / float(self.fps)))) * 60.0, 1)

            self.analytics.record_tick(
                congestion_pct=congestion_report["congestion_percentage"],
                total_queue=total_q,
                mode=self.signal_controller.mode,
                avg_wait=avg_wait,
                max_queue=max([s["queue_count"] for s in lane_summary.values()]),
                throughput=throughput
            )

            # -------------------------------------------------------------
            # Step 8: Visual Frame Annotation & MJPEG Encoding
            # -------------------------------------------------------------
            annotated_frame = self.detector.annotate_frame(
                frame_bgr=frame,
                tracked_vehicles=tracked_vehicles,
                lane_manager=self.lane_manager,
                signal_states=signal_states,
                show_polygons=self.show_polygons,
                show_stop_lines=self.show_stop_lines
            )

            ret, buf = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, VIDEO_CONFIG["JPEG_QUALITY"]])
            if ret:
                with self.lock:
                    self.latest_frame_bgr = annotated_frame
                    self.latest_jpeg_bytes = buf.tobytes()

            self.frame_index += 1

            # Regulate frame rate
            elapsed = time.time() - frame_start
            sleep_time = max(0.005, (1.0 / self.fps) - elapsed)
            time.sleep(sleep_time)

        if cap:
            cap.release()

    def _render_synthetic_frame(self, base_bg: np.ndarray) -> np.ndarray:
        """Renders simulated vehicles dynamically governed by live signal states."""
        canvas = base_bg.copy()
        signals = self.signal_controller.get_signal_states()

        # Sort vehicles along motion axis for car-following logic
        by_app = {"north": [], "south": [], "east": [], "west": []}
        for v in self.sim_vehicles:
            by_app[v.approach].append(v)

        for app, v_list in by_app.items():
            if app in ("north", "west"):
                v_list.sort(key=lambda x: x.pos, reverse=True)
            else:
                v_list.sort(key=lambda x: x.pos)

            for i, v in enumerate(v_list):
                lead_pos = v_list[i - 1].pos if i > 0 else None
                sig_state = signals.get(app, "RED")
                v.update(sig_state, lead_pos)
                draw_vehicle(canvas, v, self.frame_index)

                # Respawn vehicle when it passes far off-screen
                if app in ("north", "west") and v.pos > 1320:
                    v.pos = -80
                elif app in ("south", "east") and v.pos < -80:
                    v.pos = 1320

        return canvas

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Returns thread-safe latest JPEG image bytes for MJPEG streaming."""
        with self.lock:
            return self.latest_jpeg_bytes

    def get_system_status(self) -> Dict[str, Any]:
        """Assembles consolidated real-time state for dashboard REST polling."""
        lane_summary = self.lane_manager.get_summary()
        congestion = self.congestion_monitor.evaluate_intersection(lane_summary)
        signals = self.signal_controller.tick(lane_summary, congestion)
        chart_data = self.analytics.get_dashboard_chart_data(lane_summary, self.signal_controller.mode)
        alerts = self.emergency_detector.get_latest_alerts()

        total_vehicles = len(self.detector.tracker.vehicles)
        total_queued = congestion["total_queued_vehicles"]
        total_crossed = sum([s["crossed_count"] for s in lane_summary.values()])

        return {
            "is_running": self.is_running,
            "is_paused": self.is_paused,
            "source_type": self.source_type,
            "overview": {
                "total_vehicles_detected": total_vehicles,
                "total_vehicles_queued": total_queued,
                "total_vehicles_crossed": total_crossed,
                "overall_congestion": congestion["overall_level"],
                "congestion_percentage": congestion["congestion_percentage"],
                "congestion_color": congestion["overall_color"],
                "active_approach": signals["active_approach"],
                "current_phase": signals["phase"],
                "remaining_seconds": signals["remaining_seconds"],
                "emergency_alerts_count": len([a for a in alerts if "Active" in a.get("status", "")])
            },
            "signals": signals,
            "lanes": lane_summary,
            "congestion": congestion,
            "emergency_alerts": alerts,
            "analytics": chart_data,
            "decision_history": self.signal_controller.get_decision_history()
        }

    def process_static_image(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Runs complete detection, lane assignment, and queue analysis on a single static image.
        Returns detection list, counts by class and approach, congestion assessment,
        and JPEG-encoded base64 annotated frame.
        """
        import base64
        if image_bgr is None:
            return {"error": "Invalid image"}

        raw_detections = self.detector.detect_vehicles(image_bgr)
        h, w = image_bgr.shape[:2]

        counts_by_class = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "ambulance": 0, "fire_engine": 0}
        approach_counts = {"north": 0, "south": 0, "east": 0, "west": 0, "unassigned": 0}

        annotated = image_bgr.copy()

        # Draw approach lane polygons
        for lane_key, lane in self.lane_manager.lanes.items():
            cv2.polylines(annotated, [lane.polygon], isClosed=True, color=(0, 200, 255), thickness=2)
            pt1 = (int(lane.stop_line[0][0]), int(lane.stop_line[0][1]))
            pt2 = (int(lane.stop_line[1][0]), int(lane.stop_line[1][1]))
            cv2.line(annotated, pt1, pt2, (0, 0, 255), 3)

        detected_list = []
        for det in raw_detections:
            cls = det["class"]
            conf = det["conf"]
            x1, y1, x2, y2 = det["bbox"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

            if cls in counts_by_class:
                counts_by_class[cls] += 1
            else:
                counts_by_class[cls] = 1

            # Check lane assignment
            assigned_lane = "unassigned"
            for lane_key, lane in self.lane_manager.lanes.items():
                if lane.contains_point((cx, cy)):
                    assigned_lane = lane_key
                    break
            approach_counts[assigned_lane] += 1

            detected_list.append({
                "class": cls,
                "confidence": round(conf, 2),
                "bbox": [round(float(v), 1) for v in det["bbox"]],
                "approach": assigned_lane
            })

            # Draw bounding box & label
            color = (0, 255, 0) if cls not in ("ambulance", "fire_engine") else (0, 0, 255)
            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(annotated, f"{cls.upper()} {conf*100:.0f}%",
                        (int(x1), max(18, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # Encode annotated image to JPEG and base64
        ret, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_b64 = base64.b64encode(buf).decode("utf-8") if ret else None

        # Congestion evaluation
        total_veh = len(raw_detections)
        congestion_level = "Low" if total_veh <= 4 else ("Medium" if total_veh <= 9 else "High")

        return {
            "total_detected": total_veh,
            "counts_by_class": counts_by_class,
            "counts_by_approach": approach_counts,
            "congestion_level": congestion_level,
            "detections": detected_list,
            "annotated_image_base64": f"data:image/jpeg;base64,{img_b64}" if img_b64 else None
        }

