"""
Flask Web Application & REST API Server
Vehicle Traffic Management System using Computer Vision
Provides live MJPEG video streaming, real-time telemetry endpoints,
configuration controls, video and image upload handling, emergency simulation triggers,
and historical performance analytics.
"""
import os
import time
from pathlib import Path
from flask import Flask, render_template, Response, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename
import cv2
import numpy as np

from config import UPLOADS_DIR, SAMPLE_VIDEO_PATH, BASE_DIR, STATIC_DIR, TEMPLATES_DIR
from video_processor import VideoProcessor
from database import (
    get_recent_traffic_logs, get_recent_signal_phases,
    get_recent_emergency_events, get_mode_comparison_stats
)

app = Flask(__name__, template_folder=str(TEMPLATES_DIR), static_folder=str(STATIC_DIR))
app.config["MAX_CONTENT_LENGTH"] = 250 * 1024 * 1024  # 250 MB max upload

ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}

# Initialize Central Video Processor
processor = VideoProcessor()
# Automatically launch the processor in background thread
processor.start()

def allowed_video_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS

def allowed_image_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS

def allowed_file(filename: str) -> bool:
    return allowed_video_file(filename) or allowed_image_file(filename)

def generate_video_stream():
    """Generates MJPEG multipart stream for <img> tag."""
    while True:
        frame_bytes = processor.get_latest_jpeg()
        if frame_bytes is not None:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(0.035)

# ---------------------------------------------------------------------------
# Frontend Views & Static Asset Fallbacks
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(
        generate_video_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/style.css")
def serve_root_style():
    """Fallback route for /style.css"""
    css_path = STATIC_DIR / "css" / "style.css"
    if css_path.exists():
        return send_from_directory(str(STATIC_DIR / "css"), "style.css")
    return send_from_directory(str(STATIC_DIR), "style.css")

@app.route("/script.js")
def serve_root_script():
    """Fallback route for /script.js"""
    js_path = STATIC_DIR / "js" / "script.js"
    if js_path.exists():
        return send_from_directory(str(STATIC_DIR / "js"), "script.js")
    return send_from_directory(str(STATIC_DIR / "js"), "dashboard.js")

# ---------------------------------------------------------------------------
# Real-Time Telemetry & Status APIs
# ---------------------------------------------------------------------------
@app.route("/api/status", methods=["GET"])
def get_status():
    """Returns complete real-time snapshot of the traffic system."""
    try:
        status_data = processor.get_system_status()
        return jsonify(status_data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/counts", methods=["GET"])
def get_counts():
    """Returns current vehicle counts by approach and by class."""
    summary = processor.lane_manager.get_summary()
    class_totals = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0, "ambulance": 0, "fire_engine": 0}
    for app_data in summary.values():
        for cls, count in app_data.get("class_counts", {}).items():
            class_totals[cls] = class_totals.get(cls, 0) + count

    total_queued = sum(s.get("queue_count", 0) for s in summary.values())
    total_crossed = sum(s.get("crossed_count", 0) for s in summary.values())

    return jsonify({
        "success": True,
        "total_queued": total_queued,
        "total_crossed": total_crossed,
        "approaches": summary,
        "class_totals": class_totals
    })

@app.route("/api/signals", methods=["GET"])
def get_signals():
    """Returns current traffic signal states, countdown timers, and phase info."""
    ctrl = processor.signal_controller
    states = ctrl.get_signal_states()
    now = time.time()
    elapsed = now - ctrl.phase_start_time
    remaining = max(0.0, ctrl.allocated_duration - elapsed)

    return jsonify({
        "success": True,
        "mode": ctrl.mode,
        "current_approach": ctrl.current_approach,
        "current_phase": ctrl.current_phase,
        "allocated_duration": round(ctrl.allocated_duration, 1),
        "remaining_seconds": round(remaining, 1),
        "signals": states,
        "emergency_active": ctrl.emergency_requested
    })

@app.route("/api/control/<action>", methods=["POST"])
def control_action(action: str):
    """Handles playback controls: start, pause, resume, stop, reset."""
    if action == "start":
        processor.start()
        return jsonify({"success": True, "message": "Video processing started."})
    elif action == "pause":
        processor.pause()
        state = "Paused" if processor.is_paused else "Resumed"
        return jsonify({"success": True, "message": f"Processing {state}."})
    elif action == "stop":
        processor.stop()
        return jsonify({"success": True, "message": "Processing stopped."})
    elif action == "reset":
        processor.lane_manager.reset_counts()
        processor.detector.reset()
        return jsonify({"success": True, "message": "Counters and tracker reset."})
    return jsonify({"success": False, "message": f"Unknown action: {action}"}), 400

@app.route("/api/mode", methods=["POST"])
def set_mode():
    """Toggles or sets traffic signal control mode: 'adaptive' or 'fixed'."""
    data = request.get_json() or {}
    new_mode = data.get("mode", "adaptive")
    if new_mode in ("adaptive", "fixed"):
        processor.signal_controller.set_mode(new_mode)
        return jsonify({"success": True, "mode": new_mode, "message": f"Switched to {new_mode.upper()} mode."})
    return jsonify({"success": False, "message": "Mode must be 'adaptive' or 'fixed'."}), 400

@app.route("/api/source", methods=["POST"])
def set_source():
    """Switches input source: 'sample', 'synthetic', 'upload', 'webcam'."""
    data = request.get_json() or {}
    source = data.get("source", "sample")
    if source in ("sample", "synthetic", "webcam", "upload"):
        file_path = data.get("file_path")
        processor.set_source(source, file_path)
        return jsonify({"success": True, "source": source, "message": f"Source changed to {source}."})
    return jsonify({"success": False, "message": f"Invalid source: {source}"}), 400

# ---------------------------------------------------------------------------
# Upload and Processing APIs (Video & Image)
# ---------------------------------------------------------------------------
@app.route("/api/upload", methods=["POST"])
@app.route("/api/upload/video", methods=["POST"])
def upload_video():
    """Uploads user traffic video file and sets it as active processing source."""
    if "video" not in request.files:
        return jsonify({"success": False, "message": "No video file provided in upload request."}), 400

    file = request.files["video"]
    if not file or file.filename == "":
        return jsonify({"success": False, "message": "No file selected."}), 400

    if not allowed_video_file(file.filename):
        return jsonify({"success": False, "message": "Invalid video format. Allowed: MP4, AVI, MOV, MKV, WEBM."}), 400

    try:
        filename = secure_filename(file.filename)
        save_path = UPLOADS_DIR / filename
        file.save(str(save_path))
        
        # Verify file size > 0
        if save_path.stat().st_size == 0:
            save_path.unlink(missing_ok=True)
            return jsonify({"success": False, "message": "Uploaded video file is empty (0 bytes)."}), 400

        # Switch source to uploaded video
        processor.set_source("upload", str(save_path))
        return jsonify({
            "success": True,
            "filename": filename,
            "message": f"Uploaded {filename} successfully and switched active source."
        })
    except Exception as e:
        return jsonify({"success": False, "message": f"Video upload error: {str(e)}"}), 500

@app.route("/api/process_image", methods=["POST"])
@app.route("/api/upload/image", methods=["POST"])
def process_image():
    """
    Processes a static traffic image.
    Performs vehicle detection, lane assignments, queue counting, and visual annotation.
    Returns detection results, counts by class and approach, and annotated base64 image.
    """
    file = None
    if "image" in request.files:
        file = request.files["image"]
    elif "file" in request.files:
        file = request.files["file"]
    else:
        return jsonify({"success": False, "message": "No image file provided in upload request."}), 400

    if not file or file.filename == "":
        return jsonify({"success": False, "message": "No image selected."}), 400

    if not allowed_image_file(file.filename):
        return jsonify({"success": False, "message": "Invalid image format. Allowed: JPG, JPEG, PNG, BMP, WEBP."}), 400

    try:
        file_bytes = file.read()
        if len(file_bytes) == 0:
            return jsonify({"success": False, "message": "Uploaded image file is empty (0 bytes)."}), 400

        nparr = np.frombuffer(file_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is None:
            return jsonify({"success": False, "message": "Corrupted or unreadable image file."}), 400

        result = processor.process_static_image(img_bgr)
        return jsonify({
            "success": True,
            "result": result
        })
    except Exception as e:
        return jsonify({"success": False, "message": f"Image processing error: {str(e)}"}), 500

# ---------------------------------------------------------------------------
# Emergency Preemption APIs
# ---------------------------------------------------------------------------
@app.route("/api/emergency/alerts", methods=["GET"])
def get_emergency_alerts():
    """Returns list of active and recent emergency alerts."""
    alerts = processor.emergency_detector.get_latest_alerts()
    active_alert = processor.emergency_detector.active_emergencies
    return jsonify({
        "success": True,
        "active_emergency_count": len([a for a in alerts if "Active" in a.get("status", "")]),
        "alerts": alerts
    })

@app.route("/api/emergency/trigger", methods=["POST"])
def trigger_emergency():
    """Simulates an approaching emergency vehicle on a designated approach."""
    data = request.get_json() or {}
    approach = data.get("approach", "north")
    vehicle_type = data.get("vehicle_type", "ambulance")

    if approach not in ("north", "south", "east", "west"):
        return jsonify({"success": False, "message": "Invalid approach. Choose: north, south, east, west"}), 400

    alert = processor.trigger_emergency(approach, vehicle_type)
    return jsonify({
        "success": True,
        "alert": alert,
        "message": f"Priority Preemption requested for {vehicle_type.upper()} on {approach.upper()} approach!"
    })

# ---------------------------------------------------------------------------
# System Configuration APIs
# ---------------------------------------------------------------------------
@app.route("/api/config", methods=["GET", "POST"])
@app.route("/api/settings", methods=["GET", "POST"])
def manage_config():
    """Gets or updates signal controller timings, weights, and thresholds."""
    if request.method == "GET":
        ctrl = processor.signal_controller
        cong = processor.congestion_monitor
        det = processor.detector
        return jsonify({
            "min_green": ctrl.min_green,
            "max_green": ctrl.max_green,
            "yellow_duration": ctrl.yellow_duration,
            "all_red_duration": ctrl.all_red_duration,
            "fixed_green": ctrl.fixed_green,
            "weight_queue": ctrl.weight_queue,
            "weight_wait": ctrl.weight_wait,
            "congestion_low_max": cong.low_max,
            "congestion_med_max": cong.medium_max,
            "confidence_threshold": det.conf_threshold,
            "show_polygons": processor.show_polygons,
            "show_stop_lines": processor.show_stop_lines
        })

    data = request.get_json() or {}
    ctrl = processor.signal_controller
    cong = processor.congestion_monitor
    det = processor.detector

    if "min_green" in data and "max_green" in data:
        ctrl.update_settings(
            min_green=float(data["min_green"]),
            max_green=float(data["max_green"]),
            yellow=float(data.get("yellow_duration", ctrl.yellow_duration)),
            all_red=float(data.get("all_red_duration", ctrl.all_red_duration)),
            weight_q=float(data.get("weight_queue", ctrl.weight_queue)),
            weight_w=float(data.get("weight_wait", ctrl.weight_wait))
        )

    if "congestion_low_max" in data and "congestion_med_max" in data:
        cong.update_thresholds(
            low_max=int(data["congestion_low_max"]),
            medium_max=int(data["congestion_med_max"])
        )

    if "confidence_threshold" in data:
        det.update_confidence_threshold(float(data["confidence_threshold"]))

    if "show_polygons" in data:
        processor.show_polygons = bool(data["show_polygons"])
    if "show_stop_lines" in data:
        processor.show_stop_lines = bool(data["show_stop_lines"])

    return jsonify({"success": True, "message": "Settings updated successfully."})

# ---------------------------------------------------------------------------
# Analytics & Mode Comparison APIs
# ---------------------------------------------------------------------------
@app.route("/api/analytics", methods=["GET"])
def get_analytics():
    """Returns database analytics, phase records, emergency logs, and performance metrics."""
    return jsonify({
        "comparison": get_mode_comparison_stats(),
        "recent_phases": get_recent_signal_phases(15),
        "emergency_events": get_recent_emergency_events(15),
        "traffic_logs": get_recent_traffic_logs(20)
    })

@app.route("/api/analytics/compare", methods=["GET"])
def get_mode_comparison():
    """Returns comparative statistics between Fixed-Time and Adaptive modes."""
    comparison = get_mode_comparison_stats()
    return jsonify({
        "success": True,
        "comparison": comparison
    })

if __name__ == "__main__":
    print("=" * 70)
    print("  AI-BASED VEHICLE TRAFFIC MANAGEMENT SYSTEM - WEB DASHBOARD")
    print("=" * 70)
    print("  Running Flask server on: http://127.0.0.1:5000")
    print("  Open this URL in your web browser.")
    print("=" * 70)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
