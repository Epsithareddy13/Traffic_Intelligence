# Intelligent Adaptive Traffic Management System

**Version 1.0 — Foundation and Stabilization Release**  
A final-year engineering major-project foundation for computer-vision-assisted traffic monitoring and adaptive intersection control.

## 1. Project overview

This project combines a Flask web dashboard, OpenCV video processing, an Ultralytics YOLO vehicle detector, vehicle tracking, four-way lane/queue analysis, congestion estimation, adaptive traffic-signal control, emergency-event handling, SQLite persistence, and traffic analytics.

The supplied codebase is the starting implementation. This release organizes its purpose and setup documentation without claiming that every advanced feature has been validated on every camera angle or hardware configuration.

## 2. Current capabilities found in the source

- **Video input and processing:** sample video, uploaded video, and camera/video processing paths are handled by the video-processing layer.
- **Vehicle detection:** YOLO-based detection using the included `yolov8n.pt` weights and OpenCV.
- **Tracking:** persistent vehicle IDs and motion-related tracking utilities.
- **Intersection model:** North, East, South, and West approach geometry, queue counting, and stop-line crossing logic.
- **Congestion analysis:** queue-based congestion levels and intersection summaries.
- **Signal control:** adaptive and fixed-time modes, green-time bounds, yellow/all-red clearance phases, and starvation-prevention logic.
- **Emergency handling:** emergency-event logic and an audio-siren module are present; detection quality depends on configured models, input quality, and test conditions.
- **Violation module:** violation detection and evidence/snapshot support are present in the modules directory.
- **Dashboard and API:** Flask routes provide video streaming, status, counts, signals, controls, configuration, emergency events, and analytics.
- **Persistence:** SQLite database functions store traffic, signal, emergency, and performance records.
- **Simulation:** a procedural traffic simulation and sample video are included.

## 3. Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.10–3.12 (Python 3.11 recommended) |
| Computer vision | OpenCV, NumPy |
| Detection | Ultralytics YOLOv8, PyTorch |
| Web application | Flask |
| Storage | SQLite |
| Visualization | HTML, CSS, JavaScript, Chart.js (dashboard assets) |
| Testing | Python `unittest` |

## 4. Repository structure

```text
traffic_pro/
├── app.py                    # Flask application and REST endpoints
├── main.py                   # Interactive/headless processing entry point
├── config.py                 # Paths, detection, lane and signal configuration
├── video_processor.py        # Central video-processing orchestration
├── detector.py               # Detection pipeline
├── vehicle_detector.py       # Detection helpers
├── tracker.py                # Vehicle tracking
├── lane_counter.py           # Approach queues and stop-line counting
├── congestion.py             # Congestion estimation
├── signal_controller.py      # Adaptive/fixed signal state machine
├── emergency_detector.py     # Emergency-event logic
├── database.py               # SQLite persistence
├── analytics.py              # KPI and analytics calculations
├── modules/                  # Supporting detection, signal, audio and violation modules
├── simulation/               # Synthetic traffic world and vehicle model
├── templates/                # Flask HTML templates
├── static/                   # CSS and JavaScript dashboard assets
├── tests/                    # Unit and API tests
├── models/                   # Optional custom model weights
├── audio_samples/            # Audio samples used by audio-related modules
├── snapshots/                # Saved evidence images
├── sample_traffic.mp4        # Included sample traffic video
├── yolov8n.pt                # Included YOLOv8 nano weights
├── requirements.txt          # Python dependencies
└── README.md
```

## 5. Windows setup (VS Code / PowerShell)

### Prerequisites

1. Install **Python 3.11 (64-bit)** and enable **Add Python to PATH** during installation.
2. Install **Visual Studio Code**.
3. Extract this ZIP to a simple path, for example `C:\Projects\traffic_pro`.
4. Open that folder in VS Code, then open **Terminal → New Terminal** and select PowerShell.

### Install dependencies

Run these commands from the project root (the folder containing `app.py`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the current terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Start the dashboard

```powershell
python app.py
```

Then open this address in your browser:

```text
http://127.0.0.1:5000
```

Keep the terminal open while using the application. Press `Ctrl+C` in the terminal to stop it.

### Run the interactive processing entry point

For the non-dashboard entry point, inspect the options first:

```powershell
python main.py --help
```

If the script does not expose command-line help in this version, use the dashboard launch command above as the primary run method.

## 6. Tests and validation

Run the test suite from the project root:

```powershell
python -m unittest discover -s tests -v
```

The included tests cover tracking, lane counting, congestion classification, signal phase transitions, emergency-event lifecycle, and API behavior. The API test imports Flask and the video-processing stack, so dependencies must be installed before running the complete suite.

## 7. Configuration

Most project parameters are centralized in `config.py`. Review these before testing with a new video:

- `DETECTION_CONFIG`: model name, confidence, image size, device, tracker.
- `DEFAULT_LANE_REGIONS`: four approach polygons and stop lines. These coordinates are designed around a 1280×720 reference frame and must be calibrated for a different camera view.
- `CONGESTION_LEVELS`: queue thresholds and stationary-speed threshold.
- `SIGNAL_TIMING`: minimum/maximum green, yellow, all-red, weights, and starvation prevention.
- `VIDEO_CONFIG`: frame dimensions, FPS, JPEG quality, and processing interval.

Do not assume the default lane polygons fit an arbitrary road video. Calibrate the regions and validate vehicle direction before interpreting counts or signal decisions.

## 8. Important engineering limitations

- The included `yolov8n.pt` is a general COCO model. Standard COCO vehicle classes include car, motorcycle, bus, and truck; an ambulance/fire-engine label is not guaranteed by these weights alone. Emergency recognition should be validated separately and may require custom-trained weights or the audio/event pathway.
- Lane geometry is camera-specific. A visually correct bounding box does not automatically imply a correct approach assignment.
- Pixel movement is not calibrated road speed. Do not report km/h unless camera calibration and a ground-plane mapping are implemented.
- This is an academic prototype, not a certified traffic-light controller. Do not connect it to live public-road signal hardware.
- Dashboard charts and metrics should be interpreted as prototype outputs until tested against labeled videos and documented evaluation data.

## 9. Suggested version roadmap

| Release | Planned engineering work |
|---|---|
| V1 — Foundation | Reproducible setup, architecture documentation, baseline execution, dependency and test stabilization |
| V2 — Detection evaluation | Dataset definition, detection metrics, class-wise precision/recall, configurable model loading |
| V3 — Traffic analytics | Calibrated lane ROIs, queue/density metrics, congestion trend analysis |
| V4 — Adaptive control evaluation | Formal algorithm description, safety-state tests, fixed-vs-adaptive experiments |
| V5 — Emergency and violations | Validate emergency pathway, evidence handling, event-level metrics and false-alarm analysis |
| V6 — Final integration | Evaluation protocol, result tables, diagrams, report, presentation and reproducible demo |

## 10. Academic evaluation checklist

For a defensible major project, collect a fixed set of test videos and document: video source and duration, camera view, frame resolution, annotated vehicle counts, detection precision/recall, counting error, congestion agreement, signal waiting-time comparison, emergency-event precision/recall, and runtime FPS. Compare adaptive control with a fixed-time baseline using the same traffic scenarios.

---

**Project release:** V1.0 foundation package  
**Primary launch:** `python app.py`  
**Local dashboard:** `http://127.0.0.1:5000`
