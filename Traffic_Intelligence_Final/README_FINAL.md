# Traffic Intelligence Research Platform (Final Version)

**Project title:** Vision-Based Intelligent Traffic Analysis and Demand-Responsive Adaptive Signal Optimization Using Deep Learning

This package is a self-contained, laptop-runnable final-year project foundation. It does **not** require CCTV access, an IP camera, or live infrastructure.

## What the application does

1. Discovers recorded traffic videos placed in `datasets/input/` (MP4, AVI, MOV, MKV, WEBM).
2. Runs YOLOv8 vehicle detection on selected frames and ByteTrack tracking across the sequence.
3. Generates an annotated MP4, frame-level CSV measurements, and a JSON experiment summary.
4. Estimates observed unique tracked vehicles and an aggregate arrival rate from the processed video.
5. Runs a transparent queue-based signal-policy experiment comparing fixed-time and demand-responsive green allocation.
6. Displays the analysis and downloadable outputs in a professional local web application.

**No camera or CCTV integration is included.** Processing is performed locally on recorded datasets. The included `sample_traffic.mp4` is a software demonstration clip; it is not real-world research evidence. For the research study, add licensed real-world traffic video sequences to `datasets/input/` and cite the dataset in your paper.

## Quick start — Windows / VS Code

Open the extracted `Traffic_Intelligence_Final` folder in VS Code. Open **Terminal → New Terminal** and run these commands one at a time from the project folder:

```powershell
py -0p
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python -c "import flask, cv2, torch, ultralytics; print('Environment ready')"
python research_app.py
```

If PowerShell blocks activation, run this once in that terminal, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

If `py -3.13` is not found, use the Python version shown by `py -0p` (the project was prepared for Python 3.13) and create the environment with `py -3.13 -m venv .venv` replaced by the available version.

Open this address in Chrome:

`http://127.0.0.1:5000`

Keep the terminal running while using the application. Press `Ctrl + C` to stop it.

### One-click option

Double-click `run_windows.bat`. It creates `.venv` if needed, installs requirements, and launches the research application. First-time installation requires internet access to download Python packages.

## Add real research videos

1. Obtain a traffic video dataset whose license permits research use.
2. Copy selected video files into `datasets/input/`.
3. Refresh the web page. The videos appear in the sequence selector automatically.
4. Select a sequence and click **Run traffic analysis**.
5. Download the annotated MP4, frame-level CSV, and JSON summary from Research Outputs.

Useful dataset starting points (check current access terms and citation requirements):

- UA-DETRAC: https://detrac-db.rit.albany.edu/
- BDD100K: https://bdd-data.berkeley.edu/

Do not redistribute dataset videos in your project ZIP unless their license explicitly permits it. This package intentionally does not bundle third-party dataset footage.

## Outputs

- `datasets/processed/<video>_annotated.mp4` — annotated video.
- `reports/<video>_frame_metrics.csv` — per-inference-frame measurements.
- `reports/<video>_summary.json` — video metadata, observed tracking summary, demand estimate and signal experiment comparison.

## Project structure

```text
Traffic_Intelligence_Final/
├── research_app.py             # Main final-version Flask application
├── research_engine.py          # YOLO, ByteTrack, metrics and signal experiment
├── yolov8n.pt                  # Pretrained YOLOv8 nano weights
├── sample_traffic.mp4          # Software demo clip (not real-world evidence)
├── datasets/
│   ├── input/                  # Put licensed research videos here
│   └── processed/              # Annotated MP4 outputs
├── reports/                    # CSV and JSON research outputs
├── templates/research.html     # Final research interface
├── app.py                      # Original V1 dashboard retained for reference
├── detector.py, tracker.py, ...# Existing project modules retained
├── requirements.txt
└── run_windows.bat
```

## Methodology and interpretation

- Vehicle classes currently use COCO IDs: car (2), motorcycle (3), bus (5), truck (7).
- Detection is performed with the included pretrained YOLOv8n model. Tracking uses Ultralytics ByteTrack.
- `unique_track_ids_seen` is the number of track IDs observed in the processed sequence. Track fragmentation and occlusion can affect this value.
- The aggregate arrival rate is a proxy based on unique tracks divided by video duration. It is not a calibrated traffic flow count unless the camera view and counting line are validated.
- The current queue experiment splits aggregate demand across four approaches using stated directional weights. It is an algorithmic simulation, not SUMO, not a field trial, and not a command to a real traffic signal.
- Queue reduction is a model output for the stated assumptions, not a guaranteed improvement. Recalibrate approach regions and demand using annotated datasets before reporting research claims.
- The included pipeline is a working engineering prototype and research baseline. IEEE acceptance requires a defensible novelty claim, related-work review, dataset protocol, ground-truth validation, repeated experiments, statistical analysis and honest limitations.

## Suggested evaluation protocol

1. Split videos by sequence/camera into development and held-out test groups; do not randomly split adjacent frames across train and test.
2. Report detection precision, recall, mAP50 and mAP50-95 using ground-truth annotations.
3. Report tracking metrics such as IDF1, HOTA or ID switches using annotated tracks.
4. Validate traffic flow and queue estimates against manually annotated counts on a held-out subset (MAE/RMSE).
5. Compare fixed-time and adaptive policies under identical demand scenarios; report average delay, queue length and throughput over multiple seeds/scenarios.
6. Include hardware, model weights/version, inference resolution, stride, confidence threshold and processing FPS/latency.

## Troubleshooting

- **`No module named flask` / `ultralytics`:** activate `.venv`, then run `pip install -r requirements.txt`.
- **Model download or Torch installation failure:** ensure internet access for initial package installation; use a supported 64-bit Python installation. Do not mix packages between global Python and `.venv`.
- **Video not listed:** check that it is inside `datasets/input/` and uses a supported extension.
- **Video cannot open:** re-encode it as H.264 MP4 and try again.
- **Slow processing:** select every 3 or 5 frames, or lower source video resolution before analysis.
- **Port 5000 is occupied:** close the other Flask app (including the V1 `app.py`) before starting `research_app.py`.
- **Do not run both `app.py` and `research_app.py` simultaneously** because both use port 5000.

## Responsible-use note

This is a research and simulation platform. It does not connect to or control public-road signals, and its output must not be used to operate real traffic infrastructure. Real-world deployment requires road-authority approval, safety engineering, validated sensors and certified signal-controller integration.
