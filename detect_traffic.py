from pathlib import Path
import sys
import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolo11n.pt"
DEFAULT_VIDEOS = [
    BASE_DIR / "Traffic_Intelligence_Final" / "datasets" / "input" / "cctv052x2004080517x01654.avi",
    BASE_DIR / "Traffic_Intelligence_Final" / "sample_traffic.mp4",
]

if len(sys.argv) > 1:
    video_path = Path(sys.argv[1])
else:
    video_path = next((p for p in DEFAULT_VIDEOS if p.is_file()), DEFAULT_VIDEOS[-1])

if not video_path.is_file():
    raise FileNotFoundError(
        f"Video not found: {video_path}. Pass a video path as an argument, e.g. python detect_traffic.py path/to/video.mp4"
    )

# Loads YOLOv11 nano (downloads automatically on first run if missing)
model = YOLO(str(MODEL_PATH))

cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise RuntimeError(f"OpenCV could not open video: {video_path}")

# Vehicle class IDs in COCO: car=2, motorcycle=3, bus=5, truck=7
vehicle_classes = [2, 3, 5, 7]

try:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # Run detection + ByteTrack tracking
        results = model.track(frame, persist=True, classes=vehicle_classes, conf=0.3)

        annotated_frame = results[0].plot()
        cv2.imshow("Traffic Intelligence - Live Detection", annotated_frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
