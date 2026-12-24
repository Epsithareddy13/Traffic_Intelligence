import cv2
from ultralytics import YOLO

# Loads YOLOv11 nano (downloads automatically on first run)
model = YOLO("yolo11n.pt")

video_path = "datasets/test_videos/video/cctv052x2004080517x01654.avi"
cap = cv2.VideoCapture(video_path)

# Vehicle class IDs in COCO: car=2, motorcycle=3, bus=5, truck=7
vehicle_classes = [2, 3, 5, 7]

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

cap.release()
cv2.destroyAllWindows()
