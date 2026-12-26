"""Research pipeline: real-video vehicle detection, tracking and demand-responsive signal experiments."""
from __future__ import annotations
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / 'datasets' / 'input'
OUTPUT_DIR = ROOT / 'datasets' / 'processed'
REPORT_DIR = ROOT / 'reports'
MODEL_PATH = ROOT / 'yolov8n.pt'
EMERGENCY_MODEL_PATH = ROOT / 'emergency_best.pt'
EMERGENCY_CONF_DEFAULT = 0.35
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

EMERGENCY_LABEL_MAP = {
    'ambulance': 'ambulance',
    'fire-engine': 'fire_truck',
    'fire_engine': 'fire_truck',
    'fire_truck': 'fire_truck',
    'police': 'police',
}


def _open_video_writer(out_path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    """Open a browser-playable H.264 MP4 writer (via MSMF on Windows), falling back to mp4v."""
    candidates = []
    if hasattr(cv2, 'CAP_MSMF'):
        candidates.append((cv2.CAP_MSMF, 'avc1'))
    candidates.extend([(cv2.CAP_ANY, 'avc1'), (cv2.CAP_ANY, 'H264'), (cv2.CAP_ANY, 'mp4v')])
    for backend, codec in candidates:
        writer = cv2.VideoWriter(str(out_path), backend, cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError('Could not create annotated output video.')


def _transcode_to_h264(video_path: Path) -> None:
    """Re-encode output to H.264 (yuv420p, +faststart) when ffmpeg is available."""
    if not video_path.exists() or shutil.which('ffmpeg') is None:
        return
    raw_path = video_path.with_name(f'{video_path.stem}_raw{video_path.suffix}')
    os.replace(video_path, raw_path)
    cmd = [
        'ffmpeg',
        '-y',
        '-i',
        str(raw_path),
        '-c:v',
        'libx264',
        '-pix_fmt',
        'yuv420p',
        '-movflags',
        '+faststart',
        str(video_path),
    ]
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False
        )
        if proc.returncode == 0 and video_path.exists() and video_path.stat().st_size > 0:
            raw_path.unlink(missing_ok=True)
        else:
            os.replace(raw_path, video_path)
    except OSError:
        if raw_path.exists():
            os.replace(raw_path, video_path)


class ResearchEngine:

    def __init__(self):
        self.model = YOLO(str(MODEL_PATH))
        self.emergency_model = (
            YOLO(str(EMERGENCY_MODEL_PATH))
            if EMERGENCY_MODEL_PATH.exists()
            else None
        )
        self.status = {'state': 'idle', 'message': 'Ready', 'progress': 0}
        self.latest = None

    def videos(self):
        files = []
        for folder in (INPUT_DIR, ROOT):
            if not folder.exists():
                continue
            for p in folder.iterdir():
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                    files.append({
                        'name': p.name,
                        'path': p.relative_to(ROOT).as_posix(),
                        'size_mb': round(p.stat().st_size / 1048576, 2),
                    })
        return sorted(
            {x['path']: x for x in files}.values(), key=lambda x: x['name'].lower()
        )

    def resolve_video_path(self, relative_path: str) -> Path:
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise ValueError(
                'Select a valid video inside the project or datasets/input folder.'
            )
        src = (ROOT / relative_path).resolve()
        if (
            ROOT.resolve() not in src.parents
            or not src.exists()
            or not src.is_file()
            or src.suffix.lower() not in VIDEO_EXTS
        ):
            raise ValueError(
                'Select a valid video inside the project or datasets/input folder.'
            )
        return src

    def _reset_tracker(self) -> None:
        predictor = getattr(self.model, 'predictor', None)
        if predictor is None:
            return
        for tracker in getattr(predictor, 'trackers', None) or ():
            if hasattr(tracker, 'reset'):
                tracker.reset()

    def process(
        self, relative_path: str, sample_stride: int = 2, conf: float = 0.30
    ):
        src = self.resolve_video_path(relative_path)
        stride = max(1, int(sample_stride))
        conf_val = float(conf)
        if not (0.0 < conf_val <= 1.0):
            raise ValueError('Confidence threshold must be between 0 (exclusive) and 1.')
        self._reset_tracker()
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        stem = src.stem
        out_video = OUTPUT_DIR / f'{stem}_annotated.mp4'
        out_csv = REPORT_DIR / f'{stem}_frame_metrics.csv'
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise RuntimeError(
                'OpenCV could not open this video. Check the file codec/format.'
            )
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError('Video has invalid dimensions.')
        out_w, out_h = width - (width % 2), height - (height % 2)
        try:
            writer = _open_video_writer(out_video, min(fps, 25), out_w, out_h)
        except Exception:
            cap.release()
            raise
        class_names = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
        seen_ids, totals, emergency_totals, rows = (
            set(),
            Counter(),
            Counter(),
            [],
        )
        emergency_frames = 0
        frame_idx, sampled, detection_sum, started = 0, 0, 0, time.time()
        self.status = {
            'state': 'processing',
            'message': f'Processing {src.name}',
            'progress': 0,
        }
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % stride == 0:
                    result = self.model.track(
                        frame,
                        persist=True,
                        tracker='bytetrack.yaml',
                        classes=list(class_names),
                        conf=conf_val,
                        imgsz=640,
                        verbose=False,
                    )[0]
                    counts = Counter()
                    ids = []
                    if result.boxes is not None and len(result.boxes):
                        boxes = result.boxes
                        cls_arr = boxes.cls.cpu().numpy().astype(int)
                        for c in cls_arr:
                            if c in class_names:
                                counts[class_names[c]] += 1
                        if boxes.id is not None:
                            ids = boxes.id.cpu().numpy().astype(int).tolist()
                            seen_ids.update(ids)
                        detection_sum += len(cls_arr)
                    annotated = result.plot()

                    frame_emergency = Counter()
                    if self.emergency_model is not None:
                        ev_res = self.emergency_model.predict(
                            frame, conf=EMERGENCY_CONF_DEFAULT, imgsz=640, verbose=False
                        )[0]
                        if ev_res.boxes is not None and len(ev_res.boxes):
                            ev_names = self.emergency_model.names
                            for box in ev_res.boxes:
                                cls_id = int(box.cls.item())
                                raw_label = str(ev_names.get(cls_id, cls_id)).lower()
                                norm_label = EMERGENCY_LABEL_MAP.get(raw_label)
                                if norm_label:
                                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                                    conf_val = float(box.conf.item())
                                    frame_emergency[norm_label] += 1
                                    emergency_totals[norm_label] += 1
                                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                                    cv2.putText(
                                        annotated,
                                        f'EMERGENCY: {norm_label} {conf_val:.2f}',
                                        (x1, max(20, y1 - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.65,
                                        (0, 0, 255),
                                        2,
                                    )
                    if frame_emergency:
                        emergency_frames += 1

                    label = 'Vehicles in frame: ' + str(sum(counts.values()))
                    cv2.rectangle(annotated, (8, 8), (330, 44), (15, 23, 35), -1)
                    cv2.putText(
                        annotated,
                        label,
                        (18, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                    )
                    writer.write(
                        annotated
                        if (out_w, out_h) == (width, height)
                        else cv2.resize(annotated, (out_w, out_h))
                    )
                    for k, v in counts.items():
                        totals[k] += v
                    sampled += 1
                    rows.append({
                        'frame': frame_idx,
                        'time_seconds': round(frame_idx / fps, 3),
                        'vehicles_in_frame': sum(counts.values()),
                        'unique_track_ids_seen': len(seen_ids),
                        'cars': counts['car'],
                        'motorcycles': counts['motorcycle'],
                        'buses': counts['bus'],
                        'trucks': counts['truck'],
                        'emergency_vehicles': sum(frame_emergency.values()),
                    })
                else:
                    writer.write(
                        frame
                        if (out_w, out_h) == (width, height)
                        else cv2.resize(frame, (out_w, out_h))
                    )
                frame_idx += 1
                if frame_idx % 30 == 0:
                    self.status['progress'] = round(100 * frame_idx / max(total, 1))
        finally:
            cap.release()
            writer.release()
            _transcode_to_h264(out_video)
        duration = frame_idx / fps if fps else 0
        if not rows:
            raise RuntimeError('No frames were processed.')
        with out_csv.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        arrival_rate = len(seen_ids) / max(duration / 60, 1 / 60)
        demand = {
            'observed_unique_tracks': len(seen_ids),
            'video_duration_seconds': round(duration, 2),
            'estimated_arrivals_per_minute': round(arrival_rate, 2),
            'mean_vehicles_per_sampled_frame': round(
                detection_sum / max(sampled, 1), 2
            ),
        }
        experiment = run_signal_experiment(arrival_rate)
        summary = {
            'source': src.name,
            'frames_total': frame_idx,
            'frames_inferred': sampled,
            'fps_source': round(fps, 2),
            'resolution': f'{width}x{height}',
            'processing_seconds': round(time.time() - started, 2),
            'vehicle_class_frame_detections': dict(totals),
            'emergency_detected': emergency_frames > 0,
            'emergency_frames': emergency_frames,
            'emergency_vehicle_frame_detections': dict(emergency_totals),
            'demand_estimate': demand,
            'signal_experiment': experiment,
            'annotated_video': str(out_video.relative_to(ROOT)).replace('\\', '/'),
            'frame_csv': str(out_csv.relative_to(ROOT)).replace('\\', '/'),
        }
        summary_path = REPORT_DIR / f'{stem}_summary.json'
        summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        self.latest = summary
        self.status = {
            'state': 'complete',
            'message': f'Completed {src.name}',
            'progress': 100,
            'result': summary,
        }
        return summary


def run_signal_experiment(arrivals_per_minute: float):
    """Deterministic queue model comparing fixed-time and demand-responsive policies.
    This is a research simulation, not a claim of physical traffic-light actuation.
    """
    approaches = ['North', 'East', 'South', 'West']
    base = max(0.0, arrivals_per_minute / 4 / 60)
    rates = [base * 1.60, base * 0.70, base * 1.20, base * 0.50]

    def simulate(adaptive: bool):
        q = [0.0] * 4
        total_wait = 0.0
        total_served = 0.0
        queue_sum = 0.0
        green_idx = 0
        elapsed = 0
        green = 30
        for second in range(1800):
            for i in range(4):
                phase = ((second * (i + 3) * 37) % 101) / 101
                if phase < min(rates[i], 0.95):
                    q[i] += 1
                if i == green_idx and elapsed < green:
                    served = min(q[i], 2.4)
                    q[i] -= served
                    total_served += served
            total_wait += sum(1 for x in q if x > 0)
            queue_sum += sum(q)
            elapsed += 1
            if elapsed >= green:
                green_idx = (green_idx + 1) % 4
                elapsed = 0
                if adaptive:
                    weights = [max(1.0, q[j] + rates[j] * 30 * 2.0) for j in range(4)]
                    target = weights[green_idx] / sum(weights) * 120
                    green = int(max(12, min(48, target)))
                else:
                    green = 30
        return {
            'average_queue_vehicles': round(queue_sum / 1800, 2),
            'average_waiting_queue_approaches': round(total_wait / 1800, 2),
            'vehicles_served_simulated': round(total_served, 1),
        }

    fixed, adaptive = simulate(False), simulate(True)
    improvement = (
        0
        if fixed['average_queue_vehicles'] == 0
        else (fixed['average_queue_vehicles'] - adaptive['average_queue_vehicles'])
        / fixed['average_queue_vehicles']
        * 100
    )
    return {
        'simulation_duration_seconds': 1800,
        'approach_demand_assumption': (
            'Aggregate video arrivals divided across four approaches with'
            ' documented fixed directional weights; replace with calibrated ROIs'
            ' for final experiments.'
        ),
        'fixed_time': fixed,
        'adaptive': adaptive,
        'queue_reduction_percent_vs_fixed': round(improvement, 2),
    }
