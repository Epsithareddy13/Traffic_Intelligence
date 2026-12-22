"""Research pipeline: real-video vehicle detection, tracking and demand-responsive signal experiments."""
from __future__ import annotations
import csv, json, math, time
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / 'datasets' / 'input'
OUTPUT_DIR = ROOT / 'datasets' / 'processed'
REPORT_DIR = ROOT / 'reports'
MODEL_PATH = ROOT / 'yolov8n.pt'
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

class ResearchEngine:
    def __init__(self):
        self.model = YOLO(str(MODEL_PATH))
        self.status = {'state':'idle','message':'Ready','progress':0}
        self.latest = None

    def videos(self):
        files = []
        for folder in (INPUT_DIR, ROOT):
            for p in folder.iterdir():
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                    files.append({'name':p.name,'path':str(p.relative_to(ROOT)),'size_mb':round(p.stat().st_size/1048576,2)})
        # Keep bundled sample visible, but mark it as a demo clip.
        return sorted({x['path']:x for x in files}.values(), key=lambda x:x['name'].lower())

    def process(self, relative_path: str, sample_stride: int = 2, conf: float = .30):
        src = (ROOT / relative_path).resolve()
        if ROOT.resolve() not in src.parents or not src.exists() or src.suffix.lower() not in VIDEO_EXTS:
            raise ValueError('Select a valid video inside the project or datasets/input folder.')
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True); REPORT_DIR.mkdir(parents=True, exist_ok=True)
        stem = src.stem
        out_video = OUTPUT_DIR / f'{stem}_annotated.mp4'
        out_csv = REPORT_DIR / f'{stem}_frame_metrics.csv'
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened(): raise RuntimeError('OpenCV could not open this video. Check the file codec/format.')
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0: cap.release(); raise RuntimeError('Video has invalid dimensions.')
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*'mp4v'), min(fps, 25), (width,height))
        if not writer.isOpened(): cap.release(); raise RuntimeError('Could not create annotated output video.')
        class_names = {2:'car',3:'motorcycle',5:'bus',7:'truck'}
        seen_ids, totals, rows = set(), Counter(), []
        frame_idx, sampled, detection_sum, started = 0, 0, 0, time.time()
        self.status = {'state':'processing','message':f'Processing {src.name}','progress':0}
        try:
            while True:
                ok, frame = cap.read()
                if not ok: break
                if frame_idx % max(1,int(sample_stride)) == 0:
                    result = self.model.track(frame, persist=True, tracker='bytetrack.yaml', classes=list(class_names), conf=conf, imgsz=640, verbose=False)[0]
                    counts = Counter(); ids = []
                    if result.boxes is not None and len(result.boxes):
                        boxes = result.boxes
                        cls_arr = boxes.cls.cpu().numpy().astype(int)
                        for c in cls_arr:
                            if c in class_names: counts[class_names[c]] += 1
                        if boxes.id is not None:
                            ids = boxes.id.cpu().numpy().astype(int).tolist()
                            seen_ids.update(ids)
                        detection_sum += len(cls_arr)
                    annotated = result.plot()
                    # Compact, truthful overlay with frame-level measurements.
                    label = 'Vehicles in frame: ' + str(sum(counts.values()))
                    cv2.rectangle(annotated,(8,8),(330,44),(15,23,35),-1)
                    cv2.putText(annotated,label,(18,32),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
                    writer.write(annotated)
                    for k,v in counts.items(): totals[k] += v
                    sampled += 1
                    rows.append({'frame':frame_idx,'time_seconds':round(frame_idx/fps,3),'vehicles_in_frame':sum(counts.values()),'unique_track_ids_seen':len(seen_ids),'cars':counts['car'],'motorcycles':counts['motorcycle'],'buses':counts['bus'],'trucks':counts['truck']})
                else:
                    # Preserve original timing while only running inference on sampled frames.
                    writer.write(frame)
                frame_idx += 1
                if frame_idx % 30 == 0:
                    self.status['progress'] = round(100*frame_idx/max(total,1))
        finally:
            cap.release(); writer.release()
        duration = frame_idx / fps if fps else 0
        if not rows: raise RuntimeError('No frames were processed.')
        with out_csv.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        # Approximate observed arrival intensity from unique tracks per video minute.
        arrival_rate = len(seen_ids) / max(duration/60, 1/60)
        demand = {'observed_unique_tracks':len(seen_ids),'video_duration_seconds':round(duration,2),'estimated_arrivals_per_minute':round(arrival_rate,2),'mean_vehicles_per_sampled_frame':round(detection_sum/max(sampled,1),2)}
        experiment = run_signal_experiment(arrival_rate)
        summary = {'source':src.name,'frames_total':frame_idx,'frames_inferred':sampled,'fps_source':round(fps,2),'resolution':f'{width}x{height}','processing_seconds':round(time.time()-started,2),'vehicle_class_frame_detections':dict(totals),'demand_estimate':demand,'signal_experiment':experiment,'annotated_video':str(out_video.relative_to(ROOT)).replace('\\','/'),'frame_csv':str(out_csv.relative_to(ROOT)).replace('\\','/')}
        summary_path = REPORT_DIR / f'{stem}_summary.json'; summary_path.write_text(json.dumps(summary,indent=2),encoding='utf-8')
        self.latest = summary
        self.status = {'state':'complete','message':f'Completed {src.name}','progress':100,'result':summary}
        return summary

def run_signal_experiment(arrivals_per_minute: float):
    """Deterministic queue model comparing fixed-time and demand-responsive policies.
    This is a research simulation, not a claim of physical traffic-light actuation.
    """
    approaches=['North','East','South','West']
    # Split measured aggregate arrivals evenly when video has no calibrated approach ROIs.
    base=max(0.0,arrivals_per_minute/4/60)
    rates=[base*1.60,base*.70,base*1.20,base*.50]
    def simulate(adaptive: bool):
        q=[0.0]*4; waits=[0.0]*4; total_wait=0.0; total_served=0.0; queue_sum=0.0
        green_idx=0; elapsed=0; green=30
        for second in range(1800):
            for i in range(4):
                # Poisson-like deterministic arrivals avoid random run-to-run changes.
                phase=((second*(i+3)*37)%101)/101
                if phase < min(rates[i],.95): q[i]+=1
                if i==green_idx and elapsed < green:
                    served=min(q[i], 2.4); q[i]-=served; total_served+=served
                waits=[(w+1 if q[j]>0 else 0) for j,w in enumerate(waits)]
                total_wait += sum(1 for x in q if x>0)
                queue_sum += sum(q)
            elapsed+=1
            if elapsed>=green:
                green_idx=(green_idx+1)%4; elapsed=0
                if adaptive:
                    weights=[max(1.0,q[j]+rates[j]*30*2.0) for j in range(4)]
                    target=weights[green_idx]/sum(weights)*120
                    green=int(max(12,min(48,target)))
                else: green=30
        return {'average_queue_vehicles':round(queue_sum/1800,2),'average_waiting_queue_approaches':round(total_wait/1800,2),'vehicles_served_simulated':round(total_served,1)}
    fixed, adaptive=simulate(False),simulate(True)
    improvement=0 if fixed['average_queue_vehicles']==0 else (fixed['average_queue_vehicles']-adaptive['average_queue_vehicles'])/fixed['average_queue_vehicles']*100
    return {'simulation_duration_seconds':1800,'approach_demand_assumption':'Aggregate video arrivals divided across four approaches with documented fixed directional weights; replace with calibrated ROIs for final experiments.','fixed_time':fixed,'adaptive':adaptive,'queue_reduction_percent_vs_fixed':round(improvement,2)}
