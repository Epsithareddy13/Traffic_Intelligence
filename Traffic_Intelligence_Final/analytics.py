"""
Analytics & Performance Evaluation Module
Computes key performance indicators (KPIs) for traffic flow, compares Fixed-Time vs
Adaptive signal modes, and formats telemetry for Chart.js visualizations.
"""
import time
from typing import Dict, Any, List
from database import (
    get_mode_comparison_stats, get_recent_traffic_logs,
    get_recent_emergency_events, log_performance_metrics
)

class TrafficAnalytics:
    """Aggregates traffic performance metrics and generates Chart.js payloads."""
    def __init__(self):
        self.history_window = 30
        self.trend_timestamps: List[str] = []
        self.trend_congestion: List[float] = []
        self.trend_queues: List[int] = []
        self.last_metric_log_time = time.time()

    def record_tick(self, congestion_pct: float, total_queue: int,
                    mode: str, avg_wait: float, max_queue: int, throughput: float):
        """Records a point in time for live moving charts and logs periodically to database."""
        now = time.time()
        time_str = time.strftime("%H:%M:%S")

        self.trend_timestamps.append(time_str)
        self.trend_congestion.append(round(congestion_pct, 1))
        self.trend_queues.append(total_queue)

        if len(self.trend_timestamps) > self.history_window:
            self.trend_timestamps.pop(0)
            self.trend_congestion.pop(0)
            self.trend_queues.pop(0)

        # Log to database every 10 seconds
        if now - self.last_metric_log_time >= 10.0:
            self.last_metric_log_time = now
            log_performance_metrics(
                mode=mode,
                avg_wait_time=avg_wait,
                max_queue=max_queue,
                vehicles_served_per_min=throughput
            )

    def get_dashboard_chart_data(self, lane_summaries: Dict[str, Dict[str, Any]],
                                 current_mode: str = "adaptive") -> Dict[str, Any]:
        """
        Builds ready-to-render Chart.js datasets:
        1. Approach Queues (Bar Chart)
        2. Vehicle Class Distribution (Donut Chart)
        3. Congestion & Queues over Time (Line Chart)
        4. Fixed vs Adaptive Comparison (Grouped Bar Chart)
        """
        # 1. Approach Queues
        approaches = ["north", "east", "south", "west"]
        approach_labels = ["North", "East", "South", "West"]
        queue_data = [lane_summaries.get(a, {}).get("queue_count", 0) for a in approaches]
        crossed_data = [lane_summaries.get(a, {}).get("crossed_count", 0) for a in approaches]

        # 2. Vehicle Class Distribution
        class_keys = ["car", "motorcycle", "bus", "truck", "ambulance", "fire_engine"]
        class_labels = ["Cars", "Motorcycles", "Buses", "Trucks", "Ambulances", "Fire Engines"]
        class_totals = {k: 0 for k in class_keys}
        for summary in lane_summaries.values():
            counts = summary.get("class_counts", {})
            for k in class_keys:
                class_totals[k] += counts.get(k, 0)

        class_data = [class_totals[k] for k in class_keys]

        # 3. Mode Comparison (Fixed vs Adaptive)
        comp_stats = get_mode_comparison_stats()
        fixed_wait = comp_stats["fixed"]["avg_wait_time"]
        adapt_wait = comp_stats["adaptive"]["avg_wait_time"]
        
        # Percentage reduction in waiting time
        reduction_pct = 0.0
        if fixed_wait > 0:
            reduction_pct = round(((fixed_wait - adapt_wait) / fixed_wait) * 100.0, 1)

        comparison_payload = {
            "metrics": ["Avg Wait Time (s)", "Max Queue Length", "Throughput (veh/min)"],
            "fixed": [
                fixed_wait,
                comp_stats["fixed"]["max_queue"],
                comp_stats["fixed"]["vehicles_served_per_min"]
            ],
            "adaptive": [
                adapt_wait,
                comp_stats["adaptive"]["max_queue"],
                comp_stats["adaptive"]["vehicles_served_per_min"]
            ],
            "delay_reduction_pct": reduction_pct
        }

        return {
            "approach_chart": {
                "labels": approach_labels,
                "queues": queue_data,
                "crossed": crossed_data
            },
            "class_chart": {
                "labels": class_labels,
                "data": class_data
            },
            "trend_chart": {
                "labels": list(self.trend_timestamps),
                "congestion": list(self.trend_congestion),
                "queues": list(self.trend_queues)
            },
            "comparison_chart": comparison_payload
        }
