"""
Congestion Monitoring & Classification Module
Classifies traffic density into Low, Medium, and High levels based on queue counts
and calculates overall intersection congestion indices.
"""
from typing import Dict, Any, Tuple
from config import CONGESTION_LEVELS

class CongestionMonitor:
    """Evaluates and classifies traffic congestion levels across intersection approaches."""
    def __init__(self, low_max: int = CONGESTION_LEVELS["LOW_MAX"],
                 medium_max: int = CONGESTION_LEVELS["MEDIUM_MAX"]):
        self.low_max = low_max
        self.medium_max = medium_max

    def update_thresholds(self, low_max: int, medium_max: int):
        """Updates classification limits."""
        self.low_max = max(1, low_max)
        self.medium_max = max(self.low_max + 1, medium_max)

    def classify_queue(self, queue_count: int) -> Tuple[str, str, int]:
        """
        Classifies vehicle queue count into ('Low'|'Medium'|'High', color_hex, severity_score 1-3).
        """
        if queue_count <= self.low_max:
            return "Low", "#06d6a0", 1       # Green
        elif queue_count <= self.medium_max:
            return "Medium", "#ffd166", 2    # Yellow/Amber
        else:
            return "High", "#ef476f", 3      # Red

    def evaluate_intersection(self, approach_summaries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculates congestion breakdown for each approach and intersection-wide index.
        Returns detailed report dictionary.
        """
        approach_reports = {}
        total_queued = 0
        total_severity = 0
        total_pce = 0.0

        for key, summary in approach_summaries.items():
            q_count = summary.get("queue_count", 0)
            pce = summary.get("pce_score", 0.0)
            level, color, severity = self.classify_queue(q_count)

            approach_reports[key] = {
                "level": level,
                "color": color,
                "severity": severity,
                "queue_count": q_count,
                "pce_score": pce
            }

            total_queued += q_count
            total_severity += severity
            total_pce += pce

        num_lanes = max(1, len(approach_summaries))
        avg_severity = total_severity / num_lanes

        # Calculate overall intersection index: 0% to 100%
        # 12+ total queued vehicles corresponds to 100% capacity
        congestion_pct = min(100.0, round((total_queued / 15.0) * 100.0, 1))

        if avg_severity <= 1.3:
            overall_level = "Low"
            overall_color = "#06d6a0"
        elif avg_severity <= 2.2:
            overall_level = "Medium"
            overall_color = "#ffd166"
        else:
            overall_level = "High"
            overall_color = "#ef476f"

        return {
            "overall_level": overall_level,
            "overall_color": overall_color,
            "congestion_percentage": congestion_pct,
            "total_queued_vehicles": total_queued,
            "total_pce": round(total_pce, 1),
            "approaches": approach_reports
        }
