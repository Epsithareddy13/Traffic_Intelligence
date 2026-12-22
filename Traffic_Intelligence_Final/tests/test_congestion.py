"""
Unit tests for congestion.py
Tests queue classification into Low, Medium, High and overall intersection index.
"""
import unittest
from congestion import CongestionMonitor

class TestCongestionMonitor(unittest.TestCase):
    def setUp(self):
        self.monitor = CongestionMonitor(low_max=3, medium_max=7)

    def test_queue_classification(self):
        # 0 - 3 -> Low
        level, color, sev = self.monitor.classify_queue(0)
        self.assertEqual(level, "Low")
        self.assertEqual(sev, 1)

        level, color, sev = self.monitor.classify_queue(3)
        self.assertEqual(level, "Low")

        # 4 - 7 -> Medium
        level, color, sev = self.monitor.classify_queue(4)
        self.assertEqual(level, "Medium")
        self.assertEqual(sev, 2)

        level, color, sev = self.monitor.classify_queue(7)
        self.assertEqual(level, "Medium")

        # 8+ -> High
        level, color, sev = self.monitor.classify_queue(8)
        self.assertEqual(level, "High")
        self.assertEqual(sev, 3)

        level, color, sev = self.monitor.classify_queue(15)
        self.assertEqual(level, "High")

    def test_intersection_evaluation(self):
        summaries = {
            "north": {"queue_count": 9, "pce_score": 11.0},
            "south": {"queue_count": 8, "pce_score": 9.5},
            "east": {"queue_count": 5, "pce_score": 5.0},
            "west": {"queue_count": 2, "pce_score": 2.0}
        }
        res = self.monitor.evaluate_intersection(summaries)
        self.assertEqual(res["total_queued_vehicles"], 24)
        self.assertEqual(res["overall_level"], "High")
        self.assertGreater(res["congestion_percentage"], 80.0)

if __name__ == "__main__":
    unittest.main()
