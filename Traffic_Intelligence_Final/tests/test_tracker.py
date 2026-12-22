"""
Unit tests for tracker.py
Tests vehicle tracking, centroid trajectory calculation, speed estimation,
and persistent track IDs.
"""
import unittest
import time
from tracker import VehicleTracker, TrackedVehicle, calculate_iou

class TestVehicleTracker(unittest.TestCase):
    def setUp(self):
        self.tracker = VehicleTracker(max_disappeared=5, max_distance_px=100.0)

    def test_iou_calculation(self):
        box1 = (100.0, 100.0, 200.0, 200.0)
        box2 = (150.0, 150.0, 250.0, 250.0)
        iou = calculate_iou(box1, box2)
        self.assertGreater(iou, 0.1)
        self.assertLess(iou, 0.5)

        # Identical boxes -> IoU = 1.0
        self.assertAlmostEqual(calculate_iou(box1, box1), 1.0, places=2)

        # Non-overlapping boxes -> IoU = 0.0
        box3 = (300.0, 300.0, 400.0, 400.0)
        self.assertEqual(calculate_iou(box1, box3), 0.0)

    def test_track_id_assignment_and_persistence(self):
        # Frame 1: Single car at (100, 100, 150, 150)
        dets_f1 = [{"bbox": (100.0, 100.0, 150.0, 150.0), "class": "car", "conf": 0.9}]
        vehicles = self.tracker.update(dets_f1)
        self.assertEqual(len(vehicles), 1)
        track_id = vehicles[0].track_id
        self.assertEqual(track_id, 1)
        self.assertEqual(vehicles[0].class_name, "car")

        # Frame 2: Same car moved slightly to (105, 105, 155, 155)
        dets_f2 = [{"bbox": (105.0, 105.0, 155.0, 155.0), "class": "car", "conf": 0.88}]
        vehicles = self.tracker.update(dets_f2)
        self.assertEqual(len(vehicles), 1)
        self.assertEqual(vehicles[0].track_id, track_id) # ID must persist
        self.assertEqual(len(vehicles[0].trajectory), 2)

    def test_deregister_after_disappearance(self):
        dets = [{"bbox": (100.0, 100.0, 150.0, 150.0), "class": "truck", "conf": 0.85}]
        self.tracker.update(dets)
        self.assertEqual(len(self.tracker.vehicles), 1)

        # Send empty frames exceeding max_disappeared (5 frames)
        for _ in range(6):
            self.tracker.update([])

        # Vehicle must be deregistered
        self.assertEqual(len(self.tracker.vehicles), 0)

if __name__ == "__main__":
    unittest.main()
