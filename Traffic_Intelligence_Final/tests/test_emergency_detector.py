"""
Unit tests for emergency_detector.py
Tests emergency vehicle detection, duplicate alert prevention for same track ID,
and clearance lifecycle.
"""
import unittest
from emergency_detector import EmergencyDetector
from tracker import TrackedVehicle

class TestEmergencyDetector(unittest.TestCase):
    def setUp(self):
        self.detector = EmergencyDetector(confidence_threshold=0.5)

    def test_single_alert_generation(self):
        # Create an ambulance vehicle
        v = TrackedVehicle(track_id=42, bbox=(550, 100, 610, 160), class_name="ambulance", confidence=0.95)
        v.approach = "north"

        # Frame 1: Emergency detected -> Dispatches alert
        req1 = self.detector.process_emergencies([v])
        self.assertIsNotNone(req1)
        self.assertEqual(req1["approach"], "north")
        self.assertEqual(len(self.detector.alert_history), 1)

        # Frame 2: Same vehicle in subsequent frame -> MUST NOT create duplicate alert
        req2 = self.detector.process_emergencies([v])
        self.assertIsNotNone(req2)
        self.assertEqual(len(self.detector.alert_history), 1, "Duplicate alert was generated for same vehicle ID!")

    def test_clearance_lifecycle(self):
        v = TrackedVehicle(track_id=88, bbox=(550, 100, 610, 160), class_name="fire_engine", confidence=0.91)
        v.approach = "east"

        self.detector.process_emergencies([v])
        self.assertEqual(self.detector.active_emergencies[88]["status"], "active")

        # Vehicle crosses stop line
        v.has_crossed_stop_line = True
        self.detector.process_emergencies([v])
        self.assertEqual(self.detector.active_emergencies[88]["status"], "cleared")

    def test_manual_simulation_trigger(self):
        alert = self.detector.trigger_manual_simulation(approach="south", vehicle_type="ambulance")
        self.assertEqual(alert["approach"], "south")
        self.assertEqual(alert["vehicle_type"], "Ambulance")
        self.assertGreater(len(self.detector.alert_history), 0)

if __name__ == "__main__":
    unittest.main()
