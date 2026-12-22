"""
Unit tests for lane_counter.py
Tests lane assignment, point-in-polygon verification, stop-line crossing,
queue wait times, and duplicate-count prevention using track IDs.
"""
import unittest
from lane_counter import IntersectionLaneManager, ApproachLane
from tracker import TrackedVehicle

class TestLaneCounter(unittest.TestCase):
    def setUp(self):
        self.lane_manager = IntersectionLaneManager()

    def test_point_in_polygon_assignment(self):
        # Coordinates inside North Approach polygon [[530, 20], [670, 20], [670, 260], [530, 260]]
        north_pt = (600, 100)
        self.assertTrue(self.lane_manager.lanes["north"].contains_point(north_pt))
        self.assertFalse(self.lane_manager.lanes["south"].contains_point(north_pt))

        # Coordinates inside West Approach polygon [[80, 350], [530, 350], [530, 480], [80, 480]]
        west_pt = (300, 400)
        self.assertTrue(self.lane_manager.lanes["west"].contains_point(west_pt))

    def test_stop_line_crossing_and_duplicate_prevention(self):
        lane_north = self.lane_manager.lanes["north"]
        # Stop line is [[520, 265], [680, 265]]
        
        # Vehicle moving from y=250 to y=280 across line y=265
        v = TrackedVehicle(track_id=101, bbox=(580, 240, 620, 260), class_name="car", confidence=0.92)
        v.approach = "north"
        v.centroid = (600, 250)
        v.trajectory = [(600, 240), (600, 250)]

        # Before crossing
        self.lane_manager.process_vehicles([v])
        self.assertEqual(lane_north.total_crossed_count, 0)
        self.assertFalse(v.has_crossed_stop_line)

        # Crosses stop line
        v.centroid = (600, 280)
        v.trajectory.append((600, 280))
        self.lane_manager.process_vehicles([v])

        self.assertEqual(lane_north.total_crossed_count, 1)
        self.assertTrue(v.has_crossed_stop_line)
        self.assertEqual(lane_north.class_counts["car"], 1)

        # Subsequent frames: Vehicle continues moving at y=310 (MUST NOT BE COUNTED AGAIN)
        v.centroid = (600, 310)
        v.trajectory.append((600, 310))
        self.lane_manager.process_vehicles([v])

        self.assertEqual(lane_north.total_crossed_count, 1, "Duplicate count was not prevented!")

    def test_queue_counting(self):
        # Two stationary vehicles inside North polygon
        v1 = TrackedVehicle(track_id=1, bbox=(580, 50, 620, 90), class_name="car", confidence=0.9)
        v1.centroid = (600, 70)
        v1.speed = 0.2 # Stationary

        v2 = TrackedVehicle(track_id=2, bbox=(580, 110, 620, 150), class_name="truck", confidence=0.88)
        v2.centroid = (600, 130)
        v2.speed = 0.3 # Stationary

        self.lane_manager.process_vehicles([v1, v2])
        self.assertEqual(self.lane_manager.lanes["north"].current_queue_count, 2)
        # Car (1.0 PCE) + Truck (3.0 PCE) = 4.0 PCE
        self.assertAlmostEqual(self.lane_manager.lanes["north"].pce_score, 4.0, places=1)

if __name__ == "__main__":
    unittest.main()
