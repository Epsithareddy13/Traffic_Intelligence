"""
Unit tests for signal_controller.py
Tests safety-aware phase transitions, conflicting green prevention,
adaptive priority calculations, starvation boost, and emergency preemption.
"""
import unittest
import time
from signal_controller import TrafficSignalController

class TestSignalController(unittest.TestCase):
    def setUp(self):
        self.ctrl = TrafficSignalController(mode="adaptive")
        # Set short durations for fast unit testing
        self.ctrl.min_green = 8.0
        self.ctrl.max_green = 30.0
        self.ctrl.yellow_duration = 2.0
        self.ctrl.all_red_duration = 1.0

    def test_zero_conflicting_greens(self):
        """Verifies that at NO POINT do two conflicting approaches show green or yellow."""
        # 1. During GREEN phase
        self.ctrl.current_phase = "GREEN"
        self.ctrl.current_approach = "north"
        states = self.ctrl.get_signal_states()
        green_yellow_count = sum(1 for s in states.values() if s in ("GREEN", "YELLOW"))
        self.assertEqual(green_yellow_count, 1)
        self.assertEqual(states["north"], "GREEN")
        self.assertEqual(states["east"], "RED")
        self.assertEqual(states["south"], "RED")
        self.assertEqual(states["west"], "RED")

        # 2. During ALL_RED clearance interval
        self.ctrl.current_phase = "ALL_RED"
        states = self.ctrl.get_signal_states()
        self.assertTrue(all(s == "RED" for s in states.values()))

    def test_dynamic_green_clamping(self):
        """Ensures allocated green duration never breaches min_green or max_green."""
        # Minimum clamp
        low_green = self.ctrl.allocate_green_duration(priority_score=0.1, queue_count=0)
        self.assertGreaterEqual(low_green, self.ctrl.min_green)

        # Maximum clamp
        huge_green = self.ctrl.allocate_green_duration(priority_score=9999.0, queue_count=50)
        self.assertLessEqual(huge_green, self.ctrl.max_green)

    def test_safe_phase_transitions(self):
        """Tests that GREEN strictly transitions to YELLOW, then ALL_RED, then NEXT GREEN."""
        self.ctrl.current_approach = "north"
        self.ctrl.current_phase = "GREEN"
        self.ctrl.allocated_duration = 0.0 # Force expiration

        dummy_summaries = {a: {"queue_count": 2, "pce_score": 2.0} for a in self.ctrl.APPROACHES}
        dummy_cong = {"approaches": {a: {"severity": 1} for a in self.ctrl.APPROACHES}}

        # Tick 1: GREEN expires -> must become YELLOW on north
        self.ctrl.tick(dummy_summaries, dummy_cong)
        self.assertEqual(self.ctrl.current_phase, "YELLOW")
        self.assertEqual(self.ctrl.current_approach, "north")

        # Tick 2: YELLOW expires -> must become ALL_RED
        self.ctrl.allocated_duration = 0.0
        self.ctrl.tick(dummy_summaries, dummy_cong)
        self.assertEqual(self.ctrl.current_phase, "ALL_RED")

        # Tick 3: ALL_RED expires -> selects next approach and becomes GREEN
        self.ctrl.allocated_duration = 0.0
        self.ctrl.tick(dummy_summaries, dummy_cong)
        self.assertEqual(self.ctrl.current_phase, "GREEN")
        self.assertIn(self.ctrl.current_approach, ["east", "south", "west"])

    def test_emergency_preemption(self):
        """Tests priority preemption for emergency vehicle."""
        self.ctrl.current_approach = "south"
        self.ctrl.current_phase = "GREEN"
        self.ctrl.allocated_duration = 20.0
        self.ctrl.phase_start_time = time.time()

        # Emergency detected on North approach
        self.ctrl.request_emergency_priority("north")
        self.assertTrue(self.ctrl.emergency_requested)
        self.assertEqual(self.ctrl.emergency_approach, "north")

        # Allocated green for south must terminate immediately to begin clearance
        self.assertEqual(self.ctrl.allocated_duration, 0.0)

    def test_starvation_prevention(self):
        """Tests that prolonged waiting triggers starvation priority boost."""
        summary = {"queue_count": 1, "pce_score": 1.0}
        
        # Fresh wait time
        self.ctrl.approach_wait_start["west"] = time.time()
        score_normal, _ = self.ctrl.calculate_priority_score("west", summary)

        # Starved wait time (> 60s)
        self.ctrl.approach_wait_start["west"] = time.time() - 70.0
        score_starved, reason = self.ctrl.calculate_priority_score("west", summary)

        self.assertGreater(score_starved, score_normal + 25.0)
        self.assertIn("STARVATION", reason)

if __name__ == "__main__":
    unittest.main()
