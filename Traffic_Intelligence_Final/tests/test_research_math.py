import unittest
from research_engine import run_signal_experiment

class SignalExperimentTests(unittest.TestCase):
    def test_experiment_returns_both_policies(self):
        result = run_signal_experiment(120)
        self.assertIn('fixed_time', result)
        self.assertIn('adaptive', result)
        self.assertGreaterEqual(result['fixed_time']['average_queue_vehicles'], 0)
        self.assertGreaterEqual(result['adaptive']['average_queue_vehicles'], 0)
    def test_zero_demand_is_safe(self):
        result = run_signal_experiment(0)
        self.assertEqual(result['simulation_duration_seconds'], 1800)

if __name__ == '__main__': unittest.main()
