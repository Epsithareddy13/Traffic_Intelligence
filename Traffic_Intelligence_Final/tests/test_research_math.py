import unittest
import research_app
from research_engine import run_signal_experiment


class SignalExperimentTests(unittest.TestCase):
    def test_experiment_returns_both_policies(self):
        result = run_signal_experiment(120)
        self.assertIn('fixed_time', result)
        self.assertIn('adaptive', result)
        for policy in ('fixed_time', 'adaptive'):
            self.assertGreaterEqual(result[policy]['average_queue_vehicles'], 0)
            self.assertGreaterEqual(result[policy]['average_waiting_queue_approaches'], 0)
            self.assertLessEqual(result[policy]['average_waiting_queue_approaches'], 4)

    def test_high_demand_approaches_bounded(self):
        result = run_signal_experiment(300)
        for policy in ('fixed_time', 'adaptive'):
            self.assertLessEqual(result[policy]['average_waiting_queue_approaches'], 4)

    def test_zero_demand_is_safe(self):
        result = run_signal_experiment(0)
        self.assertEqual(result['simulation_duration_seconds'], 1800)
        self.assertEqual(result['fixed_time']['average_queue_vehicles'], 0)
        self.assertEqual(result['adaptive']['average_queue_vehicles'], 0)


class ResearchAppTests(unittest.TestCase):
    def setUp(self):
        self.client = research_app.app.test_client()

    def test_read_endpoints(self):
        for ep in ('/', '/api/videos', '/api/status', '/api/latest'):
            self.assertEqual(self.client.get(ep).status_code, 200)

    def test_process_rejects_invalid_inputs_immediately(self):
        bad_payloads = [
            {},
            {'path': ''},
            {'path': '../../nonexistent.mp4'},
            {'path': 'sample_traffic.mp4', 'stride': 0},
            {'path': 'sample_traffic.mp4', 'confidence': 1.5},
            {'path': 'sample_traffic.mp4', 'confidence': 0},
        ]
        for payload in bad_payloads:
            resp = self.client.post('/api/process', json=payload)
            self.assertEqual(resp.status_code, 400, f'Expected 400 for {payload}')
            self.assertIn('error', resp.get_json())


if __name__ == '__main__':
    unittest.main()
