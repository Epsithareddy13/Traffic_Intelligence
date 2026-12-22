"""
Unit & Integration tests for Flask REST API (app.py)
Tests endpoints, JSON responses, controls, configuration, and invalid-input handling.
"""
import unittest
import json
from app import app, processor

class TestTrafficAPI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.client.testing = True

    def test_index_route(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"AI VEHICLE TRAFFIC MANAGEMENT SYSTEM", res.data)

    def test_status_endpoint(self):
        res = self.client.get("/api/status")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("overview", data)
        self.assertIn("signals", data)
        self.assertIn("lanes", data)
        self.assertIn("congestion", data)
        self.assertIn("analytics", data)

    def test_playback_controls(self):
        # Pause
        res = self.client.post("/api/control/pause")
        self.assertEqual(res.status_code, 200)
        # Start
        res = self.client.post("/api/control/start")
        self.assertEqual(res.status_code, 200)
        # Reset
        res = self.client.post("/api/control/reset")
        self.assertEqual(res.status_code, 200)
        # Invalid action
        res = self.client.post("/api/control/invalid_action_xyz")
        self.assertEqual(res.status_code, 400)

    def test_mode_switch(self):
        # Switch to Fixed
        res = self.client.post("/api/mode", json={"mode": "fixed"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(processor.signal_controller.mode, "fixed")

        # Switch back to Adaptive
        res = self.client.post("/api/mode", json={"mode": "adaptive"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(processor.signal_controller.mode, "adaptive")

        # Invalid mode
        res = self.client.post("/api/mode", json={"mode": "non_existent"})
        self.assertEqual(res.status_code, 400)

    def test_emergency_trigger(self):
        # Valid trigger
        res = self.client.post("/api/emergency/trigger", json={
            "approach": "west",
            "vehicle_type": "ambulance"
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])

        # Invalid approach
        res = self.client.post("/api/emergency/trigger", json={
            "approach": "invalid_approach_direction"
        })
        self.assertEqual(res.status_code, 400)

    def test_config_endpoints(self):
        # GET config
        res = self.client.get("/api/config")
        self.assertEqual(res.status_code, 200)
        cfg = res.get_json()
        self.assertIn("min_green", cfg)
        self.assertIn("max_green", cfg)

        # POST config update
        update_payload = {
            "min_green": 10.0,
            "max_green": 50.0,
            "weight_queue": 2.0
        }
        res = self.client.post("/api/config", json=update_payload)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(processor.signal_controller.min_green, 10.0)

    def test_analytics_endpoint(self):
        res = self.client.get("/api/analytics")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("comparison", data)
        self.assertIn("recent_phases", data)

    def test_counts_endpoint(self):
        res = self.client.get("/api/counts")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertIn("total_queued", data)
        self.assertIn("approaches", data)
        self.assertIn("class_totals", data)

    def test_signals_endpoint(self):
        res = self.client.get("/api/signals")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertIn("current_approach", data)
        self.assertIn("current_phase", data)
        self.assertIn("signals", data)

    def test_emergency_alerts_endpoint(self):
        res = self.client.get("/api/emergency/alerts")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertIn("alerts", data)

    def test_settings_alias_endpoint(self):
        # GET /api/settings
        res = self.client.get("/api/settings")
        self.assertEqual(res.status_code, 200)
        cfg = res.get_json()
        self.assertIn("min_green", cfg)

    def test_mode_comparison_endpoint(self):
        res = self.client.get("/api/analytics/compare")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertIn("comparison", data)

    def test_image_processing_valid_and_invalid(self):
        import io
        import cv2
        import numpy as np

        # 1. Invalid: Empty file upload
        res = self.client.post("/api/process_image", data={
            "image": (io.BytesIO(b""), "empty.jpg")
        }, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)

        # 2. Invalid: Non-image extension
        res = self.client.post("/api/process_image", data={
            "image": (io.BytesIO(b"some text data"), "test.txt")
        }, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)

        # 3. Invalid: Corrupted image content
        res = self.client.post("/api/process_image", data={
            "image": (io.BytesIO(b"corrupted binary data that is not a jpeg"), "corrupted.jpg")
        }, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)

        # 4. Valid: Real synthetic JPEG image
        dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(dummy_img, (100, 100), (200, 200), (255, 255, 255), -1)
        _, img_buf = cv2.imencode(".jpg", dummy_img)
        img_bytes = img_buf.tobytes()

        res = self.client.post("/api/process_image", data={
            "image": (io.BytesIO(img_bytes), "sample_frame.jpg")
        }, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["success"])
        self.assertIn("result", data)
        self.assertIn("counts_by_approach", data["result"])

    def test_video_upload_invalid_handling(self):
        import io
        # 1. No file
        res = self.client.post("/api/upload")
        self.assertEqual(res.status_code, 400)

        # 2. Invalid extension
        res = self.client.post("/api/upload", data={
            "video": (io.BytesIO(b"fake data"), "video.exe")
        }, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)

        # 3. Empty video file
        res = self.client.post("/api/upload", data={
            "video": (io.BytesIO(b""), "empty_video.mp4")
        }, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)

if __name__ == "__main__":
    unittest.main()

