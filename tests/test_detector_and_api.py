"""Unit and integration tests for LaneLink Nagpur real-video OpenCV & Telegram Ops."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import cv2
from fastapi.testclient import TestClient

from src.app import create_app
from src.gemini_verifier import GeminiROIVerifier
from src.telegram_bot import TelegramOpsBot
from src.video_feeds import RealVideoFeed, VIDEO_DIR, build_nagpur_lanes
from src.vision_detector import SideLaneDetector


class TestRealVideoDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.lanes = build_nagpur_lanes()
        self.detector = SideLaneDetector()

    def test_sitabuldi_real_video_detection(self) -> None:
        lane = self.lanes["sitabuldi-modi3"]
        feed = RealVideoFeed(VIDEO_DIR / lane.video_file)
        try:
            frame, idx = feed.read_frame(frame_index=0)
            self.assertEqual(idx, 0)
            analysis, annotated = self.detector.analyze_frame(
                lane.lane_id,
                frame,
                lane.zones,
                texture_threshold=lane.texture_threshold,
            )
            self.assertEqual(annotated.shape[1], 880)
            self.assertGreater(analysis.free_4w + analysis.free_2w, 0)
            self.assertEqual(analysis.total_4w + analysis.total_2w, 63)
            self.assertEqual(len(analysis.binary_bits), 63)
            self.assertTrue(set(analysis.binary_bits).issubset({"0", "1"}))
            self.assertGreaterEqual(analysis.processing_ms, 0.0)
            self.assertEqual(analysis.beacon_color, "GREEN")
        finally:
            feed.close()

    def test_all_three_downloaded_videos_load_and_analyze(self) -> None:
        for lane_id, lane in self.lanes.items():
            feed = RealVideoFeed(VIDEO_DIR / lane.video_file)
            try:
                frame, _ = feed.read_frame(frame_index=0)
                analysis, _ = self.detector.analyze_frame(
                    lane_id,
                    frame,
                    lane.zones,
                    texture_threshold=lane.texture_threshold,
                )
                self.assertGreater(analysis.total_4w + analysis.total_2w, 10)
            finally:
                feed.close()

    def test_beacon_color_thresholds(self) -> None:
        self.assertEqual(SideLaneDetector.compute_beacon_color(10, 40, 2, 10), "GREEN")
        self.assertEqual(SideLaneDetector.compute_beacon_color(2, 40, 1, 10), "AMBER")
        self.assertEqual(SideLaneDetector.compute_beacon_color(0, 40, 0, 10), "RED")


class TestRealVideoAPIAndTelegram(unittest.TestCase):
    def setUp(self) -> None:
        self.sent_requests = []

        def fake_post(url: str, payload: dict) -> dict:
            self.sent_requests.append((url, payload))
            if url.endswith("/getUpdates"):
                return {
                    "ok": True,
                    "result": [
                        {
                            "update_id": 101,
                            "message": {"chat": {"id": 555}, "text": "/full sitabuldi"},
                        }
                    ],
                }
            return {"ok": True, "result": {"message_id": 1}}

        self._tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp_dir.name) / "test_lanelink.db"
        self.bot = TelegramOpsBot(token="test-token", chat_id="555", http_post=fake_post)
        self.app = create_app(telegram_bot=self.bot, db_path=self.db_path)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        for feed in self.app.state.service.feeds.values():
            feed.close()
        self._tmp_dir.cleanup()

    def test_pages_and_health(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["mode"], "real_video")

        for path in [
            "/",
            "/dashboard",
            "/cameras",
            "/alerts",
            "/hardware",
            "/architecture",
            "/beacon/sitabuldi-modi3",
            "/poster/sitabuldi-modi3",
        ]:
            self.assertEqual(self.client.get(path).status_code, 200, msg=f"Failed {path}")

        driver_html = self.client.get("/").text
        self.assertNotIn("google.com/maps", driver_html)
        self.assertIn("vincentyGeodesic", driver_html)

        manifest = self.client.get("/manifest.webmanifest")
        self.assertEqual(manifest.status_code, 200)
        self.assertEqual(manifest.json()["display"], "standalone")

        sw = self.client.get("/sw.js")
        self.assertEqual(sw.status_code, 200)
        self.assertIn("javascript", sw.headers["content-type"])

        icon = self.client.get("/icon.png")
        self.assertEqual(icon.status_code, 200)
        self.assertTrue(icon.content.startswith(b"\x89PNG"))

        self.assertEqual(self.client.get("/beacon/invalid").status_code, 404)

    def test_real_video_endpoints_seek_and_edges_mode(self) -> None:
        payload = self.client.get("/api/lanes").json()
        self.assertEqual(len(payload["lanes"]), 3)
        self.assertEqual(payload["kpis"]["capture_fps"], 1)
        self.assertGreaterEqual(payload["kpis"]["avg_processing_ms"], 0.0)
        self.assertTrue(len(payload["lanes"][0]["binary_bits"]) > 0)
        self.assertTrue(payload["lanes"][0]["source"].startswith("video:"))

        seek_res = self.client.post("/api/lanes/sitabuldi-modi3/seek", json={"frame_index": 200})
        self.assertEqual(seek_res.status_code, 200)

        for mode in ("annotated", "edges"):
            img_res = self.client.get(f"/api/lanes/sitabuldi-modi3/frame.jpg?mode={mode}")
            self.assertEqual(img_res.status_code, 200)
            self.assertEqual(img_res.headers["content-type"], "image/jpeg")
            self.assertTrue(len(img_res.content) > 5000)

    def test_custom_photo_upload_and_reset_video(self) -> None:
        feed = self.app.state.service.feeds["sitabuldi-modi3"]
        frame, _ = feed.read_frame(frame_index=0)
        _, jpg = cv2.imencode(".jpg", frame)

        up = self.client.post(
            "/api/lanes/sitabuldi-modi3/upload-frame",
            files={"file": ("street.jpg", jpg.tobytes(), "image/jpeg")},
        )
        self.assertEqual(up.status_code, 200)
        self.assertEqual(
            self.client.get("/api/lanes/sitabuldi-modi3").json()["lane"]["source"],
            "uploaded_photo",
        )

        rst = self.client.post("/api/lanes/sitabuldi-modi3/reset-video")
        self.assertEqual(rst.status_code, 200)
        self.assertTrue(
            self.client.get("/api/lanes/sitabuldi-modi3").json()["lane"]["source"].startswith("video:")
        )

    def test_telegram_sync_webhook_and_resident_alerts(self) -> None:
        # Poll getUpdates -> processes "/full sitabuldi"
        sync_res = self.client.post("/api/telegram/sync")
        self.assertEqual(sync_res.status_code, 200)
        self.assertEqual(sync_res.json()["processed"], 1)
        lane_after = self.client.get("/api/lanes/sitabuldi-modi3").json()["lane"]
        self.assertEqual(lane_after["beacon_color"], "RED")

        # Webhook "/auto sitabuldi" restores camera mode
        wh = self.client.post(
            "/api/telegram/webhook",
            json={"message": {"chat": {"id": 555}, "text": "/auto sitabuldi"}},
        )
        self.assertEqual(wh.status_code, 200)
        self.assertIn("Live Camera", wh.json()["reply"])

        # Resident blocked gate report triggers Telegram push alert
        self.sent_requests.clear()
        rep = self.client.post(
            "/api/report-driveway",
            json={"lane_id": "dharampeth-whc2", "note": "Car blocking shop shutter"},
        )
        self.assertEqual(rep.status_code, 200)
        self.assertTrue(any("sendMessage" in url for url, _ in self.sent_requests))

    def test_driver_checkin_and_qr(self) -> None:
        qr = self.client.get("/api/lanes/sitabuldi-modi3/qr.png")
        self.assertEqual(qr.status_code, 200)
        self.assertTrue(qr.content.startswith(b"\x89PNG"))

        before = self.client.get("/api/lanes/dharampeth-whc2").json()["lane"]["free_4w"]
        self.client.post(
            "/api/driver-checkin",
            json={"lane_id": "dharampeth-whc2", "vehicle_type": "4w", "action": "parked"},
        )
        after = self.client.get("/api/lanes/dharampeth-whc2").json()["lane"]["free_4w"]
        self.assertEqual(after, max(0, before - 1))

    def test_rtsp_validation_and_stream_lifecycle(self) -> None:
        bad = self.client.post(
            "/api/lanes/sitabuldi-modi3/set-rtsp",
            json={"rtsp_url": "ftp://invalid-stream"},
        )
        self.assertEqual(bad.status_code, 400)

        ok = self.client.post(
            "/api/lanes/sitabuldi-modi3/set-rtsp",
            json={"rtsp_url": "rtsp://127.0.0.1:8554/nonexistent-demo"},
        )
        self.assertEqual(ok.status_code, 200)
        lane = self.client.get("/api/lanes/sitabuldi-modi3").json()["lane"]
        self.assertEqual(lane["source"], "rtsp_live")

        rst = self.client.post("/api/lanes/sitabuldi-modi3/reset-video")
        self.assertEqual(rst.status_code, 200)
        lane_back = self.client.get("/api/lanes/sitabuldi-modi3").json()["lane"]
        self.assertTrue(lane_back["source"].startswith("video:"))

    def test_hybrid_gemini_roi_verifier_and_cooldown(self) -> None:
        gemini_calls = []

        def fake_gemini_post(url: str, headers: dict, payload: dict) -> dict:
            gemini_calls.append((url, headers, payload))
            return {
                "output_text": json.dumps(
                    {"results": [{"zone_id": "S-23", "vehicle_present": True}]}
                )
            }

        verifier = GeminiROIVerifier(
            api_key="fake-gemini-key",
            cooldown_seconds=60.0,
            http_post=fake_gemini_post,
        )
        app = create_app(
            telegram_bot=self.bot,
            gemini_verifier=verifier,
            db_path=Path(self._tmp_dir.name) / "gem_test.db",
        )
        client = TestClient(app)
        try:
            ver_res = client.post("/api/gemini/verify/sitabuldi-modi3")
            self.assertEqual(ver_res.status_code, 200)
            self.assertEqual(len(gemini_calls), 1)
            url, headers, payload = gemini_calls[0]
            self.assertTrue(url.endswith("/v1beta/interactions"))
            self.assertEqual(headers["Api-Revision"], "2026-05-20")
            self.assertEqual(payload["model"], "gemini-3.5-flash-lite")
            self.assertEqual(ver_res.json()["verified"].get("S-23"), True)

            # Cached Gemini override marks S-23 (driveway) blocked cleanly
            lane = client.get("/api/lanes/sitabuldi-modi3").json()["lane"]
            self.assertTrue(lane["driveway_blocked"])

            # Subsequent /api/lanes polls do not re-call Gemini during cooldown
            calls_after_first_pass = len(gemini_calls)
            client.get("/api/lanes")
            self.assertEqual(len(gemini_calls), calls_after_first_pass)
            sitabuldi_calls = [c for c in gemini_calls if "S-" in c[2]["input"][0]["text"]]
            self.assertEqual(len(sitabuldi_calls), 1)
            stats = client.get("/api/gemini/status").json()
            self.assertGreaterEqual(stats["local_opencv_checks"], 2)
            self.assertEqual(stats["gemini_api_calls"], calls_after_first_pass)
        finally:
            for feed in app.state.service.feeds.values():
                feed.close()

    def test_custom_zone_drawing_raw_frame_and_sqlite_persistence(self) -> None:
        raw_res = self.client.get("/api/lanes/sitabuldi-modi3/raw.jpg")
        self.assertEqual(raw_res.status_code, 200)
        self.assertEqual(raw_res.headers["content-type"], "image/jpeg")

        # Draw 2 custom spots + 1 house gate and submit a resident report
        save_res = self.client.post(
            "/api/lanes/sitabuldi-modi3/zones",
            json={
                "zones": [
                    {"zone_id": "Z-1", "zone_type": "4w", "x": 50, "y": 50, "w": 90, "h": 50},
                    {"zone_id": "Z-2", "zone_type": "2w", "x": 160, "y": 50, "w": 60, "h": 45},
                    {"zone_id": "Z-3", "zone_type": "driveway", "x": 250, "y": 50, "w": 90, "h": 50},
                ]
            },
        )
        self.assertEqual(save_res.status_code, 200)
        self.assertEqual(save_res.json()["count"], 3)

        self.client.post(
            "/api/report-driveway",
            json={"lane_id": "sitabuldi-modi3", "note": "Persisted gate test"},
        )

        # Simulate server restart pointing at the same SQLite database
        app2 = create_app(telegram_bot=self.bot, db_path=self.db_path)
        client2 = TestClient(app2)
        try:
            lane_after = client2.get("/api/lanes/sitabuldi-modi3").json()["lane"]
            self.assertEqual(lane_after["total_4w"], 1)
            self.assertEqual(lane_after["total_2w"], 1)

            reports_after = client2.get("/api/lanes").json()["reports"]
            self.assertTrue(any(r["note"] == "Persisted gate test" for r in reports_after))

            # Reset zones back to default 69 calibrated zones
            rst = client2.post("/api/lanes/sitabuldi-modi3/reset-zones")
            self.assertEqual(rst.status_code, 200)
            self.assertEqual(rst.json()["count"], 69)
        finally:
            for feed in app2.state.service.feeds.values():
                feed.close()


if __name__ == "__main__":
    unittest.main()
