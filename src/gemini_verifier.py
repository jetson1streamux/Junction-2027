"""Hybrid Gemini Vision ROI verifier for borderline parking bays and gate alerts.

Why hybrid instead of calling Gemini every 1 second per camera:
- Calling a cloud LLM every 1s on 10 cameras = 864,000 requests/day.
- Instead, OpenCV checks all ROIs locally on the edge (Raspberry Pi / CPU) at
  zero API cost, and calls Gemini only when:
  1. A bay's OpenCV texture score falls inside the uncertainty band (shadows/glare),
  2. A driveway gate watch triggers (double-checking before alerting wardens), or
  3. An operator manually requests a verification pass.
"""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Dict, List, Optional
import base64
import json
import os
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

from src.vision_detector import ParkingZone, ZoneStatus


GEMINI_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class GeminiROIVerifier:
    """Calls Gemini Interactions API on cropped/annotated uncertain ROIs with cooldown."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_GEMINI_MODEL,
        cooldown_seconds: float = 20.0,
        http_post: Optional[Callable[[str, dict, dict], dict]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.model = model
        self.cooldown_seconds = cooldown_seconds
        self._http_post = http_post or self._default_post
        self.auto_verify_enabled = True

        self.local_checks_count = 0
        self.gemini_calls_count = 0
        self._last_call_ts: Dict[str, float] = {}
        self._cached_overrides: Dict[str, Dict[str, bool]] = {}
        self.verification_log: List[Dict[str, str]] = []

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def configure(self, api_key: str, auto_verify: Optional[bool] = None) -> None:
        with self._lock:
            self.api_key = api_key.strip()
            if auto_verify is not None:
                self.auto_verify_enabled = auto_verify

    def record_local_check(self) -> None:
        with self._lock:
            self.local_checks_count += 1

    def get_cached_overrides(self, lane_id: str) -> Dict[str, bool]:
        with self._lock:
            return dict(self._cached_overrides.get(lane_id, {}))

    @staticmethod
    def find_uncertain_zones(
        zone_statuses: List[ZoneStatus],
        threshold: float,
        margin: float = 0.035,
        max_zones: int = 8,
    ) -> List[ZoneStatus]:
        """Selects driveway alerts and borderline OpenCV bays for Gemini tie-breaking."""
        flagged: List[ZoneStatus] = []
        for z in zone_statuses:
            if z.zone_type == "driveway" and z.occupied:
                flagged.append(z)
            elif abs(z.occupancy_score - threshold) <= margin:
                flagged.append(z)
        return flagged[:max_zones]

    @staticmethod
    def _default_post(url: str, headers: dict, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=12) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _draw_roi_boxes(frame_bgr: np.ndarray, zones: List[ParkingZone], target_ids: set[str]) -> np.ndarray:
        canvas = frame_bgr.copy()
        for z in zones:
            if z.zone_id not in target_ids:
                continue
            pts = np.array(z.polygon, dtype=np.int32)
            cv2.polylines(canvas, [pts], True, (0, 255, 255), 3)
            x, y = pts[0]
            cv2.putText(
                canvas,
                z.zone_id,
                (int(x) + 2, max(14, int(y) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        h, w = canvas.shape[:2]
        if w > 960:
            scale = 960 / float(w)
            canvas = cv2.resize(canvas, (960, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return canvas

    @staticmethod
    def _extract_output_text(response_json: dict) -> str:
        if isinstance(response_json.get("output_text"), str):
            return response_json["output_text"]
        outputs = response_json.get("outputs") or []
        for out in reversed(outputs):
            if isinstance(out, dict):
                if isinstance(out.get("text"), str):
                    return out["text"]
                for part in out.get("parts") or []:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        return part["text"]
        return ""

    def maybe_verify(
        self,
        lane_id: str,
        raw_frame_bgr: np.ndarray,
        zones: List[ParkingZone],
        target_zone_ids: List[str],
        force: bool = False,
    ) -> Optional[Dict[str, bool]]:
        """Runs Gemini ROI check if configured and cooldown allows (or force=True)."""
        if not target_zone_ids:
            return None

        now = time.monotonic()
        with self._lock:
            api_key = self.api_key
            enabled = self.auto_verify_enabled
            last_ts = self._last_call_ts.get(lane_id, 0.0)
            if not api_key:
                return None
            if not force and (not enabled or (now - last_ts) < self.cooldown_seconds):
                return None
            self._last_call_ts[lane_id] = now

        roi_img = self._draw_roi_boxes(raw_frame_bgr, zones, set(target_zone_ids))
        ok, buf = cv2.imencode(".jpg", roi_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None

        b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        prompt = (
            "Inspect only the yellow labeled ROI boxes in this parking camera frame: "
            + ", ".join(target_zone_ids)
            + ". For each zone_id, set vehicle_present=true if a car, SUV, or two-wheeler "
            "is parked/blocking inside that box, or false if the pavement is empty."
        )
        payload = {
            "model": self.model,
            "input": [
                {"type": "text", "text": prompt},
                {"type": "image", "data": b64, "mime_type": "image/jpeg"},
            ],
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": {
                    "type": "object",
                    "properties": {
                        "results": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "zone_id": {"type": "string"},
                                    "vehicle_present": {"type": "boolean"},
                                },
                                "required": ["zone_id", "vehicle_present"],
                            },
                        }
                    },
                    "required": ["results"],
                },
            },
        }
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Api-Revision": "2026-05-20",
        }

        overrides: Dict[str, bool] = {}
        status_note = "verified"
        try:
            res = self._http_post(GEMINI_INTERACTIONS_URL, headers, payload)
            text = self._extract_output_text(res)
            parsed = json.loads(text) if text else {}
            for item in parsed.get("results", []):
                zid = str(item.get("zone_id", ""))
                if zid in target_zone_ids and isinstance(item.get("vehicle_present"), bool):
                    overrides[zid] = item["vehicle_present"]
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            status_note = f"error: {exc}"

        with self._lock:
            self.gemini_calls_count += 1
            if overrides:
                self._cached_overrides.setdefault(lane_id, {}).update(overrides)
            self.verification_log.append(
                {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "lane_id": lane_id,
                    "zones": ", ".join(target_zone_ids),
                    "status": status_note,
                }
            )
            self.verification_log = self.verification_log[-12:]
        return overrides

    def stats(self) -> Dict[str, object]:
        with self._lock:
            total = max(1, self.local_checks_count)
            saved_pct = round((1.0 - (self.gemini_calls_count / float(total))) * 100.0, 1)
            return {
                "configured": bool(self.api_key),
                "auto_verify": self.auto_verify_enabled,
                "model": self.model,
                "local_opencv_checks": self.local_checks_count,
                "gemini_api_calls": self.gemini_calls_count,
                "api_calls_saved_pct": max(0.0, saved_pct),
                "logs": list(reversed(self.verification_log[-6:])),
            }
