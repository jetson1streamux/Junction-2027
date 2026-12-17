"""Real video and live RTSP stream loader for Nagpur parking corridors.

Supports:
1. Calibrated local MP4 street/parking feeds in data/videos/.
2. Live RTSP / HTTP camera streams (e.g. Raspberry Pi / IP CCTV sub-streams)
   using a non-blocking background capture thread with automatic reconnect.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import os
import threading
import time

import cv2
import numpy as np

from src.vision_detector import ParkingZone


ROOT_DIR = Path(__file__).resolve().parent.parent
VIDEO_DIR = ROOT_DIR / "data" / "videos"


@dataclass(frozen=True)
class NagpurLaneConfig:
    """Metadata and calibrated camera bays for a Nagpur parking corridor."""

    lane_id: str
    name_en: str
    name_mr: str
    name_hi: str
    corridor: str
    main_street: str
    distance_m: int
    walk_minutes: int
    lat: float
    lng: float
    video_file: str
    frame_width: int
    frame_height: int
    texture_threshold: float
    zones: List[ParkingZone]
    is_legal_nmc: bool = True


def _load_zones_from_json(json_path: Path) -> Tuple[str, int, int, float, List[ParkingZone]]:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    zones: List[ParkingZone] = []
    for item in raw["zones"]:
        x, y, w, h = int(item["x"]), int(item["y"]), int(item["w"]), int(item["h"])
        poly = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        zones.append(
            ParkingZone(
                zone_id=item["id"],
                zone_type=item["type"],
                polygon=poly,
                label=item["id"],
            )
        )
    return (
        raw["video"],
        int(raw["width"]),
        int(raw["height"]),
        float(raw.get("threshold", 0.165)),
        zones,
    )


def build_nagpur_lanes() -> Dict[str, NagpurLaneConfig]:
    """Loads calibrated real-video lane configurations for Sitabuldi, Dharampeth, and Sadar."""
    s_vid, s_w, s_h, s_th, s_zones = _load_zones_from_json(VIDEO_DIR / "zones_sitabuldi.json")
    d_vid, d_w, d_h, d_th, d_zones = _load_zones_from_json(VIDEO_DIR / "zones_dharampeth.json")
    r_vid, r_w, r_h, r_th, r_zones = _load_zones_from_json(VIDEO_DIR / "zones_sadar.json")

    return {
        "sitabuldi-modi3": NagpurLaneConfig(
            lane_id="sitabuldi-modi3",
            name_en="Modi Lane No. 3 (Sitabuldi)",
            name_mr="मोदी लेन क्र. ३ (सीताबर्डी)",
            name_hi="मोदी लेन नं. 3 (सीताबर्डी)",
            corridor="Sitabuldi",
            main_street="Sitabuldi Main Road / Variety Sq",
            distance_m=55,
            walk_minutes=2,
            lat=21.1436,
            lng=79.0806,
            video_file=s_vid,
            frame_width=s_w,
            frame_height=s_h,
            texture_threshold=s_th,
            zones=s_zones,
        ),
        "dharampeth-whc2": NagpurLaneConfig(
            lane_id="dharampeth-whc2",
            name_en="WHC By-Lane 2 (Dharampeth)",
            name_mr="डब्ल्यू.एच.सी. उप-गल्ली २ (धरमपेठ)",
            name_hi="डब्ल्यू.एच.सी. बाय-लेन 2 (धरमपेठ)",
            corridor="Dharampeth",
            main_street="West High Court Road",
            distance_m=45,
            walk_minutes=1,
            lat=21.1412,
            lng=79.0621,
            video_file=d_vid,
            frame_width=d_w,
            frame_height=d_h,
            texture_threshold=d_th,
            zones=d_zones,
        ),
        "sadar-residency": NagpurLaneConfig(
            lane_id="sadar-residency",
            name_en="Residency By-Lane (Sadar)",
            name_mr="रेसिडेन्सी उप-गल्ली (सदर)",
            name_hi="रेसीडेंसी बाय-लेन (सदर)",
            corridor="Sadar",
            main_street="Residency Road / Mount Road",
            distance_m=70,
            walk_minutes=2,
            lat=21.1587,
            lng=79.0785,
            video_file=r_vid,
            frame_width=r_w,
            frame_height=r_h,
            texture_threshold=r_th,
            zones=r_zones,
        ),
    }


def is_stream_url(source: str) -> bool:
    lower = source.strip().lower()
    return lower.startswith(("rtsp://", "rtsps://", "http://", "https://"))


class RealVideoFeed:
    """Thread-safe reader supporting looping MP4 files and live RTSP camera streams."""

    def __init__(
        self,
        video_path: Path,
        playback_speed: float = 1.0,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.video_path = video_path
        self.stream_url: Optional[str] = None
        self.is_live_stream = False
        self.playback_speed = playback_speed
        self.target_size = target_size
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None

        self._cap = cv2.VideoCapture(str(video_path))
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Could not open video file: {video_path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 24.0)
        self.total_frames = max(1, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        self._start_time = time.monotonic()
        self._last_frame_idx = -1
        self._last_frame: Optional[np.ndarray] = None

    def _fit_target(self, frame: np.ndarray) -> np.ndarray:
        if self.target_size and (frame.shape[1], frame.shape[0]) != self.target_size:
            return cv2.resize(frame, self.target_size, interpolation=cv2.INTER_AREA)
        return frame

    def read_frame(self, frame_index: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """Returns (BGR frame, frame_index) from live RTSP buffer or looping MP4."""
        with self._lock:
            if self.is_live_stream:
                if self._last_frame is not None:
                    return self._last_frame.copy(), self._last_frame_idx
                # Fallback black placeholder while RTSP handshake finishes
                w, h = self.target_size or (640, 440)
                placeholder = np.zeros((h, w, 3), dtype=np.uint8)
                cv2.putText(
                    placeholder,
                    "Connecting RTSP camera stream...",
                    (24, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (200, 220, 240),
                    2,
                )
                return placeholder, 0

            if frame_index is None:
                elapsed = time.monotonic() - self._start_time
                target_idx = int(elapsed * self.fps * self.playback_speed) % self.total_frames
            else:
                target_idx = int(frame_index) % self.total_frames

            if self._last_frame is not None and target_idx == self._last_frame_idx:
                return self._last_frame.copy(), target_idx

            self._cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                target_idx = 0
                if not ok or frame is None:
                    raise RuntimeError(f"Failed reading video frame from {self.video_path}")

            frame = self._fit_target(frame)
            self._last_frame_idx = target_idx
            self._last_frame = frame
            return frame.copy(), target_idx

    def _stop_live_thread(self) -> None:
        self._stop_event.set()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.5)
        self._reader_thread = None
        self._stop_event.clear()

    @staticmethod
    def _open_rtsp_capture(rtsp_url: str) -> cv2.VideoCapture:
        try:
            cap = cv2.VideoCapture(
                rtsp_url,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    2000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    2000,
                ],
            )
        except Exception:
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _live_reader_loop(self, rtsp_url: str) -> None:
        cap = self._open_rtsp_capture(rtsp_url)
        idx = 0
        while not self._stop_event.is_set():
            if not cap.isOpened():
                if self._stop_event.wait(1.0):
                    break
                cap.release()
                cap = self._open_rtsp_capture(rtsp_url)
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.2)
                continue
            fitted = self._fit_target(frame)
            idx += 1
            with self._lock:
                self._last_frame = fitted
                self._last_frame_idx = idx
            # Throttle RTSP sampling lightly on CPU to ~2 FPS
            time.sleep(0.05)
        cap.release()

    def set_rtsp_stream(self, rtsp_url: str) -> None:
        """Switches this lane feed to a live RTSP/HTTP camera stream."""
        clean = rtsp_url.strip()
        if not is_stream_url(clean):
            raise ValueError("Stream URL must start with rtsp://, rtsps://, http://, or https://")
        self._stop_live_thread()
        with self._lock:
            if self._cap.isOpened():
                self._cap.release()
            self.stream_url = clean
            self.is_live_stream = True
            self.total_frames = 1
            self._last_frame_idx = 0
            self._last_frame = None
        self._reader_thread = threading.Thread(
            target=self._live_reader_loop,
            args=(clean,),
            daemon=True,
        )
        self._reader_thread.start()

    def replace_video(self, new_video_path: Path) -> None:
        """Hot-swaps the active video source with a local MP4 file."""
        new_cap = cv2.VideoCapture(str(new_video_path))
        if not new_cap.isOpened():
            raise ValueError("Uploaded file is not a readable video")
        self._stop_live_thread()
        with self._lock:
            if self._cap.isOpened():
                self._cap.release()
            self.stream_url = None
            self.is_live_stream = False
            self._cap = new_cap
            self.video_path = new_video_path
            self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 24.0)
            self.total_frames = max(1, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
            self._start_time = time.monotonic()
            self._last_frame_idx = -1
            self._last_frame = None

    def close(self) -> None:
        self._stop_live_thread()
        with self._lock:
            if self._cap.isOpened():
                self._cap.release()


def get_env_rtsp_url(lane_id: str) -> str:
    env_map = {
        "sitabuldi-modi3": "RTSP_SITABULDI",
        "dharampeth-whc2": "RTSP_DHARAMPETH",
        "sadar-residency": "RTSP_SADAR",
    }
    key = env_map.get(lane_id, "")
    return os.getenv(key, "").strip() if key else ""
