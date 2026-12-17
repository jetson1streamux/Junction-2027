"""FastAPI application for LaneLink Nagpur (Real-Video OpenCV Analysis).

Exposes:
- /                 Zero-app mobile driver view (EN/MR/HI, map, voice, gate report)
- /dashboard        City Operations Console (real video feeds, alerts, Telegram Ops)
- /beacon/{id}      Street-corner 3-light entrance sign
- /poster/{id}      Printable shop/street QR poster
- /health           Production health check
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Literal, Optional
import tempfile
import threading

import cv2
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
import numpy as np
from pydantic import BaseModel

from src.gemini_verifier import GeminiROIVerifier
from src.storage import ParkingStorage
from src.telegram_bot import TelegramOpsBot
from src.video_feeds import (
    NagpurLaneConfig,
    RealVideoFeed,
    VIDEO_DIR,
    build_nagpur_lanes,
    get_env_rtsp_url,
)
from src.vision_detector import ParkingZone, SideLaneDetector, ViewMode, ZoneType


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

OverrideMode = Literal["auto", "force_open", "force_full"]


class AttendantOverrideRequest(BaseModel):
    lane_id: str
    mode: OverrideMode


class DrivewayReportRequest(BaseModel):
    lane_id: str
    note: str = "Vehicle blocking residential gate"


class DriverCheckinRequest(BaseModel):
    lane_id: str
    vehicle_type: Literal["2w", "4w"]
    action: Literal["parked", "left"]


class SeekRequest(BaseModel):
    frame_index: int


class TelegramConfigRequest(BaseModel):
    token: str
    chat_id: str


class RtspRequest(BaseModel):
    rtsp_url: str


class GeminiConfigRequest(BaseModel):
    api_key: str
    auto_verify: bool = True


class ZoneBoxInput(BaseModel):
    zone_id: str
    zone_type: ZoneType
    x: int
    y: int
    w: int
    h: int


class ZonesUpdateRequest(BaseModel):
    zones: List[ZoneBoxInput]


class LaneService:
    """Thread-safe coordinator running real video OpenCV detection, alerts, and Telegram Ops."""

    def __init__(
        self,
        telegram_bot: Optional[TelegramOpsBot] = None,
        gemini_verifier: Optional[GeminiROIVerifier] = None,
        db_path: Optional[Path] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.storage = ParkingStorage(db_path=db_path)
        self.lanes: Dict[str, NagpurLaneConfig] = build_nagpur_lanes()
        saved_zones = self.storage.load_all_custom_zones()
        self.lane_zones: Dict[str, List[ParkingZone]] = {
            lid: saved_zones.get(lid, list(cfg.zones))
            for lid, cfg in self.lanes.items()
        }
        self.feeds: Dict[str, RealVideoFeed] = {}
        for lid, cfg in self.lanes.items():
            feed = RealVideoFeed(
                VIDEO_DIR / cfg.video_file,
                target_size=(cfg.frame_width, cfg.frame_height),
            )
            rtsp_env = get_env_rtsp_url(lid)
            if rtsp_env:
                feed.set_rtsp_stream(rtsp_env)
            self.feeds[lid] = feed

        self.detector = SideLaneDetector()
        self.custom_detector = SideLaneDetector()
        self.custom_frames: Dict[str, np.ndarray] = {}
        self.custom_has_ref: Dict[str, bool] = {}
        self.pinned_frame_idx: Dict[str, Optional[int]] = {lid: None for lid in self.lanes}
        self.overrides: Dict[str, OverrideMode] = {lid: "auto" for lid in self.lanes}
        self.driver_deltas: Dict[str, Dict[str, int]] = {
            lid: {"2w": 0, "4w": 0} for lid in self.lanes
        }
        self.reports: List[Dict[str, str]] = list(reversed(self.storage.list_reports(20)))
        self.auto_alerts: List[Dict[str, str]] = list(reversed(self.storage.list_auto_alerts(20)))
        self.history: List[Dict[str, object]] = self.storage.list_kpi_history(20)
        self.telegram = telegram_bot or TelegramOpsBot()
        self.gemini = gemini_verifier or GeminiROIVerifier()

    def _record_auto_alert(self, lane_id: str, kind: str, message: str) -> None:
        with self._lock:
            # Avoid duplicate consecutive identical alerts
            if self.auto_alerts and self.auto_alerts[-1]["lane_id"] == lane_id and self.auto_alerts[-1]["kind"] == kind:
                return
            entry = {
                "id": f"CAM-{self.storage.count_auto_alerts() + 1:03d}",
                "lane_id": lane_id,
                "lane_name": self.lanes[lane_id].name_en,
                "kind": kind,
                "message": message,
                "time": datetime.now().strftime("%H:%M:%S"),
            }
            self.auto_alerts.append(entry)
            self.auto_alerts = self.auto_alerts[-20:]
        self.storage.add_auto_alert(entry)

    def evaluate_lane(
        self,
        lane_id: str,
        frame_index: Optional[int] = None,
        view_mode: ViewMode = "annotated",
    ):
        if lane_id not in self.lanes:
            raise KeyError(lane_id)

        with self._lock:
            cfg = self.lanes[lane_id]
            active_zones = list(self.lane_zones[lane_id])
            override = self.overrides[lane_id]
            custom_frame = self.custom_frames.get(lane_id)
            has_custom_ref = self.custom_has_ref.get(lane_id, False)
            deltas = dict(self.driver_deltas[lane_id])
            pinned_idx = self.pinned_frame_idx[lane_id] if frame_index is None else frame_index

        zone_overrides = self.gemini.get_cached_overrides(lane_id)
        if custom_frame is not None:
            raw_frame = custom_frame
            analysis, annotated = self.custom_detector.analyze_frame(
                lane_id,
                custom_frame,
                active_zones,
                use_reference=has_custom_ref,
                view_mode=view_mode,
                texture_threshold=cfg.texture_threshold,
                zone_overrides=zone_overrides,
            )
            source = "uploaded_photo"
            current_frame_idx = 0
            total_frames = 1
        else:
            raw_frame, current_frame_idx = self.feeds[lane_id].read_frame(frame_index=pinned_idx)
            analysis, annotated = self.detector.analyze_frame(
                lane_id,
                raw_frame,
                active_zones,
                use_reference=False,
                view_mode=view_mode,
                texture_threshold=cfg.texture_threshold,
                zone_overrides=zone_overrides,
            )
            if self.feeds[lane_id].is_live_stream:
                source = "rtsp_live"
            else:
                source = f"video:{self.feeds[lane_id].video_path.name}"
            total_frames = self.feeds[lane_id].total_frames

        self.gemini.record_local_check()
        if self.gemini.is_configured and override == "auto":
            uncertain = self.gemini.find_uncertain_zones(analysis.zones, cfg.texture_threshold)
            if uncertain:
                self.gemini.maybe_verify(
                    lane_id,
                    raw_frame,
                    active_zones,
                    [z.zone_id for z in uncertain],
                )

        if deltas["4w"] or deltas["2w"]:
            analysis.free_4w = max(0, min(analysis.total_4w, analysis.free_4w + deltas["4w"]))
            analysis.occupied_4w = analysis.total_4w - analysis.free_4w
            analysis.free_2w = max(0, min(analysis.total_2w, analysis.free_2w + deltas["2w"]))
            analysis.occupied_2w = analysis.total_2w - analysis.free_2w
            analysis.beacon_color = SideLaneDetector.compute_beacon_color(
                analysis.free_4w, analysis.total_4w, analysis.free_2w, analysis.total_2w
            )

        if override == "force_open":
            analysis.free_4w = max(1, analysis.total_4w - 1)
            analysis.occupied_4w = analysis.total_4w - analysis.free_4w
            analysis.free_2w = max(2, analysis.total_2w - 1)
            analysis.occupied_2w = analysis.total_2w - analysis.free_2w
            analysis.beacon_color = "GREEN"
            source = "guard_override"
        elif override == "force_full":
            analysis.free_4w = 0
            analysis.occupied_4w = analysis.total_4w
            analysis.free_2w = 0
            analysis.occupied_2w = analysis.total_2w
            analysis.beacon_color = "RED"
            source = "guard_override"

        # Generate real-time alerts from live video detections
        if analysis.driveway_blocked:
            msg = f"Gate Alert: Vehicle blocking driveway watch zone in {cfg.name_en}."
            self._record_auto_alert(lane_id, "GATE_BLOCKED", msg)
            self.telegram.notify_if_changed(f"{lane_id}:gate", "BLOCKED", msg)
        else:
            self.telegram.notify_if_changed(f"{lane_id}:gate", "CLEAR", "")

        if analysis.beacon_color == "RED":
            msg = f"Capacity Alert: {cfg.name_en} is FULL. Redirect drivers to nearby lanes."
            self._record_auto_alert(lane_id, "LANE_FULL", msg)
            self.telegram.notify_if_changed(f"{lane_id}:cap", "RED", msg)
        else:
            self.telegram.notify_if_changed(f"{lane_id}:cap", "CLEAR", "")

        return cfg, analysis, annotated, source, override, current_frame_idx, total_frames

    def list_lanes_payload(self) -> Dict[str, object]:
        items = []
        kerb_occ_sum = 0
        kerb_cap_sum = 0
        side_occ_sum = 0
        side_cap_sum = 0
        cv_driveway_alerts = 0

        for lane_id in self.lanes:
            cfg, analysis, _, source, override, frame_idx, total_frames = self.evaluate_lane(lane_id)
            kerb_occ_sum += analysis.main_kerb_occupied
            kerb_cap_sum += analysis.main_kerb_capacity
            side_occ_sum += analysis.occupied_4w + analysis.occupied_2w
            side_cap_sum += analysis.total_4w + analysis.total_2w
            if analysis.driveway_blocked:
                cv_driveway_alerts += 1

            items.append(
                {
                    "lane_id": cfg.lane_id,
                    "name": {
                        "en": cfg.name_en,
                        "mr": cfg.name_mr,
                        "hi": cfg.name_hi,
                    },
                    "corridor": cfg.corridor,
                    "main_street": cfg.main_street,
                    "distance_m": cfg.distance_m,
                    "walk_minutes": cfg.walk_minutes,
                    "lat": cfg.lat,
                    "lng": cfg.lng,
                    "is_legal_nmc": cfg.is_legal_nmc,
                    "free_4w": analysis.free_4w,
                    "total_4w": analysis.total_4w,
                    "free_2w": analysis.free_2w,
                    "total_2w": analysis.total_2w,
                    "driveway_blocked": analysis.driveway_blocked,
                    "main_kerb_occupied": analysis.main_kerb_occupied,
                    "main_kerb_capacity": analysis.main_kerb_capacity,
                    "beacon_color": analysis.beacon_color,
                    "processing_ms": analysis.processing_ms,
                    "binary_bits": analysis.binary_bits,
                    "source": source,
                    "override_mode": override,
                    "frame_index": frame_idx,
                    "total_frames": total_frames,
                }
            )

        kerb_pct = round((kerb_occ_sum / kerb_cap_sum) * 100) if kerb_cap_sum else 0
        side_pct = round((side_occ_sum / side_cap_sum) * 100) if side_cap_sum else 0
        total_free_spots = sum(it["free_4w"] + it["free_2w"] for it in items)
        avg_ms = round(sum(it["processing_ms"] for it in items) / max(1, len(items)), 2)
        est_search_min = round(2.0 + (kerb_pct / 100.0) * 4.5, 1)

        now_label = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            recent_reports = list(reversed(self.reports[-8:]))
            recent_auto = list(reversed(self.auto_alerts[-8:]))
            self.history.append(
                {
                    "time": now_label,
                    "main_kerb_pct": kerb_pct,
                    "side_util_pct": side_pct,
                }
            )
            self.history = self.history[-20:]
            history_copy = list(self.history)
        self.storage.add_kpi_snapshot(now_label, kerb_pct, side_pct)

        return {
            "timestamp": now_label,
            "lanes": items,
            "kpis": {
                "main_kerb_occupied": kerb_occ_sum,
                "main_kerb_capacity": kerb_cap_sum,
                "main_kerb_occupancy_pct": kerb_pct,
                "total_free_spots": total_free_spots,
                "side_lane_utilization_pct": side_pct,
                "avg_search_time_min": est_search_min,
                "active_driveway_alerts": cv_driveway_alerts + len(recent_reports),
                "avg_processing_ms": avg_ms,
                "capture_fps": 1,
            },
            "history": history_copy,
            "reports": recent_reports,
            "auto_alerts": recent_auto,
        }

    def set_override(self, lane_id: str, mode: OverrideMode) -> None:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        with self._lock:
            self.overrides[lane_id] = mode

    def seek_lane(self, lane_id: str, frame_index: Optional[int]) -> None:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        with self._lock:
            self.pinned_frame_idx[lane_id] = frame_index

    def record_driver_checkin(
        self,
        lane_id: str,
        vehicle_type: Literal["2w", "4w"],
        action: Literal["parked", "left"],
    ) -> Dict[str, int]:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        step = -1 if action == "parked" else 1
        with self._lock:
            self.driver_deltas[lane_id][vehicle_type] = max(
                -6, min(6, self.driver_deltas[lane_id][vehicle_type] + step)
            )
            return dict(self.driver_deltas[lane_id])

    def add_driveway_report(self, lane_id: str, note: str) -> Dict[str, str]:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        clean_note = note.strip() or "Blocked residential gate reported"
        with self._lock:
            entry = {
                "id": f"REP-{self.storage.count_reports() + 1:03d}",
                "lane_id": lane_id,
                "lane_name": self.lanes[lane_id].name_en,
                "note": clean_note,
                "time": datetime.now().strftime("%H:%M:%S"),
                "status": "Dispatched to traffic warden",
            }
            self.reports.append(entry)
        self.storage.add_report(entry)
        self.telegram.send_message(
            f"Resident Gate Report ({entry['id']}) at {entry['lane_name']}: {clean_note}"
        )
        return entry

    def _decode_and_resize(self, lane_id: str, image_bytes: bytes) -> np.ndarray:
        cfg = self.lanes[lane_id]
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image file")
        return cv2.resize(img, (cfg.frame_width, cfg.frame_height), interpolation=cv2.INTER_AREA)

    def set_custom_frame(self, lane_id: str, image_bytes: bytes) -> None:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        frame = self._decode_and_resize(lane_id, image_bytes)
        with self._lock:
            self.custom_frames[lane_id] = frame

    def set_custom_reference(self, lane_id: str, image_bytes: bytes) -> None:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        frame = self._decode_and_resize(lane_id, image_bytes)
        with self._lock:
            self.custom_detector.set_reference_frame(lane_id, frame)
            self.custom_has_ref[lane_id] = True

    def set_custom_video(self, lane_id: str, video_bytes: bytes, suffix: str = ".mp4") -> None:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(video_bytes)
        tmp.close()
        self.feeds[lane_id].replace_video(Path(tmp.name))
        with self._lock:
            self.custom_frames.pop(lane_id, None)
            self.pinned_frame_idx[lane_id] = None

    def set_rtsp_stream(self, lane_id: str, rtsp_url: str) -> None:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        self.feeds[lane_id].set_rtsp_stream(rtsp_url)
        with self._lock:
            self.custom_frames.pop(lane_id, None)
            self.pinned_frame_idx[lane_id] = None

    def verify_lane_with_gemini(self, lane_id: str) -> Dict[str, object]:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        with self._lock:
            cfg = self.lanes[lane_id]
            active_zones = list(self.lane_zones[lane_id])
            custom_frame = self.custom_frames.get(lane_id)
            pinned = self.pinned_frame_idx[lane_id]
        raw_frame = custom_frame if custom_frame is not None else self.feeds[lane_id].read_frame(frame_index=pinned)[0]
        analysis, _ = self.detector.analyze_frame(
            lane_id,
            raw_frame,
            active_zones,
            use_reference=False,
            texture_threshold=cfg.texture_threshold,
        )
        targets = self.gemini.find_uncertain_zones(analysis.zones, cfg.texture_threshold)
        if not targets:
            targets = analysis.zones[:6]
        result = self.gemini.maybe_verify(
            lane_id,
            raw_frame,
            active_zones,
            [z.zone_id for z in targets],
            force=True,
        )
        return {"verified": result or {}, "targets": [z.zone_id for z in targets]}

    def get_raw_frame(self, lane_id: str) -> np.ndarray:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        with self._lock:
            custom_frame = self.custom_frames.get(lane_id)
            pinned = self.pinned_frame_idx[lane_id]
        if custom_frame is not None:
            return custom_frame.copy()
        return self.feeds[lane_id].read_frame(frame_index=pinned)[0]

    def get_zones_info(self, lane_id: str) -> Dict[str, object]:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        with self._lock:
            cfg = self.lanes[lane_id]
            zones = list(self.lane_zones[lane_id])
        serialized = []
        for z in zones:
            xs = [p[0] for p in z.polygon]
            ys = [p[1] for p in z.polygon]
            x, y = min(xs), min(ys)
            serialized.append(
                {
                    "zone_id": z.zone_id,
                    "zone_type": z.zone_type,
                    "x": x,
                    "y": y,
                    "w": max(1, max(xs) - x),
                    "h": max(1, max(ys) - y),
                }
            )
        return {
            "lane_id": lane_id,
            "frame_width": cfg.frame_width,
            "frame_height": cfg.frame_height,
            "zones": serialized,
        }

    def set_custom_zones(self, lane_id: str, boxes: List[ZoneBoxInput]) -> int:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        if not boxes:
            raise ValueError("Provide at least one zone box")
        cfg = self.lanes[lane_id]
        new_zones: List[ParkingZone] = []
        for box in boxes:
            x1 = max(0, min(cfg.frame_width - 4, box.x))
            y1 = max(0, min(cfg.frame_height - 4, box.y))
            w = max(8, min(cfg.frame_width - x1, box.w))
            h = max(8, min(cfg.frame_height - y1, box.h))
            poly = [(x1, y1), (x1 + w, y1), (x1 + w, y1 + h), (x1, y1 + h)]
            new_zones.append(
                ParkingZone(
                    zone_id=box.zone_id,
                    zone_type=box.zone_type,
                    polygon=poly,
                    label=box.zone_id,
                )
            )
        with self._lock:
            self.lane_zones[lane_id] = new_zones
        self.storage.save_custom_zones(lane_id, new_zones)
        return len(new_zones)

    def reset_zones(self, lane_id: str) -> int:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        with self._lock:
            defaults = list(self.lanes[lane_id].zones)
            self.lane_zones[lane_id] = defaults
        self.storage.delete_custom_zones(lane_id)
        return len(defaults)

    def reset_to_video(self, lane_id: str) -> None:
        if lane_id not in self.lanes:
            raise KeyError(lane_id)
        cfg = self.lanes[lane_id]
        default_path = VIDEO_DIR / cfg.video_file
        if self.feeds[lane_id].is_live_stream or self.feeds[lane_id].video_path != default_path:
            self.feeds[lane_id].replace_video(default_path)
        with self._lock:
            self.custom_frames.pop(lane_id, None)
            self.custom_has_ref.pop(lane_id, None)
            self.pinned_frame_idx[lane_id] = None
            self.custom_detector.clear_reference_frame(lane_id)


def _encode_qr_png(target_url: str) -> bytes:
    encoder = cv2.QRCodeEncoder_create()
    qr_matrix = encoder.encode(target_url)
    qr_large = cv2.resize(qr_matrix, (260, 260), interpolation=cv2.INTER_NEAREST)
    qr_padded = cv2.copyMakeBorder(qr_large, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    ok, buffer = cv2.imencode(".png", qr_padded)
    if not ok:
        raise RuntimeError("QR encoding failed")
    return buffer.tobytes()


def create_app(
    telegram_bot: Optional[TelegramOpsBot] = None,
    gemini_verifier: Optional[GeminiROIVerifier] = None,
    db_path: Optional[Path] = None,
) -> FastAPI:
    app = FastAPI(title="LaneLink Nagpur — Smart Side-Lane Parking")
    service = LaneService(
        telegram_bot=telegram_bot,
        gemini_verifier=gemini_verifier,
        db_path=db_path,
    )
    app.state.service = service

    @app.get("/health")
    def health_check():
        return {"status": "ok", "lanes": len(service.lanes), "mode": "real_video"}

    @app.get("/")
    def driver_home() -> FileResponse:
        return FileResponse(STATIC_DIR / "driver.html")

    @app.get("/manifest.webmanifest")
    def pwa_manifest():
        return Response(
            content=(
                '{"name":"Nagpur Side-Lane Parking","short_name":"NagpurPark",'
                '"start_url":"/","display":"standalone","background_color":"#f1f5f9",'
                '"theme_color":"#0f766e","icons":['
                '{"src":"/icon.png?size=192","sizes":"192x192","type":"image/png"},'
                '{"src":"/icon.png?size=512","sizes":"512x512","type":"image/png"}]}'
            ),
            media_type="application/manifest+json",
        )

    @app.get("/icon.png")
    def pwa_icon(size: int = 192) -> Response:
        dim = 512 if size >= 512 else 192
        canvas = np.full((dim, dim, 3), (110, 118, 15), dtype=np.uint8)  # BGR teal #0f766e
        scale = dim / 192.0
        cv2.putText(
            canvas,
            "P",
            (int(54 * scale), int(142 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            4.2 * scale,
            (255, 255, 255),
            max(4, int(14 * scale)),
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".png", canvas)
        if not ok:
            raise HTTPException(status_code=500, detail="Icon generation failed")
        return Response(content=buf.tobytes(), media_type="image/png")

    @app.get("/sw.js")
    def service_worker():
        sw_code = (
            "const CACHE='np-parking-v1';"
            "const ASSETS=['/','/manifest.webmanifest','/icon.png'];"
            "self.addEventListener('install',e=>{e.waitUntil(caches.open(CACHE).then(c=>c.addAll(ASSETS)));self.skipWaiting();});"
            "self.addEventListener('activate',e=>{e.waitUntil(self.clients.claim());});"
            "self.addEventListener('fetch',e=>{"
            "if(e.request.method!=='GET')return;"
            "if(e.request.url.includes('/api/')){"
            "e.respondWith(fetch(e.request).catch(()=>caches.match(e.request)));"
            "return;}"
            "e.respondWith(fetch(e.request).then(r=>{const c=r.clone();caches.open(CACHE).then(ca=>ca.put(e.request,c));return r;}).catch(()=>caches.match(e.request)));"
            "});"
        )
        return Response(content=sw_code, media_type="application/javascript")

    @app.get("/dashboard")
    def nmc_dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "dashboard.html")

    @app.get("/cameras")
    def cameras_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "cameras.html")

    @app.get("/alerts")
    def alerts_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "alerts.html")

    @app.get("/hardware")
    @app.get("/architecture")
    def hardware_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "hardware.html")

    @app.get("/beacon/{lane_id}")
    def beacon_view(lane_id: str) -> FileResponse:
        if lane_id not in service.lanes:
            raise HTTPException(status_code=404, detail="Unknown lane")
        return FileResponse(STATIC_DIR / "beacon.html")

    @app.get("/poster/{lane_id}")
    def poster_view(lane_id: str) -> FileResponse:
        if lane_id not in service.lanes:
            raise HTTPException(status_code=404, detail="Unknown lane")
        return FileResponse(STATIC_DIR / "poster.html")

    @app.get("/api/lanes")
    def get_lanes():
        return service.list_lanes_payload()

    @app.get("/api/lanes/{lane_id}")
    def get_single_lane(lane_id: str):
        payload = service.list_lanes_payload()
        for lane in payload["lanes"]:
            if lane["lane_id"] == lane_id:
                return {"lane": lane, "timestamp": payload["timestamp"]}
        raise HTTPException(status_code=404, detail="Unknown lane")

    @app.get("/api/lanes/{lane_id}/frame.jpg")
    def get_lane_frame(lane_id: str, mode: ViewMode = "annotated") -> Response:
        try:
            _, _, annotated, _, _, _, _ = service.evaluate_lane(lane_id, view_mode=mode)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        ok, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise HTTPException(status_code=500, detail="Frame encoding failed")
        return Response(
            content=buffer.tobytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/lanes/{lane_id}/raw.jpg")
    def get_lane_raw_frame(lane_id: str) -> Response:
        try:
            raw = service.get_raw_frame(lane_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        ok, buffer = cv2.imencode(".jpg", raw, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise HTTPException(status_code=500, detail="Frame encoding failed")
        return Response(
            content=buffer.tobytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/lanes/{lane_id}/zones")
    def get_lane_zones(lane_id: str):
        try:
            return service.get_zones_info(lane_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")

    @app.post("/api/lanes/{lane_id}/zones")
    def update_lane_zones(lane_id: str, req: ZonesUpdateRequest):
        try:
            count = service.set_custom_zones(lane_id, req.zones)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "lane_id": lane_id, "count": count}

    @app.post("/api/lanes/{lane_id}/reset-zones")
    def reset_lane_zones(lane_id: str):
        try:
            count = service.reset_zones(lane_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        return {"ok": True, "lane_id": lane_id, "count": count}

    @app.get("/api/lanes/{lane_id}/qr.png")
    def get_lane_qr(lane_id: str, request: Request) -> Response:
        if lane_id not in service.lanes:
            raise HTTPException(status_code=404, detail="Unknown lane")
        base_url = str(request.base_url).rstrip("/")
        target_url = f"{base_url}/?lane={lane_id}"
        return Response(content=_encode_qr_png(target_url), media_type="image/png")

    @app.post("/api/lanes/{lane_id}/seek")
    def seek_lane_frame(lane_id: str, req: SeekRequest):
        try:
            service.seek_lane(lane_id, req.frame_index if req.frame_index >= 0 else None)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        return {"ok": True, "lane_id": lane_id, "frame_index": req.frame_index}

    @app.post("/api/lanes/{lane_id}/upload-frame")
    async def upload_lane_frame(lane_id: str, file: UploadFile = File(...)):
        try:
            content = await file.read()
            suffix = Path(file.filename or "").suffix.lower()
            if suffix in (".mp4", ".avi", ".mov", ".webm", ".mkv"):
                service.set_custom_video(lane_id, content, suffix=suffix)
                return {"ok": True, "lane_id": lane_id, "mode": "uploaded_video"}
            service.set_custom_frame(lane_id, content)
            return {"ok": True, "lane_id": lane_id, "mode": "uploaded_photo"}
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/lanes/{lane_id}/set-reference")
    async def upload_lane_reference(lane_id: str, file: UploadFile = File(...)):
        try:
            content = await file.read()
            service.set_custom_reference(lane_id, content)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "lane_id": lane_id, "reference_set": True}

    @app.post("/api/lanes/{lane_id}/reset-video")
    @app.post("/api/lanes/{lane_id}/reset-sim")
    def reset_lane_video(lane_id: str):
        try:
            service.reset_to_video(lane_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        return {"ok": True, "lane_id": lane_id, "mode": "real_video"}

    @app.post("/api/lanes/{lane_id}/set-rtsp")
    def set_lane_rtsp(lane_id: str, req: RtspRequest):
        try:
            service.set_rtsp_stream(lane_id, req.rtsp_url)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "lane_id": lane_id, "mode": "rtsp_live"}

    @app.get("/api/gemini/status")
    def gemini_status():
        return service.gemini.stats()

    @app.post("/api/gemini/config")
    def gemini_configure(req: GeminiConfigRequest):
        service.gemini.configure(req.api_key, req.auto_verify)
        return {"ok": True, **service.gemini.stats()}

    @app.post("/api/gemini/verify/{lane_id}")
    def gemini_verify_now(lane_id: str):
        if not service.gemini.is_configured:
            raise HTTPException(status_code=400, detail="Configure GEMINI_API_KEY first")
        try:
            out = service.verify_lane_with_gemini(lane_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        return {"ok": True, "lane_id": lane_id, **out, "stats": service.gemini.stats()}

    @app.post("/api/driver-checkin")
    def driver_checkin(req: DriverCheckinRequest):
        try:
            deltas = service.record_driver_checkin(req.lane_id, req.vehicle_type, req.action)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        return {"ok": True, "lane_id": req.lane_id, "deltas": deltas}

    @app.post("/api/attendant-override")
    def update_override(req: AttendantOverrideRequest):
        try:
            service.set_override(req.lane_id, req.mode)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        return {"ok": True, "lane_id": req.lane_id, "mode": req.mode}

    @app.post("/api/report-driveway")
    def report_driveway(req: DrivewayReportRequest):
        try:
            entry = service.add_driveway_report(req.lane_id, req.note)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown lane")
        return {"ok": True, "report": entry}

    @app.get("/api/telegram/status")
    def telegram_status():
        return {
            "configured": service.telegram.is_configured,
            "alerts": list(reversed(service.telegram.alert_history[-10:])),
        }

    @app.post("/api/telegram/config")
    def telegram_configure(req: TelegramConfigRequest):
        service.telegram.configure(req.token, req.chat_id)
        return {"ok": True, "configured": service.telegram.is_configured}

    @app.post("/api/telegram/test")
    def telegram_test():
        entry = service.telegram.send_message(
            "LaneLink Nagpur Ops Bot connected! You will receive live gate-block & full-lane alerts here."
        )
        return {"ok": True, "entry": entry}

    @app.post("/api/telegram/sync")
    def telegram_sync():
        count = service.telegram.poll_updates_once(service)
        return {"ok": True, "processed": count}

    @app.post("/api/telegram/webhook")
    async def telegram_webhook(request: Request):
        update = await request.json()
        msg = update.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        text = msg.get("text", "")
        if text and chat_id:
            reply = service.telegram.handle_command(service, text)
            service.telegram.send_message(reply, chat_id=chat_id)
            return {"ok": True, "reply": reply}
        return {"ok": True, "reply": None}

    return app


app = create_app()
