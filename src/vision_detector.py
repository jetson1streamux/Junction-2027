"""OpenCV occupancy detector for real street and parking-lot camera feeds.

Supports:
1. Adaptive threshold + morphological texture density for real CCTV videos
   (no empty-lot reference image required).
2. Reference-frame comparison + Canny edges when a user uploads a custom
   empty-road baseline image.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple
import time
import cv2
import numpy as np


ZoneType = Literal["4w", "2w", "driveway", "main_kerb"]
BeaconColor = Literal["GREEN", "AMBER", "RED"]
ViewMode = Literal["annotated", "edges"]


@dataclass(frozen=True)
class ParkingZone:
    """Represents a calibrated bay or watch zone inside a camera frame."""

    zone_id: str
    zone_type: ZoneType
    polygon: List[Tuple[int, int]]
    label: str = ""


@dataclass
class ZoneStatus:
    """Detection result for an individual parking bay or watch zone."""

    zone_id: str
    zone_type: ZoneType
    occupied: bool
    confidence: float
    occupancy_score: float


@dataclass
class LaneAnalysis:
    """Aggregated occupancy, corner-sign state, and alerts for a lane."""

    lane_id: str
    total_4w: int
    free_4w: int
    occupied_4w: int
    total_2w: int
    free_2w: int
    occupied_2w: int
    driveway_blocked: bool
    main_kerb_occupied: int
    main_kerb_capacity: int
    beacon_color: BeaconColor
    processing_ms: float = 0.0
    binary_bits: str = ""
    zones: List[ZoneStatus] = field(default_factory=list)


class SideLaneDetector:
    """Detects parking occupancy using OpenCV on real CCTV or uploaded frames."""

    def __init__(
        self,
        texture_threshold: float = 0.165,
        edge_threshold: float = 0.055,
        diff_threshold: float = 16.0,
        combined_threshold: float = 0.48,
    ) -> None:
        self.texture_threshold = texture_threshold
        self.edge_threshold = edge_threshold
        self.diff_threshold = diff_threshold
        self.combined_threshold = combined_threshold
        self._reference_grays: Dict[str, np.ndarray] = {}

    def set_reference_frame(self, lane_id: str, empty_frame_bgr: np.ndarray) -> None:
        """Stores a blurred grayscale empty-lane reference for background diffing."""
        gray = cv2.cvtColor(empty_frame_bgr, cv2.COLOR_BGR2GRAY)
        self._reference_grays[lane_id] = cv2.GaussianBlur(gray, (7, 7), 0)

    def clear_reference_frame(self, lane_id: str) -> None:
        """Removes a stored reference frame for a lane."""
        self._reference_grays.pop(lane_id, None)

    @staticmethod
    def _build_adaptive_mask(gray: np.ndarray) -> np.ndarray:
        """Applies adaptive thresholding + median blur + dilation to highlight vehicle detail."""
        blur = cv2.GaussianBlur(gray, (3, 3), 1)
        thresh = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            25,
            16,
        )
        median = cv2.medianBlur(thresh, 5)
        kernel = np.ones((3, 3), np.uint8)
        return cv2.dilate(median, kernel, iterations=1)

    @staticmethod
    def _polygon_bounds(polygon: List[Tuple[int, int]], width: int, height: int) -> Tuple[int, int, int, int]:
        xs = [p[0] for p in polygon]
        ys = [p[1] for p in polygon]
        x1 = max(0, min(xs))
        y1 = max(0, min(ys))
        x2 = min(width, max(xs))
        y2 = min(height, max(ys))
        return x1, y1, x2, y2

    @staticmethod
    def compute_beacon_color(free_4w: int, total_4w: int, free_2w: int, total_2w: int) -> BeaconColor:
        total = total_4w + total_2w
        free = free_4w + free_2w
        if total == 0 or free == 0:
            return "RED"
        ratio = free / total
        if ratio >= 0.15:
            return "GREEN"
        return "AMBER"

    def analyze_frame(
        self,
        lane_id: str,
        frame_bgr: np.ndarray,
        zones: List[ParkingZone],
        use_reference: bool = False,
        view_mode: ViewMode = "annotated",
        texture_threshold: Optional[float] = None,
        zone_overrides: Optional[Dict[str, bool]] = None,
    ) -> Tuple[LaneAnalysis, np.ndarray]:
        """Analyzes a real video or uploaded frame and returns counts + annotated image."""
        t_start = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        adaptive_dil = self._build_adaptive_mask(gray)
        thresh = self.texture_threshold if texture_threshold is None else texture_threshold

        ref_gray = self._reference_grays.get(lane_id) if use_reference else None
        blurred_ref_target = cv2.GaussianBlur(gray, (7, 7), 0) if ref_gray is not None else None
        edges = cv2.Canny(blurred_ref_target, 50, 140) if ref_gray is not None else None

        if view_mode == "edges":
            annotated = cv2.cvtColor(adaptive_dil, cv2.COLOR_GRAY2BGR)
            if ref_gray is not None and blurred_ref_target is not None and ref_gray.shape == blurred_ref_target.shape:
                diff = cv2.absdiff(blurred_ref_target, ref_gray)
                diff_heat = cv2.applyColorMap(cv2.min(diff * 3, 255), cv2.COLORMAP_INFERNO)
                annotated = cv2.addWeighted(diff_heat, 0.55, annotated, 0.85, 0)
        else:
            annotated = frame_bgr.copy()

        zone_results: List[ZoneStatus] = []
        counts = {
            "4w_total": 0,
            "4w_occ": 0,
            "2w_total": 0,
            "2w_occ": 0,
            "kerb_total": 0,
            "kerb_occ": 0,
        }
        driveway_blocked = False
        detailed_labels = len(zones) <= 30

        for zone in zones:
            x1, y1, x2, y2 = self._polygon_bounds(zone.polygon, w, h)
            box_area = max(1, (x2 - x1) * (y2 - y1))

            if ref_gray is not None and blurred_ref_target is not None and edges is not None and ref_gray.shape == gray.shape:
                crop_diff = cv2.absdiff(blurred_ref_target[y1:y2, x1:x2], ref_gray[y1:y2, x1:x2])
                mean_diff = float(np.mean(crop_diff))
                diff_norm = min(1.0, mean_diff / (self.diff_threshold * 2.0))
                edge_ratio = float(cv2.countNonZero(edges[y1:y2, x1:x2])) / float(box_area)
                edge_norm = min(1.0, edge_ratio / (self.edge_threshold * 2.0))
                score = 0.55 * diff_norm + 0.45 * edge_norm
                occupied = score >= self.combined_threshold
                confidence = round(min(0.99, 0.55 + abs(score - self.combined_threshold) * 0.9), 2)
            else:
                crop = adaptive_dil[y1:y2, x1:x2]
                ratio = float(cv2.countNonZero(crop)) / float(box_area)
                score = ratio
                occupied = ratio >= thresh
                confidence = round(min(0.99, 0.60 + abs(ratio - thresh) * 2.2), 2)

            if zone_overrides and zone.zone_id in zone_overrides:
                occupied = bool(zone_overrides[zone.zone_id])
                confidence = 0.96

            zone_results.append(
                ZoneStatus(
                    zone_id=zone.zone_id,
                    zone_type=zone.zone_type,
                    occupied=occupied,
                    confidence=confidence,
                    occupancy_score=round(score, 3),
                )
            )

            if zone.zone_type == "4w":
                counts["4w_total"] += 1
                counts["4w_occ"] += int(occupied)
            elif zone.zone_type == "2w":
                counts["2w_total"] += 1
                counts["2w_occ"] += int(occupied)
            elif zone.zone_type == "main_kerb":
                counts["kerb_total"] += 1
                counts["kerb_occ"] += int(occupied)
            elif zone.zone_type == "driveway" and occupied:
                driveway_blocked = True

            self._draw_zone_overlay(annotated, zone, occupied, detailed_labels=detailed_labels)

        free_4w = counts["4w_total"] - counts["4w_occ"]
        free_2w = counts["2w_total"] - counts["2w_occ"]
        beacon = self.compute_beacon_color(free_4w, counts["4w_total"], free_2w, counts["2w_total"])
        binary_bits = "".join(
            "1" if z.occupied else "0" for z in zone_results if z.zone_type in ("4w", "2w")
        )
        processing_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        analysis = LaneAnalysis(
            lane_id=lane_id,
            total_4w=counts["4w_total"],
            free_4w=free_4w,
            occupied_4w=counts["4w_occ"],
            total_2w=counts["2w_total"],
            free_2w=free_2w,
            occupied_2w=counts["2w_occ"],
            driveway_blocked=driveway_blocked,
            main_kerb_occupied=counts["kerb_occ"],
            main_kerb_capacity=counts["kerb_total"],
            beacon_color=beacon,
            processing_ms=processing_ms,
            binary_bits=binary_bits,
            zones=zone_results,
        )

        # Normalize output preview width for crisp fast streaming while drawing sharp HUD
        target_w = 880
        if w != target_w:
            scale = target_w / float(w)
            annotated = cv2.resize(
                annotated,
                (target_w, max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        self._draw_hud(annotated, analysis)
        return analysis, annotated

    @staticmethod
    def _draw_zone_overlay(
        image: np.ndarray,
        zone: ParkingZone,
        occupied: bool,
        detailed_labels: bool = True,
    ) -> None:
        pts = np.array(zone.polygon, dtype=np.int32)
        if zone.zone_type == "driveway":
            color = (0, 0, 240) if occupied else (0, 165, 255)
            tag = "GATE BLOCKED" if occupied else "GATE WATCH"
            thickness = 3
        elif zone.zone_type == "main_kerb":
            color = (35, 65, 235) if occupied else (180, 190, 200)
            tag = "ROAD CAR" if occupied else "ROAD FREE"
            thickness = 2
        else:
            color = (45, 65, 225) if occupied else (38, 195, 95)
            kind = "CAR" if zone.zone_type == "4w" else "BIKE"
            tag = f"{kind} FULL" if occupied else "OPEN"
            thickness = 2 if not occupied else 1

        if not occupied or zone.zone_type == "driveway":
            overlay = image.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.22, image, 0.78, 0, image)

        cv2.polylines(image, [pts], isClosed=True, color=color, thickness=thickness)

        if detailed_labels or zone.zone_type == "driveway" or (not occupied and zone.zone_type in ("4w", "2w")):
            x, y = pts[0]
            if detailed_labels or zone.zone_type == "driveway":
                cv2.putText(
                    image,
                    tag,
                    (int(x) + 3, int(y) + 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42 if zone.zone_type == "driveway" else 0.35,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

    @staticmethod
    def _draw_hud(image: np.ndarray, analysis: LaneAnalysis) -> None:
        beacon_bgr = {
            "GREEN": (60, 200, 80),
            "AMBER": (0, 185, 255),
            "RED": (50, 50, 235),
        }[analysis.beacon_color]
        status_text = {"GREEN": "SPOTS OPEN", "AMBER": "FILLING UP", "RED": "LANE FULL"}[
            analysis.beacon_color
        ]

        cv2.rectangle(image, (10, 10), (460, 68), (15, 23, 42), -1)
        cv2.rectangle(image, (10, 10), (460, 68), beacon_bgr, 2)
        cv2.circle(image, (30, 39), 10, beacon_bgr, -1)

        line1 = f"{status_text}  |  Cars Free: {analysis.free_4w}/{analysis.total_4w}  |  Bikes Free: {analysis.free_2w}/{analysis.total_2w}"
        line2 = f"Road Edge Parked: {analysis.main_kerb_occupied}/{analysis.main_kerb_capacity}  |  Gate: {'BLOCKED!' if analysis.driveway_blocked else 'Clear'}"
        cv2.putText(image, line1, (48, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 250, 252), 1, cv2.LINE_AA)
        cv2.putText(image, line2, (48, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (203, 213, 225), 1, cv2.LINE_AA)
