"""Lightweight SQLite persistence for Nagpur Smart Parking.

Stores resident gate reports, camera alerts, KPI trend snapshots, and custom
calibrated parking zones so state survives server restarts.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional
import json
import sqlite3
import threading

from src.vision_detector import ParkingZone


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "data" / "lanelink.db"


class ParkingStorage:
    """Thread-safe SQLite store with zero external dependencies."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._tx() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT NOT NULL,
                    lane_id TEXT NOT NULL,
                    lane_name TEXT NOT NULL,
                    note TEXT NOT NULL,
                    time TEXT NOT NULL,
                    status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS auto_alerts (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT NOT NULL,
                    lane_id TEXT NOT NULL,
                    lane_name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    message TEXT NOT NULL,
                    time TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kpi_history (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    time TEXT NOT NULL,
                    main_kerb_pct INTEGER NOT NULL,
                    side_util_pct INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS custom_zones (
                    lane_id TEXT PRIMARY KEY,
                    zones_json TEXT NOT NULL
                );
                """
            )

    def add_report(self, entry: Dict[str, str]) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO reports (id, lane_id, lane_name, note, time, status) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    entry["id"],
                    entry["lane_id"],
                    entry["lane_name"],
                    entry["note"],
                    entry["time"],
                    entry["status"],
                ),
            )

    def list_reports(self, limit: int = 12) -> List[Dict[str, str]]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT id, lane_id, lane_name, note, time, status FROM reports ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def count_reports(self) -> int:
        with self._tx() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM reports").fetchone()
        return int(row["cnt"]) if row else 0

    def add_auto_alert(self, entry: Dict[str, str]) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO auto_alerts (id, lane_id, lane_name, kind, message, time) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    entry["id"],
                    entry["lane_id"],
                    entry["lane_name"],
                    entry["kind"],
                    entry["message"],
                    entry["time"],
                ),
            )

    def list_auto_alerts(self, limit: int = 12) -> List[Dict[str, str]]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT id, lane_id, lane_name, kind, message, time FROM auto_alerts ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def count_auto_alerts(self) -> int:
        with self._tx() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM auto_alerts").fetchone()
        return int(row["cnt"]) if row else 0

    def add_kpi_snapshot(self, time_label: str, main_kerb_pct: int, side_util_pct: int) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO kpi_history (time, main_kerb_pct, side_util_pct) VALUES (?, ?, ?)",
                (time_label, int(main_kerb_pct), int(side_util_pct)),
            )
            # Keep table bounded to recent 240 snapshots
            conn.execute(
                "DELETE FROM kpi_history WHERE seq NOT IN (SELECT seq FROM kpi_history ORDER BY seq DESC LIMIT 240)"
            )

    def list_kpi_history(self, limit: int = 20) -> List[Dict[str, object]]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT time, main_kerb_pct, side_util_pct FROM kpi_history ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def save_custom_zones(self, lane_id: str, zones: List[ParkingZone]) -> None:
        serialized = json.dumps(
            [
                {
                    "zone_id": z.zone_id,
                    "zone_type": z.zone_type,
                    "polygon": z.polygon,
                    "label": z.label,
                }
                for z in zones
            ]
        )
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO custom_zones (lane_id, zones_json) VALUES (?, ?) "
                "ON CONFLICT(lane_id) DO UPDATE SET zones_json = excluded.zones_json",
                (lane_id, serialized),
            )

    def delete_custom_zones(self, lane_id: str) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM custom_zones WHERE lane_id = ?", (lane_id,))

    def load_all_custom_zones(self) -> Dict[str, List[ParkingZone]]:
        with self._tx() as conn:
            rows = conn.execute("SELECT lane_id, zones_json FROM custom_zones").fetchall()
        out: Dict[str, List[ParkingZone]] = {}
        for r in rows:
            raw_list = json.loads(r["zones_json"])
            out[r["lane_id"]] = [
                ParkingZone(
                    zone_id=item["zone_id"],
                    zone_type=item["zone_type"],
                    polygon=[tuple(pt) for pt in item["polygon"]],
                    label=item.get("label", item["zone_id"]),
                )
                for item in raw_list
            ]
        return out
