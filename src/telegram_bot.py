"""Telegram Operations Bot for Nagpur Traffic Police & Parking Guards.

Why Telegram for staff & QR Web for drivers:
- Everyday drivers in Nagpur should not have to install or learn Telegram. They
  use corner light signs or scan a QR sticker to open a mobile web page.
- Traffic wardens, parking guards, and city operators benefit from a fast
  BotFather Telegram bot for instant blocked-gate push alerts and 1-tap
  lane overrides (/status, /open, /full, /auto) straight from localhost via
  getUpdates or via webhook.
"""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Dict, List, Optional
import json
import os
import threading
import urllib.error
import urllib.request


CORRIDOR_ALIASES = {
    "sitabuldi": "sitabuldi-modi3",
    "modi": "sitabuldi-modi3",
    "dharampeth": "dharampeth-whc2",
    "whc": "dharampeth-whc2",
    "sadar": "sadar-residency",
    "residency": "sadar-residency",
}


class TelegramOpsBot:
    """Lightweight Telegram Bot API client for staff alerts and guard commands."""

    def __init__(
        self,
        token: Optional[str] = None,
        chat_id: Optional[str] = None,
        http_post: Optional[Callable[[str, dict], dict]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.token = (token if token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
        self.chat_id = (chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")).strip()
        self._http_post = http_post or self._default_post
        self._last_update_id = 0
        self._last_alert_state: Dict[str, str] = {}
        self.alert_history: List[Dict[str, str]] = []

    @property
    def is_configured(self) -> bool:
        return bool(self.token and self.chat_id)

    def configure(self, token: str, chat_id: str) -> None:
        with self._lock:
            self.token = token.strip()
            self.chat_id = chat_id.strip()

    @staticmethod
    def _default_post(url: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def send_message(self, text: str, chat_id: Optional[str] = None) -> Dict[str, object]:
        with self._lock:
            token = self.token
            target_chat = (chat_id or self.chat_id).strip()

        entry = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "text": text,
            "delivered": "queued_local",
        }

        if token and target_chat:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            try:
                res = self._http_post(url, {"chat_id": target_chat, "text": text})
                entry["delivered"] = "sent" if res.get("ok") else "error"
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                entry["delivered"] = f"error: {exc}"

        with self._lock:
            self.alert_history.append(entry)
            self.alert_history = self.alert_history[-15:]
        return entry

    def notify_if_changed(self, key: str, state: str, text: str) -> Optional[Dict[str, object]]:
        """Sends an alert only when the monitored state transitions (prevents spam)."""
        with self._lock:
            prev = self._last_alert_state.get(key)
            self._last_alert_state[key] = state
        if prev == state:
            return None
        if state == "CLEAR":
            return None
        return self.send_message(text)

    @staticmethod
    def _match_lane(text: str) -> Optional[str]:
        lower = text.lower()
        for alias, lane_id in CORRIDOR_ALIASES.items():
            if alias in lower:
                return lane_id
        return None

    def handle_command(self, service, text: str) -> str:
        """Executes a Telegram guard/operator command against LaneService."""
        clean = (text or "").strip()
        lower = clean.lower()
        lane_id = self._match_lane(lower)

        if (lower.startswith("/open") or lower.startswith("open ")) and lane_id:
            service.set_override(lane_id, "force_open")
            return f"Updated {service.lanes[lane_id].name_en}: marked OPEN by guard."

        if (lower.startswith("/full") or lower.startswith("full ")) and lane_id:
            service.set_override(lane_id, "force_full")
            return f"Updated {service.lanes[lane_id].name_en}: marked FULL by guard."

        if (lower.startswith("/auto") or lower.startswith("auto ")) and lane_id:
            service.set_override(lane_id, "auto")
            return f"Updated {service.lanes[lane_id].name_en}: switched back to Live Camera."

        if lower.startswith("/alerts") or lower == "alerts":
            payload = service.list_lanes_payload()
            if not payload["reports"]:
                return "No active resident gate reports right now."
            lines = [f"- {r['lane_name']}: {r['note']} ({r['time']})" for r in payload["reports"][:5]]
            return "Recent Gate Alerts:\n" + "\n".join(lines)

        if lower.startswith("/status") or lower.startswith("/start") or lower == "status":
            payload = service.list_lanes_payload()
            lines = ["Nagpur Side-Lane Parking Status:"]
            for lane in payload["lanes"]:
                tag = "OPEN" if lane["beacon_color"] == "GREEN" else ("FILLING" if lane["beacon_color"] == "AMBER" else "FULL")
                gate = " [GATE BLOCKED]" if lane["driveway_blocked"] else ""
                lines.append(
                    f"- {lane['corridor']}: {tag} | Cars {lane['free_4w']}/{lane['total_4w']}, Bikes {lane['free_2w']}/{lane['total_2w']}{gate}"
                )
            lines.append("\nCommands: /status, /alerts, /open sitabuldi, /full sitabuldi, /auto sitabuldi")
            return "\n".join(lines)

        return "Commands: /status, /alerts, /open <area>, /full <area>, /auto <area>"

    def poll_updates_once(self, service) -> int:
        """Fetches new Telegram messages via getUpdates (works directly on localhost)."""
        with self._lock:
            token = self.token
            offset = self._last_update_id + 1
        if not token:
            return 0

        url = f"https://api.telegram.org/bot{token}/getUpdates"
        res = self._http_post(url, {"offset": offset, "timeout": 1})
        updates = res.get("result", []) if isinstance(res, dict) else []
        processed = 0
        for upd in updates:
            upd_id = int(upd.get("update_id", 0))
            with self._lock:
                if upd_id > self._last_update_id:
                    self._last_update_id = upd_id
            msg = upd.get("message") or {}
            chat_id = str((msg.get("chat") or {}).get("id", ""))
            text = msg.get("text", "")
            if text and chat_id:
                reply = self.handle_command(service, text)
                self.send_message(reply, chat_id=chat_id)
                processed += 1
        return processed
