#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PORT="${1:-8080}"

if [ -x ".venv/Scripts/python.exe" ]; then
  PYTHON_BIN=".venv/Scripts/python.exe"
elif [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  PYTHON_BIN="python"
fi

TS_IP=""
TS_DNS=""
if command -v tailscale >/dev/null 2>&1; then
  TS_IP="$(tailscale ip -4 2>/dev/null | head -n 1 | tr -d '\r' || true)"
  TS_DNS="$("$PYTHON_BIN" -c 'import json,subprocess; d=json.loads(subprocess.check_output(["tailscale","status","--json"], stderr=subprocess.DEVNULL)); print(d.get("Self",{}).get("DNSName","").rstrip("."))' 2>/dev/null || true)"
fi

echo ""
echo "=========================================="
echo "  LaneLink Nagpur - Smart Parking Server  "
echo "=========================================="
echo "  Local Driver App : http://localhost:${PORT}/"
echo "  NMC Dashboard    : http://localhost:${PORT}/dashboard"
echo "  Live Cameras     : http://localhost:${PORT}/cameras"
echo "  Gate Alerts      : http://localhost:${PORT}/alerts"
echo "  Edge Hardware    : http://localhost:${PORT}/hardware"

if [ -n "$TS_IP" ]; then
  echo "------------------------------------------"
  echo "  Tailscale IP URL : http://${TS_IP}:${PORT}/"
fi
if [ -n "$TS_DNS" ]; then
  echo "  Tailscale DNS URL: http://${TS_DNS}:${PORT}/"
fi
echo "=========================================="
echo ""

exec "$PYTHON_BIN" -m uvicorn src.app:app --host 0.0.0.0 --port "$PORT"
