# Nagpur Smart Side-Lane Parking

**Find safe, legal parking one street away from Nagpur's busiest roads — zero Google Maps fees, 1 FPS edge video detection, and Android PWA.**

## Pages

- **`/`** — **Driver Android App (PWA)** (`Parking`, `Map`, `Gate Help` bottom tabs, **English / मराठी / हिन्दी**, Dark Mode, Voice Guide, and **built-in WGS84 Vincenty GPS + Compass Guidance** with zero Google Maps dependency)
- **`/dashboard`** — **Overview** (impact KPIs, live Main Road vs. Side-Lane trend chart, corridor cards)
- **`/cameras`** — **Live Cameras** (video feeds, Highlight Cars view, time scrubber, Guard overrides, camera link / upload)
- **`/alerts`** — **Alerts & Staff** (live gate/capacity alerts + Telegram warden bot)
- **`/architecture`** (and `/hardware`) — **Architecture & Cost** (1 frame/sec → ROI crop → binary `0`/`1` output workflow, live measured processing ms, cost bars, optional cloud double-check)
- **`/beacon/{lane_id}`** — **Street Corner Light Sign**
- **`/poster/{lane_id}`** — **Printable Shop & Street QR Poster**

## Run Locally

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m uvicorn src.app:app --reload --port 8000
```

## Deploy with Docker

```powershell
docker build -t nagpur-parking .
docker run -p 8000:8000 -e GEMINI_API_KEY=... -e TELEGRAM_BOT_TOKEN=... -e TELEGRAM_CHAT_ID=... nagpur-parking
```
