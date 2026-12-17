# LaneLink Nagpur — Smart Side-Lane Parking Finder

> **Junction 2027 — Advantage Vidarbha Official Hackathon**  
> **Problem 1:** *Hidden Parking in Nagpur's Side Lanes* (Sitabuldi, Dharampeth & Sadar)

LaneLink Nagpur makes unused, legal side-lane parking visible, trusted, and effortless to reach for everyday drivers and two-wheeler riders—reducing main-street kerb congestion without expensive buried road sensors or recurring Maps API bills.

---

## Table of Contents

1. [The Problem in Nagpur](#the-problem-in-nagpurs-core-markets)
2. [How LaneLink Solves It](#how-lanelink-solves-it)
3. [1-FPS Binary ROI Vision Pipeline](#1-fps-binary-roi-vision-pipeline)
4. [Stakeholder Interfaces & Live Screenshots](#stakeholder-interfaces--live-screenshots)
5. [Phased Rollout & Cost Comparison](#phased-rollout--cost-comparison)
6. [How Success Is Measured](#how-success-is-measured)
7. [API & Page Routes](#api--page-routes)
8. [Quick Start (Local, Tailscale & Docker)](#quick-start)
9. [Project Structure](#project-structure)

---

## The Problem in Nagpur's Core Markets

Along Nagpur's busiest commercial arteries—**Sitabuldi Main Road**, **West High Court (WHC) Road in Dharampeth**, and **Residency Road in Sadar**—cars and two-wheelers double-park along the main kerb, choking traffic flow.

Meanwhile, legal municipal parking bays **45–70 metres inside connecting side lanes** stay underused because:
- Drivers **don't know** where side-lane bays exist or whether they are legal/tow-free.
- Drivers **can't check live vacancy** without entering a narrow lane and getting stuck.
- Residents & shopkeepers **fear blocked gates**, while Nagpur Municipal Corporation (**NMC**) lacks low-cost visibility across corridors.

---

## How LaneLink Solves It

LaneLink connects existing edge cameras, low-cost street signs, and a zero-install mobile web app around **three calibrated Nagpur corridors**:

| Corridor | Side Lane | Main Street Served | Walk Distance | Vehicle Types |
| :--- | :--- | :--- | :--- | :--- |
| **Sitabuldi** | Modi Lane No. 3 | Sitabuldi Main Road / Variety Sq | `55m` (~2 min) | Cars & 2-Wheelers |
| **Dharampeth** | WHC By-Lane 2 | West High Court Road | `45m` (~1 min) | Cars & 2-Wheelers |
| **Sadar** | Residency By-Lane | Residency Road / Mount Road | `70m` (~2 min) | Cars & 2-Wheelers |

### Key Design Choices
- **Zero Paid Maps APIs (`₹0 Maps`):** Distance and turn bearing from the driver's phone to each lane run **100% locally** using **WGS84 Vincenty coordinate math** (`src/static/driver.html`).
- **Works for Everyday Users:** Accessible by scanning **roadside QR posters** (`/poster/{lane_id}`), glancing at a **3-light corner beacon** (`/beacon/{lane_id}`), or opening an **offline-capable Android PWA** (`/`, `/sw.js`) in **English, मराठी, or हिन्दी** with built-in voice guidance.
- **Zero App Bloat on the Edge:** Cameras sample at **1 frame per second (1 FPS)** and output **1 binary bit per bay** (`0 = Free`, `1 = Occupied`), keeping bandwidth down to ~8–50 bytes per lane.
- **Resident Trust Built In:** Dedicated **House Gate watch zones** detect blocked driveways automatically and combine with 1-tap resident reporting to alert wardens on **Telegram**.

---

## 1-FPS Binary ROI Vision Pipeline

Instead of running heavy deep-learning trackers on 30 FPS video streams, `SideLaneDetector` (`src/vision_detector.py`) processes **1 frame per second** over pre-calibrated **Region-of-Interest (ROI)** bay polygons (`4w`, `2w`, `driveway`, `main_kerb`):

```mermaid
flowchart LR
    A["RTSP / IP Camera or Video<br/>(1 Frame / Sec • skips 29/30 frames)"] --> B["ROI Bay Cropping<br/>(4W, 2W, Gate & Main Kerb boxes)"]
    B --> C["On-Device OpenCV Check<br/>(Adaptive Threshold + Texture/Edge Density)"]
    C --> D["Compact Binary Bitstring<br/>(0 = Free, 1 = Occupied • ~50 bytes)"]
    D --> E["Driver PWA + 3-Light Beacon + NMC Console"]
    C -. "Only on glare / blocked gate" .-> F["Optional Gemini ROI Verifier"]
```

<p align="center">
  <img src="docs/images/architecture.png" alt="LaneLink Nagpur Architecture, Latency and Cost Page" width="95%" />
</p>

### How OpenCV Evaluates Each Bay (`src/vision_detector.py`)
1. **Adaptive Threshold + Morphological Mask:** Applies Gaussian blur, adaptive thresholding, median filtering, and dilation—requiring **no empty-lot reference image** for looping street/CCTV footage.
2. **Optional Empty-Road Baseline Mode:** When an operator uploads a reference photo, blends grayscale pixel diffing and Canny edge density (`diff_threshold`, `edge_threshold`).
3. **Interactive Spot Calibrator (`/cameras`):** Operators can upload any street clip or RTSP URL, click **Edit Spots**, and draw custom bay rectangles directly on the live frame (`POST /api/lanes/{lane_id}/zones`), persisted across restarts in SQLite (`data/lanelink.db`).

| Live ROI Bay Overlay (Annotated) | Adaptive Edge & Texture Mask (`?mode=edges`) |
| :---: | :---: |
| ![OpenCV Annotated Bays](docs/images/cv-annotated.jpg) | ![OpenCV Edge Mask](docs/images/cv-edges.jpg) |
| *Green = Free bay, Red = Occupied bay, Thick Red = Driveway gate blocked* | *White pixels inside each ROI drive binary `0`/`1` occupancy scoring* |

---

## Stakeholder Interfaces & Live Screenshots

### 1. For Drivers & Two-Wheeler Riders (PWA, QR Posters & Corner Signs)
- **Driver Android PWA (`/`):** Offline service worker (`/sw.js`), **Nearest to Me** GPS sorting, **English / मराठी / हिन्दी** toggle, Light/Dark mode, voice guidance, **"Corner Sign"** preview, and **"I Parked" / "Leaving"** check-ins.
- **Roadside QR Poster (`/poster/{lane_id}`):** Printable multilingual signage for main-street shops and kerbs—scan once with a phone camera to see free side-lane spots immediately.
- **Street-Corner Beacon (`/beacon/{lane_id}`):** `GREEN` / `AMBER` / `RED` physical entrance display showing open car and two-wheeler counts before drivers commit to turning into the lane.

| Driver Android PWA (`/`) | Printable QR Sign (`/poster/{id}`) | Corner Light Beacon (`/beacon/{id}`) |
| :---: | :---: | :---: |
| <img src="docs/images/driver-pwa.png" alt="Driver PWA Mobile View" width="240" /> | <img src="docs/images/poster.png" alt="Roadside Printable QR Poster" width="320" /> | <img src="docs/images/beacon.png" alt="3-Light Corner Entrance Beacon" width="300" /> |

---

### 2. For NMC & Traffic Police (`/dashboard` & `/cameras`)
- **Corridor Overview (`/dashboard`):** Tracks total open side-lane bays, **Main Road Kerb Crowding % vs. Side-Lane Usage %** trend chart, estimated search time, active gate alerts, and quick links to every lane's camera, QR sign, and corner light.
- **Live Cameras & Calibrator (`/cameras`):** Monitors all corridors simultaneously, switches between **Normal View** and **Highlight Cars** (`edges`), scrubs video timelines, applies **Guard Overrides** (`Auto` / `Open` / `Full`), uploads custom footage/RTSP URLs, and draws custom spots interactively.

| NMC Corridor Overview (`/dashboard`) |
| :---: |
| ![NMC Dashboard Overview](docs/images/dashboard.png) |

| Live Cameras, Guard Overrides & Interactive Spot Calibrator (`/cameras`) |
| :---: |
| ![Live Cameras and Spot Calibrator](docs/images/cameras.png) |

---

### 3. For Residents, Shopkeepers & Wardens (`/alerts`)
- **Blocked-Gate Protection (`/alerts`):** Combines automated camera `driveway` watch-zone detection with 1-tap driver/resident gate-block reports, logged in SQLite and forwarded to traffic wardens via **Telegram Ops Bot** (`src/telegram_bot.py`) with two-way `"open sitabuldi"` / `"full sitabuldi"` warden commands.

![Alerts and Warden Telegram Bot](docs/images/alerts.png)

---

## Phased Rollout & Cost Comparison

LaneLink is designed to **start small in 1 week** and scale street by street:

| Stage | Deployment Kit | Cost / Corridor | Capability |
| :--- | :--- | :---: | :--- |
| **Stage 1 (Week 1)** | Bay paint markings + Roadside QR posters + Shopkeeper/Guard updates | **~₹2,500** | Zero cameras; proves demand on 4 pilot lanes immediately |
| **Stage 2 (Scale)** | 1 IP Camera + ₹6,000 Raspberry Pi + Corner Light Sign | **~₹9,500** | Automated **1-FPS** tracking across 3–4 nearby lanes (~93% cheaper than ₹1,40,000+ buried road sensors) |

---

## How Success Is Measured

Built-in metrics on `/dashboard` verify congestion relief continuously:
- **Main-Street Kerb Crowding %** vs. **Side-Lane Utilization %** (persisted via `kpi_history` snapshots in SQLite).
- **Estimated Search Time** (`6.2 min` vs. `9.5 min` peak baseline) and short **45–70m** walk distance.
- **Blocked-Gate Alert Count** and warden dispatch latency via Telegram Ops.
- **Driver Check-Ins** (`I Parked` / `Leaving`) and manual override frequency.

---

## API & Page Routes

| Route | Purpose |
| :--- | :--- |
| `GET /` | Driver Android PWA (offline-capable via `GET /sw.js` & `GET /manifest.webmanifest`) |
| `GET /dashboard` | NMC Corridor Overview, KPIs & live trend chart |
| `GET /cameras` | Live camera streams, edge view, RTSP/video upload & interactive Spot Calibrator |
| `GET /alerts` | Resident gate alerts & Telegram Warden Ops setup |
| `GET /architecture` (`/hardware`) | 1-FPS binary pipeline telemetry, latency & cost breakdown |
| `GET /beacon/{lane_id}` | Street-corner 3-light entrance display |
| `GET /poster/{lane_id}` | Printable trilingual NMC QR poster |
| `GET /api/lanes` | Real-time JSON snapshot of all corridors, occupancy, alerts & KPI history |
| `GET /api/lanes/{lane_id}/frame.jpg` | Annotated or edge-mask OpenCV JPEG frame (`?mode=annotated|edges`) |
| `GET /api/lanes/{lane_id}/raw.jpg` | Clean unannotated frame for interactive ROI drawing |
| `GET/POST /api/lanes/{lane_id}/zones` | Read or save custom calibrated parking/gate/kerb boxes (persisted in SQLite) |
| `POST /api/lanes/{lane_id}/reset-zones` | Restore default corridor bay geometry |
| `POST /api/lanes/{lane_id}/rtsp` | Attach a live RTSP/HTTP camera sub-stream |
| `POST /api/lanes/{lane_id}/upload` | Upload a custom street video (`.mp4`) or photo baseline |
| `POST /api/override`, `/api/report`, `/api/checkin` | Guard override, resident gate blockage report, driver check-in |
| `GET /health` | Health check (`{"status":"ok","lanes":3,"mode":"real_video"}`) |

---

## Quick Start

### 1. Setup & Run Tests (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
*(11 automated unit & FastAPI integration tests covering video feeds, OpenCV detection, SQLite persistence, custom zone drawing, RTSP validation, Telegram sync, and Gemini cooldown.)*

### 2. Start the Server (Local + Tailscale LAN)
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.app:app --host 0.0.0.0 --port 8080
```
Or using the bundled launcher script in **Git Bash** / **Linux / Raspberry Pi**:
```bash
chmod +x run.sh
./run.sh 8080
```
*(From PowerShell on Windows: `& "C:\Program Files\Git\bin\bash.exe" ./run.sh 8080`)*

`run.sh` automatically selects `.venv`, detects your Tailscale IP/DNS if connected, and prints all Local + Tailscale URLs on startup.

### 3. Deploy with Docker
```powershell
docker build -t lanelink-nagpur .
docker run -p 8000:8000 `
  -e GEMINI_API_KEY="optional" `
  -e TELEGRAM_BOT_TOKEN="optional" `
  -e TELEGRAM_CHAT_ID="optional" `
  lanelink-nagpur
```

*(Optional RTSP camera environment variables per lane: `RTSP_URL_SITABULDI_MODI3`, `RTSP_URL_DHARAMPETH_WHC2`, `RTSP_URL_SADAR_RESIDENCY`.)*

---

## Project Structure

```text
Polyground/
├── data/
│   └── videos/                 # Street MP4 feeds & calibrated Nagpur bay JSON configs
├── docs/
│   └── images/                 # Live UI screenshots & OpenCV annotated/edge frames
├── src/
│   ├── app.py                  # FastAPI server, PWA routes, zone calibration & KPI coordinator
│   ├── vision_detector.py      # 1-FPS OpenCV ROI occupancy & blocked-gate detector
│   ├── video_feeds.py          # Non-blocking MP4 + RTSP stream reader & Nagpur lane configs
│   ├── storage.py              # Thread-safe SQLite persistence (zones, reports, alerts, KPIs)
│   ├── gemini_verifier.py      # Optional Gemini ROI double-checker with per-lane cooldown
│   ├── telegram_bot.py         # Warden alert broadcaster & two-way command handler
│   └── static/                 # driver.html, dashboard.html, cameras.html, alerts.html,
│                               # hardware.html, beacon.html, poster.html
├── tests/
│   └── test_detector_and_api.py
├── run.sh                      # Cross-platform launcher with Tailscale URL detection
├── Dockerfile
└── requirements.txt
```
