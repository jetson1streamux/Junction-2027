# Junction 2027 Submission — Problem 1: Hidden Parking in Nagpur's Side Lanes

## Project Name
**LaneLink Nagpur** — Real-Video Side-Lane Parking Discovery, Trust & Gate Protection

## 1. The Problem on Nagpur's Main Streets
Around **Sitabuldi, Dharampeth, and Sadar**, cars and two-wheelers pile up along the main-street kerb at peak hours, slowing traffic. Meanwhile, nearby side lanes have legal, safe empty space that goes unused because drivers **can't find it**, **can't check if it's free**, and **don't trust it enough to turn in** (while side-lane residents worry about blocked driveways).

## 2. How Our Solution Helps Every Stakeholder
### For Drivers & Two-Wheeler Riders (Zero App Install)
- **Corner Light Signs (`/beacon/{lane_id}`):** A simple Green / Amber / Red light at the side-lane turnoff tells drivers at a glance whether spots are open—no phone required while driving.
- **1-Scan Mobile Web View (`/` & `/poster/{lane_id}`):** Scanning a shop or street QR code opens a fast browser page in **English, मराठी, and हिन्दी** with live **Car** and **Two-Wheeler** counts, a **Listen** voice readout, **"Legal & Safe NMC Zone"** assurance, walking distance back to main-road shops, and Google Maps directions.

### For Shopkeepers & Side-Lane Residents
- **Shopkeeper QR Signs (`/poster/{lane_id}`):** Main-road shops display printable signs directing customers 45–70m off the main road so congestion drops without hurting foot traffic.
- **Resident Gate Protection:** House and shop driveways are excluded from parkable counts, watched automatically by the lane camera, and protected by a 2-tap **"Report Gate"** alert on `/`.

### For Nagpur Municipal Corporation (NMC) & Traffic Police (`/dashboard`)
- **Real Video OpenCV Detection:** Instead of digging up every street for per-spot ground sensors, **one overhead camera** (or existing shop CCTV) watches all marked bays in a side lane, counts open car/bike spots, monitors main-street kerb crowding, and flags blocked driveways.
- **Telegram Ops Bot for Wardens & Guards:** Everyday citizens do *not* need Telegram (they use QR web + corner lights), while traffic wardens and parking guards connect a free BotFather Telegram bot for instant gate alerts and `/open` / `/full` overrides.

## 3. Start Small & Grow (Low-Cost Rollout)
- **Stage 1 (~₹2,500/lane):** Painted bays, QR shop stickers, and parking guard updates on 4 pilot lanes in Sitabuldi and Dharampeth.
- **Stage 2 (~₹9,500/lane):** Add 1 pole camera (or reuse existing shop CCTV) + a solar corner light sign per lane and expand to Sadar.
- **Stage 3 (Citywide):** Feed live open-spot data into city traffic boards and navigation maps—without spending ₹1,40,000+/lane on in-road sensors.

## 4. How We Know It Is Working
1. **Fewer Cars Parked on the Main Street:** Tracked directly via the main-street edge zones (`Main-Street Kerb Cars`) in our live video feeds.
2. **Higher Side-Lane Usage:** Live percentage of hidden car and two-wheeler spots utilized (`Side-Lane Spots Used`).
3. **Shorter Search Time:** Reduction in estimated parking search time compared to evening peak cruising (`9.5 min` baseline).
4. **Clear Resident Driveways:** Automated camera gate alerts + rapid resident report resolution.
