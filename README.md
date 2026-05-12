# Driver Monitoring System (DMS)

A real-time driver behavior monitoring and alerting system built for **fleet vehicles** (trucks/commercial vehicles). It detects dangerous driving behaviors, fatigue indicators, and distractions to help prevent accidents. Designed to run on **Raspberry Pi** with a USB camera, GPS module, and GPIO buzzer — and also supports a **demo mode** for testing on any laptop.

---

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [System Architecture](#system-architecture)
- [Hardware Requirements](#hardware-requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Detection Modules](#detection-modules)
- [Alert System](#alert-system)
- [Dashboard](#dashboard)
- [GPS & Road Detection](#gps--road-detection)
- [Fleet Sync](#fleet-sync)
- [Database Schema](#database-schema)
- [Risk Scoring](#risk-scoring)
- [Threading Architecture](#threading-architecture)
- [Troubleshooting](#troubleshooting)

---

## Features

| Category | Capabilities |
|---|---|
| **Face Analysis** | Eye closure (EAR), PERCLOS, microsleep, yawning (MAR), head pose, gaze tracking, blink rate, head nod detection |
| **Object Detection** | Phone detection (YOLOv8n), seatbelt presence (Hough lines), driver presence |
| **GPS** | Wrong-way detection, one-way road detection, speed monitoring via OpenStreetMap |
| **Alerts** | Tamil + English audio, GPIO buzzer, SQLite logging, fleet server sync |
| **Dashboard** | Live Tkinter UI with risk gauge, metrics, GPS panel, event log, danger flash |
| **Offline-First** | Road graph cached locally, audio pre-generated, events queued when offline |

---

## Project Structure

```
driver_detector/
├── README.md
├── yolov8n.pt                  # YOLOv8 nano model (auto-downloaded if missing)
└── dms/
    ├── main.py                 # Entry point — orchestrates all threads & dashboard
    ├── config.py               # All thresholds, constants, hardware settings
    ├── requirements.txt        # Python dependencies
    ├── generate_audio.py       # Pre-generates Tamil MP3 alert files (run once)
    ├── face_landmarker.task    # MediaPipe 478-landmark model
    ├── yolov8n.pt              # YOLOv8 nano weights
    ├── audio/                  # Generated Tamil .mp3 alert files (created by generate_audio.py)
    ├── alerts/
    │   ├── __init__.py
    │   ├── tamil_alert.py      # Multi-mode audio/buzzer alert manager
    │   └── fleet_sync.py       # Offline-first SQLite → fleet server sync worker
    ├── detectors/
    │   ├── __init__.py
    │   ├── face_detector.py    # MediaPipe face landmarks, EAR/MAR/PERCLOS/gaze/pose
    │   ├── yolo_detector.py    # YOLOv8n phone & seatbelt detection
    │   └── gps_monitor.py      # Serial GPS reader + OSM wrong-way detection
    └── dashboard/
        ├── __init__.py
        └── ui.py               # Tkinter real-time dashboard
```

---

## System Architecture

```
                        ┌─────────────┐
                        │   main.py   │
                        │  (main thd) │
                        └──────┬──────┘
               ┌───────────────┼───────────────┐
               ▼               ▼               ▼
        ┌────────────┐  ┌────────────┐  ┌────────────┐
        │  Camera    │  │    GPS     │  │  Fleet     │
        │  Thread    │  │  Thread    │  │  Sync Thd  │
        └─────┬──────┘  └─────┬──────┘  └─────┬──────┘
              │               │               │
       ┌──────┴──────┐        │          ┌────┴────┐
       │             │        │          │ SQLite  │
  FaceDetector  YoloDetector  │          │  (DB)   │
  (MediaPipe)   (YOLOv8n)     │          └────┬────┘
       │             │        │               │
       └──────┬──────┘        │          Fleet Server
              │               │          (HTTP POST)
        TamilAlert         GpsMonitor
        (audio/buzz)       (OSM cache)
              │
         Dashboard
          (Tkinter)
```

---

## Hardware Requirements

### Minimum (Demo Mode)
- Any laptop/desktop with a webcam
- Python 3.8+

### Full Deployment (Raspberry Pi)
| Component | Specification |
|---|---|
| **Board** | Raspberry Pi 4 (recommended) |
| **Camera** | USB webcam (index 0) |
| **GPS Module** | USB GPS with NMEA output (9600 baud, `/dev/ttyUSB0`) |
| **Buzzer** | GPIO buzzer wired to BCM pin 18 |
| **Internet** | Required on first run for OSM road graph download |

---

## Installation

### 1. Clone / Download

```bash
cd ~/Desktop/driver_detector
```

### 2. Install Dependencies

```bash
pip install -r dms/requirements.txt
```

Full dependency list:

| Package | Purpose |
|---|---|
| `mediapipe==0.10.9` | 478-point face landmark detection |
| `opencv-python` | Frame capture, image processing, HUD overlay |
| `ultralytics` | YOLOv8n inference (phone & person detection) |
| `pynmea2` | Parse GPS NMEA sentences (GPRMC, GPVTG) |
| `pyserial` | Serial communication with GPS device |
| `pygame` | MP3 audio playback |
| `gTTS` | Google Text-to-Speech (Tamil audio generation) |
| `requests` | HTTP POST to fleet server |
| `pillow` | Image resizing for Tkinter display |
| `osmnx` | Download/cache road network from OpenStreetMap |
| `pyttsx3` | Fallback TTS |

Standard library used: `sqlite3`, `tkinter`, `threading`, `time`, `math`

### 3. Pre-Generate Tamil Audio (Once, Requires Internet)

```bash
cd dms
python generate_audio.py
```

This creates `dms/audio/*.mp3` files for all alert types. After this, the system runs **100% offline**.

---

## Configuration

All settings are in `dms/config.py`. Edit this file to tune thresholds for your environment.

### Face Detection

| Parameter | Default | Description |
|---|---|---|
| `EAR_THRESHOLD` | `0.22` | Eye Aspect Ratio below which eye is considered closed |
| `MAR_THRESHOLD` | `0.50` | Mouth Aspect Ratio above which mouth is considered open (yawn) |
| `MICROSLEEP_SECONDS` | `2.0` | Sustained eye closure duration to trigger microsleep alert |
| `PERCLOS_DROWSY_PCT` | `75` | % eye-closed frames in window to trigger drowsiness (PERCLOS) |
| `PERCLOS_WINDOW_SEC` | `30` | Rolling window (seconds) for PERCLOS calculation |
| `YAWN_CONFIRM_SEC` | `1.5` | Duration of sustained yawn before alerting |

### Head Pose & Gaze

| Parameter | Default | Description |
|---|---|---|
| `HEAD_DEVIATION_DEG` | `20` | Yaw/pitch angle beyond which head is off-road |
| `DISTRACTION_SECONDS` | `2.5` | Duration off-road before distraction alert |
| `NO_FACE_SECONDS` | `3.0` | Time without detected face before unconscious alert |
| `GAZE_SIDE_THRESHOLD` | `0.28` | Iris ratio for side gaze detection |
| `GAZE_DOWN_THRESHOLD` | `0.72` | Iris ratio for downward gaze detection |
| `GAZE_OFF_SECONDS` | `3.0` | Gaze off-center duration before alert |

### Head Nod & Blink Rate

| Parameter | Default | Description |
|---|---|---|
| `HEAD_NOD_DROP_RATIO` | `0.04` | Pitch drop magnitude to count as a nod |
| `HEAD_NOD_WINDOW_SEC` | `30` | Rolling window for nod counting |
| `HEAD_NOD_ALERT_COUNT` | `3` | Number of nods in window to trigger alert |
| `BLINK_RATE_HIGH_PER_MIN` | `30` | Blink rate above which fatigue is suspected |
| `BLINK_RATE_LOW_PER_MIN` | `4` | Blink rate below which alertness is suspected |
| `BLINK_WINDOW_SEC` | `60` | Rolling window for blink rate calculation |

### Hardware

| Parameter | Default | Description |
|---|---|---|
| `CAMERA_INDEX` | `0` | OpenCV camera device index |
| `FRAME_WIDTH` | `640` | Camera capture width (px) |
| `FRAME_HEIGHT` | `480` | Camera capture height (px) |
| `GPS_PORT` | `"/dev/ttyUSB0"` | Serial port for GPS module |
| `GPS_BAUD` | `9600` | GPS serial baud rate |
| `BUZZER_PIN` | `18` | Raspberry Pi BCM GPIO pin for buzzer |
| `NIGHT_BRIGHTNESS_THRESH` | `80` | Frame brightness below which CLAHE preprocessing activates |

### Alerts & Fleet

| Parameter | Default | Description |
|---|---|---|
| `ALERT_COOLDOWN_SEC` | `3` | Minimum seconds between same alert type |
| `SEATBELT_MISSING_SEC` | `4.0` | Seconds without seatbelt before alert |
| `FLEET_SERVER_URL` | `"http://yourserver.com/api/events"` | Fleet server endpoint |
| `DB_PATH` | `"dms_events.db"` | SQLite database file path |

---

## Usage

### Run in Demo Mode (No hardware required)

```bash
cd dms
python main.py --demo
```

- Uses laptop webcam (index 0)
- Simulates GPS at Chennai coordinates (`13.0827°N, 80.2707°E`)
- No serial port or GPIO required

### Run in Production Mode (Raspberry Pi)

```bash
cd dms
python main.py
```

- Reads GPS from `/dev/ttyUSB0`
- Activates GPIO buzzer on alerts
- Full hardware integration

### Exit

Close the Tkinter window or press `Ctrl+C`. The system gracefully stops all threads and closes the database.

---

## Detection Modules

### Face Detector (`detectors/face_detector.py`)

Uses **MediaPipe FaceLandmarker** (478 landmarks) to compute:

| Metric | Description |
|---|---|
| **EAR** (Eye Aspect Ratio) | Ratio of eye height to width — drops when eye closes |
| **MAR** (Mouth Aspect Ratio) | Ratio of mouth height to width — rises when yawning |
| **PERCLOS** | % of frames in 30-sec window where EAR < threshold |
| **Head Pose** | Pitch (nodding), Yaw (turning), Roll (tilting) via `solvePnP` |
| **Gaze Direction** | LEFT / RIGHT / DOWN / CENTER based on iris position |
| **Blink Rate** | Blinks per minute, rolling 60-sec window |
| **Head Nod** | Counts pitch-drop → recovery patterns (drowsiness sign) |

The module also draws a real-time **HUD overlay** on video frames showing all metrics.

### YOLO Detector (`detectors/yolo_detector.py`)

Uses **YOLOv8 nano** (COCO-trained) for:

| Detection | Method | Details |
|---|---|---|
| **Phone** | Class 67 (cell phone) | Confidence ≥ 0.50 |
| **Driver Presence** | Class 0 (person) | Used for unconscious alert |
| **Seatbelt** | Hough line transform on chest ROI | Requires ≥2 diagonal lines (28–58°, ≥55px), spanning ≥30% ROI height |

**Night mode**: If average frame brightness < `NIGHT_BRIGHTNESS_THRESH`, CLAHE preprocessing is applied automatically.

**CPU optimization**: Runs on every 2nd frame to reduce load on Raspberry Pi 4.

### GPS Monitor (`detectors/gps_monitor.py`)

- Parses **GPRMC** and **GPVTG** NMEA sentences from serial GPS
- Downloads road graph from **OpenStreetMap** (5km radius) on first run, caches to `road_network.pkl`
- **Wrong-way detection**: compares vehicle heading vs. nearest road heading — alerts if difference > 150°
- **One-way detection**: checks OSM road direction metadata
- Runs in a background thread with 1-second poll interval

---

## Alert System

### Alert Types

| Alert ID | Trigger | Risk Score | Tamil Message |
|---|---|---|---|
| `drowsy` | PERCLOS ≥ 75% | 30 | தூங்காதீங்க! விழி... |
| `microsleep` | Eyes closed ≥ 2 sec | 50 | தூங்காதீங்க!... |
| `yawn` | MAR > 0.50 for ≥ 1.5 sec | 10 | கொட்டாவி வருது!... |
| `distraction` | Head yaw > 20° for ≥ 2.5 sec | 20 | கவனம்! ரோட்ட... |
| `gaze_off` | Eyes off-center ≥ 3 sec | 20 | கண்களை ரோட்டில்... |
| `head_nod` | 3 nods in 30 sec | 45 | தலை சாயுது!... |
| `high_blink_rate` | > 30 blinks/min | 15 | Fatigue blink alert |
| `phone` | Phone in frame (conf ≥ 0.50) | 40 | YOLO detection |
| `no_seatbelt` | No strap detected ≥ 4 sec | 35 | Hough line check |
| `unconscious` | No face + no person ≥ 3 sec | 100 | Critical |
| `wrong_way` | Heading vs. road > 150° | 70 | GPS detection |

### Alert Delivery Priority

1. **Pre-recorded MP3** (fastest, fully offline) — from `dms/audio/`
2. **gTTS-generated Tamil MP3** (cached, needs internet first time)
3. **macOS `say` command** (Tamil voice, macOS only)
4. **Console printout** (last resort fallback)

Additionally: **GPIO buzzer** fires a 0.5-second beep on Raspberry Pi (BCM pin 18).

### Alert Cooldown

Same alert type suppressed for `ALERT_COOLDOWN_SEC` (default 3 seconds) to avoid repetition.

---

## Dashboard

The Tkinter dashboard (`dashboard/ui.py`) provides real-time monitoring:

| Section | Contents |
|---|---|
| **Risk Gauge** | Full-width color bar: green (0–40) → amber (40–80) → red (80–200) |
| **Face Metrics** | EAR, MAR, PERCLOS with inline progress bars |
| **Head & Gaze** | Yaw, pitch angles; gaze direction; blink rate; nod count |
| **Seatbelt** | OK ✓ / MISSING ✗ status pill |
| **Night Mode** | Indicator when CLAHE preprocessing is active |
| **Detection Pills** | 10 status pills (red when active): drowsy, microsleep, yawn, phone, etc. |
| **GPS Panel** | Lat/lon, speed (warns if > 100 km/h), heading, ONLINE/OFFLINE signal |
| **Session Stats** | Drive time elapsed, total alerts, max eye closure duration, yawn count |
| **Event Log** | Color-coded alert history (newest first), up to 25 entries |
| **Alert Phrase** | Tamil alert text, severity-colored background for 5 seconds |
| **Camera Feed** | Live frame with colored border (risk-based) |
| **Danger Flash** | 600ms red overlay when risk score exceeds threshold |
| **Seatbelt Banner** | Blinking red warning banner when seatbelt missing |

---

## GPS & Road Detection

### First Run Setup (Internet Required)

On first run with GPS enabled, the system downloads the local road network from OpenStreetMap (5km radius around current position). This takes ~2 minutes and requires internet. The graph is saved to `road_network.pkl` and all subsequent runs are fully offline.

### GPS Modes

| Mode | Data Source | Notes |
|---|---|---|
| **Real** | Serial GPS (`/dev/ttyUSB0`) | Parses live NMEA sentences |
| **Demo** | Static coordinates | Chennai: `13.0827°N, 80.2707°E` |

### Wrong-Way Detection

```
vehicle_heading  →  nearest_road_heading
      diff = |vehicle_heading - road_heading|
      if diff > 150°  →  WRONG WAY ALERT
```

---

## Fleet Sync

The fleet sync worker (`alerts/fleet_sync.py`) implements an **offline-first** event pipeline:

```
Alert fired
    └─▶ log_event() → SQLite (events table, synced=0)
                           │
                    Every 30 sec:
                    sync_pending()
                           │
                    check_signal() ──── ping 8.8.8.8
                           │
                   ┌───────┴────────┐
                 Online           Offline
                   │                │
             POST /api/events    Queue grows
                   │                │
             HTTP 200?         Retry next cycle
                   │
            Mark synced=1
```

**Payload format** (JSON array):
```json
[
  {
    "id": 42,
    "timestamp": "2026-04-09 14:30:45",
    "alert_type": "drowsy",
    "severity": 3,
    "lat": 13.0827,
    "lon": 80.2707,
    "speed_kmh": 65.2
  }
]
```

Configure the endpoint in `config.py`:
```python
FLEET_SERVER_URL = "http://yourserver.com/api/events"
```

---

## Database Schema

### `events` table (fleet sync queue)

```sql
CREATE TABLE events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp  TEXT,       -- "2026-04-09 14:30:45"
    alert_type TEXT,       -- "drowsy", "phone", "wrong_way", etc.
    severity   INTEGER,    -- 1–5 scale
    lat        REAL,       -- GPS latitude (decimal degrees)
    lon        REAL,       -- GPS longitude (decimal degrees)
    speed_kmh  REAL,       -- Speed at time of alert
    synced     INTEGER     -- 0 = pending upload, 1 = uploaded
);
```

### `alert_log` table (local audit log)

```sql
CREATE TABLE alert_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp  TEXT,
    alert_type TEXT,
    severity   INTEGER,
    duration   REAL        -- Duration until condition cleared (seconds)
);
```

Database file location: `dms_events.db` (configurable via `DB_PATH` in `config.py`)

---

## Risk Scoring

Each active detection contributes to a cumulative **risk score** (0–200+):

| Condition | Points |
|---|---|
| Drowsy (PERCLOS) | +30 |
| Microsleep | +50 |
| Yawning | +10 |
| Phone in hand | +40 |
| Wrong way | +70 |
| Unconscious | +100 |
| No seatbelt | +35 |
| Head nod | +45 |
| Distraction | +20 |

When `risk_score ≥ RISK_DANGER_THRESHOLD` (default **80**):
- Dashboard triggers a **danger flash** (600ms red overlay)
- Alert fires through all delivery channels simultaneously

---

## Threading Architecture

| Thread | Purpose |
|---|---|
| **Main thread** | Tkinter dashboard event loop |
| **Camera thread** | Frame capture → FaceDetector → YoloDetector → Alert → Dashboard update |
| **GPS thread** | Serial read → OSM road check → GPS state update |
| **Fleet sync thread** | Every 30 sec: SQLite → HTTP POST to fleet server |

All threads share state via thread-safe data structures and are gracefully stopped on exit.

---

## Troubleshooting

### Camera not found
```
Error: Cannot open camera index 0
```
Check `CAMERA_INDEX` in `config.py`. Try index `1` or `2` for external webcams.

### GPS not connecting
```
Error: Could not open serial port /dev/ttyUSB0
```
- Verify the GPS device: `ls /dev/ttyUSB*`
- Update `GPS_PORT` in `config.py`
- Use `--demo` flag to bypass GPS during testing

### Audio not playing
- Run `python generate_audio.py` first (requires internet)
- On macOS, ensure Tamil voice is installed: System Preferences → Accessibility → Speech

### OSM road graph download fails
- Requires internet on first run
- Will retry on next launch
- Demo mode uses static coordinates without needing the road graph

### Raspberry Pi GPIO errors
- Run with `sudo` for GPIO access: `sudo python main.py`
- Or install `RPi.GPIO` with user permissions

### Low FPS on Raspberry Pi
- YOLO already runs on every 2nd frame by default
- Reduce `FRAME_WIDTH` and `FRAME_HEIGHT` in `config.py` (e.g., 320×240)
- Disable dashboard rendering if running headless
