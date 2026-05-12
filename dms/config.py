# config.py — All thresholds and constants for DMS

# ── Face / Eye Detection ────────────────────────────────────────────────────
EAR_THRESHOLD       = 0.18   # Eye Aspect Ratio: below this = eyes closed (auto-calibrated at runtime)
EAR_CONSEC_FRAMES   = 12     # Must be below threshold for this many consecutive frames to count as "closed"
                              # At ~20 fps: 12 frames ≈ 0.6 s — filters blinks & brief droops completely
MAR_THRESHOLD       = 0.50   # Mouth Aspect Ratio: above this = yawning
MICROSLEEP_SECONDS  = 2.0    # Eyes closed longer than this → microsleep alert
YAWN_CONFIRM_MS     = 1500   # Yawn must persist this many ms to be counted
PERCLOS_WINDOW_SEC  = 30     # Rolling window (seconds) for PERCLOS calculation
PERCLOS_DROWSY_PCT  = 75     # PERCLOS above this percentage = drowsy
EXTENDED_CLOSURE_SECONDS = 6.0  # Eyes continuously closed this long → extended alert + TTS

# ── Head Pose ────────────────────────────────────────────────────────────────
HEAD_DEVIATION_DEG  = 20     # Head angle off-road threshold (degrees)
DISTRACTION_SECONDS = 2.5    # Head deviated longer than this → distraction alert
NO_FACE_SECONDS     = 3.0    # No face detected longer than this → unconscious alert

# ── YOLO Object Detection ────────────────────────────────────────────────────
PHONE_CONFIDENCE    = 0.50   # Minimum YOLO confidence for a phone detection (lowered for better recall)

# ── GPS ──────────────────────────────────────────────────────────────────────
WRONG_WAY_ANGLE_DEG = 150    # Heading difference above this → wrong-way alert

# ── Alert System ─────────────────────────────────────────────────────────────
ALERT_COOLDOWN_SEC  = 10     # Default minimum seconds between the same alert type

# Per-alert-type cooldowns (override the default above)
# Slower-changing states get longer gaps so the driver isn't spammed.
ALERT_COOLDOWNS: dict = {
    "danger":          20,   # composite trigger — one reminder per 20 s is plenty
    "no_seatbelt":     25,   # physical state that won't change in < 25 s
    "head_nod":        45,   # fatigue nod pattern — don't repeat every few seconds
    "high_blink_rate": 90,   # blink rate is a slow-moving average; re-alert after 90 s
    "microsleep":      10,   # sustained closure — re-alert if they keep sleeping
    "drowsy":          20,   # PERCLOS state — remind once per 20 s
    "yawn":            15,   # one yawn reminder per 15 s
    "distraction":     10,
    "phone":           15,
    "unconscious":      8,   # critical — relatively frequent
    "wrong_way":       12,
    "gaze_off":        12,
}

# ── Fleet Sync ───────────────────────────────────────────────────────────────
FLEET_SERVER_URL    = "http://yourserver.com/api/events"
DB_PATH             = "dms_events.db"

# ── Camera ───────────────────────────────────────────────────────────────────
CAMERA_INDEX        = 0
FRAME_WIDTH         = 640
FRAME_HEIGHT        = 480

# ── GPS Serial ───────────────────────────────────────────────────────────────
GPS_PORT            = "/dev/ttyUSB0"
GPS_BAUD            = 9600

# ── GPIO (Raspberry Pi) ──────────────────────────────────────────────────────
BUZZER_PIN          = 18     # BCM pin for buzzer

# ── Risk Scoring ─────────────────────────────────────────────────────────────
RISK_DROWSY            = 30
RISK_MICROSLEEP        = 50
RISK_YAWN              = 10
RISK_DISTRACTED        = 20
RISK_PHONE             = 40
RISK_WRONG_WAY         = 70
RISK_UNCONSCIOUS       = 100
RISK_NO_SEATBELT       = 35
RISK_HEAD_NOD          = 45
RISK_HIGH_BLINK        = 15
RISK_GAZE_OFF          = 20
RISK_EXTENDED_CLOSURE  = 55
RISK_DANGER_THRESHOLD  = 80

# ── Blink Rate ────────────────────────────────────────────────────────────────
BLINK_RATE_HIGH_PER_MIN = 40   # > this/min = fatigue (raised from 30 to cut false positives)
BLINK_RATE_LOW_PER_MIN  = 4    # < this/min = staring / microsleep risk
BLINK_WINDOW_SEC        = 90   # rolling window — longer window = more stable rate estimate

# ── Head Nod Detection ────────────────────────────────────────────────────────
HEAD_NOD_DROP_RATIO     = 0.04  # nose drops > 4% of frame height = one nod
HEAD_NOD_RECOVER_RATIO  = 0.02  # must recover by 2% to confirm nod
HEAD_NOD_ALERT_COUNT    = 5     # raised from 3 → 5 nods in window to alert
HEAD_NOD_WINDOW_SEC     = 60    # wider window = less sensitive to brief head movement

# ── Gaze Tracking (iris vs eye-corners ratio) ─────────────────────────────────
GAZE_SIDE_THRESHOLD     = 0.28  # iris ratio < this or > (1-this) = looking away
GAZE_DOWN_THRESHOLD     = 0.72  # iris ratio Y > this = looking down (phone/lap)
GAZE_OFF_SECONDS        = 3.0   # sustained off-road gaze = distraction alert

# ── Seatbelt ─────────────────────────────────────────────────────────────────
SEATBELT_MISSING_SEC    = 4.0   # no seatbelt detected for this long = alert

# ── Night Mode (CLAHE) ────────────────────────────────────────────────────────
NIGHT_BRIGHTNESS_THRESH = 80    # mean frame brightness below this = apply CLAHE
