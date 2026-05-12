"""
main.py — DMS Entry Point

Threads:
  Thread-1  Camera loop — face detector every frame, YOLO every 3rd frame
  Thread-2  GPS monitor loop (GpsMonitor.start())
  Thread-3  Fleet sync loop  (FleetSyncWorker.start())
  Main      Tkinter dashboard (must run on main thread)

Usage:
  python main.py          # Real mode  (GPS serial + GPIO buzzer)
  python main.py --demo   # Demo mode  (laptop webcam, no serial/GPIO)
"""

import sys
import time
import argparse
import threading

import cv2
import numpy as np
import tkinter as tk

from config import (
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT,
    GPS_PORT, GPS_BAUD, BUZZER_PIN,
    RISK_DROWSY, RISK_MICROSLEEP, RISK_YAWN,
    RISK_DISTRACTED, RISK_PHONE, RISK_WRONG_WAY,
    RISK_UNCONSCIOUS, RISK_DANGER_THRESHOLD,
    RISK_NO_SEATBELT, RISK_HEAD_NOD, RISK_HIGH_BLINK, RISK_GAZE_OFF,
    BLINK_RATE_HIGH_PER_MIN, HEAD_NOD_ALERT_COUNT,
    PERCLOS_DROWSY_PCT, MICROSLEEP_SECONDS,
    ALERT_COOLDOWN_SEC, ALERT_COOLDOWNS,
)
from detectors.face_detector import FaceDetector
from detectors.yolo_detector import YoloDetector
from detectors.gps_monitor   import GpsMonitor
from alerts.tamil_alert      import AlertManager
from alerts.fleet_sync       import FleetSyncWorker, log_event
from dashboard.ui            import DashboardUI


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Driver Monitoring System")
    p.add_argument(
        "--demo", action="store_true",
        help="Demo mode: laptop webcam, no GPS serial, no GPIO buzzer",
    )
    return p.parse_args()


# ── Risk scoring ──────────────────────────────────────────────────────────────

def compute_risk(face: dict, yolo: dict, gps: dict) -> int:
    score = 0

    perclos     = face.get("perclos",        0.0)
    micro_secs  = face.get("microsleep_secs", 0.0)
    blink_rate  = face.get("blink_rate",      0.0)
    nod_count   = face.get("nod_count",       0)
    gaze        = face.get("gaze",            "CENTER")

    # Drowsiness — scaled: 70-80% gets partial, ≥80% full
    if perclos >= PERCLOS_DROWSY_PCT:
        score += RISK_DROWSY
    elif perclos >= (PERCLOS_DROWSY_PCT * 0.85):
        score += RISK_DROWSY // 2

    # Microsleep — scaled by duration
    if face.get("eyes_closed") and micro_secs >= MICROSLEEP_SECONDS:
        score += RISK_MICROSLEEP
    elif face.get("eyes_closed") and micro_secs >= (MICROSLEEP_SECONDS * 0.6):
        score += RISK_MICROSLEEP // 3

    if face.get("yawning"):
        score += RISK_YAWN

    if face.get("distracted"):
        score += RISK_DISTRACTED

    if yolo.get("phone_detected"):
        score += RISK_PHONE

    if gps.get("wrong_way") or gps.get("one_way"):
        score += RISK_WRONG_WAY

    if not face.get("face_detected") and not yolo.get("person_present"):
        score += RISK_UNCONSCIOUS

    if not yolo.get("seatbelt", True):
        score += RISK_NO_SEATBELT

    # Head nod — progressive: partial score for early nods
    if nod_count >= HEAD_NOD_ALERT_COUNT:
        score += RISK_HEAD_NOD
    elif nod_count >= 1:
        score += RISK_HEAD_NOD // 3

    # High blink rate = fatigue
    if blink_rate > BLINK_RATE_HIGH_PER_MIN:
        score += RISK_HIGH_BLINK

    # Gaze off road
    if gaze not in ("CENTER", "", "—"):
        score += RISK_GAZE_OFF

    return min(score, 200)   # cap to avoid overflow in logging


# ── Camera / detection thread ─────────────────────────────────────────────────

def camera_loop(
    alert_mgr: AlertManager,
    gps_mon:   GpsMonitor,
    ui:        DashboardUI,
) -> None:
    # ── Open webcam ───────────────────────────────────────────────────────
    cap = None
    try:
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        if not cap.isOpened():
            print("[Camera] Could not open webcam — using blank frames")
            cap = None
    except Exception as e:
        print(f"[Camera] Init error: {e}")
        cap = None

    blank = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    cv2.putText(
        blank, "No Camera", (200, 240),
        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (60, 60, 60), 3,
    )

    # ── Alert callback (thread-safe) ──────────────────────────────────────
    _severity_map = {
        "microsleep": 5, "drowsy": 3, "yawn": 2,
        "distraction": 2, "phone": 4, "unconscious": 5,
        "wrong_way": 5, "danger": 5,
        "no_seatbelt": 3, "head_nod": 4,
        "high_blink_rate": 2, "gaze_off": 3,
    }
    # Per-alert last-fired timestamps — gate ALL side-effects (audio, log, UI)
    _alert_last: dict = {}

    def _alert(atype: str) -> None:
        now = time.time()
        cooldown = ALERT_COOLDOWNS.get(atype, ALERT_COOLDOWN_SEC)
        if now - _alert_last.get(atype, 0.0) < cooldown:
            return                        # still in cooldown — skip everything
        _alert_last[atype] = now

        gps = gps_mon.get_state()
        sev = _severity_map.get(atype, 1)
        alert_mgr.trigger(atype, severity=sev)
        log_event(
            atype, sev,
            gps.get("lat", 0), gps.get("lon", 0), gps.get("speed_kmh", 0),
        )
        tamil, _ = alert_mgr.get_phrase(atype)
        ui.show_alert(atype, tamil)

    # ── Detectors ─────────────────────────────────────────────────────────
    face_det = FaceDetector(alert_callback=_alert)
    yolo_det = YoloDetector(alert_callback=_alert)

    # Sustained-danger: only fire "danger" after risk stays critical for 3 s
    _danger_since: float | None = None
    _DANGER_SUSTAIN_SEC = 3.0

    # ── Main loop ─────────────────────────────────────────────────────────
    while True:
        try:
            if cap and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    frame = blank.copy()
            else:
                frame = blank.copy()
                time.sleep(0.033)

            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

            face_data = face_det.process(frame)
            yolo_data = yolo_det.process(
                frame, face_detected=face_data["face_detected"]
            )
            gps_data  = gps_mon.get_state()

            risk = compute_risk(face_data, yolo_data, gps_data)

            # Fire "danger" only after risk stays at/above threshold for 3 s
            _now = time.time()
            if risk >= RISK_DANGER_THRESHOLD:
                if _danger_since is None:
                    _danger_since = _now
                elif _now - _danger_since >= _DANGER_SUSTAIN_SEC:
                    _alert("danger")
                    ui.flash_danger()
            else:
                _danger_since = None

            ui.push_frame(frame)
            ui.push_data({
                **face_data,
                **yolo_data,
                "gps":  gps_data,
                "risk": risk,
            })

            # Light throttle — keeps frame rate ~30 FPS without burning CPU
            time.sleep(0.01)

        except Exception as e:
            print(f"[Camera Loop] Error: {e}")
            time.sleep(0.1)

    # Cleanup (unreachable in normal operation, kept for completeness)
    if cap:
        cap.release()
    face_det.release()


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()

    if args.demo:
        print("=" * 55)
        print("  DMS — DEMO MODE  (webcam | no GPS serial | no GPIO)")
        print("=" * 55)
    else:
        print("=" * 55)
        print("  DMS — REAL MODE  (GPS serial | GPIO buzzer)")
        print("=" * 55)

    # ── Alert manager ─────────────────────────────────────────────────────
    alert_mgr = AlertManager(demo_mode=args.demo, buzzer_pin=BUZZER_PIN)

    # ── GPS monitor ───────────────────────────────────────────────────────
    gps_mon = GpsMonitor(
        port=GPS_PORT,
        baud=GPS_BAUD,
        demo_mode=args.demo,
        alert_callback=lambda t: alert_mgr.trigger(t),
    )
    gps_mon.start()

    # ── Fleet sync ────────────────────────────────────────────────────────
    fleet = FleetSyncWorker(interval=30)
    fleet.start()

    # ── Tkinter root (must be created on main thread) ─────────────────────
    root = tk.Tk()
    ui   = DashboardUI(root)

    # ── Camera thread ─────────────────────────────────────────────────────
    cam_t = threading.Thread(
        target=camera_loop,
        args=(alert_mgr, gps_mon, ui),
        daemon=True,
        name="Camera-Thread",
    )
    cam_t.start()

    print("[DMS] All systems running.  Close the window or Ctrl-C to quit.")

    try:
        root.mainloop()
    except KeyboardInterrupt:
        print("\n[DMS] Interrupted — shutting down…")
    finally:
        fleet.stop()
        gps_mon.stop()
        alert_mgr.cleanup()
        print("[DMS] Goodbye.")


if __name__ == "__main__":
    main()
