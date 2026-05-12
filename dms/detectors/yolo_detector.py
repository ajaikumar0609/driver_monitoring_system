"""
detectors/yolo_detector.py — YOLOv8n object detector

Detects:
  • Cell phone (COCO class 67) in driver zone → phone alert
  • Person presence (COCO class 0) to confirm driver is seated
  • Seatbelt presence via Hough-line analysis on the chest ROI
  • Night-mode CLAHE preprocessing when frame is dark

Runs YOLO on every 3rd frame to conserve CPU on Raspberry Pi 4.
"""

import time
import cv2
import numpy as np

from config import (
    PHONE_CONFIDENCE, NO_FACE_SECONDS,
    SEATBELT_MISSING_SEC, NIGHT_BRIGHTNESS_THRESH,
)

try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False
    print("[YOLO] ultralytics not installed — YOLO detection disabled")

COCO_PHONE  = 67
COCO_PERSON = 0

# CLAHE object — reused across frames
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def apply_clahe_if_dark(frame: np.ndarray) -> np.ndarray:
    """Return contrast-enhanced frame when lighting is below threshold."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(cv2.mean(gray)[0])
    if brightness < NIGHT_BRIGHTNESS_THRESH:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = _clahe.apply(l)
        lab_eq = cv2.merge([l_eq, a, b])
        enhanced = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
        # Overlay night-mode indicator
        cv2.putText(
            enhanced, f"NIGHT MODE ({brightness:.0f})", (10, frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 200, 255), 2,
        )
        return enhanced, True, brightness
    return frame, False, brightness


def detect_seatbelt(frame: np.ndarray, person_box: tuple | None) -> bool:
    """
    Detects a seatbelt diagonal strap crossing the driver's chest.

    Strict criteria to avoid false positives from necklaces / shirt edges:
      - Line must be ≥ 55 px long (necklaces are short)
      - Angle must be 28–58° (diagonal shoulder-to-hip strap angle)
      - At least 2 such lines required (eliminates single stray edges)
      - The strap must span > 30% of the ROI height (a necklace sits near the top)
    """
    if person_box is None:
        return False
    try:
        x1, y1, x2, y2 = person_box
        bh = y2 - y1
        bw = x2 - x1
        if bh < 30 or bw < 20:
            return False

        # Chest ROI: 25–70% of body height, inner 20–80% width
        ry1 = y1 + int(bh * 0.25)
        ry2 = y1 + int(bh * 0.70)
        rx1 = x1 + int(bw * 0.15)
        rx2 = x1 + int(bw * 0.85)
        fh, fw = frame.shape[:2]
        ry1 = max(0, ry1);  ry2 = min(fh, ry2)
        rx1 = max(0, rx1);  rx2 = min(fw, rx2)
        roi_h = ry2 - ry1;  roi_w = rx2 - rx1
        if roi_h < 20 or roi_w < 20:
            return False

        roi  = frame[ry1:ry2, rx1:rx2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Blur to reduce noise from clothing texture
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(gray, 40, 120)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=35,           # stronger vote required
            minLineLength=55,       # short lines (necklaces) ignored
            maxLineGap=12,
        )
        if lines is None:
            return False

        good_lines = []
        min_span = roi_h * 0.30     # strap must span ≥ 30% of ROI height

        for line in lines:
            x_a, y_a, x_b, y_b = line[0]
            dx = x_b - x_a
            dy = y_b - y_a
            length = math.hypot(dx, dy)
            if length < 55:
                continue
            if abs(dx) < 1:
                continue
            angle = abs(math.degrees(math.atan2(abs(dy), abs(dx))))
            # Seatbelt crosses from upper-shoulder to lower-torso (28–58°)
            if 28 <= angle <= 58:
                # Require the line to span enough vertical ROI height
                y_span = abs(y_b - y_a)
                if y_span >= min_span:
                    good_lines.append((rx1 + x_a, ry1 + y_a,
                                       rx1 + x_b, ry1 + y_b))

        # Need at least 2 qualifying lines to confirm a strap
        if len(good_lines) >= 2:
            for (xa, ya, xb, yb) in good_lines[:3]:
                cv2.line(frame, (xa, ya), (xb, yb), (0, 255, 100), 2)
            return True
        return False
    except Exception:
        return False


# How many consecutive YOLO frames must agree before flipping seatbelt state
_SEATBELT_CONFIRM_FRAMES = 4


import math


class YoloDetector:

    def __init__(self, alert_callback=None):
        self.alert_callback = alert_callback or (lambda t: None)
        self._model         = None
        self._frame_count   = 0
        self._person_box    = None      # last known driver bounding box

        # Seatbelt state
        self._no_seatbelt_since   = None
        self._seatbelt_vote_buf   = []  # rolling last N raw boolean detections
        self._seatbelt_confirmed  = True  # debounced state shown to the rest of system

        self._last_result = {
            "phone_detected":   False,
            "phone_confidence": 0.0,
            "person_present":   True,
            "seatbelt":         True,
            "night_mode":       False,
            "brightness":       128.0,
        }

        if _YOLO_AVAILABLE:
            try:
                self._model = YOLO("yolov8n.pt")
                print("[YOLO] yolov8n.pt loaded")
            except Exception as e:
                print(f"[YOLO] Model load failed: {e}")

    def process(self, frame: np.ndarray, face_detected: bool = True) -> dict:
        self._frame_count += 1

        # ── CLAHE night-mode pre-processing (every frame, cheap) ──────────
        frame[:], night_mode, brightness = apply_clahe_if_dark(frame)

        # ── YOLO (every 2nd frame — better detection vs CPU trade-off) ────────
        if self._frame_count % 2 != 0 or self._model is None:
            self._last_result["night_mode"]  = night_mode
            self._last_result["brightness"]  = brightness
            return self._last_result

        h, w = frame.shape[:2]
        driver_zone_x = w // 2

        phone_detected   = False
        phone_confidence = 0.0
        person_present   = False
        self._person_box = None

        try:
            results = self._model(frame, verbose=False, conf=0.20)[0]
            for box in results.boxes:
                cls  = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2

                if cls == COCO_PHONE:
                    # Phone detected anywhere in the frame counts (driver holds on any side)
                    if conf >= PHONE_CONFIDENCE:
                        phone_detected   = True
                        phone_confidence = conf
                        self.alert_callback("phone")
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        frame, f"PHONE {conf:.2f}", (x1, max(y1 - 8, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2,
                    )

                elif cls == COCO_PERSON:
                    person_present   = True
                    self._person_box = (x1, y1, x2, y2)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(
                        frame, f"PERSON {conf:.2f}", (x1, max(y1 - 8, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2,
                    )

        except Exception as e:
            print(f"[YOLO] Inference error: {e}")

        # ── Seatbelt check ─────────────────────────────────────────────────
        raw_seatbelt = True
        if person_present and self._person_box is not None:
            raw_seatbelt = detect_seatbelt(frame, self._person_box)

        # Debounce: keep last N raw results; only flip state when all agree
        self._seatbelt_vote_buf.append(raw_seatbelt)
        if len(self._seatbelt_vote_buf) > _SEATBELT_CONFIRM_FRAMES:
            self._seatbelt_vote_buf.pop(0)
        if len(self._seatbelt_vote_buf) == _SEATBELT_CONFIRM_FRAMES:
            # All frames say no seatbelt → confirmed missing
            if not any(self._seatbelt_vote_buf):
                self._seatbelt_confirmed = False
            # All frames say seatbelt present → confirmed present
            elif all(self._seatbelt_vote_buf):
                self._seatbelt_confirmed = True

        seatbelt = self._seatbelt_confirmed

        if person_present:
            now = time.time()
            if not seatbelt:
                if self._no_seatbelt_since is None:
                    self._no_seatbelt_since = now
                elif (now - self._no_seatbelt_since) >= SEATBELT_MISSING_SEC:
                    self.alert_callback("no_seatbelt")
                    self._no_seatbelt_since = now  # re-arm for repeat alerts
            else:
                self._no_seatbelt_since = None

        # Draw seatbelt status badge on frame
        if person_present:
            label = "SEATBELT OK" if seatbelt else "NO SEATBELT!"
            color = (0, 220, 50)   if seatbelt else (0, 40, 255)
            cv2.putText(frame, label, (w - 210, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2)

        # ── Unconscious cross-check ────────────────────────────────────────
        if not person_present and not face_detected:
            self.alert_callback("unconscious")

        self._last_result = {
            "phone_detected":   phone_detected,
            "phone_confidence": phone_confidence,
            "person_present":   person_present,
            "seatbelt":         seatbelt,
            "night_mode":       night_mode,
            "brightness":       brightness,
        }
        return self._last_result

    def release(self):
        pass
