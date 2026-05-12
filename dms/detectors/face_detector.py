"""
detectors/face_detector.py — MediaPipe Face Landmarker detector (Tasks API)

Detects:
  • EAR      — Eye Aspect Ratio → eye closure / microsleep / PERCLOS
  • MAR      — Mouth Aspect Ratio → yawn detection
  • Blink rate  — blinks/min rolling window (high = fatigue)
  • Head pose   — 3-D solvePnP pitch/yaw → distraction + nod detection
  • Gaze        — iris position maps to gaze direction (L/R/DOWN/CENTER)
  • No face     — driver absent / unconscious alert

Single, non-duplicated class.  Uses MediaPipe Tasks API (mediapipe >= 0.10.11).
"""

import os
import time
import math
import urllib.request
import collections

import cv2
import numpy as np

try:
    import mediapipe as mp
    _MP_AVAILABLE = True
except ImportError:
    _MP_AVAILABLE = False
    print("[FaceDetector] mediapipe not installed — face detection disabled")

from config import (
    EAR_THRESHOLD, EAR_CONSEC_FRAMES, MAR_THRESHOLD,
    MICROSLEEP_SECONDS, YAWN_CONFIRM_MS,
    PERCLOS_WINDOW_SEC, PERCLOS_DROWSY_PCT,
    HEAD_DEVIATION_DEG, DISTRACTION_SECONDS,
    NO_FACE_SECONDS, EXTENDED_CLOSURE_SECONDS,
    BLINK_RATE_HIGH_PER_MIN, BLINK_RATE_LOW_PER_MIN, BLINK_WINDOW_SEC,
    HEAD_NOD_DROP_RATIO, HEAD_NOD_RECOVER_RATIO,
    HEAD_NOD_ALERT_COUNT, HEAD_NOD_WINDOW_SEC,
    GAZE_SIDE_THRESHOLD, GAZE_DOWN_THRESHOLD, GAZE_OFF_SECONDS,
)

# ── Model path ────────────────────────────────────────────────────────────────
_MODEL_FILENAME = "face_landmarker.task"
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


def _find_or_download_model() -> str | None:
    candidates = [
        _MODEL_FILENAME,
        os.path.join(os.path.dirname(__file__), "..", _MODEL_FILENAME),
        os.path.join(os.path.dirname(__file__), _MODEL_FILENAME),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    dest = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", _MODEL_FILENAME)
    )
    try:
        print(f"[FaceDetector] Downloading {_MODEL_FILENAME}…")
        urllib.request.urlretrieve(_MODEL_URL, dest)
        print(f"[FaceDetector] Model saved to {dest}")
        return dest
    except Exception as e:
        print(f"[FaceDetector] Model download failed: {e}")
        return None


# ── MediaPipe landmark indices ────────────────────────────────────────────────
LEFT_EYE        = [33, 160, 158, 133, 153, 144]
RIGHT_EYE       = [362, 385, 387, 263, 373, 380]
MOUTH_VERTICAL  = [13, 14]
MOUTH_HORIZ     = [78, 308]
NOSE_TIP        = 4
LEFT_EYE_OUTER  = 33
LEFT_EYE_INNER  = 133
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
LEFT_EYE_TOP    = 159
LEFT_EYE_BOT    = 145
RIGHT_EYE_TOP   = 386
RIGHT_EYE_BOT   = 374
LEFT_IRIS       = 468          # requires FaceLandmarker with 478 landmarks
RIGHT_IRIS      = 473

# ── 3-D head-pose model points (canonical face, mm) ──────────────────────────
# Corresponding 2-D landmark indices: nose-bridge, chin, eye outer corners,
# mouth corners — gives a stable, well-distributed set for solvePnP.
_HP_IDX = [1, 152, 263, 33, 287, 57]
_HP_3D  = np.array([
    [  0.0,    0.0,    0.0],   # nose bridge  (1)
    [  0.0, -330.0,  -65.0],   # chin         (152)
    [-225.0,  170.0, -135.0],  # L eye outer  (263)
    [ 225.0,  170.0, -135.0],  # R eye outer  (33)
    [-150.0, -150.0, -125.0],  # L mouth      (287)
    [ 150.0, -150.0, -125.0],  # R mouth      (57)
], dtype=np.float64)

# ── Faint mesh connections for drawing ───────────────────────────────────────
_MESH_CONNECTIONS = [
    (10,338),(338,297),(297,332),(332,284),(284,251),(251,389),(389,356),
    (356,454),(454,323),(323,361),(361,288),(288,397),(397,365),(365,379),
    (379,378),(378,400),(400,377),(377,152),(152,148),(148,176),(176,149),
    (149,150),(150,136),(136,172),(172,58),(58,132),(132,93),(93,234),
    (234,127),(127,162),(162,21),(21,54),(54,103),(103,67),(67,109),(109,10),
]

GAZE_CENTER = "CENTER"
GAZE_LEFT   = "LEFT"
GAZE_RIGHT  = "RIGHT"
GAZE_DOWN   = "DOWN"


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _ear(landmarks, indices, w, h):
    """Eye Aspect Ratio = (|p1-p5| + |p2-p4|) / (2 * |p0-p3|)."""
    pts        = [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]
    vertical   = _dist(pts[1], pts[5]) + _dist(pts[2], pts[4])
    horizontal = _dist(pts[0], pts[3])
    return vertical / (2.0 * horizontal) if horizontal > 1e-6 else 0.0


def _mar(landmarks, v_idx, h_idx, w, h):
    """Mouth Aspect Ratio = vertical / horizontal opening."""
    top    = (landmarks[v_idx[0]].x * w, landmarks[v_idx[0]].y * h)
    bottom = (landmarks[v_idx[1]].x * w, landmarks[v_idx[1]].y * h)
    left   = (landmarks[h_idx[0]].x * w, landmarks[h_idx[0]].y * h)
    right  = (landmarks[h_idx[1]].x * w, landmarks[h_idx[1]].y * h)
    return _dist(top, bottom) / (_dist(left, right) + 1e-6)


def _head_pose_angles(lm, w, h) -> tuple[float, float, float]:
    """
    Estimate pitch / yaw / roll (degrees) via solvePnP on 6 stable landmarks.
    pitch positive = head tilting down
    yaw   positive = head turning right
    """
    pts2d = np.array(
        [(lm[i].x * w, lm[i].y * h) for i in _HP_IDX],
        dtype=np.float64,
    )
    focal      = float(w)
    cam_matrix = np.array(
        [[focal, 0, w / 2.0],
         [0, focal, h / 2.0],
         [0,     0,       1]], dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(
        _HP_3D, pts2d, cam_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _   = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    return float(angles[0]), float(angles[1]), float(angles[2])


def _gaze_direction(lm, w, h) -> tuple[str, float, float]:
    """
    Map iris position to gaze label using eye-corner bounding box.
    Requires 478-landmark model (iris at indices 468, 473).
    Returns (label, horiz_ratio 0–1, vert_ratio 0–1).
    """
    if len(lm) < 478:
        return GAZE_CENTER, 0.5, 0.5

    iris_x = (lm[LEFT_IRIS].x + lm[RIGHT_IRIS].x) / 2.0
    iris_y = (lm[LEFT_IRIS].y + lm[RIGHT_IRIS].y) / 2.0

    # Horizontal: between OUTER left and OUTER right eye corners
    x_min  = lm[LEFT_EYE_OUTER].x   # landmark 33  is the outer-LEFT  corner
    x_max  = lm[RIGHT_EYE_OUTER].x  # landmark 263 is the outer-RIGHT corner
    span_h = x_max - x_min
    h_ratio = (iris_x - x_min) / span_h if span_h > 1e-6 else 0.5

    # Vertical: between top and bottom eyelids
    y_min  = min(lm[LEFT_EYE_TOP].y,  lm[RIGHT_EYE_TOP].y)
    y_max  = max(lm[LEFT_EYE_BOT].y,  lm[RIGHT_EYE_BOT].y)
    span_v = y_max - y_min
    v_ratio = (iris_y - y_min) / span_v if span_v > 1e-6 else 0.5

    if v_ratio > GAZE_DOWN_THRESHOLD:
        label = GAZE_DOWN
    elif h_ratio < GAZE_SIDE_THRESHOLD:
        label = GAZE_LEFT
    elif h_ratio > (1.0 - GAZE_SIDE_THRESHOLD):
        label = GAZE_RIGHT
    else:
        label = GAZE_CENTER

    return label, h_ratio, v_ratio


# ── Main class ────────────────────────────────────────────────────────────────

class FaceDetector:

    def __init__(self, alert_callback=None):
        self.alert_callback = alert_callback or (lambda t: None)
        self._landmarker    = None

        if _MP_AVAILABLE:
            model_path = _find_or_download_model()
            if model_path:
                try:
                    BaseOptions        = mp.tasks.BaseOptions
                    FaceLandmarker     = mp.tasks.vision.FaceLandmarker
                    FaceLandmarkerOpts = mp.tasks.vision.FaceLandmarkerOptions
                    VisionRunningMode  = mp.tasks.vision.RunningMode
                    options = FaceLandmarkerOpts(
                        base_options=BaseOptions(model_asset_path=model_path),
                        running_mode=VisionRunningMode.IMAGE,
                        num_faces=1,
                        min_face_detection_confidence=0.5,
                        min_face_presence_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
                    self._landmarker = FaceLandmarker.create_from_options(options)
                    print("[FaceDetector] Landmarker ready")
                except Exception as e:
                    print(f"[FaceDetector] Init error: {e}")
            else:
                print("[FaceDetector] No model file — face detection disabled")

        # ── EAR / PERCLOS / microsleep ────────────────────────────────────────
        self.eyes_closed_since = None
        self.microsleep_secs   = 0.0
        self._perclos_buf: collections.deque = collections.deque()
        self.perclos_value     = 0.0

        # ── EAR smoothing (5-frame rolling average to kill jitter) ────────────
        self._ear_buf: collections.deque = collections.deque(maxlen=5)

        # ── EAR auto-calibration ──────────────────────────────────────────────
        # Collect open-eye EAR samples for the first N frames, then set the
        # threshold as 75 % of the person's natural open-eye EAR.
        # This adapts to each person's face shape automatically.
        self._cal_samples: list[float] = []
        self._cal_done     = False
        self._ear_threshold = EAR_THRESHOLD   # starts at config default

        # ── Consecutive-frames gate for eye closure ───────────────────────────
        # Eyes are only declared "closed" for alert purposes after
        # EAR_CONSEC_FRAMES consecutive frames below threshold.
        # This eliminates false triggers from blinks and brief droops.
        self._below_thresh_streak = 0

        # ── Blink rate ────────────────────────────────────────────────────────
        self._prev_eyes_closed = False
        self._closed_streak    = 0          # consecutive closed-eye frames
        self._blink_times: collections.deque = collections.deque()
        self.blink_rate = 0.0

        # ── Yawn ──────────────────────────────────────────────────────────────
        self.yawn_start = None
        self.yawn_count = 0

        # ── 3-D head pose & distraction ───────────────────────────────────────
        self.distraction_start = None
        self._pitch_history: collections.deque = collections.deque(maxlen=12)

        # ── Head nod (pitch-drop) ─────────────────────────────────────────────
        self._nod_in_progress = False
        self._nod_trough_pitch: float | None = None
        self._nod_times: collections.deque = collections.deque()
        self.nod_count = 0

        # ── Gaze ──────────────────────────────────────────────────────────────
        self.gaze_label      = GAZE_CENTER
        self._gaze_off_since = None

        # ── No-face timer ─────────────────────────────────────────────────────
        self.no_face_since = None

        # ── Extended closure (eyes shut ≥ 6 s) ───────────────────────────────
        self._extended_closure_alerted = False

        self._last_result: dict = {}

    # ── PERCLOS rolling window ────────────────────────────────────────────────

    def _update_perclos(self, eyes_closed: bool):
        now    = time.time()
        cutoff = now - PERCLOS_WINDOW_SEC
        self._perclos_buf.append((now, eyes_closed))
        while self._perclos_buf and self._perclos_buf[0][0] < cutoff:
            self._perclos_buf.popleft()
        n = len(self._perclos_buf)
        self.perclos_value = (
            sum(1 for _, c in self._perclos_buf if c) / n * 100.0 if n else 0.0
        )

    # ── Blink rate (open→closed transitions / min, with jitter filter) ───────

    def _update_blink_rate(self, eyes_closed: bool):
        now = time.time()
        # Track consecutive closed frames
        if eyes_closed:
            self._closed_streak += 1
        else:
            # Count as a real blink only if eyes were closed for 2–25 frames.
            # < 2 frames = jitter noise.  > 25 frames = microsleep, not a blink.
            if 2 <= self._closed_streak <= 25:
                self._blink_times.append(now)
            self._closed_streak = 0
        self._prev_eyes_closed = eyes_closed
        # Prune blinks outside the rolling window
        cutoff = now - BLINK_WINDOW_SEC
        while self._blink_times and self._blink_times[0] < cutoff:
            self._blink_times.popleft()
        # Always divide by the full window so early blinks don't inflate rate
        self.blink_rate = len(self._blink_times) / (BLINK_WINDOW_SEC / 60.0)

    # ── Head-nod detector (pitch angle drops then recovers) ──────────────────

    _NOD_DROP_DEG    = 18.0  # pitch must fall ≥ 18° to count (raised from 14° to cut false nods)
    _NOD_RECOVER_DEG = 10.0  # then recover ≥ 10° to confirm

    def _update_nod(self, pitch: float):
        now = time.time()
        self._pitch_history.append(pitch)
        if len(self._pitch_history) < 6:
            return

        recent = list(self._pitch_history)
        # "drop" = pitch fell (became more negative / head went down)
        drop = recent[-6] - recent[-1]      # positive = dropped

        if not self._nod_in_progress and drop >= self._NOD_DROP_DEG:
            self._nod_in_progress  = True
            self._nod_trough_pitch = recent[-1]

        if self._nod_in_progress:
            if recent[-1] < (self._nod_trough_pitch or 0.0):
                self._nod_trough_pitch = recent[-1]  # track deepest dip
            recovery = recent[-1] - (self._nod_trough_pitch or 0.0)
            if recovery >= self._NOD_RECOVER_DEG:
                self._nod_in_progress  = False
                self._nod_trough_pitch = None
                self._nod_times.append(now)
                self.nod_count += 1

        # Prune old nods outside the rolling window
        cutoff = now - HEAD_NOD_WINDOW_SEC
        while self._nod_times and self._nod_times[0] < cutoff:
            self._nod_times.popleft()

        if len(self._nod_times) >= HEAD_NOD_ALERT_COUNT:
            self.alert_callback("head_nod")
            self._nod_times.clear()

    # ── Main processing ───────────────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> dict:
        h, w = frame.shape[:2]
        now  = time.time()

        ear = mar = head_dev = pitch = yaw = roll = 0.0
        gaze_h = gaze_v = 0.5
        eyes_closed = yawning = distracted = face_detected = False
        microsleep_secs = 0.0
        gaze_label = GAZE_CENTER

        # ── MediaPipe inference ───────────────────────────────────────────────
        face_landmarks_list = None
        if self._landmarker is not None:
            try:
                rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result   = self._landmarker.detect(mp_image)
                if result.face_landmarks:
                    face_landmarks_list = result.face_landmarks[0]
            except Exception as e:
                print(f"[FaceDetector] detect error: {e}")

        if face_landmarks_list is not None:
            face_detected      = True
            self.no_face_since = None
            lm = face_landmarks_list

            self._draw_mesh(frame, lm, w, h)

            # ── EAR — eye closure ─────────────────────────────────────────────
            left_ear  = _ear(lm, LEFT_EYE,  w, h)
            right_ear = _ear(lm, RIGHT_EYE, w, h)
            raw_ear   = (left_ear + right_ear) / 2.0
            self._ear_buf.append(raw_ear)
            ear = sum(self._ear_buf) / len(self._ear_buf)   # smoothed

            # Auto-calibration: collect first 60 frames of open-eye EAR,
            # then set threshold = 75 % of the person's natural mean EAR.
            # We assume the driver's eyes are open during initial startup.
            if not self._cal_done:
                self._cal_samples.append(ear)
                if len(self._cal_samples) >= 60:
                    baseline = sum(self._cal_samples) / len(self._cal_samples)
                    self._ear_threshold = baseline * 0.75
                    self._cal_done = True
                    print(f"[FaceDetector] EAR calibrated: baseline={baseline:.3f}  "
                          f"threshold={self._ear_threshold:.3f}")

            # Consecutive-frames gate: only "closed" after N frames below threshold
            if ear < self._ear_threshold:
                self._below_thresh_streak += 1
            else:
                self._below_thresh_streak = 0
            eyes_closed = self._below_thresh_streak >= EAR_CONSEC_FRAMES

            self._update_perclos(eyes_closed)
            self._update_blink_rate(eyes_closed)

            if self.perclos_value >= PERCLOS_DROWSY_PCT:
                self.alert_callback("drowsy")
            if self.blink_rate > BLINK_RATE_HIGH_PER_MIN:
                self.alert_callback("high_blink_rate")

            # ── Microsleep (sustained closure) ────────────────────────────────
            if eyes_closed:
                if self.eyes_closed_since is None:
                    self.eyes_closed_since = now
                microsleep_secs      = now - self.eyes_closed_since
                self.microsleep_secs = microsleep_secs
                if microsleep_secs >= MICROSLEEP_SECONDS:
                    self.alert_callback("microsleep")
            else:
                self.eyes_closed_since = None
                self.microsleep_secs   = 0.0

            # ── MAR — yawn ────────────────────────────────────────────────────
            mar = _mar(lm, MOUTH_VERTICAL, MOUTH_HORIZ, w, h)
            if mar > MAR_THRESHOLD:
                if self.yawn_start is None:
                    self.yawn_start = now
                if (now - self.yawn_start) * 1000.0 >= YAWN_CONFIRM_MS:
                    yawning = True
                    self.alert_callback("yawn")
                    self.yawn_count += 1
                    self.yawn_start  = None   # reset to catch next yawn
            else:
                self.yawn_start = None

            # ── 3-D Head pose ─────────────────────────────────────────────────
            try:
                pitch, yaw, roll = _head_pose_angles(lm, w, h)
            except Exception:
                pitch = yaw = roll = 0.0

            head_dev = abs(yaw)   # horizontal deviation drives distraction alert

            if head_dev > HEAD_DEVIATION_DEG:
                if self.distraction_start is None:
                    self.distraction_start = now
                if (now - self.distraction_start) >= DISTRACTION_SECONDS:
                    distracted = True
                    self.alert_callback("distraction")
            else:
                self.distraction_start = None

            # ── Head nod (pitch history) ──────────────────────────────────────
            self._update_nod(pitch)

            # ── Iris gaze direction ───────────────────────────────────────────
            gaze_label, gaze_h, gaze_v = _gaze_direction(lm, w, h)
            self.gaze_label = gaze_label
            if gaze_label != GAZE_CENTER:
                if self._gaze_off_since is None:
                    self._gaze_off_since = now
                if (now - self._gaze_off_since) >= GAZE_OFF_SECONDS:
                    distracted = True
                    self.alert_callback("gaze_off")
            else:
                self._gaze_off_since = None

            # ── Iris visualisation ────────────────────────────────────────────
            if len(lm) >= 478:
                for iris_idx in (LEFT_IRIS, RIGHT_IRIS):
                    cx = int(lm[iris_idx].x * w)
                    cy = int(lm[iris_idx].y * h)
                    cv2.circle(frame, (cx, cy), 3, (255, 0, 255), -1)

        else:
            # No face in frame
            self._update_perclos(False)
            if self.no_face_since is None:
                self.no_face_since = now
            elif (now - self.no_face_since) >= NO_FACE_SECONDS:
                self.alert_callback("unconscious")

        # ── HUD overlay ───────────────────────────────────────────────────────
        cal_note = "" if self._cal_done else " (cal…)"
        hud = [
            (f"EAR: {ear:.2f} / {self._ear_threshold:.2f}{cal_note}", (10,  30), (0, 255, 255)),
            (f"MAR: {mar:.2f}",                   (10,  55), (0, 255, 0)),
            (f"PERCLOS: {self.perclos_value:.1f}%",(10,  80), (255, 200, 0)),
            (f"Pitch:{pitch:.1f} Yaw:{yaw:.1f}",  (10, 105), (200, 150, 255)),
            (f"Gaze: {gaze_label}",               (10, 130), (0, 200, 255)),
            (f"Blink/min: {self.blink_rate:.0f}", (10, 155), (150, 255, 150)),
            (f"Nods: {self.nod_count}",           (10, 180), (255, 140, 0)),
        ]
        for text, pos, color in hud:
            cv2.putText(
                frame, text, pos,
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1,
            )

        self._last_result = {
            "ear":             ear,
            "mar":             mar,
            "perclos":         self.perclos_value,
            "head_dev":        head_dev,
            "pitch":           pitch,
            "yaw":             yaw,
            "roll":            roll,
            "eyes_closed":     eyes_closed,
            "yawning":         yawning,
            "distracted":      distracted,
            "face_detected":   face_detected,
            "microsleep_secs": self.microsleep_secs,
            "yawn_count":      self.yawn_count,
            "blink_rate":      self.blink_rate,
            "nod_count":       self.nod_count,
            "gaze":            gaze_label,
            "gaze_h":          gaze_h,
            "gaze_v":          gaze_v,
        }
        return self._last_result

    # ── Drawing helpers ───────────────────────────────────────────────────────

    def _draw_mesh(self, frame, lm, w, h):
        # Eye contours — cyan
        for idx_set in (LEFT_EYE, RIGHT_EYE):
            pts = np.array(
                [(int(lm[i].x * w), int(lm[i].y * h)) for i in idx_set],
                dtype=np.int32,
            )
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=1)

        # Mouth landmark dots — green
        for i in MOUTH_VERTICAL + MOUTH_HORIZ:
            pt = (int(lm[i].x * w), int(lm[i].y * h))
            cv2.circle(frame, pt, 2, (0, 255, 0), -1)

        # Faint mesh outline — dark grey
        for u, v in _MESH_CONNECTIONS:
            p1 = (int(lm[u].x * w), int(lm[u].y * h))
            p2 = (int(lm[v].x * w), int(lm[v].y * h))
            cv2.line(frame, p1, p2, (40, 40, 40), 1)

    def release(self):
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
