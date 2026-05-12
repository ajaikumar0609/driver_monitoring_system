"""
alerts/tamil_alert.py — Tamil voice alert manager

Audio priority per alert:
  1. Pre-recorded .mp3 from audio/ folder  (pygame)
  2. gTTS-generated Tamil speech, cached locally
  3. pyttsx3 English fallback
  4. Console print

Cooldown: same alert type cannot fire twice within ALERT_COOLDOWN_SEC seconds.
Every alert is logged to SQLite.
GPIO buzzer on Raspberry Pi (skipped in demo mode).
"""

import os
import time
import threading
import sqlite3

from config import ALERT_COOLDOWN_SEC, ALERT_COOLDOWNS, DB_PATH

# ── Audio phrase table ────────────────────────────────────────────────────────
# key → (tamil_text, english_text, mp3_filename)
PHRASES: dict[str, tuple[str, str, str]] = {
    "microsleep":  (
        "தூங்காதீங்க! விழி துறந்து பாருங்க!",
        "Don't sleep! Open your eyes!",
        "thungathinga.mp3",
    ),
    "drowsy": (
        "மெதுவா தூக்கம் வருது! கவனமா ஓட்டுங்க!",
        "Getting drowsy! Drive carefully!",
        "thungathinga.mp3",
    ),
    "yawn": (
        "கொட்டாவி வருது! ஓரம் நிறுத்துங்க!",
        "Yawning! Pull over safely!",
        "kottavi.mp3",
    ),
    "distraction": (
        "கவனம்! ரோட்ட பாருங்க!",
        "Attention! Look at the road!",
        "thungathinga.mp3",
    ),
    "phone": (
        "போன் வேண்டாம்! ரோட்ட பாருங்க!",
        "No phone! Watch the road!",
        "phone.mp3",
    ),
    "unconscious": (
        "ஓட்டுனர் இல்லை! வாகனம் நிறுத்துங்க!",
        "Driver missing! Stop vehicle!",
        "danger.mp3",
    ),
    "wrong_way": (
        "தவறான திசையில் போகிறீர்கள்! திரும்புங்க!",
        "Wrong way! Turn around!",
        "wrong_way.mp3",
    ),
    "danger": (
        "ஆபத்து! உடனே நிறுத்துங்க!",
        "Danger! Stop immediately!",
        "danger.mp3",
    ),
    # ── New advanced alerts ───────────────────────────────────────────────
    "head_nod": (
        "தலை சாயுது! வாகனம் நிறுத்தி ஓய்வு எடுங்க!",
        "Head nodding! Stop and rest immediately!",
        "head_nod.mp3",
    ),
    "high_blink_rate": (
        "கண்கள் சோர்வாக இருக்கிறது! கவனமாக ஓட்டுங்க!",
        "Eyes are fatigued! Drive carefully!",
        "thungathinga.mp3",
    ),
    "gaze_off": (
        "கண்களை ரோட்டில் வையுங்க! திசை திரும்பாதீர்கள்!",
        "Keep eyes on road! Don't look away!",
        "thungathinga.mp3",
    ),
    "no_seatbelt": (
        "சீட் பெல்ட் போடுங்க! உயிர் பாதுகாப்பு முக்கியம்!",
        "Wear your seatbelt! Safety first!",
        "no_seatbelt.mp3",
    ),
}

AUDIO_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "audio")

# ── Optional dependency flags ─────────────────────────────────────────────────

_pygame_ok   = False
_pyttsx3_ok  = False

try:
    import pygame
    pygame.mixer.init()
    _pygame_ok = True
except Exception as _e:
    print(f"[Alert] pygame unavailable: {_e}")

try:
    import pyttsx3
    _pyttsx3_ok = True
except Exception as _e:
    print(f"[Alert] pyttsx3 unavailable: {_e}")


# ── gTTS helper ───────────────────────────────────────────────────────────────

def _gtts_generate(text: str, out_path: str) -> bool:
    """Generate Tamil .mp3 via gTTS and save to out_path. Returns True on success."""
    try:
        from gtts import gTTS
        tts = gTTS(text=text, lang="ta")
        tts.save(out_path)
        return True
    except Exception as e:
        print(f"[Alert] gTTS generation failed: {e}")
        return False


# ── Main class ────────────────────────────────────────────────────────────────

class AlertManager:

    def __init__(self, demo_mode: bool = False, buzzer_pin: int = 18):
        self.demo_mode  = demo_mode
        self.buzzer_pin = buzzer_pin

        self._cooldowns: dict[str, float] = {}
        self._lock = threading.Lock()

        self._gpio          = None
        self._gpio_ok       = False

        self._init_gpio()
        self._init_db()

    # ── GPIO (Pi only) ─────────────────────────────────────────────────────

    def _init_gpio(self):
        if self.demo_mode:
            return
        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.buzzer_pin, GPIO.OUT, initial=GPIO.LOW)
            self._gpio    = GPIO
            self._gpio_ok = True
            print("[Alert] GPIO buzzer initialized")
        except Exception as e:
            print(f"[Alert] GPIO not available: {e}")

    def _buzz(self, duration: float = 0.5):
        def _do():
            if self.demo_mode:
                print(f"[Buzzer] BUZZ {duration}s")
                return
            if self._gpio_ok:
                try:
                    self._gpio.output(self.buzzer_pin, self._gpio.HIGH)
                    time.sleep(duration)
                    self._gpio.output(self.buzzer_pin, self._gpio.LOW)
                except Exception as e:
                    print(f"[Buzzer] error: {e}")
        threading.Thread(target=_do, daemon=True, name="Buzzer").start()

    # ── SQLite logging ─────────────────────────────────────────────────────

    def _init_db(self):
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alert_log (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp  TEXT    NOT NULL,
                    alert_type TEXT    NOT NULL,
                    severity   INTEGER DEFAULT 1,
                    duration   REAL    DEFAULT 0
                )
            """)
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[Alert] DB init failed: {e}")

    def _log(self, alert_type: str, severity: int, duration: float):
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.execute(
                "INSERT INTO alert_log (timestamp, alert_type, severity, duration)"
                " VALUES (?, ?, ?, ?)",
                (time.strftime("%Y-%m-%d %H:%M:%S"), alert_type, severity, duration),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[Alert] DB log error: {e}")

    # ── Audio playback ─────────────────────────────────────────────────────

    def _play_audio(self, alert_type: str, tamil: str, english: str, mp3_file: str):
        def _do():
            mp3_path = os.path.join(AUDIO_DIR, mp3_file)

            # 1. Pre-recorded mp3
            if _pygame_ok and os.path.isfile(mp3_path):
                try:
                    pygame.mixer.music.load(mp3_path)
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.05)
                    return
                except Exception as e:
                    print(f"[Alert] pygame play failed: {e}")

            # 2. gTTS cached mp3
            gtts_cache = os.path.join(AUDIO_DIR, f"gtts_{alert_type}.mp3")
            generated  = os.path.isfile(gtts_cache)
            if not generated:
                generated = _gtts_generate(tamil, gtts_cache)
            if generated and _pygame_ok and os.path.isfile(gtts_cache):
                try:
                    pygame.mixer.music.load(gtts_cache)
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.05)
                    return
                except Exception as e:
                    print(f"[Alert] gTTS play failed: {e}")

            # 3. Force-generate gTTS Tamil mp3 and play (even if pygame had
            #    already failed once — try again with the freshly saved file)
            if not generated:
                generated = _gtts_generate(tamil, gtts_cache)
            if generated and _pygame_ok and os.path.isfile(gtts_cache):
                try:
                    pygame.mixer.music.load(gtts_cache)
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.05)
                    return
                except Exception as e:
                    print(f"[Alert] gTTS retry play failed: {e}")

            # 4. pyttsx3 — try Tamil via macOS 'say' command first
            try:
                import subprocess
                subprocess.run(
                    ["say", "-v", "Lekha", tamil],
                    timeout=10, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass

            # 5. Console
            print(f"[ALERT] {alert_type.upper()}: {tamil}")

        threading.Thread(
            target=_do, daemon=True, name=f"Alert-{alert_type}"
        ).start()

    # ── Public API ─────────────────────────────────────────────────────────

    def trigger(self, alert_type: str, severity: int = 1, duration: float = 0.0):
        """Fire an alert if cooldown has elapsed. Thread-safe."""
        now = time.time()
        cooldown = ALERT_COOLDOWNS.get(alert_type, ALERT_COOLDOWN_SEC)
        with self._lock:
            if now - self._cooldowns.get(alert_type, 0.0) < cooldown:
                return
            self._cooldowns[alert_type] = now

        info = PHRASES.get(alert_type)
        if info is None:
            print(f"[Alert] Unknown alert type: {alert_type!r}")
            return

        tamil, english, mp3_file = info
        print(f"[Alert] >>> {alert_type.upper()}: {english}")
        self._buzz()
        self._play_audio(alert_type, tamil, english, mp3_file)
        self._log(alert_type, severity, duration)

    def get_phrase(self, alert_type: str) -> tuple[str, str]:
        """Returns (tamil_text, english_text) for dashboard display."""
        info = PHRASES.get(alert_type)
        if info:
            return info[0], info[1]
        return "", ""

    def cleanup(self):
        if self._gpio_ok:
            try:
                self._gpio.cleanup()
            except Exception:
                pass
