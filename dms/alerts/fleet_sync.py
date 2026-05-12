"""
alerts/fleet_sync.py — SQLite event queue + fleet server sync

• log_event()     — write an alert to the local SQLite DB immediately
• sync_pending()  — POST unsynced rows to the fleet server when online
• check_signal()  — ping 8.8.8.8 to test connectivity
• FleetSyncWorker — background thread that calls sync_pending() every N seconds
"""

import time
import sqlite3
import subprocess
import threading

import requests

from config import DB_PATH, FLEET_SERVER_URL


# ── Connectivity check ────────────────────────────────────────────────────────

def check_signal() -> bool:
    """Return True if the device can reach the internet."""
    try:
        result = subprocess.run(
            ["ping", "-c", "1", "-W", "1", "8.8.8.8"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return result.returncode == 0
    except Exception:
        return False


# ── Database helpers ──────────────────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    """Return an open connection, creating the events table if needed."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp  TEXT    NOT NULL,
            alert_type TEXT    NOT NULL,
            severity   INTEGER DEFAULT 1,
            lat        REAL    DEFAULT 0,
            lon        REAL    DEFAULT 0,
            speed_kmh  REAL    DEFAULT 0,
            synced     INTEGER DEFAULT 0
        )
    """)
    conn.commit()
    return conn


# ── Public functions ──────────────────────────────────────────────────────────

def log_event(
    alert_type: str,
    severity:   int   = 1,
    lat:        float = 0.0,
    lon:        float = 0.0,
    speed:      float = 0.0,
) -> None:
    """Insert one event into the local database (non-blocking)."""
    try:
        conn = _get_conn()
        conn.execute(
            """
            INSERT INTO events (timestamp, alert_type, severity, lat, lon, speed_kmh)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (time.strftime("%Y-%m-%d %H:%M:%S"), alert_type, severity, lat, lon, speed),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[FleetSync] log_event error: {e}")


def sync_pending() -> None:
    """
    POST all unsynced events to the fleet server.
    Marks them synced=1 only after a 200 response to guarantee at-least-once delivery.
    """
    if not check_signal():
        return

    try:
        conn = _get_conn()
        rows = conn.execute(
            "SELECT id, timestamp, alert_type, severity, lat, lon, speed_kmh"
            " FROM events WHERE synced = 0"
        ).fetchall()

        if not rows:
            conn.close()
            return

        payload = [
            {
                "id":         r[0],
                "timestamp":  r[1],
                "alert_type": r[2],
                "severity":   r[3],
                "lat":        r[4],
                "lon":        r[5],
                "speed_kmh":  r[6],
            }
            for r in rows
        ]

        resp = requests.post(FLEET_SERVER_URL, json=payload, timeout=10)
        if resp.status_code == 200:
            ids = [r[0] for r in rows]
            placeholders = ",".join("?" * len(ids))
            conn.execute(
                f"UPDATE events SET synced = 1 WHERE id IN ({placeholders})", ids
            )
            conn.commit()
            print(f"[FleetSync] Synced {len(ids)} event(s)")
        else:
            print(f"[FleetSync] Server returned {resp.status_code}")

        conn.close()

    except requests.exceptions.RequestException as e:
        print(f"[FleetSync] Network error: {e}")
    except Exception as e:
        print(f"[FleetSync] sync_pending error: {e}")


# ── Background worker ─────────────────────────────────────────────────────────

class FleetSyncWorker:
    """Runs sync_pending() in a daemon thread every `interval` seconds."""

    def __init__(self, interval: int = 30):
        self._interval = interval
        self._stop     = threading.Event()

    def start(self) -> None:
        t = threading.Thread(
            target=self._loop, daemon=True, name="FleetSync-Thread"
        )
        t.start()
        print(f"[FleetSync] Worker started (interval={self._interval}s)")

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                sync_pending()
            except Exception as e:
                print(f"[FleetSync] Worker error: {e}")

    def stop(self) -> None:
        self._stop.set()
