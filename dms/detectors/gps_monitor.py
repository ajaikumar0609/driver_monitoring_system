"""
detectors/gps_monitor.py — GPS NMEA reader + wrong-way / one-way detection

• Reads GPRMC / GPVTG sentences from truck GPS via serial (pyserial + pynmea2)
• Compares truck heading to OSMnx road heading for wrong-way detection
• Caches road network locally (road_network.pkl) — works 100 % offline after
  the first download
• Falls back to simulated static GPS in --demo mode
"""

import os
import math
import time
import pickle
import threading
import subprocess

from config import WRONG_WAY_ANGLE_DEG

try:
    import serial
    import pynmea2
    _SERIAL_AVAILABLE = True
except ImportError:
    _SERIAL_AVAILABLE = False
    print("[GPS] pyserial / pynmea2 not installed — GPS serial disabled")

try:
    import osmnx as ox
    _OSM_AVAILABLE = True
except ImportError:
    _OSM_AVAILABLE = False
    print("[GPS] osmnx not installed — wrong-way detection disabled")

ROAD_CACHE_FILE = "road_network.pkl"
POLL_INTERVAL   = 1.0   # seconds between GPS reads

# Demo: static Chennai coordinates
_DEMO_LAT     = 13.0827
_DEMO_LON     = 80.2707
_DEMO_HEADING = 90.0
_DEMO_SPEED   = 45.0


# ── Geometry helpers ─────────────────────────────────────────────────────────

def _heading_diff(h1: float, h2: float) -> float:
    """Smallest absolute angular difference (0–180) between two headings."""
    diff = abs(h1 - h2) % 360
    return min(diff, 360 - diff)


def _nearest_road_heading(graph, lat: float, lon: float):
    """Return (road_heading_deg, is_oneway) for the nearest road edge."""
    try:
        node = ox.distance.nearest_nodes(graph, lon, lat)
        edges = list(graph.edges(node, data=True))
        if not edges:
            return None, False
        u, v, data = edges[0]
        nu = graph.nodes[u]
        nv = graph.nodes[v]
        dx = nv["x"] - nu["x"]
        dy = nv["y"] - nu["y"]
        heading   = math.degrees(math.atan2(dx, dy)) % 360
        is_oneway = bool(data.get("oneway", False))
        return heading, is_oneway
    except Exception as e:
        print(f"[GPS] road heading error: {e}")
        return None, False


# ── Monitor class ────────────────────────────────────────────────────────────

class GpsMonitor:

    def __init__(self, port=None, baud=9600, demo_mode=False, alert_callback=None):
        self.demo_mode      = demo_mode
        self.port           = port
        self.baud           = baud
        self.alert_callback = alert_callback or (lambda t: None)
        self._ser           = None
        self._graph         = None
        self._stop          = threading.Event()
        self._lock          = threading.Lock()

        self._state = {
            "lat":       0.0,
            "lon":       0.0,
            "speed_kmh": 0.0,
            "heading":   0.0,
            "wrong_way": False,
            "one_way":   False,
            "offline":   True,
        }

        if not demo_mode and _SERIAL_AVAILABLE and port:
            self._connect_serial()

        self._load_road_network()

    # ── Serial ────────────────────────────────────────────────────────────

    def _connect_serial(self):
        try:
            self._ser = serial.Serial(self.port, self.baud, timeout=1)
            print(f"[GPS] Serial connected on {self.port}")
        except Exception as e:
            print(f"[GPS] Serial connection failed: {e}")
            self._ser = None

    # ── Road network cache ─────────────────────────────────────────────────

    def _load_road_network(self):
        if not _OSM_AVAILABLE:
            return

        if os.path.exists(ROAD_CACHE_FILE):
            try:
                with open(ROAD_CACHE_FILE, "rb") as f:
                    self._graph = pickle.load(f)
                print("[GPS] Road network loaded from cache")
                return
            except Exception as e:
                print(f"[GPS] Cache load failed, re-downloading: {e}")

        # First-run download (needs internet once)
        try:
            lat = _DEMO_LAT
            lon = _DEMO_LON
            print("[GPS] Downloading road network for the first time…")
            self._graph = ox.graph_from_point(
                (lat, lon), dist=5000, network_type="drive"
            )
            with open(ROAD_CACHE_FILE, "wb") as f:
                pickle.dump(self._graph, f)
            print("[GPS] Road network cached to disk")
        except Exception as e:
            print(f"[GPS] Road network download failed: {e}")
            self._graph = None

    # ── NMEA parsing ───────────────────────────────────────────────────────

    def _parse_gps(self):
        if not self._ser or not self._ser.is_open:
            return None
        try:
            raw  = self._ser.readline()
            line = raw.decode("ascii", errors="ignore").strip()
            if not line.startswith("$"):
                return None
            msg = pynmea2.parse(line)

            if isinstance(msg, pynmea2.types.talker.RMC):
                if msg.status != "A":
                    return None
                speed_knots = float(msg.spd_over_grnd or 0)
                return {
                    "lat":       float(msg.latitude),
                    "lon":       float(msg.longitude),
                    "speed_kmh": speed_knots * 1.852,
                    "heading":   float(msg.true_course or 0),
                }

            if isinstance(msg, pynmea2.types.talker.VTG):
                with self._lock:
                    cur_lat = self._state["lat"]
                    cur_lon = self._state["lon"]
                return {
                    "lat":       cur_lat,
                    "lon":       cur_lon,
                    "speed_kmh": float(msg.spd_over_grnd_kmph or 0),
                    "heading":   float(msg.true_track or 0),
                }
        except Exception:
            pass
        return None

    # ── Signal check ───────────────────────────────────────────────────────

    @staticmethod
    def _check_signal() -> bool:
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

    # ── Background poll loop ───────────────────────────────────────────────

    def _run_loop(self):
        while not self._stop.is_set():
            try:
                if self.demo_mode:
                    gps_data = {
                        "lat":       _DEMO_LAT,
                        "lon":       _DEMO_LON,
                        "speed_kmh": _DEMO_SPEED,
                        "heading":   _DEMO_HEADING,
                    }
                else:
                    gps_data = self._parse_gps()

                if gps_data:
                    wrong_way = False
                    one_way   = False

                    if self._graph and gps_data["speed_kmh"] > 5.0:
                        road_hdg, is_oneway = _nearest_road_heading(
                            self._graph, gps_data["lat"], gps_data["lon"]
                        )
                        if road_hdg is not None:
                            diff = _heading_diff(gps_data["heading"], road_hdg)
                            if diff > WRONG_WAY_ANGLE_DEG:
                                wrong_way = True
                                self.alert_callback("wrong_way")
                            if is_oneway and diff > WRONG_WAY_ANGLE_DEG:
                                one_way = True

                    offline = not self._check_signal()

                    with self._lock:
                        self._state.update({
                            **gps_data,
                            "wrong_way": wrong_way,
                            "one_way":   one_way,
                            "offline":   offline,
                        })

            except Exception as e:
                print(f"[GPS] Loop error: {e}")

            time.sleep(POLL_INTERVAL)

    # ── Public API ─────────────────────────────────────────────────────────

    def start(self):
        t = threading.Thread(
            target=self._run_loop, daemon=True, name="GPS-Thread"
        )
        t.start()

    def get_state(self) -> dict:
        with self._lock:
            return dict(self._state)

    def stop(self):
        self._stop.set()
        if self._ser and self._ser.is_open:
            self._ser.close()
