"""
dashboard/ui.py — DMS Advanced HUD Dashboard v3

Features:
  ▸ Animated circular arc gauges (Risk, EAR, PERCLOS) with multi-layer glow
  ▸ Smooth value interpolation (lerp) — everything animates, no snapping
  ▸ Scrolling EAR waveform chart with threshold line
  ▸ Gradient risk bar with animated pulsing edge glow
  ▸ Pulsing status pills (red heartbeat) when alert is active
  ▸ Moving scanline over camera feed (HUD glass effect)
  ▸ Corner HUD bracket decorations on camera
  ▸ Alert phrase box with pulsing severity background
  ▸ Animated GPS compass needle
  ▸ Seatbelt banner with smooth color breathing animation
  ▸ Mode indicator breathing green glow
"""
import collections, math, queue, time, tkinter as tk
import cv2

try:
    from PIL import Image, ImageTk
    _PIL_OK = True
except ImportError:
    _PIL_OK = False
    print("[UI] Pillow not installed — camera feed disabled")

# ─────────────────────────────────────────────────────────────────────────────
# Design tokens
# ─────────────────────────────────────────────────────────────────────────────
BG      = "#070d18"
P1      = "#0c1628"
P2      = "#0f1e35"
BORDER  = "#1a3a5c"
ACCENT  = "#00d4f5"
ACCENT2 = "#0affef"
DANGER  = "#ff2233"
WARNING = "#ff9500"
OK      = "#00e676"
OK2     = "#00ff88"
DIM     = "#2a4a6a"
TEXT    = "#c8dff0"

_SEV_COLORS = {
    "microsleep":      "#ff2233",
    "danger":          "#ff2233",
    "unconscious":     "#ff2233",
    "wrong_way":       "#ff2233",
    "head_nod":        "#ff6600",
    "drowsy":          "#ff8800",
    "phone":           "#ff9500",
    "no_seatbelt":     "#ffaa00",
    "distraction":     "#ffcc00",
    "gaze_off":        "#ffe000",
    "yawn":            "#aaccff",
    "high_blink_rate": "#88aacc",
    "extended_closure":"#ff2233",
}

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _risk_color(v):
    if v >= 80: return DANGER
    if v >= 40: return WARNING
    return OK

def _lerp(a, b, t):
    return a + (b - a) * max(0.0, min(1.0, t))

def _dim_color(color, factor):
    factor = max(0.0, min(1.0, factor))
    r = min(255, int(int(color[1:3], 16) * factor))
    g = min(255, int(int(color[3:5], 16) * factor))
    b = min(255, int(int(color[5:7], 16) * factor))
    return f"#{r:02x}{g:02x}{b:02x}"

def _lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    r = int(int(c1[1:3],16) + (int(c2[1:3],16)-int(c1[1:3],16))*t)
    g = int(int(c1[3:5],16) + (int(c2[3:5],16)-int(c1[3:5],16))*t)
    b = int(int(c1[5:7],16) + (int(c2[5:7],16)-int(c1[5:7],16))*t)
    return f"#{r:02x}{g:02x}{b:02x}"

# ─────────────────────────────────────────────────────────────────────────────
# Arc Gauge
# ─────────────────────────────────────────────────────────────────────────────
class ArcGauge:
    """Circular arc progress gauge with multi-layer glow effect."""

    def __init__(self, canvas, cx, cy, r, label, unit="", max_val=100,
                 start_angle=220, sweep=280,
                 track_color="#0a1a2a", value_color=ACCENT, fmt="auto"):
        self.canvas      = canvas
        self.cx, self.cy = cx, cy
        self.r           = r
        self.max_val     = max_val
        self.start_angle = start_angle
        self.sweep       = sweep
        self.value_color = value_color
        self._fmt        = fmt
        self._current    = 0.0
        self._target     = 0.0
        x0, y0, x1, y1  = cx-r, cy-r, cx+r, cy+r

        # Static track arc
        canvas.create_arc(x0,y0,x1,y1, start=start_angle, extent=sweep,
                          outline=track_color, width=10, style=tk.ARC)
        # Glow layers (bottom=widest/dimmest → top=narrow/bright)
        self._g3 = canvas.create_arc(x0,y0,x1,y1, start=start_angle, extent=0.01,
                                     outline=value_color, width=18, style=tk.ARC)
        self._g2 = canvas.create_arc(x0,y0,x1,y1, start=start_angle, extent=0.01,
                                     outline=value_color, width=12, style=tk.ARC)
        self._g1 = canvas.create_arc(x0,y0,x1,y1, start=start_angle, extent=0.01,
                                     outline=value_color, width=6,  style=tk.ARC)
        self._va = canvas.create_arc(x0,y0,x1,y1, start=start_angle, extent=0.01,
                                     outline=value_color, width=3,  style=tk.ARC)
        # Center value label
        self._vt = canvas.create_text(cx, cy-6, text="0",
                                      font=("Helvetica", max(int(r*0.40),10), "bold"),
                                      fill=value_color, anchor="center")
        canvas.create_text(cx, cy+int(r*0.28), text=unit,
                           font=("Helvetica", max(int(r*0.17),8)), fill=DIM, anchor="center")
        canvas.create_text(cx, cy+r+14, text=label,
                           font=("Helvetica", 8, "bold"), fill=TEXT, anchor="center")

    def set_target(self, value, color=None):
        self._target = value
        if color: self.value_color = color

    def tick(self, dt):
        self._current = _lerp(self._current, self._target, min(1.0, 7.0*dt))
        ratio  = max(0.0, min(1.0, self._current / self.max_val))
        extent = max(0.01, self.sweep * ratio)
        color  = self.value_color
        for aid, f in [(self._g3,0.12),(self._g2,0.30),(self._g1,0.60)]:
            self.canvas.itemconfig(aid, outline=_dim_color(color,f),
                                   start=self.start_angle, extent=extent)
        self.canvas.itemconfig(self._va, outline=color,
                               start=self.start_angle, extent=extent)
        v = self._current
        if self._fmt == "float3":   txt = f"{v:.3f}"
        elif self._fmt == "float2": txt = f"{v:.2f}"
        elif self._fmt == "int":    txt = f"{int(round(v))}"
        else:
            txt = f"{v:.3f}" if self.max_val<=1 else f"{v:.2f}" if self.max_val<=10 else f"{int(round(v))}"
        self.canvas.itemconfig(self._vt, text=txt, fill=color)

# ─────────────────────────────────────────────────────────────────────────────
# Scrolling Waveform
# ─────────────────────────────────────────────────────────────────────────────
class Waveform:
    def __init__(self, canvas, x, y, w, h, max_val=0.5, label="",
                 line_color=ACCENT2, thresh=None):
        self.canvas  = canvas
        self.x,self.y,self.w,self.h = x,y,w,h
        self.max_val = max_val
        self._buf: collections.deque = collections.deque(maxlen=w)
        canvas.create_rectangle(x,y,x+w,y+h, fill=P1, outline=BORDER, width=1)
        if thresh is not None:
            ty = y + h - int(h*(thresh/max_val))
            canvas.create_line(x,ty,x+w,ty, fill="#ff4444", dash=(3,4), width=1)
        canvas.create_text(x+6, y+5, text=label,
                           font=("Helvetica",7,"bold"), fill=DIM, anchor="nw")
        self._line = canvas.create_line(x,y+h,x+w,y+h,
                                        fill=line_color, width=1, smooth=True)

    def push(self, v):
        self._buf.append(max(0.0, min(self.max_val, v)))

    def draw(self):
        n = len(self._buf)
        if n < 2: return
        pts = []
        for i, v in enumerate(self._buf):
            pts.extend([self.x + int(i*self.w/max(n-1,1)),
                        self.y + self.h - int((v/self.max_val)*self.h)])
        self.canvas.coords(self._line, *pts)

# ─────────────────────────────────────────────────────────────────────────────
# Dashboard UI
# ─────────────────────────────────────────────────────────────────────────────
class DashboardUI:

    _TICK_MS = 33   # ~30 fps

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("DMS — Driver Monitoring System")
        root.configure(bg=BG)
        root.geometry("1440x860")
        root.minsize(1200, 720)

        self._frame_q: queue.Queue = queue.Queue(maxsize=2)
        self._data_q:  queue.Queue = queue.Queue(maxsize=10)

        self._phrase_text  = ""
        self._phrase_until = 0.0
        self._phrase_sev   = "info"
        self._event_log: list = []      # (ts, atype, color)

        self._session_start = time.time()
        self._total_alerts  = 0
        self._max_eye_close = 0.0
        self._yawn_count    = 0
        self._flash_until   = 0.0

        self._last_tick_t  = time.time()
        self._pulse_phase  = 0.0
        self._sb_phase     = 0.0
        self._scan_y       = 0
        self._risk_display = 0.0
        self._risk_target  = 0.0

        self._pill_active: dict = {}
        self._pill_phase:  dict = {}
        self._last_data:   dict = {}

        self._build_ui()
        self._tick()

    # ── Build UI ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self.root, bg="#050d1a", height=46)
        hdr.pack(fill=tk.X)
        hdr.pack_propagate(False)
        tk.Label(hdr, text="  ◈  DRIVER MONITORING SYSTEM",
                 font=("Helvetica",15,"bold"), fg=ACCENT2, bg="#050d1a").pack(side=tk.LEFT, padx=10)
        self._lbl_status = tk.Label(hdr, text="■ ACTIVE",
                                    font=("Helvetica",10,"bold"), fg=OK, bg="#050d1a")
        self._lbl_status.pack(side=tk.LEFT, padx=14)
        self._lbl_time = tk.Label(hdr, text="",
                                  font=("Courier",13,"bold"), fg=TEXT, bg="#050d1a")
        self._lbl_time.pack(side=tk.RIGHT, padx=14)
        tk.Label(hdr, text="HUD v3.0", font=("Courier",8), fg=DIM, bg="#050d1a").pack(side=tk.RIGHT, padx=4)

        # Risk bar row
        rr = tk.Frame(self.root, bg=BG, height=30)
        rr.pack(fill=tk.X)
        rr.pack_propagate(False)
        tk.Label(rr, text="  RISK", font=("Courier",9,"bold"), fg=DIM, bg=BG, width=6).pack(side=tk.LEFT)
        self._risk_cv = tk.Canvas(rr, height=30, bg="#060e1c", highlightthickness=0)
        self._risk_cv.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        self._risk_cv.bind("<Configure>", self._on_risk_resize)
        self._risk_cv_w = 1200
        self._risk_cv.create_rectangle(0,5,1200,25, fill="#0d1f35", outline="", width=0)
        self._risk_fill = self._risk_cv.create_rectangle(0,5,0,25, fill=OK, outline="", width=0)
        self._risk_edge = self._risk_cv.create_line(1,5,1,25, fill=OK2, width=3)
        self._risk_txt  = self._risk_cv.create_text(10,15, anchor="w",
                                                     text="0 / 200",
                                                     font=("Helvetica",9,"bold"), fill="white")
        self._risk_ticks = []
        for thresh, col in [(40,WARNING),(80,DANGER),(160,"#aa00ff")]:
            lid = self._risk_cv.create_line(0,0,0,30, fill=col, width=1, dash=(3,4))
            tid = self._risk_cv.create_text(0,4, anchor="n", text=str(thresh),
                                             font=("Courier",6), fill=col)
            self._risk_ticks.append((thresh,col,lid,tid))
        tk.Label(rr, text="200 ", font=("Courier",8), fg=DIM, bg=BG).pack(side=tk.RIGHT)

        # Seatbelt banner (hidden by default)
        self._sb_banner = tk.Label(self.root,
                                   text="⚠  NO SEATBELT DETECTED — BUCKLE UP NOW!  ⚠",
                                   font=("Helvetica",13,"bold"),
                                   fg="white", bg=DANGER, pady=6)

        # 3-column body
        self._body = tk.Frame(self.root, bg=BG)
        self._body.pack(fill=tk.BOTH, expand=True)

        self._left = tk.Frame(self._body, bg=BG, width=224)
        self._left.pack(side=tk.LEFT, fill=tk.Y, padx=(8,4), pady=6)
        self._left.pack_propagate(False)

        self._center = tk.Frame(self._body, bg=BG)
        self._center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=6)

        self._right = tk.Frame(self._body, bg=BG, width=344)
        self._right.pack(side=tk.RIGHT, fill=tk.Y, padx=(4,8), pady=6)
        self._right.pack_propagate(False)

        self._build_left()
        self._build_center()
        self._build_right()

    # ── Left panel ────────────────────────────────────────────────────────────

    def _build_left(self):
        # Gauge canvas
        self._gauge_cv = tk.Canvas(self._left, width=214, height=462,
                                   bg=P1, highlightthickness=1, highlightbackground=BORDER)
        self._gauge_cv.pack(pady=(0,5))
        self._gauge_cv.create_text(107,14, text="◆  VITALS",
                                   font=("Helvetica",9,"bold"), fill=ACCENT, anchor="center")
        self._gauge_cv.create_line(10,26,204,26, fill=BORDER, width=1)

        self._g_risk = ArcGauge(self._gauge_cv, cx=107, cy=92, r=62,
                                label="RISK SCORE", unit="/200", max_val=200,
                                start_angle=220, sweep=280,
                                track_color="#1a0a0a", value_color=OK, fmt="int")
        self._gauge_cv.create_line(20,172,194,172, fill=BORDER, width=1, dash=(4,4))

        self._g_ear = ArcGauge(self._gauge_cv, cx=107, cy=258, r=52,
                               label="EYE ASPECT RATIO", unit="EAR", max_val=0.5,
                               start_angle=220, sweep=280,
                               track_color="#0a1a2a", value_color=ACCENT, fmt="float3")
        self._gauge_cv.create_line(20,330,194,330, fill=BORDER, width=1, dash=(4,4))

        self._g_perclos = ArcGauge(self._gauge_cv, cx=107, cy=400, r=48,
                                   label="PERCLOS  %", unit="%", max_val=100,
                                   start_angle=220, sweep=280,
                                   track_color="#0a1a0a", value_color=OK, fmt="int")

        # Waveform
        self._wave_cv = tk.Canvas(self._left, width=214, height=68,
                                  bg=P1, highlightthickness=1, highlightbackground=BORDER)
        self._wave_cv.pack(pady=(0,5))
        self._waveform = Waveform(self._wave_cv, x=2,y=2,w=210,h=64,
                                  max_val=0.5, label="EAR WAVEFORM",
                                  line_color=ACCENT2, thresh=0.22)

        # Session stats
        self._sess_cv = tk.Canvas(self._left, width=214, height=120,
                                  bg=P1, highlightthickness=1, highlightbackground=BORDER)
        self._sess_cv.pack()
        self._sess_cv.create_text(107,14, text="◆  SESSION",
                                  font=("Helvetica",9,"bold"), fill=ACCENT, anchor="center")
        self._sess_cv.create_line(10,26,204,26, fill=BORDER, width=1)
        self._sess_vals = {}
        for key, defval, y in [
            ("Drive Time",   "00:00:00", 46),
            ("Total Alerts", "0",        66),
            ("Max Eye Close","0.0s",     86),
            ("Yawn Count",   "0",       106),
        ]:
            self._sess_cv.create_text(12, y, text=key, font=("Courier",8), fill=DIM, anchor="w")
            lbl = tk.Label(self._sess_cv, text=defval, font=("Courier",9,"bold"), fg=ACCENT, bg=P1)
            self._sess_cv.create_window(210, y, anchor="e", window=lbl)
            self._sess_vals[key] = lbl

    # ── Center panel ──────────────────────────────────────────────────────────

    def _build_center(self):
        p = self._center

        # Camera canvas
        self._cam_cv = tk.Canvas(p, width=644, height=484,
                                 bg=OK, highlightthickness=0)
        self._cam_cv.pack()
        self._cam_lbl = tk.Label(self._cam_cv, bg="#000010")
        self._cam_cv.create_window(2,2, anchor="nw", window=self._cam_lbl)

        # Scanline
        self._scanline = self._cam_cv.create_line(0,0,644,0,
                                                  fill=ACCENT2, width=1, stipple="gray25")

        # Corner HUD brackets
        A, W = 20, 2
        for ox,oy,dx,dy in [(2,2,1,1),(642,2,-1,1),(2,482,1,-1),(642,482,-1,-1)]:
            self._cam_cv.create_line(ox,oy, ox+dx*A,oy, fill=ACCENT2, width=W)
            self._cam_cv.create_line(ox,oy, ox,oy+dy*A, fill=ACCENT2, width=W)

        # Alert phrase
        self._phrase_cv = tk.Canvas(p, height=54, bg=P1,
                                    highlightthickness=1, highlightbackground=BORDER)
        self._phrase_cv.pack(fill=tk.X, pady=(6,0))
        self._phrase_bg  = self._phrase_cv.create_rectangle(0,0,4000,54, fill=P1, outline="", width=0)
        self._phrase_txt = self._phrase_cv.create_text(14,27, anchor="w", text="",
                                                       font=("Helvetica",13,"bold"), fill="white")

        # Event log
        self._log_cv = tk.Canvas(p, height=88, bg=P1,
                                 highlightthickness=1, highlightbackground=BORDER)
        self._log_cv.pack(fill=tk.X, pady=(6,0))
        self._log_cv.create_text(8,8, text="EVENT LOG",
                                 font=("Helvetica",7,"bold"), fill=ACCENT, anchor="nw")

    # ── Right panel ───────────────────────────────────────────────────────────

    def _build_right(self):
        scv = tk.Canvas(self._right, bg=BG, highlightthickness=0)
        vsb = tk.Scrollbar(self._right, orient="vertical", command=scv.yview,
                           bg=P1, troughcolor=P2, width=8)
        scv.configure(yscrollcommand=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        scv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        inner = tk.Frame(scv, bg=BG)
        wid   = scv.create_window((0,0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: scv.configure(scrollregion=scv.bbox("all")))
        scv.bind("<Configure>",   lambda e: scv.itemconfig(wid, width=e.width))
        self._build_metrics_card(inner)
        self._build_status_card(inner)
        self._build_gps_card(inner)

    def _card(self, parent, title):
        outer = tk.Frame(parent, bg=BORDER)
        outer.pack(fill=tk.X, pady=(0,6))
        hdr = tk.Frame(outer, bg=P2, height=24)
        hdr.pack(fill=tk.X); hdr.pack_propagate(False)
        tk.Label(hdr, text=f"  {title}", font=("Helvetica",8,"bold"),
                 fg=ACCENT, bg=P2, anchor="w").pack(side=tk.LEFT, fill=tk.Y)
        inner = tk.Frame(outer, bg=P1, padx=6, pady=4)
        inner.pack(fill=tk.X, padx=1, pady=(0,1))
        return inner

    def _mrow(self, parent, key, bar_max=None):
        row = tk.Frame(parent, bg=P1)
        row.pack(fill=tk.X, pady=2)
        tk.Label(row, text=key, font=("Courier",8), fg=DIM, bg=P1,
                 width=11, anchor="w").pack(side=tk.LEFT)
        val = tk.Label(row, text="—", font=("Courier",9,"bold"),
                       fg=ACCENT, bg=P1, width=9, anchor="e")
        val.pack(side=tk.LEFT)
        barcv = bfill = None
        if bar_max:
            bw = 86
            barcv = tk.Canvas(row, width=bw, height=6, bg=P1, highlightthickness=0)
            barcv.pack(side=tk.LEFT, padx=(3,0))
            barcv.create_rectangle(0,0,bw,6, fill=DIM, outline="", width=0)
            bfill = barcv.create_rectangle(0,0,0,6, fill=OK, outline="", width=0)
        return val, barcv, bfill

    def _build_metrics_card(self, parent):
        p = self._card(parent, "◆  REAL-TIME METRICS")
        self._ml   = {}
        self._mbar = {}
        for key, maxv in [
            ("EAR",0.5),("MAR",1.0),("PERCLOS",100),
            ("Head Yaw",45),("Pitch",45),("Blink/min",60),
            ("Nod Count",None),("Gaze",None),("Seatbelt",None),("Night Mode",None),
        ]:
            lbl, bcv, bfill = self._mrow(p, key, bar_max=maxv)
            self._ml[key] = lbl
            if bcv and maxv:
                self._mbar[key] = (bcv, bfill, 86, maxv)

    def _build_status_card(self, parent):
        p = self._card(parent, "◆  DETECTION STATUS")
        self._pills      = {}
        self._pill_rects = {}
        items = [
            ("Drowsy","drowsy"),("Microsleep","microsleep"),
            ("Yawn","yawn"),("Distracted","distracted"),
            ("Phone","phone"),("Wrong Way","wrong_way"),
            ("Unconscious","unconscious"),("Seatbelt","seatbelt"),
            ("Head Nod","head_nod"),("High Blink","high_blink"),
        ]
        grid = tk.Frame(p, bg=P1)
        grid.pack(fill=tk.X, padx=2, pady=2)
        for i,(name,key) in enumerate(items):
            r, c = divmod(i, 2)
            cv = tk.Canvas(grid, width=152, height=26, bg=P1, highlightthickness=0)
            cv.grid(row=r, column=c, padx=2, pady=2, sticky="w")
            rid = cv.create_rectangle(1,1,151,25, fill=DIM, outline=BORDER, width=1)
            cv.create_text(76,13, text=name, font=("Helvetica",8,"bold"),
                           fill=BG, tags="pilltext")
            self._pills[key]      = cv
            self._pill_rects[key] = rid
            self._pill_active[key] = False
            self._pill_phase[key]  = 0.0

    def _build_gps_card(self, parent):
        p = self._card(parent, "◆  GPS STATUS")
        row_outer = tk.Frame(p, bg=P1)
        row_outer.pack(fill=tk.X)

        # Text fields
        gf = tk.Frame(row_outer, bg=P1)
        gf.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._gps_vals = {}
        for key in ["Location","Speed","Heading","Signal"]:
            row = tk.Frame(gf, bg=P1)
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=key, font=("Courier",8), fg=DIM, bg=P1,
                     width=10, anchor="w").pack(side=tk.LEFT)
            lbl = tk.Label(row, text="—", font=("Courier",9,"bold"), fg=ACCENT, bg=P1)
            lbl.pack(side=tk.LEFT)
            self._gps_vals[key] = lbl

        # Compass
        self._cmp_cv = tk.Canvas(row_outer, width=88, height=88, bg=P1, highlightthickness=0)
        self._cmp_cv.pack(side=tk.RIGHT, padx=(6,2), pady=2)
        cx,cy,r = 44,44,34
        self._cmp_cx,self._cmp_cy,self._cmp_r = cx,cy,r
        self._cmp_cv.create_oval(cx-r,cy-r,cx+r,cy+r, outline=BORDER, width=2, fill="#070d18")
        self._cmp_cv.create_oval(cx-r+5,cy-r+5,cx+r-5,cy+r-5, outline=DIM, width=1, fill="")
        for deg,lbl in [(90,"N"),(0,"E"),(270,"S"),(180,"W")]:
            rad = math.radians(deg)
            tx = cx+int((r+10)*math.cos(rad)); ty = cy-int((r+10)*math.sin(rad))
            self._cmp_cv.create_text(tx,ty, text=lbl, font=("Helvetica",6,"bold"), fill=DIM)
        for deg in range(0,360,45):
            rad = math.radians(deg)
            x1=cx+int((r-6)*math.cos(rad)); y1=cy-int((r-6)*math.sin(rad))
            x2=cx+int((r-1)*math.cos(rad)); y2=cy-int((r-1)*math.sin(rad))
            self._cmp_cv.create_line(x1,y1,x2,y2, fill=DIM, width=1)
        self._cmp_needle = self._cmp_cv.create_line(cx,cy,cx,cy-r+6,
                                                     fill=ACCENT2, width=3,
                                                     arrow=tk.LAST, arrowshape=(8,10,4))
        self._cmp_cv.create_oval(cx-3,cy-3,cx+3,cy+3, fill=ACCENT, outline="")

    # ── Public API ────────────────────────────────────────────────────────────

    def push_frame(self, frame) -> None:
        if not self._frame_q.full():
            self._frame_q.put_nowait(frame)

    def push_data(self, data: dict) -> None:
        if not self._data_q.full():
            self._data_q.put_nowait(data)

    def show_alert(self, alert_type: str, phrase: str) -> None:
        self._phrase_text  = phrase
        self._phrase_until = time.time() + 5.0
        self._phrase_sev   = alert_type
        self._total_alerts += 1
        ts    = time.strftime("%H:%M:%S")
        color = _SEV_COLORS.get(alert_type, TEXT)
        self._event_log.append((ts, alert_type.upper(), color))
        if len(self._event_log) > 30:
            self._event_log.pop(0)

    def flash_danger(self) -> None:
        self._flash_until = time.time() + 0.6

    # ── Main tick (~30 fps) ───────────────────────────────────────────────────

    def _tick(self):
        now = time.time()
        dt  = min(now - self._last_tick_t, 0.1)
        self._last_tick_t = now
        self._pulse_phase = (self._pulse_phase + dt*3.0) % (2*math.pi)
        self._sb_phase    = (self._sb_phase    + dt*4.0) % (2*math.pi)

        # Clock
        self._lbl_time.config(text=time.strftime("%Y-%m-%d  %H:%M:%S"))

        # Camera frame
        if _PIL_OK:
            try:
                frame = self._frame_q.get_nowait()
                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img   = Image.fromarray(rgb).resize((640,480))
                photo = ImageTk.PhotoImage(img)
                self._cam_lbl.config(image=photo)
                self._cam_lbl.image = photo
            except queue.Empty:
                pass

        # Scanline
        self._scan_y = (self._scan_y + 4) % 484
        sv  = int(55 + 35*math.sin(self._pulse_phase))
        self._cam_cv.coords(self._scanline, 0,self._scan_y, 644,self._scan_y)
        self._cam_cv.itemconfig(self._scanline, fill=f"#00{sv:02x}{sv:02x}")

        # Camera border
        if now < self._flash_until:
            self._cam_cv.configure(bg=DANGER)
        else:
            self._cam_cv.configure(bg=_risk_color(int(self._risk_display)))

        # Consume data
        data = self._last_data
        try:
            while True: data = self._data_q.get_nowait()
        except queue.Empty: pass
        self._last_data = data
        if data: self._apply_data(data)

        # Arc gauges
        self._g_risk.tick(dt)
        self._g_ear.tick(dt)
        self._g_perclos.tick(dt)

        # Waveform
        if data: self._waveform.push(data.get("ear", 0.0))
        self._waveform.draw()

        # Risk bar
        self._risk_display = _lerp(self._risk_display, self._risk_target, min(1.0, 6.0*dt))
        self._draw_risk_bar()

        # Alert phrase
        self._anim_phrase(now)

        # Event log
        self._redraw_log()

        # Status pills
        self._anim_pills(dt)

        # Session stats
        elapsed = int(now - self._session_start)
        h,m,s = elapsed//3600, (elapsed%3600)//60, elapsed%60
        self._sess_vals["Drive Time"].config(text=f"{h:02d}:{m:02d}:{s:02d}")
        self._sess_vals["Total Alerts"].config(
            text=str(self._total_alerts),
            fg=DANGER if self._total_alerts>20 else WARNING if self._total_alerts>5 else ACCENT)
        self._sess_vals["Max Eye Close"].config(
            text=f"{self._max_eye_close:.1f}s",
            fg=WARNING if self._max_eye_close>1.5 else ACCENT)
        self._sess_vals["Yawn Count"].config(text=str(self._yawn_count))

        # Mode indicator glow
        gv = int(100 + 100*math.sin(self._pulse_phase))
        self._lbl_status.config(fg=f"#00{gv:02x}{gv//2:02x}")

        self.root.after(self._TICK_MS, self._tick)

    # ── Animation helpers ─────────────────────────────────────────────────────

    def _draw_risk_bar(self):
        w    = self._risk_cv_w
        val  = self._risk_display
        frac = min(val/200.0, 1.0)
        fw   = int(w*frac)
        col  = _risk_color(val)
        self._risk_cv.coords(self._risk_fill, 0,5,fw,25)
        self._risk_cv.itemconfig(self._risk_fill, fill=col)
        # Pulsing edge glow
        gv = int(160 + 80*math.sin(self._pulse_phase))
        if   col == DANGER:  gc = f"#ff{gv//8:02x}{gv//8:02x}"
        elif col == WARNING: gc = f"#{gv:02x}{gv//2:02x}00"
        else:                gc = f"#00{gv:02x}{gv//3:02x}"
        xe = max(1, fw-1)
        self._risk_cv.coords(self._risk_edge, xe,5,xe,25)
        self._risk_cv.itemconfig(self._risk_edge, fill=gc)
        # Threshold ticks
        for thresh,_,lid,tid in self._risk_ticks:
            tx = int(w*thresh/200)
            self._risk_cv.coords(lid, tx,0,tx,30)
            self._risk_cv.coords(tid, tx+2,4)
        self._risk_cv.itemconfig(self._risk_txt,
                                 text=f"  {int(val)} / 200",
                                 fill="white" if frac>0.04 else DIM)

    def _on_risk_resize(self, event):
        self._risk_cv_w = max(event.width, 100)
        self._draw_risk_bar()

    def _anim_phrase(self, now):
        if now < self._phrase_until:
            base = _SEV_COLORS.get(self._phrase_sev, P1)
            t    = 0.5 + 0.5*math.sin(self._pulse_phase*2)
            bg   = _lerp_color(base, _dim_color(base, 0.4), 1.0-t)
            self._phrase_cv.itemconfig(self._phrase_bg,  fill=bg)
            self._phrase_cv.itemconfig(self._phrase_txt, text=self._phrase_text, fill="white")
        else:
            self._phrase_cv.itemconfig(self._phrase_bg,  fill=P1)
            self._phrase_cv.itemconfig(self._phrase_txt, text="")

    def _redraw_log(self):
        self._log_cv.delete("entry")
        for i, (ts, atype, color) in enumerate(reversed(self._event_log[-6:])):
            self._log_cv.create_text(10, 22+i*11, anchor="w",
                                     text=f"[{ts}] {atype}",
                                     font=("Courier",7), fill=color, tags="entry")

    def _anim_pills(self, dt):
        for key, cv in self._pills.items():
            active = self._pill_active.get(key, False)
            if active:
                self._pill_phase[key] = (self._pill_phase[key]+dt*7.0) % (2*math.pi)
                t  = 0.5 + 0.5*math.sin(self._pill_phase[key])
                bg = _lerp_color(DANGER, "#550000", 1.0-t)
                tc = "white"
            else:
                self._pill_phase[key] = 0.0
                bg, tc = DIM, BG
            cv.itemconfig(self._pill_rects[key], fill=bg)
            cv.itemconfig("pilltext", fill=tc)

    # ── Apply data ────────────────────────────────────────────────────────────

    def _apply_data(self, data: dict):
        ear        = data.get("ear",             0.0)
        mar        = data.get("mar",             0.0)
        perclos    = data.get("perclos",         0.0)
        head_dev   = data.get("head_dev",        0.0)
        pitch      = data.get("pitch",           0.0)
        risk       = data.get("risk",            0)
        micro      = data.get("microsleep_secs", 0.0)
        blink_rate = data.get("blink_rate",      0.0)
        nod_count  = data.get("nod_count",       0)
        gaze       = data.get("gaze",            "CENTER")
        seatbelt   = data.get("seatbelt",        True)
        night_mode = data.get("night_mode",      False)

        # Arc gauge targets
        self._risk_target = float(risk)
        rc = _risk_color(risk)
        self._g_risk.set_target(float(risk), color=rc)
        self._g_risk.value_color = rc

        ear_col = DANGER if data.get("eyes_closed") else (WARNING if ear < 0.22 else ACCENT)
        self._g_ear.set_target(min(ear, 0.5), color=ear_col)
        self._g_ear.value_color = ear_col

        pc = DANGER if perclos>75 else (WARNING if perclos>50 else OK)
        self._g_perclos.set_target(perclos, color=pc)
        self._g_perclos.value_color = pc

        # Metric rows
        def _s(key, text, fg, ratio=None):
            lbl = self._ml.get(key)
            if lbl: lbl.config(text=text, fg=fg)
            if ratio is not None and key in self._mbar:
                bcv, bfill, bw, _ = self._mbar[key]
                bcv.coords(bfill, 0,0, int(bw*max(0,min(1,ratio))),6)
                bcv.itemconfig(bfill, fill=fg)

        eo = not data.get("eyes_closed", False)
        _s("EAR",       f"{ear:.3f}",      OK if eo else DANGER,      ear/0.5)
        _s("MAR",       f"{mar:.3f}",      WARNING if data.get("yawning") else ACCENT, mar/1.0)
        _s("PERCLOS",   f"{perclos:.1f}%", pc,                         perclos/100)
        _s("Head Yaw",  f"{head_dev:.1f}°",WARNING if data.get("distracted") else ACCENT, head_dev/45)
        _s("Pitch",     f"{pitch:.1f}°",   WARNING if abs(pitch)>15 else ACCENT, abs(pitch)/45)
        _s("Blink/min", str(int(blink_rate)),
           DANGER if blink_rate>40 else WARNING if blink_rate<5 else ACCENT, blink_rate/60)
        _s("Nod Count", str(nod_count),    DANGER if nod_count>=5 else WARNING if nod_count>=2 else ACCENT)
        _s("Gaze",      gaze,              WARNING if gaze not in ("CENTER","—","") else OK)
        _s("Seatbelt",  "OK ✓" if seatbelt else "MISSING ✗", OK if seatbelt else DANGER)
        _s("Night Mode","ON" if night_mode else "OFF", WARNING if night_mode else ACCENT)

        # Seatbelt banner breathing
        if not seatbelt:
            t    = 0.5 + 0.5*math.sin(self._sb_phase)
            bg   = _lerp_color(DANGER, "#660000", 1.0-t)
            self._sb_banner.config(bg=bg)
            self._sb_banner.pack(fill=tk.X, before=self._body)
        else:
            self._sb_banner.pack_forget()

        # Session
        if micro > self._max_eye_close: self._max_eye_close = micro
        self._yawn_count = data.get("yawn_count", self._yawn_count)

        # Status pills
        self._pill_active.update({
            "drowsy":      perclos > 75,
            "microsleep":  data.get("eyes_closed", False) and micro >= 2.0,
            "yawn":        data.get("yawning", False),
            "distracted":  data.get("distracted", False),
            "phone":       data.get("phone_detected", False),
            "wrong_way":   data.get("wrong_way", False),
            "unconscious": not data.get("face_detected", True),
            "seatbelt":    not seatbelt,
            "head_nod":    nod_count >= 5,
            "high_blink":  blink_rate > 40,
        })

        # GPS
        gps  = data.get("gps", {})
        lat  = gps.get("lat", 0.0)
        lon  = gps.get("lon", 0.0)
        spd  = gps.get("speed_kmh", 0.0)
        hdg  = gps.get("heading",   0.0)
        offs = gps.get("offline",   True)
        self._gps_vals["Location"].config(text=f"{lat:.4f}, {lon:.4f}",
                                          fg=DIM if offs else ACCENT)
        self._gps_vals["Speed"].config(text=f"{spd:.1f} km/h",
                                       fg=DANGER if spd>100 else ACCENT)
        self._gps_vals["Heading"].config(text=f"{hdg:.1f}°", fg=ACCENT)
        self._gps_vals["Signal"].config(text="OFFLINE" if offs else "ONLINE",
                                        fg=DANGER if offs else OK)

        # Compass needle
        cx,cy,r = self._cmp_cx,self._cmp_cy,self._cmp_r
        rad = math.radians(90 - hdg)
        nx  = cx + int((r-5)*math.cos(rad))
        ny  = cy - int((r-5)*math.sin(rad))
        self._cmp_cv.coords(self._cmp_needle, cx,cy,nx,ny)
