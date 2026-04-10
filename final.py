#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║                     CRICKET ANALYTICS PRO                    ║
║         Real-time Ball Tracking & Delivery Intelligence      ║
╚══════════════════════════════════════════════════════════════╝

FEATURES
────────
  • Custom YOLO model for cricket ball detection
  • Automatic live/replay detection (pauses during replays)
  • Kalman filter tracking with ghost mode
  • Dual bounce detection (velocity + local max)
  • Wagon wheel shot visualization
  • Pitch map with length zones
  • Over counter (6 balls/over)
  • Comprehensive delivery analytics
  • Shot direction breakdown for video editing
  • JSON + TXT exports
  • Pitch-only tracking (ignores outfield)

SETUP
─────
  pip install ultralytics opencv-python pillow numpy
  
  Update VIDEO_PATH and MODEL_PATH below
  python cricket_analytics_ultimate.py

Author: Enhanced Version | v4.1
"""

import cv2
import numpy as np
import math
import os
import json
import tkinter as tk
from tkinter import ttk, scrolledtext
from PIL import Image, ImageTk
from ultralytics import YOLO
from collections import deque
from datetime import datetime

# ════════════════════════════════════════════════════════════
#  CONFIGURATION
# ════════════════════════════════════════════════════════════
VIDEO_PATH  = "/Users/ishatsharma/Cricket/match2.mp4"
MODEL_PATH  = "yolov8s.pt"  # Change to "runs/detect/train2/weights/best.pt" for custom model

FRAME_W, FRAME_H = 640, 360
PX_PER_METER     = 11.8

# Detection
YOLO_CONF     = 0.12
BALL_CLASS    = 32  # For custom model. Use 32 for standard COCO model (sports ball)
MAX_JUMP_PX   = 82
MAX_BOX_PX    = 80
MIN_BOX_PX    = 3

# Tracking
GHOST_MAX     = 9

# Bounce
VEL_WIN       = 4
BOUNCE_VY     = 1.5
BOUNCE_LOCAL  = 7
BOUNCE_COOLDOWN = 48

# Live-play detection
LIVE_HIST     = 22
LIVE_THR      = 0.32

# Over counting
BALLS_PER_OVER = 6

# ROI - Pitch region (brown area)
RX1, RX2 = 0.18, 0.82
RY1, RY2 = 0.11, 0.94

# Pitch color detection for additional filtering
PITCH_LOW_H, PITCH_HIGH_H = 5, 25  # Hue range for brown/earthy tones
PITCH_MIN_S = 40
PITCH_MIN_V = 40
PITCH_THRESHOLD = 0.15  # Minimum 15% of patch must be pitch-colored

# Design
BG_DARK   = "#080812"
BG_PANEL  = "#10101e"
BG_CARD   = "#171728"
BG_CARD2  = "#1e1e30"
ACCENT    = "#00d4ff"
ACCENT2   = "#ff5f57"
GREEN_OK  = "#00e676"
RED_OFF   = "#ff1744"
GOLD      = "#ffd060"
TEXT_PRI  = "#f0f0f0"
TEXT_SEC  = "#7878a0"
FONT_MONO = ("Consolas", 9)

# Pitch map
PM_W, PM_H, PM_PAD = 165, 290, 8
# Wagon wheel
WW_SIZE = 210
WW_CX = WW_CY = WW_SIZE // 2
WW_R  = 92

# Length zones
LENGTH_ZONES = [
    ("SHORT",       0.00, 0.37, "#2d0e0e", "#ff6666"),
    ("GOOD LENGTH", 0.37, 0.58, "#0e0e2d", "#6699ff"),
    ("FULL",        0.58, 0.76, "#2d2a00", "#ffdd44"),
    ("YORKER",      0.76, 1.00, "#2d1500", "#ff9933"),
]
LENGTH_ACCENT = {n: tc for n, _, __, ___, tc in LENGTH_ZONES}

# Shot zones
SHOT_ZONES = [
    ("STRAIGHT",       -22,   22, "#ffffff"),
    ("MID-OFF",         22,   65, "#00ff88"),
    ("COVER/POINT",     65,  110, "#00ccff"),
    ("THIRD MAN",      110,  155, "#ff9900"),
    ("FINE LEG",       155,  180, "#ff4466"),
    ("FINE LEG",      -180, -155, "#ff4466"),
    ("SQUARE LEG",    -155, -110, "#cc44ff"),
    ("MID-WICKET",    -110,  -65, "#ffff44"),
    ("MID-ON",         -65,  -22, "#44ff88"),
]

LINE_LABELS = ["DOWN LEG", "LEG STUMP", "MIDDLE", "OFF STUMP", "OUTSIDE OFF"]


# ════════════════════════════════════════════════════════════
#  LIVE/REPLAY DETECTOR
# ════════════════════════════════════════════════════════════
class LiveDetector:
    """Detects if current frame is live play or replay based on scoreboard overlay."""
    
    def __init__(self):
        self._buf = deque(maxlen=LIVE_HIST)
        self.live = True

    def update(self, frame: np.ndarray) -> bool:
        self._buf.append(self._check(frame))
        if len(self._buf) >= 8:
            self.live = sum(self._buf) / len(self._buf) >= LIVE_THR
        return self.live

    def _check(self, frame: np.ndarray) -> bool:
        h, w = frame.shape[:2]
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        S, V = hsv[:, :, 1], hsv[:, :, 2]

        slices = [
            (0, int(h*.13), 0, int(w*.42)),
            (0, int(h*.13), int(w*.58), w),
            (int(h*.86), h, 0, int(w*.42)),
            (int(h*.86), h, int(w*.58), w),
            (int(h*.82), h, int(w*.18), int(w*.82)),
        ]
        
        for y1, y2, x1, x2 in slices:
            s = S[y1:y2, x1:x2]
            v = V[y1:y2, x1:x2]
            if s.size < 60:
                continue
            mask = (s > 78) & (v > 52)
            if mask.sum() / mask.size > 0.08:
                return True
        return False



class Kalman:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix   = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.kf.transitionMatrix    = np.array([[1,0,1,0],[0,1,0,1],
                                                [0,0,1,0],[0,0,0,1]], np.float32)
        self.kf.processNoiseCov     = np.eye(4, dtype=np.float32) * 0.05
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.2
        self.kf.errorCovPost        = np.eye(4, dtype=np.float32)
        self.ready = False

    def predict(self):
        p = self.kf.predict()
        return int(p[0][0]), int(p[1][0])

    def correct(self, x, y):
        if not self.ready:
            self.kf.statePost = np.array([[x],[y],[0],[0]], dtype=np.float32)
            self.ready = True
        self.kf.correct(np.array([[np.float32(x)],[np.float32(y)]]))
        p  = self.kf.predict()
        vx = float(self.kf.statePost[2][0])
        vy = float(self.kf.statePost[3][0])
        return int(p[0][0]), int(p[1][0]), vx, vy

    def reset(self):
        self.__init__()


# ════════════════════════════════════════════════════════════
#  BALL TRACKER
# ════════════════════════════════════════════════════════════
class BallTracker:
    """Adaptive YOLO tracking with ghost mode for occlusion handling."""
    
    LOST, TRACKING, GHOST = 0, 1, 2

    def __init__(self, model: YOLO):
        self.model  = model
        self.kf     = Kalman()
        self.state  = self.LOST
        self.ghosts = 0
        self._pred  = None

    def reset(self):
        self.kf.reset()
        self.state  = self.LOST
        self.ghosts = 0
        self._pred  = None

    def _is_pitch_region(self, frame: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
        """Check if the detection is on the pitch (brown area) not outfield."""
        # First check ROI bounds
        h_f, w_f = frame.shape[:2]
        ry1, ry2 = int(h_f * RY1), int(h_f * RY2)
        rx1, rx2 = int(w_f * RX1), int(w_f * RX2)
        
        if not (rx1 <= x <= rx2 and ry1 <= y <= ry2):
            return False
        
        # Check if the patch around the ball is pitch-colored
        patch_margin = max(5, min(w, h) // 2)
        y1 = max(0, y - patch_margin)
        y2 = min(h_f, y + patch_margin)
        x1 = max(0, x - patch_margin)
        x2 = min(w_f, x + patch_margin)
        
        patch = frame[y1:y2, x1:x2]
        if patch.size == 0:
            return False
        
        # Convert to HSV and check for pitch colors (brown/earthy tones)
        hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        
        # Pitch color mask (brown, earthy tones)
        pitch_mask = (
            (hsv_patch[:,:,0] >= PITCH_LOW_H) & (hsv_patch[:,:,0] <= PITCH_HIGH_H) &
            (hsv_patch[:,:,1] >= PITCH_MIN_S) &
            (hsv_patch[:,:,2] >= PITCH_MIN_V)
        )
        
        pitch_ratio = pitch_mask.sum() / (patch.shape[0] * patch.shape[1])
        
        # Also check green/outfield to reject (if more green than pitch color)
        green_mask = (
            (hsv_patch[:,:,0] >= 35) & (hsv_patch[:,:,0] <= 85) &
            (hsv_patch[:,:,1] >= 30) &
            (hsv_patch[:,:,2] >= 30)
        )
        green_ratio = green_mask.sum() / (patch.shape[0] * patch.shape[1])
        
        # Accept if pitch-colored and not predominantly green outfield
        return pitch_ratio >= PITCH_THRESHOLD and green_ratio < 0.3

    def step(self, frame: np.ndarray, fc: int):
        """Returns (kx, ky, conf, is_real_det, vx, vy) or None."""
        if self.kf.ready:
            self._pred = self.kf.predict()

        # Adaptive YOLO: every frame when lost, every 2nd when tracking
        run_yolo = (self.state == self.LOST) or (fc % 2 == 0)
        det      = self._detect(frame) if run_yolo else None

        if det:
            rx, ry, conf = det
            # Verify detection is on pitch
            if self._is_pitch_region(frame, rx, ry, 10, 10):
                kx, ky, vx, vy = self.kf.correct(rx, ry)
                self.state  = self.TRACKING
                self.ghosts = 0
                return kx, ky, conf, True, vx, vy
            else:
                # Detection not on pitch, treat as invalid
                det = None
        
        if det is None and self._pred and self.state in (self.TRACKING, self.GHOST):
            self.ghosts += 1
            if self.ghosts <= GHOST_MAX:
                self.state = self.GHOST
                px, py = self.kf.predict()
                vx = float(self.kf.kf.statePost[2][0])
                vy = float(self.kf.kf.statePost[3][0])
                return px, py, 0.0, False, vx, vy

        self.state = self.LOST
        return None

    def _detect(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        ry1, ry2 = int(h * RY1), int(h * RY2)
        rx1, rx2 = int(w * RX1), int(w * RX2)

        results  = self.model(frame, conf=YOLO_CONF, verbose=False)
        cands    = []

        for r in results:
            for b in r.boxes:
                if int(b.cls[0]) != BALL_CLASS:
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                bw, bh = x2-x1, y2-y1
                if bw > MAX_BOX_PX or bh > MAX_BOX_PX or bw < MIN_BOX_PX or bh < MIN_BOX_PX:
                    continue
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                
                # Must be within ROI
                if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                    continue
                
                cands.append((cx, cy, float(b.conf[0])))

        if not cands:
            return None

        # Prefer detection closest to Kalman prediction
        if self._pred and len(cands) > 1:
            px, py = self._pred
            cands.sort(key=lambda c: math.hypot(c[0]-px, c[1]-py))
            best = cands[0]
            if math.hypot(best[0]-px, best[1]-py) > MAX_JUMP_PX:
                return None
            return best

        return max(cands, key=lambda c: c[2])

class Analyser:
    """Dual-method bounce detection + shot analysis."""
    
    def __init__(self):
        self.pts   = deque(maxlen=90)
        self.vxb   = deque(maxlen=25)
        self.vyb   = deque(maxlen=25)
        self.spdb  = deque(maxlen=30)
        self.cool  = 0

    def push(self, x, y, fps=30.0):
        if self.pts:
            px, py = self.pts[-1]
            vx, vy = x - px, y - py
            self.vxb.append(vx)
            self.vyb.append(vy)
            spd = math.hypot(vx, vy) / PX_PER_METER * fps * 3.6
            self.spdb.append(min(spd, 220.0))
        self.pts.append((x, y))
        if self.cool > 0:
            self.cool -= 1

    def check_bounce(self):
        """Returns (bx, by) or None."""
        if self.cool > 0:
            return None
        pl = list(self.pts)

        # Method A: velocity reversal
        if len(self.vyb) >= VEL_WIN * 2 + 1:
            buf  = list(self.vyb)
            pre  = float(np.mean(buf[-VEL_WIN*2 : -VEL_WIN]))
            post = float(np.mean(buf[-VEL_WIN:]))
            if pre > BOUNCE_VY and post < -BOUNCE_VY:
                bp = pl[max(0, len(pl) - VEL_WIN - 1)]
                self.cool = BOUNCE_COOLDOWN
                return bp

        # Method B: local maximum
        if len(pl) >= 9:
            window = pl[-9:]
            ys = [p[1] for p in window]
            peak = int(np.argmax(ys))
            if 2 <= peak <= len(ys) - 3:
                rise = ys[peak] - ys[0]
                drop = ys[peak] - ys[-1]
                if rise > BOUNCE_LOCAL and drop > BOUNCE_LOCAL - 2:
                    bp = window[peak]
                    self.cool = BOUNCE_COOLDOWN
                    return bp

        return None

    def shot_angle(self):
        """Angle of trajectory in degrees."""
        if len(self.pts) < 8:
            return None
        pl = list(self.pts)
        p1, p2 = pl[-7], pl[-1]
        vx = p2[0] - p1[0]
        vy = p2[1] - p1[1]
        if abs(vx) < 0.5 and abs(vy) < 0.5:
            return None
        return math.degrees(math.atan2(vx, -vy))

    def current_speed(self):
        if not self.spdb:
            return 0.0
        return float(np.mean(list(self.spdb)[-6:]))

    def reset(self):
        self.__init__()



class DeliveryMgr:
    def __init__(self):
        self.data  = []
        self.over  = 1
        self.ball  = 0
        self.total = 0

    def log(self, bx, by, fw, fh, angle=None, speed=0.0) -> dict:
        self.ball  += 1
        self.total += 1
        if self.ball > BALLS_PER_OVER:
            self.over += 1
            self.ball  = 1

        length = self._classify_length(by, fh)
        line   = self._classify_line(bx, fw)
        shot, col = self._classify_shot(angle)

        entry = dict(
            num       = self.total,
            over      = self.over,
            ball_num  = self.ball,
            length    = length,
            line      = line,
            shot      = shot,
            shot_angle= round(angle, 1) if angle is not None else None,
            shot_color= col,
            speed     = round(speed, 1),
            nx        = round(bx / fw, 3),
            ny        = round(by / fh, 3),
        )
        self.data.append(entry)
        return entry

    def _classify_length(self, y, h):
        r = y / h
        if r > 0.78: return "YORKER"
        if r > 0.63: return "FULL"
        if r > 0.48: return "GOOD LENGTH"
        return "SHORT"

    def _classify_line(self, x, w):
        r = x / w
        if r < 0.38: return "DOWN LEG"
        if r < 0.46: return "LEG STUMP"
        if r < 0.54: return "MIDDLE"
        if r < 0.62: return "OFF STUMP"
        return "OUTSIDE OFF"

    def _classify_shot(self, a):
        if a is None:
            return "—", "#777777"
        for name, lo, hi, col in SHOT_ZONES:
            if lo <= a <= hi:
                return name, col
        return "—", "#777777"

    @property
    def indicator(self):
        return [i < self.ball for i in range(BALLS_PER_OVER)]

    def export_json(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fn = f"cricket_{ts}.json"
        with open(fn, "w") as f:
            json.dump({"total": self.total, "overs": self.over,
                       "deliveries": self.data}, f, indent=2)
        print(f"✅ JSON → {fn}")
        return fn

    def export_txt(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fn = f"cricket_summary_{ts}.txt"
        with open(fn, "w") as f:
            f.write("=" * 80 + "\n")
            f.write("         CRICKET ANALYTICS PRO - DELIVERY SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Deliveries: {self.total}\n")
            f.write(f"Overs Completed: {self.over}\n\n")
            
            f.write("-" * 80 + "\n")
            f.write(f"{'#':<5}{'OV.BL':<8}{'LENGTH':<14}{'LINE':<14}{'SHOT':<18}{'SPEED'}\n")
            f.write("-" * 80 + "\n")
            
            for d in self.data:
                f.write(f"{d['num']:<5}{d['over']}.{d['ball_num']:<6}"
                       f"{d['length']:<14}{d['line']:<14}"
                       f"{d['shot']:<18}{d['speed']} km/h\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("              SHOT DIRECTION BREAKDOWN (For Video Editing)\n")
            f.write("=" * 80 + "\n\n")
            
            # Group by shot
            shots = {}
            for d in self.data:
                s = d['shot']
                if s not in shots:
                    shots[s] = []
                shots[s].append(d['num'])
            
            for shot_name in ["OFF SIDE", "LEG SIDE", "STRAIGHT", "COVER/POINT", 
                             "MID-WICKET", "MID-OFF", "MID-ON", "SQUARE LEG", 
                             "THIRD MAN", "FINE LEG"]:
                if shot_name in shots:
                    nums = shots[shot_name]
                    f.write(f"{shot_name}: {len(nums)} deliveries\n")
                    f.write(f"  Ball Numbers: {', '.join(map(str, nums))}\n\n")
        
        print(f"✅ TXT → {fn}")
        return fn


def draw_pitch_map(canvas: tk.Canvas, deliveries: list):
    """Top-down pitch view."""
    canvas.delete("all")
    W = PM_W + PM_PAD * 2
    H = PM_H + PM_PAD * 2 + 18

    canvas.create_rectangle(0, 0, W, H, fill="#122012", outline="")

    px1, px2 = PM_PAD + 42, PM_PAD + PM_W - 42
    py1, py2 = PM_PAD, PM_PAD + PM_H

    # Length zones
    for _, flo, fhi, fc, _ in LENGTH_ZONES:
        zy1 = int(py1 + flo * PM_H)
        zy2 = int(py1 + fhi * PM_H)
        canvas.create_rectangle(0, zy1, W, zy2, fill=fc, outline="")

    # Pitch
    canvas.create_rectangle(px1, py1, px2, py2, fill="#c4a060", outline="#a07830", width=1)

    # Creases
    for fy in (0.06, 0.93):
        cy = int(py1 + fy * PM_H)
        canvas.create_line(px1-4, cy, px2+4, cy, fill="white", width=1)

    # Zone labels
    for name, flo, fhi, _, tc in LENGTH_ZONES:
        my = int(py1 + (flo + fhi) / 2 * PM_H)
        canvas.create_line(px2 + 2, my, W - 2, my, fill=tc, dash=(2, 3), width=1)
        canvas.create_text(W - 3, my, text=name, fill=tc, font=("Consolas", 6), anchor="e")

    # Bounce dots
    for d in deliveries:
        nx, ny = d["nx"], d["ny"]
        bx = px1 + (nx - RX1) / max(RX2 - RX1, 0.001) * (px2 - px1)
        by = py1 + (ny - RY1) / max(RY2 - RY1, 0.001) * PM_H
        bx = max(px1 + 2, min(px2 - 2, bx))
        by = max(py1 + 2, min(py2 - 2, by))
        col = LENGTH_ACCENT.get(d["length"], "#ffffff")
        canvas.create_oval(bx-5, by-5, bx+5, by+5, fill=col, outline="white", width=1)
        canvas.create_text(bx, by, text=str(d["num"]), fill="black", font=("Consolas", 5, "bold"))

    canvas.create_text(W // 2, H - 8, text="PITCH MAP", fill=TEXT_SEC, font=("Consolas", 7))


def draw_wagon_wheel(canvas: tk.Canvas, deliveries: list):
    """Wagon wheel shot chart."""
    canvas.delete("all")
    cx, cy, R = WW_CX, WW_CY, WW_R

    canvas.create_oval(cx-R, cy-R, cx+R, cy+R, fill="#142214", outline="#1e3a1e", width=2)
    
    r30 = int(R * 0.55)
    canvas.create_oval(cx-r30, cy-r30, cx+r30, cy+r30, outline="#1e3a1e", dash=(4, 4), width=1)

    pw = 13
    canvas.create_rectangle(cx-pw, cy-int(R*0.46), cx+pw, cy+int(R*0.46),
                           fill="#c4a060", outline="#a07830")

    # Zone dividers
    for a in [22, 65, 110, 155, -155, -110, -65, -22]:
        rad = math.radians(a)
        canvas.create_line(cx, cy, cx + R * math.sin(rad), cy - R * math.cos(rad),
                          fill="#2a2a2a", dash=(2, 4), width=1)

    # Labels
    for label, angle in [("ST", 0), ("MO", 42), ("C/P", 87), ("TM", 130),
                        ("FL", 165), ("SL", -130), ("MW", -87), ("MON", -42)]:
        rad = math.radians(angle)
        lx = cx + (R - 14) * math.sin(rad)
        ly = cy - (R - 14) * math.cos(rad)
        canvas.create_text(lx, ly, text=label, fill="#555566", font=("Consolas", 7))

    # Shot lines
    for d in deliveries:
        a = d.get("shot_angle")
        col = d.get("shot_color", "#666666")
        if a is None:
            continue
        rad = math.radians(a)
        ex = cx + R * 0.88 * math.sin(rad)
        ey = cy - R * 0.88 * math.cos(rad)
        canvas.create_line(cx, cy, ex, ey, fill=col, width=2)
        canvas.create_oval(ex-3, ey-3, ex+3, ey+3, fill=col, outline="")

    canvas.create_oval(cx-4, cy-4, cx+4, cy+4, fill=GOLD, outline="white", width=1)
    canvas.create_text(WW_SIZE // 2, WW_SIZE - 7, text="WAGON WHEEL",
                      fill=TEXT_SEC, font=("Consolas", 7))


# ════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ════════════════════════════════════════════════════════════
class CricketApp:

    def __init__(self):
        self._validate_paths()
        print("🔄  Loading YOLO model...")
        self.model = YOLO(MODEL_PATH)
        print("✅  Model loaded")

        self.cap = cv2.VideoCapture(VIDEO_PATH)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open video")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        print(f"✅  Video opened @ {self.fps:.1f} fps")

        # Components
        self.live_det = LiveDetector()
        self.tracker  = BallTracker(self.model)
        self.analyser = Analyser()
        self.mgr      = DeliveryMgr()

        # State
        self.fc = 0
        self.traj = deque(maxlen=70)
        self.bounce_pt = None
        self.shot_captured = False
        self.frames_post_b = 0
        self.delivery_active = False

        self._build_gui()

    def _validate_paths(self):
        if not os.path.exists(VIDEO_PATH):
            raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    def _build_gui(self):
        self.root = tk.Tk()
        self.root.title("🏏 Cricket Analytics Pro - Ultimate Edition v4.1")
        self.root.geometry("1160x720")
        self.root.configure(bg=BG_DARK)
        self.root.resizable(False, False)

        # Header
        hdr = tk.Frame(self.root, bg=BG_PANEL, height=42)
        hdr.pack(fill=tk.X)
        hdr.pack_propagate(False)

        tk.Label(hdr, text="CRICKET ANALYTICS PRO",
                bg=BG_PANEL, fg=ACCENT, font=("Consolas", 13, "bold")).pack(
                side=tk.LEFT, padx=14, pady=8)

        self.live_badge = tk.Label(hdr, text="● LIVE", bg=BG_PANEL, fg=GREEN_OK,
                                  font=("Consolas", 10, "bold"))
        self.live_badge.pack(side=tk.RIGHT, padx=14)

        self.det_lbl = tk.Label(hdr, text="Det: —", bg=BG_PANEL, fg=TEXT_SEC,
                               font=FONT_MONO)
        self.det_lbl.pack(side=tk.RIGHT, padx=6)

        # Content
        content = tk.Frame(self.root, bg=BG_DARK)
        content.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # LEFT - Video
        left = tk.Frame(content, bg=BG_DARK)
        left.pack(side=tk.LEFT, fill=tk.BOTH)

        self.video_lbl = tk.Label(left, bg="#000000", width=FRAME_W, height=FRAME_H)
        self.video_lbl.pack()

        # Status
        status_strip = tk.Frame(left, bg=BG_PANEL, height=30)
        status_strip.pack(fill=tk.X, pady=(3, 0))
        status_strip.pack_propagate(False)

        self.status_lbl = tk.Label(status_strip, text="Initialising...",
                                   bg=BG_PANEL, fg=TEXT_SEC, font=FONT_MONO)
        self.status_lbl.pack(side=tk.LEFT, padx=8, pady=5)

        self.speed_lbl = tk.Label(status_strip, text="— km/h", bg=BG_PANEL,
                                 fg=GOLD, font=("Consolas", 11, "bold"))
        self.speed_lbl.pack(side=tk.RIGHT, padx=10)

        self.length_badge = tk.Label(status_strip, text="", bg=BG_PANEL,
                                    fg="#ffffff", font=("Consolas", 9, "bold"))
        self.length_badge.pack(side=tk.RIGHT, padx=4)

        # RIGHT Panel
        right = tk.Frame(content, bg=BG_DARK, width=490)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(7, 0))
        right.pack_propagate(False)

        # Over counter
        oc = tk.Frame(right, bg=BG_CARD, relief=tk.FLAT)
        oc.pack(fill=tk.X, pady=(0, 5))

        over_top = tk.Frame(oc, bg=BG_CARD)
        over_top.pack(fill=tk.X, padx=10, pady=(6, 0))

        self.over_lbl = tk.Label(over_top, text="OVER 1", bg=BG_CARD, fg=ACCENT,
                                font=("Consolas", 13, "bold"))
        self.over_lbl.pack(side=tk.LEFT)

        self.total_lbl = tk.Label(over_top, text="Total: 0 deliveries",
                                 bg=BG_CARD, fg=TEXT_SEC, font=FONT_MONO)
        self.total_lbl.pack(side=tk.RIGHT)

        dots_row = tk.Frame(oc, bg=BG_CARD)
        dots_row.pack(pady=(4, 8), padx=12, anchor="w")
        self.ball_dots = []
        for _ in range(BALLS_PER_OVER):
            lbl = tk.Label(dots_row, text="●", bg=BG_CARD, fg="#252540",
                          font=("Consolas", 22))
            lbl.pack(side=tk.LEFT, padx=4)
            self.ball_dots.append(lbl)

        # Viz row
        viz = tk.Frame(right, bg=BG_DARK)
        viz.pack(fill=tk.X, pady=(0, 5))

        # Pitch map
        pm_card = tk.Frame(viz, bg=BG_CARD)
        pm_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))
        tk.Label(pm_card, text="PITCH MAP", bg=BG_CARD, fg=TEXT_SEC,
                font=("Consolas", 8)).pack(pady=(4, 1))

        cvw = PM_W + PM_PAD * 2
        cvh = PM_H + PM_PAD * 2 + 18
        self.pitch_cv = tk.Canvas(pm_card, width=cvw, height=cvh,
                                 bg="#122012", highlightthickness=0)
        self.pitch_cv.pack(padx=5, pady=(0, 5))

        # Wagon wheel
        ww_card = tk.Frame(viz, bg=BG_CARD)
        ww_card.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(4, 0))
        tk.Label(ww_card, text="WAGON WHEEL", bg=BG_CARD, fg=TEXT_SEC,
                font=("Consolas", 8)).pack(pady=(4, 1))

        self.ww_cv = tk.Canvas(ww_card, width=WW_SIZE, height=WW_SIZE,
                              bg="#0a1a0a", highlightthickness=0)
        self.ww_cv.pack(padx=5, pady=(0, 5))

        # Tabs
        style = ttk.Style()
        style.configure("Dark.TNotebook", background=BG_DARK)
        style.configure("Dark.TNotebook.Tab", background=BG_CARD2,
                       foreground=TEXT_SEC, font=FONT_MONO)
        style.map("Dark.TNotebook.Tab",
                 background=[("selected", BG_CARD)],
                 foreground=[("selected", ACCENT)])

        nb = ttk.Notebook(right, style="Dark.TNotebook")
        nb.pack(fill=tk.BOTH, expand=True)

        # Stats tab
        sf = tk.Frame(nb, bg=BG_CARD)
        nb.add(sf, text="  📊 Stats  ")
        self.stats_box = scrolledtext.ScrolledText(
            sf, bg=BG_CARD, fg=TEXT_PRI, font=FONT_MONO,
            relief=tk.FLAT, insertbackground=TEXT_PRI, wrap=tk.NONE)
        self.stats_box.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        # Log tab
        lf = tk.Frame(nb, bg=BG_CARD)
        nb.add(lf, text="  📋 Log  ")
        self.log_box = scrolledtext.ScrolledText(
            lf, bg=BG_CARD, fg=GREEN_OK, font=FONT_MONO,
            relief=tk.FLAT, insertbackground=GREEN_OK, wrap=tk.NONE)
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        # Summary tab
        smf = tk.Frame(nb, bg=BG_CARD)
        nb.add(smf, text="  📝 Summary  ")
        self.summary_box = scrolledtext.ScrolledText(
            smf, bg=BG_CARD, fg="#00ff88", font=FONT_MONO,
            relief=tk.FLAT, insertbackground="#00ff88", wrap=tk.NONE)
        self.summary_box.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

        # Buttons
        btn_row = tk.Frame(right, bg=BG_DARK)
        btn_row.pack(pady=5)
        
        def _btn(t, c, cmd):
            return tk.Button(btn_row, text=t, bg=c, fg="white", relief=tk.FLAT,
                           font=("Consolas", 9, "bold"), padx=10, pady=3,
                           cursor="hand2", command=cmd)

        _btn("💾 JSON", "#004499", self.mgr.export_json).pack(side=tk.LEFT, padx=3)
        _btn("📄 TXT", "#005522", self.mgr.export_txt).pack(side=tk.LEFT, padx=3)
        _btn("🔄 Reset", "#330022", self._reset_delivery).pack(side=tk.LEFT, padx=3)

        draw_pitch_map(self.pitch_cv, [])
        draw_wagon_wheel(self.ww_cv, [])

    def _reset_delivery(self):
        self.tracker.reset()
        self.analyser.reset()
        self.traj.clear()
        self.bounce_pt = None
        self.shot_captured = False
        self.frames_post_b = 0
        self.delivery_active = False
        print("🔄  Tracking reset")

    def _log_delivery(self, angle=None):
        if self.bounce_pt is None:
            return
        bx, by = self.bounce_pt
        spd = self.analyser.current_speed()
        entry = self.mgr.log(bx, by, FRAME_W, FRAME_H, angle, spd)

        self._update_over_ui()
        self._update_stats()
        self._update_log()
        self._update_summary()
        draw_pitch_map(self.pitch_cv, self.mgr.data)
        draw_wagon_wheel(self.ww_cv, self.mgr.data)

        la = LENGTH_ACCENT.get(entry["length"], "#ffffff")
        self.length_badge.config(text=f"{entry['length']}  {entry['line']}", fg=la)
        print(f"✅ #{entry['num']:02d}  O{entry['over']}.{entry['ball_num']}  "
              f"{entry['length']:<13}{entry['line']:<14}{entry['shot']:<18}{entry['speed']} km/h")

    def _update_over_ui(self):
        ind = self.mgr.indicator
        self.over_lbl.config(text=f"OVER {self.mgr.over}")
        self.total_lbl.config(text=f"Total: {self.mgr.total} deliveries")
        for i, dot in enumerate(self.ball_dots):
            dot.config(fg=GOLD if ind[i] else "#252540")

    def _update_stats(self):
        self.stats_box.delete("1.0", tk.END)
        put = lambda t: self.stats_box.insert(tk.END, t + "\n")
        sep = "═" * 50
        
        put(sep)
        put("  SESSION OVERVIEW")
        put(sep)
        put(f"  Deliveries : {self.mgr.total}")
        put(f"  Overs      : {self.mgr.over}")
        
        if self.mgr.data:
            spds = [d["speed"] for d in self.mgr.data if d["speed"] > 0]
            if spds:
                put(f"  Avg speed  : {np.mean(spds):.1f} km/h")
                put(f"  Max speed  : {max(spds):.1f} km/h")
        put("")
        
        if self.mgr.data:
            put("─" * 50)
            put("  LENGTH BREAKDOWN")
            put("─" * 50)
            lengths = [d["length"] for d in self.mgr.data]
            for name, *_ in LENGTH_ZONES:
                n = lengths.count(name)
                pct = n / len(lengths) * 100 if lengths else 0
                bar = "█" * int(pct / 5)
                put(f"  {name:<13}: {n:2d}  {bar}")
            put("")
            
            put("─" * 50)
            put("  LINE BREAKDOWN")
            put("─" * 50)
            lines = [d["line"] for d in self.mgr.data]
            for ln in LINE_LABELS:
                n = lines.count(ln)
                put(f"  {ln:<14}: {n}")
            put("")
            
            put("─" * 50)
            put("  SHOT ZONES")
            put("─" * 50)
            shots = {}
            for d in self.mgr.data:
                shots[d["shot"]] = shots.get(d["shot"], 0) + 1
            for s, n in sorted(shots.items(), key=lambda x: -x[1]):
                put(f"  {s:<18}: {n}")

    def _update_log(self):
        self.log_box.delete("1.0", tk.END)
        hdr = f"{'#':<5}{'OV.BL':<8}{'LENGTH':<14}{'LINE':<14}{'SHOT':<18}{'SPEED'}\n"
        self.log_box.insert(tk.END, hdr)
        self.log_box.insert(tk.END, "─" * 65 + "\n")
        
        for d in self.mgr.data:
            row = (f"{d['num']:<5}{d['over']}.{d['ball_num']:<6}"
                  f"{d['length']:<14}{d['line']:<14}"
                  f"{d['shot']:<18}{d['speed']} km/h\n")
            self.log_box.insert(tk.END, row)
        self.log_box.see(tk.END)

    def _update_summary(self):
        """Shot direction summary for video editing."""
        self.summary_box.delete("1.0", tk.END)
        put = lambda t: self.summary_box.insert(tk.END, t + "\n")
        
        put("=" * 70)
        put("        SHOT DIRECTION BREAKDOWN - FOR VIDEO EDITING")
        put("=" * 70)
        put("")
        
        if not self.mgr.data:
            put("No deliveries tracked yet...")
            return
        
        # Group by shot
        shots = {}
        for d in self.mgr.data:
            s = d['shot']
            if s not in shots:
                shots[s] = []
            shots[s].append(d['num'])
        
        # Main shot categories
        for shot_name in ["OFF SIDE", "LEG SIDE", "STRAIGHT"]:
            if shot_name in shots:
                nums = shots[shot_name]
                put(f"{shot_name} SHOTS: {len(nums)} deliveries")
                put(f"  Ball Numbers: {', '.join(map(str, nums))}")
                put("")
        
        # Detailed zones
        put("─" * 70)
        put("DETAILED SHOT ZONES:")
        put("─" * 70)
        
        for shot_name in sorted(shots.keys()):
            if shot_name not in ["OFF SIDE", "LEG SIDE", "STRAIGHT", "—"]:
                nums = shots[shot_name]
                put(f"{shot_name}: {len(nums)} deliveries")
                put(f"  Balls: {', '.join(map(str, nums))}")
                put("")

    def _process(self):
        ret, frame = self.cap.read()
        if not ret:
            self.status_lbl.config(text="✅ Video finished")
            self.mgr.export_json()
            self.mgr.export_txt()
            return

        self.fc += 1
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))
        disp = frame.copy()
        H, W = frame.shape[:2]

        # Live/replay check
        is_live = self.live_det.update(frame)
        self.live_badge.config(
            text="● LIVE" if is_live else "● REPLAY",
            fg=GREEN_OK if is_live else RED_OFF)
        
        if not is_live:
            cv2.putText(disp, "⏸ REPLAY / CUTAWAY", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 200), 2)
            self._render(disp)
            self.root.after(8, self._process)
            return

        # Ball detection
        result = self.tracker.step(frame, self.fc)

        if result:
            kx, ky, conf, real, vx, vy = result
            self.traj.append((kx, ky))
            self.analyser.push(kx, ky, self.fps)
            self.delivery_active = True

            # Draw ball
            dot_col = (0, 230, 80) if real else (80, 80, 220)
            cv2.circle(disp, (kx, ky), 6, dot_col, -1)
            cv2.circle(disp, (kx, ky), 8, (255, 255, 255), 1)
            if conf > 0.01:
                cv2.putText(disp, f"{conf:.2f}", (kx + 10, ky - 6),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.38, dot_col, 1)
            self.det_lbl.config(text=f"Det: {'REAL' if real else 'GHOST'}  conf={conf:.2f}")

            # Bounce detection
            if self.bounce_pt is None:
                bp = self.analyser.check_bounce()
                if bp:
                    self.bounce_pt = bp
                    self.shot_captured = False
                    self.frames_post_b = 0
                    print(f"  ⬇ Bounce at ({bp[0]}, {bp[1]})")

            # Shot capture
            if self.bounce_pt and not self.shot_captured:
                self.frames_post_b += 1
                if self.frames_post_b >= 10:
                    ang = self.analyser.shot_angle()
                    self._log_delivery(ang)
                    self.shot_captured = True
                    self._reset_delivery()

        else:
            self.det_lbl.config(text="Det: LOST")
            if self.delivery_active and self.bounce_pt is not None:
                ang = self.analyser.shot_angle()
                self._log_delivery(ang)
            self._reset_delivery()

        # Draw trajectory
        tl = list(self.traj)
        for i in range(1, len(tl)):
            a = i / max(len(tl), 1)
            col = (int(20 * a), int(200 * a), int(255 * (1 - a) + 50 * a))
            cv2.line(disp, tl[i-1], tl[i], col, 2)

        # Draw bounce
        if self.bounce_pt:
            bx, by = self.bounce_pt
            cv2.circle(disp, (bx, by), 11, (0, 255, 220), -1)
            cv2.circle(disp, (bx, by), 14, (255, 255, 255), 2)
            cv2.putText(disp, "BOUNCE", (bx + 16, by - 6),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 220), 2)

        # Historical bounces
        for d in self.mgr.data:
            hbx = int(d["nx"] * W)
            hby = int(d["ny"] * H)
            cv2.circle(disp, (hbx, hby), 4, (0, 180, 180), -1)

        # Overlays
        spd = self.analyser.current_speed()
        if spd > 0:
            cv2.putText(disp, f"{spd:.1f} km/h", (12, 34),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.85, (50, 255, 100), 2)
        
        if self.mgr.data:
            ld = self.mgr.data[-1]
            cv2.putText(disp, ld["length"], (12, 62),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 200, 255), 2)
            if ld["shot"] != "—":
                cv2.putText(disp, ld["shot"], (12, 88),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 210, 255), 2)

        # ROI (Pitch region)
        cv2.rectangle(disp, (int(W*RX1), int(H*RY1)),
                     (int(W*RX2), int(H*RY2)), (0, 200, 100), 2)
        
        # Add label
        cv2.putText(disp, "PITCH REGION", (int(W*RX1) + 5, int(H*RY1) - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 100), 1)

        # Status
        self.status_lbl.config(
            text=f"▶ LIVE  |  Frame {self.fc}  |  "
                 f"Deliveries: {self.mgr.total}  |  "
                 f"{'TRACKING' if result else 'LOST'}")
        self.speed_lbl.config(text=f"{spd:.1f} km/h" if spd > 0 else "— km/h")

        self._render(disp)
        self.root.after(1, self._process)

    def _render(self, frame: np.ndarray):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_lbl.imgtk = img
        self.video_lbl.configure(image=img)

    def run(self):
        self._process()
        self.root.mainloop()
        self.cap.release()
        print("👋 Session ended.")


# ════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = CricketApp()
    app.run()


# In[ ]:




