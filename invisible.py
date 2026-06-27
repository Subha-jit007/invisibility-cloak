#!/usr/bin/env python3
"""
Invisibility Cloak
==================
Pinch your fingers and hold for ~2 seconds to dissolve into your background with
an animated foggy / bubbly transition, then go fully invisible -- the camera
renders the empty room where you were standing. Show an open palm to reappear.

Powered by the MediaPipe Tasks API (Image Segmenter for the person mask +
Hand Landmarker for pinch / open-palm gestures). The effects are pure OpenCV +
NumPy, no GPU needed. Model files are downloaded automatically on first run.

Performance
-----------
Targets 60 fps. The displayed image is kept at full capture resolution (sharp),
while the neural nets run on a small downscaled copy. Hand detection (the most
expensive stage) runs every Nth frame; the gesture state is integrated over time
so this stays responsive. The camera is asked for MJPG @ 60 fps.

Controls
--------
  pinch + hold      vanish (over --fade seconds)
  open palm (hold)  reappear
  b                 capture background NOW (step out of frame first)
  r                 reset to visible
  h                 toggle faint hand hint (aim your palm while invisible)
  m                 toggle mask debug view
  q / ESC           quit
"""

import argparse
import math
import os
import sys
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions


# --------------------------------------------------------------------------- #
#  Models (downloaded once into ./models)
# --------------------------------------------------------------------------- #
HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
SEG_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite"

# Standard MediaPipe 21-landmark hand skeleton.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def ensure_model(models_dir, name, url):
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, name)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        print(f"[models] downloading {name} ...")
        urllib.request.urlretrieve(url, path)
        print(f"[models] saved {path} ({os.path.getsize(path)} bytes)")
    return path


# --------------------------------------------------------------------------- #
#  Small math / noise helpers
# --------------------------------------------------------------------------- #
def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def smoothstep(edge0, edge1, x):
    """Hermite smoothstep. edge0/edge1 may be arrays; x scalar (or vice-versa)."""
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def flow_noise(h, w, t, seed=0.0):
    """Cheap, smooth, animated scalar field in [0, 1] -- looks like drifting fog."""
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    n = np.sin((xs * 6.0 + t * 0.70 + seed) * 2 * np.pi) * np.cos((ys * 5.0 - t * 0.50) * 2 * np.pi)
    n += 0.6 * np.sin((xs * 11.0 - t * 0.90 + ys * 3.0 + seed) * 2 * np.pi)
    n += 0.5 * np.sin((ys * 9.0 + t * 0.60 - seed) * 2 * np.pi)
    n -= n.min()
    n /= (n.max() + 1e-6)
    return n


def flow_noise_fast(h, w, t, seed=0.0):
    """flow_noise computed at quarter resolution then upsampled (cheaper)."""
    small = flow_noise(max(2, h // 4), max(2, w // 4), t, seed)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- #
#  Bubble particle
# --------------------------------------------------------------------------- #
class Bubble:
    __slots__ = ("x", "y", "r", "vy", "drift", "age", "life")

    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)
        self.r = np.random.uniform(2.5, 9.0)
        self.vy = np.random.uniform(35.0, 95.0)        # px/s, upward
        self.drift = np.random.uniform(-18.0, 18.0)    # px/s, sideways
        self.age = 0.0
        self.life = np.random.uniform(0.6, 1.5)

    def update(self, dt):
        self.age += dt
        self.y -= self.vy * dt
        self.x += self.drift * dt
        self.r += 6.0 * dt           # bubbles swell as they rise
        return self.age < self.life


# --------------------------------------------------------------------------- #
#  The cloak
# --------------------------------------------------------------------------- #
class InvisibilityCloak:
    def __init__(self, args):
        self.fade_time = max(0.2, args.fade)
        self.pinch_thr = args.pinch
        self.use_diff = not args.no_diff
        self.bg_learn = args.bg_learn
        self.proc_h = max(180, args.proc_height)   # neural-net input height
        self.hand_every = max(1, args.hand_every)  # run hand detection every Nth frame

        self.fog_color = np.array([252.0, 248.0, 242.0], dtype=np.float32)  # cool white (BGR)
        self.warp_amp = 14.0      # px displacement at peak of transition
        self.shimmer = 2.5        # px displacement while fully invisible

        # runtime state
        self.state = "visible"    # visible | invisible | returning
        self.progress = 0.0       # 0 = visible, 1 = invisible
        self.open_timer = 0.0
        self.bg = None            # float32 HxWx3 background plate
        self.mask_ema = None      # proc-resolution
        self.bubbles = []
        self.gx = self.gy = None  # base remap grids (lazy, full res)
        self.proc_size = None     # (w, h) for inference
        self.frame_idx = 0
        self._cache = (None, 1.0, 0)   # last (pts, pinch, ext)
        self.t0 = time.time()
        self.show_hint = True
        self.show_mask = False

        models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        hand_path = ensure_model(models_dir, "hand_landmarker.task", HAND_URL)
        seg_path = ensure_model(models_dir, "selfie_segmenter.tflite", SEG_URL)

        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=hand_path),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.5))
        self.segmenter = vision.ImageSegmenter.create_from_options(
            vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=seg_path),
                running_mode=vision.RunningMode.IMAGE,
                output_confidence_masks=True))

    # -- gestures ---------------------------------------------------------- #
    def read_hand(self, hand_res, w, h):
        if not hand_res.hand_landmarks:
            return None, 1.0, 0
        lm = hand_res.hand_landmarks[0]          # landmarks are normalized [0,1]
        pts = [(p.x * w, p.y * h) for p in lm]
        palm = _dist(pts[0], pts[9]) + 1e-6
        pinch = _dist(pts[4], pts[8]) / palm
        ext = 0
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
            if _dist(pts[tip], pts[0]) > _dist(pts[pip], pts[0]) * 1.15:
                ext += 1
        return pts, pinch, ext

    def update_state(self, dt, pinch, ext, has_hand):
        T = self.fade_time
        if self.state == "visible":
            pinching = has_hand and pinch < self.pinch_thr
            if pinching:
                self.progress += dt / T
            else:
                self.progress -= dt / T * 1.6          # recover if you let go early
            self.progress = float(np.clip(self.progress, 0.0, 1.0))
            if self.progress >= 1.0:
                self.state, self.progress, self.open_timer = "invisible", 1.0, 0.0
        elif self.state == "invisible":
            self.progress = 1.0
            if has_hand and ext >= 4:
                self.open_timer += dt
                if self.open_timer > 0.25:
                    self.state = "returning"
            else:
                self.open_timer = 0.0
        elif self.state == "returning":
            self.progress -= dt / T
            if self.progress <= 0.0:
                self.state, self.progress = "visible", 0.0

    # -- segmentation / background ---------------------------------------- #
    def refine_mask(self, raw, small_bgr):
        """Clean up a raw proc-resolution foreground probability -> soft mask."""
        m = raw
        if self.use_diff and self.bg is not None:
            bs = cv2.resize(self.bg, (small_bgr.shape[1], small_bgr.shape[0]))
            diff = np.abs(small_bgr.astype(np.float32) - bs).mean(axis=2)
            m = np.maximum(m, smoothstep(22.0, 55.0, diff))
        m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)   # over-cover silhouette
        m = cv2.GaussianBlur(m, (0, 0), 2.0)                         # feather
        m = np.clip(m * 1.2, 0.0, 1.0)
        if self.mask_ema is None or self.mask_ema.shape != m.shape:
            self.mask_ema = m
        else:
            self.mask_ema = 0.6 * m + 0.4 * self.mask_ema
        return self.mask_ema

    def update_bg(self, bgr, m):
        f = bgr.astype(np.float32)
        if self.bg is None:
            self.bg = f.copy()
            return
        learn = cv2.GaussianBlur((m < 0.25).astype(np.float32), (0, 0), 2.0)[..., None]
        a = self.bg_learn
        self.bg = self.bg * (1.0 - a * learn) + f * (a * learn)

    def capture_bg(self, bgr):
        self.bg = bgr.astype(np.float32).copy()

    # -- bubbles ----------------------------------------------------------- #
    def spawn_bubbles(self, dt, env, m):
        if env < 0.05 or len(self.bubbles) > 140:
            return
        n = int(env * 60.0 * dt) + (1 if np.random.rand() < env else 0)
        if n <= 0:
            return
        ys, xs = np.where(m > 0.5)
        if len(xs) == 0:
            return
        idx = np.random.randint(0, len(xs), size=n)
        for i in idx:
            self.bubbles.append(Bubble(xs[i], ys[i]))

    def draw_bubbles(self, out, dt):
        self.bubbles = [b for b in self.bubbles if b.update(dt)]
        if not self.bubbles:
            return out
        h, w = out.shape[:2]
        layer = np.zeros_like(out)
        alpha = np.zeros((h, w), np.float32)
        for b in self.bubbles:
            x, y, r = int(b.x), int(b.y), int(b.r)
            if r < 1 or x < -r or y < -r or x > w + r or y > h + r:
                continue
            a = (1.0 - b.age / b.life) * 0.55
            cv2.circle(layer, (x, y), r, (250, 248, 245), -1, cv2.LINE_AA)
            cv2.circle(alpha, (x, y), r, a, -1, cv2.LINE_AA)
            cv2.circle(layer, (x - r // 3, y - r // 3), max(1, r // 3), (255, 255, 255), -1, cv2.LINE_AA)
        a3 = cv2.GaussianBlur(alpha, (0, 0), 1.5)[..., None]
        return out * (1.0 - a3) + layer * a3

    # -- main composite (full resolution) --------------------------------- #
    def render(self, bgr, m, dt):
        h, w = bgr.shape[:2]
        if self.gx is None or self.gx.shape != (h, w):
            self.gx, self.gy = np.meshgrid(np.arange(w, dtype=np.float32),
                                           np.arange(h, dtype=np.float32))
        real = bgr.astype(np.float32)
        bg = self.bg if self.bg is not None else real
        p = self.progress
        t = time.time() - self.t0

        # fast path: fully visible and nothing in flight -> native frame, full fps
        if p <= 0.0 and self.state == "visible" and not self.bubbles:
            return bgr

        env = math.sin(math.pi * min(max(p, 0.0), 1.0))   # 0 at ends, 1 mid-transition

        # ONE remap: warp the body while dissolving, or shimmer the background when gone
        amp = self.warp_amp * env + (self.shimmer if self.state == "invisible" else 0.0)
        person_layer, bg_layer = real, bg
        if amp > 0.05:
            nx = flow_noise_fast(h, w, t * 0.6, 1.3)
            ny = flow_noise_fast(h, w, t * 0.6, 7.7)
            map_x = self.gx + (nx - 0.5) * 2.0 * amp
            map_y = self.gy + (ny - 0.5) * 2.0 * amp
            if self.state == "invisible":
                bg_layer = cv2.remap(bg, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            else:
                person_layer = cv2.remap(real, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # dissolve front -- bubbly because the rank field is drifting fog noise
        if self.state == "invisible":
            d = np.float32(1.0)
        elif p <= 0.0:
            d = np.float32(0.0)
        else:
            rank = flow_noise_fast(h, w, t * 0.15, 2.0)
            d = smoothstep(rank - 0.18, rank + 0.18, p)

        vis_person = (m * (1.0 - d))[..., None]
        gone = (m * d)[..., None]
        nonp = (1.0 - m)[..., None]
        out = real * nonp + person_layer * vis_person + bg_layer * gone

        # cool fog glow on the body, strongest mid-transition (computed at half res)
        if env > 0.02:
            hw = (max(2, w // 2), max(2, h // 2))
            fog_n = flow_noise(hw[1], hw[0], t * 0.9, 4.2)
            md = cv2.GaussianBlur(cv2.resize(m, hw), (0, 0), 4.0)
            fog_a = cv2.resize(np.clip(env * (0.30 + 0.70 * fog_n) * md, 0.0, 0.85), (w, h))[..., None]
            out = out * (1.0 - fog_a) + self.fog_color * fog_a

        # bubbles
        self.spawn_bubbles(dt, env, m)
        out = self.draw_bubbles(out, dt)

        return np.clip(out, 0, 255).astype(np.uint8)

    # -- overlays ---------------------------------------------------------- #
    def draw_hand_hint(self, frame, pts):
        if not (self.show_hint and pts and self.state in ("invisible", "returning")):
            return frame
        ov = frame.copy()
        for a, b in HAND_CONNECTIONS:
            pa, pb = pts[a], pts[b]
            cv2.line(ov, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (200, 255, 220), 1, cv2.LINE_AA)
        for x, y in pts:
            cv2.circle(ov, (int(x), int(y)), 2, (220, 255, 230), -1, cv2.LINE_AA)
        return cv2.addWeighted(ov, 0.25, frame, 0.75, 0)

    def draw_hud(self, frame, fps):
        h, w = frame.shape[:2]
        label = {"visible": "VISIBLE", "invisible": "INVISIBLE", "returning": "REAPPEARING"}[self.state]
        color = {"visible": (180, 180, 180), "invisible": (120, 230, 120), "returning": (120, 200, 255)}[self.state]
        cv2.putText(frame, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        bw, bh, x0, y0 = 220, 10, 16, 46
        cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + bh), (90, 90, 90), 1)
        cv2.rectangle(frame, (x0, y0), (x0 + int(bw * self.progress), y0 + bh), color, -1)
        tip = "pinch + hold to vanish" if self.state == "visible" else "open palm to reappear"
        cv2.putText(frame, tip, (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        if self.bg is None:
            cv2.putText(frame, "press 'b' to capture background (step out of frame)",
                        (16, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 200, 255), 1, cv2.LINE_AA)
        col = (120, 230, 120) if fps >= 55 else (200, 200, 200) if fps >= 28 else (120, 160, 255)
        cv2.putText(frame, f"{fps:4.1f} fps", (w - 116, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        if self.show_mask and self.mask_ema is not None:
            mv = cv2.applyColorMap((self.mask_ema * 255).astype(np.uint8), cv2.COLORMAP_BONE)
            mv = cv2.resize(mv, (w // 4, h // 4))
            frame[8:8 + mv.shape[0], w - 8 - mv.shape[1]:w - 8] = mv
        return frame

    # -- pipeline ---------------------------------------------------------- #
    def infer(self, frame):
        """Run the nets on a downscaled copy; return (full-res mask, pts, pinch, ext)."""
        h, w = frame.shape[:2]
        if self.proc_size is None:
            ph = min(self.proc_h, h)
            self.proc_size = (max(2, int(round(w * ph / h))), ph)
        pw, ph = self.proc_size
        small = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

        if self.frame_idx % self.hand_every == 0:
            self._cache = self.read_hand(self.hands.detect(mp_image), w, h)
        self.frame_idx += 1

        seg = self.segmenter.segment(mp_image).confidence_masks[0].numpy_view()
        raw = (seg[..., 0] if seg.ndim == 3 else seg).astype(np.float32).copy()
        mask_proc = self.refine_mask(raw, small)
        mask = cv2.resize(mask_proc, (w, h), interpolation=cv2.INTER_LINEAR)
        pts, pinch, ext = self._cache
        return mask, pts, pinch, ext

    def process_frame(self, frame, dt):
        """One full pipeline pass on a BGR frame -> rendered BGR frame."""
        mask, pts, pinch, ext = self.infer(frame)
        self.update_state(dt, pinch, ext, pts is not None)
        self.update_bg(frame, mask)
        out = self.render(frame, mask, dt)
        out = self.draw_hand_hint(out, pts)
        return out

    def close(self):
        self.hands.close()
        self.segmenter.close()


# --------------------------------------------------------------------------- #
#  Self-test (no camera) -- exercises the whole pipeline on synthetic frames
# --------------------------------------------------------------------------- #
def selftest(args):
    print("[selftest] building pipeline ...")
    cloak = InvisibilityCloak(args)
    h, w = 720, 1280
    yy, xx = np.mgrid[0:h, 0:w]
    room = np.dstack([(xx * 255 // w).astype(np.uint8),
                      (yy * 255 // h).astype(np.uint8),
                      np.full((h, w), 90, np.uint8)])
    frame = room.copy()
    cv2.rectangle(frame, (w // 2 - 110, 90), (w // 2 + 110, h - 30), (40, 60, 200), -1)
    cloak.capture_bg(room)

    print(f"[selftest] proc input will be ~{cloak.proc_h}px tall; timing {1280}x{720} loop ...")
    # correctness: at progress 1 the body must read as background, not the person
    cloak.state, cloak.progress = "invisible", 1.0
    mask, *_ = cloak.infer(frame)
    out = cloak.render(frame, mask, 1 / 60)
    reg = (slice(120, h - 60), slice(w // 2 - 70, w // 2 + 70))
    e_bg = float(np.abs(out[reg].astype(np.float32) - room[reg]).mean())
    e_pn = float(np.abs(out[reg].astype(np.float32) - frame[reg]).mean())
    print(f"[selftest] invisible: mean|out-bg|={e_bg:.2f}  mean|out-person|={e_pn:.2f}  "
          f"-> {'PASS' if e_bg < 8 and e_pn > 50 else 'FAIL'}")

    # throughput: steady visible state (the common case)
    cloak.state, cloak.progress = "visible", 0.0
    cloak.process_frame(frame, 1 / 60)            # warm up
    n = 120
    t = time.perf_counter()
    for _ in range(n):
        cloak.process_frame(frame, 1 / 60)
    dt = (time.perf_counter() - t) / n
    print(f"[selftest] steady compute: {dt*1000:5.2f} ms/frame -> {1/dt:5.1f} fps "
          f"(hand_every={cloak.hand_every})")
    cloak.close()


# --------------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="MediaPipe invisibility cloak")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=60, help="camera fps to request")
    ap.add_argument("--fade", type=float, default=2.0, help="dissolve duration in seconds")
    ap.add_argument("--pinch", type=float, default=0.5, help="pinch ratio threshold (lower = tighter)")
    ap.add_argument("--bg-learn", type=float, default=0.03, help="background learn rate per frame")
    ap.add_argument("--proc-height", type=int, default=360, help="neural-net input height (smaller = faster)")
    ap.add_argument("--hand-every", type=int, default=2, help="run hand detection every Nth frame")
    ap.add_argument("--no-diff", action="store_true", help="disable background-difference mask booster")
    ap.add_argument("--no-mirror", action="store_true", help="do not mirror the view")
    ap.add_argument("--selftest", action="store_true", help="run headless pipeline test and exit")
    args = ap.parse_args()

    cv2.setUseOptimized(True)

    if args.selftest:
        selftest(args)
        return

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else 0
    cap = cv2.VideoCapture(args.camera, backend)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # MJPG lets most webcams hit 60 fps
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}", file=sys.stderr)
        sys.exit(1)
    print(f"camera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
          f"@ {cap.get(cv2.CAP_PROP_FPS):.0f} fps (requested {args.width}x{args.height}@{args.fps})")

    cloak = InvisibilityCloak(args)
    win = "Invisibility Cloak"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    prev = time.time()
    fps = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            now = time.time()
            dt = min(0.1, max(1e-3, now - prev))
            prev = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

            out = cloak.process_frame(frame, dt)
            out = cloak.draw_hud(out, fps)
            cv2.imshow(win, out)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("b"):
                cloak.capture_bg(frame)
            elif key == ord("r"):
                cloak.state, cloak.progress = "visible", 0.0
            elif key == ord("h"):
                cloak.show_hint = not cloak.show_hint
            elif key == ord("m"):
                cloak.show_mask = not cloak.show_mask
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cloak.close()


if __name__ == "__main__":
    main()
