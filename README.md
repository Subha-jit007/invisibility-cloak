# Invisibility Cloak 🫥

Pinch your fingers and **hold for ~2 seconds** to dissolve into your background
with a foggy, bubbly transition — then go **fully invisible**: the camera renders
the empty room behind you. Show an **open palm** to reappear.

Built with **MediaPipe** (Selfie Segmentation + Hands) and **OpenCV/NumPy**.
No GPU required.

## How it works

| Stage | Technique |
|-------|-----------|
| Who is "you" | MediaPipe Selfie Segmentation → soft person mask (boosted with a background-difference mask) |
| The empty room | A background plate learned continuously from non-you pixels, or captured on demand with `b` |
| The trigger | MediaPipe Hands → a held **pinch** drives a 0→1 vanish progress; letting go reverses it |
| The 2s effect | Noise-driven **dissolve front** (bubbly, not a flat fade) + watery displacement wobble + cool **fog glow** + rising **bubble particles** |
| Invisible | Your pixels are replaced by the background plate, with a faint heat-haze shimmer |

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python invisible.py
```

### First time
1. Start the app and **step out of frame**, then press **`b`** to capture a clean
   background. (It also learns the background continuously, so just moving around
   for a few seconds works too.)
2. Step back in, **pinch your thumb + index together and hold** — watch yourself
   dissolve into fog over ~2 seconds.
3. **Open your palm and hold** to reappear.

### Controls

| Key | Action |
|-----|--------|
| pinch + hold | vanish |
| open palm (hold) | reappear |
| `b` | capture background now |
| `r` | reset to visible |
| `h` | toggle faint hand hint (aim your palm while invisible) |
| `m` | toggle mask debug view |
| `q` / `Esc` | quit |

### Useful flags

```bash
python invisible.py --camera 1 --width 1280 --height 720   # different cam / resolution
python invisible.py --fade 3.0                             # slower 3s dissolve
python invisible.py --pinch 0.4                            # require a tighter pinch
python invisible.py --no-diff                              # mask from segmentation only
python invisible.py --selftest                             # headless pipeline test, no camera
```

## Tips for a clean vanish
- Keep the camera still (a tripod or propped phone/laptop is ideal).
- Even, steady lighting — the background plate hates sudden exposure shifts.
- A background that contrasts with your clothing helps the mask.
- If part of you lingers, press `b` again while out of frame to refresh the plate.
