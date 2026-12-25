"""The Lead Crystal sign's metal letters in a pure camera rotation.

A rotation can't change a mirror's reflection, so each letter should only slide on screen. The camera holds at
-5.82,1.59,32.88 (yaw 357) pitched -6.6 degrees for STILL frames, then pitches up PITCH_STEP degrees a frame for
MOVE frames, 1440p, --time 1, a fixed EV. Written as a recorded camera path (--replay-path), since --camera-motion
has no pitch.

Flicker over the letters: each frame is warped back by the rotation's homography to the previous frame's view (a pure
rotation maps pixels exactly, whatever their depth), so a letter that only slides cancels; what's left is the
letters' change. Scored as display levels on the letters' faces: bright pixels of the first variant's settled frame,
two pixels off their edges (resampling reads thin bevels as change), warped with each frame so the mask follows the
surface points (a mask fixed to the screen read the faces brightening). sign_still.py measures the bevels.

Usage: sign_pitch.py [--ev 7.15] [--box x0,y0,x1,y1] name "flags" [name "flags" ...]
Frames go to out/sign/ev<EV>/<name>_<key>/, keyed by the flags, the camera path, the build, the shaders and the cooked
scene (run_key.py), and are reused only for the same inputs. Delete out/sign when done (about 6 MB a frame)."""
import argparse
import math
import shlex
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from run_key import run_key

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
POSITION = (-5.82, 1.59, 32.88)
YAW = 357.0
PITCH0 = -6.6
PITCH_STEP = 0.1  # degrees a frame: a slow look up
STILL = 60
MOVE = 24
EV100 = "6.15"  # --ev overrides
FOV = 0.717541397  # the Backrooms package camera's, which --camera keeps
WIDTH, HEIGHT = 2560, 1440


def rotation(yaw, pitch):
    """viewToWorld's 3 x 3: about +y by yaw, then about +x by pitch (CameraController's convention)."""
    y, p = math.radians(yaw), math.radians(pitch)
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    return ry @ rx


def pitch_of(frame):
    return PITCH0 + PITCH_STEP * max(0, frame - STILL)


def write_path(path, ev):
    lines = ["vcpt-camera-path 1", "packages backrooms",
             f"arguments --realtime --scene backrooms --camera {POSITION[0]},{POSITION[1]},{POSITION[2]},{YAW},{PITCH0}"]
    for k in range(STILL + MOVE):
        r = rotation(YAW, pitch_of(k))
        rows = [f"{r[i][0]:.9f} {r[i][1]:.9f} {r[i][2]:.9f} {POSITION[i]:.9f}" for i in range(3)]
        lines.append(f"frame {k / 60.0:.6f} {ev} 0 {FOV:.9f} " + " ".join(rows))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def display(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def warp_to(image, pitch_from, pitch_to):
    """The image rendered at pitch_from, resampled bilinearly into the view at pitch_to (a pitch about camera x)."""
    f = (HEIGHT / 2) / math.tan(FOV / 2)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    # Camera-space direction of each target pixel (y up, looking down -z), rotated into the source camera's space.
    d = np.stack([xx + 0.5 - WIDTH / 2, -(yy + 0.5 - HEIGHT / 2), -np.full_like(xx, f)], axis=-1)
    a = math.radians(pitch_to - pitch_from)
    c, s = math.cos(a), math.sin(a)
    dy = c * d[..., 1] - s * d[..., 2]
    dz = s * d[..., 1] + c * d[..., 2]
    sx = d[..., 0] * (-f / dz) + WIDTH / 2 - 0.5
    sy = -dy * (-f / dz) + HEIGHT / 2 - 0.5
    # Bilinear: nearest resampling read the letters' bevels as change.
    x0f, y0f = np.floor(sx), np.floor(sy)
    fx, fy = sx - x0f, sy - y0f
    ix, iy = x0f.astype(int), y0f.astype(int)
    valid = (ix >= 0) & (ix + 1 < WIDTH) & (iy >= 0) & (iy + 1 < HEIGHT)
    cx, cy = np.clip(ix, 0, WIDTH - 2), np.clip(iy, 0, HEIGHT - 2)
    out = ((1 - fx) * (1 - fy) * image[cy, cx] + fx * (1 - fy) * image[cy, cx + 1] + (1 - fx) * fy * image[cy + 1, cx]
           + fx * fy * image[cy + 1, cx + 1])
    out = np.where(valid, out, 0.0).astype(np.float32)
    return out, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--box", default="", help="x0,y0,x1,y1: the letters' region in the first moving frame")
    parser.add_argument("--threshold", type=float, default=180.0, help="display level the letters' mask starts at")
    parser.add_argument("--ev", default=EV100, help="EV100; a stop above the default keeps the faces unclipped")
    parser.add_argument("--flat", type=float, default=1e9, help="the settled frame's gradient a face pixel stays under")
    parser.add_argument("pairs", nargs=argparse.REMAINDER, help='name "flags" pairs')
    args = parser.parse_args()
    if not args.pairs or len(args.pairs) % 2:
        parser.error('variants come as name "flags" pairs')
    out = ROOT / "out/sign" / f"ev{args.ev}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "pitch.txt"
    write_path(path, args.ev)
    frames = STILL + MOVE
    first = STILL - 2
    x0, y0, x1, y1 = [int(v) for v in args.box.split(",")] if args.box else (0, 0, WIDTH, HEIGHT)
    region = np.zeros((HEIGHT, WIDTH), bool)
    region[y0:y1, x0:x1] = True
    masks = None  # the letters, from the first variant's settled frame, warped to each frame's view
    for name, flags in zip(args.pairs[0::2], args.pairs[1::2]):
        d = out / f"{name}_{run_key(ROOT, EXE, 'backrooms', flags, path.read_text())}"
        d.mkdir(exist_ok=True)
        if not (d / f"s_{frames - 1:04d}.png").exists():
            subprocess.run([str(EXE), "--headless", "--realtime", "--scene", "backrooms", "--size", f"{WIDTH}x{HEIGHT}",
                            "--time", "1", "--ev100", args.ev, "--replay-path", str(path), "--frames", str(frames),
                            "--screenshot", str(d / "s.png"), "--screenshot-frames", str(frames - first),
                            *shlex.split(flags)], check=True, cwd=ROOT, capture_output=True)
        images = {k: display(d / f"s_{k:04d}.png") for k in range(first, frames)}
        if masks is None:
            settled = images[STILL - 1]
            # Face interiors only: at edges the warp's nearest resampling differs by a pixel, which reads as change.
            gy, gx = np.gradient(settled)
            flat = np.hypot(gx, gy) < args.flat
            for _ in range(2):  # and off the letters' edges by two pixels
                flat = flat & (settled > args.threshold)
                flat = flat & np.roll(flat, 1, 0) & np.roll(flat, -1, 0) & np.roll(flat, 1, 1) & np.roll(flat, -1, 1)
            settled = np.where(flat, settled, 0.0)
            masks = {}
            for k in range(STILL - 1, frames):
                warped, valid = warp_to(settled, PITCH0, pitch_of(k))
                masks[k] = valid & region & (warped > args.threshold)
        diffs = []
        for k in range(STILL + 1, frames):
            back, valid = warp_to(images[k - 1], pitch_of(k - 1), pitch_of(k))
            diffs.append(np.abs(images[k] - back)[masks[k] & valid])
        still = np.abs(images[STILL - 1] - images[STILL - 2])[masks[STILL - 1]]
        moving = np.concatenate(diffs)
        level = np.mean([images[k][masks[k]].mean() for k in range(STILL + 1, frames)])
        print(f"{name:20s} moving: mean {moving.mean():.2f} p99 {np.quantile(moving, 0.99):.1f} "
              f"jumps over 12: {100 * (moving > 12).mean():.2f}% (still {100 * (still > 12).mean():.2f}%)  "
              f"still: mean {still.mean():.2f} p99 {np.quantile(still, 0.99):.1f}  level {level:.1f} "
              f"(settled {images[STILL - 1][masks[STILL - 1]].mean():.1f}, {moving.size} px)")


if __name__ == "__main__":
    main()
