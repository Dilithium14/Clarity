#!/usr/bin/env python3
"""The Backrooms gymnasium's wood floor in motion (decisions 0164 to 0166): flicker by floor region, and the moving
frame against a reference.

A camera rocks along its right axis (STEP meters a frame, out and back over 32 frames) after 40 still frames, at
2560 x 1440, fixed EV 6.19, in the release build. Frames 32 apart share a pose, so their difference is what changes in
time. Renders, paths and references go to out/benchmark/wood (or WOOD_OUT); WOOD_CAMERA picks the camera (corner,
landmark, perimeter, metal) and WOOD_STEP the step (the metal room used 0.03).

  python tools/benchmark/wood.py path                      writes the camera's rocking path
  python tools/benchmark/wood.py reference                 renders the start pose at 1024 samples (ref_<camera>.png)
  python tools/benchmark/wood.py render <name> [app args]  replays the path, saves the last 36 frames (skips if present)
  python tools/benchmark/wood.py report <name>...          flicker per region: noise (half the mean squared difference
                                                           of frames 32 apart, 1e-4) and outliers (|d| > 0.04, per 1e4)
  python tools/benchmark/wood.py detail <name>...          frame 104 (the turn, pose 0) against the reference: error
                                                           after a 5-pixel box and detail kept, mid and near floor
  python tools/benchmark/wood.py junction <name>...        the same in the junction band (16 px below a wall's base),
                                                           the strip and the near floor, after a 3x3 box
  python tools/benchmark/wood.py highlights <name>...      the reference's brightest 2% of floor pixels below row 900
                                                           (the lights' reflections): signed and RMS error at frame 104
  python tools/benchmark/wood.py metal <name>...           the metal camera's cube, sphere, Suzanne and floor: flicker,
                                                           grain, error and mean

Everything is in display levels of the saved PNGs (0 to 255, report's thresholds in 0 to 1)."""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
OUT = Path(os.environ.get("WOOD_OUT", ROOT / "out/benchmark/wood"))
CAMERA = os.environ.get("WOOD_CAMERA", "corner")
STEP = float(os.environ.get("WOOD_STEP", "0.06"))  # meters a frame along the camera's right axis
STILL, PERIOD, CYCLES, SAVED = 40, 32, 3, 36
FRAMES = STILL + PERIOD * CYCLES
TURN = 104  # a saved frame at pose 0
EV = 6.19
FOV = 0.7175414  # the scene camera's
CAMERAS = {"corner": (-8.70, 1.24, 41.11, -127.8, -11.0), "landmark": (-20.23, 1.41, 32.29, 239.8, -1.0),
           "metal": (-17.5, 1.6, 7.3, -90.0, -12.0), "perimeter": (-12.7722, 1.7858, 30.5478, 901.527, -1.859)}
# The floor's edge at the start pose (left end, the corner, right end), and the columns where it is a wall's base.
EDGES = {"corner": ((0, 947), (1395, 736), (2560, 1024)), "landmark": ((0, 896), (1587, 819), (2560, 883)),
         "perimeter": ((0, 886), (1280, 891), (2560, 896))}
COLUMNS = {"perimeter": (150, 2400)}
REC709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def path_file():
    return OUT / f"rock_{CAMERA}.txt"


def pose(frame):
    moving = frame - STILL
    if moving <= 0:
        return 0.0
    phase = moving % PERIOD
    return STEP * (phase if phase <= PERIOD // 2 else PERIOD - phase)


def rotation():
    _, _, _, yaw, pitch = CAMERAS[CAMERA]
    yaw, pitch = math.radians(yaw), math.radians(pitch)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])


def write_path():
    OUT.mkdir(parents=True, exist_ok=True)
    r = rotation()
    start = np.array(CAMERAS[CAMERA][:3])
    lines = ["vcpt-camera-path 1", "packages backrooms", "arguments --realtime --scene backrooms"]
    for frame in range(FRAMES):
        t = start + pose(frame) * r[:, 0]
        rows = [" ".join(f"{v:.9g}" for v in list(r[i]) + [t[i]]) for i in range(3)]
        lines.append(f"frame 0.0166666667 {EV} 0 {FOV} " + " ".join(rows))
    path_file().write_text("\n".join(lines) + "\n")


def run(args):
    done = subprocess.run([str(EXE), "--no-validation", "--headless", "--size", "2560x1440", "--scene", "backrooms",
                           "--ev100", str(EV)] + args, cwd=ROOT, capture_output=True, text=True,
                          stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        print("failed", (done.stdout + done.stderr)[-1500:])
        sys.exit(1)


def reference():
    OUT.mkdir(parents=True, exist_ok=True)
    camera = ",".join(str(v) for v in CAMERAS[CAMERA])
    run(["--reference", "--camera", camera, "--frames", "1024", "--screenshot", str(OUT / f"ref_{CAMERA}.png")])


def render(name, extra):
    if (OUT / f"{name}_{FRAMES - 1:04d}.png").exists():
        return
    if not path_file().exists():
        write_path()
    run(["--realtime", "--replay-path", str(path_file()), "--frames", str(FRAMES), "--screenshot",
         str(OUT / f"{name}.png"), "--screenshot-frames", str(SAVED)] + extra)


def luminance(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) @ REC709


def frame(name, index):
    return luminance(OUT / f"{name}_{index:04d}.png")


def box(a, r):
    k = 2 * r + 1
    c = np.cumsum(np.cumsum(np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge"), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def masks():
    (xa, ya), (xc, yc), (xb, yb) = EDGES[CAMERA]
    y, x = np.mgrid[0:1440, 0:2560]
    below = y - np.where(x < xc, ya + (yc - ya) * x / xc, yc + (yb - yc) * (x - xc) / (xb - xc))
    lo, hi = COLUMNS.get(CAMERA, (0, 2560))
    columns = (x >= lo) & (x < hi)
    return {"junction": (below >= 0) & (below < 16) & columns, "strip": (below > 12) & (below < 70),
            "mid": (below >= 70) & (below < 250), "near": y >= 1150}


def report(name):
    regions = masks()
    rows = {k: [] for k in regions}
    for t in range(FRAMES - SAVED, FRAMES - PERIOD):
        a, b = frame(name, t) / 255.0, frame(name, t + PERIOD) / 255.0
        for k, m in regions.items():
            d = (a - b)[m]
            rows[k].append((np.mean(d * d) / 2 * 1e4, np.mean(np.abs(d) > 0.04) * 1e4, a[m].mean()))
    cells = [f"{k}: noise {r[0]:6.3f}e-4 |d|>0.04 {r[1]:7.1f}/1e4 mean {r[2]:.4f}"
             for k, r in ((k, np.mean(v, axis=0)) for k, v in rows.items())]
    print(f"{name:24s} " + "   ".join(cells))


def detail(name, ref):
    rb5 = box(ref, 2)
    rd = rb5 - box(ref, 12)
    a = frame(name, TURN)
    b5 = box(a, 2)
    d = b5 - box(a, 12)
    cells = []
    for k, (y0, y1) in {"mid": (950, 1150), "near": (1150, 1440)}.items():
        err = np.sqrt(np.mean((b5 - rb5)[y0:y1] ** 2))
        cells.append(f"{k}: err {err:5.2f} detail {d[y0:y1].std() / rd[y0:y1].std():4.2f} "
                     f"mean {a[y0:y1].mean():6.2f} (ref {ref[y0:y1].mean():6.2f})")
    print(f"{name:16s}", "   ".join(cells))


def junction(name, ref):
    regions = masks()
    rb = box(ref, 1)
    rd = rb - box(ref, 6)
    a = frame(name, TURN)
    b = box(a, 1)
    d = b - box(a, 6)
    cells = []
    for k in ("junction", "strip", "near"):
        m = regions[k]
        cells.append(f"{k}: err {np.sqrt(np.mean((b - rb)[m] ** 2)):5.2f} detail {d[m].std() / rd[m].std():4.2f} "
                     f"mean {a[m].mean():6.2f} (ref {ref[m].mean():6.2f})")
    print(f"{name:12s}", "   ".join(cells))


def highlights(names, ref):
    ref = box(ref, 1)
    floor = np.zeros_like(ref, dtype=bool)
    floor[900:] = True
    mask = floor & (ref >= np.percentile(ref[floor], 98))
    print(f"highlight mask: {mask.sum()} px, reference mean {ref[mask].mean():.1f}")
    for name in names:
        d = (box(frame(name, TURN), 1) - ref)[mask]
        print(f"{name:10s} highlights: signed {d.mean():+6.2f} rms {np.sqrt(np.mean(d * d)):5.2f}")


def metal(name, ref):
    regions = {"cube": (slice(660, 1240), slice(2000, 2540)), "sphere": (slice(580, 1150), slice(20, 520)),
               "suzanne": (slice(820, 1220), slice(1000, 1560)), "floor": (slice(1300, 1440), slice(600, 1900))}
    rb = box(ref, 2)
    cells = []
    for k, (ys, xs) in regions.items():
        flicker, grain = [], []
        for t in range(TURN - 4, TURN):
            a, b = frame(name, t), frame(name, t + PERIOD)
            flicker.append(np.mean(np.abs((a - b)[ys, xs] / 255) > 0.04) * 1e4)
            grain.append(np.sqrt(np.mean((a - box(a, 2))[ys, xs] ** 2)))
        a = frame(name, TURN)
        err = np.sqrt(np.mean((box(a, 2) - rb)[ys, xs] ** 2))
        cells.append(f"{k}: flick {np.mean(flicker):6.1f} grain {np.mean(grain):4.2f} err {err:5.2f} "
                     f"mean {a[ys, xs].mean():5.1f}/{ref[ys, xs].mean():5.1f}")
    print(f"{name:10s}", "  ".join(cells))


def main():
    command, names = sys.argv[1], sys.argv[2:]
    if command == "path":
        write_path()
    elif command == "reference":
        reference()
    elif command == "render":
        render(names[0], names[1:])
    elif command == "report":
        for name in names:
            report(name)
    else:
        ref = luminance(OUT / f"ref_{CAMERA}.png")
        if command == "highlights":
            highlights(names, ref)
        for name in names if command != "highlights" else []:
            {"detail": detail, "junction": junction, "metal": metal}[command](name, ref)


if __name__ == "__main__":
    main()
