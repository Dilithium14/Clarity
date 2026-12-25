"""The brilliant-cut diamond's noise and light by owner (scene brilliant_diamond), still and in a strafe.

Renders each variant at `--size` with a fixed exposure and the clamp tone mapper, several seeds, the displayed frame of a
still camera and of a strafe past the diamond, and one reference image per pose (the same tone mapper). For the diamond
and for the caustic on the floor before it, it reports in display levels (0 to 255):
  noise    the spread over seeds of each pixel, averaged (a feature is the same in every seed, noise isn't)
  worst    the spread's 99th percentile
  flicker  |f[t] - (f[t-1] + f[t+1]) / 2| over the last three frames, averaged (linear motion cancels)
  light    the region's mean over the reference's, in linear light
  error    the RMS difference of the seeds' mean from the reference (bias and lost detail)

Usage: diamond.py [--seeds 4] [--poses still,moving] name "flags" [name "flags" ...]
Frames go to out/diamond/ and are scored from there; delete it when done (a variant is about 10 MB). A reference is kept
for the same build, shaders, cooked scene, camera, and settings (run_key.py)."""
import argparse
import shlex
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from run_key import run_key

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
OUT = ROOT / "out/diamond"
# Nearer than the scene's own camera: the diamond 37% of the image's width, its caustic below it.
CAMERA = (0.278, 0.273, -0.32, 180.0, -12.0)
STEP = 0.001  # meters a frame along x
STILL_FRAMES = 200
MOVE_START, MOVE_FRAMES = 60, 60


def linear(levels):
    s = levels / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def camera(pose):
    x = CAMERA[0] + (STEP * MOVE_FRAMES if pose == "moving" else 0.0)
    return ",".join(f"{v:.6f}" for v in (x, *CAMERA[1:]))


def run(flags, args):
    subprocess.run([str(EXE), "--headless", "--scene", "brilliant_diamond", "--size", args.size, "--time", "0",
                    "--ev100", args.ev100, "--tone-mapper", "clamp", *flags], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def reference(pose, args):
    key = run_key(ROOT, EXE, "brilliant_diamond", pose, args.size, str(args.ev100), str(args.spp), camera(pose))
    path = OUT / f"reference-{pose}-{key}.png"
    if not path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        # Each frame adds samples; the accumulation stops at --spp.
        run(["--reference", "--spp", str(args.spp), "--frames", str(args.spp), "--camera", camera(pose),
             "--screenshot", str(path)], args)
    return load(path)


def frames(name, flags, pose, seed, args):
    base = OUT / name / f"{pose}-{seed}.png"
    base.parent.mkdir(parents=True, exist_ok=True)
    for old in base.parent.glob(f"{pose}-{seed}*.png"):
        old.unlink()  # a run that writes none must not score an older one
    motion = ["--camera", camera("still"), "--frames", str(STILL_FRAMES)]
    if pose == "moving":
        motion = ["--camera", camera("still"), "--camera-motion", f"{STEP},0,0,0", "--camera-motion-start",
                  str(MOVE_START), "--frames", str(MOVE_START + MOVE_FRAMES + 1)]
    run(["--realtime", "--seed", str(seed), *motion, "--screenshot", str(base), "--screenshot-frames", "3", *flags],
        args)
    written = sorted(base.parent.glob(f"{pose}-{seed}*.png"))
    if len(written) != 3:
        raise SystemExit(f"{name}: expected 3 frames, found {len(written)}")
    return [load(path) for path in written]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--poses", default="still,moving")
    parser.add_argument("--size", default="1280x720")
    parser.add_argument("--ev100", default="4")
    parser.add_argument("--spp", type=int, default=8192)
    parser.add_argument("pairs", nargs=argparse.REMAINDER, help='name "flags" pairs')
    args = parser.parse_args()
    if len(args.pairs) % 2:
        parser.error('variants come as name "flags" pairs')
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{'variant':24} {'pose':7} {'region':8} {'noise':>6} {'worst':>6} {'flicker':>7} {'light':>6} {'error':>6}")
    for pose in args.poses.split(","):
        truth = reference(pose, args)
        masks = regions(pose, truth.shape)
        for name, flags in zip(args.pairs[0::2], args.pairs[1::2]):
            stacks = np.stack([np.stack(frames(name, shlex.split(flags), pose, seed, args))
                               for seed in range(args.seeds)])  # seeds, frames, height, width, channels
            last = stacks[:, -1]
            spread = last.std(axis=0, ddof=1).mean(axis=-1)
            flicker = np.abs(stacks[:, 1] - 0.5 * (stacks[:, 0] + stacks[:, 2])).mean(axis=(0, -1))
            mean = last.mean(axis=0)
            for region, mask in masks.items():
                light = linear(last).mean(axis=0)[mask].mean() / linear(truth)[mask].mean()
                error = np.sqrt(((mean - truth)[mask] ** 2).mean())
                print(f"{name:24} {pose:7} {region:8} {spread[mask].mean():6.2f} "
                      f"{np.percentile(spread[mask], 99):6.1f} {flicker[mask].mean():7.2f} {light:6.3f} {error:6.2f}",
                      flush=True)


# The regions in fractions of the image, by pose: an ellipse on the diamond and a box on the caustic.
REGIONS = {"still": ((0.497, 0.523, 0.18, 0.30), (0.37, 0.845, 0.63, 0.96)),
           "moving": ((0.583, 0.523, 0.18, 0.30), (0.45, 0.845, 0.72, 0.96))}


def regions(pose, shape):
    height, width = shape[:2]
    y, x = np.mgrid[0:height, 0:width]
    x, y = (x + 0.5) / width, (y + 0.5) / height
    (cx, cy, rx, ry), (left, top, right, bottom) = REGIONS[pose]
    return {"diamond": ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1.0,
            "caustic": (x > left) & (x < right) & (y > top) & (y < bottom)}


if __name__ == "__main__":
    main()
