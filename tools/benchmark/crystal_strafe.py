"""The lead crystal ball's flicker in a short strafe (decision 0224's measurement): which history owns what's left.

The camera starts at the crystal landmark, strafes 0.4 cm a frame to its right from frame 60 to 120, 1440p,
--time 1, EV 6.4 on the default tone mapper. Flicker: |f[t] - (f[t-1] + f[t+1]) / 2| in display levels (linear motion
cancels to first order) over frames 84 to 95, in a disc inside the ball where it stands by then.

The variant named "settled" instead renders each pose of frames 83 to 96 still for 120 frames: the strafe's own
motion with no history in motion, the floor the metric reads from what moves through the ball (its refraction moves
the image there non-linearly, which the second difference doesn't cancel).

Usage: crystal_strafe.py [--spp 1] name "flags" [name "flags" ...]
Frames go to out/crystal/spp<n>/<name>/ and are reused when present: delete a variant's folder after a code change, and
the whole folder when done (about 70 MB a variant)."""
import argparse
import shlex
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
CAMERA = "-6.8473,1.6168,35.0238,-11.351,-7.432"
STRAFE = "0.00392,0,0.000787,0"  # 0.4 cm a frame along the camera's right axis at yaw -11.351
CENTER = (1690, 550)  # the ball's center around frame 90, in pixels
RADIUS = 200  # inside the ball's 240-pixel radius, with room for its drift over frames 84 to 95
FIRST, LAST = 84, 95
MOTION_START = 60
SETTLED = 120  # frames a settled pose renders


def display(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spp", default="1")
    # REMAINDER: a variant's flags start with dashes, which argparse would otherwise read as its own options.
    parser.add_argument("pairs", nargs=argparse.REMAINDER, help='name "flags" pairs')
    args = parser.parse_args()
    if not args.pairs or len(args.pairs) % 2:
        parser.error('variants come as name "flags" pairs')
    out = ROOT / f"out/crystal/spp{args.spp}"
    out.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:1440, 0:2560]
    mask = (xx - CENTER[0]) ** 2 + (yy - CENTER[1]) ** 2 < RADIUS**2
    frames = LAST + 2
    for name, flags in zip(args.pairs[0::2], args.pairs[1::2]):
        d = out / name
        d.mkdir(exist_ok=True)
        if name == "settled":
            start = [float(v) for v in CAMERA.split(",")]
            step = [float(v) for v in STRAFE.split(",")]
            for k in range(FIRST - 1, LAST + 2):
                if (d / f"s_{k:04d}.png").exists():
                    continue
                moves = k - MOTION_START
                pose = ",".join(f"{start[i] + moves * step[i] if i < 3 else start[i]:.6f}" for i in range(5))
                subprocess.run([str(EXE), "--headless", "--realtime", "--scene", "backrooms", "--size", "2560x1440",
                                "--time", "1", "--ev100", "6.4", "--camera", pose, "--frames", str(SETTLED),
                                "--screenshot", str(d / f"s_{k:04d}.png"), *shlex.split(flags)], check=True, cwd=ROOT,
                               capture_output=True)
        elif not (d / f"s_{LAST + 1:04d}.png").exists():
            subprocess.run([str(EXE), "--headless", "--realtime", "--scene", "backrooms", "--size", "2560x1440",
                            "--time", "1", "--ev100", "6.4", "--realtime-spp", args.spp, "--camera", CAMERA,
                            "--camera-motion", STRAFE, "--camera-motion-start", str(MOTION_START), "--camera-motion-frames", "60",
                            "--frames", str(frames), "--screenshot", str(d / "s.png"), "--screenshot-frames",
                            str(LAST - FIRST + 3), *shlex.split(flags)], check=True, cwd=ROOT, capture_output=True)
        images = {k: display(d / f"s_{k:04d}.png") for k in range(FIRST - 1, LAST + 2)}
        flicker = np.concatenate([np.abs(images[k] - (images[k - 1] + images[k + 1]) / 2)[mask]
                                  for k in range(FIRST, LAST + 1)])
        mean_level = float(np.mean([images[k][mask].mean() for k in range(FIRST, LAST + 1)]))
        print(f"{name:24s} flicker mean {flicker.mean():.2f}  p99 {np.quantile(flicker, 0.99):.1f}  "
              f"p99.9 {np.quantile(flicker, 0.999):.1f}   ball level {mean_level:.1f}")


if __name__ == "__main__":
    main()
