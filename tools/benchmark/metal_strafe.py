"""Transient specks in the metal room's reflections in a strafe past Suzanne, the sphere and the cube.

The camera holds 60 frames at --camera "-16.4,1.4,7.3,-90,-15", strafes 0.6 m to its right over frames 60 to 120, then
holds again to frame 150; 1440p, --time 0, EV 6.15 on the default tone mapper. A speck: a pixel whose display luminance
is 60 levels over its 5 x 5 median and 40 over both neighboring frames' at that pixel; every third frame counted, as
the 2026-12-10 split counted them. Reported moving (frames 61 to 119) and after the stop (122 to 149).
Dark dots: pixels 60 levels under their 5 x 5 median and under 30 levels, over the same moving frames (a curved
mirror's reflection aliased at one sample a pixel shows as these in creases).
A small highlight moving farther than its width a frame meets the speck test even when rendered exactly: each pose of
the strafe rendered still and settled read about 2,100 specks a frame on 2026-12-16 against 1,300 moving, so compare
variants with each other, not with zero.

Usage: metal_strafe.py [--keep] name "flags" [name "flags" ...]
Frames go to out/metal/<name>/ (about 500 MB a variant) and are deleted after scoring unless --keep."""
import argparse
import shlex
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
CAMERA = "-16.4,1.4,7.3,-90,-15"
STRAFE = "0,0,0.01,0"  # 1 cm a frame along the camera's right axis at yaw -90
START, MOVES, FRAMES = 60, 60, 151
FIRST_SAVED = 59


def luminance(path):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    return rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def specks(frames, k):
    median = np.asarray(Image.fromarray(np.clip(frames[k], 0, 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5)),
                        dtype=np.float32)
    spike = (frames[k] - median > 60) & (frames[k] - frames[k - 1] > 40) & (frames[k] - frames[k + 1] > 40)
    return int(spike.sum())


def dark_dots(frame):
    median = np.asarray(Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5)),
                        dtype=np.float32)
    return int(((median - frame > 60) & (frame < 30)).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("pairs", nargs=argparse.REMAINDER, help='name "flags" pairs')
    args = parser.parse_args()
    if not args.pairs or len(args.pairs) % 2:
        parser.error('variants come as name "flags" pairs')
    for name, flags in zip(args.pairs[0::2], args.pairs[1::2]):
        d = ROOT / "out/metal" / name
        d.mkdir(parents=True, exist_ok=True)
        if not (d / f"s_{FRAMES - 1:04d}.png").exists():
            subprocess.run([str(EXE), "--headless", "--realtime", "--scene", "backrooms", "--size", "2560x1440",
                            "--time", "0", "--ev100", "6.15", "--camera", CAMERA, "--camera-motion", STRAFE,
                            "--camera-motion-start", str(START), "--camera-motion-frames", str(MOVES), "--frames",
                            str(FRAMES), "--screenshot", str(d / "s.png"), "--screenshot-frames",
                            str(FRAMES - FIRST_SAVED), *shlex.split(flags)], check=True, cwd=ROOT, capture_output=True)
        frames = {k: luminance(d / f"s_{k:04d}.png") for k in range(FIRST_SAVED, FRAMES)}
        moving = sum(specks(frames, k) for k in range(START + 1, START + MOVES, 3))
        after = sum(specks(frames, k) for k in range(START + MOVES + 2, FRAMES - 1, 3))
        dots = sum(dark_dots(frames[k]) for k in range(START + 1, START + MOVES, 3))
        print(f"{name:28s} specks moving {moving:7d}   after the stop {after:6d}   dark dots moving {dots:7d}",
              flush=True)
        if not args.keep:
            shutil.rmtree(d)


if __name__ == "__main__":
    main()
