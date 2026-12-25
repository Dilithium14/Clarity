"""Suzanne's highlights in the Backrooms' metal room through a short strafe (decisions 0218 and 0223): their light
against a 1024-sample reference, settled and right after stopping, and their flicker, moving and still.

The camera starts at -14.96,0.75,7.92 (yaw 314.7, pitch -16.2), strafes for frames 120 to 179 and stands still to
frame 299; the reference is rendered at the end pose. 1440p, the clamp tone mapper at a fixed EV (no auto-exposure),
--time 1. The highlight mask is the reference's bright pixels over the room's region of the frame.

Level: each variant's mean linear luminance over the mask, over the reference's, at frames 175 (moving) to 299.
Flicker: |f[t] - (f[t-1] + f[t+1]) / 2| in display levels over frames 175 to 179 (moving; linear motion cancels to
first order), and the standard deviation over frames 200 to 299 (still).

Usage: suzanne_highlights.py [--ev 8.2] name "flags" [name "flags" ...]
Frames go to out/hl/v<ev>/<name>/ and are reused when present: delete a variant's folder after a code change."""
import argparse
import shlex
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
START = (-14.96, 0.75, 7.92)
STEP = (0.0031, 0.0, 0.00324)
ANGLES = "314.7,-16.2"
REGION = (slice(200, 1400), slice(1080, 2500))


def linear_luminance(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return a @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def display(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def box_blur(x, r):
    c = np.cumsum(np.cumsum(np.pad(x, ((r + 1, r), (r + 1, r)), mode="edge"), 0), 1)
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ev", default="8.2")
    # REMAINDER: a variant's flags start with dashes, which argparse would otherwise read as its own options.
    parser.add_argument("pairs", nargs=argparse.REMAINDER, help="name \"flags\" pairs")
    args = parser.parse_args()
    if not args.pairs or len(args.pairs) % 2:
        parser.error("variants come as name \"flags\" pairs")
    ev = float(args.ev)
    base = ["--headless", "--scene", "backrooms", "--size", "2560x1440", "--time", "1", "--ev100", args.ev,
            "--tone-mapper", "clamp"]
    out = ROOT / f"out/hl/v{args.ev}"
    out.mkdir(parents=True, exist_ok=True)

    end = [START[i] + STEP[i] * 60 for i in range(3)]
    ref = out / "ref.png"
    if not ref.exists():
        camera = f"{end[0]},{end[1]},{end[2]},{ANGLES}"
        subprocess.run([str(EXE), *base, "--reference", "--camera", camera, "--frames", "1024", "--screenshot",
                        str(ref)], check=True, cwd=ROOT, capture_output=True)
    r = linear_luminance(ref)
    region = np.zeros_like(r, bool)
    region[REGION] = True
    scale = 2 ** (8.2 - ev)  # thresholds were set at EV 8.2
    level_mask = region & (box_blur(r, 3) > 0.15 * scale)
    flicker_mask = region & (box_blur(r, 8) > 0.1 * 2 ** (8.2 - 10.7) * scale)
    print(f"highlight pixels {level_mask.sum()}, reference mean {float(r[level_mask].mean()):.4f}")

    for name, flags in zip(args.pairs[0::2], args.pairs[1::2]):
        d = out / name
        d.mkdir(exist_ok=True)
        if not (d / "s_0299.png").exists():
            camera = f"{START[0]},{START[1]},{START[2]},{ANGLES}"
            motion = f"{STEP[0]},{STEP[1]},{STEP[2]},0"
            subprocess.run([str(EXE), *base, "--realtime", "--camera", camera, "--camera-motion", motion,
                            "--camera-motion-start", "120", "--camera-motion-frames", "60", "--frames", "300",
                            "--screenshot", str(d / "s.png"), "--screenshot-frames", "125", *shlex.split(flags)],
                           check=True, cwd=ROOT, capture_output=True)
        reference = float(r[level_mask].mean())
        levels = {k: float(linear_luminance(d / f"s_{k:04d}.png")[level_mask].mean()) / reference
                  for k in (175, 180, 190, 210, 240, 299)}
        frames = [display(d / f"s_{k:04d}.png") for k in range(175, 180)]
        moving = np.concatenate([np.abs(frames[k] - (frames[k - 1] + frames[k + 1]) / 2)[flicker_mask]
                                 for k in range(1, 4)])
        still = np.stack([display(d / f"s_{k:04d}.png") for k in range(200, 300, 4)]).std(0)[flicker_mask]
        print(f"{name:22s} level " + "  ".join(f"{k - 180:+d}: {x:.3f}" for k, x in levels.items()))
        print(f"{'':22s} flicker moving mean {moving.mean():.2f} p99 {np.quantile(moving, 0.99):.1f}, "
              f"still mean {still.mean():.2f} p99 {np.quantile(still, 0.99):.1f}")


if __name__ == "__main__":
    main()
