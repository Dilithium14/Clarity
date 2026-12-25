"""Carpet sparkle in motion: the Backrooms route replayed to a frame, the last frames saved, outliers counted.

  python sparkle.py <out dir> <name> [app args...]      renders (skips if present)
  python sparkle.py <out dir> --report name1 name2 ...  scores

An outlier: a pixel whose display luminance exceeds its 7x7 median by more than 0.06 (sRGB), in the lower 45% of the
image (the carpet on this route). Reported per frame as outliers per 10^4 pixels.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from PIL import ImageFilter


def median_filter(l, size):
    img = Image.fromarray(np.clip(l * 255.0, 0, 255).astype(np.uint8))
    return np.asarray(img.filter(ImageFilter.MedianFilter(size)), dtype=np.float32) / 255.0

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
FRAMES = (640, 1240, 1840)
SHOTS = 3


def render(out, name, extra):
    out.mkdir(parents=True, exist_ok=True)
    for f in FRAMES:
        png = out / f"{name}_f{f}.png"
        if (out / f"{name}_f{f}_{f - 1:04d}.png").exists():
            continue
        args = [str(EXE), "--no-validation", "--headless", "--realtime", "--size", "2560x1440", "--time", "1",
                "--scene", "backrooms", "--replay-path", "out/benchmark/backrooms.txt", "--frames", str(f),
                "--screenshot", str(png), "--screenshot-frames", str(SHOTS)] + extra
        done = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if done.returncode != 0:
            print(name, f, "failed", (done.stdout + done.stderr)[-1500:])
            sys.exit(1)


def lum(path):
    c = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return c @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def score(out, name):
    rows = []
    for f in FRAMES:
        shots = sorted(out.glob(f"{name}_f{f}_*.png"))
        counts = []
        for s in shots:
            l = lum(s)
            top = int(l.shape[0] * 0.55)
            l = l[top:]
            med = median_filter(l, size=7)
            counts.append(np.mean(l - med > 0.06) * 1e4)
        rows.append((f, np.mean(counts), np.mean(lum(shots[-1])[int(lum(shots[-1]).shape[0] * 0.55):])))
    return rows


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2] == "--report":
        for name in sys.argv[3:]:
            print(f"{name:28s}" + "".join(f"  f{f}: {c:7.2f} /1e4 mean {m:.4f}" for f, c, m in score(out, name)))
    else:
        render(out, sys.argv[2], sys.argv[3:])
