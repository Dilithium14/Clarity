"""The Lead Crystal sign's letters at a still camera with both still accumulations off: each frame then shows the
in-motion history's noise (what a camera rotation sees), without warping frames (sign_pitch.py's resampling error at
the letters' bevels hid the flashes). Per-pixel standard deviation over FRAMES frames, in display levels, over the
letters (bright pixels of the variants' mean in BOX), and the share of pixels whose frame-to-frame change passes 8
levels, and the same over the bevels (strong edges in the first variant's mean).

Usage: sign_still.py name "flags" [name "flags" ...]
Frames go to out/sign/still/<name>_<key>/, keyed by the flags, the build, the shaders and the cooked scene (run_key.py),
and are reused only for the same inputs."""
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from run_key import run_key

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
CAMERA = "-5.82,1.59,32.88,357.0,-6.6"
BOX = (200, 0, 1540, 280)  # the sign's letters left of the crystal ball at this camera
FRAMES = 16
EV = "7.15"  # a stop above the 6.15 of the glass room's walks, so the letters' faces stay unclipped


def main():
    pairs = sys.argv[1:]
    if not pairs or len(pairs) % 2:
        sys.exit('variants come as name "flags" pairs')
    stacks = {}
    for name, flags in zip(pairs[0::2], pairs[1::2]):
        d = ROOT / "out/sign/still" / f"{name}_{run_key(ROOT, EXE, 'backrooms', flags, CAMERA, EV, str(FRAMES))}"
        d.mkdir(parents=True, exist_ok=True)
        total = 60 + FRAMES
        if not (d / f"s_{total - 1:04d}.png").exists():
            subprocess.run([str(EXE), "--headless", "--realtime", "--scene", "backrooms", "--size", "2560x1440",
                            "--time", "1", "--ev100", EV, "--camera", CAMERA, "--frames", str(total),
                            "--no-still-accumulation", "--no-resolve-still-accumulation", "--screenshot",
                            str(d / "s.png"), "--screenshot-frames", str(FRAMES), *shlex.split(flags)],
                           check=True, cwd=ROOT, capture_output=True)
        x0, y0, x1, y1 = BOX
        stacks[name] = np.stack([np.asarray(Image.open(d / f"s_{k:04d}.png").convert("L"), np.float32)[y0:y1, x0:x1]
                                 for k in range(total - FRAMES, total)])
    first = next(iter(stacks.values()))
    letters = first.mean(0) > 90
    # The bevels: letter pixels with a strong edge in the first variant's mean (the troffers' curved highlights).
    gy, gx = np.gradient(first.mean(0))
    bevels = (np.hypot(gx, gy) > 8) & (first.mean(0) > 60)
    for name, stack in stacks.items():
        std = stack.std(0)[letters]
        step = np.abs(np.diff(stack, axis=0))[:, letters]
        print(f"{name:12s} std mean {std.mean():.2f} p99 {np.quantile(std, 0.99):.1f} p99.9 {np.quantile(std, 0.999):.1f}"
              f"  changes over 8 levels {100 * (step > 8).mean():.2f}%  level {stack.mean(0)[letters].mean():.1f}"
              f"  | bevels std mean {stack.std(0)[bevels].mean():.2f} p99 {np.quantile(stack.std(0)[bevels], 0.99):.1f}")


if __name__ == "__main__":
    main()
