#!/usr/bin/env python3
"""Whether a shader change keeps the image (M9; decisions 0110 and 0111): the shaders at HEAD against the working tree,
three seeds each on both benchmark routes at a fixed exposure, captured from the app's own frames.

  python tools/benchmark/ab_images.py [--frames 150]

It prints, per route:
- each kernel's mean level per seed, and their signed difference: a bias shows here;
- residual detail (the mean distance from a 2-pixel blur): more noise shows here;
- the mean difference between two seeds of one kernel (a re-seed), between kernels at other seeds, and between kernels
  at the same seed.
An exact change (only the order or the form of the reads changes) shows the same-seed difference within the run-to-run
floor, which repeated runs of one kernel measured at 0.35 to 0.42 levels at Sponza and 0.06 to 0.08 in the Backrooms
(runs aren't bit-repeatable). A change that moves random decisions (an approximate target, say) reads above the floor
but well below a re-seed; then the means and the noise must agree, and the convergence tests decide bias.

Only shader files differ between the two kernels; the HEAD side is written over the working copy and restored from its
bytes, so commit or keep the change in the tree, not elsewhere. Run on an idle GPU, and not during check.ps1."""
import argparse
import itertools
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
OUT = ROOT / "out/benchmark/ab"
SEEDS = (0, 1, 2)
SCENES = {
    "sponza": ["--ev100", "4", "--scene", "sponza", "--scene", "sponza_lights", "--replay-path", "out/benchmark/sponza.txt"],
    "backrooms": ["--ev100", "7.5", "--time", "1", "--scene", "backrooms", "--replay-path", "out/benchmark/backrooms.txt"],
}


def detail(image):
    blurred = np.asarray(Image.fromarray(image.astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)), dtype=np.float64)
    return float(np.abs(image - blurred).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--frames", type=int, default=150)
    args = parser.parse_args()
    files = subprocess.run(["git", "diff", "--name-only", "HEAD", "--", "shaders"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.split()
    if not files:
        print("no shader differs from HEAD: nothing to compare")
        return
    new = {f: (ROOT / f).read_bytes() for f in files}
    old = {f: subprocess.run(["git", "show", f"HEAD:{f}"], cwd=ROOT, capture_output=True, check=True).stdout for f in files}
    OUT.mkdir(parents=True, exist_ok=True)
    images = {}
    try:
        for kernel, contents in (("old", old), ("new", new)):
            for f, data in contents.items():
                (ROOT / f).write_bytes(data)
            for name, scene in SCENES.items():
                for seed in SEEDS:
                    png = OUT / f"{kernel}_{name}_{seed}_{args.frames}.png"
                    done = subprocess.run([str(EXE), "--no-validation", "--headless", "--realtime", "--sync", "precise",
                                           "--size", "2560x1440", "--frames", str(args.frames), "--seed", str(seed),
                                           "--screenshot", str(png)] + scene, cwd=ROOT, capture_output=True, text=True,
                                          stdin=subprocess.DEVNULL)
                    if done.returncode != 0:
                        print(f"{kernel} {name} seed {seed}: run failed\n{(done.stdout + done.stderr)[-900:]}")
                        continue
                    images[kernel, name, seed] = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64)
    finally:
        for f, data in new.items():
            (ROOT / f).write_bytes(data)
    for name in SCENES:
        if not all((k, name, s) in images for k in ("old", "new") for s in SEEDS):
            print(f"--- {name}: incomplete")
            continue
        print(f"--- {name}, frame {args.frames}")
        for kernel in ("old", "new"):
            got = [images[kernel, name, s] for s in SEEDS]
            print(f"  {kernel}: mean level {[round(float(i.mean()), 3) for i in got]}, "
                  f"residual detail {[round(detail(i), 3) for i in got]}")
        reseed = np.mean([np.abs(images[k, name, a] - images[k, name, b]).mean()
                          for k in ("old", "new") for a, b in itertools.combinations(SEEDS, 2)])
        across = np.mean([np.abs(images["old", name, a] - images["new", name, b]).mean()
                          for a in SEEDS for b in SEEDS if a != b])
        same = np.mean([np.abs(images["old", name, s] - images["new", name, s]).mean() for s in SEEDS])
        signed = np.mean([images["new", name, s].mean() - images["old", name, s].mean() for s in SEEDS])
        print(f"  mean difference: re-seed {reseed:.3f}; old against new, other seed {across:.3f}, same seed {same:.3f}")
        print(f"  signed mean, new - old: {signed:+.4f}")


if __name__ == "__main__":
    main()
