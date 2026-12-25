"""Colored speckles at one Backrooms camera: renders `seeds` seeds at 1440p, fixed EV, frame `frames`, into `out`, then
reports the seed-to-seed luminance noise and chroma noise (std over seeds of R - G and B - G, display levels), over the
frame, and the share of pixels whose chroma deviates from the seeds' mean by more than 24 levels in any seed (speckles).
Usage: speckle_ab.py out camera frames seeds [extra flags...]"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[2]
import os
exe = Path(os.environ.get("VCPT_EXE", str(root / "out/build/windows-msvc-release/src/app/VulkanClarity.exe")))
out = Path(sys.argv[1])
camera = sys.argv[2]
frames = sys.argv[3]
seeds = int(sys.argv[4])
flags = sys.argv[5:]
out.mkdir(parents=True, exist_ok=True)
images = []
for seed in range(seeds):
    path = out / f"seed-{seed}.png"
    path.unlink(missing_ok=True)  # a run that writes none must not score an older one
    subprocess.run([str(exe), "--headless", "--scene", "backrooms", *([] if camera == "default" else ["--camera", camera]), "--size", "2560x1440",
                    "--realtime", "--frames", frames, "--time", "0", "--ev100", "6.6", "--seed", str(seed),
                    "--screenshot", str(path), *flags], cwd=exe.parents[5], check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    if not path.exists():
        sys.exit(f"no screenshot at {path}")
    images.append(np.asarray(Image.open(path).convert("RGB"), dtype=np.float64))
stack = np.stack(images)
luma = stack @ np.array([0.2126, 0.7152, 0.0722])
chroma = np.stack([stack[..., 0] - stack[..., 1], stack[..., 2] - stack[..., 1]], axis=-1)
lstd = luma.std(axis=0)
cstd = np.sqrt((chroma.std(axis=0) ** 2).sum(axis=-1))
speck = (np.abs(chroma - chroma.mean(axis=0)).max(axis=-1) > 24).any(axis=0)
blob = ((luma - np.median(luma, axis=0)) > 20).mean()
print(f"luminance noise {lstd.mean():.3f}, chroma noise {cstd.mean():.3f}, speckle pixels {100 * speck.mean():.3f}%, "
      f"bright outliers {100 * blob:.3f}%")
heat = np.clip(cstd * 8, 0, 255).astype(np.uint8)
Image.fromarray(heat).save(out / "chroma-heat.png")
