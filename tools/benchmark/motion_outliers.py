"""Bright outliers in motion: for each route and stop frame, `seeds` seeds of the replayed path at 1440p, fixed EV; a pixel
is an outlier where its display luminance exceeds the seeds' median by more than 20 levels. Usage:
motion_outliers.py out seeds route@frame[,route@frame...] [flags...] (@, since a Windows path holds a colon)"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[2]
exe = root / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
out = Path(sys.argv[1])
seeds = int(sys.argv[2])
stops = [s.split("@") for s in sys.argv[3].split(",")]
flags = sys.argv[4:]
out.mkdir(parents=True, exist_ok=True)
total = []
for route, frame in stops:
    images = []
    for seed in range(seeds):
        path = out / f"{Path(route).stem}-{frame}-{seed}.png"
        path.unlink(missing_ok=True)  # a run that writes none must not score an older one
        subprocess.run([str(exe), "--headless", "--scene", "backrooms", "--realtime", "--replay-path", route, "--frames",
                        frame, "--size", "2560x1440", "--ev100", "6.6", "--seed", str(seed), "--screenshot", str(path),
                        *flags], cwd=root, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not path.exists():
            sys.exit(f"no screenshot at {path}")
        images.append(np.asarray(Image.open(path).convert("RGB"), dtype=np.float64))
    luma = np.stack(images) @ np.array([0.2126, 0.7152, 0.0722])
    share = ((luma - np.median(luma, axis=0)) > 20).mean()
    total.append(share)
    print(f"{Path(route).stem}@{frame}: bright outliers {100 * share:.3f}%, noise {luma.std(axis=0).mean():.3f}")
print(f"mean bright outliers {100 * np.mean(total):.3f}%")
