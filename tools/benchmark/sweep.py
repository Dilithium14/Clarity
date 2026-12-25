#!/usr/bin/env python3
"""The tuning sweep (M9 phase B): for each setting's value, its frame time beside its error against the reference
path tracer, to pick the trades with the least error per millisecond.

  python tools/benchmark/sweep.py variants.py [--seeds 0 1] [--spp 1024] [--only backrooms]

variants.py defines VARIANTS = [("name", ["--flag", "value", ...]), ...]; the first should be ("defaults", []).

For each variant and each scene (the two benchmark routes):
- **Time:** frames 90 to 169 of the route at 2560x1440 in the release build (precise sync), the median of each frame's
  summed passes, as tools/benchmark/ab_timing.py measures.
- **Error**, at three poses on the route (frames 600, 1800, 3000), each at the exposure the route recorded there:
  - *moving:* the camera holds 120 frames at a point 60 frames up the route, then moves along the route's mean
    velocity over those 60 frames, ending exactly at the pose; the last frame is scored;
  - *still:* 60 frames held at the pose (before still-scene accumulation starts at 96);
  - against the reference path tracer at the same pose and exposure (cached in out/benchmark/sweep/refs).
  Scores, as displayed (linear MSE hid black pixels before): the displayed MSE in sRGB [0, 1], times 10^4; the share
  of pixels the reference shows lit (display luminance > 0.05) that read black (< 0.01); and the mean's ratio in
  linear light. The reference is grainy (1024 spp in the dim Backrooms), and its grain adds the same constant to
  every variant's MSE (it's independent of the frame scored), so compare variants by their MSE's difference from
  the defaults'; the absolute level means little.
- **Noise**, without a reference: that grain also swamps the noise a setting adds (Backrooms' reference grain is
  about 62 MSE units, a setting's added noise about 0.05; phase B's settings looked free, yet showed twice the noise).
  So each pose renders with two or more seeds, and half the displayed MSE between seeds' frames (x 10^4, averaged over
  pairs and poses) is the frame's noise variance.

Results go to out/benchmark/sweep/<variants file stem>.csv, one row per variant, scene and state, appended as they
finish, so a stopped run keeps what it measured. Run on an idle GPU, not during check.ps1.
"""
import argparse
import csv
import importlib.util
import math
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
OUT = ROOT / "out/benchmark/sweep"
SIZE = "2560x1440"
SCENES = {
    "sponza": {"args": ["--scene", "sponza", "--scene", "sponza_lights"], "route": "out/benchmark/sponza.txt"},
    "backrooms": {"args": ["--time", "1", "--scene", "backrooms"], "route": "out/benchmark/backrooms.txt"},
}
POSES = (600, 1800, 3000)
APPROACH = 60  # frames of motion before the pose
HOLD = 120     # still frames before the motion starts, so the caches warm
STILL = 60


def read_route(path):
    """Each frame's (position, yaw, pitch, ev100) from a camera path file (renderer::CameraPath's text form)."""
    frames = []
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields or fields[0] != "frame":
            continue
        values = [float(v) for v in fields[1:]]
        ev100 = values[1]
        m = values[4:16]  # viewToWorld, row-major 3 x 4
        position = (m[3], m[7], m[11])
        forward = (-m[2], -m[6], -m[10])  # the view looks down camera space's -z (renderer::cameraArgument)
        yaw = math.degrees(math.atan2(-forward[0], -forward[2])) % 360.0
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, forward[1]))))
        frames.append((position, yaw, pitch, ev100))
    return frames


def camera_arg(position, yaw, pitch):
    return f"{position[0]:.4f},{position[1]:.4f},{position[2]:.4f},{yaw:.3f},{pitch:.3f}"


def views(scene):
    """Per pose: the camera at it, its exposure, and the moving approach (start camera and per-frame motion)."""
    route = read_route(SCENES[scene]["route"])
    result = []
    for frame in POSES:
        position, yaw, pitch, ev100 = route[frame]
        start_position, start_yaw, _, _ = route[frame - APPROACH]
        dyaw = ((yaw - start_yaw + 180.0) % 360.0) - 180.0
        step = [(p - s) / APPROACH for p, s in zip(position, start_position)]
        result.append({
            "frame": frame,
            "ev100": ev100,
            "camera": camera_arg(position, yaw, pitch),
            # The motion ends exactly at the pose: the start is the pose less APPROACH steps.
            "start": camera_arg([p - APPROACH * d for p, d in zip(position, step)], yaw - dyaw, pitch),
            "motion": f"{step[0]:.6f},{step[1]:.6f},{step[2]:.6f},{dyaw / APPROACH:.6f}",
        })
    return result


def app(args, label):
    done = subprocess.run([str(EXE), "--no-validation", "--headless", "--sync", "precise", "--size", SIZE] + args,
                          cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        raise RuntimeError(f"{label} failed:\n{(done.stdout + done.stderr)[-800:]}")


def reference(scene, view, spp):
    path = OUT / "refs" / f"{scene}_{view['frame']}_{spp}spp.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        began = time.time()
        app(["--reference", "--spp", str(spp), "--frames", str(spp), "--ev100", f"{view['ev100']:.4f}", "--camera",
             view["camera"], "--screenshot", str(path)] + SCENES[scene]["args"], f"reference {path.name}")
        print(f"  reference {path.name}: {time.time() - began:.0f} s", flush=True)
    return path


def displayed(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0


def to_linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


LUMA = np.array([0.2126, 0.7152, 0.0722])


def score(image_path, reference_path):
    image, ref = displayed(image_path), displayed(reference_path)
    mse = float(np.mean((image - ref) ** 2)) * 1e4
    ref_luma, image_luma = ref @ LUMA, image @ LUMA
    lit = ref_luma > 0.05
    black = float(np.mean(image_luma[lit] < 0.01)) if lit.any() else 0.0
    ratio = float((to_linear(image) @ LUMA).mean() / max((to_linear(ref) @ LUMA).mean(), 1e-9))
    return mse, black, ratio


def capture(scene, view, state, flags, seed, label):
    path = OUT / "frames" / f"{label}_{scene}_{view['frame']}_{state}_s{seed}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    common = ["--realtime", "--seed", str(seed), "--ev100", f"{view['ev100']:.4f}", "--screenshot", str(path)]
    if state == "moving":
        motion = ["--camera", view["start"], "--camera-motion", view["motion"], "--camera-motion-start", str(HOLD),
                  "--camera-motion-frames", str(APPROACH), "--frames", str(HOLD + APPROACH + 1)]
    else:
        motion = ["--camera", view["camera"], "--frames", str(STILL)]
    app(common + motion + SCENES[scene]["args"] + flags, f"{label} {scene} {view['frame']} {state}")
    return path


def frame_time(scene, flags):
    timings = OUT / "timings.csv"
    app(["--realtime", "--frames", "170", "--timings-csv", str(timings), "--replay-path", SCENES[scene]["route"]]
        + SCENES[scene]["args"] + flags, f"timing {scene}")
    sums = {}
    for row in csv.DictReader(timings.open(encoding="utf-8")):
        frame = int(row["frame"])
        if frame >= 90:
            sums[frame] = sums.get(frame, 0.0) + float(row["gpu_ms"])
    return statistics.median(sums.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("variants")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--spp", type=int, default=1024)
    parser.add_argument("--only", choices=sorted(SCENES))
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("variants", args.variants)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    OUT.mkdir(parents=True, exist_ok=True)
    results = OUT / f"{Path(args.variants).stem}.csv"
    new = not results.exists()
    scenes = [args.only] if args.only else list(SCENES)
    with results.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if new:
            writer.writerow(["variant", "scene", "state", "frame_ms", "mse_e4", "black_share", "mean_ratio",
                             "noise_e4"])
        for label, flags in module.VARIANTS:
            for scene in scenes:
                ms = frame_time(scene, flags)
                for state in ("moving", "still"):
                    scores, noise = [], []
                    for view in views(scene):
                        ref = reference(scene, view, args.spp)
                        frames = [capture(scene, view, state, flags, seed, label) for seed in args.seeds]
                        scores += [score(frame, ref) for frame in frames]
                        images = [displayed(frame) for frame in frames]
                        noise += [float(np.mean((a - b) ** 2)) / 2 * 1e4
                                  for i, a in enumerate(images) for b in images[i + 1:]]
                    mse, black, ratio = (statistics.mean(s[i] for s in scores) for i in range(3))
                    spread = statistics.mean(noise) if noise else float("nan")
                    writer.writerow([label, scene, state, f"{ms:.2f}", f"{mse:.3f}", f"{black:.5f}", f"{ratio:.4f}",
                                     f"{spread:.4f}"])
                    file.flush()
                    print(f"{label:28s} {scene:9s} {state:6s} {ms:6.2f} ms  mse {mse:7.3f}  black {black:.4f}  "
                          f"mean {ratio:.3f}  noise {spread:.3f}", flush=True)


if __name__ == "__main__":
    main()
