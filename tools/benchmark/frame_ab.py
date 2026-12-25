#!/usr/bin/env python3
"""Whole-frame A/B of app flags on a benchmark route: each frame's summed pass times, the median over frames 90 to 169,
the default and the flags alternating round after round. Where ab_timing and flag_ab watch passes, this catches a cost
or a saving that moves between passes.

  python tools/benchmark/frame_ab.py <sponza|backrooms> <rounds> <flag>...
"""
import csv
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
SCENES = {"sponza": ["--scene", "sponza", "--scene", "sponza_lights", "--replay-path", "out/benchmark/sponza.txt"],
          "backrooms": ["--time", "1", "--scene", "backrooms", "--replay-path", "out/benchmark/backrooms.txt"]}


def run(scene, extra, out):
    subprocess.run([str(EXE), "--no-validation", "--headless", "--realtime", "--size", "2560x1440", "--frames", "170",
                    "--timings-csv", str(out)] + SCENES[scene] + extra, cwd=ROOT, capture_output=True, check=True,
                   stdin=subprocess.DEVNULL)
    per_frame = defaultdict(float)
    with open(out) as f:
        for row in csv.DictReader(f):
            if 90 <= int(row["frame"]) < 170:
                per_frame[int(row["frame"])] += float(row["gpu_ms"])
    return statistics.median(per_frame.values())


def main():
    scene, rounds, flags = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    out = ROOT / "out/benchmark/ab/frame_ab.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    for r in range(rounds):
        a, b = run(scene, [], out), run(scene, flags, out)
        print(f"round {r + 1}: default {a:.2f} ms, {' '.join(flags)} {b:.2f} ms, difference {b - a:+.2f}")


if __name__ == "__main__":
    main()
