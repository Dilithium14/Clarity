#!/usr/bin/env python3
"""ab_timing's runner alternating an app flag instead of shader patches: the denoiser's passes' median times beside
untouched control passes, the tree's default against the flags, round after round.

  python tools/benchmark/flag_ab.py <sponza|backrooms> <rounds> <flag>...
"""
import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ab_timing", ROOT / "tools/benchmark/ab_timing.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)

scene, rounds, flags = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
args = argparse.Namespace(scene=scene, frames=170, first=90)
watch = ["temporal accumulation", "spatial filter prepare", "history fix", "spatial filter"]
control = ("primary rays", "final resolve", "post", "restir candidates")
base = list(ab.SCENES[scene])
ab.OUT.mkdir(parents=True, exist_ok=True)
for r in range(rounds):
    ab.SCENES[scene] = base
    ab.run(f"default ({r + 1})", [], args, watch, control)
    ab.SCENES[scene] = base + flags
    ab.run(f"{' '.join(flags)} ({r + 1})", [], args, watch, control)
