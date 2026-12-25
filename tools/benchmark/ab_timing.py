#!/usr/bin/env python3
"""Back-to-back timing of shader variants (M9; decisions 0109 to 0111): each variant patches shader text, runs a short
stretch of a benchmark route in the release build, and prints its watched passes' median times beside the summed time
of untouched control passes, which show whether the card itself moved between runs. The driver's registers,
instructions and shared memory per pipeline come from --pipeline-stats. Every patched file is restored from its bytes,
so a variant never touches git and uncommitted work survives.

A variant may break the image (an ablation that removes a ray, say): this measures time only. Run on an idle GPU.

  python tools/benchmark/ab_timing.py variants.py [--scene sponza|backrooms] [--frames 170] [--from 90]

variants.py is any Python file that defines:
  WATCH = ["restir spatial", ...]                  # pass names, as the ledger shows them
  VARIANTS = [("name", [(file, old, new), ...])]   # each patch replaces the first `old` in `file`; [] is the tree
and optionally CONTROL, a list of untouched passes (the default suits the ray passes).

Shaders compile at run time, so a variant needs no build, but no other shader edits may run meanwhile, and check.ps1
mustn't run at the same time (it compiles from the same folder)."""
import argparse
import csv
import importlib.util
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
OUT = ROOT / "out/benchmark/ab"
NL = "\n"
SCENES = {
    "sponza": ["--scene", "sponza", "--scene", "sponza_lights", "--replay-path", "out/benchmark/sponza.txt"],
    "backrooms": ["--time", "1", "--scene", "backrooms", "--replay-path", "out/benchmark/backrooms.txt"],
}
DEFAULT_CONTROL = ("primary rays", "denoise input", "final resolve", "post", "spatial filter")


def run(name, patches, args, watch, control):
    saved = {file: (ROOT / file).read_bytes() for file, _, _ in patches}
    texts = {}
    for file, old, new in patches:
        text = texts.get(file) or (ROOT / file).read_bytes().decode("utf-8").replace("\r\n", NL)
        if old not in text:
            print(f"{name}: patch doesn't match in {file}: {old[:70]!r}", flush=True)
            return
        texts[file] = text.replace(old, new, 1)
    try:
        for file, text in texts.items():
            (ROOT / file).write_text(text, encoding="utf-8", newline=NL)
        timings, stats = OUT / "timings.csv", OUT / "stats.txt"
        done = subprocess.run([str(EXE), "--no-validation", "--headless", "--realtime", "--sync", "precise", "--size",
                               "2560x1440", "--frames", str(args.frames), "--timings-csv", str(timings), "--pipeline-stats",
                               str(stats)] + SCENES[args.scene], cwd=ROOT, capture_output=True, text=True,
                              stdin=subprocess.DEVNULL)
        if done.returncode != 0:
            print(f"{name}: run failed\n{(done.stdout + done.stderr)[-900:]}", flush=True)
            return
        sums = {}
        for row in csv.DictReader(timings.open(encoding="utf-8")):
            frame = int(row["frame"])
            if frame >= args.first:
                frames = sums.setdefault(row["pass"], {})
                frames[frame] = frames.get(frame, 0.0) + float(row["gpu_ms"])
        median = {name: statistics.median(frames.values()) for name, frames in sums.items()}
        facts = {}
        for line in stats.read_text(encoding="utf-8", errors="replace").splitlines():
            fields = line.split("\t")
            if len(fields) == 4:
                facts.setdefault(fields[0], {})[fields[2]] = fields[3]
        cells = []
        for pipeline in watch:
            fact = facts.get(pipeline, {})
            cells.append(f"{pipeline} {median.get(pipeline, 0.0):6.2f} ms ({fact.get('Register Count', '?')}r "
                         f"{int(fact.get('Binary Size', 0)) // 16}i {fact.get('Shared Memory Size', '?')}s)")
        print(f"{name:30s} control {sum(median.get(p, 0.0) for p in control):6.2f} | " + " | ".join(cells), flush=True)
    finally:
        for file, data in saved.items():
            (ROOT / file).write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    parser.add_argument("variants")
    parser.add_argument("--scene", choices=sorted(SCENES), default="sponza")
    parser.add_argument("--frames", type=int, default=170)
    parser.add_argument("--from", dest="first", type=int, default=90, help="first frame timed (earlier ones warm up)")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("variants", args.variants)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{args.scene}, frames {args.first} to {args.frames - 1}", flush=True)
    for name, patches in module.VARIANTS:
        run(name, patches, args, module.WATCH, getattr(module, "CONTROL", DEFAULT_CONTROL))


if __name__ == "__main__":
    main()
