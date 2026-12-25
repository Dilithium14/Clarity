#!/usr/bin/env python3
"""Reduces a benchmark run's per-pass CSV to M9's ledger: each pass and plan group against the 16.7 ms frame.

Each figure is a median over frames, with a pass's instances summed per frame (the spatial filter runs three times),
as in decision 0099. Frames split into moving and still by the camera path, since the frame costs differ. With
--baseline, a pass slower than the plan's 5 percent is flagged (Performance budget and optimization plan, Benchmark).
"""

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

BUDGET_MS = 16.7
WARMUP_FRAMES = 60  # the first second: the cache, ReSTIR and the denoiser start cold
STILL_AFTER_FRAMES = 4  # a frame counts as still this long after the camera stopped
FLAG_RATIO = 1.05  # the plan's starting threshold
FLAG_FLOOR_MS = 0.05  # below this, timer noise

# The plan's pass groups and their targets. Groups match decision 0099's table.
GROUPS = [
    ("Scene updates", (0.5, 1.0), ("scene tlas build", "scene emitters upload", "skinning", "scene instances upload")),
    ("Primary hit", (1.0, 1.5), ("primary rays",)),
    ("ReSTIR DI", (2.5, 3.5), ("restir candidates", "restir candidates continue", "continuation clear", "layer lists", "restir emitters",
                               "restir temporal", "restir spatial", "restir shade",
                               "restir temporal layers", "restir spatial layers", "restir shade layers",
                               "light grid clear", "light grid mark", "light grid build", "light grid guide entries",
                               "light guide clear", "light guide compact", "light guide resolve")),
    ("Indirect, cache, ReSTIR GI", (4.0, 5.0), ("indirect", "indirect continue", "cache clear",
                                                "cache training", "cache resolve",
                                                "restir gi temporal", "restir gi spatial", "restir gi shade",
                                                "restir gi temporal layers", "restir gi spatial layers",
                                                "restir gi shade layers")),
    ("Reprojection, denoise, resolve", (2.0, 3.0), ("reprojection", "denoise input", "temporal accumulation", "history fix",
                                                    "spatial filter prepare", "spatial filter", "final resolve")),
    ("Post", (0.5, 1.0), ("exposure clear", "exposure histogram", "exposure adapt", "exposure reading",
                          "exposure reading readback", "post")),
]
GROUP_OF = {name: group for group, _, names in GROUPS for name in names}


def read_still_frames(path_file):
    """The frames of a camera path whose camera hasn't moved for STILL_AFTER_FRAMES."""
    poses = [line.split()[4:] for line in path_file.read_text(encoding="utf-8").splitlines() if line.startswith("frame")]
    still, unchanged = set(), 0
    for i in range(1, len(poses)):
        unchanged = unchanged + 1 if poses[i] == poses[i - 1] else 0
        if unchanged >= STILL_AFTER_FRAMES:
            still.add(i)
    return still


def read_timings(file):
    """frame -> pass -> milliseconds, a pass's instances summed; the pass's declared bytes per pixel alongside."""
    frames = defaultdict(lambda: defaultdict(float))
    bytes_per_pixel = defaultdict(lambda: defaultdict(float))
    with file.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            frame = int(row["frame"])
            frames[frame][row["pass"]] += float(row["gpu_ms"])
            bytes_per_pixel[frame][row["pass"]] += float(row["bytes_per_pixel"])
    return frames, bytes_per_pixel


def percentile(values, share):
    ordered = sorted(values)
    return ordered[min(int(share * len(ordered)), len(ordered) - 1)]


def summarize(scene, frames, bytes_per_pixel, still):
    """Rows of (scene, state, kind, name, median, p95, frames, bytes per pixel)."""
    rows = []
    counted = [f for f in sorted(frames) if f >= WARMUP_FRAMES]
    for state, chosen in (("all", counted), ("moving", [f for f in counted if f not in still]), ("still", [f for f in counted if f in still])):
        if not chosen:
            continue
        names = sorted({name for f in chosen for name in frames[f]})
        total = [sum(frames[f].values()) for f in chosen]
        rows.append((scene, state, "frame", "frame", statistics.median(total), percentile(total, 0.95), len(chosen), 0.0))
        for group, _, _ in GROUPS + [("Other", None, ())]:
            members = [n for n in names if GROUP_OF.get(n, "Other") == group]
            if members:
                values = [sum(frames[f].get(n, 0.0) for n in members) for f in chosen]
                rows.append((scene, state, "group", group, statistics.median(values), percentile(values, 0.95), len(chosen), 0.0))
        for name in names:
            values = [frames[f].get(name, 0.0) for f in chosen]
            size = statistics.median(bytes_per_pixel[f].get(name, 0.0) for f in chosen)
            rows.append((scene, state, "pass", name, statistics.median(values), percentile(values, 0.95), len(chosen), size))
    return rows


def timeline(frames):
    """The frame's median for each 5 seconds of the path, and the worst second."""
    totals = {f: sum(p.values()) for f, p in frames.items() if f >= WARMUP_FRAMES}
    spans = defaultdict(list)
    seconds = defaultdict(list)
    for frame, total in totals.items():
        spans[frame // 300].append(total)
        seconds[frame // 60].append(total)
    worst = max(seconds, key=lambda s: statistics.median(seconds[s]))
    line = " ".join(f"{statistics.median(spans[s]):.1f}" for s in sorted(spans))
    return line, worst, statistics.median(seconds[worst])


def read_baseline(file):
    table = {}
    with file.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            table[(row["scene"], row["state"], row["kind"], row["name"])] = float(row["median_ms"])
    return table


def report(rows, timelines, baseline):
    lines = []
    scenes = list(dict.fromkeys(r[0] for r in rows))
    for scene in scenes:
        lookup = {(r[1], r[2], r[3]): r for r in rows if r[0] == scene}
        lines.append(f"\n## {scene}\n")
        states = [s for s in ("moving", "still", "all") if (s, "frame", "frame") in lookup]
        head = " | ".join(f"{s} (p95)" for s in states)
        lines.append(f"| ms | {head} | Plan |")
        lines.append("| --- | " + " | ".join("---" for _ in states) + " | --- |")

        def cells(kind, name):
            out = []
            for state in states:
                row = lookup.get((state, kind, name))
                out.append(f"{row[4]:.2f} ({row[5]:.2f})" if row else "")
            return " | ".join(out)

        lines.append(f"| **Frame** | {cells('frame', 'frame')} | {BUDGET_MS} |")
        for group, target, _ in GROUPS + [("Other", None, ())]:
            if any(k[1] == "group" and k[2] == group for k in lookup):
                plan = f"{target[0]} to {target[1]}" if target else "none"
                lines.append(f"| {group} | {cells('group', group)} | {plan} |")
        spans, worst, worst_ms = timelines[scene]
        lines.append(f"\nFrame median each 5 s: {spans}. Worst second: {worst} s at {worst_ms:.1f} ms.\n")
        passes = sorted((r for r in rows if r[0] == scene and r[1] == "all" and r[2] == "pass"), key=lambda r: -r[4])
        lines.append("| Pass | median | p95 | declared bytes/pixel | vs baseline |")
        lines.append("| --- | --- | --- | --- | --- |")
        for r in passes:
            if r[4] < 0.01:
                continue
            versus = ""
            if baseline:
                before = baseline.get((scene, "all", "pass", r[3]))
                if before:
                    versus = f"{(r[4] / before - 1) * 100:+.1f}%"
            lines.append(f"| {r[3]} | {r[4]:.2f} | {r[5]:.2f} | {r[7]:.0f} | {versus} |")
    return "\n".join(lines) + "\n"


def regressions(rows, baseline):
    found = []
    for scene, state, kind, name, median, *_ in rows:
        before = baseline.get((scene, state, kind, name))
        if state != "all" or kind == "group" or before is None:
            continue
        if median > before * FLAG_RATIO and median - before > FLAG_FLOOR_MS:
            change = f"{(median / before - 1) * 100:+.1f}%" if before > 0 else "new"  # a pass the baseline rounds to 0
            found.append(f"{scene}: {name} {before:.2f} to {median:.2f} ms ({change})")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="the folder holding <scene>.csv for each scene")
    parser.add_argument("--paths", type=Path, required=True, help="the folder holding <scene>.txt camera paths")
    parser.add_argument("--baseline", type=Path, help="a summary.csv to compare with")
    args = parser.parse_args()

    rows, timelines = [], {}
    for file in sorted(args.run.glob("*.csv")):
        if file.name == "summary.csv":
            continue
        scene = file.stem
        frames, bytes_per_pixel = read_timings(file)
        rows += summarize(scene, frames, bytes_per_pixel, read_still_frames(args.paths / f"{scene}.txt"))
        timelines[scene] = timeline(frames)
    if not rows:
        print(f"no timings in {args.run}", file=sys.stderr)
        return 1

    with (args.run / "summary.csv").open("w", encoding="utf-8", newline="\n") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["scene", "state", "kind", "name", "median_ms", "p95_ms", "frames", "bytes_per_pixel"])
        for row in rows:
            writer.writerow([*row[:4], f"{row[4]:.3f}", f"{row[5]:.3f}", row[6], f"{row[7]:.1f}"])

    baseline = read_baseline(args.baseline) if args.baseline and args.baseline.exists() else None
    text = report(rows, timelines, baseline)
    (args.run / "report.md").write_text(text, encoding="utf-8")
    print(text)
    if baseline:
        found = regressions(rows, baseline)
        print(f"{len(found)} slower than the baseline by over 5 percent" + (":" if found else ""))
        for line in found:
            print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
