#!/usr/bin/env python3
"""Scores near-mirror reflections against 1024-sample references (the metal plan's stage 0,
the design notes). scripts/reflection-check.ps1 renders the frames; this reads them.

  python tools/benchmark/reflection_score.py <label> [<label> ...]
  python tools/benchmark/reflection_score.py --timing <timings.csv>

Every frame is captured at a fixed exposure (EV100 7) with the clamp tone mapper, so a PNG inverts to linear radiance
exactly up to 8-bit rounding and clipping, and the reference is rendered the same way beside its float EXR.

Per crop, averaged over seeds (the range in brackets where it matters):
- err5, err9: mean |box(frame) - box(reference)| of display luminance (0 to 255) after a 5- and a 9-pixel box. Structure
  at fine and cell scale; the reference's own grain mostly averages out of the box.
- detail: the frame's fine detail energy over the reference's, std(box5 - box25). Below 1 is blur, above 1 too sharp
  (or grainy: read it with grain).
- grain: mean |L - box3(L)|, display levels: noise and the texture's own fine detail together. "ref" is the same on
  the reference, which is grainier than a denoised frame (1024 samples), so it is context, not a floor.
- noise: seed-to-seed, mean |L_a - L_b| / sqrt(2) over pairs of seeds (0 and 1, 2 and 3): the frame's noise alone, the
  texture cancelling.
- bright: the crop's mean linear luminance against the reference EXR's, in percent, over the pixels the reference's own
  capture doesn't clip (the highlight cores clip at EV100 7, and an 8-bit frame can't hold their light). "clip" is the
  share of the frame's crop clipped at 255 in some channel.

The reveal (a 12-degree snap turn onto the recorded cube-top view) is scored over the pixels the snap uncovered (the
reprojection view's red at the snap frame), at 1, 4, 8, and 120 frames of history.
"""
import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/reflection-check"
REFERENCES = OUT / "references"

EV100 = 7.0
PAPER_WHITE = 2.5  # VCPT_PAPER_WHITE (shaders/shared/PostConstants.h): the clamp tone mapper's 1.0
NITS_PER_UNIT = 100.0  # invariant 6
EXPOSURE = NITS_PER_UNIT / (1.2 * 2.0**EV100)  # renderer::exposureFromEv100
REC709 = np.array([0.2126, 0.7152, 0.0722])

# Crops at 2560x1440, (x0, y0, x1, y1). "lights" crops sit around reflected troffers (clarity: the halo's detail);
# "face" crops are open metal (grain). Chosen from the frames by eye on 2026-11-18. "suzanne" crops (2026-11-19) hold
# the curved metal at the frame's left edge, for the replaced pixels' motion through curved mirrors (stage 4).
POSES = {
    "slow-walk_44": {"lights": (1000, 0, 1640, 360), "face": (480, 400, 1440, 1380)},
    "slow-walk_85": {"face": (720, 300, 2060, 1400), "suzanne": (0, 768, 275, 1120)},
    "fast-walk_29": {"top": (700, 500, 2300, 1440)},
    "fast-walk_54": {"lights": (1700, 550, 2340, 910)},
    "squares_39": {"face": (600, 150, 1900, 1400), "suzanne": (0, 736, 205, 973)},
}
REVEAL_AGES = (1, 4, 8, 120)


def box_mean(image, radius):
    padded = np.pad(image, radius, mode="edge")
    integral = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    size = 2 * radius + 1
    h, w = image.shape
    total = (integral[size:size + h, size:size + w] - integral[:h, size:size + w] - integral[size:size + h, :w] +
             integral[:h, :w])
    return total / (size * size)


def read_png(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def display_luminance(rgb8):
    return rgb8 @ REC709


def png_linear_luminance(rgb8):
    encoded = rgb8 / 255.0
    linear = np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055)**2.4)
    return (linear * PAPER_WHITE / EXPOSURE) @ REC709


def exr_linear_luminance(path):
    channels = OpenEXR.File(str(path)).parts[0].channels
    if "RGB" in channels:
        rgb = channels["RGB"].pixels[..., :3]
    elif "RGBA" in channels:
        rgb = channels["RGBA"].pixels[..., :3]
    else:
        rgb = np.stack([channels[c].pixels for c in ("R", "G", "B")], axis=-1)
    return rgb.astype(np.float64) @ REC709


def scores(frame_png, ref_png, ref_exr, mask):
    frame = read_png(frame_png)
    ref = read_png(ref_png)
    lum, ref_lum = display_luminance(frame), display_luminance(ref)
    unclipped = mask & (ref < 255.0).all(axis=-1)
    detail = (box_mean(lum, 2) - box_mean(lum, 12))[mask].std()
    ref_detail = (box_mean(ref_lum, 2) - box_mean(ref_lum, 12))[mask].std()
    return {
        "err5": np.abs(box_mean(lum, 2) - box_mean(ref_lum, 2))[mask].mean(),
        "err9": np.abs(box_mean(lum, 4) - box_mean(ref_lum, 4))[mask].mean(),
        "detail": detail / ref_detail,
        "grain": np.abs(lum - box_mean(lum, 1))[mask].mean(),
        "ref": np.abs(ref_lum - box_mean(ref_lum, 1))[mask].mean(),
        "bright": 100.0 *
                  (png_linear_luminance(frame)[unclipped].mean() / exr_linear_luminance(ref_exr)[unclipped].mean() - 1.0),
        "clip": 100.0 * (frame >= 255.0).any(axis=-1)[mask].mean(),
    }


def crop_mask(shape, box):
    mask = np.zeros(shape[:2], dtype=bool)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = True
    return mask


def reveal_mask():
    rgb = read_png(REFERENCES / "reveal_mask.png")
    red = ((rgb[..., 0] > 150) & (rgb[..., 1] < 60)).astype(np.float64)
    # Keep the uncovered region, not the scattered single texels the reprojection rejects every frame.
    return box_mean(red, 3) > 0.95


def seeds_of(label_dir, stem):
    return sorted(int(p.stem.rsplit("_s", 1)[1]) for p in label_dir.glob(f"{stem}_s*.png"))


def summarize(rows, noise):
    keys = rows[0].keys()
    result = {k: (statistics.fmean(r[k] for r in rows), min(r[k] for r in rows), max(r[k] for r in rows)) for k in keys}
    result["noise"] = (statistics.fmean(noise), min(noise), max(noise)) if noise else (float("nan"),) * 3
    return result


def seed_noise(paths, mask):
    lums = [display_luminance(read_png(p)) for p in paths]
    return [np.abs(lums[i] - lums[i + 1])[mask].mean() / np.sqrt(2.0) for i in range(0, len(lums) - 1, 2)]


def score_label(label):
    label_dir = OUT / label
    result = {}
    for pose, crops in POSES.items():
        ref_png, ref_exr = REFERENCES / f"{pose}.png", REFERENCES / f"{pose}.exr"
        seeds = seeds_of(label_dir, pose)
        if not seeds or not ref_exr.exists():
            print(f"  {pose}: missing frames or reference, skipped", file=sys.stderr)
            continue
        shape = read_png(ref_png).shape
        for crop, box in crops.items():
            mask = crop_mask(shape, box)
            frames = [label_dir / f"{pose}_s{s}.png" for s in seeds]
            rows = [scores(frame, ref_png, ref_exr, mask) for frame in frames]
            result[f"{pose} {crop}"] = summarize(rows, seed_noise(frames, mask))
    if (REFERENCES / "reveal_mask.png").exists() and (REFERENCES / "reveal.exr").exists():
        mask = reveal_mask()
        for age in REVEAL_AGES:
            seeds = seeds_of(label_dir, f"reveal_{age}")
            if seeds:
                frames = [label_dir / f"reveal_{age}_s{s}.png" for s in seeds]
                rows = [scores(frame, REFERENCES / "reveal.png", REFERENCES / "reveal.exr", mask) for frame in frames]
                result[f"reveal +{age}"] = summarize(rows, seed_noise(frames, mask))
    (label_dir / "scores.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def print_table(labels, results):
    columns = ("err5", "err9", "detail", "grain", "ref", "noise", "bright", "clip")
    rows = list(dict.fromkeys(row for r in results for row in r))
    width = max(len(label) for label in labels)
    print(f"{'pose crop':22s} {'label':{width}s} " + " ".join(f"{c:>13s}" for c in columns))
    for row in rows:
        for label, result in zip(labels, results):
            if row not in result:
                continue
            cells = []
            for c in columns:
                mean, low, high = result[row][c]
                text = f"{mean:.2f}" if c not in ("bright", "clip") else f"{mean:+.1f}" if c == "bright" else f"{mean:.2f}"
                spread = f"[{high - low:.2f}]" if c in ("err9", "noise", "bright") else ""
                cells.append(f"{text + spread:>13s}")
            print(f"{row:22s} {label:{width}s} " + " ".join(cells))
    print("bright and clip in percent; [n] is the spread over seeds (max - min).")


def print_timing(path):
    frames = defaultdict(lambda: defaultdict(float))
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frames[int(row["frame"])][row["pass"]] += float(row["gpu_ms"])
    kept = [frames[i] for i in sorted(frames) if i >= 100]  # past the cold start
    total = statistics.median(sum(f.values()) for f in kept)
    names = {name for f in kept for name in f}
    medians = sorted(((statistics.median(f.get(n, 0.0) for f in kept), n) for n in names), reverse=True)
    print(f"frame (median of {len(kept)} moving frames): {total:.2f} ms against 16.7")
    for ms, name in medians[:10]:
        print(f"  {name:28s} {ms:6.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", nargs="*")
    parser.add_argument("--timing", type=Path)
    args = parser.parse_args()
    if args.timing:
        print_timing(args.timing)
    if args.labels:
        print_table(args.labels, [score_label(label) for label in args.labels])


if __name__ == "__main__":
    main()
