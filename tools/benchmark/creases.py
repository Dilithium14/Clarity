"""Light blobs along creases (where two surfaces meet) at the Backrooms route's three moving poses, on the app's
displayed frames against the reference path tracer's, by variant: which stage owns them, and whether a fix removes
them along the whole band rather than at one spot.

The crease band: pixels within BAND pixels of a change in the geometric normal, read from the app's geometric-normal
debug view at each pose (so a pose's band follows its geometry, not a hand-drawn mask). Inside it, both frames are
linearized and blurred by a Gaussian of clumps.BLOB_SIGMA pixels (which also averages the reference's grain); a blob is
a connected patch of at least clumps.BLOB_AREA band pixels whose excess over the blurred reference passes
clumps.BLOB_EXCESS, away from clipped pixels. Printed per variant and pose, over the seeds: blobs a frame, their excess
energy relative to the band's light (per mille), and the band's mean brightness against the reference's (a crease that
reads bright everywhere is a bias, not a blob).

    python tools/benchmark/creases.py [--tag name] [--seeds 0,1,2,3] [--variants a,b] [extra app args...]

Variants are VARIANTS' names; extra app args go to every one. Frames are cached by name in out/blobs/creases/<tag>:
delete them, or pass another --tag, after any change to the renderer. Run on an idle GPU.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clumps  # noqa: E402
import sweep  # noqa: E402

BAND = 8  # pixels each side of a crease
NORMAL_STEP = 0.2  # a change in the normal view's 8-bit colors (0 to 1) that marks a crease between neighbors
PERFORMANCE = ["--preset", "performance"]
VARIANTS = {
    "perf": PERFORMANCE,
    "perf-full-res": PERFORMANCE + ["--checkerboard", "off", "--full-res-indirect"],
    "perf-no-checkerboard": PERFORMANCE + ["--checkerboard", "off"],
    "full-raw": PERFORMANCE + ["--checkerboard", "off", "--full-res-indirect", "--no-denoise"],
    "perf-no-cache-end": PERFORMANCE + ["--no-cache-termination"],
    "perf-no-coarse": PERFORMANCE + ["--no-cache-coarse"],
    "perf-no-fix": PERFORMANCE + ["--history-fix-frames", "0"],
    "perf-no-gi": PERFORMANCE + ["--no-restir-gi"],
    "perf-disk1": PERFORMANCE + ["--denoise-half-res-disk-scale", "1"],
    "balanced": [],
}


def band(view, out):
    """The pose's crease band, from its geometric-normal view at the pose (no motion needed)."""
    path = out / f"normals_{view['frame']}.png"
    if not path.exists():
        sweep.app(["--view", "geometric-normal", "--screenshot", str(path), "--camera", view["camera"],
                   "--frames", "2"] + sweep.SCENES["backrooms"]["args"], path.name)
    n = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
    edge = np.zeros(n.shape[:2], dtype=bool)
    for axis in (0, 1):
        step = np.abs(np.diff(n, axis=axis)).max(axis=2) > NORMAL_STEP
        if axis == 0:
            edge[1:, :] |= step
            edge[:-1, :] |= step
        else:
            edge[:, 1:] |= step
            edge[:, :-1] |= step
    mask = ndimage.binary_dilation(edge, iterations=BAND)
    # Each band pixel's own surface by its normal's height (the view encodes n as 0.5 n + 0.5, y up).
    up = n[..., 1] * 2.0 - 1.0
    classes = {"floor": mask & (up > 0.5), "ceiling": mask & (up < -0.5), "walls": mask & (np.abs(up) <= 0.5)}
    return mask, classes


def score(path, reference, reference_clipped, mask, classes):
    frame = ndimage.gaussian_filter(clumps.linear_luminance(path), clumps.BLOB_SIGMA)
    ref = ndimage.gaussian_filter(reference, clumps.BLOB_SIGMA)
    near_clip = ndimage.binary_dilation(clumps.clipped(path) | reference_clipped, iterations=clumps.BLOB_CLIP_MARGIN)
    valid = mask & ~near_clip
    excess = (frame - ref) / np.maximum(ref, 1e-3)
    labels, n = ndimage.label((excess > clumps.BLOB_EXCESS) & valid, structure=np.ones((3, 3)))
    count, energy = 0, 0.0
    in_blob = np.zeros(mask.shape, dtype=bool)
    if n:
        sizes = np.bincount(labels.ravel())[1:]
        big = np.flatnonzero(sizes >= clumps.BLOB_AREA) + 1
        count = len(big)
        energy = float(ndimage.sum(frame - ref, labels, big).sum()) if count else 0.0
        in_blob = np.isin(labels, big)
    light = max(float(frame[valid].sum()), 1e-9)
    brightness = float(frame[valid].sum()) / max(float(ref[valid].sum()), 1e-9)
    # By surface: the blobs' excess energy per mille of that surface's band light, and its brightness.
    parts = {}
    for name, part in classes.items():
        v = part & ~near_clip
        part_light = max(float(frame[v].sum()), 1e-9)
        parts[name] = (1000.0 * float((frame - ref)[v & in_blob].sum()) / part_light,
                       float(frame[v].sum()) / max(float(ref[v].sum()), 1e-9))
    return count, 1000.0 * energy / light, brightness, parts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="default", help="a name for this run's frames, kept apart from other runs'")
    parser.add_argument("--seeds", default="0,1,2,3")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    args, extra = parser.parse_known_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    out = ROOT / "out" / "blobs" / "creases" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    totals = {}
    for view in sweep.views("backrooms"):
        ref_path = ROOT / "out" / "benchmark" / "sweep" / "refs" / f"backrooms_{view['frame']}_1024spp.png"
        if not ref_path.exists():
            sweep.reference("backrooms", view, 1024)
        reference = clumps.linear_luminance(ref_path)
        reference_clipped = clumps.clipped(ref_path)
        mask, classes = band(view, out)
        for name in args.variants.split(","):
            rows = [score(clumps.render(out, view, name, VARIANTS[name] + extra, seed), reference, reference_clipped,
                          mask, classes) for seed in seeds]
            count, energy, brightness = (np.mean([r[i] for r in rows]) for i in range(3))
            totals.setdefault(name, []).append((count, energy, brightness))
            for part in classes:
                e = np.mean([r[3][part][0] for r in rows])
                b = np.mean([r[3][part][1] for r in rows])
                totals.setdefault((name, part), []).append((e, b))
            print(f"pose {view['frame']:5} {name:18}: blobs {count:5.1f} (seeds {[r[0] for r in rows]}), excess "
                  f"{energy:6.2f} per mille (seeds {[round(r[1], 2) for r in rows]}), brightness {brightness:.4f} "
                  f"| band {100.0 * mask.mean():.1f}% of the frame", flush=True)
    print("route, mean of the poses:")
    for name, rows in totals.items():
        if isinstance(name, tuple):
            continue
        count, energy, brightness = (np.mean([r[i] for r in rows]) for i in range(3))
        by_part = ", ".join(f"{part} {np.mean([r[0] for r in totals[(name, part)]]):.2f} / "
                            f"{np.mean([r[1] for r in totals[(name, part)]]):.3f}" for part in ("floor", "walls", "ceiling"))
        print(f"  {name:18}: blobs {count:5.1f}, excess {energy:6.2f} per mille, brightness {brightness:.4f} "
              f"| excess / brightness by surface: {by_part}")


if __name__ == "__main__":
    main()
