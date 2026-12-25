"""Firefly clumps by size at the Backrooms route's three moving poses, four seeds, scored on the app's displayed frames.

A firefly is a pixel far above a wide, robust neighborhood (a 32-pixel median), since clumps of 3 to 5 pixels are
common and the nearest few neighbors would hide them. Clumps are counted by size: single pixels, 2 to 3, and 4 or
more, the size the denoiser keeps as a feature (the half-resolution indirect blobs, the design notes).

    python tools/benchmark/clumps.py <stage> [extra app args...]

The stage picks where the frame is read and which modes are compared:
    raw       the denoiser off: full resolution, full resolution without ReSTIR GI reuse, half resolution
    input     the denoiser's input (needs TemporalAccumulation's alpha set to 1 in the shader by hand): half
              resolution with and without its ReSTIR GI reuse, spatial filter and resolve off
    denoised  the displayed frame: full resolution, half resolution with and without its reuse
    preset    the displayed frame: balanced, performance, performance with the adaptive clamp's ring at 2 pixels,
              and performance with the disk's reach at 1
Extra app args go to every mode (a switch under test). Frames are cached by name in out/blobs/clumps; delete them, or
pass --tag, after any change to the renderer.

Blobs, for displayed frames: soft patches the 6 x median rule misses. The frame's excess over the reference path
tracer's (out/benchmark/sweep/refs, rendered by sweep.py), both linearized and blurred by a Gaussian of
BLOB_SIGMA pixels (which also averages the reference's grain), relative to the blurred reference; a blob is a connected
patch of at least BLOB_AREA pixels whose excess passes BLOB_EXCESS. Pixels within BLOB_CLIP_MARGIN of a clipped pixel
(any channel at 250 of 255) in either image don't count: an overexposed light's antialiased edge differs from the
reference's, which isn't a blob. Printed: blobs a frame, and their summed excess energy relative to the frame's (a
share, per mille).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep  # noqa: E402

INPUT = ["--spatial-filter-iterations", "0", "--no-resolve"]
STAGES = {
    "raw": {"full": ["--no-denoise"],
            "fullraw": ["--no-denoise", "--no-restir-gi-temporal", "--restir-gi-neighbors", "0"],
            "half": ["--no-denoise", "--half-res-indirect"]},
    "input": {"halfreuse": ["--half-res-indirect"] + INPUT,
              "halfnoreuse": ["--half-res-indirect", "--no-restir-gi-half-res-reuse"] + INPUT},
    "denoised": {"dfull": [],
                 "dhalfreuse": ["--half-res-indirect"],
                 "dhalfnoreuse": ["--half-res-indirect", "--no-restir-gi-half-res-reuse"]},
    "preset": {"balanced": [],
               "performance": ["--preset", "performance"],
               "perf-ring2": ["--preset", "performance", "--no-firefly-clamp-block-ring"],
               "perf-disk1": ["--preset", "performance", "--denoise-half-res-disk-scale", "1"]},
}
BLOB_SIGMA = 2.0
BLOB_EXCESS = 0.5
BLOB_AREA = 9
BLOB_CLIP_MARGIN = 8
SEEDS = [0, 1, 2, 3]


def render(out, view, mode, extra, seed):
    path = out / f"{mode}_{view['frame']}_{seed}.png"
    if not path.exists():
        args = ["--realtime", "--seed", str(seed), "--ev100", f"{view['ev100']:.4f}", "--screenshot", str(path),
                "--camera", view["start"], "--camera-motion", view["motion"], "--camera-motion-start",
                str(sweep.HOLD), "--camera-motion-frames", str(sweep.APPROACH), "--frames",
                str(sweep.HOLD + sweep.APPROACH + 1)] + sweep.SCENES["backrooms"]["args"] + extra
        sweep.app(args, path.name)
    return path


def clumps(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722])
    med = ndimage.median_filter(lin[::2, ::2], size=16)
    med = np.repeat(np.repeat(med, 2, 0), 2, 1)[: lin.shape[0], : lin.shape[1]]
    hot = lin > 6.0 * np.maximum(med, 1e-3)
    labels, _ = ndimage.label(hot, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    return int((sizes == 1).sum()), int(((sizes >= 2) & (sizes <= 3)).sum()), int((sizes >= 4).sum())


def linear_luminance(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722])


def clipped(path):
    return (np.asarray(Image.open(path).convert("RGB")) >= 250).any(axis=2)


def blobs(path, reference, reference_clipped):
    frame = ndimage.gaussian_filter(linear_luminance(path), BLOB_SIGMA)
    ref = ndimage.gaussian_filter(reference, BLOB_SIGMA)
    excess = (frame - ref) / np.maximum(ref, 1e-3)
    near_clip = ndimage.binary_dilation(clipped(path) | reference_clipped, iterations=BLOB_CLIP_MARGIN)
    labels, n = ndimage.label((excess > BLOB_EXCESS) & ~near_clip, structure=np.ones((3, 3)))
    if n == 0:
        return 0, 0.0
    sizes = np.bincount(labels.ravel())[1:]
    big = np.flatnonzero(sizes >= BLOB_AREA) + 1
    energy = float(ndimage.sum(frame - ref, labels, big).sum()) if len(big) else 0.0
    return len(big), 1000.0 * energy / max(float(frame.sum()), 1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--tag", default="", help="a name for this run's frames, kept apart from other runs'")
    args, extra = parser.parse_known_args()
    out = ROOT / "out" / "blobs" / "clumps" / (args.tag or "default")
    out.mkdir(parents=True, exist_ok=True)
    for view in sweep.views("backrooms"):
        ref_path = ROOT / "out" / "benchmark" / "sweep" / "refs" / f"backrooms_{view['frame']}_1024spp.png"
        reference = linear_luminance(ref_path) if ref_path.exists() else None
        reference_clipped = clipped(ref_path) if ref_path.exists() else None
        for mode, mode_args in STAGES[args.stage].items():
            frames = [render(out, view, mode, mode_args + extra, seed) for seed in SEEDS]
            rows = [clumps(f) for f in frames]
            singles, small, large = (np.mean([r[i] for r in rows]) for i in range(3))
            line = (f"pose {view['frame']:4d} {mode:12s}: singles {singles:7.1f}  2-3 px {small:7.1f}  "
                    f"4+ px {large:6.1f} (seeds {[r[2] for r in rows]})")
            if reference is not None:
                scored = [blobs(f, reference, reference_clipped) for f in frames]
                line += (f" | blobs {np.mean([b[0] for b in scored]):5.1f} (seeds {[b[0] for b in scored]}), "
                         f"excess {np.mean([b[1] for b in scored]):5.2f} per mille")
            print(line, flush=True)


if __name__ == "__main__":
    main()
