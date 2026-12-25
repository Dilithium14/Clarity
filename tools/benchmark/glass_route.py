"""A 24-second walk through the Backrooms' glass room past its landmarks, for --replay-path: outside the bays,
looking into them, then the lead crystal, the diamond and the mirror. Prints the closest approach to
the mesh. Usage: glass_route.py out.txt, then --replay-path out.txt."""
import math
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import make_paths as mp  # noqa: E402
from gltf_mesh import load_triangles  # noqa: E402

# x, y, z, yaw, pitch
POINTS = [
    (-13.62, 1.90, 41.5, -0.75, -8.4),  # the thin wall
    (-11.3, 1.85, 41.4, -2.3, -9.0),    # mirror side one
    (-8.5, 1.75, 40.0, -5.0, -8.0),
    (-6.85, 1.65, 39.0, -11.0, -7.4),
    (-6.85, 1.62, 35.6, -11.0, -7.4),   # lead crystal
    (-7.6, 1.55, 38.5, -60.0, -6.0),
    (-9.09, 1.50, 37.43, -91.7, -5.6),  # the diamond
    (-10.0, 1.70, 40.0, -30.0, -8.0),
    (-11.3, 1.85, 41.4, -2.3, -9.0),    # mirror side one again
]
SECONDS = 24.0
RATE = 60
FRAMES = int(SECONDS * RATE)

points = np.array(POINTS, np.float64)
padded = np.vstack([points[0], points, points[-1]])
samples = []
for i in range(len(points) - 1):
    for s in range(64):
        samples.append(mp.catmull_rom(*padded[i : i + 4], s / 64))
samples.append(points[-1])
samples = np.array(samples)
lengths = [0.0]
for a, b in zip(samples, samples[1:]):
    lengths.append(lengths[-1] + float(np.linalg.norm(b[:3] - a[:3])) + 0.01 * float(np.abs(b[3:] - a[3:]).sum()))
lengths = np.array(lengths)
frames = []
for i in range(FRAMES):
    target = lengths[-1] * i / (FRAMES - 1)
    j = min(int(np.searchsorted(lengths, target, side="right")) - 1, len(samples) - 2)
    u = (target - lengths[j]) / max(lengths[j + 1] - lengths[j], 1e-9)
    value = samples[j] + u * (samples[j + 1] - samples[j])
    frames.append((value[:3], mp.euler_matrix(value[3], value[4]), math.radians(60.0), 6.6))
triangles = load_triangles(root / "assets/backrooms/export/backrooms.gltf")
boxes = np.stack([triangles.min(1), triangles.max(1)], axis=1)
worst = min((mp.nearest_distance(np.array(f[0]), triangles, boxes), k) for k, f in enumerate(frames[::10]))
print("closest approach", worst[0], "at frame", worst[1] * 10)
mp.write_path(Path(sys.argv[1]), ["backrooms"], frames)
print("frames", len(frames), "path length m", lengths[-1])
