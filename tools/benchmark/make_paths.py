#!/usr/bin/env python3
"""Writes M9's two benchmark camera paths: 60 seconds at 60 Hz each, for --replay-path.

  backrooms  A recorded walk (three recordings of 2026-11-05, joined), slowed to about 2 m/s. Its stops stay in it.
  sponza     A scripted loop of lit Sponza: courtyard, both arcades, the gallery, the roof camera.

Every frame carries 1/60 s, so the history rules that work in seconds behave as they will at the target rate, however
slowly a frame renders today. Each route is checked against its mesh: a camera inside a wall times the wrong frame.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gltf_mesh import load_triangles  # noqa: E402

RATE = 60
SECONDS = 60.0
FRAMES = int(RATE * SECONDS)
CLEARANCE = 0.12  # meters from the camera to the nearest triangle
RECORDED_CLEARANCE = 0.05  # looser than the scripted route's: the recorded walk keeps its own line along walls
ROOT = Path(__file__).resolve().parents[2]

SOURCES = ["camera-path-20261105-204153.txt", "camera-path-20261105-204206.txt", "camera-path-20261105-204218.txt"]
JOIN_SECONDS = 1.0  # recorded time given to the hop between two recordings
# The recorded free camera cut two corners through walls. These spans of output frames take the straight line between
# their ends.
STRAIGHTEN = [(2100, 2160), (3390, 3450)]

# x, y, z, yaw, pitch, seconds to hold there. Yaw and pitch as --camera takes them. The cloth between the piers closes
# the colonnades at ground level, so the route crosses at the open ends past x = +-9.
SPONZA = [
    (-9.5, 1.5, -0.2, -90.0, 8.0, 0.0),  # the courtyard, looking east
    (0.0, 1.5, -0.2, -90.0, 12.0, 0.0),
    (9.0, 1.5, -0.2, -90.0, 8.0, 0.0),
    (9.6, 1.5, 1.6, 0.0, 4.0, 0.0),  # around the east end
    (9.0, 1.5, 3.2, 90.0, 5.0, 0.0),  # the south arcade, looking west
    (0.0, 1.5, 3.2, 90.0, 5.0, 0.0),
    (-9.0, 1.5, 3.2, 90.0, 5.0, 0.0),
    (-9.7, 1.5, 0.0, 180.0, 4.0, 0.0),  # around the west end
    (-9.0, 1.5, -3.75, 270.0, 5.0, 0.0),  # the north arcade, looking east
    (0.0, 1.5, -3.75, 270.0, 5.0, 0.0),
    (9.0, 1.5, -3.75, 270.0, 5.0, 0.0),
    (9.0, 1.5, -0.4, 180.0, 5.0, 0.0),  # back to the east end: its bays are floored at y = 3, so rise in the courtyard
    (6.0, 2.4, -0.3, 90.0, 0.0, 0.0),
    (5.0, 5.0, -0.3, 45.0, -3.0, 0.0),
    (4.7, 5.0, -1.5, 20.0, -1.0, 0.0),  # through the gap between a pier and a column
    (4.0, 5.0, -3.75, 90.0, -1.0, 0.0),  # the gallery, looking west
    (-9.5, 5.0, -3.75, 90.0, -1.0, 2.0),  # a still view
    (-9.4, 5.0, -1.2, 140.0, -10.0, 0.0),  # out over the courtyard, past the small column at (-8.1, -0.3)
    (-7.3, 6.0, -1.2, 200.0, -25.0, 0.0),
    (-6.0, 7.2, -0.3, 270.0, -35.0, 2.0),  # up the open shaft, still at the end: the roof's band is solid from x = -7.7
]


def euler_matrix(yaw, pitch):
    yaw, pitch = math.radians(yaw), math.radians(pitch)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[cy, sy * sp, sy * cp], [0.0, cp, -sp], [-sy, cy * sp, cy * cp]])


def matrix_quaternion(m):
    """Shepperd's method, w first."""
    trace = np.trace(m)
    q = np.array([1 + trace, 1 + m[0, 0] - m[1, 1] - m[2, 2], 1 - m[0, 0] + m[1, 1] - m[2, 2], 1 - m[0, 0] - m[1, 1] + m[2, 2]])
    i = int(np.argmax(q))
    if i == 0:
        out = [q[0], m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]
    elif i == 1:
        out = [m[2, 1] - m[1, 2], q[1], m[0, 1] + m[1, 0], m[0, 2] + m[2, 0]]
    elif i == 2:
        out = [m[0, 2] - m[2, 0], m[0, 1] + m[1, 0], q[2], m[1, 2] + m[2, 1]]
    else:
        out = [m[1, 0] - m[0, 1], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], q[3]]
    out = np.array(out)
    return out / np.linalg.norm(out)


def quaternion_matrix(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def slerp(a, b, t):
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        out = a + t * (b - a)
        return out / np.linalg.norm(out)
    angle = math.acos(dot)
    return (math.sin((1 - t) * angle) * a + math.sin(t * angle) * b) / math.sin(angle)


def read_recording(file):
    """(time, position, quaternion, fov, ev100) a frame, time running from 0."""
    keys, time = [], 0.0
    for line in file.read_text(encoding="utf-8").splitlines():
        if not line.startswith("frame"):
            continue
        tokens = line.split()
        rows = np.array([float(t) for t in tokens[5:17]]).reshape(3, 4)
        keys.append((time, rows[:, 3].copy(), matrix_quaternion(rows[:, :3]), float(tokens[4]), float(tokens[2])))
        time += float(tokens[1])
    return keys


def backrooms_frames():
    keys = []
    for name in SOURCES:
        clip = read_recording(ROOT / "tools/benchmark/sources" / name)
        start = keys[-1][0] + JOIN_SECONDS if keys else 0.0
        keys += [(start + k[0], *k[1:]) for k in clip]
    times = np.array([k[0] for k in keys])
    frames = []
    for i in range(FRAMES):
        t = times[-1] * i / (FRAMES - 1)
        j = min(int(np.searchsorted(times, t, side="right")) - 1, len(keys) - 2)
        u = (t - times[j]) / max(times[j + 1] - times[j], 1e-9)
        a, b = keys[j], keys[j + 1]
        position = a[1] + u * (b[1] - a[1])
        frames.append((position, quaternion_matrix(slerp(a[2], b[2], u)), a[3], a[4]))
    for first, last in STRAIGHTEN:
        start, end = frames[first][0], frames[last][0]
        for i in range(first + 1, last):
            frames[i] = (start + (end - start) * ((i - first) / (last - first)), *frames[i][1:])
    return ["backrooms"], frames


def catmull_rom(p0, p1, p2, p3, t):
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t**3)


def sponza_frames():
    points = np.array([w[:5] for w in SPONZA], np.float64)
    padded = np.vstack([points[0], points, points[-1]])
    # Sample each span densely. A degree of turn weighs like a centimeter of walking, so a turn in place still takes time.
    samples, holds = [], {}
    for i in range(len(points) - 1):
        holds[len(samples)] = SPONZA[i][5]
        for s in range(64):
            samples.append(catmull_rom(*padded[i : i + 4], s / 64))
    holds[len(samples)] = SPONZA[-1][5]
    samples.append(points[-1])
    samples = np.array(samples)
    lengths = [0.0]
    for a, b in zip(samples, samples[1:]):
        lengths.append(lengths[-1] + float(np.linalg.norm(b[:3] - a[:3])) + 0.01 * float(np.abs(b[3:] - a[3:]).sum()))
    moving = SECONDS - sum(holds.values())
    # When each sample is reached and when it's left, holds included.
    arrive, leave, held = [], [], 0.0
    for i, length in enumerate(lengths):
        arrive.append(moving * length / lengths[-1] + held)
        held += holds.get(i, 0.0)
        leave.append(moving * length / lengths[-1] + held)
    arrive = np.array(arrive)
    frames = []
    for i in range(FRAMES):
        t = SECONDS * i / (FRAMES - 1)
        j = min(int(np.searchsorted(arrive, t, side="right")) - 1, len(samples) - 2)
        u = min(max((t - leave[j]) / max(arrive[j + 1] - leave[j], 1e-9), 0.0), 1.0)
        value = samples[j] + u * (samples[j + 1] - samples[j])
        frames.append((value[:3], euler_matrix(value[3], value[4]), math.radians(60.0), 4.0))
    return ["sponza", "sponza_lights"], frames


def write_path(file, packages, frames):
    arguments = "--realtime " + " ".join(f"--scene {p}" for p in packages)
    lines = ["vcpt-camera-path 1", "packages " + " ".join(packages), "arguments " + arguments]
    for position, rotation, fov, ev100 in frames:
        rows = [f"{rotation[r, 0]:.9g} {rotation[r, 1]:.9g} {rotation[r, 2]:.9g} {position[r]:.9g}" for r in range(3)]
        lines.append(f"frame {1.0 / RATE:.9g} {ev100:.9g} 0 {fov:.9g} " + " ".join(rows))
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", encoding="utf-8", newline="\n") as out:
        out.write("\n".join(lines) + "\n")


def nearest_distance(point, triangles, boxes, reach=1.0):
    """The distance to the nearest triangle within reach: the plane inside the triangle, else its edges."""
    near = np.all((boxes[:, 0] - reach <= point) & (boxes[:, 1] + reach >= point), axis=1)
    t = triangles[near]
    if len(t) == 0:
        return reach
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    area = np.einsum("ij,ij->i", normal, normal)
    keep = area > 1e-16
    a, b, c, ab, ac, normal, area = a[keep], b[keep], c[keep], ab[keep], ac[keep], normal[keep], area[keep]
    ap = point - a
    v = np.einsum("ij,ij->i", np.cross(ap, ac), normal) / area
    w = np.einsum("ij,ij->i", np.cross(ab, ap), normal) / area
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    best = reach
    if inside.any():
        best = min(best, float(np.abs(np.einsum("ij,ij->i", ap, normal) / np.sqrt(area))[inside].min()))
    for p, q in ((a, b), (b, c), (c, a)):
        edge = q - p
        s = np.clip(np.einsum("ij,ij->i", point - p, edge) / np.maximum(np.einsum("ij,ij->i", edge, edge), 1e-16), 0, 1)
        closest = p + s[:, None] * edge
        best = min(best, float(np.sqrt(((closest - point) ** 2).sum(1)).min()))
    return best


def crossings(start, end, triangles, boxes):
    """How many triangles the segment crosses (Moller and Trumbore 1997): the camera passing through a surface."""
    near = np.all((boxes[:, 0] <= np.maximum(start, end)) & (boxes[:, 1] >= np.minimum(start, end)), axis=1)
    t = triangles[near]
    if len(t) == 0:
        return 0
    direction = end - start
    ab, ac = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    p = np.cross(direction, ac)
    det = np.einsum("ij,ij->i", ab, p)
    safe = np.where(np.abs(det) < 1e-14, 1.0, det)
    s = start - t[:, 0]
    u = np.einsum("ij,ij->i", s, p) / safe
    q = np.cross(s, ab)
    v = (q @ direction) / safe
    w = np.einsum("ij,ij->i", ac, q) / safe
    return int(((np.abs(det) >= 1e-14) & (u >= 0) & (v >= 0) & (u + v <= 1) & (w >= 0) & (w <= 1)).sum())


def check_route(name, frames, mesh, clearance):
    triangles = load_triangles(ROOT / mesh)
    boxes = np.stack([triangles.min(1), triangles.max(1)], axis=1)
    positions = np.array([f[0] for f in frames])
    worst, failures, crossed = 10.0, [], []
    for chunk in range(0, len(frames), 64):
        # Only the triangles near this stretch of the route: a scan of the whole mesh a frame takes minutes.
        span = positions[chunk : chunk + 65]
        near = np.all((boxes[:, 0] - 1.0 <= span.max(0)) & (boxes[:, 1] + 1.0 >= span.min(0)), axis=1)
        local, local_boxes = triangles[near], boxes[near]
        for i in range(chunk, min(chunk + 64, len(frames))):
            if i % 4 == 0:
                distance = nearest_distance(positions[i], local, local_boxes)
                worst = min(worst, distance)
                if distance < clearance:
                    failures.append(f"frame {i} ({i / RATE:.1f} s): {distance * 100:.0f} cm from a triangle")
            if i + 1 < len(frames) and crossings(positions[i], positions[i + 1], local, local_boxes):
                crossed.append(i)
    failures += [f"frame {i} ({i / RATE:.1f} s) at {positions[i].round(2).tolist()}: passes through a surface" for i in crossed]
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    print(
        f"{name}: {steps.sum():.1f} m, {steps.sum() / SECONDS:.2f} m/s on average, fastest {steps.max() * RATE:.2f} m/s, "
        f"{(steps < 1e-4).sum() / RATE:.1f} s still; nearest triangle {worst * 100:.0f} cm, {len(crossed)} crossings"
    )
    for failure in failures[:24]:
        print("  " + failure)
    return not failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "out/benchmark")
    parser.add_argument("--no-check", action="store_true", help="skip the routes' clearance check")
    args = parser.parse_args()
    routes = [
        ("backrooms", backrooms_frames, "assets/backrooms/export/backrooms.gltf", RECORDED_CLEARANCE),
        ("sponza", sponza_frames, "assets/external/khronos/Sponza/Sponza.gltf", CLEARANCE),
    ]
    clear = True
    for name, build, mesh, clearance in routes:
        packages, frames = build()
        write_path(args.out / f"{name}.txt", packages, frames)
        if not args.no_check:
            clear = check_route(name, frames, mesh, clearance) and clear
    return 0 if clear else 1


if __name__ == "__main__":
    sys.exit(main())
