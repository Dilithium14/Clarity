# Reads calibrate_cycles.py's EXR inside Blender and recovers the area light's radiance from the floor below it.
# Run: blender -b --factory-startup --python analyze_calibration.py -- <in.exr>
import math
import sys

import bpy

path = sys.argv[sys.argv.index('--') + 1]
image = bpy.data.images.load(path)
w, h = image.size
pixels = list(image.pixels)  # RGBA floats, bottom row first


def rgb_at(cx, cy, half):
    total = [0.0, 0.0, 0.0]
    count = 0
    for y in range(cy - half, cy + half):
        for x in range(cx - half, cx + half):
            i = 4 * (y * w + x)
            for c in range(3):
                total[c] += pixels[i + c]
            count += 1
    return [v / count for v in total]


def mean_at(cx, cy, half):
    total = 0.0
    count = 0
    for y in range(cy - half, cy + half):
        for x in range(cx - half, cx + half):
            i = 4 * (y * w + x)
            total += 0.2126 * pixels[i] + 0.7152 * pixels[i + 1] + 0.0722 * pixels[i + 2]
            count += 1
    return total / count


# The orthographic camera spans 8 m over 256 pixels (32 per meter), centered on the light.
floor = mean_at(w // 2, h // 2, 1)  # 6 cm square below the light's center
patch = mean_at(w // 2 + int(2.5 * 32), h // 2 + int(2.5 * 32), 4)  # inside the 0.5 m emission patch

# The floor point below the square light's center, at height H: E = L ∫ cos θ cos θ' / r² dA = L ∫ H² / r⁴ dA.
side, height, albedo = 0.59, 2.0, 0.8
n = 400
projected = 0.0
for j in range(n):
    for i in range(n):
        x = (i + 0.5) / n * side - side / 2
        y = (j + 0.5) / n * side - side / 2
        r2 = x * x + y * y + height * height
        projected += height * height / (r2 * r2)
projected *= (side / n) ** 2
# Average the analytic value over the measured 25 cm square too: within 12.5 cm of the center it varies under 1%.
radiance = floor * math.pi / (albedo * projected)
hypothesis = 10.0 / (math.pi * side * side)
print(f'CALIBRATION floor {floor:.6g}, patch {patch:.6g} (emission strength 1)')
print('CALIBRATION floor rgb', [round(v, 6) for v in rgb_at(w // 2, h // 2, 1)])
print(f'CALIBRATION projected solid angle {projected:.6g}; the light\'s radiance {radiance:.6g}; '
      f'P/(pi A) = {hypothesis:.6g}; ratio {radiance / hypothesis:.4f}')
