"""A walk under switch variants (decision 0214's measurement): each variant replays SPECK_WALK (a camera path of 120
frames, the first 90 still; default out/specks/walk.txt) at 1440p and fixed EV with two seeds, and scores frames 94 to
119: pixels whose chroma differs between the seeds by more than 24 levels (colored specks), whose luminance does by more
than 32 (specks), the seeds' mean luminance difference (seed noise) and the mean level. With SPECK_MASK, a folder of
the same path's material-id frames (--view material-id, mat_NNNN.png), only pixels of the material colored SPECK_COLOR
(default 60,234,190: the Backrooms' ceiling grid) count. A variant's frames are kept and reused while its flags, the
walk file, the build and the shader sources are unchanged.
Usage: speck_variants.py out name "flags" [name "flags" ...]"""
import hashlib
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[2]
exe = root / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
out = Path(sys.argv[1])
walk = Path(os.environ.get("SPECK_WALK", str(root / "out/specks/walk.txt")))
mask_dir = os.environ.get("SPECK_MASK")
mask_color = [int(v) for v in os.environ.get("SPECK_COLOR", "60,234,190").split(",")]
scene = os.environ.get("SPECK_SCENE", "backrooms")
size = os.environ.get("SPECK_SIZE", "2560x1440")
pairs = list(zip(sys.argv[2::2], sys.argv[3::2]))
FIRST = 94


def shader_digest(root):
    """The shader sources' contents: the app compiles shaders/ at run time from the source tree, so a shader-only
    edit changes the frames without touching the executable."""
    digest = hashlib.sha1()
    for path in sorted((root / "shaders").rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def load(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    return a @ [0.2126, 0.7152, 0.0722], np.stack([a[..., 0] - a[..., 1], a[..., 2] - a[..., 1]], -1)


shaders = shader_digest(root)
# The cooked package the app loads for a scene name (a path is keyed as given).
package_path = exe.parent.parent.parent / "assets" / f"{scene}.vcscene"
package = str(package_path.stat().st_mtime_ns) if package_path.exists() else scene
for name, flags in pairs:
    # Every input that changes the frames keys the folder (the flags, the walk's path and contents' time, the build,
    # the shader sources, the cooked scene), so kept frames are reused only for the same run.
    key = "|".join([flags, str(walk.resolve()), str(walk.stat().st_mtime_ns), str(exe.stat().st_mtime_ns), shaders,
                    package])
    folder = out / f"{name}_{scene}_{size}_{walk.stem}_{hashlib.sha1(key.encode()).hexdigest()[:10]}"
    folder.mkdir(parents=True, exist_ok=True)
    for seed in (0, 1):
        if (folder / f"s{seed}_0119.png").exists():
            continue
        subprocess.run([str(exe), "--headless", "--scene", scene, "--size", size, "--realtime",
                        "--replay-path", str(walk), "--frames", "120", "--ev100", "6.38", "--seed", str(seed),
                        "--screenshot", str(folder / f"s{seed}.png"), "--screenshot-frames", str(120 - FIRST),
                        *shlex.split(flags)], cwd=root, check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    colored = 0
    bright = 0
    noise = 0.0
    level = 0.0
    for f in range(FIRST, 120):
        l0, c0 = load(folder / f"s0_{f:04d}.png")
        l1, c1 = load(folder / f"s1_{f:04d}.png")
        m = np.ones(l0.shape, bool)
        if mask_dir:
            m = np.all(np.asarray(Image.open(Path(mask_dir) / f"mat_{f:04d}.png").convert("RGB")) == mask_color, -1)
        colored += (np.abs(c0 - c1).max(-1) > 24)[m].sum()
        bright += (np.abs(l0 - l1) > 32)[m].sum()
        noise += np.abs(l0 - l1)[m].mean()
        level += 0.5 * (l0 + l1)[m].mean()
    frames = 120 - FIRST
    print(f"{name:24s} colored specks {colored / frames:8.0f}/frame  luminance specks {bright / frames:8.0f}/frame  "
          f"seed noise {noise / frames:.3f} level {level / frames:.2f}", flush=True)
