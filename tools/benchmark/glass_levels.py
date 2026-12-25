"""The diamond bay's glass against the reference, in linear light (decision 0219): renders the
Backrooms' diamond bay camera at 1280 x 720, 600 still frames at --time 0 (the scene's clock otherwise runs and runs
don't repeat), clamp tone mapper at EV 6, under each named variant, and prints each region's mean linear luminance over
the reference's (pixels clipped in the frame left out). The reference is a 2048-sample --reference-exr of the same
camera, rendered into `out` when missing for this build and cooked scene (about 2.5 minutes).
Usage: glass_levels.py out [variant,...]   (variants below; all by default)"""
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "out/build/windows-msvc-release/src/app/VulkanClarity.exe"
PACKAGE = ROOT / "out/build/windows-msvc-release/assets/backrooms.vcscene"
CAMERA = "-9.0887,1.4947,41.3291,-91.709,-5.570"
SIZE = (1280, 720)


def shader_digest(root):
    """The shader sources' contents: the app compiles shaders/ at run time from the source tree, so a shader-only
    edit changes the frames without touching the executable."""
    digest = hashlib.sha1()
    for path in sorted((root / "shaders").rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()
EV = 6.0
REC709 = np.array([0.2126, 0.7152, 0.0722])
VARIANTS = {
    "base": [],
    "no-clamp": ["--no-firefly-clamp"],
    "layer-firefly-0": ["--glass-layer-firefly", "0"],
    "layer-firefly-16": ["--glass-layer-firefly", "16"],
    "layer-firefly-32": ["--glass-layer-firefly", "32"],
    "layer-firefly-history-always": ["--glass-layer-firefly-history", "17"],
    "layer-firefly-history-never": ["--glass-layer-firefly-history", "0"],
    "no-tree-receive-only": ["--no-glass-tree-receive-only"],
    "tree-candidates-1": ["--glass-tree-candidates", "1"],
    "layer-curved-0": ["--glass-layer-curved", "0"],
    "no-layer-history": ["--no-glass-layer-history"],
    "front-path": ["--glass-front-path"],
    "no-glass-reflections": ["--no-glass-reflections"],
    "no-inner-reflections": ["--no-glass-inner-reflections"],
    "no-glass-replacement": ["--no-glass-replacement"],
    "no-replacement-no-clamp": ["--no-glass-replacement", "--no-firefly-clamp"],
}
yy, xx = np.mgrid[0:SIZE[1], 0:SIZE[0]]
REGIONS = {
    "diamond": (xx > 935) & (xx < 1165) & (yy > 225) & (yy < 395),
    "sphere": (xx - 675) ** 2 + (yy - 275) ** 2 < 100 ** 2,
    "low slab": (xx > 160) & (xx < 1150) & (yy > 440) & (yy < 600),
    "cube": (xx > 150) & (xx < 400) & (yy > 180) & (yy < 380),
    "wall": (xx > 0) & (xx < 120) & (yy > 50) & (yy < 400),
}


def app(args):
    subprocess.run([str(EXE), "--headless", "--no-validation", "--scene", "backrooms", "--size", f"{SIZE[0]}x{SIZE[1]}",
                    "--camera", CAMERA] + args, cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)


def reference(out):
    # Keyed by the build, the cooked scene and the shader sources, so a change to any renders a new one.
    key = f"{EXE.stat().st_mtime_ns}|{PACKAGE.stat().st_mtime_ns}|{shader_digest(ROOT)}"
    path = out / f"reference_{hashlib.sha1(key.encode()).hexdigest()[:10]}.exr"
    if not path.exists():
        app(["--reference", "--spp", "2048", "--frames", "2048", "--reference-exr", str(path)])
    channels = OpenEXR.File(str(path)).parts[0].channels
    return channels["RGB" if "RGB" in channels else "RGBA"].pixels[..., :3].astype(np.float64) @ REC709


def frame(out, name, flags):
    path = out / f"{name}.png"
    path.unlink(missing_ok=True)  # a run that writes none must not score an older one
    app(["--realtime", "--time", "0", "--frames", "600", "--tone-mapper", "clamp", "--ev100", str(EV), "--screenshot",
         str(path)] + flags)
    srgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    exposure = 100.0 / (1.2 * 2.0 ** EV)
    # The post pass's clamp tone mapper writes radiance x exposure x 0.4 (100 / its 250 cd/m2 paper white).
    return (linear / (exposure * 0.4)) @ REC709, (srgb * 255.0 >= 250.0).any(axis=-1)


def main():
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(VARIANTS)
    ref = reference(out)
    for name in names:
        luminance, clipped = frame(out, name, VARIANTS[name])
        row = "  ".join(f"{region} {luminance[m & ~clipped].mean() / ref[m & ~clipped].mean():.3f}"
                        for region, m in REGIONS.items())
        print(f"{name:24s} {row}", flush=True)


if __name__ == "__main__":
    main()
