"""A folder key for kept frames: every input that changes an app run's frames (the flags and any other arguments, the
executable's build, the shader sources the app compiles at run time, and the cooked scene), so a kept run is reused
only for the same inputs. The pattern of speck_variants.py."""
import hashlib
from pathlib import Path


def shader_digest(root):
    """The shader sources' contents: a shader-only edit changes the frames without touching the executable."""
    digest = hashlib.sha1()
    for path in sorted((root / "shaders").rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def run_key(root, exe, scene, *inputs):
    """A short hash of the inputs (strings), the executable's time, the shaders, and the cooked package of `scene`."""
    exe = Path(exe)
    package = exe.parent.parent.parent / "assets" / f"{scene}.vcscene"
    parts = [*inputs, str(exe.stat().st_mtime_ns), shader_digest(Path(root)),
             str(package.stat().st_mtime_ns) if package.exists() else scene]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]
