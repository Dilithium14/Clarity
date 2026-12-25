"""A camera path with a frame-time spike, for --replay-path: frames `start` to `at` of a recorded path or route, then one
frame that jumps `skip` frames ahead (the camera's step of a long frame, its recorded time the skipped frames' sum),
then the path on from there, `after` frames. With skip 1 it is the same stretch without the spike, the control: the
spike's landing frame is output frame (at - start + 1) in the spiked path and (at - start + skip) in the control, the
same camera. With `smoothed`, the landing keeps one frame's recorded time, as the windowed app's smoothed frame time
keeps its motion history's length through a hitch (a replay takes the recorded times).
Usage: spike_path.py in.txt out.txt start at skip after [smoothed]"""
import sys
from pathlib import Path


def main():
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    start, at, skip, after = (int(v) for v in sys.argv[3:7])
    lines = source.read_text(encoding="utf-8").splitlines()
    header = [line for line in lines if not line.startswith("frame ")]
    frames = [line.split(" ") for line in lines if line.startswith("frame ")]
    if not 0 <= start <= at or at + skip + after > len(frames) or skip < 1:
        sys.exit(f"frames {start} to {at + skip + after} don't fit the path's {len(frames)}")
    kept = [list(f) for f in frames[start : at + 1]]
    landing = list(frames[at + skip])
    if len(sys.argv) <= 7 or sys.argv[7] != "smoothed":
        landing[1] = f"{sum(float(f[1]) for f in frames[at + 1 : at + skip + 1]):.9g}"
    kept.append(landing)
    kept += [list(f) for f in frames[at + skip + 1 : at + skip + 1 + after]]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(header + [" ".join(f) for f in kept]) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(kept)} frames; the landing is frame {at - start + 1}")


if __name__ == "__main__":
    main()
