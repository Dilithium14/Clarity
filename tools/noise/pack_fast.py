#!/usr/bin/env python3
"""Packs FAST spatiotemporal blue noise textures into data/noise/fast_noise.bin (M6 step 11, decision 0045).

FAST: Donnelly, Wolfe, Butepage and Valdes, "Filter-Adapted Spatio-Temporal Sampling for Real-Time Rendering",
I3D 2024; textures from electronicarts/fastnoise (BSD-3-Clause, third_party/fastnoise/). Python standard library
only: the PNGs are decoded here (8-bit RGBA, non-interlaced, as FAST writes them).

Usage: pack_fast.py <path to FAST's noise.zip> [output path]

The output, little-endian: magic "VCBN", version (uint32), width, height, depth and the number of sets (uint32 each),
then each set's texels, RGBA8 as one uint32 per texel (R in the low byte), ordered by frame, then row, then column.
Sets, in this order:
  0: vector3_uniform_gauss1_0_exp0101_product: a uniform 3-vector per texel, optimized for a Gaussian (sigma 1) in
     space times an exponential moving average (alpha 0.1) over time.
  1: vector3_uniform_gauss1_0_exp0101_separate05: the same with the spatial and temporal terms added, half each.
"""

import struct
import sys
import zipfile
import zlib
from pathlib import Path

SETS = [
    "noise/vector3/temporal/exp/vector3_uniform_gauss1_0_exp0101_product",
    "noise/vector3/temporal/exp/vector3_uniform_gauss1_0_exp0101_separate05",
]
SIZE = 128
DEPTH = 32
VERSION = 1


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def decode_png(data):
    """Returns (width, height, bytes) for an 8-bit RGBA, non-interlaced PNG."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    offset = 8
    idat = bytearray()
    width = height = None
    while offset < len(data):
        length, kind = struct.unpack(">I4s", data[offset:offset + 8])
        body = data[offset + 8:offset + 8 + length]
        offset += 12 + length
        if kind == b"IHDR":
            width, height, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or color != 6 or interlace != 0:
                raise ValueError(f"expected 8-bit RGBA without interlacing, got depth {depth}, color {color}")
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    stride = width * 4
    out = bytearray(stride * height)
    previous = bytearray(stride)
    position = 0
    for y in range(height):
        kind = raw[position]
        row = bytearray(raw[position + 1:position + 1 + stride])
        position += 1 + stride
        for x in range(stride):
            a = row[x - 4] if x >= 4 else 0
            b = previous[x]
            c = previous[x - 4] if x >= 4 else 0
            if kind == 1:
                row[x] = (row[x] + a) & 0xFF
            elif kind == 2:
                row[x] = (row[x] + b) & 0xFF
            elif kind == 3:
                row[x] = (row[x] + ((a + b) >> 1)) & 0xFF
            elif kind == 4:
                row[x] = (row[x] + paeth(a, b, c)) & 0xFF
            elif kind != 0:
                raise ValueError(f"unknown PNG filter {kind}")
        out[y * stride:(y + 1) * stride] = row
        previous = row
    return width, height, bytes(out)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    archive = zipfile.ZipFile(sys.argv[1])
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[2] / "data" / "noise" / "fast_noise.bin"
    blob = bytearray(b"VCBN" + struct.pack("<IIIII", VERSION, SIZE, SIZE, DEPTH, len(SETS)))
    for name in SETS:
        for frame in range(DEPTH):
            width, height, texels = decode_png(archive.read(f"{name}_{frame}.png"))
            if width != SIZE or height != SIZE:
                raise ValueError(f"{name}_{frame}.png is {width}x{height}, expected {SIZE}x{SIZE}")
            blob += texels
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(bytes(blob))
    print(f"wrote {output} ({len(blob)} bytes, {len(SETS)} sets of {SIZE}x{SIZE}x{DEPTH})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
