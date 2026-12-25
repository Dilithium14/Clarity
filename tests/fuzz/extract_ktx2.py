"""Writes every KTX2 texture inside a cooked scene package to its own file, as seeds for Ktx2Fuzzer.

usage: python extract_ktx2.py <package.vcscene> <output folder>

A texture record ends in an array: a 64-bit byte count, padding to 16 bytes, then the KTX2 file, which starts with
its 12-byte identifier (Khronos, KTX 2.0 specification, section 3.1)."""

import pathlib
import struct
import sys

IDENTIFIER = bytes([0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A])


def main():
    data = pathlib.Path(sys.argv[1]).read_bytes()
    out = pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    found = 0
    start = data.find(IDENTIFIER)
    while start >= 0:
        # The count sits 8 to 23 bytes before the file, followed only by zero padding up to it.
        candidates = []
        for back in range(8, 24):
            (count,) = struct.unpack_from("<Q", data, start - back)
            padding = data[start - back + 8:start]
            if 0 < count <= len(data) - start and not any(padding):
                candidates.append(count)
        if candidates:
            count = max(candidates)
            (out / f"seed{found}.ktx2").write_bytes(data[start:start + count])
            found += 1
        start = data.find(IDENTIFIER, start + 1)
    print(f"{found} KTX2 files written to {out}")


if __name__ == "__main__":
    main()
