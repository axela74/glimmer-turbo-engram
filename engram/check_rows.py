"""Cross-check a C++ L1 reader against Python. Linux, Python 3, C++17."""
import argparse
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import urllib.request

from check_adapter import read_header, require
from check_donor import BASE, PREFIX, ROWS, SHARD, check_rows, remote_header

SIZE = 101535150936
OFFSETS = (664, 98305579672)
IDS = (0, ROWS // 2, ROWS - 1)


def validate(header, offset, size):
    check_rows(header, offset, size)
    require(size == SIZE, "Different shard size")
    for name, pos in zip(("weight", "scale"), OFFSETS):
        require(offset + header[PREFIX + name]["data_offsets"][0] == pos,
                "This reader requires the original 1214 layout")


def fetch(pos, count):
    last = pos + count - 1
    req = urllib.request.Request(BASE + SHARD, headers={
        "Range": f"bytes={pos}-{last}", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=30) as r:
        require(r.status == 206 and r.headers.get("Content-Range") ==
                f"bytes {pos}-{last}/{SIZE}", "Unexpected HTTP range response")
        raw = r.read(count)
        require(len(raw) == count, "Short range")
        return raw


def synthetic(idx, width):
    if width == 8:
        return bytes(range(123, 131))
    return bytes((i + idx) % 256 if (i + idx) % 128 != 127 else 0 for i in range(256))


def reference(weights, scales):
    for i, b in enumerate(weights):
        exponent, fraction = divmod(b % 128, 8)
        require(b % 128 != 127 and scales[i // 32] != 255, "NaN code")
        x = (int(exponent > 0) + fraction / 8) * 2.0 ** (max(1, exponent) - 7)
        yield math.ldexp(-x if b >= 128 else x, scales[i // 32] - 127)


def run(args, work):
    program = work / "reader"
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(Path(__file__).with_name("l1_rows.cpp")), "-o", str(program)], check=True)
    if args.remote:
        validate(*remote_header())
    if args.local:
        path = args.local
        with path.open("rb") as f:
            validate(*read_header(f), path.stat().st_size)
    else:
        # Anonymous test data in a temporary sparse file. No model path is touched.
        path = work / "sample"
        with path.open("xb") as f:
            f.truncate(SIZE)
            for idx in IDS:
                for base, width in zip(OFFSETS, (256, 8)):
                    pos = base + idx * width
                    f.seek(pos)
                    f.write(fetch(pos, width) if args.remote else synthetic(idx, width))
    output = subprocess.check_output([program, path, *map(str, IDS)])
    require(len(output) == len(IDS) * 1024, "Unexpected C++ output length")
    with path.open("rb") as f:
        for i, idx in enumerate(IDS):
            f.seek(OFFSETS[0] + idx * 256)
            weights = f.read(256)
            f.seek(OFFSETS[1] + idx * 8)
            scales = f.read(8)
            expected = struct.pack("=256f", *reference(weights, scales))
            require(expected == output[i*1024:(i+1)*1024], f"Mismatch at row {idx}")
            print(f"row {idx}: 256/256 float32 bit-exact")
    for bad in (-1, ROWS):
        p = subprocess.run([program, path, str(bad)], capture_output=True)
        require(p.returncode == 1 and b"L1 row id" in p.stderr, "Bounds check failed")
    print("PASS", "remote" if args.remote else "local" if args.local else "synthetic")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--remote", action="store_true", help="64 KiB header and 3 rows")
    mode.add_argument("--local", type=Path, metavar="SHARD")
    with tempfile.TemporaryDirectory() as tmp:
        run(parser.parse_args(), Path(tmp))
