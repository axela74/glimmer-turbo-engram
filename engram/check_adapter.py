#!/usr/bin/env python3
"""Check the published Muse V3 adapter offline, without loading model weights.

Usage: python3 engram/check_adapter.py --self-test
       python3 engram/check_adapter.py models/muse_engram_l1_graft_v3.safetensors

Reference: https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3
Layout: nxtlvlyt/b-line v1.5.0-rc1, src/engram_graft/graft_adapter.cpp
"""
import argparse
import hashlib
import io
import json
import math
import struct
import unittest

SHA256 = "4cd0173955952b1c255659a3a4e07be43a86e44787ba7cffae4ec1268e88dad4"
SIZE = 163656600
META = {"format": "bline-engram-graft-v1", "license": "apache-2.0",
        "provenance": "clean-room"}
ALIASES = {
    "w_val": ("W_val", "W_proj"), "w_key": ("W_key", "W_k"),
    "norm_e": ("norm_e",), "norm_h": ("norm_h", "W_q"), "norm_k": ("norm_k",),
    "gate_bias": ("gate_bias", "b_g"), "gamma": ("gamma", "gamma_0"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_header(stream):
    raw = stream.read(8)
    require(len(raw) == 8, "Missing safetensors length")
    length, = struct.unpack("<Q", raw)
    require(0 < length <= 2**20, "Unexpected header length")
    data = stream.read(length)
    require(len(data) == length, "Truncated header")
    header = json.loads(data)
    require(isinstance(header, dict), "Expected a JSON object")
    return header, 8 + length


def inspect_layout(header, payload_size):
    meta = header.get("__metadata__", {})
    for key, value in META.items():
        require(meta.get(key) == value, "Incorrect metadata: " + key)
    require(int(meta.get("insertion_layer", "1")) == 1, "Wrong insertion layer")
    tau = float(meta.get("calibrated_tau", meta.get("tau", "0.4")))
    require(0 <= tau <= 1, "Invalid gate threshold")
    tensors = {}
    ranges = []
    for key, aliases in ALIASES.items():
        suffix = "" if key in ("gamma", "gate_bias") else ".weight"
        names = ("layer1.engram_graft." + key + suffix,) + aliases
        t = next((header[name] for name in names if name in header), None)
        require(isinstance(t, dict), "Missing tensor: " + key)
        width = {"BF16": 2, "F32": 4}.get(t["dtype"])
        require(width, "Unsupported dtype: " + key)
        shape = t["shape"]
        require(all(type(d) is int and d > 0 for d in shape), "Bad shape: " + key)
        start, end = t["data_offsets"]
        require(0 <= start < end <= payload_size and
                end - start == width * math.prod(shape), "Bad offsets: " + key)
        ranges.append((start, end))
        tensors[key] = t
    ranges.sort()
    require(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "Overlapping tensors")
    model, memory = tensors["w_val"]["shape"]
    require(memory == 24 * 256, "Expected 24 Engram heads of 256 elements")
    for key, expected in (("w_key", [model, memory]), ("norm_e", [memory]),
                          ("norm_h", [model]), ("norm_k", [model])):
        require(tensors[key]["shape"] == expected, "Wrong dimensions: " + key)
    for key in ("gamma", "gate_bias"):
        require(math.prod(tensors[key]["shape"]) == 1, "Expected scalar: " + key)
    return {"d_model": model, "d_engram": memory, "tau": tau,
            "projection_dtype": tensors["w_val"]["dtype"]}


def verify(stream):
    size = stream.seek(0, 2)
    require(size == SIZE, f"Expected {SIZE} bytes, got {size}")
    stream.seek(0)
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    require(digest.hexdigest() == SHA256, "SHA256 mismatch for published V3 adapter")
    stream.seek(0)
    header, offset = read_header(stream)
    return dict(inspect_layout(header, size - offset), sha256=SHA256)


class SyntheticTests(unittest.TestCase):
    def setUp(self):
        self.header = {"__metadata__": META.copy()}
        self.size = 0
        for key, shape in zip(ALIASES, [[8, 6144], [8, 6144], [6144], [8], [8], [], [1]]):
            end = self.size + math.prod(shape) * 2
            self.header[ALIASES[key][0]] = dict(dtype="BF16", shape=shape,
                                                data_offsets=[self.size, end])
            self.size = end

    def test_roundtrip(self):
        raw = json.dumps(self.header).encode()
        h, offset = read_header(io.BytesIO(struct.pack("<Q", len(raw)) + raw))
        self.assertEqual(offset, len(raw) + 8)
        self.assertEqual(inspect_layout(h, self.size)["d_model"], 8)

    def test_missing(self):
        del self.header["gamma"]
        with self.assertRaisesRegex(ValueError, "Missing tensor"):
            inspect_layout(self.header, self.size)

    def test_shape(self):
        self.header["W_key"]["shape"].reverse()
        with self.assertRaisesRegex(ValueError, "dimensions"):
            inspect_layout(self.header, self.size)

    def test_truncated(self):
        with self.assertRaisesRegex(ValueError, "offsets"):
            inspect_layout(self.header, self.size - 1)
        with self.assertRaisesRegex(ValueError, "bytes"):
            verify(io.BytesIO(b"short"))

    def test_metadata(self):
        self.header["__metadata__"]["calibrated_tau"] = "nan"
        with self.assertRaisesRegex(ValueError, "threshold"):
            inspect_layout(self.header, self.size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.adapter:
            parser.error("Use --self-test or an adapter path, separately")
        unittest.main(argv=[__file__], verbosity=2)
    if not args.adapter:
        parser.error("Provide an adapter path or --self-test")
    try:
        with open(args.adapter, "rb") as f:
            print(json.dumps(verify(f), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
