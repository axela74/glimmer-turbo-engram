"""Offline diagnostic: capture layer 1 inputs and score V3 without changing logits."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from build_l1 import SHARD, require
from check_bridge import check, linear
from check_rows import OFFSETS, reference
from check_v3 import compare, compile_cpu, load, project
from lookup import ROME_ROWS, ROME_SHA
from muse_vocab import DEFAULT_MODEL, prepare

SRC = Path(__file__).resolve().parent
DIM = 6656


def capture(args, work, dest):
    root = args.llama.resolve()
    lib = root / "build/bin"
    require((lib / "libllama.so").is_file(), f"Missing {lib}/libllama.so. Build Glimmer Turbo first.")
    exe = work / "capture"
    subprocess.run(["g++", "-std=c++17", "-O2", "-I", str(root / "include"),
                    "-I", str(root / "ggml/include"), str(SRC / "capture_l1.cpp"),
                    "-L", str(lib), "-Wl,-rpath," + str(lib), "-lllama", "-lggml",
                    "-lggml-base", "-o", str(exe)], check=True)
    data = args.file.read_bytes() if args.file else args.text.encode()
    data.decode("utf8")
    require(0 < len(data) <= 65536, "Expected 1..65536 bytes of UTF-8")
    subprocess.run([exe, args.model, dest, str(args.chunk), str(args.gpu_layers),
                    str(int(args.baseline))], input=data, check=True)


def read_capture(path, raw):
    ids, hidden = [], []
    with path.open("rb") as f:
        require(f.read(8) == b"MUSEL101", "Unknown capture format")
        while head := f.read(12):
            require(len(head) == 12, "Incomplete capture record")
            pos, token, length = struct.unpack("<iii", head)
            require(pos == len(ids) < 4096 and 0 <= token < len(raw), "Bad token or position")
            require(length == len(raw[token]) and f.read(length) == raw[token],
                    f"Muse GGUF/llama piece mismatch at {pos}")
            x = np.frombuffer(f.read(DIM * 4), dtype="<f4")
            require(x.size == DIM and np.all(np.isfinite(x)) and np.any(x),
                    f"Bad residual at {pos}")
            ids.append(token)
            hidden.append(x)
    require(ids, "Empty capture")
    return ids, hidden


def gather(shard, rows):
    values = []
    for row in rows:
        shard.seek(OFFSETS[0] + row*256)
        weights = shard.read(256)
        shard.seek(OFFSETS[1] + row*8)
        scales = shard.read(8)
        require(len(weights) == 256 and len(scales) == 8, "Short L1 row")
        values.extend(reference(weights, scales))
    e = np.array(values, dtype="<f4")
    require(np.isfinite(e).all(), "Bad Engram input")
    if rows == ROME_ROWS:
        require(hashlib.sha256(e.tobytes()).hexdigest() == ROME_SHA, "Rome vector mismatch")
    return e


def analyze(args, work, output, path):
    bundle = work / "bundle"
    with bundle.open("wb") as stream:
        raw, _, _, donor, plan = prepare(args.model, args.dir, stream)
    require(not plan["tables_in_place"]["1"]["missing"], "Full shard required")
    ids, hidden = read_capture(path, raw)
    driver = work / "bridge"
    subprocess.run(["g++", "-std=c++17", "-O3", str(SRC / "bridge_driver.cpp"),
                    "-lpcre2-8", "-o", str(driver)], check=True)
    results = check(driver, bundle, raw, donor, plan, linear(ids))
    valid = [i for i, result in enumerate(results) if result[0]]
    require(valid, "No valid Muse positions")
    selected = valid[-args.last:] if args.last else valid
    fn = compile_cpu(work)
    weights = load(args.adapter)
    scores = []
    with (args.dir / SHARD).open("rb") as shard:
        for i in selected:
            h, row = hidden[i], results[i]
            e = gather(shard, row[-24:])
            kv = project(weights, e)
            if i == selected[-1]:
                compare(fn, "bypass", weights, e, h, kv, alpha=0)
            out, gate = compare(fn, f"pos={i} Muse={ids[i]}", weights, e, h, kv)
            delta = float(np.linalg.norm(out-h))
            scores.append(dict(position=i, muse_id=ids[i], donor_tail=row[1:-24],
                               gate=float(gate), delta_l2=delta, relative_l2=delta/float(np.linalg.norm(h))))
    for name, vec in (("hidden", h), ("engram", e), ("updated", out)):
        (output / (name + ".f32")).write_bytes(vec.tobytes())
    summary = dict(tokens=len(ids), skipped=len(ids)-len(valid), scored=len(scores),
                   active=sum(s["gate"] > 0 for s in scores), exported_position=selected[-1],
                   max_relative_l2=max(s["relative_l2"] for s in scores))
    (output / "report.json").write_text(json.dumps(dict(summary=summary, ids=ids, scores=scores),
                                                  indent=2), encoding="utf8")
    print(json.dumps(summary))
    print("Private diagnostic files:", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dir", type=Path, default=Path("models/engram/deepseek"))
    parser.add_argument("--adapter", type=Path,
                        default=Path("models/engram/muse_engram_l1_graft_v3.safetensors"))
    parser.add_argument("--llama", type=Path, default=Path("llama.cpp"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--text", default="Città di Roma")
    group.add_argument("--file", type=Path)
    group.add_argument("--replay", type=Path, help="Reuse a previous capture.bin without a GPU")
    parser.add_argument("--out", type=Path, required=True, help="New private directory")
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--gpu-layers", type=int, default=999)
    parser.add_argument("--baseline", action="store_true", help="Compare final logits with extraction off")
    parser.add_argument("--last", type=int, default=0, help="Score only last N valid positions (0=all)")
    args = parser.parse_args()
    require(1 <= args.chunk <= 512 and args.last >= 0 and args.gpu_layers >= 0, "Invalid limits")
    require(not (args.replay and args.baseline), "Baseline requires a fresh capture")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        path = args.replay or args.out / "capture.bin"
        if not args.replay:
            capture(args, work, path)
        analyze(args, work, args.out, path)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Probe failed: {error}")
