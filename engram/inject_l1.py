"""A/B prefill of saved Muse token IDs with V3 inside the GGML graph."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from probe_l1 import (DIM, SRC, DEFAULT_MODEL, SHARD, check, compile_cpu, gather,
                      linear, load, prepare, read_capture, require)
from muse_vocab import read_vocab


def inputs(a, tmp):
    if not a.alpha:
        raw = read_vocab(a.model)[0]
        ids, _ = read_capture(a.capture, raw)
        return ids, None, None
    bundle = tmp / "bundle"
    with bundle.open("wb") as stream:
        raw, _, _, donor, plan = prepare(a.model, a.dir, stream)
    require(not plan["tables_in_place"]["1"]["missing"], "Full shard required")
    ids, _ = read_capture(a.capture, raw)
    driver = tmp / "bridge"
    subprocess.run(["g++", "-std=c++17", "-O3", str(SRC / "bridge_driver.cpp"),
                    "-lpcre2-8", "-o", str(driver)], check=True)
    records = check(driver, bundle, raw, donor, plan, linear(ids))
    rows = np.zeros((len(ids), 6144), dtype="<f4")
    with (a.dir / SHARD).open("rb") as shard:
        for i, record in enumerate(records):
            if record[0]:
                rows[i] = gather(shard, record[-24:])
    return ids, rows, load(a.adapter)


def run(a, tmp):
    ids, rows, w = inputs(a, tmp)
    n = len(ids)
    data, result = tmp / "input", tmp / "output"
    with data.open("wb") as f:
        f.write(struct.pack("<If", n, a.alpha))
        np.asarray(ids, dtype="<i4").tofile(f)
        if w is not None:
            f.write(struct.pack("<4f", w["gamma"], w["bias"], w["tau"], w["eps"]))
            rows.tofile(f)
            for name in ("wk", "wv"):
                for block in np.array_split(w[name], 26):
                    (block.astype("<u4") << 16).view("<f4").tofile(f)
            for name in ("ne", "nh", "nk"):
                w[name].tofile(f)
    subprocess.run([a.exe.resolve(), a.model, data, result, str(a.chunk),
                    "0" if a.cpu else "999"], check=True)
    raw = np.fromfile(result, dtype="<f4")
    require(raw.size == 2*(n*DIM+202048) and np.isfinite(raw).all(), "Bad graph output")
    base, actual = raw[:2*n*DIM].reshape(2, n, DIM)
    before, after = raw[2*n*DIM:].reshape(2, -1)
    expected = base.copy()
    active = []
    if w is not None:
        fn = compile_cpu(tmp)
        trace = np.zeros(3)
        k, v = np.empty_like(base[0]), np.empty_like(base[0])
        for i, e in enumerate(rows):
            if not np.any(e):
                continue
            status = fn(DIM, 6144, w["wk"], w["wv"], w["ne"], w["nh"], w["nk"],
                        w["gamma"], w["bias"], w["tau"], w["eps"], e, expected[i],
                        a.alpha, True, trace, k, v)
            require(status == 0, f"CPU reference failed at {i}")
            if trace[2] > 0:
                active.append(i)
    delta = np.linalg.norm(expected-base, axis=1)
    err = np.linalg.norm(actual-expected, axis=1)
    rel = err / np.maximum(delta, 1.e-5)
    closed = delta == 0
    report = dict(alpha=a.alpha, tokens=n, active_cpu=active,
                  changed_graph=np.flatnonzero(np.any(actual != base, axis=1)).tolist(),
                  residual_max_abs=float(np.max(np.abs(actual-expected))),
                  max_error_over_delta=float(np.max(rel)),
                  logits_max_abs=float(np.max(np.abs(before-after))),
                  top1=[int(x.argmax()) for x in (before, after)])
    print(json.dumps(report), flush=True)
    require(np.array_equal(base[closed], actual[closed]), "Closed position changed")
    require(np.all(rel <= 0.005), "Graph error exceeds 0.5% of CPU update")
    if w is None:
        require(before.tobytes() == after.tobytes() and base.tobytes() == actual.tobytes(),
                "Bypass is not bit-exact")
    if a.require_active:
        require(active and report["changed_graph"] and report["logits_max_abs"] > 0,
                "Need an active token and changed final logits")
    print("PASS V3 graph" if active else "PASS bypass / no active update")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--dir", type=Path, default=Path("models/engram/deepseek"))
    p.add_argument("--adapter", type=Path,
                   default=Path("models/engram/muse_engram_l1_graft_v3.safetensors"))
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--exe", type=Path, default=Path("build-v3/bin/muse-v3"))
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--require-active", action="store_true")
    a = p.parse_args()
    require(0 <= a.alpha <= 1 and 1 <= a.chunk <= 512, "Invalid alpha or chunk")
    require(not a.require_active or a.alpha > 0, "Activation requires alpha > 0")
    with tempfile.TemporaryDirectory() as tmp:
        run(a, Path(tmp))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Probe failed: {error}")
