"""Compare the C++17 V3 CPU reference to NumPy. See V3.md."""
import argparse
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_adapter import read_header, require, verify

BRIDGE = r"""
#include "v3_cpu.hpp"
extern "C" int run(int dm, int de, const uint16_t *wk, const uint16_t *wv,
                   const float *ne, const float *nh, const float *nk,
                   float gamma, float bias, float tau, float eps,
                   const float *e, float *h, float alpha, int valid,
                   double *trace, float *key, float *value) {
    try {
        engram::V3Weights w{dm,de,wk,wv,ne,nh,nk,gamma,bias,tau,eps};
        auto t = engram::apply_v3(w,e,h,alpha,valid != 0);
        trace[0] = t.logit;
        trace[1] = t.probability;
        trace[2] = t.gate;
        std::copy(t.key.begin(),t.key.end(),key);
        std::copy(t.value.begin(),t.value.end(),value);
        return 0;
    } catch (const std::exception &) { return 1; }
}
"""


def compile_cpu(directory):
    lib = Path(directory) / "v3.so"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3",
                    "-ffp-contract=off", "-shared", "-fPIC", "-I",
                    str(Path(__file__).resolve().parent), "-x", "c++", "-", "-o", str(lib)],
                   input=BRIDGE, text=True, check=True)
    fn = ct.CDLL(str(lib)).run
    f = np.ctypeslib.ndpointer(np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
    b = np.ctypeslib.ndpointer(np.uint16, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    d = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [ct.c_int, ct.c_int, b, b, f, f, f, *([ct.c_float]*4),
                   f, f, ct.c_float, ct.c_int, d, f, f]
    fn.restype = ct.c_int
    return fn


def load(path):
    with path.open("rb") as stream:
        info = verify(stream)
        stream.seek(0)
        header, base = read_header(stream)
        require((info["d_model"], info["d_engram"]) == (6656, 6144), "Wrong model")

        def tensor(name, dtype):
            item = header["layer1.engram_graft." + name]
            require(item["dtype"] == ("BF16" if dtype == "<u2" else "F32"), name)
            return np.memmap(stream, dtype=dtype, mode="r", shape=tuple(item["shape"]),
                             offset=base + item["data_offsets"][0])

        return dict(wk=tensor("w_key.weight", "<u2"), wv=tensor("w_val.weight", "<u2"),
                    ne=tensor("norm_e.weight", "<f4"), nh=tensor("norm_h.weight", "<f4"),
                    nk=tensor("norm_k.weight", "<f4"), gamma=tensor("gamma", "<f4")[0],
                    bias=tensor("gate_bias", "<f4")[0], tau=np.float32(info["tau"]),
                    eps=np.float32(header["__metadata__"].get("eps", "1e-5")))


def synthetic():
    rng = np.random.default_rng(41)

    def bf():
        return (rng.standard_normal((64, 128)).astype("f4").view("u4") >> 16).astype("u2")

    return dict(wk=bf(), wv=bf(), ne=np.ones(128, "f4"), nh=np.ones(64, "f4"),
                nk=np.ones(64, "f4"), gamma=np.float32(.406), bias=np.float32(.036),
                tau=np.float32(.4), eps=np.float32(1e-5))


def rms(x, eps):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64)) + float(eps))


def project(w, e):
    x = (e.astype("f8") / rms(e, w["eps"]) * w["ne"]).astype("f4").astype("f8")

    def mm(matrix):
        # Bound temporary memory even for the full 6656 x 6144 matrices.
        result = np.empty(len(matrix), "f8")
        for i in range(0, len(matrix), 128):
            block = (matrix[i:i+128].astype("u4") << 16).view("f4")
            result[i:i+128] = np.einsum("ij,j->i", block, x, dtype=np.float64)
        return result

    k = mm(w["wk"])
    v = (mm(w["wv"]) * float(w["gamma"])).astype("f4")
    return k, v


def compare(fn, label, w, e, h, kv, alpha=1., valid=True):
    dm, de = w["wk"].shape
    require(w["wv"].shape == (dm, de) and e.shape == w["ne"].shape == (de,) and
            h.shape == w["nh"].shape == w["nk"].shape == (dm,), "Invalid buffers")
    out = h.copy()
    trace = np.zeros(3)
    key, value = np.zeros_like(h), np.zeros_like(h)
    status = fn(dm, de, w["wk"], w["wv"], w["ne"], w["nh"], w["nk"],
                w["gamma"], w["bias"], w["tau"], w["eps"], e, out, alpha,
                valid, trace, key, value)
    require(status == 0, "C++ failed: " + label)
    require(np.all(np.isfinite(out)), "Nonfinite residual")
    if alpha == 0 or not valid:
        require(not trace.any() and not key.any() and not value.any(), "Bypass evaluated")
    else:
        k, v = kv
        np.testing.assert_allclose(key, k.astype("f4"), rtol=2e-6, atol=1e-6)
        np.testing.assert_allclose(value, v, rtol=2e-6, atol=1e-6)
        hn = h.astype("f8") * w["nh"] / rms(h, w["eps"])
        kn = k.astype("f4").astype("f8") * w["nk"] / rms(k, w["eps"])
        z = np.dot(hn, kn) / np.sqrt(dm) + float(w["bias"])
        prob = np.exp(-np.logaddexp(0., -z))
        gate = max(0., prob - float(w["tau"]))
        np.testing.assert_allclose(trace, [z, prob, gate], rtol=1e-8, atol=1e-9)
        expected = (h.astype("f8") + float(np.float32(alpha))*gate*v.astype("f8")).astype("f4")
        np.testing.assert_allclose(out, expected, rtol=2e-6, atol=1e-6)
    if trace[2] == 0:
        require(h.tobytes() == out.tobytes(), "Closed gate modified input")
    print(f"PASS {label}: z={trace[0]:.7g} p={trace[1]:.7g} gate={trace[2]:.7g} "
          f"delta_L2={np.linalg.norm(out-h):.7g}")
    return out, trace[2]


def exercise(fn, w, e, small):
    kv = project(w, e)
    aligned = (kv[0] * w["nh"] * w["nk"]).astype("f4")
    require(np.any(aligned), "Degenerate synthetic probe")
    h = aligned.copy()
    h[0] = -0.
    compare(fn, "alpha=0", w, e, h, kv, alpha=0)
    compare(fn, "invalid", w, e, h, kv, valid=False)
    active, g = compare(fn, "aligned", w, e, aligned, kv)
    require(g > 0 and np.any(active != aligned), "No active update")
    _, g = compare(fn, "opposite", w, e, -aligned, kv)
    require(g == 0, "Expected closed gate")
    compare(fn, "half alpha", w, e, np.zeros_like(h), kv, alpha=.5)
    # Exercise a nonzero, unaligned state and a fractional update.
    probe = np.random.default_rng(77).standard_normal(len(h)).astype("f4")
    compare(fn, "unaligned", w, e, probe, kv, alpha=.75)
    if small:
        for delta in (-1e-5, 0., 1e-5):
            cfg = dict(w, tau=np.float32(.5), bias=np.float32(delta))
            _, g = compare(fn, "threshold", cfg, e, np.zeros_like(h), kv)
            require((g > 0) == (delta > 0), "Threshold error")


def vector(path, dim):
    require(path.stat().st_size == 4*dim, f"Expected {dim} float32 values in {path}")
    x = np.fromfile(path, dtype="<f4")
    require(np.isfinite(x).all(), "Nonfinite input")
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path,
                        default=Path("models/engram/muse_engram_l1_graft_v3.safetensors"))
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--engram", type=Path, help="6144 little-endian float32")
    parser.add_argument("--hidden", type=Path, help="6656 float32 after Muse layer 0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--alpha", type=float, default=1.)
    a = parser.parse_args()
    if a.self_test and (a.engram or a.hidden or a.output):
        parser.error("Use --self-test alone")
    if (a.hidden and not a.engram) or (a.output and not a.hidden):
        parser.error("--output requires --hidden and --engram")
    if not np.isfinite(a.alpha) or abs(a.alpha) > float(np.finfo("f4").max) or (a.alpha != 1 and not a.hidden):
        parser.error("Use a finite --alpha with --hidden")
    with tempfile.TemporaryDirectory() as work:
        fn = compile_cpu(work)
        w = synthetic() if a.self_test else load(a.adapter)
        dm, de = w["wk"].shape
        print(f"dm={dm} de={de} gamma={w['gamma']:.9g} bias={w['bias']:.9g} "
              f"tau={w['tau']:.6g} eps={w['eps']:.6g}")
        e = vector(a.engram, de) if a.engram else np.random.default_rng(42).standard_normal(de).astype("f4")
        if a.hidden:
            h = vector(a.hidden, dm)
            out, _ = compare(fn, "provided residual", w, e, h, project(w, e), a.alpha)
            if a.output:
                with a.output.open("xb") as f:
                    f.write(out.astype("<f4").tobytes())
        else:
            print("Synthetic hidden probes. Engram:", "file" if a.engram else "synthetic")
            exercise(fn, w, e, a.self_test)


if __name__ == "__main__":
    main()
