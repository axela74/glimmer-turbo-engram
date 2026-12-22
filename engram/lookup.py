"""Engram L1 lookup and buffered Linux pread benchmark. See LOOKUP.md."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from build_l1 import indices, make_plan, require, ROWS, SHARD
from check_rows import OFFSETS, SIZE, reference, synthetic


ROME_ROWS = [984747, 28827801, 34700471, 52275925, 71286521, 85262760,
             100683320, 125759674, 140433656, 144505442, 172870383, 176109921,
             194522276, 215621896, 236137661, 241909346, 263578637, 287216276,
             293169929, 305156506, 324188402, 337296711, 361276788, 373555161]
ROME_SHA = "e2668e8571e99506ddfe020ddbc2d3698e6500f2b5243f5d7e5130a2294a5eba"


def sample(path, ids, get):
    # Only for a throwaway sparse file on Linux. No writes to the model.
    with path.open("xb") as f:
        f.truncate(SIZE)
        for row in sorted(set(ids)):
            for base, width in zip(OFFSETS, (256, 8)):
                f.seek(base + row*width)
                f.write(get(row, width))


def vector_check(path, ids, raw, output, golden):
    values = []
    with path.open("rb") as f:
        for i in ids:
            f.seek(OFFSETS[0] + i*256)
            weights = f.read(256)
            f.seek(OFFSETS[1] + i*8)
            values.extend(reference(weights, f.read(8)))
    require(raw == struct.pack("=6144f", *values), "Vector mismatch")
    little = struct.pack("<6144f", *values)
    digest = hashlib.sha256(little).hexdigest()
    if golden:
        require(ids == ROME_ROWS and digest == ROME_SHA, "Unexpected 1214 reference vector")
        print("PASS Città di Roma reference")
    print("PASS 6144/6144 float32, SHA256 (LE):", digest)
    if output:
        with output.open("xb") as f:
            f.write(little)


def run(args, work):
    tok, plan = make_plan(args.dir)
    if args.self_test:
        path = work / "synthetic"
    else:
        path = args.dir / SHARD
        require(not plan["tables_in_place"]["1"]["missing"],
                "Shard absent or partial. Use --self-test until wget completes.")
    if args.random:
        rng = random.Random(args.seed)
        tokens = [rng.randrange(128000) for _ in range(args.random)]
    else:
        text = args.file.read_text(encoding="utf-8") if args.file else args.text
        tokens = tok.encode(text, add_special_tokens=False).ids
    require(0 < len(tokens) <= 524288, "Expected 1..524288 donor tokens")
    if not args.bench:
        tokens = tokens[-4:]  # enough context to compute the last donor vector
    # For long traces use a 46 MiB bitmap instead of millions of Python ints.
    bitmap = bytearray((ROWS + 7) // 8) if args.bench and len(tokens) > 32768 else None
    unique = set()
    distinct = 0
    for rows in indices(plan, tokens):
        if bitmap is not None:
            for row in rows:
                byte, bit = divmod(row, 8)
                mask = 1 << bit
                if not bitmap[byte] & mask:
                    bitmap[byte] |= mask
                    distinct += 1
        elif args.bench or args.self_test:
            unique.update(rows)
        last = rows
    distinct += len(unique)
    if args.self_test:
        sample(path, unique, synthetic)
    exe = work / "l1_bench"
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-pthread", str(Path(__file__).with_name("l1_bench.cpp")), "-o", str(exe)],
                   check=True)
    data = [*plan["primes"], *plan["multipliers"], *(plan["token_map"][i] for i in tokens)]
    payload = " ".join(map(str, data)).encode()
    workers = min(args.workers, len(tokens))

    def invoke(count):
        return subprocess.check_output([exe, path, str(workers), str(count)], input=payload)

    if args.bench or args.self_test:
        n = len(tokens)
        if args.bench:
            print(f"vectors={n} workers={workers} distinct_rows={distinct} "
                  f"repeated_rows={1-distinct/(24*n):.2%}")
        results = [json.loads(line) for line in invoke(args.passes).splitlines()]
        require(len(results) == args.passes and len({r["sum_abs"] for r in results}) == 1,
                "Inconsistent pass results")
        if args.bench:
            report = dict(vectors=n, workers=workers, distinct_rows=distinct,
                          token_ids_sha256=hashlib.sha256(struct.pack(f"<{n}I", *tokens)).hexdigest(),
                          logical_bytes_per_pass=6336*n, passes=results)
            for r in results:
                rate = n / r["seconds"]
                r.update(vectors_s=rate, rows_s=24*rate, logical_MiB_s=6336*rate/2**20)
                print(f"pass {r['pass']} | {rate:.1f} vectors/s | {24*rate:.0f} rows/s | "
                      f"{r['logical_MiB_s']:.2f} logical MiB/s | p50/p95/p99 (us) "
                      f"{r['p50_us']:.1f}/{r['p95_us']:.1f}/{r['p99_us']:.1f} | "
                      f"read_bytes={r['read_bytes']}")
            if args.report:
                with args.report.open("x") as f:
                    json.dump(report, f, indent=2)
    # Verify only AFTER timing to avoid warming any measured rows.
    print("last donor id:", tokens[-1], "rows:", last)
    golden = not (args.self_test or args.file or args.random) and args.text == "Città di Roma"
    vector_check(path, last, invoke(0), args.output, golden)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path("models/engram/deepseek"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--bench", action="store_true")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--text", default="Città di Roma")
    source.add_argument("--file", type=Path)
    source.add_argument("--random", type=int, metavar="N")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--output", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.random is not None and not (args.bench and 1 <= args.random <= 524288):
        p.error("--random requires --bench and 1..524288 tokens")
    if args.report and not args.bench:
        p.error("--report requires --bench")
    if not (1 <= args.workers <= 32 and 1 <= args.passes <= 20):
        p.error("Expected 1..32 workers and 1..20 passes")
    if args.self_test and args.output:
        p.error("No vector export for synthetic data")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            run(args, Path(tmp))
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        p.exit(1, f"Lookup failed: {e}\n")
