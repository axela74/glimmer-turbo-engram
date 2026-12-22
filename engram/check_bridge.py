"""Check the C++ Muse to DeepSeek bridge against Hugging Face and Python."""
import argparse
import codecs
from pathlib import Path
import random
import subprocess
import tempfile

from muse_vocab import DEFAULT_MODEL, prepare, text_encoder
from build_l1 import indices, require, SHARD
from lookup import ROME_ROWS, vector_check


def expected(raw, donor, plan, commands):
    state = saved = ("", b"")
    tree = []
    for op, parent, token in commands:
        if op == "X":
            state = ("", b"")
            tree.clear()
            continue
        if op == "S":
            saved = state
            continue
        if op == "R":
            state = saved
            tree.clear()
            continue
        if op == "C":
            if parent >= 0:
                state = tree[parent]
            tree.clear()
            continue
        text, pending = tree[parent] if op == "T" and parent >= 0 else state
        piece = raw[token]
        valid = bool(piece)
        if not piece:
            text, pending = "", b""
        else:
            buf = pending + piece
            try:
                new, used = codecs.utf_8_decode(buf, "strict", False)
            except UnicodeDecodeError:
                valid = False
                new, used = codecs.utf_8_decode(buf, "ignore", False)
            pending = buf[used:]
            text = (text + new).encode()[-256:].decode("utf8", "ignore")
        if op == "T":
            tree.append((text, pending))
        else:
            state = (text, pending)
        if not valid or pending:
            yield [0]
            continue
        tail = donor.encode(text, add_special_tokens=False).ids[-4:]
        yield [1, *tail, *list(indices(plan, tail))[-1]]


def check(exe, bundle, raw, donor, plan, commands, extra=()):
    data = "".join(f"{op} {parent} {token}\n" for op, parent, token in commands)
    out = subprocess.check_output([exe, bundle, *extra], input=data, text=True)
    lines = out.splitlines()
    require(len(lines) == sum(op in "LT" for op, _, _ in commands), "Wrong output count")
    result = []
    for i, (line, ref) in enumerate(zip(lines, expected(raw, donor, plan, commands))):
        got = list(map(int, line.split()))
        require(got == ref, f"Mismatch at position {i}: native={got}, reference={ref}")
        result.append(got)
    return result


def linear(ids):
    return [("L", -1, i) for i in ids]


def tests(run, raw, encode):
    one = {b[0]: i for i, b in enumerate(raw) if len(b) == 1}
    def byte_ids(data):
        return [one[b] for b in data]

    cases = ["Città di Roma", "e\u0301,  È\tA\r\n", "中文 カナ 🐈\u200d⬛",
             "SELECT v1, '3.1415926' FROM db;  \n", "<｜User｜> <|EOT|>",
             "a"*300 + "🙂" + "京"*140, "Ciao\x00hermes 1001!"]
    rng = random.Random(41)
    cases.append("".join(rng.choices("é🐈abc XYZ12.\r\n中Δà,🧭_/*' ", k=1200)))
    commands = []
    for text in cases:
        for ids in (encode(text), byte_ids(text.encode())):
            commands += [("X",-1,0)] + linear(ids)
    commands += [("X",-1,0)] + linear(byte_ids(bytes.fromhex("ff ed a0 80 f4 90 80 80 c3 61 62")))
    commands += linear([200000, 200023, 202047]) + linear(byte_ids(b"OK"))
    commands += linear([rng.randrange(200000) for _ in range(512)])
    results = run(commands)
    print("PASS UTF-8, window, controls and BPE:", len(results), "positions")
    prefix = encode("La citt") + [one[195]]
    a, b = one[160], one[169]
    branch = linear(prefix) + [("S",-1,0), ("T",-1,a), ("T",-1,b),
                               ("T",0,one[33]), ("T",1,one[46]), ("C",2,0)]
    follow = linear(encode(" di Roma"))
    actual = run(branch + follow + [("R",-1,0), ("T",-1,a), ("C",-1,0)] + linear([b]))
    require(actual[-len(follow)-2:-2] == run(linear(prefix + [a, one[33]]) + follow)[-len(follow):],
            "Committed branch differs from linear replay")
    require(actual[-1] == run(linear(prefix + [b]))[-1], "Rollback mismatch")
    print("PASS sibling isolation, commit, snapshot and rollback")
    rome = run(linear(encode("Città di Roma")))[-1]
    require(rome[-24:] == ROME_ROWS, "Rome rows mismatch")
    print("PASS Rome 24/24")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--dir", type=Path, default=Path("models/engram/deepseek"))
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path, help="Export last 6144 float32 values")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--text", default="Città di Roma")
    group.add_argument("--ids", help="Actual Muse token IDs, comma separated")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        bundle, exe = Path(work)/"data", Path(work)/"driver"
        with bundle.open("wb") as stream:
            raw, pieces, merges, donor, plan = prepare(args.model, args.dir, stream)
        encoder = text_encoder(pieces, merges)
        def encode(text):
            ids = encoder.encode(text, add_special_tokens=False).ids
            require(b"".join(raw[i] for i in ids) == text.encode(), "Muse byte mismatch")
            return ids

        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3",
                        str(Path(__file__).with_name("bridge_driver.cpp")), "-lpcre2-8",
                        "-o", str(exe)], check=True)
        def run(commands):
            return check(exe, bundle, raw, donor, plan, commands)

        if args.self_test:
            tests(run, raw, encode)
        ids = encode(args.text) if args.ids is None else list(map(int, args.ids.split(",")))
        require(ids and all(0 <= i < len(raw) for i in ids), "Invalid Muse input")
        extra = []
        vf = Path(work)/"vector"
        if args.output:
            require(not plan["tables_in_place"]["1"]["missing"], "Full shard required")
            extra = [args.dir / SHARD, vf]
        results = check(exe, bundle, raw, donor, plan, linear(ids), extra)
        for token, result in zip(ids, results):
            print(f"Muse {token} ->", result[1:-24] if result[0] else "skip")
        last = results[-1]
        if last[0]:
            print("L1 rows:", last[-24:])
        if args.output:
            vector_check(args.dir / SHARD, last[-24:], vf.read_bytes(), args.output,
                         last[-24:] == ROME_ROWS)


if __name__ == "__main__":
    main()
