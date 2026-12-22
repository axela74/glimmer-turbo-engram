"""Cross-check donor indexing with C++17 and a stateless Python reference."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import tempfile

from build_l1 import indices, make_plan, require, ROWS

DRIVER = r"""
#include "l1_indices.hpp"
#include <iostream>
int main() {
    engram::L1History state;
    engram::L1History::Rows primes;
    engram::L1History::Factors mult;
    for (auto &p : primes) if (!(std::cin >> p)) return 1;
    for (auto &m : mult) if (!(std::cin >> m)) return 1;
    int id;
    while (std::cin >> id) {
        for (auto row : state.step(id, primes, mult)) std::cout << row << ' ';
        std::cout << '\n';
    }
}
"""


def reference(plan, seq, pos):
    # Rebuild the suffix from scratch. Stop at a boundary or masked token.
    terms = []
    blocked = False
    for shift, factor in enumerate(plan["multipliers"]):
        blocked = blocked or pos < shift or seq[pos-shift] == -1
        terms.append((2 if blocked else plan["token_map"][seq[pos-shift]]) * factor)
    a, b, c, d = terms
    mixed = (a ^ b, a ^ b ^ c, a ^ b ^ c ^ d)
    primes = plan["primes"]
    return [sum(primes[:i]) + mixed[i//8] % p for i, p in enumerate(primes)]


def check(root):
    tok, plan = make_plan(root)
    saved = json.loads((root / "engram-L1.json").read_bytes())
    for key in ("token_map", "multipliers", "primes", "pad_id", "rows"):
        require(saved[key] == plan[key], "Stale plan: " + key)
    require(plan["pad_id"] == 2, "Unexpected compressed padding")
    rng = random.Random(41)
    seq = [0, 1, 2, 129279, -1, -1]
    for text in ("Città di Roma", "e\u0301 È\t  a\r\n", "中文🐈", "SELECT id FROM t;"):
        seq.extend(tok.encode(text, add_special_tokens=False).ids)
        seq.append(-1)
    seq.extend(rng.randrange(129280) for _ in range(4096))
    mapped = [-1 if i == -1 else plan["token_map"][i] for i in seq]
    payload = [*plan["primes"], *plan["multipliers"], *mapped]
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work) / "check"
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2",
                        "-I", str(Path(__file__).resolve().parent), "-x", "c++", "-",
                        "-o", str(exe)], input=DRIVER, text=True, check=True)
        lines = subprocess.check_output([exe], input=" ".join(map(str, payload)),
                                        text=True).splitlines()
    require(len(lines) == len(seq), "Missing C++ rows")
    for pos, result in enumerate(indices(plan, seq)):
        require(result == reference(plan, seq, pos) == list(map(int, lines[pos].split())),
                f"Mismatch at position {pos}")
        require(len(result) == 24 and 0 <= min(result) <= max(result) < ROWS, "Bad row")
    for invalid in (-2, 129280):
        try:
            next(indices(plan, [invalid]))
        except ValueError:
            continue
        raise AssertionError("Invalid donor token accepted")
    print(f"PASS: {len(seq)} positions, {len(seq)*24} matching L1 indices")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("models/engram/deepseek"))
    check(parser.parse_args().dir)
