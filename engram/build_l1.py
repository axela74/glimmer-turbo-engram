"""Generate the B-Line L1 plan and DeepSeek donor row indices, offline.

Reference: deepseek-ai/DeepSeek-V4.1-Flash-1214, inference/engram.py.
The table layout below is specific to the original 1214 shard 47.
"""
import argparse
import hashlib
import json
from math import isqrt
from pathlib import Path
import struct
import tempfile

from tokenizers import Regex, Tokenizer, normalizers as norm

from check_adapter import require, read_header
from check_donor import local_metadata, PREFIX, ROWS, SHARD
from check_rows import SIZE, OFFSETS, validate

COMPRESSED = 99092
# Seed 10007, PCG64, four int64 draws in [0, (2**63-1)//99092//2), doubled plus one.
# Fixed for L1 so building a plan needs neither NumPy nor torch.
MULT = [76632096046245, 4839876093313, 35959672319349, 73987337458391]
TOKENIZER_SHA = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"


def compressed_ids(tok):
    clean = norm.Sequence([norm.NFKC(), norm.NFD(), norm.StripAccents(),
                           norm.Lowercase(), norm.Replace(Regex(r"[ \t\r\n]+"), " "),
                           norm.Replace(Regex("^ $"), "\ue000"), norm.Strip(),
                           norm.Replace("\ue000", " ")])
    seen, lookup = {}, []
    for i in range(tok.get_vocab_size(with_added_tokens=True)):
        piece = tok.decode([i], skip_special_tokens=False)
        if "\ufffd" in piece:
            key = tok.id_to_token(i)
        else:
            key = clean.normalize_str(piece) or piece
        lookup.append(seen.setdefault(key, len(seen)))
    require(len(lookup) == 129280 and len(seen) == COMPRESSED,
            f"Unexpected vocabulary: {len(lookup)} -> {len(seen)}")
    return lookup


def bucket_sizes():
    # L1 is the first Engram layer. Each head takes the next unused prime.
    sizes = []
    candidate = 16000001
    while len(sizes) < 24:
        if all(candidate % d for d in range(3, isqrt(candidate) + 1, 2)):
            sizes.append(candidate)
        candidate += 2
    require(sum(sizes) == ROWS, "Wrong L1 row count")
    return sizes


def indices(plan, ids):
    """Yield the 24 absolute rows for every donor token. -1 marks a masked token."""
    lookup, pad = plan["token_map"], plan["pad_id"]
    tail = [pad] * 4
    for token in ids:
        require(type(token) is int and -1 <= token < len(lookup), "Invalid donor ID")
        tail = [pad] * 4 if token == -1 else [lookup[token], *tail[:3]]
        products = [a*b for a, b in zip(tail, plan["multipliers"])]
        mixed, start, result = products[0], 0, []
        for j, prime in enumerate(plan["primes"]):
            if j % 8 == 0:
                mixed ^= products[1 + j // 8]
            result.append(start + mixed % prime)
            start += prime
        yield result


def make_plan(root):
    local_metadata(root)
    config = json.loads((root / "config.json").read_bytes())["text_config"]
    require(config["engram_layer_ids"][0] == 1 and config["engram_vocab_size"] == 16000000,
            "Unsupported DeepSeek layout")
    raw = (root / "tokenizer.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TOKENIZER_SHA, "Unexpected 1214 tokenizer SHA256")
    tok = Tokenizer.from_str(raw.decode("utf-8"))
    lookup = compressed_ids(tok)
    fingerprint = hashlib.sha256(struct.pack("<129280I", *lookup)).hexdigest()
    require(fingerprint == "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481",
            "Unexpected compressed map. Check tokenizers version and Unicode normalization.")
    print("Map SHA256 (uint32 LE):", fingerprint)
    shard = (root / SHARD).resolve()
    # Use the known 1214 layout while wget is still running. Check any header
    # already available and never advertise an incomplete local table as ready.
    size = shard.stat().st_size if shard.exists() else 0
    require(size <= SIZE, "Oversized shard")
    if size >= OFFSETS[0]:
        with shard.open("rb") as f:
            # Only the layout is checked here, independently of download progress.
            validate(*read_header(f), SIZE)
        print("Actual bytes on disk:", size, "of", SIZE)
    tensors = {}
    for part, width, dtype, pos in (("weight", 256, "F8_E4M3", OFFSETS[0]),
                                    ("scale", 8, "F8_E8M0", OFFSETS[1])):
        start = pos - OFFSETS[0]
        tensors[PREFIX + part] = dict(dtype=dtype, shape=[ROWS, width],
                                      data_offsets=[start, start + ROWS * width])
    table = dict(path=str(shard), rows=ROWS, header_bytes=OFFSETS[0],
                 size_bytes=SIZE, tensors=tensors, missing=size != SIZE)
    plan = dict(format="ds41-engram-v1", encoding="e4m3_e8m0_32_row264",
                layer_ids=[1], rows=[ROWS], row_bytes=264,
                compressed_vocab_size=COMPRESSED, pad_id=lookup[2],
                token_map=lookup, primes=bucket_sizes(), multipliers=MULT,
                tables_in_place={"1": table}, token_map_sha256=fingerprint)
    return tok, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("models/engram/deepseek"))
    parser.add_argument("--text", default="Città di Roma")
    parser.add_argument("--all", action="store_true", help="Print all positions instead of the last")
    args = parser.parse_args()
    tok, plan = make_plan(args.dir)
    ids = tok.encode(args.text, add_special_tokens=False).ids
    require(ids, "Empty input")
    dest = args.dir / "engram-L1.json"
    with tempfile.NamedTemporaryFile("w", dir=args.dir, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(plan, out, separators=(",", ":"))
            out.close()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    print("Saved", dest, "129280 -> 99092, 24 heads")
    if plan["tables_in_place"]["1"]["missing"]:
        print("Shard absent or partial. Run again after download to enable table access.")
    for i, rows in enumerate(indices(plan, ids)):
        if args.all or i == len(ids) - 1:
            print(f"position={i} donor={ids[i]} rows={rows}")


if __name__ == "__main__":
    main()
