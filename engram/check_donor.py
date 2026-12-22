#!/usr/bin/env python3
"""Check DeepSeek Flash 1214 L1 metadata. Never download a complete shard."""
import argparse
import io
import json
from pathlib import Path
import re
import sys
import urllib.request

from check_adapter import read_header, require

BASE = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/"
SHARD = "model-00047-of-00048.safetensors"
PREFIX = "layers.1.engram.embed."
LIMIT = 65536
ROWS = 384006168


def local_metadata(root):
    def load(name):
        with (root / name).open(encoding="utf-8") as f:
            return json.load(f)

    config = load("config.json")
    text = config.get("text_config", config)
    require(1 in text.get("engram_layer_ids", []), "Missing layer 1 in text_config")
    i = text["engram_layer_ids"].index(1)
    require(text["engram_num_embeddings"][i] == ROWS, "Unexpected row count")
    for field, expected in [("head_dim", 256), ("n_heads", 8), ("max_ngram_size", 4),
                            ("compressed_vocab_size", 99092), ("pad_token_id", 2)]:
        require(text.get("engram_" + field) == expected, "Unexpected " + field)
    index = load("model.safetensors.index.json")["weight_map"]
    for part in ("weight", "scale"):
        require(index.get(PREFIX + part) == SHARD, "Unexpected shard for " + part)
    vocab = load("tokenizer.json")["model"]["vocab"]
    require(isinstance(vocab, dict) and vocab, "Missing tokenizer vocabulary")
    print("Local JSON OK. Base vocabulary entries:", len(vocab))
    print("L1:", SHARD, "rows:", ROWS, "table bytes:", ROWS * 264)


def remote_header():
    request = urllib.request.Request(BASE + SHARD, headers={
        "Range": f"bytes=0-{LIMIT-1}", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(request, timeout=30) as response:
        require(response.status == 206, f"HTTP {response.status}: partial response required")
        match = re.fullmatch(r"bytes 0-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        require(match and int(match[1]) == LIMIT - 1, "Invalid Content-Range")
        data = response.read(LIMIT)
        require(len(data) == LIMIT, "Truncated range")
        return (*read_header(io.BytesIO(data)), int(match[2]))


def check_rows(header, offset, size):
    spans = []
    for part, cols, dtype in [("weight", 256, "F8_E4M3"), ("scale", 8, "F8_E8M0")]:
        t = header[PREFIX + part]
        print(part, t)
        require(t["shape"] == [ROWS, cols], "Unexpected shape for " + part)
        require(t["dtype"] == dtype, "Unexpected dtype for " + part)
        start, end = t["data_offsets"]
        require(0 <= start < end <= size - offset and end - start == ROWS * cols,
                "Invalid offsets for " + part)
        spans.append((start, end))
        print(part, "absolute byte offset:", offset + start)
    spans.sort()
    require(spans[0][1] <= spans[1][0], "Overlapping L1 tensors")
    print("L1 header OK. Shard bytes:", size, "(payload not verified)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("models/engram/deepseek"))
    parser.add_argument("--remote", action="store_true", help="Request only the first 64 KiB")
    args = parser.parse_args()
    local_metadata(args.dir)
    path = args.dir / SHARD
    if args.remote:
        check_rows(*remote_header())
    elif path.is_file():
        with path.open("rb") as f:
            check_rows(*read_header(f), path.stat().st_size)
    else:
        print("No local shard. Use --remote to inspect the header.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        sys.exit(f"Donor check failed: {exc}")
