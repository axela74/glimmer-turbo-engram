"""Offline vocabulary preparation for the pinned Glimmer GGUF and Flash 1214."""
import json
from pathlib import Path
import struct
from tokenizers import Tokenizer, Regex, models, pre_tokenizers
from build_l1 import make_plan, require

DEFAULT_MODEL = Path("models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")


def byte_alphabet():
    # GPT-2 byte-to-Unicode mapping, indexed by the original byte.
    kept = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    return [chr(b if b in kept else next(extra)) for b in range(256)]


def read_vocab(path):
    # Only GGUF metadata. Never map or copy the weight payload.
    with path.open("rb") as f:
        def number(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            size = number("Q")
            require(size <= 4 << 20, "Oversized GGUF string")
            return f.read(size).decode("utf8")

        def read(t):
            if t == 8:
                return string()
            if t == 9:
                kind, length = number("I"), number("Q")
                require(kind != 9 and length < 1000000, "Invalid GGUF array")
                return [read(kind) for _ in range(length)]
            require(t < 13, "Unknown GGUF type")
            return number("BbHhIif?..Qqd"[t])

        require(f.read(4) == b"GGUF" and number("I") == 3, "Expected GGUF v3")
        number("Q")
        n = number("Q")
        require(n < 10000, "Invalid GGUF metadata")
        fields = {}
        for _ in range(n):
            key = string()
            fields[key] = read(number("I"))
    require(fields["general.architecture"] == "muse-glimmer" and
            fields["tokenizer.ggml.pre"] == "inkling2" and
            fields["tokenizer.ggml.model"] == "gpt2", "Expected Muse inkling2 GGUF")
    pieces = fields["tokenizer.ggml.tokens"]
    require(len(pieces) == 202048 and fields["tokenizer.ggml.token_type"] ==
            [1]*200000 + [3]*2048, "Unexpected Muse token types")
    reverse = {c: i for i, c in enumerate(byte_alphabet())}
    raw = [bytes(reverse[c] for c in piece) for piece in pieces[:200000]]
    require(len(set(raw)) == 200000 and min(map(len, raw)) > 0, "Bad ordinary tokens")
    return raw + [b""]*2048, pieces, fields["tokenizer.ggml.merges"]


def text_encoder(pieces, merges):
    # Diagnostic plain text only. Inference supplies actual GGUF token IDs.
    bpe = models.BPE(vocab={s: i for i, s in enumerate(pieces[:200000])},
                     merges=[tuple(m.split(" ")) for m in merges], ignore_merges=True)
    tok = Tokenizer(bpe)
    upper = r"(?:(?=[\p{L}\p{M}])[^a-z])"
    lower = r"(?:(?=[\p{L}\p{M}])[^A-Z])"
    pattern = (rf"[^\r\n\p{{L}}\p{{N}}]?(?:{upper}*{lower}+|{upper}+{lower}*)"
               r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pattern), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    return tok


def prepare(model, root, stream):
    raw, pieces, merges = read_vocab(model)
    _, plan = make_plan(root)
    data = json.loads((root / "tokenizer.json").read_bytes())
    # B-Line encode_plain treats literal marker text as ordinary BPE input.
    data["added_tokens"] = []
    donor = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
    vocab = data["model"]["vocab"]
    rules = data["model"]["merges"]
    patterns = data["pre_tokenizer"]["pretokenizers"]
    require(len(rules) == 127741 and len(patterns) == 4, "Unexpected donor BPE")
    stream.write(b"MGL1B001")

    def pack(fmt, *values):
        stream.write(struct.pack("<" + fmt, *values))

    def blob(b):
        pack("I", len(b))
        stream.write(b)

    for b in raw:
        blob(b)
    for split in patterns[:3]:
        blob(split["pattern"]["Regex"].encode())
    pack("256I", *(vocab[c] for c in byte_alphabet()))
    for rule in rules:
        a, b = rule.split(" ")
        pack("III", vocab[a], vocab[b], vocab[a+b])
    pack("129280I", *plan["token_map"])
    pack("24I", *plan["primes"])
    pack("4Q", *plan["multipliers"])
    return raw, pieces, merges, donor, plan
