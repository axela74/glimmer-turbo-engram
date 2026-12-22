# Causal Muse to DeepSeek L1 bridge

Standalone diagnostic on little-endian Linux. Run at the repository root with
the same virtual environment as build_l1.py. Requires g++ with C++17,
PCRE2 8-bit development headers and tokenizers 0.23.3. On openSUSE install
the provider of 'pkgconfig(libpcre2-8)' if needed.

```bash
source .venv/bin/activate
python3 engram/check_bridge.py --self-test --output /tmp/bridge-rome.f32
python3 engram/check_v3.py --engram /tmp/bridge-rome.f32
```

Use a fresh output name. Without --output the shard is optional. The program
needs the three Flash 1214 JSON files and reads only metadata from the target
GGUF specified in versions.env. Override paths with --model and --dir.
Temporary files are removed at exit. No downloads or CUDA calls.

```bash
python3 engram/check_bridge.py --ids 47,1666,696,814,30429
python3 engram/check_bridge.py --text 'La città di Milano è in Lombardia.'
```

Each line shows the last four donor IDs at a Muse boundary, or skip.
Use --ids with actual target token IDs to remove ambiguity about chat
templates, added BOS and pre-tokenization. --text uses a diagnostic plain
text encoder reconstructed from the pinned GGUF. It does not render a chat
template or automatically insert special IDs. Direct llama-server parity
is a separate integration test.

## Components

- muse_vocab.py reads the Inkling2 byte vocabulary, exports normalized
  donor-ID mapping, regexes, BPE merge ranks and bucket parameters to a
  temporary little-endian bundle. It also builds the Python test encoders.
- muse_bridge.hpp loads that bundle once. Share the immutable bridge across
  slots and keep one Window per sequence. Each step consumes an actual Muse
  ID. Invalid IDs raise. Control tokens reset the window. An incomplete
  UTF-8 character delays lookup until valid bytes arrive. Corrupt sequences
  suppress lookup at the affected position. Never read rows for a skipped step.
- The window ends at the current position and retains up to 256 valid bytes.
  Re-encode the entire suffix because BPE boundaries can change. Donor
  markers appearing as literal text are treated as plain bytes. Only the
  last four donor tokens enter L1History. Padding applies at short prefixes.
- Start a fresh BridgeTree per proposal batch. Parent -1 selects the base,
  otherwise the parent must precede the child. Commit the last accepted
  node, or -1 for no change. Copying Window saves pending bytes as well.
  The caller must keep these operations aligned with its KV cache.
- check_bridge.py compares every native result with a Python incremental
  UTF-8 decoder, Hugging Face donor BPE without added-token recognition,
  and Python row calculations. With --output, the C++ driver reads the
  final 24 rows and Python checks all 6144 floats before exclusive export.
  A skipped final token has no vector.

Reference behavior: https://github.com/nxtlvlyt/b-line/tree/v1.5.0-rc1/src/engram_graft
The runtime is independent of SYCL. PCRE2 and Hugging Face Unicode tables
may differ for rare characters. The tests sample this space. No live server
changes, cache persistence or GPU injection are included in this stage.
