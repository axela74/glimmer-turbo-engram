# Offline Muse L1 capture and V3 check

Use little-endian Linux, the environment from BRIDGE.md and V3.md, the full
donor shard and a shared libllama built from this fork's patched llama.cpp.
Run from the fork root. Stop the GPU server first if it occupies the card.
The probe loads the target independently, with Q8_0 KV and flash attention,
without a drafter, sampling or a chat template. It never contacts Hermes.

```bash
source .venv/bin/activate
python3 engram/probe_l1.py --baseline --chunk 3 --out "$HOME/muse-roma-01"
python3 engram/probe_l1.py --replay "$HOME/muse-roma-01/capture.bin" --out "$HOME/muse-replay-01"
cmp "$HOME/muse-roma-01/report.json" "$HOME/muse-replay-01/report.json"
```

Use a new private directory each time. The files include recoverable text,
IDs and hidden states. Keep them outside version control. Use --llama PATH
to point to a matching llama.cpp checkout with build/bin/libllama.so.
Use --gpu-layers 0 for CPU capture. Replay only needs CPU, GGUF metadata,
the original donor files, adapter and C++ build tools. Keep the same model
and weights for replay. The binary format does not record their hashes.

The default text is Città di Roma. Expect IDs 200000, 47, 1666, 696, 814,
30429. The bridge skips BOS. For a different prompt pass --text or --file
(UTF-8, up to 65536 bytes and 4096 tokens including native special tokens).
Use --last 1 for a cheaper CPU check of the last valid position.
The reference path reads rows serially and performs two projections per
scored position. It is intended for short tests, not throughput measurement.

The capture uses the input to zero-based block 1 after block 0, before
attention normalization. Each record after the MUSEL101 signature contains
three little-endian int32 fields (position, ID, piece length), raw piece
bytes and 6656 float32 values. The probe checks token pieces, bridge results
and V3 against the existing reference implementations. For the Rome lookup
it also verifies the donor vector digest. --baseline repeats prefill with
extraction disabled, prints the maximum absolute difference in final logits
and fails on a top-1 change. Inspect the difference even if top-1 matches.

report.json records gate values and absolute and relative L2 changes.
The three .f32 files contain the last scored residual, donor vector and
updated residual. A closed gate must preserve the residual bit for bit.
The update is evaluated offline only. It never enters the model graph.
