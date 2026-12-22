# Flash 1214 L1 lookup on Linux

Run from the fork root using Python 3.10+, tokenizers 0.23.3 and g++ with C++17.
Use --dir on each command if the donor directory differs from models/engram/deepseek.
The three local JSON files are required. No GPU or network is used.

```bash
# Safe during download. Uses synthetic rows in a temporary sparse Linux file.
python3 engram/lookup.py --self-test

# After wget finishes, refresh the plan, then check the default reference vector.
python3 engram/build_l1.py
python3 engram/lookup.py

# Export the last donor token vector, 6144 little-endian float32 values, no header.
python3 engram/lookup.py --text 'La città di Milano' --output /tmp/milano.f32
```

The default phrase is "Città di Roma". Its last token (38710) has a stored
reference digest derived from 24 weight and 24 scale slices of the original
shard 47. For any phrase the last vector is checked against Python after timing.
Size, header and sampled rows do not validate the entire download.
Only the DeepSeek tokenizer is used. Muse retokenization and GPU inference
are outside this benchmark.

## Reproducible reads

```bash
python3 engram/lookup.py --bench --random 1024 --seed 41 --workers 1 --report /tmp/l1-1.json
python3 engram/lookup.py --bench --random 1024 --seed 42 --workers 8 --report /tmp/l1-8.json
python3 engram/lookup.py --bench --file README.md --workers 8
```

Use new report and output names on rerun. Output files are never overwritten.
Random mode samples base donor IDs with replacement. Text mode accepts UTF-8.
Limit 524288 positions. Different seeds reduce overlap between first passes.
For a paired throughput comparison also repeat the same seed with both worker
counts and compare the later passes. Use an idle machine after the download.
Check the mount with `findmnt -T models/engram/deepseek`.

Each pass repeats identical indices. The first is not guaranteed cold, especially
after wget. Subsequent passes can still miss the Linux page cache. No eviction,
O_DIRECT or application row cache. The reader uses POSIX_FADV_RANDOM and two
pread calls per row. Workers run independent vectors in parallel. Each vector
reads 24 rows in order and includes FP8 decoding and assembly. No batching
across heads. The wall timer includes worker startup and a sum of absolute
values to check repeatability. Per-vector percentiles exclude this checksum.
Compilation, tokenization, hashing and Python verification are outside timing.

- vectors/s counts donor positions, not generated Muse tokens/s.
- logical MiB/s counts 6336 payload bytes per vector, not device bandwidth.
- read_bytes is the Linux /proc/self/io delta, -1 if unavailable. Zero is
  consistent with cached reads. Filesystem accounting can vary.
- repeated_rows counts duplicate IDs in a pass, not actual cache hits.
- Percentiles are in microseconds. Use longer inputs for tail measurements.
