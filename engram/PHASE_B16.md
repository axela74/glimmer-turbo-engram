# B1.6 • Engram Hard

Run from the root of the fork with the same model, shard, virtual environment and
batch-capable `build-v3/bin/muse-generate` used for B1.5. No C++ rebuild is
needed for a working B1.5 installation. This is single-turn inference with FP32
projections and a fresh context per arm. There is no DFlash or HTTP server.

## Before running

**Generated Python is executed automatically.** Use a disposable Linux VM or
isolated account without credentials, network access or privileges. Use Python
3.11+, SQLite with window functions and libseccomp.so.2. Run as an ordinary
user. The worker starts an isolated interpreter with a clean environment and
temporary directory. A default-deny syscall filter is installed before candidate
execution. Limits include 192 MiB address space, 2 CPU seconds, 5 wall seconds
and 1 MiB output. SQL runs in memory with a read-only authorizer, restricted
functions and a VM instruction budget. These measures reduce risk and can
reject valid but resource-heavy programs. They do not guarantee isolation
against malicious code. Do not disable the filter to bypass a failed preflight.

The checks below need no model. They exercise confinement, all reference
solutions, incorrect controls, truncation handling, ordering and hash permutation.

```bash
python3 engram/test_b16.py
python3 engram/bench_b16.py --suite short --list
```

## Plan

Defaults are greedy decoding, medium effort, seed 41, 8192 generated tokens,
8 lookup workers, chunk 128 and alpha 0, 0.25, 0.5, 1. Each complete block
rotates the position of each arm. Do not change settings within a comparison.
Use fresh output directories. With tracing enabled, compare timings only
against similarly traced experiments.

```bash
python3 engram/bench_b16.py --suite short --trace --out ~/muse-b16-short
python3 engram/bench_b16.py --report ~/muse-b16-short
```

Short contains 24 cases (96 generations). Pick one alpha before looking at
the remaining 96 cases. Example with 0.25, 192 generations per run.

```bash
python3 engram/bench_b16.py --suite holdout --alphas 0,0.25 --trace --out ~/muse-b16-confirm
python3 engram/bench_b16.py --suite holdout --alphas 0,0.25 --trace --shuffled --out ~/muse-b16-control
```

The optional negative control permutes the four L1 rolling hash multipliers
in the temporary bridge only. It preserves the tokenizer and bucket sizes
but changes lookup addresses. Collisions remain possible. This is a custom
control. Check that the zero-alpha arms agree, compare gate activity, then
compare the same cases across real, perturbed and zero-alpha runs. A gain
over zero alone cannot isolate the effect of retrieving the correct rows.

For a descriptive sweep across all four alphas, use the following instead.
The full set includes the short cases. Count each instance once.

```bash
python3 engram/bench_b16.py --suite full --trace --out ~/muse-b16-full
```

Append `--resume` to the exact original command after an interruption.
Use `--cases PY01,DB11,SQL02,OP07` to override suite selection.
Results are saved immediately after grading each generation. Keep the
manifest, results directory, summary.json and scores.csv together. The
manifest includes answer keys, which are kept outside the generation prompts.
Keep output private, especially if using optional raw diagnostics.

## Scoring

- PY (20) and DB (15) ask for code and bug fixes. Every function runs on
  fixed edge cases and 18 generated inputs. All outputs must match.
- SQL (10) checks ordered results against eight databases per query.
- OP (15) uses exhaustive search. Invalid solutions receive zero. A valid
  solution with optimal primary value but wrong tie-break receives 90%.
  Other feasible solutions receive up to 80% depending on the primary gap.
- LG (10) and MA (10) check exact logical and mathematical results.
- API (15) checks case-sensitive names. QA (15) includes seven bilingual
  pairs. HA (10) mixes true and false premises. These are diagnostic groups.
- Numeric integer and float equivalents compare equal. JSON text fields
  outside API use B1.5 normalization. LENGTH scores zero, even if a partial
  answer was emitted. Worker exits and timeouts are recorded in result notes.

Use paired exact passes and regressions versus alpha zero on PY, DB, SQL,
OP, LG and MA as the primary engineering comparison. Inspect partial scores
and truncations separately. Report API and factual diagnostics separately.
The holdout contains related variants of tasks seen during calibration.
It tests new instances, not transfer to unseen task families. Inference time
excludes grading and startup. Cache warmth can influence lookup timings.
