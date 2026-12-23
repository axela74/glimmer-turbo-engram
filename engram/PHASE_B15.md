# B1.5 — paired Muse / Engram benchmark

Use the B1 environment, pinned checkout and Linux dependencies. Rebuild even
if the standalone generator already works. The C++ worker now streams multiple
jobs in one process. B1 single-prompt generation remains available.

```bash
source .venv/bin/activate
bash engram/phase_b/build.sh
python3 engram/bench15/test_suite.py
python3 engram/bench_b15.py --suite short --out "$HOME/muse-b15-short"
python3 engram/bench_b15.py --suite full --out "$HOME/muse-b15-full"
```

With defaults these are 48 and 320 generations. The 12 short cases are
included in the full suite. Do not pool the scores as independent samples.
The short set is a smoke test. Use --list with --suite to inspect prompts.
Run --cases IT01,SQL01 to override the suite with selected IDs.

| Subject | Prefix | Full | Short |
|---|---|---:|---:|
| Factual recall in Italian | IT | 10 | 2 |
| Factual recall in English | EN | 10 | 2 |
| Science | SC | 10 | 1 |
| Systems and networking | ICT | 10 | 1 |
| Logic and optimization | LG | 10 | 1 |
| Mathematics | MA | 10 | 1 |
| SQLite query writing | SQL | 5 | 1 |
| Python program tracing | PY | 5 | 1 |
| Evidence and abstention | HA | 10 | 2 |

## Protocol

One model load per process, one adapter upload when first needed, separate
contexts, sampler and bridge history per generation. Same prompt and seed
for all alphas. The order rotates and reverses across blocks to distribute
position effects. OS cache, GPU warmup and shared hardware can still
affect timings. The first active alpha can pay for cold donor pages.
Default --alphas 0,0.25,0.5,1 --effort medium --temperature 0 --seed 41
--max-tokens 4096 --chunk 128 --workers 8. The limit includes reasoning.
For stochastic runs set --temperature 1 --top-k 64 --top-p 0.95 and change
--seed across campaigns. Greedy decoding ignores the sampling parameters.
--trace enables gate counts. Keep telemetry settings fixed for comparisons.
--save-raw persists all channels and token IDs, including non-visible text.
Output directories are private. Temporary files include FP32 weights.

## Resume and inspect

```bash
python3 engram/bench_b15.py --suite full --out "$HOME/muse-b15-full" --resume
python3 engram/bench_b15.py --report "$HOME/muse-b15-full"
```

Resume with the same options, executable, data files and suite version.
One JSON record is atomically saved per completed generation. Interrupting
a generation can require repeating that generation. Do not start two
processes in the same directory. The report can be regenerated during a
run. Compare arms only after completion, especially for paired W/L.

- manifest.json stores prompts, reference keys, order, options, source
  fingerprint and file metadata. No answer keys are sent to the model.
- results/ holds extracted text, status, diagnostic notes and timings.
- scores.csv contains per-run metrics. summary.json contains counts,
  paired wins/losses versus zero, case IDs, category scores and rates.
- engine.log contains native diagnostics.

PASS requires a complete answer. LENGTH always fails even if the partial
answer parses. FORMAT and EMPTY indicate an unusable answer. ERROR indicates
a worker or protocol issue and is excluded from paired wins/losses.
The console reports PASS/n and W/L. Ties include failures of both arms.
partial_pct is an auxiliary mean of per-case fractions. Use PASS as the
primary metric. pass_min uses inference wall time only. decode_tps is total
processed decode tokens divided by aggregate decode time. Lookup includes
page-cache hits and conversion. No disk cache flushing is performed.

JSON arrays are checked in order. String matching folds accents, case,
apostrophe style and whitespace. Booleans differ from numbers. A single
Markdown fence is tolerated. The HA group has five unknowns and five
answerable controls. The presidents question requests structured triples
and explicitly excludes the provisional presidency. It is a new fixture
and must not be directly compared with the earlier Markdown prompt.

Python questions ask for the result of supplied code. Generated Python is
never executed. SQL is limited to one SELECT or WITH statement using the
permitted functions in bench15/sqlcheck.py. A time- and memory-limited
subprocess evaluates it on six read-only in-memory databases. Run as an
ordinary user. SQL diagnostics report the first failing database. Partial
SQL credit counts the consecutive fixtures passed before that failure.
A correct SQL query outside the supported subset can need manual review.

This is a fixed local diagnostic suite, not a standardized leaderboard.
Check the answers on changed cases before drawing quality conclusions.
