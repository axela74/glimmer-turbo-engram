# B1 — standalone Muse generation with FP32 V3

Use the phase A checkout, dependencies and virtual environment on Linux.
Free the card before running the generator. No server, DFlash2, TREE,
vision, tools, multiple sequences or external prefix cache are used.

```bash
source .venv/bin/activate
bash engram/phase_b/build.sh
bash engram/phase_b/smoke.sh "$HOME/muse-b1-01"
python3 engram/generate.py --prompt "Rispondi con il solo risultato di 27 × 43." \
  --alphas 0,0.5,1 --effort medium --temperature 0 --max-tokens 2048 \
  --out "$HOME/muse-b1-chat-01"
```

The build reuses build-v3, the pinned patched llama.cpp and the phase A
SM86 settings. Override MUSE_ROOT, JOBS and NVCC as for phase A. On CPU
build the muse-generate target in the CPU tree and pass --cpu and
--exe build-v3-cpu/bin/muse-generate. PCRE2 development files are required.

The smoke check is specific to the Italian phase A prompt and model.
It expects 80 tokens including BOS, gate positions 1 and 47 for positive
alpha, donor lookups in decode and identical sampled IDs in two greedy
alpha=1 runs. Inspect report.json if a different quantization, template,
backend or nondeterministic kernel breaks these expectations.

## Inputs and comparison

- Use --prompt or --file (UTF-8). The default is the pinned single-user
  template subset with no current date, tools or system override.
  --effort low/medium/high/xhigh changes reasoning strength. --raw uses
  plain continuation with native BOS, ignores effort and treats markers
  literally. The generation limit counts all channels including reasoning.
- --alphas sets the order, accepts repeated values in [0,1] and defaults
  to 0,0.5,1. A zero-only run skips donor files and adapter preparation.
  The main model loads once. Each arm gets a fresh context, Q8_0 KV,
  bridge window and sampler seeded identically. The donor is opened once
  for positive alphas. OS file cache persists, so reverse arm order for
  timing comparisons. No quality grade is inferred from differences.
- Greedy is default. For sampling try --temperature 1 --top-k 64
  --top-p 0.95 --seed 41. The order is top-k, top-p, temperature, draw.
  A common seed cannot guarantee identical sampling across backends.
- --chunk 128, --workers 8 and --max-tokens 1024 are defaults.
  Prompt plus generation must fit 65536 tokens, with at most 32768
  generated. Start small. Lookup parallelism applies to prefill vectors,
  not to the 24 heads of a single generated token. Each token is fed
  back only if another prediction is needed. The last generated token
  at the length cap and the EOG marker are not processed as inputs.

## Results

Use a fresh --out directory. It contains engine.log and report.json.
The report includes the formatted prompt, visible answer, finish reason,
token counts, timings and gate traces. --save-raw also retains all output
channels and IDs. The smoke check enables this flag. Treat the directory
as private. Temporary files include FP32 weights (about 312 MiB), prompt
and all raw output. Use a private local TMPDIR with sufficient space.
Only the final user recipient is extracted in chat mode. A blank answer
can indicate truncation before that recipient or unexpected formatting.

Timing excludes setup, loading, tokenization and report writing. TTFT is
time to first sampled token including non-visible tokens. Decode rate
counts input steps after the first sample. lookup_s includes file-cache
hits, reads, conversion and worker overhead. It is not physical SSD time.
graph_s includes batch setup, synchronization and gate readback.
Gate pairs are [absolute input position, gate before alpha]. Invalid
positions are excluded. --no-trace disables telemetry for timing runs.
common_prefix_tokens and same_ids compare all generated channels to the
first zero arm, excluding EOG. same_answer compares nonempty extracted
answers. A length finish can still contain partial output.
