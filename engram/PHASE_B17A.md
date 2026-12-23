# B1.7A • Does the V3 graph change greedy decoding with a closed gate?

This is a numerical diagnostic for Muse Glimmer 1.5 on SM86. It integrates
the temporary tau override and paired statistics from Claude's null-control
patch. B1.6, its build, its manifest algorithm and its results stay separate.
Use the fork root and the same virtual environment as in B1.6. Finish the
holdout before using the GPU. Do not apply the original B1.6 patch.

## Build and run

The model-free Python tests use mock processes. The C++ test only needs
g++ and the pinned llama.cpp vendor headers. Set MUSE_ROOT if needed.

```bash
source .venv/bin/activate
python3 engram/test_b17a.py
bash engram/phase_17a/build.sh
python3 engram/bench_b17a.py --out ~/muse-b17a-null
python3 engram/bench_b17a.py --report ~/muse-b17a-null
```

The build produces build-v17a/bin/muse-audit. The build directory contains
an instrumented copy of the B1 generator with hooks added by CMake. The
llama.cpp source checkout and build-v3 are left alone. All prompts are built
in. No generated code is executed by the identity audit.

To run a smaller check first, use a separate directory.

```bash
python3 engram/bench_b17a.py --smoke --max-tokens 16 --out ~/muse-b17a-smoke
```

## Interpretation

Default identity mode runs 16 prompts (8 raw QA and 8 B1.6 chat prompts)
in each of two fresh processes. Each prompt uses fresh contexts for greedy
alpha 0 then alpha 1 with the gate forced closed. Each prediction is capped
by a 128-token generation limit. The only modified weight is the threshold
in a disposable export. The prompt, lookup code, graph and trace settings
for the positive-alpha arm match the real control. SMALLOPS_U4 is set to 1.

| Mode | Alpha 0 | Alpha 1 with tau 1 |
|---|---|---|
| 15 | A | B |
| 11 | C | D |

Bit 4 enables the norm/add/norm fusion candidate across the entire engine.
The environment records the allowed optimizations. It does not record kernel
dispatch. Differences confined to mode 15 would support a fusion effect.
Confirm the actual operations with a profiler before assigning causality.
Compare A to B and C to D separately. A and C may differ.

- Read summary.json for both modes. Check missing is empty, both active
  counts are zero and valid prefill rows are present. A positive null gate
  aborts the run. The report shows observed gate counts separately per phase.
- identical_ids counts matches including the sampled end token if present.
  bit_exact_logits requires equal FP32 bytes on the common input path.
  Compare both counts with n. Signed zero can differ with max_abs equal to 0.
- first_token and first_logit are zero-based. The first prediction after
  prefill is step 0. A value of -1 indicates no detected difference.
  When the first predictions differ, that step is included, subsequent
  contexts are excluded. token_pair is in baseline, test order.
- Every step checks all 202048 logits. Nonfinite logits stop the diagnostic.
  About 99 MiB host RAM is needed for baseline logits at 128 steps. Only
  metrics, traces, emitted IDs and raw outputs persist. Keep results private.
  Instrumentation adds asymmetric CPU work. Use quality mode for timings.
- A match is evidence for these prompts and this build only. A difference
  in logits can exist without a changed greedy token. Repeat any divergent
  trial in a fresh directory to check reproducibility.

Append --resume to the identical command to rerun missing pairs. Use a
fresh directory if the executable, configuration or inputs have changed.
File checks include resolved paths, sizes and nanosecond mtimes of model,
executable, adapter, donor, tokenizer, config and nearby shared objects.
They are not full payload hashes. For supplemental diagnostics use --real
or --shuffled instead of the default --null. Limit to one mode with
--smallops 15 or --smallops 11.

## Optional scored campaigns

Explicit --suite short, holdout or full selects an independent runner over
the frozen B1.6 tasks with the existing build-v3/bin/muse-generate binary.
Default control here is real. Trace and token IDs are always recorded.
This mode executes generated Python. Use the isolated Linux environment
and precautions from PHASE_B16.md. No B1.6 output folder is needed.

```bash
python3 engram/bench_b17a.py --suite short --real --out ~/muse-b17a-real-short
python3 engram/bench_b17a.py --suite short --null --out ~/muse-b17a-null-short
python3 engram/bench_b17a.py --suite short --shuffled --out ~/muse-b17a-shuffled-short
python3 engram/compare_b17a.py ~/muse-b17a-real-short:1 ~/muse-b17a-null-short:1
python3 engram/compare_b17a.py ~/muse-b17a-real-short:1 ~/muse-b17a-shuffled-short:1
```

The comparator also accepts two original B1.6 arms from matching revisions.
Use --partial explicitly for incomplete coverage. Differences are test minus
reference. Gates are in test, reference order and unobserved values are null.
A missing end-token ID prevents an exact token comparison on legacy files.
McNemar uses two-sided exact discordant counts. tokens_pct is the geometric
mean change on pairs passing both arms. mean_delta_s covers all non-error
pairs, correct_delta_s covers jointly passing pairs. Triples show point
estimate, 2.5th and 97.5th bootstrap percentiles (10,000 paired resamples).
Intervals are descriptive, unadjusted for multiple comparisons, and do
not account for related tasks. Exceptionally long outputs may dominate
the time differences.
