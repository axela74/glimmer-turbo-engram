# B1.7B · Factual recall

Independent questions for Muse Glimmer V3. The dataset, templates and answer keys are local to this benchmark. Results cannot be compared directly to a published accuracy on another question set.

## Run

Use the same patched llama.cpp checkout, model files, complete L1 shard, FP32 projections and Python environment as B1.7A. Run from the repository root with the GPU available.

```bash
source .venv/bin/activate
python3 engram/test_b17b.py
bash engram/phase_17b/build.sh
python3 engram/bench_b17b.py --suite smoke --null --out ~/muse-b17b-smoke
python3 engram/bench_b17b.py --suite short --out ~/muse-b17b-short
python3 engram/bench_b17b.py --suite full --out ~/muse-b17b-full
```

The build produces a separate build-v17b/bin/muse-recall. It checks the teacher scoring arithmetic before compiling the GPU executable. A source change that invalidates a B1 instrumentation anchor stops configuration. SMALLOPS=11 and SMALLOPS_U4=1 are set by the launcher. Default settings use 8 lookup workers, chunk 128, greedy decoding and a cap of 32 generated tokens. No server or DFlash is needed.

| Suite | Raw | Additional chat | Completions | Forced scores |
|---|---:|---:|---:|---:|
| smoke | 4 | 4 | 40 | 40 |
| short | 40 | 8 | 240 | 240 |
| holdout | 260 | 52 | 1560 | 1560 |
| full | 300 | 60 | 1800 | 1800 |

The table uses five arms. Each prompt gets base, alpha 0.25, 0.5 and 1 in rotating order, then shuffled hash at alpha 1 in a separate process. The optional --null adds a sixth arm at alpha 1 with threshold 1 in another process. Smoke with --null therefore produces 48 paired records. Check null against base for identical IDs and zero active gates. B1.7A remains the bit-exact logit audit. Timing across separate batches can depend on the OS page cache.

The full set contains 120 English general knowledge, 60 Italian general knowledge, 60 graphics and programming API (CAD), and 60 systems and database (ICT) questions. Short is nested in full, smoke in short. If tuning on short, use holdout for evaluation. Never pool short with full as independent evidence. For an exhaustive paired comparison use --chat-all on both campaigns. This gives 400 records on short and 3000 on full. Use --raw-only to skip chat. Inspect the selection without weights using --suite full --list.

```bash
python3 engram/bench_b17b.py --suite full --chat-all --out ~/muse-b17b-paired
python3 engram/bench_b17b.py --suite full --chat-all --out ~/muse-b17b-paired --resume
python3 engram/bench_b17b.py --report ~/muse-b17b-paired
```

Start in a new directory. Repeat the same options with --resume after interruption. The launcher checks the manifest, code revision and input stamps. Each record is saved after both passes. Reporting on a partial directory lists missing pairs. Inspect engine.log on failure. Keep the results directory for auditing.

## Protocol

* Raw uses `Question: {question}\nAnswer:` and one leading space in the canonical target.
* Chat uses the B1 Muse template with medium effort by default, prefilling ` to=user<|message|>` after the assistant header. This measures a direct reply without a free reasoning phase. It does not simulate an agent conversation. The target starts at the message boundary.
* Greedy runs first. A fresh context and token window score the first canonical answer only, without EOS. The first prediction follows the prompt. For N target tokens only N−1 gold tokens are fed back. The program checks joint tokenization at the boundary, prefill gate counts and first-step agreement. It uses full-vocabulary logits with FP64 log-sum-exp. Rank ties favor smaller IDs.
* The generated answer can use aliases. The teacher score is sensitive to the spelling, leading space and tokenization of the canonical form. Inspect same_gold_ids when comparing formats. Compare each arm to its own baseline within each format first.

## Reading the results

Start with raw/a100-base and raw/a100-shuffled in summary.json. A negative delta_answer_nats means more probability assigned to the reference. A positive prefix delta_pp means more answers started correctly. Preselect a primary contrast before inspecting the holdout. Other contrasts are exploratory.

* results/*.json stores the greedy text, IDs, timings, gate traces and teacher IDs, per-token NLL, rank and top ID. scores.csv flattens the main scores. The prompt, gold answers and settings are in manifest.json.
* arms reports token-weighted NLL in nats, exp(NLL) on answer tokens only, top-1 and top-5 rates, group breakdowns, output length, stops and gate rates. Times cover greedy generation only. The first-line token count includes leading blank space and the token containing the line break.
* Prefix and entity matches accept aliases and normalize case, accents and whitespace. Entity anywhere can count an incidental mention. Check literal_line for case-sensitive identifiers. F1 uses word and punctuation multisets. A correct prefix may be followed by extra text or a length stop.
* paired uses common question IDs. Binary scores have exact two-sided McNemar tests. Delta arrays give mean test minus reference and a 95% paired percentile bootstrap interval from 3000 question resamples. The mean per-question NLL/token delta gives equal weight to each question. Shared templates can correlate errors. No multiple-testing correction is applied.
* chat-raw comparisons restrict raw to the paired questions. interaction reports (chat arm minus chat base) minus (raw arm minus raw base) on complete quadruples. Inspect matched_raw alongside chat. A positive prefix interaction favors chat and a negative NLL interaction favors chat.
