# Phase A — V3 inside the Muse prefill graph

This Linux test builds a separate library and executable in build-v3.
The original checkout, server, launch script and model files are unchanged.
Use the patched llama.cpp version in versions.env and the PROBE.md environment.
Stop the GPU server to free VRAM before running the probe.

From the fork root, with the Italian and English captures from probe_l1.py:

```bash
source .venv/bin/activate
bash engram/phase_a/check.sh "$HOME/muse-italia-01/capture.bin" "$HOME/muse-english-01/capture.bin"
```

The SM86 helper looks in llama.cpp, then ../glimmer-turbo/llama.cpp.
Override with MUSE_ROOT=/absolute/path/to/llama.cpp, NVCC or JOBS.
It requires an actual Git checkout at the pinned revision. Use the same
local Glimmer patches as for the original captures. The revision check
does not verify uncommitted patches. Reuse build-v3 only with that checkout.

After compilation, one run with a custom strength or smaller chunks:

```bash
python3 engram/inject_l1.py "$HOME/muse-english-01/capture.bin" --alpha 0.25 --chunk 32 --require-active
```

For a CPU build use a separate directory and executable:

```bash
cmake -S engram/phase_a -B build-v3-cpu -DMUSE_ROOT="$(realpath llama.cpp)" -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-v3-cpu --target muse-v3 -j 4
python3 engram/inject_l1.py "$HOME/muse-italia-01/capture.bin" --cpu --exe build-v3-cpu/bin/muse-v3 --alpha 1
```

## Interpretation

- One saved, single-sequence prompt per invocation. The saved token IDs
  are checked against GGUF pieces. The model recomputes both passes with
  fresh contexts. Saved hidden states are never injected.
- Alpha is required, finite and between 0 and 1. Zero skips the bridge,
  donor, adapter, weights and graph nodes. The test requires bit-identical
  captured residuals and final logits for the two passes.
- For positive alpha, the verified bridge supplies an ordered 6144-vector
  per token before prefill. Invalid tokens get zeros, hence V is zero.
  GGML computes both projections, normalization, sigmoid and threshold.
  The update is added to the block 0 residual before block 1 attention
  normalization and its skip connection. The library uses one thread-local
  binding for one diagnostic context. No serving or concurrent requests.
- BF16 projection weights are expanded losslessly to FP32 for validation.
  Allow about 312 MiB extra for projections plus buffers and temporary
  disk space for weights, rows, hidden states and logits. Temporary data
  can contain private text and weights. Use a private local TMPDIR.
- active_cpu and changed_graph use zero-based positions including BOS.
  The CPU reference uses the freshly computed baseline residual. Closed
  positions must stay unchanged. The per-token L2 error limit is 0.5%
  of the reference update with a 1e-5 denominator floor. This is a probe
  tolerance, not a quality score. Investigate any discrepancy before tuning.
- --require-active also requires at least one active position and a change
  in final logits. The top-1 ID can stay the same. Omit this option when
  testing prompts with no expected activation, such as the short Rome case.
- CUDA mode allocates projection weights on the first GPU. GGML schedules
  graph operations. This is not a GPU kernel placement or performance test.
  The CPU reference and serial lookup are deliberately outside timing.
  There is no generation, KV reuse across runs, DFlash2 or TREE support.
