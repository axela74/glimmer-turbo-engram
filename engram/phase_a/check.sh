#!/usr/bin/env bash
# Standalone SM86 build and A/B checks. No checkout edits, downloads or server.
set -euo pipefail
cd "$(dirname "$0")/../.."
if (( $# == 0 )); then
    echo "Usage: bash engram/phase_a/check.sh /path/to/capture.bin [...]" >&2
    exit 2
fi
for file in "$@"; do
    [[ -s "$file" ]] || { echo "Missing capture $file" >&2; exit 1; }
done
root=${MUSE_ROOT:-llama.cpp}
if [[ ! -f "$root/src/models/muse-glimmer.cpp" && -z ${MUSE_ROOT:-} ]]; then
    root=../glimmer-turbo/llama.cpp
fi
root=$(realpath "$root")
pin=$(sed -n 's/^LLAMA_COMMIT=//p' versions.env)
if [[ ! -f "$root/src/models/muse-glimmer.cpp" || -z "$pin" ||
      $(git -C "$root" rev-parse HEAD) != "$pin" ]]; then
    echo "Set MUSE_ROOT to the patched llama.cpp checkout at $pin" >&2
    exit 1
fi
nvcc=${NVCC:-$(command -v nvcc || true)}
for path in /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc; do
    if [[ -z "$nvcc" && -x "$path" ]]; then nvcc=$path; fi
done
[[ -x "$nvcc" ]] || { echo 'Set NVCC to the CUDA compiler path' >&2; exit 1; }
cmake -S engram/phase_a -B build-v3 -DMUSE_ROOT="$root" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER="$nvcc"
cmake --build build-v3 --target muse-v3 -j "${JOBS:-4}"
for file in "$@"; do
    echo "Checking $file"
    python3 engram/inject_l1.py "$file" --alpha 0
    for a in 0.5 1; do
        python3 engram/inject_l1.py "$file" --alpha "$a" --require-active
    done
done
