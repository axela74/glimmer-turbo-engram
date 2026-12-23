#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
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
mkdir -p build-v17b
g++ -std=c++17 -I"$root/vendor" engram/phase_17b/test.cpp -o build-v17b/test-recall
build-v17b/test-recall
cmake -S engram/phase_17b -B build-v17b -DMUSE_ROOT="$root" -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER="$nvcc"
cmake --build build-v17b --target muse-recall -j "${JOBS:-4}"

