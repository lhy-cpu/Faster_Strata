#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
    cat <<'HELP'
Usage: build.sh <source-dir> <build-dir> [extra CMake arguments...]

Builds the CUDA engine for the RTX 4080 Laptop GPU (sm_89).
Set CUDA_HOME or put nvcc on PATH. Set STRATA_BUILD_JOBS to limit parallel jobs.
Use -DSTRATA_GEOMETRY=flash_next to build for Gyro-S (default: q4_lite).
HELP
}
case "${1:-}" in -h|--help) usage; exit 0 ;; esac
[[ "$#" -ge 2 ]] || { usage >&2; exit 2; }

src="$1"
build_dir="$2"
shift 2
if [[ -n "${CUDA_HOME:-}" ]]; then
    nvcc="$CUDA_HOME/bin/nvcc"
elif nvcc="$(command -v nvcc)"; then
    nvcc="$(realpath -- "$nvcc")"
    CUDA_HOME="$(dirname "$(dirname "$nvcc")")"
else
    CUDA_HOME=/usr/local/cuda
    nvcc="$CUDA_HOME/bin/nvcc"
fi
[[ -x "$nvcc" ]] || { echo "[ERROR] CUDA compiler not found: $nvcc (set CUDA_HOME)" >&2; exit 1; }

export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
jobs=()
if [[ -n "${STRATA_BUILD_JOBS:-}" ]]; then
    jobs=(--parallel "$STRATA_BUILD_JOBS")
fi
cmake -G Ninja -S "$src/engine" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON \
    -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite \
    -DCMAKE_CUDA_COMPILER="$nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" -DCMAKE_CUDA_ARCHITECTURES=89-real "$@"
cmake --build "$build_dir" --target strata ${jobs[@]+"${jobs[@]}"}
ls -la "$build_dir/strata"
