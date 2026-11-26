#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVCC_BIN="${NVCC:-}"

if [[ -z "${NVCC_BIN}" ]]; then
    if command -v nvcc >/dev/null 2>&1; then
        NVCC_BIN="$(command -v nvcc)"
    elif [[ -x "/home/xxy/CODE/EAI_HW/Hw1/.venv/cuda-toolkit/bin/nvcc" ]]; then
        NVCC_BIN="/home/xxy/CODE/EAI_HW/Hw1/.venv/cuda-toolkit/bin/nvcc"
    elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
        NVCC_BIN="/usr/local/cuda/bin/nvcc"
    fi
fi

if [[ -z "${NVCC_BIN}" || ! -x "${NVCC_BIN}" ]]; then
    echo "Error: nvcc not found. Set NVCC=/path/to/nvcc." >&2
    exit 1
fi

mkdir -p "${ROOT_DIR}/build"
OUT_SO="${ROOT_DIR}/build/librelativity_cuda.so"
SRC_CU="${ROOT_DIR}/src/cuda/relativity_cuda.cu"

echo "Compiling ${SRC_CU} -> ${OUT_SO} using ${NVCC_BIN}..."
"${NVCC_BIN}" -O3 --shared -Xcompiler -fPIC -arch=native "${SRC_CU}" -o "${OUT_SO}"
echo "[PASS] Built ${OUT_SO}"
