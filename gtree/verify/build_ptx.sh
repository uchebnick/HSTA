#!/usr/bin/env bash
# Compiles gtree CUDA kernels to standalone clean PTX for TensorLean verification
# and reports exact register / shared-memory usage from ptxas for sm_80 and sm_89.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CUDA_DIR="${ROOT}/gtree/csrc/cuda"
COMMON_DIR="${ROOT}/gtree/csrc/common"
OUT_DIR="${1:-${ROOT}/gtree/verify/ptx}"
mkdir -p "${OUT_DIR}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found in PATH. Run this script on a CUDA host (sm_80 / sm_89)." >&2
  exit 1
fi

for pair in "sm_80:sm80" "sm_89:sm89"; do
  ARCH="${pair%%:*}"
  SUB="${pair##*:}"
  SRC="${CUDA_DIR}/${SUB}/kernels_${SUB}.cu"
  PTX="${OUT_DIR}/gtree_kernels_${SUB}.ptx"
  CUBIN="${OUT_DIR}/gtree_kernels_${SUB}.cubin"

  echo "=== Compiling PTX for ${ARCH} (${SRC}) ==="
  nvcc -ptx -O3 -arch="${ARCH}" \
    -DGTREE_TENSORLEAN_SPEC=1 \
    -I"${COMMON_DIR}" -I"${CUDA_DIR}" \
    "${SRC}" -o "${PTX}"
  echo "Wrote ${PTX} ($(wc -l < "${PTX}") lines)"

  if command -v ptxas >/dev/null 2>&1; then
    echo "--- ptxas resource usage (${ARCH}) ---"
    ptxas -v -arch="${ARCH}" "${PTX}" -o "${CUBIN}" 2>&1 | sed 's/^/  /'
    rm -f "${CUBIN}"
  fi
done

echo "Done. PTX artifacts are in ${OUT_DIR}"
