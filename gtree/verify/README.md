# Formal Verification & PTX Workflow (`gtree/verify/`)

The CUDA kernels in `gtree/csrc/cuda/` are structured specifically for PTX-level formal verification with **TensorLean**:
- **1 warp = 1 query row**, disjoint per-warp shared-memory slices (zero inter-warp races, no cross-warp `__syncthreads` state machines).
- Full-mask (`0xFFFFFFFFu`) warp shuffles with uniform control flow across all 32 lanes.
- Statically bounded tree-depth and candidate loops (guaranteed termination).
- Clean Lean 4 tensor-level specifications in `specs/`.

## 1. Compile Clean PTX & Inspect `ptxas` Register Usage

```bash
bash gtree/verify/build_ptx.sh
```

Generates:
- `gtree/verify/ptx/gtree_kernels_sm80.ptx` (Ampere A100)
- `gtree/verify/ptx/gtree_kernels_sm89.ptx` (Ada RTX 4090 / L40S / 6000 Ada)

Or export PTX directly from Python:
```python
from gtree.backends.cuda_backend import export_ptx
ptx = export_ptx(arch="sm_89")
```

## 2. Check Lean 4 Specifications

```bash
lean gtree/verify/specs/gtree_traverse_spec.lean
lean gtree/verify/specs/gtree_leaf_worker_spec.lean
```

Verifies:
- Data-race freedom (`warp_smem_disjoint`, `output_row_injective`)
- Exact partition completeness (`block1_partition_invariant`)
- Page-table bounds safety (`pageTableValid`)
- Online-softmax + LSE-merge conservation (`exactMergeSpec`)
- Clarke subgradient linearity (`jensen_branch_weights_sum_linear`)
