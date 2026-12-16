# HSTA Architecture & Two-Block Split Execution Engine

HSTA decouples sublinear tree traversal from FlashAttention-style leaf execution and storage management so that neither kernel materializes $O(N)$ attention matrices and leaf KV payloads can live either in HBM (`ResidentLeafStore`) or tiered CPU/NVMe storage (`TieredLeafStore`).

## 1. Two-Block Split Dataflow

```text
  Cached K [H, N, D], V [H, N, Dv]
         │  (build_tree / to_leaf_layout: once per context & layer)
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ Leaf-Ordered KV Store [H, L, leaf, D]  (VRAM or CPU/NVMe)    │
  │ PackedTreeMeta (mean_k, mean_v, count, radius, var_k) [H, M] │
  └───────────────┬───────────────────────────────┬──────────────┘
                  │ (always resident in HBM/RAM)  │ (resolved via Stage 1.5)
                  ▼                               ▼
  ┌───────────────────────────────┐   ┌──────────────────────────┐
  │ Block 1: Tree Traversal       │   │ Stage 1.5: LeafStore     │
  │ - Warp-per-row beam search    │   │ - Deduplicate unique     │
  │ - Top-k per level (O(B*F*D))  │──▶│   leaf IDs per chunk     │
  │ - Accumulates online softmax  │   │ - Inverted CSR index     │
  │   summary state (m_s, l_s, o_s)   │ - LRU page table / NVMe  │
  └───────────────┬───────────────┘   └───────────┬──────────────┘
                  │                               │
                  └──────────────┬────────────────┘
                                 ▼
                  ┌──────────────────────────────┐
                  │ Block 2: Leaf Worker         │
                  │ - Tiled online softmax over  │
                  │   active leaf pages          │
                  │ - Exact LSE merge w/ summary │
                  │ - Recomputing bwd (+ dLSE)   │
                  └──────────────────────────────┘
```

### Block 1 (`block1_traverse`): Sublinear Traversal + Summary Accumulation
- Metadata of all tree levels is packed top-down into contiguous arrays in `PackedTreeMeta` (`mean_k`, `mean_v`, `count`, `log_cnt`, `radius`, optional `var_k`). Total node count is $M_{\text{all}} \approx \frac{N}{L} \frac{F}{F-1}$ (for $L=64, F=16$, under $1.7\%$ of $N$).
- Each query row $(h, c)$ maintains an active beam of up to $b_\ell$ candidates per level. At level $\ell$, only children of the previous level's kept beam ($k_c \le b_{\ell-1} \cdot F$) are scored; unselected candidates are folded immediately into a running online-softmax summary accumulator $(m_s, l_s, o_s)$, optionally outputting compact summary candidate IDs/logits when recomputing backward requires summary derivatives.

### Stage 1.5 (`LeafStore`): Deduplication & Tiered Paging
- **`ResidentLeafStore`**: Zero-copy view when `tree` is in leaf layout (`is_contiguous_pages=True`), where each whole leaf $0 \le \ell < \lfloor N/L \rfloor$ is a contiguous `[leaf, D]` slice.
- **`TieredLeafStore`**: Maintains an LRU page cache of size `cache_pages_per_head` in fast memory (`page_table[h, leaf_id] -> slot`). `deduplicate_leaves` computes the sorted unique leaf IDs touched across a query chunk $C$, enabling coalesced reads and quantifying reuse (`total_leaf_refs / unique_leaves`) and hit rate.

### Block 2 (`block2_leaf_fwd` & `block2_leaf_bwd`): Flash-Style Worker & `dLSE` Backward
- **Forward**: Each warp streams the selected leaves of row $(h, c)$ in tiles, computes online softmax $(m_e, l_e, o_e)$ (adding soft leaf gates $\log g_i$ and summary gate biases $\log(1 - g_i)$ when training `head` budgets), and performs an exact log-sum-exp merge with $(m_s, l_s, o_s)$ to produce `(out, lse)`.
- **Backward**: Never stores $[H, C, B_{\text{leaf}}, L]$ attention weights. Instead, it recomputes $p_i = \exp(z_i - \text{lse})$ per leaf tile using `D_row = dot(dO, O) - dLSE` (supporting multi-part hybrid attention where `tree_attend_lse` is merged externally with near-window attention or sink logits).

## 2. Architecture-Dispatched CUDA (`sm_80` / `sm_89`) & C++20 SIMD

- **CUDA (`gtree/csrc/cuda/`)**:
  - `sm_80` (Ampere A100) and `sm_89` (Ada RTX 4090 / L40S / 6000 Ada) traits (`traits_sm80.cuh`, `traits_sm89.cuh`), runtime-dispatched by compute capability (overrideable via `GTREE_FORCE_SM=80|89`).
  - **1 warp = 1 query row**, full-mask (`0xFFFFFFFFu`) warp shuffles, disjoint per-warp shared-memory slices, statically bounded level/candidate loops.
  - Verified `ptxas -v` telemetry (`gpu_kernel_report.md`):
    - `block1_traverse`: `128` regs/thread (`sm_80` & `sm_89`), `0 B` spill stores/loads.
    - `block2_leaf_fwd`: `96` regs/thread (`sm_80` & `sm_89`), `0 B` spill stores/loads.
    - `block2_leaf_bwd`: `128` regs/thread (`sm_80` & `sm_89`), `0 B` spill stores/loads.
- **CPU (`gtree/csrc/cpu/`)**:
  - C++20 SIMD kernels (`gtree_cpu_simd.h`) with ARM64 NEON (`+fp16` on Apple Silicon) and x86_64 AVX2/F16C, compiled lazily via `ctypes` with zero tensor copies.

## 3. Lean 4 Formal PTX Specifications (`gtree/verify/`)

`gtree/verify/specs/` provides Lean 4 tensor-level specifications paired with clean PTX export (`bash gtree/verify/build_ptx.sh` or `export_ptx`):
- `gtree_traverse_spec.lean`: disjointness of per-warp shared memory (`warp_smem_disjoint`) and exact partition completeness (`block1_partition_invariant`: every valid candidate is either expanded or emitted as a summary, never both/neither).
- `gtree_leaf_worker_spec.lean`: injective warp-to-row ownership (`output_row_injective`), SSD page-table bounds safety (`pageTableValid`), exact online-softmax LSE merge conservation, and structural linearity of the Fix A Clarke subgradient (`jensen_branch_weights_sum_linear`).
