# HSTA: Hierarchical Summary-Tree Attention

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](pyproject.toml)

**HSTA** (**Hierarchical Summary-Tree Attention**, implemented in `hsta` / `gtree`) is a sublinear, exact-partition, end-to-end differentiable tree attention library and CUDA/C++20 kernel engine for long-context Transformers.

Instead of scanning every KV-cache entry on every query or hard-pruning non-selected context tokens, HSTA organizes cached keys and values into a balanced centroid summary tree per layer and KV head, traverses only $O(B \cdot F \cdot \log_F(N/L))$ nodes top-down, attends **exactly** over selected leaf pages, and folds **every** unexpanded subtree back into the softmax via summary nodes — preserving an exact partition of the context and enabling exact recovery (`tree_attend == exact_attention`) when full beams are expanded.

📄 **Technical Paper (arXiv preprint):** [`paper/hsta.pdf`](paper/hsta.pdf) ([LaTeX source](paper/hsta.tex))

---

## Key Features

- **Exact-Partition Hierarchical Attention (`hsta_attend` / `hsta_attend_lse`)**: Every context token contributes **exactly once** to the softmax denominator and output — either directly inside an expanded leaf page or through the summary of its unique unexpanded ancestor.
- **Moment-Matched Far-Field Corrections (`HSTAOpts` Fixes A/B) & Learned Sub-Summaries (Fix E)**:
  - **Fix A (`jensen_logits`, `jensen_select`)**: Clamped second-order Gaussian cumulant mass correction $J_A(q) = \min\big(\tfrac{1}{2}\beta^2 \sum_d q_d^2 \sigma_{A,d}^2,\; \beta \|q\|_2 r_A\big)$ with analytical Clarke subgradients.
  - **Fix B (`vcorr_rank`, `vcorr_min_level`)**: Clamped rank-$r$ value-key cross-covariance correction $\bar{v}_A + \operatorname{clamp}_{\rho_A}(\beta P_A W_A^\top q)$ via randomized SVD and SDPA log-$Z$ probe recovery.
  - **Fix E (`summary_mix`, `mix_summaries`)**: Query-independent, mass-preserving learned sub-summaries per node with exact zero-initialization equivalence.
- **Differentiable Query-Conditioned Adaptive Budgets (`gtree.budget`)**: Supports fixed (`hsta:tok:T`), fractional (`hsta:auto:F`), logarithmic (`hsta:log:B0`), top-$p$ mass-threshold (`hsta:mass:P`), and learned per-(layer, KV-head) budgets (`hsta:head:B0[:N0[:CAP]]`) trained via soft leaf gates, straight-through clamps, and unbiased leaf-request penalties.
- **Two-Block Split CUDA / C++20 SIMD / PyTorch Engine (`split_engine.py`)**:
  - **Block 1 (Sublinear Traversal)**: Warp-per-row beam search over VRAM/RAM-resident `PackedTreeMeta` ($O(N/L)$ footprint), accumulating online softmax summary states $(m_s, l_s, o_s)$ on the fly.
  - **Stage 1.5 (`ResidentLeafStore` / `TieredLeafStore`)**: Deduplicates leaf page IDs per chunk via inverted CSR and manages LRU page tables for SSD/NVMe-tiered KV caches.
  - **Block 2 (Leaf Worker)**: FlashAttention-style tiled online softmax over resident leaf pages + exact LSE merge + recomputing backward (supporting both `dQ` and `dLSE` for hybrid near/far attention).
- **Zero-Spill CUDA (`sm_80` / `sm_89`) & Formal PTX Specs**: Hand-structured warp-per-row CUDA kernels (`0` register spills in `ptxas -v`) paired with Lean 4 tensor-level PTX specifications in [`gtree/verify/`](gtree/verify/).

---

## Installation

```bash
git clone https://github.com/uchebnick/HSTA.git
cd HSTA
pip install -e ".[dev]"
```

Requirements: Python `>= 3.11`, PyTorch `>= 2.4`, NumPy `>= 1.24`.
Optional: C++20 compiler (`g++` / `clang++`) for `split_cpu`, and CUDA toolkit (`nvcc`) for `split_cuda` (compiled lazily on first use).

---

## Quickstart

Both `import hsta` (branded HSTA aliases) and `import gtree` (original symbols) expose the full API:

```python
import torch
import hsta

H, N, D = 2, 4096, 64  # KV heads, context length, head dim
keys = torch.randn(H, N, D)
values = torch.randn(H, N, D)

# Build balanced centroid tree once per context & KV layer (with variance & rank-8 Fix B stats)
tree = hsta.build_tree(keys, values, leaf=64, fanout=16, var=True, vcorr_rank=8)

# Parse budget mode ("hsta:*" and "gtree:*" prefixes are both accepted)
spec = hsta.parse_hsta("hsta:auto:0.1")   # read ~10% of tokens exactly
beams = spec.resolve(tree)

# Query cross-attention (supports autograd, GQA via hsta_cross_attention, and Fix A/B/E opts)
q = torch.randn(H, 32, D, requires_grad=True)
opts = hsta.HSTAOpts(jensen_logits=True, jensen_select=True, vcorr_rank=8)
out, scored, exact, _ = hsta.hsta_attend(q, tree, beams, opts=opts)
out.sum().backward()

print(out.shape, exact.float().mean().item())
```

More runnable examples in [`examples/`](examples/):
- [`examples/quickstart.py`](examples/quickstart.py) — Exact recovery verification (`exact == tree_attend` on full beams) and Fix A/B accuracy vs exact attention.
- [`examples/adaptive_budget.py`](examples/adaptive_budget.py) — End-to-end differentiable training step of a learned `hsta:head:128` budget head with soft leaf gates & `read_penalty`.
- [`examples/tiered_ssd_store.py`](examples/tiered_ssd_store.py) — `TieredLeafStore` LRU page simulation and GPU `analyze_resources` accounting for `sm_89` / `sm_80`.

---

## Read Modes (`parse_hsta` / `parse_gtree`)

| Mode string | Semantics |
|---|---|
| `hsta:b1,...,bD` | Explicit beam width per tree level (top level first, leaves last; `D = tree.depth`). |
| `hsta:auto:FRACTION` | Fixed fraction of context read exactly per row (with `BEAM_FLOOR = 4` upper beams). |
| `hsta:tok:T` | Fixed exact-token budget `~T` independent of context length $N$. |
| `hsta:log:B0[:N0]` | Logarithmic budget $B(N) = B_0 \max(1, \log_2(N / N_0))$ (`N0 = 2048` default). |
| `hsta:mass:P[:CAP]` | Dynamic per-row prefix covering probability mass `P` at every level (capped at `CAP`, default `4096`). |
| `hsta:head:B0[:N0[:CAP]]` | Differentiable learned budget $B(N) \exp(\operatorname{clamp}(w^\top q + b, -\log 4, \log 8))$ per KV head. |

---

## Execution Backends (`impl=`)

| Backend | Device | Best suited for | Notes |
|---|---|---|---|
| `split_cuda` | CUDA (`sm_80`, `sm_89`) | Training & inference up to 131K+ | Sublinear two-block CUDA engine; recomputing backward + `dLSE`; `0` spills |
| `split_cpu` | CPU (AVX2 / NEON) | Multi-threaded CPU serving/eval | Native C++20 SIMD kernels compiled lazily |
| `split_ref` | Any (PyTorch) | Reference / MPS / portability | Pure PyTorch mirror of the two-block split |
| `pages` | Any (PyTorch) | Leaf-layout long-context PyTorch | Reads contiguous leaf pages + supports soft gates / Fix A/B/E |
| `sdpa` | Any (PyTorch) | Moderate $N$ autograd baseline | `F.scaled_dot_product_attention` with additive summary mask |
| `dense` | Any (PyTorch) | Debugging | Single batched matmul + mask baseline |
| `gather` | Any (PyTorch) | Inference without custom ext | Custom-backward row gather |
| `auto` | Any | Default | Selects `sdpa` under autograd, `gather` otherwise |

---

## Verified Benchmark Highlights

All numbers below come directly from verified benchmark runs (no extrapolation):

### GPU Kernel Scaling (`NVIDIA RTX 6000 Ada`, `sm_89`, `bf16`, `C=256` train / `C=1` decode)

| Context $N$ | `split_cuda` Fwd+Bwd | `pages` Fwd+Bwd | `sdpa` Fwd+Bwd | `split_cuda` `C=1` | `gather` `C=1` | Ops Reduction vs Exact |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | **1.941 ms** (27.3 MB) | 4.622 ms (358.0 MB) | 3.023 ms (63.8 MB) | **0.702 ms** | 1.365 ms | **14.03×** |
| 16,384 | **1.953 ms** (60.1 MB) | 4.635 ms (383.1 MB) | 4.094 ms (104.8 MB) | **0.745 ms** | 1.356 ms | **27.68×** |
| 32,768 | **2.023 ms** (98.6 MB) | 4.976 ms (422.6 MB) | 6.610 ms (176.0 MB) | **0.691 ms** | 1.747 ms | **53.72×** |
| 65,536 | **1.929 ms** (178.9 MB) | 5.160 ms (505.1 MB) | skipped (mask size) | **0.700 ms** | 1.754 ms | **101.76×** |
| 131,072 | **2.218 ms** (339.0 MB) | 5.463 ms (668.0 MB) | skipped (mask size) | **0.701 ms** | 1.767 ms | **202.27×** |

- **Latency invariance**: Training fwd+bwd stays nearly flat (`1.941 ms -> 2.218 ms`) and single-query `C=1` decode stays flat at `~0.70 ms` across a **16×** increase in context length (`8K -> 131K`).
- **PTX telemetry & verification**: `295/295` CUDA gate tests + `Compute Sanitizer` PASS + `0 B` local spills across both `sm_80` and `sm_89` kernels + `400/400` CPU unit tests PASS.

### Operator-Level Accuracy (`Qwen3.5-0.8B` 16K real KV dumps, 17,040 query rows)

| Variant (`tok:832`) | Median Rel. Output Error | Mean Rel. Error | Median $\Delta \log Z$ | Exact Tokens / Row |
|---|---:|---:|---:|---:|
| Baseline mean summaries | 0.1934 | 0.3383 | -0.4571 | 830.0 |
| `+A` (clamped Jensen mass) | 0.1455 | 0.3026 | **-0.2626** | 830.4 |
| `+AB8` (Jensen + rank-8 value corr.) | 0.1293 | 0.2938 | **-0.2626** | 830.4 |
| `+AB16` (Jensen + rank-16 value corr.) | **0.1285 (-33.6%)** | **0.2922** | **-0.2626** | 830.4 |

Full tables (including `fp16`/`fp32`, `TieredLeafStore` SSD hit-rates, CPU measurements, and per-layer operator breakdowns) are in [`docs/benchmarks.md`](docs/benchmarks.md).

---

## Repository Structure

```text
HSTA/
├── hsta/                 # Branded top-level API package (HSTATree, HSTAOpts, hsta_attend, ...)
├── gtree/                # Core library & backend implementations
│   ├── tree.py           # Balanced centroid tree builder, splits (keys/qmean/qcov), leaf layout
│   ├── attend.py         # Exact-partition tree_attend / tree_attend_lse, Fixes A/B/E, TreeReplay
│   ├── budget.py         # Dynamic read budgets (mass, log, head), soft leaf gates, STE, penalty
│   ├── mix.py            # Mass-preserving learned sub-summaries (Fix E)
│   ├── spec.py           # Mode string parser ("hsta:*" and "gtree:*")
│   ├── split_engine.py   # Two-block split engine (Block 1 -> Stage 1.5 -> Block 2)
│   ├── leaf_store.py     # ResidentLeafStore, TieredLeafStore (LRU), CSR deduplication
│   ├── resources.py      # GPU memory-hierarchy, occupancy & I/O analytical model (sm_80/sm_89)
│   ├── ssd_eval.py       # Mass recall, cross-pass novelty, Gini locality, SSD stream simulator
│   ├── backends/         # C++20 SIMD CPU & arch-dispatched CUDA loaders
│   ├── csrc/             # Native C++20 (AVX2/NEON) & CUDA (sm_80/sm_89) kernels
│   └── verify/           # Lean 4 tensor-level PTX specifications & PTX export script
├── docs/                 # Architecture, mathematical derivations, and benchmark reference
├── examples/             # Runnable PyTorch examples
├── paper/                # arXiv LaTeX paper (hsta.tex, hsta.pdf) & vector figure generator
└── tests/                # Comprehensive test suite (400+ tests)
```

---

## Citation

If you use **HSTA** in your research, please cite:

```bibtex
@misc{uchebnick2026hsta,
  title={HSTA: Hierarchical Summary-Tree Attention with Differentiable Adaptive Budgets and Moment-Matched Far-Field Corrections},
  author={uchebnick},
  year={2026},
  howpublished={\url{https://github.com/uchebnick/HSTA}}
}
```
