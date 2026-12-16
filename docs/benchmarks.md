# HSTA Verified Benchmarks & Verification Gates

Every measurement below was recorded directly on hardware or CPU reference runs and preserved in the repository's JSON/text gate logs.

---

## 1. CUDA Kernel Suite (`NVIDIA RTX 6000 Ada`, `sm_89`)

- **GPU**: NVIDIA RTX 6000 Ada Generation (`sm_89`, 142 SMs, 44.47 GB VRAM)
- **Software**: PyTorch `2.14.1+cu130`, CUDA `13.0`, Python `3.12.16`
- **Correctness Gates**:
  - `pytest` CUDA parity & gradient suite: **295 passed, 0 failed, 0 skipped** (11.25 s)
  - CUDA `compute-sanitizer`: **PASS**
  - PTX generation (`sm_80` + `sm_89`) + `ptxas -v`: **PASS** (`0 B` spill stores/loads on all 6 kernels)

### Training (`C=256` query rows, Fwd + Bwd) & Single-Query Inference (`C=1`)

Config: `H=2` KV heads, `D=128`, `leaf_size=64`, `fanout=16`; `beams=[4, 8]` ($N \in \{8192, 16384\}$), `[2, 4, 8]` ($32768$), `[4, 4, 8]` ($65536, 131072$).

| Dtype | $N$ | `split_cuda` Fwd+Bwd | `split_ref` Fwd+Bwd | `pages` Fwd+Bwd | `sdpa` Fwd+Bwd | `split_cuda` Peak | `pages` Peak | `split_cuda` `C=1` | `gather` `C=1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` | 8,192 | **1.941 ms** | 4.796 ms | 4.622 ms | 3.023 ms | **27.3 MB** | 358.0 MB | **0.702 ms** | 1.365 ms |
| `bf16` | 16,384 | **1.953 ms** | 4.805 ms | 4.635 ms | 4.094 ms | **60.1 MB** | 383.1 MB | **0.745 ms** | 1.356 ms |
| `bf16` | 32,768 | **2.023 ms** | 5.105 ms | 4.976 ms | 6.610 ms | **98.6 MB** | 422.6 MB | **0.691 ms** | 1.747 ms |
| `bf16` | 65,536 | **1.929 ms** | 5.253 ms | 5.160 ms | skipped | **178.9 MB** | 505.1 MB | **0.700 ms** | 1.754 ms |
| `bf16` | 131,072 | **2.218 ms** | 5.389 ms | 5.463 ms | skipped | **339.0 MB** | 668.0 MB | **0.701 ms** | 1.767 ms |
| `fp16` | 8,192 | **1.940 ms** | 4.751 ms | 4.553 ms | 2.924 ms | **133.4 MB** | 456.7 MB | **0.646 ms** | 1.368 ms |
| `fp16` | 16,384 | **1.947 ms** | 4.794 ms | 4.577 ms | 3.948 ms | **59.5 MB** | 382.5 MB | **0.651 ms** | 1.395 ms |
| `fp16` | 32,768 | **1.921 ms** | 5.172 ms | 4.960 ms | 6.616 ms | **98.6 MB** | 422.6 MB | **0.674 ms** | 1.781 ms |
| `fp16` | 65,536 | **1.939 ms** | 5.223 ms | 5.191 ms | skipped | **178.9 MB** | 505.1 MB | **0.696 ms** | 1.738 ms |
| `fp16` | 131,072 | **2.132 ms** | 5.318 ms | 5.339 ms | skipped | **339.9 MB** | 668.9 MB | **0.702 ms** | 1.761 ms |
| `fp32` | 8,192 | **1.845 ms** | 3.912 ms | 3.759 ms | 4.312 ms | **149.6 MB** | 429.7 MB | **0.615 ms** | 1.305 ms |
| `fp32` | 16,384 | **1.824 ms** | 3.999 ms | 3.818 ms | 7.297 ms | **97.8 MB** | 379.7 MB | **0.617 ms** | 1.322 ms |
| `fp32` | 32,768 | **1.967 ms** | 4.444 ms | 4.321 ms | 13.668 ms | **175.3 MB** | 462.8 MB | **0.633 ms** | 1.691 ms |
| `fp32` | 65,536 | **2.466 ms** | 4.595 ms | 4.525 ms | skipped | **332.2 MB** | 631.2 MB | **0.665 ms** | 1.729 ms |
| `fp32` | 131,072 | **2.918 ms** | 4.798 ms | 4.828 ms | skipped | **646.6 MB** | 949.3 MB | **0.666 ms** | 1.711 ms |

### Theoretical Ops Reduction & `TieredLeafStore` SSD Simulation (`bf16`)

| $N$ | Ops Reduction vs Exact | `tree_meta` VRAM | Leaf Payload | SSD Hit Rate | Reuse Factor | SSD Read / Chunk |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | **14.03×** | 0.394 MB | 8.0 MB | 70.6% | 1.226× | 30.75 MB |
| 16,384 | **27.68×** | 0.787 MB | 16.0 MB | 68.6% | 1.251× | 32.09 MB |
| 32,768 | **53.72×** | 1.579 MB | 32.0 MB | 59.8% | 1.265× | 40.72 MB |
| 65,536 | **101.76×** | 3.158 MB | 64.0 MB | 44.7% | 1.257× | 56.28 MB |
| 131,072 | **202.27×** | 6.316 MB | 128.0 MB | 19.7% | 1.262× | 81.47 MB |

---

## 2. Operator-Level Accuracy & Summary Corrections (`Qwen3.5-0.8B` 16K Real KV Dumps)

Measured across 6 cross-attention layers (`L3, L7, L11, L15, L19, L23`) on real 16K windows (`math_papers` 14,405 tokens, `coding-ui` 16,314 tokens; **17,040 query rows** per variant; `gather` vs `sdpa` max relative difference `1.56e-6`).

### Overall Approximation Error & Normalizer Drift

| Variant | Out Rel Err (Median) | Out Rel Err (Mean) | Out Rel Err (p90) | $\Delta\log Z$ (Median) | $\Delta\log Z$ (p10..p90) | Exact Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `tok:832` (base) | 0.1934 | 0.3383 | 0.9415 | -0.4571 | -0.8513 .. -0.2010 | 830.0 |
| `tok:832 + A` | 0.1455 | 0.3026 | 0.9284 | **-0.2626** | -0.6151 .. -0.0848 | 830.4 |
| `tok:832 + B8` | 0.1907 | 0.3363 | 0.9424 | -0.4571 | -0.8513 .. -0.2010 | 830.0 |
| `tok:832 + AB8` | 0.1293 | 0.2938 | 0.9283 | **-0.2626** | -0.6151 .. -0.0848 | 830.4 |
| `tok:832 + AB16` | **0.1285** | **0.2922** | 0.9283 | **-0.2626** | -0.6151 .. -0.0848 | 830.4 |
| `log:128` (base) | 0.2597 | 0.3937 | 0.9885 | -0.6269 | -1.1470 .. -0.3323 | 383.3 |
| `log:128 + A` | 0.1961 | 0.3523 | 0.9718 | **-0.3604** | -0.8094 .. -0.1229 | 383.4 |
| `log:128 + AB8` | **0.1771** | **0.3406** | 0.9728 | **-0.3604** | -0.8094 .. -0.1229 | 383.4 |

### Per-Layer Median Relative Output Error

| Variant | Layer 3 | Layer 7 | Layer 11 | Layer 15 | Layer 19 | Layer 23 |
|---|---:|---:|---:|---:|---:|---:|
| `tok:832` | 0.1184 | 0.4564 | 0.6426 | 0.4461 | 0.1628 | 0.0293 |
| `tok:832 + A` | 0.0993 | 0.3700 | 0.6222 | 0.3577 | 0.1110 | 0.0208 |
| `tok:832 + AB8` | 0.0662 | **0.3684** | 0.6241 | 0.3556 | 0.1046 | **0.0190** |
| `tok:832 + AB16` | **0.0599** | 0.3695 | **0.6236** | **0.3538** | **0.1044** | 0.0191 |
| `log:128` | 0.1347 | 0.5628 | 0.7268 | 0.6376 | 0.1949 | 0.0379 |
| `log:128 + A` | 0.1179 | 0.4680 | **0.6882** | 0.5477 | 0.1335 | 0.0274 |
| `log:128 + AB8` | **0.0764** | **0.4621** | 0.6910 | **0.5425** | **0.1238** | **0.0244** |

### Budget Sweep & Learned Budgets (`baseline_ca1`, 24,720 query rows across 3 windows)

| Variant | Out Rel Err (Median) | Out Rel Err (Mean) | $\Delta\log Z$ (Median) | Exact Tokens |
|---|---:|---:|---:|---:|
| `tok:256` | 0.2558 | 0.3831 | -0.8827 | 256.0 |
| `auto:0.02` | 0.2481 | 0.3768 | -0.8353 | 319.9 |
| `log:128` / `head:128` (hard) | 0.2419 | 0.3713 | -0.7985 | 383.9 |
| `head:128` (soft $\tau=1$) | 0.2174 | 0.3445 | -0.8825 | 383.9 |
| `auto:0.05` | 0.2113 | 0.3436 | -0.6365 | 768.7 |
| `tok:832` | 0.2076 | 0.3400 | -0.6212 | 831.2 |
| `mass:0.9` | 0.1760 | 0.3029 | -0.4969 | 1,174.2 |
| `tok:2048` | 0.1452 | 0.2560 | -0.4048 | 2,038.0 |

---

## 3. CPU Scaling & Learned Sub-Summaries (`Fix E`)

Measured on CPU (4 threads, `float32`, `H=2` KV heads, `D=Dv=256`, `leaf=64`, `fanout=2`, `512` query rows; forward + backward per step, median of 3):

- At $N = 65{,}536$, `hsta:tok:832`: `pages` runs in **0.36 s** (285 MB live tensors) vs **0.64 s** for `dense` (477 MB) and **0.84 s** for `sdpa` (529 MB).
- At $N = 16{,}384$, `hsta:tok:832`: `sdpa` `0.17 s` / `dense` `0.17 s` / `pages` `0.33 s`.
- On `Fix E` (`m = 4` learned sub-summaries, $N = 16{,}384$, `hsta:tok:832`, 512 rows): `mix_summaries` takes `0.9 s` fwd + `0.3 s` bwd (`110 MB` above baseline); `sdpa` takes `0.67 s` fwd + `0.19 s` bwd baseline vs `1.25 s` fwd + `0.61 s` bwd with learned sub-summaries.
