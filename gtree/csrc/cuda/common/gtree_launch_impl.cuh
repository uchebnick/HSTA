#pragma once

#include <atomic>
#include "gtree_cuda_launch.h"
#include "gtree_traverse_impl.cuh"
#include "gtree_leaf_fwd_impl.cuh"
#include "gtree_leaf_fwd_wmma_impl.cuh"
#include "gtree_leaf_bwd_impl.cuh"

#if defined(TORCH_EXTENSION_NAME)
#include <c10/util/Exception.h>
#else
#ifndef TORCH_CHECK
#include <stdexcept>
#define TORCH_CHECK(cond, ...) do { if (!(cond)) { throw std::runtime_error("gtree CUDA check failed: " #cond); } } while (0)
#endif
#endif

namespace gtree_cuda {

inline size_t traverse_warp_smem_bytes(int32_t max_k, int32_t max_b) {
    size_t flags_bytes = ((static_cast<size_t>(max_k) * 4 + 15) & ~size_t(15));
    return (4 * static_cast<size_t>(max_k) + 2 * static_cast<size_t>(max_b)) * sizeof(float) + flags_bytes;
}

inline int get_cached_optin_smem(int dev) {
    static std::atomic<int> cache[16];
    if (dev >= 0 && dev < 16) {
        int val = cache[dev].load(std::memory_order_relaxed);
        if (val > 0) return val;
    }
    int max_optin_smem = 0;
    cudaError_t err = cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    TORCH_CHECK(err == cudaSuccess, "cudaDeviceGetAttribute(MaxSharedMemoryPerBlockOptin) failed: ", cudaGetErrorString(err));
    if (dev >= 0 && dev < 16 && max_optin_smem > 0) {
        cache[dev].store(max_optin_smem, std::memory_order_relaxed);
    }
    return max_optin_smem;
}

template <typename KernelFn>
inline void ensure_dynamic_smem(KernelFn fn, int dev, size_t smem, std::atomic<int> (&cache)[16]) {
    if (smem <= 48 * 1024) return;
    const int needed = static_cast<int>(smem);
    if (dev >= 0 && dev < 16 && cache[dev].load(std::memory_order_relaxed) >= needed) {
        return;
    }
    cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, needed);
    TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed for smem=", smem, ": ", cudaGetErrorString(err));
    if (dev >= 0 && dev < 16) {
        cache[dev].store(needed, std::memory_order_relaxed);
    }
}

template <typename Traits>
void launch_traverse_arch(
    const void* qh, int32_t q_dtype, const void* qlogit, int32_t ql_dtype,
    const GTreeMetaDesc& meta,
    int32_t C, float scale, int32_t budget_kind, float mass_p, const int32_t* k_hard,
    int32_t jensen_sel, int32_t jensen_log,
    int32_t max_k, int32_t max_b, int32_t T_sum, int32_t T_sets,
    int32_t* out_leaf_ids, uint8_t* out_leaf_act,
    int32_t* out_sum_gids, float* out_sum_logits, uint8_t* out_sum_valid,
    float* out_sum_m, float* out_sum_l, float* out_sum_o,
    int64_t* out_scored, float* out_expected, int32_t* out_sets,
    GTreeKernelCounters* out_counters, cudaStream_t stream
) {
    const int64_t total_rows = static_cast<int64_t>(meta.H) * C;
    if (total_rows <= 0) return;

    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    TORCH_CHECK(err == cudaSuccess, "cudaGetDevice failed: ", cudaGetErrorString(err));
    const int max_optin_smem = get_cached_optin_smem(dev);

    const size_t warp_bytes = traverse_warp_smem_bytes(max_k, max_b);
    const bool d128_fast = (meta.D <= 128 && meta.Dv <= 128 && qlogit == nullptr && jensen_sel == 0 && jensen_log == 0);
    const bool d256_fast = (meta.D <= 256 && meta.Dv <= 256 && qlogit == nullptr);

    // Multi-warp cooperative traversal for low-C / C=1 inference (up to D=256 + Jensen)
    if (d256_fast && total_rows <= 32) {
        const size_t trav_aligned = (warp_bytes + 15) & ~size_t(15);
        const size_t mw_smem = trav_aligned +
            static_cast<size_t>(Traits::TRAV_MW_WARPS * (2 + meta.Dv) + 1 + Traits::TRAV_MW_WARPS) * sizeof(float);
        if (mw_smem <= static_cast<size_t>(max_optin_smem)) {
            const dim3 grid(static_cast<uint32_t>(total_rows));
            const dim3 block(Traits::TRAV_MW_WARPS * WARP_SIZE);
            if (d128_fast) {
                static std::atomic<int> smem_cache_mw[16];
                ensure_dynamic_smem(gtree_traverse_multiwarp_kernel<Traits>, dev, mw_smem, smem_cache_mw);
                gtree_traverse_multiwarp_kernel<Traits><<<grid, block, mw_smem, stream>>>(
                    qh, q_dtype, meta, C, scale, budget_kind, mass_p, k_hard,
                    max_k, max_b, T_sum, T_sets,
                    out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
                    out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets
                );
            } else {
                static std::atomic<int> smem_cache_mw256[16];
                ensure_dynamic_smem(gtree_traverse_multiwarp_d256_kernel<Traits>, dev, mw_smem, smem_cache_mw256);
                gtree_traverse_multiwarp_d256_kernel<Traits><<<grid, block, mw_smem, stream>>>(
                    qh, q_dtype, meta, C, scale, budget_kind, mass_p, k_hard,
                    jensen_sel, jensen_log, max_k, max_b, T_sum, T_sets,
                    out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
                    out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets
                );
            }
            if (out_counters) {
                out_counters->queries_processed = total_rows;
                out_counters->threads_or_warps_used = static_cast<int32_t>(total_rows * Traits::TRAV_MW_WARPS);
                out_counters->smem_bytes_per_block = static_cast<int32_t>(mw_smem);
            }
            return;
        }
    }

    const int32_t candidates[] = {Traits::TRAV_WARPS_PER_CTA, 4, 2, 1};
    int32_t warps_per_cta = 0;
    for (int32_t w : candidates) {
        if (w <= Traits::TRAV_WARPS_PER_CTA &&
            static_cast<size_t>(w) * warp_bytes <= static_cast<size_t>(max_optin_smem)) {
            warps_per_cta = w;
            break;
        }
    }
    TORCH_CHECK(
        warps_per_cta > 0,
        "gtree_traverse_kernel dynamic shared memory (", warp_bytes,
        " bytes for 1 warp, max_k=", max_k, ", max_b=", max_b,
        ") exceeds device max opt-in shared memory (", max_optin_smem, " bytes)"
    );

    const size_t smem = static_cast<size_t>(warps_per_cta) * warp_bytes;
    const int32_t blocks = static_cast<int32_t>((total_rows + warps_per_cta - 1) / warps_per_cta);
    const dim3 grid(blocks);
    const dim3 block(warps_per_cta * WARP_SIZE);

    if (d128_fast) {
        static std::atomic<int> smem_cache_fast[16];
        ensure_dynamic_smem(gtree_traverse_kernel<Traits>, dev, smem, smem_cache_fast);
        gtree_traverse_kernel<Traits><<<grid, block, smem, stream>>>(
            qh, q_dtype, qlogit, ql_dtype, meta, C, scale, budget_kind, mass_p, k_hard,
            jensen_sel, jensen_log, max_k, max_b, T_sum, T_sets,
            out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
            out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets
        );
    } else if (d256_fast) {
        static std::atomic<int> smem_cache_d256[16];
        ensure_dynamic_smem(gtree_traverse_d256_kernel<Traits>, dev, smem, smem_cache_d256);
        gtree_traverse_d256_kernel<Traits><<<grid, block, smem, stream>>>(
            qh, q_dtype, qlogit, ql_dtype, meta, C, scale, budget_kind, mass_p, k_hard,
            jensen_sel, jensen_log, max_k, max_b, T_sum, T_sets,
            out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
            out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets
        );
    } else {
        static std::atomic<int> smem_cache_gen[16];
        ensure_dynamic_smem(gtree_traverse_general_kernel<Traits>, dev, smem, smem_cache_gen);
        gtree_traverse_general_kernel<Traits><<<grid, block, smem, stream>>>(
            qh, q_dtype, qlogit, ql_dtype, meta, C, scale, budget_kind, mass_p, k_hard,
            jensen_sel, jensen_log, max_k, max_b, T_sum, T_sets,
            out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
            out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets
        );
    }

    if (out_counters) {
        out_counters->queries_processed = total_rows;
        out_counters->threads_or_warps_used = blocks * warps_per_cta;
        out_counters->smem_bytes_per_block = static_cast<int32_t>(smem);
    }
}

template <typename Traits>
void launch_leaf_fwd_arch(
    const void* ql, int32_t q_dtype, const GTreeLeafPageDesc& pages,
    const int32_t* leaf_ids, const uint8_t* leaf_act, const float* leaf_bias,
    const float* sum_m, const float* sum_l, const float* sum_o,
    int32_t C, int32_t B, float scale,
    float* out, float* out_lse,
    float* split_part_m, float* split_part_l, float* split_part_o, int32_t split_cap,
    GTreeKernelCounters* out_counters, cudaStream_t stream
) {
    const int64_t total_rows = static_cast<int64_t>(pages.H) * C;
    if (total_rows <= 0) return;

    const bool d128_ok = (pages.D <= 128 && pages.Dv <= 128);
    const bool d256_ok = (pages.D <= 256 && pages.Dv <= 256);
    const int32_t total_toks = B * pages.leaf_size;

    // Two-stage Split-Leaf Parallelism for low-C / C=1 inference (up to D, Dv <= 256)
    if (d256_ok && total_rows <= 64 && split_cap > 1 && total_toks >= 128 &&
        split_part_m != nullptr && split_part_l != nullptr && split_part_o != nullptr) {
        const int32_t max_by_toks = (total_toks + 31) / 32;
        const int32_t target_splits = static_cast<int32_t>((128 + total_rows - 1) / total_rows);
        int32_t num_splits = target_splits;
        if (num_splits > max_by_toks) num_splits = max_by_toks;
        if (num_splits > split_cap)   num_splits = split_cap;
        if (num_splits > 32)          num_splits = 32;

        if (num_splits >= 2) {
            const size_t split_smem =
                static_cast<size_t>(Traits::SPLIT_WARPS_PER_CTA) * (2 + static_cast<size_t>(pages.Dv)) * sizeof(float);
            const dim3 grid1(static_cast<uint32_t>(num_splits), static_cast<uint32_t>(total_rows));
            const dim3 block1(Traits::SPLIT_WARPS_PER_CTA * WARP_SIZE);
            if (d128_ok) {
                gtree_leaf_fwd_split_kernel<Traits><<<grid1, block1, split_smem, stream>>>(
                    ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, C, B, num_splits, scale,
                    split_part_m, split_part_l, split_part_o
                );
                gtree_leaf_fwd_merge_kernel<Traits><<<dim3(static_cast<uint32_t>(total_rows)), WARP_SIZE, 0, stream>>>(
                    split_part_m, split_part_l, split_part_o,
                    sum_m, sum_l, sum_o,
                    pages.H, C, pages.Dv, num_splits,
                    out, out_lse
                );
            } else {
                gtree_leaf_fwd_split_d256_kernel<Traits><<<grid1, block1, split_smem, stream>>>(
                    ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, C, B, num_splits, scale,
                    split_part_m, split_part_l, split_part_o
                );
                gtree_leaf_fwd_merge_d256_kernel<Traits><<<dim3(static_cast<uint32_t>(total_rows)), WARP_SIZE, 0, stream>>>(
                    split_part_m, split_part_l, split_part_o,
                    sum_m, sum_l, sum_o,
                    pages.H, C, pages.Dv, num_splits,
                    out, out_lse
                );
            }
            if (out_counters) {
                out_counters->queries_processed = total_rows;
                out_counters->leaves_read = total_rows * B;
                out_counters->threads_or_warps_used = static_cast<int32_t>(total_rows * num_splits * Traits::SPLIT_WARPS_PER_CTA);
                out_counters->smem_bytes_per_block = static_cast<int32_t>(split_smem);
            }
            return;
        }
    }

    // Tensor Core (wmma) Leaf-Grouped SMEM-Tiled path (supports D, Dv <= 256 via 2-pass 128-dim tiling)
    if (d256_ok && C >= 16 && (pages.D & 15) == 0 && (pages.Dv & 15) == 0 &&
        (pages.leaf_size & 15) == 0 && pages.leaf_size <= 64 && B <= 32 &&
        q_dtype == pages.key_dtype && pages.key_dtype == pages.val_dtype &&
        (q_dtype == GTREE_F16 || q_dtype == GTREE_BF16) &&
        (pages.L <= 48 || B <= 4)) {
        const size_t k_chunk = (pages.D  <= 128) ? static_cast<size_t>(pages.D)  : 128u;
        const size_t v_chunk = (pages.Dv <= 128) ? static_cast<size_t>(pages.Dv) : 128u;
        const size_t d_pad   = static_cast<size_t>(pages.D) + 8u;
        const size_t k_pad   = k_chunk + 8u;
        const size_t v_pad   = v_chunk + 8u;
        const size_t dv_opad = static_cast<size_t>(pages.Dv) + 4u;
        const size_t elem_bytes = 2u;
        const size_t bias_bytes = (leaf_bias != nullptr) ? (48u * 16u * sizeof(float)) : 0u;
        const size_t wmma_smem =
            (16u * d_pad + 16u * k_pad + 16u * v_pad + 16u * 16u) * elem_bytes
            + (4u * 256u + 16u * dv_opad + 48u + 48u) * sizeof(float)
            + bias_bytes + 48u * sizeof(uint16_t) + 16u + 16u;
        const dim3 grid((static_cast<uint32_t>(C) + 15u) / 16u, static_cast<uint32_t>(pages.H));
        const dim3 block(128);
        if (d128_ok) {
            if (q_dtype == GTREE_F16) {
                gtree_leaf_fwd_wmma_kernel<Traits, __half, 128><<<grid, block, wmma_smem, stream>>>(
                    ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, sum_m, sum_l, sum_o,
                    C, B, scale, out, out_lse
                );
            } else {
                gtree_leaf_fwd_wmma_kernel<Traits, __nv_bfloat16, 128><<<grid, block, wmma_smem, stream>>>(
                    ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, sum_m, sum_l, sum_o,
                    C, B, scale, out, out_lse
                );
            }
        } else {
            if (q_dtype == GTREE_F16) {
                gtree_leaf_fwd_wmma_kernel<Traits, __half, 256><<<grid, block, wmma_smem, stream>>>(
                    ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, sum_m, sum_l, sum_o,
                    C, B, scale, out, out_lse
                );
            } else {
                gtree_leaf_fwd_wmma_kernel<Traits, __nv_bfloat16, 256><<<grid, block, wmma_smem, stream>>>(
                    ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, sum_m, sum_l, sum_o,
                    C, B, scale, out, out_lse
                );
            }
        }
        if (out_counters) {
            out_counters->queries_processed = total_rows;
            out_counters->leaves_read = total_rows * B;
            out_counters->threads_or_warps_used = static_cast<int32_t>(grid.x * grid.y * 4);
            out_counters->smem_bytes_per_block = static_cast<int32_t>(wmma_smem);
        }
        return;
    }

    const int32_t blocks = static_cast<int32_t>((total_rows + Traits::LEAF_WARPS_PER_CTA - 1) / Traits::LEAF_WARPS_PER_CTA);
    const int32_t threads = Traits::LEAF_WARPS_PER_CTA * WARP_SIZE;

    if (d128_ok) {
        gtree_leaf_fwd_kernel<Traits><<<blocks, threads, 0, stream>>>(
            ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, sum_m, sum_l, sum_o, C, B, scale, out, out_lse
        );
    } else if (d256_ok) {
        gtree_leaf_fwd_d256_kernel<Traits><<<blocks, threads, 0, stream>>>(
            ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, sum_m, sum_l, sum_o, C, B, scale, out, out_lse
        );
    } else {
        gtree_leaf_fwd_large_kernel<Traits><<<blocks, threads, 0, stream>>>(
            ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, sum_m, sum_l, sum_o, C, B, scale, out, out_lse
        );
    }
    if (out_counters) {
        out_counters->queries_processed = total_rows;
        out_counters->leaves_read = total_rows * B;
        out_counters->threads_or_warps_used = blocks * Traits::LEAF_WARPS_PER_CTA;
        out_counters->smem_bytes_per_block = 0;
    }
}

template <typename Traits>
void launch_leaf_bwd_arch(
    const float* d_out, const float* d_lse, const void* ql, int32_t q_dtype,
    const float* out, const float* lse,
    const GTreeLeafPageDesc& pages, const GTreeMetaDesc& meta,
    const int32_t* leaf_ids, const uint8_t* leaf_act, const float* leaf_bias,
    const int32_t* sum_gids, const float* sum_logits, const uint8_t* sum_valid,
    int32_t C, int32_t B, int32_t T_sum, float scale,
    int32_t need_d_leaf_bias, int32_t need_d_sum_logits, int32_t jensen_logits,
    float* out_d_ql, float* out_d_leaf_bias, float* out_d_sum_logits,
    GTreeKernelCounters* out_counters, cudaStream_t stream
) {
    const int64_t total_rows = static_cast<int64_t>(pages.H) * C;
    if (total_rows <= 0) return;
    const int32_t blocks = static_cast<int32_t>((total_rows + Traits::BWD_WARPS_PER_CTA - 1) / Traits::BWD_WARPS_PER_CTA);
    const int32_t threads = Traits::BWD_WARPS_PER_CTA * WARP_SIZE;

    const bool fast_d128 = (pages.D <= 128 && pages.Dv <= 128) &&
        !(need_d_sum_logits == 0 && jensen_logits != 0 && meta.var_k != nullptr && meta.radius != nullptr);
    const bool fast_d256 = (pages.D <= 256 && pages.Dv <= 256);

    if (fast_d128) {
        gtree_leaf_bwd_kernel<Traits><<<blocks, threads, 0, stream>>>(
            d_out, d_lse, ql, q_dtype, out, lse, pages, meta, leaf_ids, leaf_act, leaf_bias,
            sum_gids, sum_logits, sum_valid, C, B, T_sum, scale,
            need_d_leaf_bias, need_d_sum_logits, jensen_logits, out_d_ql, out_d_leaf_bias, out_d_sum_logits
        );
    } else if (fast_d256) {
        gtree_leaf_bwd_d256_kernel<Traits><<<blocks, threads, 0, stream>>>(
            d_out, d_lse, ql, q_dtype, out, lse, pages, meta, leaf_ids, leaf_act, leaf_bias,
            sum_gids, sum_logits, sum_valid, C, B, T_sum, scale,
            need_d_leaf_bias, need_d_sum_logits, jensen_logits, out_d_ql, out_d_leaf_bias, out_d_sum_logits
        );
    } else {
        gtree_leaf_bwd_general_kernel<Traits><<<blocks, threads, 0, stream>>>(
            d_out, d_lse, ql, q_dtype, out, lse, pages, meta, leaf_ids, leaf_act, leaf_bias,
            sum_gids, sum_logits, sum_valid, C, B, T_sum, scale,
            need_d_leaf_bias, need_d_sum_logits, jensen_logits, out_d_ql, out_d_leaf_bias, out_d_sum_logits
        );
    }
    if (out_counters) {
        out_counters->queries_processed = total_rows;
        out_counters->threads_or_warps_used = blocks * Traits::BWD_WARPS_PER_CTA;
        out_counters->smem_bytes_per_block = 0;
    }
}

}  // namespace gtree_cuda
