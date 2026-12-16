#pragma once

#include "gtree_cuda_common.cuh"

namespace gtree_cuda {

// Block 2 CUDA Forward Kernel: Tiled Online Softmax over Selected Leaf Pages + Exact LSE Merge.
//
// Features:
//   - Vectorized 64-bit (uint2 for D<=128 FP16/BF16) and 128-bit (uint4 for D=256 FP16/BF16,
//     float4 for FP32) loads in blocked lane layout whenever D, Dv are multiples of 4/8 and aligned.
//   - TK = 2 token mini-tiling per leaf for both D<=128 (REG_ELEMS=4) and D<=256 (REG_ELEMS=8).
//   - Direct FP32 / FP16 / BF16 query loading (zero host cast kernel overhead).
//   - Split-leaf two-stage parallelism for low-C / C=1 inference up to D, Dv <= 256.

template <int REG_ELEMS>
__device__ __forceinline__ int compute_leaf_k_vec_mode(
    const GTreeLeafPageDesc& pages,
    const void* q_row_raw,
    int32_t q_dtype
) {
    if constexpr (REG_ELEMS == 8) {
        const uintptr_t p_or = reinterpret_cast<uintptr_t>(q_row_raw)
            | reinterpret_cast<uintptr_t>(pages.keys_pages)
            | reinterpret_cast<uintptr_t>(pages.keys_flat);
        if (((pages.D | pages.k_pages_head_stride | pages.k_flat_head_stride) & 7) == 0 &&
            (p_or & uintptr_t(15)) == 0) {
            return 2;
        }
    }
    const uintptr_t q_mask = (q_dtype == GTREE_F32) ? uintptr_t(15) : uintptr_t(7);
    const uintptr_t k_mask = (pages.key_dtype == GTREE_F32) ? uintptr_t(15) : uintptr_t(7);
    const uintptr_t kp_or = reinterpret_cast<uintptr_t>(pages.keys_pages)
        | reinterpret_cast<uintptr_t>(pages.keys_flat);
    if (((pages.D | pages.k_pages_head_stride | pages.k_flat_head_stride) & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(q_row_raw) & q_mask) == 0 &&
        (kp_or & k_mask) == 0) {
        return 1;
    }
    return 0;
}

template <int REG_ELEMS>
__device__ __forceinline__ int compute_leaf_v_vec_mode(
    const GTreeLeafPageDesc& pages,
    const void* out_ptr,
    const void* aux_ptr
) {
    if constexpr (REG_ELEMS == 8) {
        const uintptr_t p_or = reinterpret_cast<uintptr_t>(pages.values_pages)
            | reinterpret_cast<uintptr_t>(pages.values_flat)
            | reinterpret_cast<uintptr_t>(out_ptr)
            | reinterpret_cast<uintptr_t>(aux_ptr);
        if (((pages.Dv | pages.v_pages_head_stride | pages.v_flat_head_stride) & 7) == 0 &&
            (p_or & uintptr_t(15)) == 0) {
            return 2;
        }
    }
    const uintptr_t v_mask = (pages.val_dtype == GTREE_F32) ? uintptr_t(15) : uintptr_t(7);
    const uintptr_t vp_or = reinterpret_cast<uintptr_t>(pages.values_pages)
        | reinterpret_cast<uintptr_t>(pages.values_flat);
    const uintptr_t fp_or = reinterpret_cast<uintptr_t>(out_ptr)
        | reinterpret_cast<uintptr_t>(aux_ptr);
    if (((pages.Dv | pages.v_pages_head_stride | pages.v_flat_head_stride) & 3) == 0 &&
        (vp_or & v_mask) == 0 &&
        (fp_or & uintptr_t(15)) == 0) {
        return 1;
    }
    return 0;
}

template <int REG_ELEMS>
__device__ __forceinline__ float dot_qk_reg(
    const float q_reg[REG_ELEMS],
    const void* kp,
    int32_t D,
    int32_t k_dtype,
    int k_vec_mode
) {
    const int lane = threadIdx.x & 31;
    if constexpr (REG_ELEMS == 8) {
        if (k_vec_mode == 2) {
            const int d0 = lane * 8;
            if (d0 >= D) return 0.0f;
            float kv[8];
            load_vec8_f32(kp, d0, k_dtype, kv);
            return (q_reg[0] * kv[0] + q_reg[1] * kv[1] + q_reg[2] * kv[2] + q_reg[3] * kv[3])
                 + (q_reg[4] * kv[4] + q_reg[5] * kv[5] + q_reg[6] * kv[6] + q_reg[7] * kv[7]);
        }
    }
    if (k_vec_mode == 1) {
        float acc = 0.0f;
        #pragma unroll
        for (int g = 0; g < REG_ELEMS / 4; ++g) {
            int d0 = (lane + g * WARP_SIZE) * 4;
            if (d0 < D) {
                float kv[4];
                load_vec4_f32(kp, d0, k_dtype, kv);
                acc += q_reg[g * 4 + 0] * kv[0] + q_reg[g * 4 + 1] * kv[1]
                     + q_reg[g * 4 + 2] * kv[2] + q_reg[g * 4 + 3] * kv[3];
            }
        }
        return acc;
    }
    float acc = 0.0f;
    #pragma unroll
    for (int e = 0; e < REG_ELEMS; ++e) {
        int d = lane + e * WARP_SIZE;
        if (d < D) acc += q_reg[e] * load_elem_f32(kp, d, k_dtype);
    }
    return acc;
}

template <int REG_ELEMS>
__device__ __forceinline__ void accum_v_reg(
    float o_reg[REG_ELEMS],
    float w,
    const void* vp,
    int32_t Dv,
    int32_t v_dtype,
    int v_vec_mode
) {
    const int lane = threadIdx.x & 31;
    if constexpr (REG_ELEMS == 8) {
        if (v_vec_mode == 2) {
            const int d0 = lane * 8;
            if (d0 >= Dv) return;
            float vv[8];
            load_vec8_f32(vp, d0, v_dtype, vv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) o_reg[j] += w * vv[j];
            return;
        }
    }
    if (v_vec_mode == 1) {
        #pragma unroll
        for (int g = 0; g < REG_ELEMS / 4; ++g) {
            int d0 = (lane + g * WARP_SIZE) * 4;
            if (d0 < Dv) {
                float vv[4];
                load_vec4_f32(vp, d0, v_dtype, vv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) o_reg[g * 4 + j] += w * vv[j];
            }
        }
        return;
    }
    #pragma unroll
    for (int e = 0; e < REG_ELEMS; ++e) {
        int d = lane + e * WARP_SIZE;
        if (d < Dv) o_reg[e] += w * load_elem_f32(vp, d, v_dtype);
    }
}

template <int REG_ELEMS>
__device__ __forceinline__ void load_q_regs(
    const void* q_row_raw,
    int32_t q_dtype,
    int32_t D,
    int k_vec_mode,
    float q_reg[REG_ELEMS]
) {
    const int lane = threadIdx.x & 31;
    if constexpr (REG_ELEMS == 8) {
        if (k_vec_mode == 2) {
            const int d0 = lane * 8;
            if (d0 < D) {
                load_vec8_f32(q_row_raw, d0, q_dtype, q_reg);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) q_reg[j] = 0.0f;
            }
            return;
        }
    }
    if (k_vec_mode == 1) {
        #pragma unroll
        for (int g = 0; g < REG_ELEMS / 4; ++g) {
            int d0 = (lane + g * WARP_SIZE) * 4;
            if (d0 < D) {
                float qv[4];
                load_vec4_f32(q_row_raw, d0, q_dtype, qv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) q_reg[g * 4 + j] = qv[j];
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) q_reg[g * 4 + j] = 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int e = 0; e < REG_ELEMS; ++e) {
            int d = lane + e * WARP_SIZE;
            q_reg[e] = (d < D) ? load_elem_f32(q_row_raw, d, q_dtype) : 0.0f;
        }
    }
}

template <int REG_ELEMS, bool ASSUME_IN_REG = true>
__device__ __forceinline__ void leaf_fwd_accum_range(
    const GTreeLeafPageDesc& pages,
    int32_t h,
    int64_t row,
    const float q_reg[REG_ELEMS],
    const float* __restrict__ q_ptr_f32,
    const void*  __restrict__ q_ptr_raw,
    int32_t q_dtype,
    bool q_in_reg_rt,
    int k_vec_mode,
    int v_vec_mode,
    const int32_t* __restrict__ leaf_ids,
    const uint8_t* __restrict__ leaf_act,
    const float*   __restrict__ leaf_bias,
    int32_t B,
    float scale,
    int32_t t_start,
    int32_t t_end,
    float& m_e,
    float& l_e,
    bool& has_e,
    float o_reg[REG_ELEMS],
    float* __restrict__ out_fallback_row,
    bool o_in_reg_rt
) {
    const int lane    = threadIdx.x & 31;
    const int32_t D   = pages.D;
    const int32_t Dv  = pages.Dv;
    const int32_t leaf = pages.leaf_size;
    const int32_t k_dtype = pages.key_dtype;
    const int32_t v_dtype = pages.val_dtype;
    const uint32_t k_row_bytes = static_cast<uint32_t>(D) * dtype_bytes_dev(k_dtype);
    const uint32_t v_row_bytes = static_cast<uint32_t>(Dv) * dtype_bytes_dev(v_dtype);
    const bool use_active = (leaf_act != nullptr && leaf_bias == nullptr);
    const bool q_in_reg = ASSUME_IN_REG ? true : q_in_reg_rt;
    const bool o_in_reg = ASSUME_IN_REG ? true : o_in_reg_rt;

    const int64_t* tok_h    = pages.tok + static_cast<size_t>(h) * pages.L * leaf;
    const int32_t* ids_row  = leaf_ids + row * B;
    const uint8_t* act_row  = use_active ? (leaf_act + row * B) : nullptr;
    const float*   bias_row = leaf_bias ? (leaf_bias + row * B) : nullptr;

    int32_t bi    = (t_start < t_end) ? (t_start / leaf) : B;
    int32_t s_cur = (t_start < t_end) ? (t_start - bi * leaf) : 0;
    int32_t rem   = (t_start < t_end) ? (t_end - t_start) : 0;

    while (rem > 0 && bi < B) {
        int32_t s_hi = s_cur + rem;
        if (s_hi > leaf) s_hi = leaf;
        const int32_t span = s_hi - s_cur;
        rem -= span;

        if (!(use_active && act_row[bi] == 0)) {
            const int32_t lid = ids_row[bi];
            const float lb = bias_row ? bias_row[bi] : 0.0f;
            const int64_t* t_ptr = tok_h + static_cast<size_t>(lid) * leaf;

            const uint8_t* k_base = nullptr;
            const uint8_t* v_base = nullptr;
            const bool contig = resolve_leaf_bases_cmem(
                pages, h, lid, k_row_bytes, v_row_bytes, k_base, v_base
            );

            if (q_in_reg && o_in_reg) {
                int32_t s0 = s_cur;
                for (; s0 + 1 < s_hi; s0 += 2) {
                    const int32_t tid0 = static_cast<int32_t>(__ldg(t_ptr + s0));
                    const int32_t tid1 = static_cast<int32_t>(__ldg(t_ptr + s0 + 1));
                    if (tid0 < 0 && tid1 < 0) continue;

                    const int32_t idx0 = contig ? s0 : tid0;
                    const int32_t idx1 = contig ? (s0 + 1) : tid1;
                    float dot0 = 0.0f;
                    float dot1 = 0.0f;

                    if (tid0 >= 0) {
                        const void* kp0 = k_base + static_cast<size_t>(idx0) * k_row_bytes;
                        dot0 = dot_qk_reg<REG_ELEMS>(q_reg, kp0, D, k_dtype, k_vec_mode);
                    }
                    if (tid1 >= 0) {
                        const void* kp1 = k_base + static_cast<size_t>(idx1) * k_row_bytes;
                        dot1 = dot_qk_reg<REG_ELEMS>(q_reg, kp1, D, k_dtype, k_vec_mode);
                    }

                    const float sc0 = (tid0 >= 0) ? (warp_reduce_sum(dot0) * scale + lb) : NEG_INF;
                    const float sc1 = (tid1 >= 0) ? (warp_reduce_sum(dot1) * scale + lb) : NEG_INF;
                    const float m_tile = fmaxf(sc0, sc1);
                    const float m_new = has_e ? fmaxf(m_e, m_tile) : m_tile;
                    const float alpha = has_e ? expf(m_e - m_new) : 0.0f;
                    m_e = m_new;
                    has_e = true;
                    l_e *= alpha;
                    #pragma unroll
                    for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] *= alpha;

                    if (tid0 >= 0) {
                        const float w0 = expf(sc0 - m_e);
                        l_e += w0;
                        const void* vp0 = v_base + static_cast<size_t>(idx0) * v_row_bytes;
                        accum_v_reg<REG_ELEMS>(o_reg, w0, vp0, Dv, v_dtype, v_vec_mode);
                    }
                    if (tid1 >= 0) {
                        const float w1 = expf(sc1 - m_e);
                        l_e += w1;
                        const void* vp1 = v_base + static_cast<size_t>(idx1) * v_row_bytes;
                        accum_v_reg<REG_ELEMS>(o_reg, w1, vp1, Dv, v_dtype, v_vec_mode);
                    }
                }

                if (s0 < s_hi) {
                    const int32_t tid = static_cast<int32_t>(__ldg(t_ptr + s0));
                    if (tid >= 0) {
                        const int32_t idx_s = contig ? s0 : tid;
                        const void* kp = k_base + static_cast<size_t>(idx_s) * k_row_bytes;
                        const void* vp = v_base + static_cast<size_t>(idx_s) * v_row_bytes;
                        const float dot_part = dot_qk_reg<REG_ELEMS>(q_reg, kp, D, k_dtype, k_vec_mode);
                        const float sc = warp_reduce_sum(dot_part) * scale + lb;
                        float alpha = 1.0f;
                        float w = 1.0f;
                        if (!has_e || sc > m_e) {
                            alpha = has_e ? expf(m_e - sc) : 0.0f;
                            m_e = sc;
                            l_e = l_e * alpha + 1.0f;
                            has_e = true;
                        } else {
                            w = expf(sc - m_e);
                            l_e += w;
                        }
                        #pragma unroll
                        for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] *= alpha;
                        accum_v_reg<REG_ELEMS>(o_reg, w, vp, Dv, v_dtype, v_vec_mode);
                    }
                }
            } else {
                // Arbitrary D/Dv > 256 general fallback
                for (int32_t s = s_cur; s < s_hi; ++s) {
                    const int64_t tid = __ldg(t_ptr + s);
                    if (tid < 0) continue;
                    const int64_t idx_s = contig ? static_cast<int64_t>(s) : tid;
                    const void* kp = k_base + static_cast<size_t>(idx_s) * k_row_bytes;
                    const void* vp = v_base + static_cast<size_t>(idx_s) * v_row_bytes;

                    float dot_part = 0.0f;
                    if (q_in_reg) {
                        dot_part = dot_qk_reg<REG_ELEMS>(q_reg, kp, D, k_dtype, k_vec_mode);
                    } else {
                        for (int d = lane; d < D; d += WARP_SIZE) {
                            float qv = q_ptr_f32 ? q_ptr_f32[d] : load_elem_f32(q_ptr_raw, d, q_dtype);
                            dot_part += qv * load_elem_f32(kp, d, k_dtype);
                        }
                    }
                    const float sc = warp_reduce_sum(dot_part) * scale + lb;

                    float alpha = 1.0f;
                    float w = 1.0f;
                    if (!has_e || sc > m_e) {
                        alpha = has_e ? expf(m_e - sc) : 0.0f;
                        m_e = sc;
                        l_e = l_e * alpha + 1.0f;
                        has_e = true;
                    } else {
                        w = expf(sc - m_e);
                        l_e += w;
                    }

                    if (o_in_reg) {
                        #pragma unroll
                        for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] *= alpha;
                        accum_v_reg<REG_ELEMS>(o_reg, w, vp, Dv, v_dtype, v_vec_mode);
                    } else if (out_fallback_row != nullptr) {
                        for (int d = lane; d < Dv; d += WARP_SIZE) {
                            out_fallback_row[d] = out_fallback_row[d] * alpha + w * load_elem_f32(vp, d, v_dtype);
                        }
                    }
                }
            }
        }

        ++bi;
        s_cur = 0;
    }
}

template <int REG_ELEMS>
__device__ __forceinline__ void leaf_fwd_finalize_row(
    int64_t row,
    int32_t Dv,
    int v_vec_mode,
    bool o_in_reg,
    float m_e,
    float l_e,
    bool has_e,
    const float o_reg[REG_ELEMS],
    const float* __restrict__ sum_m,
    const float* __restrict__ sum_l,
    const float* __restrict__ sum_o,
    float* __restrict__ out,
    float* __restrict__ out_lse
) {
    const int lane = threadIdx.x & 31;
    const float ms = sum_m[row];
    const float ls = sum_l[row];
    const float* os = sum_o + row * Dv;
    const bool has_s = isfinite(ms) && (ls > 0.0f);

    float m_tot = 0.0f;
    if (has_e && has_s)      m_tot = fmaxf(m_e, ms);
    else if (has_e)          m_tot = m_e;
    else if (has_s)          m_tot = ms;

    const float ae = has_e ? expf(m_e - m_tot) : 0.0f;
    const float as = has_s ? expf(ms  - m_tot) : 0.0f;
    const float l_tot = fmaxf(l_e * ae + ls * as, 1e-30f);
    const float inv_l = 1.0f / l_tot;
    const float ce = ae * inv_l;
    const float cs = as * inv_l;

    if (lane == 0) {
        out_lse[row] = m_tot + logf(l_tot);
    }

    float* out_row = out + row * Dv;
    if (o_in_reg) {
        if constexpr (REG_ELEMS == 8) {
            if (v_vec_mode == 2) {
                const int d0 = lane * 8;
                if (d0 < Dv) {
                    float ov[8];
                    load_vec8_fp32(os, d0, ov);
                    float res[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) res[j] = o_reg[j] * ce + ov[j] * cs;
                    store_vec8_fp32(out_row, d0, res);
                }
                return;
            }
        }
        if (v_vec_mode == 1) {
            #pragma unroll
            for (int g = 0; g < REG_ELEMS / 4; ++g) {
                int d0 = (lane + g * WARP_SIZE) * 4;
                if (d0 < Dv) {
                    float ov[4];
                    load_vec4_fp32(os, d0, ov);
                    float res[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        res[j] = o_reg[g * 4 + j] * ce + ov[j] * cs;
                    }
                    store_vec4_fp32(out_row, d0, res);
                }
            }
        } else {
            #pragma unroll
            for (int e = 0; e < REG_ELEMS; ++e) {
                int d = lane + e * WARP_SIZE;
                if (d < Dv) out_row[d] = o_reg[e] * ce + os[d] * cs;
            }
        }
    } else {
        for (int d = lane; d < Dv; d += WARP_SIZE) {
            out_row[d] = out_row[d] * ce + os[d] * cs;
        }
    }
}

// Primary Block 2 Forward Kernel (D, Dv <= 128 fast path; <= 64 regs/thread, 0 spills).
template <typename Traits>
__global__ void __launch_bounds__(Traits::LEAF_WARPS_PER_CTA * WARP_SIZE, Traits::LEAF_MIN_BLOCKS_FWD)
gtree_leaf_fwd_kernel(
    const void* __restrict__ ql,
    int32_t q_dtype,
    GTreeLeafPageDesc pages,
    const int32_t* __restrict__ leaf_ids,
    const uint8_t* __restrict__ leaf_act,
    const float*   __restrict__ leaf_bias,
    const float*   __restrict__ sum_m,
    const float*   __restrict__ sum_l,
    const float*   __restrict__ sum_o,
    int32_t C,
    int32_t B,
    float scale,
    float* __restrict__ out,
    float* __restrict__ out_lse
) {
    constexpr int REG_ELEMS = 4;
    const int warp_id = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * Traits::LEAF_WARPS_PER_CTA + warp_id;
    const int64_t total_rows = static_cast<int64_t>(pages.H) * C;
    if (row >= total_rows) return;

    const int32_t h  = static_cast<int32_t>(row / C);
    const int32_t D  = pages.D;
    const int32_t Dv = pages.Dv;
    const uint8_t* q_row_raw = reinterpret_cast<const uint8_t*>(ql) + row * D * dtype_bytes_dev(q_dtype);
    const int k_vec_mode = compute_leaf_k_vec_mode<REG_ELEMS>(pages, q_row_raw, q_dtype);
    const int v_vec_mode = compute_leaf_v_vec_mode<REG_ELEMS>(pages, out, sum_o);

    float q_reg[REG_ELEMS];
    float o_reg[REG_ELEMS];
    load_q_regs<REG_ELEMS>(q_row_raw, q_dtype, D, k_vec_mode, q_reg);
    #pragma unroll
    for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] = 0.0f;

    float m_e = NEG_INF;
    float l_e = 0.0f;
    bool has_e = false;

    leaf_fwd_accum_range<REG_ELEMS, true>(
        pages, h, row, q_reg, nullptr, q_row_raw, q_dtype, true,
        k_vec_mode, v_vec_mode,
        leaf_ids, leaf_act, leaf_bias, B, scale,
        0, B * pages.leaf_size,
        m_e, l_e, has_e, o_reg, nullptr, true
    );

    leaf_fwd_finalize_row<REG_ELEMS>(
        row, Dv, v_vec_mode, true,
        m_e, l_e, has_e, o_reg,
        sum_m, sum_l, sum_o, out, out_lse
    );
}

// D <= 256 (e.g. Qwen3.5 D=256) Fast Block 2 Forward Kernel:
// Uses 128-bit uint4/float4 loads + TK=2 mini-tiling + tight registers (<= 80-96 regs, 0 spills).
template <typename Traits>
__global__ void __launch_bounds__(Traits::LEAF_WARPS_PER_CTA * WARP_SIZE, Traits::LEAF_MIN_BLOCKS_D256)
gtree_leaf_fwd_d256_kernel(
    const void* __restrict__ ql,
    int32_t q_dtype,
    GTreeLeafPageDesc pages,
    const int32_t* __restrict__ leaf_ids,
    const uint8_t* __restrict__ leaf_act,
    const float*   __restrict__ leaf_bias,
    const float*   __restrict__ sum_m,
    const float*   __restrict__ sum_l,
    const float*   __restrict__ sum_o,
    int32_t C,
    int32_t B,
    float scale,
    float* __restrict__ out,
    float* __restrict__ out_lse
) {
    constexpr int REG_ELEMS = 8;
    const int warp_id = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * Traits::LEAF_WARPS_PER_CTA + warp_id;
    const int64_t total_rows = static_cast<int64_t>(pages.H) * C;
    if (row >= total_rows) return;

    const int32_t h  = static_cast<int32_t>(row / C);
    const int32_t D  = pages.D;
    const int32_t Dv = pages.Dv;
    const uint8_t* q_row_raw = reinterpret_cast<const uint8_t*>(ql) + row * D * dtype_bytes_dev(q_dtype);
    const int k_vec_mode = compute_leaf_k_vec_mode<REG_ELEMS>(pages, q_row_raw, q_dtype);
    const int v_vec_mode = compute_leaf_v_vec_mode<REG_ELEMS>(pages, out, sum_o);

    float q_reg[REG_ELEMS];
    float o_reg[REG_ELEMS];
    load_q_regs<REG_ELEMS>(q_row_raw, q_dtype, D, k_vec_mode, q_reg);
    #pragma unroll
    for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] = 0.0f;

    float m_e = NEG_INF;
    float l_e = 0.0f;
    bool has_e = false;

    leaf_fwd_accum_range<REG_ELEMS, true>(
        pages, h, row, q_reg, nullptr, q_row_raw, q_dtype, true,
        k_vec_mode, v_vec_mode,
        leaf_ids, leaf_act, leaf_bias, B, scale,
        0, B * pages.leaf_size,
        m_e, l_e, has_e, o_reg, nullptr, true
    );

    leaf_fwd_finalize_row<REG_ELEMS>(
        row, Dv, v_vec_mode, true,
        m_e, l_e, has_e, o_reg,
        sum_m, sum_l, sum_o, out, out_lse
    );
}

// General >256 head-dim fallback Block 2 Forward Kernel.
template <typename Traits>
__global__ void __launch_bounds__(Traits::LEAF_WARPS_PER_CTA * WARP_SIZE, Traits::LEAF_MIN_BLOCKS_LARGE)
gtree_leaf_fwd_large_kernel(
    const void* __restrict__ ql,
    int32_t q_dtype,
    GTreeLeafPageDesc pages,
    const int32_t* __restrict__ leaf_ids,
    const uint8_t* __restrict__ leaf_act,
    const float*   __restrict__ leaf_bias,
    const float*   __restrict__ sum_m,
    const float*   __restrict__ sum_l,
    const float*   __restrict__ sum_o,
    int32_t C,
    int32_t B,
    float scale,
    float* __restrict__ out,
    float* __restrict__ out_lse
) {
    constexpr int REG_ELEMS = 8;
    const int lane    = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * Traits::LEAF_WARPS_PER_CTA + warp_id;
    const int64_t total_rows = static_cast<int64_t>(pages.H) * C;
    if (row >= total_rows) return;

    const int32_t h  = static_cast<int32_t>(row / C);
    const int32_t D  = pages.D;
    const int32_t Dv = pages.Dv;
    const bool q_in_reg = (D  <= REG_ELEMS * WARP_SIZE);
    const bool o_in_reg = (Dv <= REG_ELEMS * WARP_SIZE);
    const uint8_t* q_row_raw = reinterpret_cast<const uint8_t*>(ql) + row * D * dtype_bytes_dev(q_dtype);
    const int k_vec_mode = q_in_reg ? compute_leaf_k_vec_mode<REG_ELEMS>(pages, q_row_raw, q_dtype) : 0;
    const int v_vec_mode = o_in_reg ? compute_leaf_v_vec_mode<REG_ELEMS>(pages, out, sum_o) : 0;

    float q_reg[REG_ELEMS];
    float o_reg[REG_ELEMS];
    if (q_in_reg) {
        load_q_regs<REG_ELEMS>(q_row_raw, q_dtype, D, k_vec_mode, q_reg);
    }
    if (o_in_reg) {
        #pragma unroll
        for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] = 0.0f;
    } else {
        float* o_dst = out + row * Dv;
        for (int d = lane; d < Dv; d += WARP_SIZE) o_dst[d] = 0.0f;
    }

    float m_e = NEG_INF;
    float l_e = 0.0f;
    bool has_e = false;

    leaf_fwd_accum_range<REG_ELEMS, false>(
        pages, h, row, q_reg, nullptr, q_row_raw, q_dtype, q_in_reg,
        k_vec_mode, v_vec_mode,
        leaf_ids, leaf_act, leaf_bias, B, scale,
        0, B * pages.leaf_size,
        m_e, l_e, has_e, o_reg, o_in_reg ? nullptr : (out + row * Dv), o_in_reg
    );

    leaf_fwd_finalize_row<REG_ELEMS>(
        row, Dv, v_vec_mode, o_in_reg,
        m_e, l_e, has_e, o_reg,
        sum_m, sum_l, sum_o, out, out_lse
    );
}

template <typename Traits, int REG_ELEMS>
__device__ __forceinline__ void leaf_fwd_split_body(
    const void* __restrict__ ql,
    int32_t q_dtype,
    const GTreeLeafPageDesc& pages,
    const int32_t* __restrict__ leaf_ids,
    const uint8_t* __restrict__ leaf_act,
    const float*   __restrict__ leaf_bias,
    int32_t C,
    int32_t B,
    int32_t num_splits,
    float scale,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o
) {
    constexpr int W = Traits::SPLIT_WARPS_PER_CTA;
    const int lane     = threadIdx.x & 31;
    const int warp_id  = threadIdx.x >> 5;
    const int split_id = blockIdx.x;
    const int64_t row  = static_cast<int64_t>(blockIdx.y);
    const int64_t total_rows = static_cast<int64_t>(pages.H) * C;
    if (row >= total_rows || split_id >= num_splits) return;

    const int32_t h  = static_cast<int32_t>(row / C);
    const int32_t D  = pages.D;
    const int32_t Dv = pages.Dv;

    extern __shared__ float smem_split[];
    float* sm_m = smem_split;
    float* sm_l = sm_m + W;
    float* sm_o = sm_l + W;

    const int64_t out_idx = row * num_splits + split_id;
    float* dst_o = part_o + out_idx * Dv;
    const uint8_t* q_row_raw = reinterpret_cast<const uint8_t*>(ql) + row * D * dtype_bytes_dev(q_dtype);
    const int k_vec_mode = compute_leaf_k_vec_mode<REG_ELEMS>(pages, q_row_raw, q_dtype);
    const int v_vec_mode = compute_leaf_v_vec_mode<REG_ELEMS>(pages, dst_o, sm_o);

    float q_reg[REG_ELEMS];
    float o_reg[REG_ELEMS];
    load_q_regs<REG_ELEMS>(q_row_raw, q_dtype, D, k_vec_mode, q_reg);
    #pragma unroll
    for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] = 0.0f;

    const int32_t total_toks  = B * pages.leaf_size;
    const int32_t total_warps = num_splits * W;
    const int32_t rw          = split_id * W + warp_id;
    const int32_t per_warp    = (total_toks + total_warps - 1) / total_warps;
    const int32_t t_start     = (rw * per_warp < total_toks) ? (rw * per_warp) : total_toks;
    const int32_t t_end       = ((t_start + per_warp) < total_toks) ? (t_start + per_warp) : total_toks;

    float m_e = NEG_INF;
    float l_e = 0.0f;
    bool has_e = false;

    leaf_fwd_accum_range<REG_ELEMS, true>(
        pages, h, row, q_reg, nullptr, q_row_raw, q_dtype, true,
        k_vec_mode, v_vec_mode,
        leaf_ids, leaf_act, leaf_bias, B, scale,
        t_start, t_end,
        m_e, l_e, has_e, o_reg, nullptr, true
    );

    if (lane == 0) {
        sm_m[warp_id] = has_e ? m_e : NEG_INF;
        sm_l[warp_id] = has_e ? l_e : 0.0f;
    }
    float* sm_o_w = sm_o + warp_id * Dv;
    if constexpr (REG_ELEMS == 8) {
        if (v_vec_mode == 2) {
            const int d0 = lane * 8;
            if (d0 < Dv) store_vec8_fp32(sm_o_w, d0, o_reg);
        } else if (v_vec_mode == 1) {
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                int d0 = (lane + g * WARP_SIZE) * 4;
                if (d0 < Dv) store_vec4_fp32(sm_o_w, d0, &o_reg[g * 4]);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < REG_ELEMS; ++e) {
                int d = lane + e * WARP_SIZE;
                if (d < Dv) sm_o_w[d] = o_reg[e];
            }
        }
    } else {
        if (v_vec_mode == 1) {
            const int d0 = lane * 4;
            if (d0 < Dv) store_vec4_fp32(sm_o_w, d0, o_reg);
        } else {
            #pragma unroll
            for (int e = 0; e < REG_ELEMS; ++e) {
                int d = lane + e * WARP_SIZE;
                if (d < Dv) sm_o_w[d] = o_reg[e];
            }
        }
    }
    __syncthreads();

    if (warp_id == 0) {
        const float mw = (lane < W) ? sm_m[lane] : NEG_INF;
        const float lw = (lane < W) ? sm_l[lane] : 0.0f;
        const bool vw  = (lane < W) && (lw > 0.0f) && isfinite(mw);
        const float m_cta = warp_reduce_max(vw ? mw : NEG_INF);
        const bool cta_has = isfinite(m_cta);
        const float aw = (vw && cta_has) ? expf(mw - m_cta) : 0.0f;
        const float l_cta = warp_reduce_sum(lw * aw);

        if (lane == 0) {
            part_m[out_idx] = cta_has ? m_cta : NEG_INF;
            part_l[out_idx] = cta_has ? l_cta : 0.0f;
        }

        float acc_o[REG_ELEMS];
        #pragma unroll
        for (int e = 0; e < REG_ELEMS; ++e) acc_o[e] = 0.0f;
        if (cta_has) {
            #pragma unroll
            for (int w = 0; w < W; ++w) {
                const float aw_w = __shfl_sync(0xFFFFFFFFu, aw, w);
                if (aw_w != 0.0f) {
                    const float* src = sm_o + w * Dv;
                    if constexpr (REG_ELEMS == 8) {
                        if (v_vec_mode == 2) {
                            const int d0 = lane * 8;
                            if (d0 < Dv) {
                                float sv[8];
                                load_vec8_fp32_smem(src, d0, sv);
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) acc_o[j] += aw_w * sv[j];
                            }
                            continue;
                        }
                    }
                    if (v_vec_mode == 1) {
                        #pragma unroll
                        for (int g = 0; g < REG_ELEMS / 4; ++g) {
                            int d0 = (lane + g * WARP_SIZE) * 4;
                            if (d0 < Dv) {
                                float sv[4];
                                load_vec4_fp32_smem(src, d0, sv);
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) acc_o[g * 4 + j] += aw_w * sv[j];
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int e = 0; e < REG_ELEMS; ++e) {
                            int d = lane + e * WARP_SIZE;
                            if (d < Dv) acc_o[e] += aw_w * src[d];
                        }
                    }
                }
            }
        }
        if constexpr (REG_ELEMS == 8) {
            if (v_vec_mode == 2) {
                const int d0 = lane * 8;
                if (d0 < Dv) store_vec8_fp32(dst_o, d0, acc_o);
                return;
            }
        }
        if (v_vec_mode == 1) {
            #pragma unroll
            for (int g = 0; g < REG_ELEMS / 4; ++g) {
                int d0 = (lane + g * WARP_SIZE) * 4;
                if (d0 < Dv) store_vec4_fp32(dst_o, d0, &acc_o[g * 4]);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < REG_ELEMS; ++e) {
                int d = lane + e * WARP_SIZE;
                if (d < Dv) dst_o[d] = acc_o[e];
            }
        }
    }
}

template <typename Traits>
__global__ void __launch_bounds__(Traits::SPLIT_WARPS_PER_CTA * WARP_SIZE, Traits::SPLIT_MIN_BLOCKS)
gtree_leaf_fwd_split_kernel(
    const void* __restrict__ ql,
    int32_t q_dtype,
    GTreeLeafPageDesc pages,
    const int32_t* __restrict__ leaf_ids,
    const uint8_t* __restrict__ leaf_act,
    const float*   __restrict__ leaf_bias,
    int32_t C,
    int32_t B,
    int32_t num_splits,
    float scale,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o
) {
    leaf_fwd_split_body<Traits, 4>(
        ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, C, B, num_splits, scale, part_m, part_l, part_o
    );
}

template <typename Traits>
__global__ void __launch_bounds__(Traits::SPLIT_WARPS_PER_CTA * WARP_SIZE, Traits::LEAF_MIN_BLOCKS_D256)
gtree_leaf_fwd_split_d256_kernel(
    const void* __restrict__ ql,
    int32_t q_dtype,
    GTreeLeafPageDesc pages,
    const int32_t* __restrict__ leaf_ids,
    const uint8_t* __restrict__ leaf_act,
    const float*   __restrict__ leaf_bias,
    int32_t C,
    int32_t B,
    int32_t num_splits,
    float scale,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o
) {
    leaf_fwd_split_body<Traits, 8>(
        ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, C, B, num_splits, scale, part_m, part_l, part_o
    );
}

template <int REG_ELEMS>
__device__ __forceinline__ void leaf_fwd_merge_body(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ sum_m,
    const float* __restrict__ sum_l,
    const float* __restrict__ sum_o,
    int32_t H,
    int32_t C,
    int32_t Dv,
    int32_t num_splits,
    float* __restrict__ out,
    float* __restrict__ out_lse
) {
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t total_rows = static_cast<int64_t>(H) * C;
    if (row >= total_rows) return;

    const int64_t base_p = row * num_splits;
    const float mp = (lane < num_splits) ? part_m[base_p + lane] : NEG_INF;
    const float lp = (lane < num_splits) ? part_l[base_p + lane] : 0.0f;
    const bool valid_p = (lane < num_splits) && (lp > 0.0f) && isfinite(mp);

    const float m_e = warp_reduce_max(valid_p ? mp : NEG_INF);
    const bool has_e = isfinite(m_e);

    const float ms = sum_m[row];
    const float ls = sum_l[row];
    const bool has_s = isfinite(ms) && (ls > 0.0f);

    float m_tot = 0.0f;
    if (has_e && has_s) m_tot = fmaxf(m_e, ms);
    else if (has_e)     m_tot = m_e;
    else if (has_s)     m_tot = ms;

    const float a_p = valid_p ? expf(mp - m_tot) : 0.0f;
    const float l_e = warp_reduce_sum(lp * a_p);
    const float as  = has_s ? expf(ms - m_tot) : 0.0f;
    const float l_tot = fmaxf(l_e + ls * as, 1e-30f);
    const float inv_l = 1.0f / l_tot;
    const float c_p = a_p * inv_l;
    const float cs  = as * inv_l;

    if (lane == 0) {
        out_lse[row] = m_tot + logf(l_tot);
    }

    const bool v_vec_layout = ((Dv & 3) == 0);
    const float* os = sum_o + row * Dv;
    float* out_row  = out + row * Dv;

    float o_acc[REG_ELEMS];
    #pragma unroll
    for (int e = 0; e < REG_ELEMS; ++e) o_acc[e] = 0.0f;

    if constexpr (REG_ELEMS == 8) {
        if (v_vec_layout && ((Dv & 7) == 0) &&
            is_vec8_ptr_aligned(os) && is_vec8_ptr_aligned(out_row) && is_vec8_ptr_aligned(part_o)) {
            const int d0 = lane * 8;
            if (d0 < Dv) {
                if (cs != 0.0f) {
                    float sv[8];
                    load_vec8_fp32(os, d0, sv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) o_acc[j] = cs * sv[j];
                }
                for (int p = 0; p < num_splits; ++p) {
                    const float cp = __shfl_sync(0xFFFFFFFFu, c_p, p);
                    if (cp != 0.0f) {
                        const float* po = part_o + (base_p + p) * Dv;
                        float pv[8];
                        load_vec8_fp32(po, d0, pv);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) o_acc[j] += cp * pv[j];
                    }
                }
                store_vec8_fp32(out_row, d0, o_acc);
            }
            return;
        }
    }

    if (v_vec_layout && is_vec4_ptr_aligned(os, GTREE_F32) && is_vec4_ptr_aligned(out_row, GTREE_F32) &&
        is_vec4_ptr_aligned(part_o, GTREE_F32)) {
        if (cs != 0.0f) {
            #pragma unroll
            for (int g = 0; g < REG_ELEMS / 4; ++g) {
                int d0 = (lane + g * WARP_SIZE) * 4;
                if (d0 < Dv) {
                    float sv[4];
                    load_vec4_fp32(os, d0, sv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) o_acc[g * 4 + j] = cs * sv[j];
                }
            }
        }
        for (int p = 0; p < num_splits; ++p) {
            const float cp = __shfl_sync(0xFFFFFFFFu, c_p, p);
            if (cp != 0.0f) {
                const float* po = part_o + (base_p + p) * Dv;
                #pragma unroll
                for (int g = 0; g < REG_ELEMS / 4; ++g) {
                    int d0 = (lane + g * WARP_SIZE) * 4;
                    if (d0 < Dv) {
                        float pv[4];
                        load_vec4_fp32(po, d0, pv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) o_acc[g * 4 + j] += cp * pv[j];
                    }
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < REG_ELEMS / 4; ++g) {
            int d0 = (lane + g * WARP_SIZE) * 4;
            if (d0 < Dv) store_vec4_fp32(out_row, d0, &o_acc[g * 4]);
        }
    } else {
        #pragma unroll
        for (int e = 0; e < REG_ELEMS; ++e) {
            int d = lane + e * WARP_SIZE;
            if (d < Dv) o_acc[e] = (cs != 0.0f) ? (cs * os[d]) : 0.0f;
        }
        for (int p = 0; p < num_splits; ++p) {
            const float cp = __shfl_sync(0xFFFFFFFFu, c_p, p);
            if (cp != 0.0f) {
                const float* po = part_o + (base_p + p) * Dv;
                #pragma unroll
                for (int e = 0; e < REG_ELEMS; ++e) {
                    int d = lane + e * WARP_SIZE;
                    if (d < Dv) o_acc[e] += cp * po[d];
                }
            }
        }
        #pragma unroll
        for (int e = 0; e < REG_ELEMS; ++e) {
            int d = lane + e * WARP_SIZE;
            if (d < Dv) out_row[d] = o_acc[e];
        }
    }
}

template <typename Traits>
__global__ void __launch_bounds__(WARP_SIZE, 16)
gtree_leaf_fwd_merge_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ sum_m,
    const float* __restrict__ sum_l,
    const float* __restrict__ sum_o,
    int32_t H,
    int32_t C,
    int32_t Dv,
    int32_t num_splits,
    float* __restrict__ out,
    float* __restrict__ out_lse
) {
    leaf_fwd_merge_body<4>(part_m, part_l, part_o, sum_m, sum_l, sum_o, H, C, Dv, num_splits, out, out_lse);
}

template <typename Traits>
__global__ void __launch_bounds__(WARP_SIZE, 16)
gtree_leaf_fwd_merge_d256_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ sum_m,
    const float* __restrict__ sum_l,
    const float* __restrict__ sum_o,
    int32_t H,
    int32_t C,
    int32_t Dv,
    int32_t num_splits,
    float* __restrict__ out,
    float* __restrict__ out_lse
) {
    leaf_fwd_merge_body<8>(part_m, part_l, part_o, sum_m, sum_l, sum_o, H, C, Dv, num_splits, out, out_lse);
}

}  // namespace gtree_cuda
