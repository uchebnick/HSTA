#pragma once

#include <mma.h>
#include <type_traits>
#include "gtree_cuda_common.cuh"
#include "gtree_leaf_fwd_impl.cuh"

namespace gtree_cuda {

template <typename ElemT>
__device__ __forceinline__ ElemT f32_to_elem(float x) {
    if constexpr (std::is_same_v<ElemT, __half>) {
        return __float2half(x);
    } else {
        return __float2bfloat16(x);
    }
}

// Tensor Core (wmma 16x16x16 FP16/BF16 -> FP32) Leaf-Grouped SMEM-Tiled Block 2 Forward Kernel.
//
// Supports both MAX_D=128 and MAX_D=256 (2-pass 128-dim k_tile / v_tile accumulation).
// Activated when C >= 16, D % 16 == 0, Dv % 16 == 0, D <= 256, Dv <= 256, leaf_size % 16 == 0,
// leaf_size <= 64, B <= 32, and matching FP16/BF16 Q+KV dtypes.
template <typename Traits, typename ElemT, int MAX_D>
__global__ void __launch_bounds__(128, (MAX_D <= 128) ? 3 : 2)
gtree_leaf_fwd_wmma_kernel(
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
    using namespace nvcuda;
    constexpr int TILE_M    = 16;
    constexpr int MAX_UNIQ  = 48;
    constexpr int W         = 4;
    constexpr int REG_ELEMS = MAX_D / 32;

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int warp_id = tid >> 5;
    const int c0      = blockIdx.x * TILE_M;
    const int h       = blockIdx.y;
    if (h >= pages.H || c0 >= C) return;

    const int32_t D        = pages.D;
    const int32_t Dv       = pages.Dv;
    const int32_t leaf     = pages.leaf_size;
    const int32_t k_chunk  = (D  <= 128) ? D  : 128;
    const int32_t v_chunk  = (Dv <= 128) ? Dv : 128;
    const int32_t D_PAD    = D + 8;
    const int32_t K_PAD    = k_chunk + 8;
    const int32_t V_PAD    = v_chunk + 8;
    const int32_t Dv_O_PAD = Dv + 4;
    const bool use_active  = (leaf_act != nullptr && leaf_bias == nullptr);
    const bool has_bias    = (leaf_bias != nullptr);

    extern __shared__ uint8_t smem_wmma[];
    ElemT* sm_Q = reinterpret_cast<ElemT*>(smem_wmma);
    ElemT* sm_K = sm_Q + TILE_M * D_PAD;
    ElemT* sm_V = sm_K + 16 * K_PAD;
    ElemT* sm_P = sm_V + 16 * V_PAD;
    float* sm_S = reinterpret_cast<float*>(sm_P + TILE_M * 16);  // [4 * 16 * 16]
    float* sm_O = sm_S + W * 256;                               // [16 * Dv_O_PAD]
    float* sm_m = sm_O + TILE_M * Dv_O_PAD;                     // [16]
    float* sm_l = sm_m + TILE_M;                                // [16]
    float* sm_alpha = sm_l + TILE_M;                            // [16]
    int32_t* sm_uniq_lid = reinterpret_cast<int32_t*>(sm_alpha + TILE_M);
    float* sm_uniq_bias  = reinterpret_cast<float*>(sm_uniq_lid + MAX_UNIQ);
    uint16_t* sm_uniq_mask = reinterpret_cast<uint16_t*>(sm_uniq_bias + (has_bias ? (MAX_UNIQ * TILE_M) : 0));
    uint8_t* sm_has        = reinterpret_cast<uint8_t*>(sm_uniq_mask + MAX_UNIQ);
    int32_t* sm_ctrl       = reinterpret_cast<int32_t*>(sm_has + TILE_M);

    // Deduplicate leaf_ids across the 16 rows in this tile
    if (tid == 0) {
        int32_t n_uniq = 0;
        int32_t fallback = 0;
        for (int r = 0; r < TILE_M; ++r) {
            const int32_t c = c0 + r;
            if (c >= C) break;
            const int64_t row = static_cast<int64_t>(h) * C + c;
            const int32_t* ids_r = leaf_ids + row * B;
            const uint8_t* act_r = use_active ? (leaf_act + row * B) : nullptr;
            const float*   lb_r  = has_bias ? (leaf_bias + row * B) : nullptr;
            const uint16_t rbit  = static_cast<uint16_t>(1u << r);

            for (int bi = 0; bi < B; ++bi) {
                if (use_active && act_r[bi] == 0) continue;
                const int32_t lid = ids_r[bi];
                int found = -1;
                for (int u = 0; u < n_uniq; ++u) {
                    if (sm_uniq_lid[u] == lid) {
                        found = u;
                        break;
                    }
                }
                if (found >= 0) {
                    if (sm_uniq_mask[found] & rbit) {
                        fallback = 1;
                        break;
                    }
                    sm_uniq_mask[found] |= rbit;
                    if (has_bias) sm_uniq_bias[found * TILE_M + r] = lb_r[bi];
                } else {
                    if (n_uniq >= MAX_UNIQ) {
                        fallback = 1;
                        break;
                    }
                    sm_uniq_lid[n_uniq] = lid;
                    sm_uniq_mask[n_uniq] = rbit;
                    if (has_bias) {
                        for (int rr = 0; rr < TILE_M; ++rr) sm_uniq_bias[n_uniq * TILE_M + rr] = 0.0f;
                        sm_uniq_bias[n_uniq * TILE_M + r] = lb_r[bi];
                    }
                    ++n_uniq;
                }
            }
            if (fallback) break;
        }
        sm_ctrl[0] = n_uniq;
        sm_ctrl[1] = fallback;
    }
    __syncthreads();

    const int32_t n_uniq   = sm_ctrl[0];
    const int32_t fallback = sm_ctrl[1];

    if (fallback != 0) {
        const bool k_vec_layout = ((D & 3) == 0);
        const bool v_vec_layout = ((Dv & 3) == 0);
        const uint32_t q_eb = dtype_bytes_dev(q_dtype);
        for (int r = warp_id; r < TILE_M; r += W) {
            const int32_t c = c0 + r;
            if (c >= C) break;
            const int64_t row = static_cast<int64_t>(h) * C + c;
            const uint8_t* q_row_raw = reinterpret_cast<const uint8_t*>(ql) + row * D * q_eb;
            float q_reg[REG_ELEMS];
            float o_reg[REG_ELEMS];
            load_q_regs<REG_ELEMS>(q_row_raw, q_dtype, D, k_vec_layout, q_reg);
            #pragma unroll
            for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] = 0.0f;
            float m_e = NEG_INF;
            float l_e = 0.0f;
            bool has_e = false;
            leaf_fwd_accum_range<REG_ELEMS, true>(
                pages, h, row, q_reg, nullptr, q_row_raw, q_dtype, true,
                k_vec_layout, v_vec_layout,
                leaf_ids, leaf_act, leaf_bias, B, scale,
                0, B * leaf,
                m_e, l_e, has_e, o_reg, nullptr, true
            );
            leaf_fwd_finalize_row<REG_ELEMS>(
                row, Dv, v_vec_layout, true,
                m_e, l_e, has_e, o_reg,
                sum_m, sum_l, sum_o, out, out_lse
            );
        }
        return;
    }

    // Load Q[16, D] -> sm_Q[16, D_PAD]
    const uint32_t q_eb = dtype_bytes_dev(q_dtype);
    for (int idx = tid; idx < TILE_M * D; idx += 128) {
        const int r = idx / D;
        const int d = idx - r * D;
        const int32_t c = c0 + r;
        ElemT qv = f32_to_elem<ElemT>(0.0f);
        if (c < C) {
            const int64_t row = static_cast<int64_t>(h) * C + c;
            const uint8_t* qr = reinterpret_cast<const uint8_t*>(ql) + row * D * q_eb;
            qv = reinterpret_cast<const ElemT*>(qr)[d];
        }
        sm_Q[r * D_PAD + d] = qv;
    }
    for (int idx = tid; idx < TILE_M * Dv_O_PAD; idx += 128) {
        sm_O[idx] = 0.0f;
    }
    if (tid < TILE_M) {
        sm_m[tid] = NEG_INF;
        sm_l[tid] = 0.0f;
        sm_has[tid] = 0;
    }
    __syncthreads();

    const int32_t k_dtype = pages.key_dtype;
    const int32_t v_dtype = pages.val_dtype;
    const uint32_t k_row_bytes = static_cast<uint32_t>(D) * dtype_bytes_dev(k_dtype);
    const uint32_t v_row_bytes = static_cast<uint32_t>(Dv) * dtype_bytes_dev(v_dtype);
    const int64_t* tok_h = pages.tok + static_cast<size_t>(h) * pages.L * leaf;

    for (int u = 0; u < n_uniq; ++u) {
        const int32_t lid       = sm_uniq_lid[u];
        const uint16_t row_mask = sm_uniq_mask[u];
        const int64_t* t_ptr    = tok_h + static_cast<size_t>(lid) * leaf;
        const uint8_t* k_base   = nullptr;
        const uint8_t* v_base   = nullptr;
        const bool contig = resolve_leaf_bases_cmem(
            pages, h, lid, k_row_bytes, v_row_bytes, k_base, v_base
        );

        for (int32_t s0 = 0; s0 < leaf; s0 += 16) {
            uint16_t tok_valid_mask = 0;
            for (int s = 0; s < 16; ++s) {
                if (__ldg(t_ptr + s0 + s) >= 0) tok_valid_mask |= static_cast<uint16_t>(1u << s);
            }
            if (tok_valid_mask == 0) continue;

            // 1. S = Q[16, D] @ K[16, D]^T in 128-dim passes
            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
                wmma::fill_fragment(acc_s, 0.0f);
                for (int kd_base = 0; kd_base < D; kd_base += 128) {
                    const int k_span = (D - kd_base < 128) ? (D - kd_base) : 128;
                    for (int idx = tid; idx < 16 * k_span; idx += 128) {
                        const int s = idx / k_span;
                        const int d = idx - s * k_span;
                        const int64_t tid_tok = __ldg(t_ptr + s0 + s);
                        ElemT kv = f32_to_elem<ElemT>(0.0f);
                        if (tid_tok >= 0) {
                            const int64_t idx_s = contig ? static_cast<int64_t>(s0 + s) : tid_tok;
                            kv = reinterpret_cast<const ElemT*>(k_base + static_cast<size_t>(idx_s) * k_row_bytes)[kd_base + d];
                        }
                        sm_K[s * K_PAD + d] = kv;
                    }
                    __syncthreads();
                    for (int kd = warp_id * 16; kd < k_span; kd += W * 16) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, ElemT, wmma::row_major> fq;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, ElemT, wmma::col_major> fk;
                        wmma::load_matrix_sync(fq, sm_Q + kd_base + kd, D_PAD);
                        wmma::load_matrix_sync(fk, sm_K + kd, K_PAD);
                        wmma::mma_sync(acc_s, fq, fk, acc_s);
                    }
                    __syncthreads();
                }
                wmma::store_matrix_sync(sm_S + warp_id * 256, acc_s, 16, wmma::mem_row_major);
            }
            __syncthreads();

            // 2. Reduce 4 partial S tiles & run online softmax across the 16 rows
            for (int r = warp_id; r < TILE_M; r += W) {
                const bool r_active = (c0 + r < C) && ((row_mask & static_cast<uint16_t>(1u << r)) != 0);
                if (!r_active) {
                    if (lane < 16) sm_P[r * 16 + lane] = f32_to_elem<ElemT>(0.0f);
                    if (lane == 0) sm_alpha[r] = 1.0f;
                    continue;
                }
                const float lb = has_bias ? sm_uniq_bias[u * TILE_M + r] : 0.0f;
                float sc = NEG_INF;
                bool col_valid = false;
                if (lane < 16 && ((tok_valid_mask & static_cast<uint16_t>(1u << lane)) != 0)) {
                    const int idx = r * 16 + lane;
                    const float dot = sm_S[idx] + sm_S[256 + idx] + sm_S[512 + idx] + sm_S[768 + idx];
                    sc = dot * scale + lb;
                    col_valid = true;
                }
                const float m_tile = warp_reduce_max(col_valid ? sc : NEG_INF);
                const bool has_tile = isfinite(m_tile);
                if (has_tile) {
                    const bool prev_has = (sm_has[r] != 0);
                    const float m_old = sm_m[r];
                    const float m_new = prev_has ? fmaxf(m_old, m_tile) : m_tile;
                    const float alpha = prev_has ? expf(m_old - m_new) : 0.0f;
                    const float w = col_valid ? expf(sc - m_new) : 0.0f;
                    const float l_tile = warp_reduce_sum(w);
                    if (lane < 16) sm_P[r * 16 + lane] = f32_to_elem<ElemT>(w);
                    __syncwarp();
                    if (lane == 0) {
                        sm_m[r] = m_new;
                        sm_l[r] = sm_l[r] * alpha + l_tile;
                        sm_has[r] = 1;
                        sm_alpha[r] = alpha;
                    }
                } else {
                    if (lane < 16) sm_P[r * 16 + lane] = f32_to_elem<ElemT>(0.0f);
                    if (lane == 0) sm_alpha[r] = 1.0f;
                }
            }
            __syncthreads();

            // Rescale sm_O[16, Dv] by sm_alpha[r]
            for (int idx = tid; idx < TILE_M * Dv; idx += 128) {
                const int r = idx / Dv;
                const int d = idx - r * Dv;
                sm_O[r * Dv_O_PAD + d] *= sm_alpha[r];
            }
            __syncthreads();

            // 3. sm_O[16, Dv] += P[16, 16] @ V[16, Dv] in 128-dim passes
            for (int vd_base = 0; vd_base < Dv; vd_base += 128) {
                const int v_span = (Dv - vd_base < 128) ? (Dv - vd_base) : 128;
                for (int idx = tid; idx < 16 * v_span; idx += 128) {
                    const int s = idx / v_span;
                    const int d = idx - s * v_span;
                    const int64_t tid_tok = __ldg(t_ptr + s0 + s);
                    ElemT vv = f32_to_elem<ElemT>(0.0f);
                    if (tid_tok >= 0) {
                        const int64_t idx_s = contig ? static_cast<int64_t>(s0 + s) : tid_tok;
                        vv = reinterpret_cast<const ElemT*>(v_base + static_cast<size_t>(idx_s) * v_row_bytes)[vd_base + d];
                    }
                    sm_V[s * V_PAD + d] = vv;
                }
                __syncthreads();
                for (int nd = warp_id * 16; nd < v_span; nd += W * 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, ElemT, wmma::row_major> fp;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, ElemT, wmma::row_major> fv;
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
                    wmma::load_matrix_sync(fp, sm_P, 16);
                    wmma::load_matrix_sync(fv, sm_V + nd, V_PAD);
                    wmma::load_matrix_sync(acc_o, sm_O + vd_base + nd, Dv_O_PAD, wmma::mem_row_major);
                    wmma::mma_sync(acc_o, fp, fv, acc_o);
                    wmma::store_matrix_sync(sm_O + vd_base + nd, acc_o, Dv_O_PAD, wmma::mem_row_major);
                }
                __syncthreads();
            }
        }
    }

    // Finalize LSE merge with Block 1 summary state for all 16 rows
    for (int r = warp_id; r < TILE_M; r += W) {
        const int32_t c = c0 + r;
        if (c >= C) break;
        const int64_t row = static_cast<int64_t>(h) * C + c;
        const bool has_e = (sm_has[r] != 0);
        const float m_e  = sm_m[r];
        const float l_e  = sm_l[r];
        const float ms   = sum_m[row];
        const float ls   = sum_l[row];
        const float* os  = sum_o + row * Dv;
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

        if (lane == 0) out_lse[row] = m_tot + logf(l_tot);
        float* out_row = out + row * Dv;
        const float* sm_o_r = sm_O + r * Dv_O_PAD;
        for (int d = lane; d < Dv; d += WARP_SIZE) {
            out_row[d] = sm_o_r[d] * ce + os[d] * cs;
        }
    }
}

}  // namespace gtree_cuda
