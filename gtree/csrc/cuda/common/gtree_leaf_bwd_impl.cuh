#pragma once

#include "gtree_cuda_common.cuh"

namespace gtree_cuda {

// Block 2 CUDA Backward Kernel: FlashAttention-2-style recomputed backward over leaf pages & summaries.
//
// Optimizations:
//   - Eliminates duplicate K load (reuses K in registers for both QK^T and dQ += w_k * K).
//   - Eliminates duplicate var_k load in jensen_logits backward (reuses vk_val in registers).
//   - 128-bit uint4 (D=256 FP16/BF16) and 64-bit uint2 / 128-bit float4 loads in blocked lane layout.
//   - Dedicated D<=128 (REG_ELEMS=4) and D<=256+jensen (REG_ELEMS=8, ASSUME_IN_REG=true) fast paths.
//   - TensorLean invariants: 1 warp = 1 row, full-mask 0xFFFFFFFFu shuffles, zero atomics.

template <int REG_ELEMS, bool ALLOW_JENSEN, bool ASSUME_IN_REG = false>
__device__ __forceinline__ void leaf_bwd_body(
    const float* __restrict__ d_out,
    const float* __restrict__ d_lse,
    const void*  __restrict__ ql,
    int32_t q_dtype,
    const float* __restrict__ out,
    const float* __restrict__ lse,
    const GTreeLeafPageDesc& pages,
    const GTreeMetaDesc& meta,
    const int32_t* __restrict__ leaf_ids,
    const uint8_t* __restrict__ leaf_act,
    const float*   __restrict__ leaf_bias,
    const int32_t* __restrict__ sum_gids,
    const float*   __restrict__ sum_logits,
    const uint8_t* __restrict__ sum_valid,
    int32_t C,
    int32_t B,
    int32_t T_sum,
    float scale,
    int32_t need_d_leaf_bias,
    int32_t need_d_sum_logits,
    int32_t jensen_logits,
    float* __restrict__ out_d_ql,
    float* __restrict__ out_d_leaf_bias,
    float* __restrict__ out_d_sum_logits,
    int64_t row
) {
    const int lane    = threadIdx.x & 31;
    const int32_t h   = static_cast<int32_t>(row / C);
    const int32_t D   = pages.D;
    const int32_t Dv  = pages.Dv;
    const int32_t leaf = pages.leaf_size;
    const int32_t k_dtype = pages.key_dtype;
    const int32_t v_dtype = pages.val_dtype;
    const uint32_t k_row_bytes = static_cast<uint32_t>(D) * dtype_bytes_dev(k_dtype);
    const uint32_t v_row_bytes = static_cast<uint32_t>(Dv) * dtype_bytes_dev(v_dtype);
    const bool use_active = (leaf_act != nullptr && leaf_bias == nullptr);

    const bool q_in_reg  = (ASSUME_IN_REG || REG_ELEMS == 4) ? true : (D  <= REG_ELEMS * WARP_SIZE);
    const bool do_in_reg = (ASSUME_IN_REG || REG_ELEMS == 4) ? true : (Dv <= REG_ELEMS * WARP_SIZE);
    const bool k_vec_layout = q_in_reg  && ((D  & 3) == 0);
    const bool v_vec_layout = do_in_reg && ((Dv & 3) == 0);

    const uint8_t* q_row_raw = reinterpret_cast<const uint8_t*>(ql) + row * D * dtype_bytes_dev(q_dtype);
    const float*   do_ptr_row = d_out + row * Dv;
    const float*   o_ptr_row  = out + row * Dv;
    float*         dq_dst_row = out_d_ql + row * D;
    const float*   mk_h_chk   = meta.mean_k ? (meta.mean_k + static_cast<int64_t>(h) * meta.M_all * D) : nullptr;
    const float*   mv_h_chk   = meta.mean_v ? (meta.mean_v + static_cast<int64_t>(h) * meta.M_all * Dv) : nullptr;
    const bool     fold_j_chk = ALLOW_JENSEN && !(need_d_sum_logits && out_d_sum_logits) && (jensen_logits != 0) &&
                                (meta.var_k != nullptr) && (meta.radius != nullptr);
    const float*   var_h_chk  = fold_j_chk ? (meta.var_k + static_cast<int64_t>(h) * meta.M_all * D) : nullptr;

    const bool k_vec8_ok = (REG_ELEMS == 8) && k_vec_layout && ((D & 7) == 0)
        && ((pages.k_pages_head_stride & 7) == 0) && ((pages.k_flat_head_stride & 7) == 0)
        && is_vec8_ptr_aligned(q_row_raw) && is_vec8_ptr_aligned(dq_dst_row)
        && (pages.keys_pages == nullptr || is_vec8_ptr_aligned(pages.keys_pages))
        && is_vec8_ptr_aligned(pages.keys_flat)
        && is_vec8_ptr_aligned(mk_h_chk) && is_vec8_ptr_aligned(var_h_chk);
    const bool k_vec4_ok = !k_vec8_ok && k_vec_layout
        && ((pages.k_pages_head_stride & 3) == 0) && ((pages.k_flat_head_stride & 3) == 0)
        && is_vec4_ptr_aligned(q_row_raw, q_dtype) && is_vec4_ptr_aligned(dq_dst_row, GTREE_F32)
        && (pages.keys_pages == nullptr || is_vec4_ptr_aligned(pages.keys_pages, k_dtype))
        && is_vec4_ptr_aligned(pages.keys_flat, k_dtype)
        && is_vec4_ptr_aligned(mk_h_chk, GTREE_F32) && is_vec4_ptr_aligned(var_h_chk, GTREE_F32);

    const bool v_vec8_ok = (REG_ELEMS == 8) && v_vec_layout && ((Dv & 7) == 0)
        && ((pages.v_pages_head_stride & 7) == 0) && ((pages.v_flat_head_stride & 7) == 0)
        && is_vec8_ptr_aligned(do_ptr_row) && is_vec8_ptr_aligned(o_ptr_row)
        && (pages.values_pages == nullptr || is_vec8_ptr_aligned(pages.values_pages))
        && is_vec8_ptr_aligned(pages.values_flat)
        && is_vec8_ptr_aligned(mv_h_chk);
    const bool v_vec4_ok = !v_vec8_ok && v_vec_layout
        && ((pages.v_pages_head_stride & 3) == 0) && ((pages.v_flat_head_stride & 3) == 0)
        && is_vec4_ptr_aligned(do_ptr_row, GTREE_F32) && is_vec4_ptr_aligned(o_ptr_row, GTREE_F32)
        && (pages.values_pages == nullptr || is_vec4_ptr_aligned(pages.values_pages, v_dtype))
        && is_vec4_ptr_aligned(pages.values_flat, v_dtype)
        && is_vec4_ptr_aligned(mv_h_chk, GTREE_F32);

    const float lse_r = lse[row];

    float q_reg[REG_ELEMS];
    float do_reg[REG_ELEMS];
    float dq_reg[REG_ELEMS];

    if (q_in_reg) {
        if (k_vec8_ok) {
            const int d0 = lane * 8;
            if (d0 < D) load_vec8_f32(q_row_raw, d0, q_dtype, q_reg);
            else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) q_reg[j] = 0.0f;
            }
        } else if (k_vec4_ok) {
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
        #pragma unroll
        for (int e = 0; e < REG_ELEMS; ++e) dq_reg[e] = 0.0f;
    } else {
        float* dq_dst = out_d_ql + row * D;
        for (int d = lane; d < D; d += WARP_SIZE) dq_dst[d] = 0.0f;
    }

    float d_row = 0.0f;
    {
        const float* do_ptr = do_ptr_row;
        const float* o_ptr  = o_ptr_row;
        float d_row_part = 0.0f;
        if (do_in_reg) {
            if (v_vec8_ok) {
                const int d0 = lane * 8;
                if (d0 < Dv) {
                    float ov8[8];
                    load_vec8_fp32(do_ptr, d0, do_reg);
                    load_vec8_fp32(o_ptr, d0, ov8);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) d_row_part += do_reg[j] * ov8[j];
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) do_reg[j] = 0.0f;
                }
            } else if (v_vec4_ok) {
                #pragma unroll
                for (int g = 0; g < REG_ELEMS / 4; ++g) {
                    int d0 = (lane + g * WARP_SIZE) * 4;
                    if (d0 < Dv) {
                        float dv4[4], ov4[4];
                        load_vec4_fp32(do_ptr, d0, dv4);
                        load_vec4_fp32(o_ptr, d0, ov4);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            do_reg[g * 4 + j] = dv4[j];
                            d_row_part += dv4[j] * ov4[j];
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) do_reg[g * 4 + j] = 0.0f;
                    }
                }
            } else {
                #pragma unroll
                for (int e = 0; e < REG_ELEMS; ++e) {
                    int d = lane + e * WARP_SIZE;
                    float vdo = (d < Dv) ? do_ptr[d] : 0.0f;
                    do_reg[e] = vdo;
                    if (d < Dv) d_row_part += vdo * o_ptr[d];
                }
            }
        } else {
            for (int d = lane; d < Dv; d += WARP_SIZE) {
                d_row_part += do_ptr[d] * o_ptr[d];
            }
        }
        d_row = warp_reduce_sum(d_row_part);
        if (d_lse != nullptr) d_row -= d_lse[row];
    }

    // 1. Exact leaves backward
    {
        const int64_t* tok_h    = pages.tok + static_cast<size_t>(h) * pages.L * leaf;
        const int32_t* ids_row  = leaf_ids + row * B;
        const uint8_t* act_row  = use_active ? (leaf_act + row * B) : nullptr;
        const float*   bias_row = leaf_bias ? (leaf_bias + row * B) : nullptr;
        float* dlb_row = (need_d_leaf_bias && out_d_leaf_bias) ? (out_d_leaf_bias + row * B) : nullptr;
        const float* do_ptr = do_in_reg ? nullptr : (d_out + row * Dv);

        for (int32_t bi = 0; bi < B; ++bi) {
            if (use_active && act_row[bi] == 0) {
                if (dlb_row && lane == 0) dlb_row[bi] = 0.0f;
                continue;
            }
            const int32_t lid = ids_row[bi];
            const float lb = bias_row ? bias_row[bi] : 0.0f;
            const int64_t* t_ptr = tok_h + static_cast<size_t>(lid) * leaf;

            const uint8_t* k_base = nullptr;
            const uint8_t* v_base = nullptr;
            const bool contig = resolve_leaf_bases_cmem(
                pages, h, lid, k_row_bytes, v_row_bytes, k_base, v_base
            );

            float dlb_acc = 0.0f;
            for (int32_t s = 0; s < leaf; ++s) {
                const int64_t tid = __ldg(t_ptr + s);
                if (tid < 0) continue;

                const int64_t idx_s = contig ? static_cast<int64_t>(s) : tid;
                const void* kp = k_base + static_cast<size_t>(idx_s) * k_row_bytes;
                const void* vp = v_base + static_cast<size_t>(idx_s) * v_row_bytes;

                float k_val[REG_ELEMS];
                float dot_k = 0.0f;
                float dot_v = 0.0f;

                if (q_in_reg) {
                    if (k_vec8_ok) {
                        const int d0 = lane * 8;
                        if (d0 < D) {
                            load_vec8_f32(kp, d0, k_dtype, k_val);
                            dot_k = (q_reg[0] * k_val[0] + q_reg[1] * k_val[1] + q_reg[2] * k_val[2] + q_reg[3] * k_val[3])
                                  + (q_reg[4] * k_val[4] + q_reg[5] * k_val[5] + q_reg[6] * k_val[6] + q_reg[7] * k_val[7]);
                        } else {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) k_val[j] = 0.0f;
                        }
                    } else if (k_vec4_ok) {
                        #pragma unroll
                        for (int g = 0; g < REG_ELEMS / 4; ++g) {
                            int d0 = (lane + g * WARP_SIZE) * 4;
                            if (d0 < D) {
                                float kv[4];
                                load_vec4_f32(kp, d0, k_dtype, kv);
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    k_val[g * 4 + j] = kv[j];
                                    dot_k += q_reg[g * 4 + j] * kv[j];
                                }
                            } else {
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) k_val[g * 4 + j] = 0.0f;
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int e = 0; e < REG_ELEMS; ++e) {
                            int d = lane + e * WARP_SIZE;
                            float kv = (d < D) ? load_elem_f32(kp, d, k_dtype) : 0.0f;
                            k_val[e] = kv;
                            dot_k += q_reg[e] * kv;
                        }
                    }
                } else {
                    for (int d = lane; d < D; d += WARP_SIZE) {
                        float qv = load_elem_f32(q_row_raw, d, q_dtype);
                        dot_k += qv * load_elem_f32(kp, d, k_dtype);
                    }
                }

                if (do_in_reg) {
                    if (v_vec8_ok) {
                        const int d0 = lane * 8;
                        if (d0 < Dv) {
                            float vv[8];
                            load_vec8_f32(vp, d0, v_dtype, vv);
                            dot_v = (do_reg[0] * vv[0] + do_reg[1] * vv[1] + do_reg[2] * vv[2] + do_reg[3] * vv[3])
                                  + (do_reg[4] * vv[4] + do_reg[5] * vv[5] + do_reg[6] * vv[6] + do_reg[7] * vv[7]);
                        }
                    } else if (v_vec4_ok) {
                        #pragma unroll
                        for (int g = 0; g < REG_ELEMS / 4; ++g) {
                            int d0 = (lane + g * WARP_SIZE) * 4;
                            if (d0 < Dv) {
                                float vv[4];
                                load_vec4_f32(vp, d0, v_dtype, vv);
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) dot_v += do_reg[g * 4 + j] * vv[j];
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int e = 0; e < REG_ELEMS; ++e) {
                            int d = lane + e * WARP_SIZE;
                            if (d < Dv) dot_v += do_reg[e] * load_elem_f32(vp, d, v_dtype);
                        }
                    }
                } else {
                    for (int d = lane; d < Dv; d += WARP_SIZE) {
                        dot_v += do_ptr[d] * load_elem_f32(vp, d, v_dtype);
                    }
                }

                const float sc = warp_reduce_sum(dot_k) * scale + lb;
                const float dp = warp_reduce_sum(dot_v);
                const float p  = expf(sc - lse_r);
                const float ds = p * (dp - d_row);
                dlb_acc += ds;

                const float w_k = scale * ds;
                if (q_in_reg) {
                    #pragma unroll
                    for (int e = 0; e < REG_ELEMS; ++e) {
                        dq_reg[e] += w_k * k_val[e];
                    }
                } else {
                    float* dq_dst = out_d_ql + row * D;
                    for (int d = lane; d < D; d += WARP_SIZE) {
                        dq_dst[d] += w_k * load_elem_f32(kp, d, k_dtype);
                    }
                }
            }
            if (dlb_row && lane == 0) dlb_row[bi] = dlb_acc;
        }
    }

    // 2. Summary terms backward
    {
        const float* mk_h = meta.mean_k + static_cast<int64_t>(h) * meta.M_all * D;
        const float* mv_h = meta.mean_v + static_cast<int64_t>(h) * meta.M_all * Dv;
        const int32_t* sg_row = sum_gids + row * T_sum;
        const float*   sl_row = sum_logits + row * T_sum;
        const uint8_t* sv_row = sum_valid + row * T_sum;
        float* dsl_row = (need_d_sum_logits && out_d_sum_logits) ? (out_d_sum_logits + row * T_sum) : nullptr;
        const float* do_ptr = do_in_reg ? nullptr : (d_out + row * Dv);

        const bool fold_jensen = ALLOW_JENSEN && (dsl_row == nullptr) && (jensen_logits != 0) &&
                                 (meta.var_k != nullptr) && (meta.radius != nullptr);
        const float* var_h = fold_jensen ? (meta.var_k  + static_cast<int64_t>(h) * meta.M_all * D) : nullptr;
        const float* rad_h = fold_jensen ? (meta.radius + static_cast<int64_t>(h) * meta.M_all)     : nullptr;

        float q_norm = 0.0f;
        if constexpr (ALLOW_JENSEN) {
            if (fold_jensen) {
                float q2_part = 0.0f;
                if (q_in_reg) {
                    #pragma unroll
                    for (int e = 0; e < REG_ELEMS; ++e) q2_part += q_reg[e] * q_reg[e];
                } else {
                    for (int d = lane; d < D; d += WARP_SIZE) {
                        float qv = load_elem_f32(q_row_raw, d, q_dtype);
                        q2_part += qv * qv;
                    }
                }
                q_norm = sqrtf(warp_reduce_sum(q2_part));
            }
        }

        for (int32_t u0 = 0; u0 < T_sum; u0 += WARP_SIZE) {
            const int32_t u_lane = u0 + lane;
            const bool in_bounds = (u_lane < T_sum);
            const uint8_t v_lane = in_bounds ? sv_row[u_lane] : 0;
            const int32_t g_lane = (v_lane != 0) ? sg_row[u_lane] : 0;
            const float   l_lane = (v_lane != 0) ? sl_row[u_lane] : 0.0f;
            if (dsl_row && in_bounds && v_lane == 0) {
                dsl_row[u_lane] = 0.0f;
            }
            const int32_t chunk_end = ((u0 + WARP_SIZE) < T_sum) ? WARP_SIZE : (T_sum - u0);
            for (int32_t k = 0; k < chunk_end; ++k) {
                const uint8_t vk_flag = __shfl_sync(0xFFFFFFFFu, v_lane, k);
                if (vk_flag == 0) continue;
                const int32_t g = __shfl_sync(0xFFFFFFFFu, g_lane, k);
                const float sl_u = __shfl_sync(0xFFFFFFFFu, l_lane, k);
                const float p = expf(sl_u - lse_r);
                const float* sv = mv_h + static_cast<int64_t>(g) * Dv;

                float dot_v = 0.0f;
                if (do_in_reg) {
                    if (v_vec8_ok) {
                        const int d0 = lane * 8;
                        if (d0 < Dv) {
                            float sv8[8];
                            load_vec8_fp32(sv, d0, sv8);
                            dot_v = (do_reg[0] * sv8[0] + do_reg[1] * sv8[1] + do_reg[2] * sv8[2] + do_reg[3] * sv8[3])
                                  + (do_reg[4] * sv8[4] + do_reg[5] * sv8[5] + do_reg[6] * sv8[6] + do_reg[7] * sv8[7]);
                        }
                    } else if (v_vec4_ok) {
                        #pragma unroll
                        for (int g4 = 0; g4 < REG_ELEMS / 4; ++g4) {
                            int d0 = (lane + g4 * WARP_SIZE) * 4;
                            if (d0 < Dv) {
                                float sv4[4];
                                load_vec4_fp32(sv, d0, sv4);
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) dot_v += do_reg[g4 * 4 + j] * sv4[j];
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int e = 0; e < REG_ELEMS; ++e) {
                            int d = lane + e * WARP_SIZE;
                            if (d < Dv) dot_v += do_reg[e] * sv[d];
                        }
                    }
                } else {
                    for (int d = lane; d < Dv; d += WARP_SIZE) dot_v += do_ptr[d] * sv[d];
                }
                const float dp = warp_reduce_sum(dot_v);
                const float ds = p * (dp - d_row);

                if (dsl_row) {
                    if (lane == 0) dsl_row[u0 + k] = ds;
                } else {
                    const float* sk = mk_h + static_cast<int64_t>(g) * D;
                    const float w_k = scale * ds;

                    if (ALLOW_JENSEN && fold_jensen) {
                        const float* vk = var_h + static_cast<int64_t>(g) * D;
                        float vk_val[REG_ELEMS];
                        float dot_q2v_part = 0.0f;
                        if (q_in_reg) {
                            if (k_vec8_ok) {
                                const int d0 = lane * 8;
                                if (d0 < D) {
                                    load_vec8_fp32(vk, d0, vk_val);
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) dot_q2v_part += (q_reg[j] * q_reg[j]) * vk_val[j];
                                } else {
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) vk_val[j] = 0.0f;
                                }
                            } else if (k_vec4_ok) {
                                #pragma unroll
                                for (int g4 = 0; g4 < REG_ELEMS / 4; ++g4) {
                                    int d0 = (lane + g4 * WARP_SIZE) * 4;
                                    if (d0 < D) {
                                        float vv4[4];
                                        load_vec4_fp32(vk, d0, vv4);
                                        #pragma unroll
                                        for (int j = 0; j < 4; ++j) {
                                            vk_val[g4 * 4 + j] = vv4[j];
                                            float qv = q_reg[g4 * 4 + j];
                                            dot_q2v_part += (qv * qv) * vv4[j];
                                        }
                                    } else {
                                        #pragma unroll
                                        for (int j = 0; j < 4; ++j) vk_val[g4 * 4 + j] = 0.0f;
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int e = 0; e < REG_ELEMS; ++e) {
                                    int d = lane + e * WARP_SIZE;
                                    float vval = (d < D) ? vk[d] : 0.0f;
                                    vk_val[e] = vval;
                                    dot_q2v_part += (q_reg[e] * q_reg[e]) * vval;
                                }
                            }
                        } else {
                            for (int d = lane; d < D; d += WARP_SIZE) {
                                float qv = load_elem_f32(q_row_raw, d, q_dtype);
                                dot_q2v_part += (qv * qv) * vk[d];
                            }
                        }
                        const float second = 0.5f * scale * scale * warp_reduce_sum(dot_q2v_part);
                        const float rad = rad_h[g];
                        const float reach = scale * q_norm * rad;
                        float w_var = 0.0f;
                        float w_rad = 0.0f;
                        if (second < reach) {
                            w_var = ds * scale * scale;
                        } else if (reach < second) {
                            if (q_norm > 1e-12f) w_rad = ds * scale * rad / q_norm;
                        } else {
                            w_var = 0.5f * ds * scale * scale;
                            if (q_norm > 1e-12f) w_rad = 0.5f * ds * scale * rad / q_norm;
                        }
                        if (q_in_reg) {
                            if (k_vec8_ok) {
                                const int d0 = lane * 8;
                                if (d0 < D) {
                                    float sk8[8];
                                    load_vec8_fp32(sk, d0, sk8);
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) {
                                        dq_reg[j] += w_k * sk8[j] + (w_var * vk_val[j] + w_rad) * q_reg[j];
                                    }
                                }
                            } else if (k_vec4_ok) {
                                #pragma unroll
                                for (int g4 = 0; g4 < REG_ELEMS / 4; ++g4) {
                                    int d0 = (lane + g4 * WARP_SIZE) * 4;
                                    if (d0 < D) {
                                        float sk4[4];
                                        load_vec4_fp32(sk, d0, sk4);
                                        #pragma unroll
                                        for (int j = 0; j < 4; ++j) {
                                            dq_reg[g4 * 4 + j] += w_k * sk4[j] + (w_var * vk_val[g4 * 4 + j] + w_rad) * q_reg[g4 * 4 + j];
                                        }
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int e = 0; e < REG_ELEMS; ++e) {
                                    int d = lane + e * WARP_SIZE;
                                    if (d < D) dq_reg[e] += w_k * sk[d] + (w_var * vk_val[e] + w_rad) * q_reg[e];
                                }
                            }
                        } else {
                            float* dq_dst = out_d_ql + row * D;
                            for (int d = lane; d < D; d += WARP_SIZE) {
                                float qv = load_elem_f32(q_row_raw, d, q_dtype);
                                dq_dst[d] += w_k * sk[d] + (w_var * vk[d] + w_rad) * qv;
                            }
                        }
                    } else {
                        if (q_in_reg) {
                            if (k_vec8_ok) {
                                const int d0 = lane * 8;
                                if (d0 < D) {
                                    float sk8[8];
                                    load_vec8_fp32(sk, d0, sk8);
                                    #pragma unroll
                                    for (int j = 0; j < 8; ++j) dq_reg[j] += w_k * sk8[j];
                                }
                            } else if (k_vec4_ok) {
                                #pragma unroll
                                for (int g4 = 0; g4 < REG_ELEMS / 4; ++g4) {
                                    int d0 = (lane + g4 * WARP_SIZE) * 4;
                                    if (d0 < D) {
                                        float sk4[4];
                                        load_vec4_fp32(sk, d0, sk4);
                                        #pragma unroll
                                        for (int j = 0; j < 4; ++j) dq_reg[g4 * 4 + j] += w_k * sk4[j];
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int e = 0; e < REG_ELEMS; ++e) {
                                    int d = lane + e * WARP_SIZE;
                                    if (d < D) dq_reg[e] += w_k * sk[d];
                                }
                            }
                        } else {
                            float* dq_dst = out_d_ql + row * D;
                            for (int d = lane; d < D; d += WARP_SIZE) dq_dst[d] += w_k * sk[d];
                        }
                    }
                }
            }
        }
    }

    // Store final dQ
    if (q_in_reg) {
        float* dq_dst = dq_dst_row;
        if (k_vec8_ok) {
            const int d0 = lane * 8;
            if (d0 < D) store_vec8_fp32(dq_dst, d0, dq_reg);
        } else if (k_vec4_ok) {
            #pragma unroll
            for (int g = 0; g < REG_ELEMS / 4; ++g) {
                int d0 = (lane + g * WARP_SIZE) * 4;
                if (d0 < D) store_vec4_fp32(dq_dst, d0, &dq_reg[g * 4]);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < REG_ELEMS; ++e) {
                int d = lane + e * WARP_SIZE;
                if (d < D) dq_dst[d] = dq_reg[e];
            }
        }
    }
}

// Primary Block 2 Backward Kernel (D, Dv <= 128, non-Jensen fast path -> <= 72-80 regs, 0 spills).
template <typename Traits>
__global__ void __launch_bounds__(Traits::BWD_WARPS_PER_CTA * WARP_SIZE, Traits::BWD_MIN_BLOCKS)
gtree_leaf_bwd_kernel(
    const float* __restrict__ d_out,
    const float* __restrict__ d_lse,
    const void*  __restrict__ ql,
    int32_t q_dtype,
    const float* __restrict__ out,
    const float* __restrict__ lse,
    GTreeLeafPageDesc pages,
    GTreeMetaDesc meta,
    const int32_t* __restrict__ leaf_ids,
    const uint8_t* __restrict__ leaf_act,
    const float*   __restrict__ leaf_bias,
    const int32_t* __restrict__ sum_gids,
    const float*   __restrict__ sum_logits,
    const uint8_t* __restrict__ sum_valid,
    int32_t C,
    int32_t B,
    int32_t T_sum,
    float scale,
    int32_t need_d_leaf_bias,
    int32_t need_d_sum_logits,
    int32_t jensen_logits,
    float* __restrict__ out_d_ql,
    float* __restrict__ out_d_leaf_bias,
    float* __restrict__ out_d_sum_logits
) {
    const int warp_id = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * Traits::BWD_WARPS_PER_CTA + warp_id;
    const int64_t total_rows = static_cast<int64_t>(pages.H) * C;
    if (row >= total_rows) return;

    leaf_bwd_body<4, false, true>(
        d_out, d_lse, ql, q_dtype, out, lse, pages, meta,
        leaf_ids, leaf_act, leaf_bias, sum_gids, sum_logits, sum_valid,
        C, B, T_sum, scale, need_d_leaf_bias, need_d_sum_logits, jensen_logits,
        out_d_ql, out_d_leaf_bias, out_d_sum_logits, row
    );
}

// D <= 256 + Jensen Block 2 Backward Fast Kernel (128-bit uint4/float4, single var_k load, 0 spills).
template <typename Traits>
__global__ void __launch_bounds__(Traits::BWD_WARPS_PER_CTA * WARP_SIZE, Traits::BWD_MIN_BLOCKS_D256)
gtree_leaf_bwd_d256_kernel(
    const float* __restrict__ d_out,
    const float* __restrict__ d_lse,
    const void*  __restrict__ ql,
    int32_t q_dtype,
    const float* __restrict__ out,
    const float* __restrict__ lse,
    GTreeLeafPageDesc pages,
    GTreeMetaDesc meta,
    const int32_t* __restrict__ leaf_ids,
    const uint8_t* __restrict__ leaf_act,
    const float*   __restrict__ leaf_bias,
    const int32_t* __restrict__ sum_gids,
    const float*   __restrict__ sum_logits,
    const uint8_t* __restrict__ sum_valid,
    int32_t C,
    int32_t B,
    int32_t T_sum,
    float scale,
    int32_t need_d_leaf_bias,
    int32_t need_d_sum_logits,
    int32_t jensen_logits,
    float* __restrict__ out_d_ql,
    float* __restrict__ out_d_leaf_bias,
    float* __restrict__ out_d_sum_logits
) {
    const int warp_id = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * Traits::BWD_WARPS_PER_CTA + warp_id;
    const int64_t total_rows = static_cast<int64_t>(pages.H) * C;
    if (row >= total_rows) return;

    leaf_bwd_body<8, true, true>(
        d_out, d_lse, ql, q_dtype, out, lse, pages, meta,
        leaf_ids, leaf_act, leaf_bias, sum_gids, sum_logits, sum_valid,
        C, B, T_sum, scale, need_d_leaf_bias, need_d_sum_logits, jensen_logits,
        out_d_ql, out_d_leaf_bias, out_d_sum_logits, row
    );
}

// General >256 head-dim fallback Block 2 Backward Kernel.
template <typename Traits>
__global__ void __launch_bounds__(Traits::BWD_WARPS_PER_CTA * WARP_SIZE, Traits::BWD_MIN_BLOCKS_LARGE)
gtree_leaf_bwd_general_kernel(
    const float* __restrict__ d_out,
    const float* __restrict__ d_lse,
    const void*  __restrict__ ql,
    int32_t q_dtype,
    const float* __restrict__ out,
    const float* __restrict__ lse,
    GTreeLeafPageDesc pages,
    GTreeMetaDesc meta,
    const int32_t* __restrict__ leaf_ids,
    const uint8_t* __restrict__ leaf_act,
    const float*   __restrict__ leaf_bias,
    const int32_t* __restrict__ sum_gids,
    const float*   __restrict__ sum_logits,
    const uint8_t* __restrict__ sum_valid,
    int32_t C,
    int32_t B,
    int32_t T_sum,
    float scale,
    int32_t need_d_leaf_bias,
    int32_t need_d_sum_logits,
    int32_t jensen_logits,
    float* __restrict__ out_d_ql,
    float* __restrict__ out_d_leaf_bias,
    float* __restrict__ out_d_sum_logits
) {
    const int warp_id = threadIdx.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * Traits::BWD_WARPS_PER_CTA + warp_id;
    const int64_t total_rows = static_cast<int64_t>(pages.H) * C;
    if (row >= total_rows) return;

    leaf_bwd_body<8, true, false>(
        d_out, d_lse, ql, q_dtype, out, lse, pages, meta,
        leaf_ids, leaf_act, leaf_bias, sum_gids, sum_logits, sum_valid,
        C, B, T_sum, scale, need_d_leaf_bias, need_d_sum_logits, jensen_logits,
        out_d_ql, out_d_leaf_bias, out_d_sum_logits, row
    );
}

}  // namespace gtree_cuda
