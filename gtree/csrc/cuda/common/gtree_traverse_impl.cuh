#pragma once

#include "gtree_cuda_common.cuh"

namespace gtree_cuda {

// Block 1 CUDA Kernel: Sublinear Tree Traversal + Inline Online-Softmax Summary Accumulation.
//
// Features:
//   - Dedicated fast paths for D, Dv <= 128 (REG_ELEMS=4) and D, Dv <= 256 + jensen_logits
//     (REG_ELEMS=8, ASSUME_IN_REG=true, ALLOW_QLOGIT=false).
//   - Vectorized float4 / 2x float4 loads for qh, mean_k, mean_v, var_k in blocked lane layout.
//   - Register-cached top-b argmax for kc <= 128 (zero inner SMEM scans or __syncwarp).
//   - Two-pass level summary merge: coalesced 32-lane summary output writes and single
//     per-level o_reg rescale.
//   - Multi-warp cooperative traversal (8 warps/row) for low-C / C=1 inference up to D <= 256
//     and jensen_logits / jensen_select.

template <int REG_ELEMS, bool ALLOW_QLOGIT, bool ALLOW_JENSEN, bool ASSUME_IN_REG = false>
__device__ __forceinline__ void traverse_warp_body(
    const void* __restrict__ qh,
    int32_t q_dtype,
    const void* __restrict__ qlogit,
    int32_t ql_dtype,
    const GTreeMetaDesc& meta,
    int32_t C,
    float scale,
    int32_t budget_kind,
    float mass_p,
    const int32_t* __restrict__ k_hard,
    int32_t jensen_sel,
    int32_t jensen_log,
    int32_t max_k,
    int32_t max_b,
    int32_t T_sum,
    int32_t T_sets,
    int32_t* __restrict__ out_leaf_ids,
    uint8_t* __restrict__ out_leaf_act,
    int32_t* __restrict__ out_sum_gids,
    float*   __restrict__ out_sum_logits,
    uint8_t* __restrict__ out_sum_valid,
    float*   __restrict__ out_sum_m,
    float*   __restrict__ out_sum_l,
    float*   __restrict__ out_sum_o,
    int64_t* __restrict__ out_scored,
    float*   __restrict__ out_expected,
    int32_t* __restrict__ out_sets,
    uint8_t* wmem,
    int64_t row
) {
    const int lane    = threadIdx.x & 31;
    const int32_t h   = static_cast<int32_t>(row / C);
    const int32_t D   = meta.D;
    const int32_t Dv  = meta.Dv;
    const int32_t M_all  = meta.M_all;
    const int32_t depth  = meta.depth;
    const int32_t fanout = meta.fanout;
    const int32_t b_leaf = meta.beams[depth - 1];

    const size_t stride_f32 = static_cast<size_t>(max_k);
    const size_t stride_b   = static_cast<size_t>(max_b);
    float*   s_sel      = reinterpret_cast<float*>(wmem);
    float*   s_log      = s_sel + stride_f32;
    int32_t* cand_local = reinterpret_cast<int32_t*>(s_log + stride_f32);
    int32_t* cand_gid   = cand_local + stride_f32;
    int32_t* kept_prev  = cand_gid + stride_f32;
    int32_t* kept_curr  = kept_prev + stride_b;
    uint8_t* flags      = reinterpret_cast<uint8_t*>(kept_curr + stride_b);
    uint8_t* cand_valid = flags;
    uint8_t* is_kept    = flags + max_k;
    uint8_t* parent_a   = flags + 2 * max_k;
    uint8_t* parent_b   = flags + 3 * max_k;

    const bool q_in_reg = (ASSUME_IN_REG || REG_ELEMS == 4) ? true : (D  <= REG_ELEMS * WARP_SIZE);
    const bool o_in_reg = (ASSUME_IN_REG || REG_ELEMS == 4) ? true : (Dv <= REG_ELEMS * WARP_SIZE);
    const bool k_vec_layout = q_in_reg && ((D  & 3) == 0);
    const bool v_vec_layout = o_in_reg && ((Dv & 3) == 0);
    const bool same_q     = !ALLOW_QLOGIT || (qlogit == nullptr);
    const bool use_jensen = ALLOW_JENSEN && (jensen_sel != 0 || jensen_log != 0);

    const uint8_t* q_row_raw  = reinterpret_cast<const uint8_t*>(qh) + row * D * dtype_bytes_dev(q_dtype);
    const uint8_t* ql_row_raw = same_q
        ? q_row_raw
        : (reinterpret_cast<const uint8_t*>(qlogit) + row * D * dtype_bytes_dev(ql_dtype));

    const float*   mk_h  = meta.mean_k + static_cast<int64_t>(h) * M_all * D;
    const float*   mv_h  = meta.mean_v + static_cast<int64_t>(h) * M_all * Dv;
    const int32_t* cnt_h = meta.count + static_cast<int64_t>(h) * M_all;
    const float*   lc_h  = meta.log_cnt + static_cast<int64_t>(h) * M_all;
    const float*   rad_h = use_jensen ? (meta.radius + static_cast<int64_t>(h) * M_all) : nullptr;
    const float*   var_h = use_jensen ? (meta.var_k  + static_cast<int64_t>(h) * M_all * D) : nullptr;

    // One unified register layout per side (vec8 -> lane*8, vec4 -> (lane+g*32)*4, scalar -> lane+e*32)
    // shared across q_reg, ql_reg, ck, vk (K side) and o_reg, cv, out_sum_o (V side).
    const bool k_vec8_ok = (REG_ELEMS == 8) && k_vec_layout && ((D & 7) == 0)
        && is_vec8_ptr_aligned(q_row_raw) && is_vec8_ptr_aligned(mk_h)
        && (same_q || is_vec8_ptr_aligned(ql_row_raw))
        && (!use_jensen || is_vec8_ptr_aligned(var_h));
    const bool k_vec4_ok = !k_vec8_ok && k_vec_layout
        && is_vec4_ptr_aligned(q_row_raw, q_dtype) && is_vec4_ptr_aligned(mk_h, GTREE_F32)
        && (same_q || is_vec4_ptr_aligned(ql_row_raw, ql_dtype))
        && (!use_jensen || is_vec4_ptr_aligned(var_h, GTREE_F32));

    const bool v_vec8_ok = (REG_ELEMS == 8) && v_vec_layout && ((Dv & 7) == 0)
        && is_vec8_ptr_aligned(mv_h) && is_vec8_ptr_aligned(out_sum_o + row * Dv);
    const bool v_vec4_ok = !v_vec8_ok && v_vec_layout
        && is_vec4_ptr_aligned(mv_h, GTREE_F32) && is_vec4_ptr_aligned(out_sum_o + row * Dv, GTREE_F32);

    float q_reg[REG_ELEMS];
    float ql_reg[ALLOW_QLOGIT ? REG_ELEMS : 1];
    float o_reg[REG_ELEMS];

    float q_sq_part  = 0.0f;
    float ql_sq_part = 0.0f;
    if (q_in_reg) {
        if (k_vec8_ok) {
            const int d0 = lane * 8;
            if (d0 < D) {
                load_vec8_f32(q_row_raw, d0, q_dtype, q_reg);
                #pragma unroll
                for (int j = 0; j < 8; ++j) q_sq_part += q_reg[j] * q_reg[j];
            } else {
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
                    for (int j = 0; j < 4; ++j) {
                        q_reg[g * 4 + j] = qv[j];
                        q_sq_part += qv[j] * qv[j];
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) q_reg[g * 4 + j] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (int e = 0; e < REG_ELEMS; ++e) {
                int d = lane + e * WARP_SIZE;
                float vq = (d < D) ? load_elem_f32(q_row_raw, d, q_dtype) : 0.0f;
                q_reg[e] = vq;
                q_sq_part += vq * vq;
            }
        }
        if constexpr (ALLOW_QLOGIT) {
            if (!same_q) {
                if (k_vec8_ok) {
                    const int d0 = lane * 8;
                    if (d0 < D) {
                        load_vec8_f32(ql_row_raw, d0, ql_dtype, ql_reg);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) ql_sq_part += ql_reg[j] * ql_reg[j];
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) ql_reg[j] = 0.0f;
                    }
                } else if (k_vec4_ok) {
                    #pragma unroll
                    for (int g = 0; g < REG_ELEMS / 4; ++g) {
                        int d0 = (lane + g * WARP_SIZE) * 4;
                        if (d0 < D) {
                            float qv[4];
                            load_vec4_f32(ql_row_raw, d0, ql_dtype, qv);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                ql_reg[g * 4 + j] = qv[j];
                                ql_sq_part += qv[j] * qv[j];
                            }
                        } else {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) ql_reg[g * 4 + j] = 0.0f;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < REG_ELEMS; ++e) {
                        int d = lane + e * WARP_SIZE;
                        float vl = (d < D) ? load_elem_f32(ql_row_raw, d, ql_dtype) : 0.0f;
                        ql_reg[e] = vl;
                        ql_sq_part += vl * vl;
                    }
                }
            }
        }
    } else {
        for (int d = lane; d < D; d += WARP_SIZE) {
            float vq = load_elem_f32(q_row_raw, d, q_dtype);
            q_sq_part += vq * vq;
            if constexpr (ALLOW_QLOGIT) {
                if (!same_q) {
                    float vl = load_elem_f32(ql_row_raw, d, ql_dtype);
                    ql_sq_part += vl * vl;
                }
            }
        }
    }
    const float q_norm  = use_jensen ? sqrtf(warp_reduce_sum(q_sq_part)) : 0.0f;
    const float ql_norm = (use_jensen && !same_q) ? sqrtf(warp_reduce_sum(ql_sq_part)) : q_norm;

    if (o_in_reg) {
        #pragma unroll
        for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] = 0.0f;
    } else {
        float* o_dst = out_sum_o + row * Dv;
        for (int d = lane; d < Dv; d += WARP_SIZE) o_dst[d] = 0.0f;
    }

    float m_s = NEG_INF;
    float l_s = 0.0f;
    bool has_sum = false;
    int64_t row_scored = 0;
    bool has_parent_mask = false;
    const int32_t kh_val = (budget_kind == GTREE_BUDGET_HEAD && k_hard != nullptr) ? k_hard[row] : b_leaf;

    int32_t sum_off = 0;
    int32_t set_off = 0;

    for (int32_t i = 0; i < depth; ++i) {
        const int32_t off = meta.level_offsets[i];
        const int32_t b   = meta.beams[i];
        const int32_t kc  = (i == 0) ? meta.level_sizes[0] : (meta.beams[i - 1] * fanout);
        GTREE_INVARIANT(kc <= max_k);
        GTREE_INVARIANT(b <= max_b);

        int32_t valid_part = 0;
        for (int32_t k = lane; k < kc; k += WARP_SIZE) {
            int32_t loc = (i == 0) ? k : (kept_prev[k / fanout] * fanout + (k % fanout));
            int32_t g   = off + loc;
            bool v = (cnt_h[g] > 0) && (!has_parent_mask || parent_a[k] != 0);
            cand_local[k] = loc;
            cand_gid[k]   = g;
            is_kept[k]    = 0;
            cand_valid[k] = v ? 1 : 0;
            if (!v) {
                s_sel[k] = NEG_LOGIT;
                s_log[k] = NEG_LOGIT;
            } else {
                ++valid_part;
            }
        }
        row_scored += static_cast<int64_t>(warp_reduce_sum(static_cast<float>(valid_part)));
        __syncwarp();

        for (int32_t k = 0; k < kc; ++k) {
            if (cand_valid[k] == 0) continue;
            const int32_t g = cand_gid[k];
            const float* ck = mk_h + static_cast<int64_t>(g) * D;
            const float* vk = use_jensen ? (var_h + static_cast<int64_t>(g) * D) : nullptr;

            float dot_q  = 0.0f;
            float dot_ql = 0.0f;
            float dot_j  = 0.0f;
            float dot_jl = 0.0f;
            if (q_in_reg) {
                if (k_vec8_ok) {
                    const int d0 = lane * 8;
                    if (d0 < D) {
                        float ck8[8];
                        load_vec8_fp32(ck, d0, ck8);
                        dot_q = (q_reg[0] * ck8[0] + q_reg[1] * ck8[1] + q_reg[2] * ck8[2] + q_reg[3] * ck8[3])
                              + (q_reg[4] * ck8[4] + q_reg[5] * ck8[5] + q_reg[6] * ck8[6] + q_reg[7] * ck8[7]);
                        if constexpr (ALLOW_QLOGIT) {
                            if (!same_q) {
                                dot_ql = (ql_reg[0] * ck8[0] + ql_reg[1] * ck8[1] + ql_reg[2] * ck8[2] + ql_reg[3] * ck8[3])
                                       + (ql_reg[4] * ck8[4] + ql_reg[5] * ck8[5] + ql_reg[6] * ck8[6] + ql_reg[7] * ck8[7]);
                            }
                        }
                        if constexpr (ALLOW_JENSEN) {
                            if (use_jensen) {
                                float vv8[8];
                                load_vec8_fp32(vk, d0, vv8);
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    dot_j += (q_reg[j] * q_reg[j]) * vv8[j];
                                    if constexpr (ALLOW_QLOGIT) {
                                        if (!same_q && jensen_log) dot_jl += (ql_reg[j] * ql_reg[j]) * vv8[j];
                                    }
                                }
                            }
                        }
                    }
                } else if (k_vec4_ok) {
                    #pragma unroll
                    for (int g4 = 0; g4 < REG_ELEMS / 4; ++g4) {
                        int d0 = (lane + g4 * WARP_SIZE) * 4;
                        if (d0 < D) {
                            float ck4[4];
                            load_vec4_fp32(ck, d0, ck4);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float qv = q_reg[g4 * 4 + j];
                                dot_q += qv * ck4[j];
                                if constexpr (ALLOW_QLOGIT) {
                                    if (!same_q) dot_ql += ql_reg[g4 * 4 + j] * ck4[j];
                                }
                            }
                            if constexpr (ALLOW_JENSEN) {
                                if (use_jensen) {
                                    float vv4[4];
                                    load_vec4_fp32(vk, d0, vv4);
                                    #pragma unroll
                                    for (int j = 0; j < 4; ++j) {
                                        const float qv = q_reg[g4 * 4 + j];
                                        dot_j += (qv * qv) * vv4[j];
                                        if constexpr (ALLOW_QLOGIT) {
                                            if (!same_q && jensen_log) {
                                                const float qlv = ql_reg[g4 * 4 + j];
                                                dot_jl += (qlv * qlv) * vv4[j];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < REG_ELEMS; ++e) {
                        int d = lane + e * WARP_SIZE;
                        if (d < D) {
                            float kval = ck[d];
                            dot_q += q_reg[e] * kval;
                            if constexpr (ALLOW_QLOGIT) {
                                if (!same_q) dot_ql += ql_reg[e] * kval;
                            }
                            if constexpr (ALLOW_JENSEN) {
                                if (use_jensen) {
                                    float vv = vk[d];
                                    dot_j += (q_reg[e] * q_reg[e]) * vv;
                                    if constexpr (ALLOW_QLOGIT) {
                                        if (!same_q && jensen_log) dot_jl += (ql_reg[e] * ql_reg[e]) * vv;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (int d = lane; d < D; d += WARP_SIZE) {
                    float kval = ck[d];
                    float vq   = load_elem_f32(q_row_raw, d, q_dtype);
                    dot_q += vq * kval;
                    if constexpr (ALLOW_QLOGIT) {
                        if (!same_q) dot_ql += load_elem_f32(ql_row_raw, d, ql_dtype) * kval;
                    }
                    if constexpr (ALLOW_JENSEN) {
                        if (use_jensen) {
                            float vv = vk[d];
                            dot_j += (vq * vq) * vv;
                            if constexpr (ALLOW_QLOGIT) {
                                if (!same_q && jensen_log) {
                                    float vl = load_elem_f32(ql_row_raw, d, ql_dtype);
                                    dot_jl += (vl * vl) * vv;
                                }
                            }
                        }
                    }
                }
            }

            dot_q = warp_reduce_sum(dot_q);
            const float lcg = lc_h[g];
            const float base0 = scale * dot_q + lcg;
            float sv = base0;
            float slv = base0;
            if constexpr (ALLOW_JENSEN) {
                if (use_jensen) {
                    float sec = 0.5f * scale * scale * warp_reduce_sum(dot_j);
                    float rch = scale * q_norm * rad_h[g];
                    float jv  = fminf(sec, rch);
                    if (jensen_sel) sv = base0 + jv;
                    if (same_q && jensen_log) slv = base0 + jv;
                }
            }
            if constexpr (ALLOW_QLOGIT) {
                if (!same_q) {
                    dot_ql = warp_reduce_sum(dot_ql);
                    float bl = scale * dot_ql + lcg;
                    if constexpr (ALLOW_JENSEN) {
                        if (use_jensen && jensen_log) {
                            float sec_l = 0.5f * scale * scale * warp_reduce_sum(dot_jl);
                            float rch_l = scale * ql_norm * rad_h[g];
                            bl += fminf(sec_l, rch_l);
                        }
                    }
                    slv = bl;
                }
            }
            if (lane == 0) {
                s_sel[k] = sv;
                s_log[k] = slv;
            }
        }
        __syncwarp();

        const int32_t b_eff = (b < kc) ? b : kc;

        float lse_lv = 0.0f;
        if (budget_kind == GTREE_BUDGET_MASS) {
            float local_mx = NEG_INF;
            for (int32_t k = lane; k < kc; k += WARP_SIZE) local_mx = fmaxf(local_mx, s_sel[k]);
            float mx = warp_reduce_max(local_mx);
            float local_se = 0.0f;
            for (int32_t k = lane; k < kc; k += WARP_SIZE) local_se += expf(s_sel[k] - mx);
            lse_lv = mx + logf(warp_reduce_sum(local_se));
        }

        int32_t head_w = b_eff;
        if (budget_kind == GTREE_BUDGET_HEAD) {
            head_w = (i == depth - 1) ? kh_val : head_width_dev(kh_val, fanout, depth - 1 - i, 4, b_eff);
            if (head_w < 1) head_w = 1;
            if (head_w > b_eff) head_w = b_eff;
        }

        float mass_cum = 0.0f;
        if ((ASSUME_IN_REG || REG_ELEMS == 4) && kc <= 128) {
            float    reg_s[4];
            uint32_t reg_k_mask = 0u;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int32_t k = lane + m * WARP_SIZE;
                reg_s[m] = (k < kc) ? s_sel[k] : NEG_INF;
                if (k >= kc) reg_k_mask |= (1u << m);
            }
            for (int32_t j = 0; j < b_eff; ++j) {
                float best_v = NEG_INF;
                int32_t best_p = kc;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int32_t k = lane + m * WARP_SIZE;
                    if (k < kc && ((reg_k_mask & (1u << m)) == 0u)) {
                        float v = reg_s[m];
                        if ((best_p >= kc) || (v > best_v) || (v == best_v && k < best_p) || (isnan(best_v) && !isnan(v))) {
                            best_v = v;
                            best_p = k;
                        }
                    }
                }
                ValPos vp = warp_reduce_argmax(best_v, best_p, kc);
                GTREE_INVARIANT(vp.pos >= 0 && vp.pos < kc);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (lane + m * WARP_SIZE == vp.pos) reg_k_mask |= (1u << m);
                }
                bool act = true;
                if (budget_kind == GTREE_BUDGET_HEAD) {
                    act = (j < head_w);
                } else if (budget_kind == GTREE_BUDGET_MASS) {
                    if (j > 0) {
                        bool vt = (vp.val > -5e8f);
                        act = (mass_p >= 1.0f) ? vt : ((mass_cum < mass_p) && vt);
                    }
                    mass_cum += expf(vp.val - lse_lv);
                }
                if (lane == 0) {
                    const bool slot_valid = (cand_valid[vp.pos] != 0);
                    is_kept[vp.pos] = (act && slot_valid) ? 2 : 1;
                    kept_curr[j] = cand_local[vp.pos];
                    parent_b[j] = act ? 1 : 0;
                }
            }
            __syncwarp();
        } else {
            for (int32_t j = 0; j < b_eff; ++j) {
                float best_v = NEG_INF;
                int32_t best_p = kc;
                for (int32_t k = lane; k < kc; k += WARP_SIZE) {
                    if (is_kept[k] == 0) {
                        float v = s_sel[k];
                        if ((best_p >= kc) || (v > best_v) || (v == best_v && k < best_p) || (isnan(best_v) && !isnan(v))) {
                            best_v = v;
                            best_p = k;
                        }
                    }
                }
                ValPos vp = warp_reduce_argmax(best_v, best_p, kc);
                GTREE_INVARIANT(vp.pos >= 0 && vp.pos < kc);
                bool act = true;
                if (budget_kind == GTREE_BUDGET_HEAD) {
                    act = (j < head_w);
                } else if (budget_kind == GTREE_BUDGET_MASS) {
                    if (j > 0) {
                        bool vt = (vp.val > -5e8f);
                        act = (mass_p >= 1.0f) ? vt : ((mass_cum < mass_p) && vt);
                    }
                    mass_cum += expf(vp.val - lse_lv);
                }
                if (lane == 0) {
                    const bool slot_valid = (cand_valid[vp.pos] != 0);
                    is_kept[vp.pos] = (act && slot_valid) ? 2 : 1;
                    kept_curr[j] = cand_local[vp.pos];
                    parent_b[j] = act ? 1 : 0;
                }
                __syncwarp();
            }
        }

        int32_t* sg_out = out_sum_gids + row * T_sum + sum_off;
        float*   sl_out = out_sum_logits + row * T_sum + sum_off;
        uint8_t* sv_out = out_sum_valid + row * T_sum + sum_off;

        float mx_lv = NEG_INF;
        for (int32_t k = lane; k < kc; k += WARP_SIZE) {
            const int32_t g = cand_gid[k];
            const bool is_sum = (cand_valid[k] != 0) && (is_kept[k] != 2);
            sg_out[k] = g;
            sv_out[k] = is_sum ? 1 : 0;
            const float lv = is_sum ? s_log[k] : NEG_LOGIT;
            sl_out[k] = lv;
            if (is_sum) mx_lv = fmaxf(mx_lv, s_log[k]);
        }
        mx_lv = warp_reduce_max(mx_lv);
        const bool has_lv = isfinite(mx_lv);

        if (has_lv) {
            float l_lv_part = 0.0f;
            for (int32_t k = lane; k < kc; k += WARP_SIZE) {
                const bool is_sum = (cand_valid[k] != 0) && (is_kept[k] != 2);
                if (is_sum) l_lv_part += expf(s_log[k] - mx_lv);
            }
            const float l_lv = warp_reduce_sum(l_lv_part);
            const float m_new = has_sum ? fmaxf(m_s, mx_lv) : mx_lv;
            const float alpha_old = has_sum ? expf(m_s - m_new) : 0.0f;
            const float alpha_lv  = expf(mx_lv - m_new);
            l_s = l_s * alpha_old + l_lv * alpha_lv;
            m_s = m_new;
            has_sum = true;

            if (o_in_reg) {
                if (alpha_old != 1.0f) {
                    #pragma unroll
                    for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] *= alpha_old;
                }
            } else {
                float* o_dst = out_sum_o + row * Dv;
                for (int d = lane; d < Dv; d += WARP_SIZE) o_dst[d] *= alpha_old;
            }

            for (int32_t k = 0; k < kc; ++k) {
                if (!((cand_valid[k] != 0) && (is_kept[k] != 2))) continue;
                const int32_t g = cand_gid[k];
                const float w = expf(s_log[k] - m_s);
                const float* cv = mv_h + static_cast<int64_t>(g) * Dv;
                if (o_in_reg) {
                    if (v_vec8_ok) {
                        const int d0 = lane * 8;
                        if (d0 < Dv) {
                            float cv8[8];
                            load_vec8_fp32(cv, d0, cv8);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) o_reg[j] += w * cv8[j];
                        }
                    } else if (v_vec4_ok) {
                        #pragma unroll
                        for (int g4 = 0; g4 < REG_ELEMS / 4; ++g4) {
                            int d0 = (lane + g4 * WARP_SIZE) * 4;
                            if (d0 < Dv) {
                                float cv4[4];
                                load_vec4_fp32(cv, d0, cv4);
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) o_reg[g4 * 4 + j] += w * cv4[j];
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int e = 0; e < REG_ELEMS; ++e) {
                            int d = lane + e * WARP_SIZE;
                            if (d < Dv) o_reg[e] += w * cv[d];
                        }
                    }
                } else {
                    float* o_dst = out_sum_o + row * Dv;
                    for (int d = lane; d < Dv; d += WARP_SIZE) o_dst[d] += w * cv[d];
                }
            }
        }

        if (out_sets != nullptr) {
            int32_t* dst_s = out_sets + row * T_sets + set_off;
            int32_t k0 = (b_eff > 0) ? kept_curr[0] : 0;
            for (int32_t j = lane; j < b; j += WARP_SIZE) {
                if (j < b_eff) {
                    dst_s[j] = (budget_kind == GTREE_BUDGET_FIXED || parent_b[j]) ? kept_curr[j] : k0;
                } else {
                    dst_s[j] = k0;
                }
            }
        }

        if (i < depth - 1) {
            for (int32_t j = lane; j < b; j += WARP_SIZE) {
                kept_prev[j] = (j < b_eff) ? kept_curr[j] : 0;
            }
            if (budget_kind != GTREE_BUDGET_FIXED) {
                has_parent_mask = true;
                int32_t next_kc = b * fanout;
                for (int32_t k = lane; k < next_kc; k += WARP_SIZE) {
                    int32_t p_idx = k / fanout;
                    parent_a[k] = (p_idx < b_eff) ? parent_b[p_idx] : 0;
                }
            }
            __syncwarp();
        } else {
            int32_t* leaf_dst = out_leaf_ids + row * b_leaf;
            float exp_part = 0.0f;
            for (int32_t j = lane; j < b_leaf; j += WARP_SIZE) {
                if (j < b_eff) {
                    leaf_dst[j] = kept_curr[j];
                    if (budget_kind != GTREE_BUDGET_FIXED) {
                        uint8_t a = parent_b[j];
                        out_leaf_act[row * b_leaf + j] = a;
                        if (a) exp_part += static_cast<float>(cnt_h[off + kept_curr[j]]);
                    }
                } else {
                    leaf_dst[j] = 0;
                    if (budget_kind != GTREE_BUDGET_FIXED) {
                        out_leaf_act[row * b_leaf + j] = 0;
                    }
                }
            }
            if (budget_kind != GTREE_BUDGET_FIXED && out_expected != nullptr) {
                float exp_tot = warp_reduce_sum(exp_part);
                if (lane == 0) out_expected[row] = exp_tot;
            }
        }

        sum_off += kc;
        set_off += b;
    }

    if (lane == 0) {
        out_sum_m[row]  = has_sum ? m_s : -INFINITY;
        out_sum_l[row]  = has_sum ? l_s : 0.0f;
        out_scored[row] = row_scored;
    }
    if (o_in_reg) {
        float* o_dst = out_sum_o + row * Dv;
        if (v_vec8_ok) {
            const int d0 = lane * 8;
            if (d0 < Dv) store_vec8_fp32(o_dst, d0, o_reg);
        } else if (v_vec4_ok) {
            #pragma unroll
            for (int g = 0; g < REG_ELEMS / 4; ++g) {
                int d0 = (lane + g * WARP_SIZE) * 4;
                if (d0 < Dv) store_vec4_fp32(o_dst, d0, &o_reg[g * 4]);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < REG_ELEMS; ++e) {
                int d = lane + e * WARP_SIZE;
                if (d < Dv) o_dst[d] = o_reg[e];
            }
        }
    }
}

// Primary Block 1 Traversal Kernel (D, Dv <= 128, same_q, non-Jensen -> 80 regs, 0 spills).
template <typename Traits>
__global__ void __launch_bounds__(Traits::TRAV_WARPS_PER_CTA * WARP_SIZE, Traits::TRAV_MIN_BLOCKS)
gtree_traverse_kernel(
    const void* __restrict__ qh,
    int32_t q_dtype,
    const void* __restrict__ qlogit,
    int32_t ql_dtype,
    GTreeMetaDesc meta,
    int32_t C,
    float scale,
    int32_t budget_kind,
    float mass_p,
    const int32_t* __restrict__ k_hard,
    int32_t jensen_sel,
    int32_t jensen_log,
    int32_t max_k,
    int32_t max_b,
    int32_t T_sum,
    int32_t T_sets,
    int32_t* __restrict__ out_leaf_ids,
    uint8_t* __restrict__ out_leaf_act,
    int32_t* __restrict__ out_sum_gids,
    float*   __restrict__ out_sum_logits,
    uint8_t* __restrict__ out_sum_valid,
    float*   __restrict__ out_sum_m,
    float*   __restrict__ out_sum_l,
    float*   __restrict__ out_sum_o,
    int64_t* __restrict__ out_scored,
    float*   __restrict__ out_expected,
    int32_t* __restrict__ out_sets
) {
    const int warp_id = threadIdx.x >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp_id;
    const int64_t total_rows = static_cast<int64_t>(meta.H) * C;
    if (row >= total_rows) return;

    extern __shared__ uint8_t smem_raw[];
    const size_t stride_f32  = static_cast<size_t>(max_k);
    const size_t stride_b    = static_cast<size_t>(max_b);
    const size_t flags_bytes = ((static_cast<size_t>(max_k) * 4 + 15) & ~size_t(15));
    const size_t warp_bytes  =
        (2 * stride_f32 + 2 * stride_f32 + 2 * stride_b) * sizeof(float) + flags_bytes;
    uint8_t* wmem = smem_raw + static_cast<size_t>(warp_id) * warp_bytes;

    traverse_warp_body<4, false, false, true>(
        qh, q_dtype, qlogit, ql_dtype, meta, C, scale, budget_kind, mass_p, k_hard,
        jensen_sel, jensen_log, max_k, max_b, T_sum, T_sets,
        out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
        out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets,
        wmem, row
    );
}

// D <= 256 + Jensen Fast Traversal Kernel (qlogit == nullptr, ASSUME_IN_REG=true -> lower regs, 0 spills).
template <typename Traits>
__global__ void __launch_bounds__(Traits::TRAV_WARPS_PER_CTA * WARP_SIZE, Traits::TRAV_MIN_BLOCKS_D256)
gtree_traverse_d256_kernel(
    const void* __restrict__ qh,
    int32_t q_dtype,
    const void* __restrict__ qlogit,
    int32_t ql_dtype,
    GTreeMetaDesc meta,
    int32_t C,
    float scale,
    int32_t budget_kind,
    float mass_p,
    const int32_t* __restrict__ k_hard,
    int32_t jensen_sel,
    int32_t jensen_log,
    int32_t max_k,
    int32_t max_b,
    int32_t T_sum,
    int32_t T_sets,
    int32_t* __restrict__ out_leaf_ids,
    uint8_t* __restrict__ out_leaf_act,
    int32_t* __restrict__ out_sum_gids,
    float*   __restrict__ out_sum_logits,
    uint8_t* __restrict__ out_sum_valid,
    float*   __restrict__ out_sum_m,
    float*   __restrict__ out_sum_l,
    float*   __restrict__ out_sum_o,
    int64_t* __restrict__ out_scored,
    float*   __restrict__ out_expected,
    int32_t* __restrict__ out_sets
) {
    const int warp_id = threadIdx.x >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp_id;
    const int64_t total_rows = static_cast<int64_t>(meta.H) * C;
    if (row >= total_rows) return;

    extern __shared__ uint8_t smem_raw[];
    const size_t stride_f32  = static_cast<size_t>(max_k);
    const size_t stride_b    = static_cast<size_t>(max_b);
    const size_t flags_bytes = ((static_cast<size_t>(max_k) * 4 + 15) & ~size_t(15));
    const size_t warp_bytes  =
        (2 * stride_f32 + 2 * stride_f32 + 2 * stride_b) * sizeof(float) + flags_bytes;
    uint8_t* wmem = smem_raw + static_cast<size_t>(warp_id) * warp_bytes;

    traverse_warp_body<8, false, true, true>(
        qh, q_dtype, qlogit, ql_dtype, meta, C, scale, budget_kind, mass_p, k_hard,
        jensen_sel, jensen_log, max_k, max_b, T_sum, T_sets,
        out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
        out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets,
        wmem, row
    );
}

// General Block 1 Traversal Kernel (handles qlogit != nullptr and D, Dv > 256).
template <typename Traits>
__global__ void __launch_bounds__(Traits::TRAV_WARPS_PER_CTA * WARP_SIZE, Traits::TRAV_MIN_BLOCKS_LARGE)
gtree_traverse_general_kernel(
    const void* __restrict__ qh,
    int32_t q_dtype,
    const void* __restrict__ qlogit,
    int32_t ql_dtype,
    GTreeMetaDesc meta,
    int32_t C,
    float scale,
    int32_t budget_kind,
    float mass_p,
    const int32_t* __restrict__ k_hard,
    int32_t jensen_sel,
    int32_t jensen_log,
    int32_t max_k,
    int32_t max_b,
    int32_t T_sum,
    int32_t T_sets,
    int32_t* __restrict__ out_leaf_ids,
    uint8_t* __restrict__ out_leaf_act,
    int32_t* __restrict__ out_sum_gids,
    float*   __restrict__ out_sum_logits,
    uint8_t* __restrict__ out_sum_valid,
    float*   __restrict__ out_sum_m,
    float*   __restrict__ out_sum_l,
    float*   __restrict__ out_sum_o,
    int64_t* __restrict__ out_scored,
    float*   __restrict__ out_expected,
    int32_t* __restrict__ out_sets
) {
    const int warp_id = threadIdx.x >> 5;
    const int warps_per_cta = blockDim.x >> 5;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp_id;
    const int64_t total_rows = static_cast<int64_t>(meta.H) * C;
    if (row >= total_rows) return;

    extern __shared__ uint8_t smem_raw[];
    const size_t stride_f32  = static_cast<size_t>(max_k);
    const size_t stride_b    = static_cast<size_t>(max_b);
    const size_t flags_bytes = ((static_cast<size_t>(max_k) * 4 + 15) & ~size_t(15));
    const size_t warp_bytes  =
        (2 * stride_f32 + 2 * stride_f32 + 2 * stride_b) * sizeof(float) + flags_bytes;
    uint8_t* wmem = smem_raw + static_cast<size_t>(warp_id) * warp_bytes;

    traverse_warp_body<8, true, true, false>(
        qh, q_dtype, qlogit, ql_dtype, meta, C, scale, budget_kind, mass_p, k_hard,
        jensen_sel, jensen_log, max_k, max_b, T_sum, T_sets,
        out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
        out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets,
        wmem, row
    );
}

template <typename Traits, int REG_ELEMS, bool ALLOW_JENSEN>
__device__ __forceinline__ void traverse_multiwarp_body(
    const void* __restrict__ qh,
    int32_t q_dtype,
    const GTreeMetaDesc& meta,
    int32_t C,
    float scale,
    int32_t budget_kind,
    float mass_p,
    const int32_t* __restrict__ k_hard,
    int32_t jensen_sel,
    int32_t jensen_log,
    int32_t max_k,
    int32_t max_b,
    int32_t T_sum,
    int32_t T_sets,
    int32_t* __restrict__ out_leaf_ids,
    uint8_t* __restrict__ out_leaf_act,
    int32_t* __restrict__ out_sum_gids,
    float*   __restrict__ out_sum_logits,
    uint8_t* __restrict__ out_sum_valid,
    float*   __restrict__ out_sum_m,
    float*   __restrict__ out_sum_l,
    float*   __restrict__ out_sum_o,
    int64_t* __restrict__ out_scored,
    float*   __restrict__ out_expected,
    int32_t* __restrict__ out_sets
) {
    constexpr int W = Traits::TRAV_MW_WARPS;
    const int lane    = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int tid     = threadIdx.x;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t total_rows = static_cast<int64_t>(meta.H) * C;
    if (row >= total_rows) return;

    const int32_t h      = static_cast<int32_t>(row / C);
    const int32_t D      = meta.D;
    const int32_t Dv     = meta.Dv;
    const int32_t M_all  = meta.M_all;
    const int32_t depth  = meta.depth;
    const int32_t fanout = meta.fanout;
    const int32_t b_leaf = meta.beams[depth - 1];
    const bool use_jensen = ALLOW_JENSEN && (jensen_sel != 0 || jensen_log != 0);

    extern __shared__ uint8_t smem_raw[];
    const size_t stride_f32  = static_cast<size_t>(max_k);
    const size_t stride_b    = static_cast<size_t>(max_b);
    const size_t flags_bytes = ((static_cast<size_t>(max_k) * 4 + 15) & ~size_t(15));
    const size_t trav_bytes  =
        (((2 * stride_f32 + 2 * stride_f32 + 2 * stride_b) * sizeof(float) + flags_bytes) + 15) & ~size_t(15);

    float*   s_sel      = reinterpret_cast<float*>(smem_raw);
    float*   s_log      = s_sel + stride_f32;
    int32_t* cand_local = reinterpret_cast<int32_t*>(s_log + stride_f32);
    int32_t* cand_gid   = cand_local + stride_f32;
    int32_t* kept_prev  = cand_gid + stride_f32;
    int32_t* kept_curr  = kept_prev + stride_b;
    uint8_t* flags      = reinterpret_cast<uint8_t*>(kept_curr + stride_b);
    uint8_t* cand_valid = flags;
    uint8_t* is_kept    = flags + max_k;
    uint8_t* parent_a   = flags + 2 * max_k;
    uint8_t* parent_b   = flags + 3 * max_k;

    float* sm_m        = reinterpret_cast<float*>(smem_raw + trav_bytes);
    float* sm_l        = sm_m + W;
    float* sm_o        = sm_l + W;
    int32_t* sm_scored = reinterpret_cast<int32_t*>(sm_o + static_cast<size_t>(W) * Dv);

    const bool k_vec_layout = ((D  & 3) == 0);
    const bool v_vec_layout = ((Dv & 3) == 0);

    const uint8_t* q_row_raw = reinterpret_cast<const uint8_t*>(qh) + row * D * dtype_bytes_dev(q_dtype);
    const float*   mk_h  = meta.mean_k  + static_cast<int64_t>(h) * M_all * D;
    const float*   mv_h  = meta.mean_v  + static_cast<int64_t>(h) * M_all * Dv;
    const int32_t* cnt_h = meta.count   + static_cast<int64_t>(h) * M_all;
    const float*   lc_h  = meta.log_cnt + static_cast<int64_t>(h) * M_all;
    const float*   rad_h = use_jensen ? (meta.radius + static_cast<int64_t>(h) * M_all) : nullptr;
    const float*   var_h = use_jensen ? (meta.var_k  + static_cast<int64_t>(h) * M_all * D) : nullptr;

    const bool k_vec8_ok = (REG_ELEMS == 8) && k_vec_layout && ((D & 7) == 0)
        && is_vec8_ptr_aligned(q_row_raw) && is_vec8_ptr_aligned(mk_h)
        && (!use_jensen || is_vec8_ptr_aligned(var_h));
    const bool k_vec4_ok = !k_vec8_ok && k_vec_layout
        && is_vec4_ptr_aligned(q_row_raw, q_dtype) && is_vec4_ptr_aligned(mk_h, GTREE_F32)
        && (!use_jensen || is_vec4_ptr_aligned(var_h, GTREE_F32));

    const bool v_vec8_ok = (REG_ELEMS == 8) && v_vec_layout && ((Dv & 7) == 0)
        && is_vec8_ptr_aligned(mv_h) && is_vec8_ptr_aligned(sm_o)
        && is_vec8_ptr_aligned(out_sum_o + row * Dv);
    const bool v_vec4_ok = !v_vec8_ok && v_vec_layout
        && is_vec4_ptr_aligned(mv_h, GTREE_F32) && is_vec4_ptr_aligned(sm_o, GTREE_F32)
        && is_vec4_ptr_aligned(out_sum_o + row * Dv, GTREE_F32);

    float q_reg[REG_ELEMS];
    float o_reg[REG_ELEMS];
    float q_sq_part = 0.0f;
    {
        if (k_vec8_ok) {
            const int d0 = lane * 8;
            if (d0 < D) {
                load_vec8_f32(q_row_raw, d0, q_dtype, q_reg);
                #pragma unroll
                for (int j = 0; j < 8; ++j) q_sq_part += q_reg[j] * q_reg[j];
            } else {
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
                    for (int j = 0; j < 4; ++j) {
                        q_reg[g * 4 + j] = qv[j];
                        q_sq_part += qv[j] * qv[j];
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) q_reg[g * 4 + j] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (int e = 0; e < REG_ELEMS; ++e) {
                int d = lane + e * WARP_SIZE;
                float vq = (d < D) ? load_elem_f32(q_row_raw, d, q_dtype) : 0.0f;
                q_reg[e] = vq;
                q_sq_part += vq * vq;
            }
        }
        #pragma unroll
        for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] = 0.0f;
    }
    const float q_norm = use_jensen ? sqrtf(warp_reduce_sum(q_sq_part)) : 0.0f;

    if (tid == 0) *sm_scored = 0;
    float m_s = NEG_INF;
    float l_s = 0.0f;
    bool has_sum = false;
    bool has_parent_mask = false;
    const int32_t kh_val = (budget_kind == GTREE_BUDGET_HEAD && k_hard != nullptr) ? k_hard[row] : b_leaf;

    int32_t sum_off = 0;
    int32_t set_off = 0;

    for (int32_t i = 0; i < depth; ++i) {
        const int32_t off = meta.level_offsets[i];
        const int32_t b   = meta.beams[i];
        const int32_t kc  = (i == 0) ? meta.level_sizes[0] : (meta.beams[i - 1] * fanout);
        GTREE_INVARIANT(kc <= max_k);
        GTREE_INVARIANT(b <= max_b);

        int32_t valid_part = 0;
        for (int32_t k = tid; k < kc; k += W * WARP_SIZE) {
            int32_t loc = (i == 0) ? k : (kept_prev[k / fanout] * fanout + (k % fanout));
            int32_t g   = off + loc;
            bool v = (cnt_h[g] > 0) && (!has_parent_mask || parent_a[k] != 0);
            cand_local[k] = loc;
            cand_gid[k]   = g;
            is_kept[k]    = 0;
            cand_valid[k] = v ? 1 : 0;
            if (!v) {
                s_sel[k] = NEG_LOGIT;
                s_log[k] = NEG_LOGIT;
            } else {
                ++valid_part;
            }
        }
        int32_t warp_val_cnt = static_cast<int32_t>(warp_reduce_sum(static_cast<float>(valid_part)));
        if (lane == 0) sm_scored[1 + warp_id] = warp_val_cnt;
        __syncthreads();

        if (tid == 0) {
            int32_t tot_v = sm_scored[0];
            #pragma unroll
            for (int w = 0; w < W; ++w) tot_v += sm_scored[1 + w];
            sm_scored[0] = tot_v;
        }

        // All W warps score candidates in parallel
        for (int32_t k = warp_id; k < kc; k += W) {
            if (cand_valid[k] == 0) continue;
            const int32_t g = cand_gid[k];
            const float* ck = mk_h + static_cast<int64_t>(g) * D;
            const float* vk = use_jensen ? (var_h + static_cast<int64_t>(g) * D) : nullptr;
            float dot_q = 0.0f;
            float dot_j = 0.0f;
            if (k_vec8_ok) {
                const int d0 = lane * 8;
                if (d0 < D) {
                    float ck8[8];
                    load_vec8_fp32(ck, d0, ck8);
                    dot_q = (q_reg[0] * ck8[0] + q_reg[1] * ck8[1] + q_reg[2] * ck8[2] + q_reg[3] * ck8[3])
                          + (q_reg[4] * ck8[4] + q_reg[5] * ck8[5] + q_reg[6] * ck8[6] + q_reg[7] * ck8[7]);
                    if constexpr (ALLOW_JENSEN) {
                        if (use_jensen) {
                            float vv8[8];
                            load_vec8_fp32(vk, d0, vv8);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) dot_j += (q_reg[j] * q_reg[j]) * vv8[j];
                        }
                    }
                }
            } else if (k_vec4_ok) {
                #pragma unroll
                for (int g4 = 0; g4 < REG_ELEMS / 4; ++g4) {
                    int d0 = (lane + g4 * WARP_SIZE) * 4;
                    if (d0 < D) {
                        float ck4[4];
                        load_vec4_fp32(ck, d0, ck4);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) dot_q += q_reg[g4 * 4 + j] * ck4[j];
                        if constexpr (ALLOW_JENSEN) {
                            if (use_jensen) {
                                float vv4[4];
                                load_vec4_fp32(vk, d0, vv4);
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    float qv = q_reg[g4 * 4 + j];
                                    dot_j += (qv * qv) * vv4[j];
                                }
                            }
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int e = 0; e < REG_ELEMS; ++e) {
                    int d = lane + e * WARP_SIZE;
                    if (d < D) {
                        dot_q += q_reg[e] * ck[d];
                        if constexpr (ALLOW_JENSEN) {
                            if (use_jensen) dot_j += (q_reg[e] * q_reg[e]) * vk[d];
                        }
                    }
                }
            }
            const float base0 = scale * warp_reduce_sum(dot_q) + lc_h[g];
            float sv = base0;
            float slv = base0;
            if constexpr (ALLOW_JENSEN) {
                if (use_jensen) {
                    const float sec = 0.5f * scale * scale * warp_reduce_sum(dot_j);
                    const float rch = scale * q_norm * rad_h[g];
                    const float jv  = fminf(sec, rch);
                    if (jensen_sel) sv = base0 + jv;
                    if (jensen_log) slv = base0 + jv;
                }
            }
            if (lane == 0) {
                s_sel[k] = sv;
                s_log[k] = slv;
            }
        }
        __syncthreads();

        const int32_t b_eff = (b < kc) ? b : kc;
        if (warp_id == 0) {
            float lse_lv = 0.0f;
            if (budget_kind == GTREE_BUDGET_MASS) {
                float local_mx = NEG_INF;
                for (int32_t k = lane; k < kc; k += WARP_SIZE) local_mx = fmaxf(local_mx, s_sel[k]);
                float mx = warp_reduce_max(local_mx);
                float local_se = 0.0f;
                for (int32_t k = lane; k < kc; k += WARP_SIZE) local_se += expf(s_sel[k] - mx);
                lse_lv = mx + logf(warp_reduce_sum(local_se));
            }
            int32_t head_w = b_eff;
            if (budget_kind == GTREE_BUDGET_HEAD) {
                head_w = (i == depth - 1) ? kh_val : head_width_dev(kh_val, fanout, depth - 1 - i, 4, b_eff);
                if (head_w < 1) head_w = 1;
                if (head_w > b_eff) head_w = b_eff;
            }
            float mass_cum = 0.0f;
            if (kc <= 128) {
                float    reg_s[4];
                uint32_t reg_k_mask = 0u;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int32_t k = lane + m * WARP_SIZE;
                    reg_s[m] = (k < kc) ? s_sel[k] : NEG_INF;
                    if (k >= kc) reg_k_mask |= (1u << m);
                }
                for (int32_t j = 0; j < b_eff; ++j) {
                    float best_v = NEG_INF;
                    int32_t best_p = kc;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        int32_t k = lane + m * WARP_SIZE;
                        if (k < kc && ((reg_k_mask & (1u << m)) == 0u)) {
                            float v = reg_s[m];
                            if ((best_p >= kc) || (v > best_v) || (v == best_v && k < best_p) || (isnan(best_v) && !isnan(v))) {
                                best_v = v;
                                best_p = k;
                            }
                        }
                    }
                    ValPos vp = warp_reduce_argmax(best_v, best_p, kc);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (lane + m * WARP_SIZE == vp.pos) reg_k_mask |= (1u << m);
                    }
                    bool act = true;
                    if (budget_kind == GTREE_BUDGET_HEAD) {
                        act = (j < head_w);
                    } else if (budget_kind == GTREE_BUDGET_MASS) {
                        if (j > 0) {
                            bool vt = (vp.val > -5e8f);
                            act = (mass_p >= 1.0f) ? vt : ((mass_cum < mass_p) && vt);
                        }
                        mass_cum += expf(vp.val - lse_lv);
                    }
                    if (lane == 0) {
                        const bool slot_valid = (cand_valid[vp.pos] != 0);
                        is_kept[vp.pos] = (act && slot_valid) ? 2 : 1;
                        kept_curr[j] = cand_local[vp.pos];
                        parent_b[j] = act ? 1 : 0;
                    }
                }
            } else {
                for (int32_t j = 0; j < b_eff; ++j) {
                    float best_v = NEG_INF;
                    int32_t best_p = kc;
                    for (int32_t k = lane; k < kc; k += WARP_SIZE) {
                        if (is_kept[k] == 0) {
                            float v = s_sel[k];
                            if ((best_p >= kc) || (v > best_v) || (v == best_v && k < best_p) || (isnan(best_v) && !isnan(v))) {
                                best_v = v;
                                best_p = k;
                            }
                        }
                    }
                    ValPos vp = warp_reduce_argmax(best_v, best_p, kc);
                    bool act = true;
                    if (budget_kind == GTREE_BUDGET_HEAD) {
                        act = (j < head_w);
                    } else if (budget_kind == GTREE_BUDGET_MASS) {
                        if (j > 0) {
                            bool vt = (vp.val > -5e8f);
                            act = (mass_p >= 1.0f) ? vt : ((mass_cum < mass_p) && vt);
                        }
                        mass_cum += expf(vp.val - lse_lv);
                    }
                    if (lane == 0) {
                        const bool slot_valid = (cand_valid[vp.pos] != 0);
                        is_kept[vp.pos] = (act && slot_valid) ? 2 : 1;
                        kept_curr[j] = cand_local[vp.pos];
                        parent_b[j] = act ? 1 : 0;
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();

        int32_t* sg_out = out_sum_gids + row * T_sum + sum_off;
        float*   sl_out = out_sum_logits + row * T_sum + sum_off;
        uint8_t* sv_out = out_sum_valid + row * T_sum + sum_off;
        for (int32_t k = tid; k < kc; k += W * WARP_SIZE) {
            const int32_t g = cand_gid[k];
            const bool is_sum = (cand_valid[k] != 0) && (is_kept[k] != 2);
            sg_out[k] = g;
            sv_out[k] = is_sum ? 1 : 0;
            sl_out[k] = is_sum ? s_log[k] : NEG_LOGIT;
        }

        float mx_w = NEG_INF;
        for (int32_t k = warp_id; k < kc; k += W) {
            if ((cand_valid[k] != 0) && (is_kept[k] != 2)) mx_w = fmaxf(mx_w, s_log[k]);
        }
        if (isfinite(mx_w)) {
            float l_w = 0.0f;
            for (int32_t k = warp_id; k < kc; k += W) {
                if ((cand_valid[k] != 0) && (is_kept[k] != 2)) l_w += expf(s_log[k] - mx_w);
            }
            const float m_new = has_sum ? fmaxf(m_s, mx_w) : mx_w;
            const float alpha_old = has_sum ? expf(m_s - m_new) : 0.0f;
            const float alpha_w   = expf(mx_w - m_new);
            l_s = l_s * alpha_old + l_w * alpha_w;
            m_s = m_new;
            has_sum = true;
            if (alpha_old != 1.0f) {
                #pragma unroll
                for (int e = 0; e < REG_ELEMS; ++e) o_reg[e] *= alpha_old;
            }
            for (int32_t k = warp_id; k < kc; k += W) {
                if (!((cand_valid[k] != 0) && (is_kept[k] != 2))) continue;
                const int32_t g = cand_gid[k];
                const float w = expf(s_log[k] - m_s);
                const float* cv = mv_h + static_cast<int64_t>(g) * Dv;
                if (v_vec8_ok) {
                    const int d0 = lane * 8;
                    if (d0 < Dv) {
                        float cv8[8];
                        load_vec8_fp32(cv, d0, cv8);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) o_reg[j] += w * cv8[j];
                    }
                } else if (v_vec4_ok) {
                    #pragma unroll
                    for (int g4 = 0; g4 < REG_ELEMS / 4; ++g4) {
                        int d0 = (lane + g4 * WARP_SIZE) * 4;
                        if (d0 < Dv) {
                            float cv4[4];
                            load_vec4_fp32(cv, d0, cv4);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) o_reg[g4 * 4 + j] += w * cv4[j];
                        }
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < REG_ELEMS; ++e) {
                        int d = lane + e * WARP_SIZE;
                        if (d < Dv) o_reg[e] += w * cv[d];
                    }
                }
            }
        }

        if (warp_id == 0) {
            if (out_sets != nullptr) {
                int32_t* dst_s = out_sets + row * T_sets + set_off;
                int32_t k0 = (b_eff > 0) ? kept_curr[0] : 0;
                for (int32_t j = lane; j < b; j += WARP_SIZE) {
                    if (j < b_eff) {
                        dst_s[j] = (budget_kind == GTREE_BUDGET_FIXED || parent_b[j]) ? kept_curr[j] : k0;
                    } else {
                        dst_s[j] = k0;
                    }
                }
            }
            if (i < depth - 1) {
                for (int32_t j = lane; j < b; j += WARP_SIZE) {
                    kept_prev[j] = (j < b_eff) ? kept_curr[j] : 0;
                }
                if (budget_kind != GTREE_BUDGET_FIXED) {
                    int32_t next_kc = b * fanout;
                    for (int32_t k = lane; k < next_kc; k += WARP_SIZE) {
                        int32_t p_idx = k / fanout;
                        parent_a[k] = (p_idx < b_eff) ? parent_b[p_idx] : 0;
                    }
                }
            } else {
                int32_t* leaf_dst = out_leaf_ids + row * b_leaf;
                float exp_part = 0.0f;
                for (int32_t j = lane; j < b_leaf; j += WARP_SIZE) {
                    if (j < b_eff) {
                        leaf_dst[j] = kept_curr[j];
                        if (budget_kind != GTREE_BUDGET_FIXED) {
                            uint8_t a = parent_b[j];
                            out_leaf_act[row * b_leaf + j] = a;
                            if (a) exp_part += static_cast<float>(cnt_h[off + kept_curr[j]]);
                        }
                    } else {
                        leaf_dst[j] = 0;
                        if (budget_kind != GTREE_BUDGET_FIXED) {
                            out_leaf_act[row * b_leaf + j] = 0;
                        }
                    }
                }
                if (budget_kind != GTREE_BUDGET_FIXED && out_expected != nullptr) {
                    float exp_tot = warp_reduce_sum(exp_part);
                    if (lane == 0) out_expected[row] = exp_tot;
                }
            }
        }
        if (i < depth - 1) {
            if (budget_kind != GTREE_BUDGET_FIXED) has_parent_mask = true;
            __syncthreads();
        }
        sum_off += kc;
        set_off += b;
    }

    if (lane == 0) {
        sm_m[warp_id] = has_sum ? m_s : NEG_INF;
        sm_l[warp_id] = has_sum ? l_s : 0.0f;
    }
    float* sm_o_w = sm_o + static_cast<size_t>(warp_id) * Dv;
    if (v_vec8_ok) {
        const int d0 = lane * 8;
        if (d0 < Dv) store_vec8_fp32(sm_o_w, d0, o_reg);
    } else if (v_vec4_ok) {
        #pragma unroll
        for (int g = 0; g < REG_ELEMS / 4; ++g) {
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
    __syncthreads();

    if (warp_id == 0) {
        const float mw = (lane < W) ? sm_m[lane] : NEG_INF;
        const float lw = (lane < W) ? sm_l[lane] : 0.0f;
        const bool  vw = (lane < W) && (lw > 0.0f) && isfinite(mw);
        const float m_tot = warp_reduce_max(vw ? mw : NEG_INF);
        const bool  any_s = isfinite(m_tot);
        const float aw    = (vw && any_s) ? expf(mw - m_tot) : 0.0f;
        const float l_tot = warp_reduce_sum(lw * aw);

        if (lane == 0) {
            out_sum_m[row]  = any_s ? m_tot : -INFINITY;
            out_sum_l[row]  = any_s ? l_tot : 0.0f;
            out_scored[row] = static_cast<int64_t>(sm_scored[0]);
        }
        float acc_o[REG_ELEMS];
        #pragma unroll
        for (int e = 0; e < REG_ELEMS; ++e) acc_o[e] = 0.0f;
        if (any_s) {
            #pragma unroll
            for (int w = 0; w < W; ++w) {
                const float aw_w = __shfl_sync(0xFFFFFFFFu, aw, w);
                if (aw_w != 0.0f) {
                    const float* src = sm_o + static_cast<size_t>(w) * Dv;
                    if (v_vec8_ok) {
                        const int d0 = lane * 8;
                        if (d0 < Dv) {
                            float sv[8];
                            load_vec8_fp32_smem(src, d0, sv);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) acc_o[j] += aw_w * sv[j];
                        }
                    } else if (v_vec4_ok) {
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
        float* o_dst = out_sum_o + row * Dv;
        if (v_vec8_ok) {
            const int d0 = lane * 8;
            if (d0 < Dv) store_vec8_fp32(o_dst, d0, acc_o);
        } else if (v_vec4_ok) {
            #pragma unroll
            for (int g = 0; g < REG_ELEMS / 4; ++g) {
                int d0 = (lane + g * WARP_SIZE) * 4;
                if (d0 < Dv) store_vec4_fp32(o_dst, d0, &acc_o[g * 4]);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < REG_ELEMS; ++e) {
                int d = lane + e * WARP_SIZE;
                if (d < Dv) o_dst[d] = acc_o[e];
            }
        }
    }
}

template <typename Traits>
__global__ void __launch_bounds__(Traits::TRAV_MW_WARPS * WARP_SIZE, 2)
gtree_traverse_multiwarp_kernel(
    const void* __restrict__ qh,
    int32_t q_dtype,
    GTreeMetaDesc meta,
    int32_t C,
    float scale,
    int32_t budget_kind,
    float mass_p,
    const int32_t* __restrict__ k_hard,
    int32_t max_k,
    int32_t max_b,
    int32_t T_sum,
    int32_t T_sets,
    int32_t* __restrict__ out_leaf_ids,
    uint8_t* __restrict__ out_leaf_act,
    int32_t* __restrict__ out_sum_gids,
    float*   __restrict__ out_sum_logits,
    uint8_t* __restrict__ out_sum_valid,
    float*   __restrict__ out_sum_m,
    float*   __restrict__ out_sum_l,
    float*   __restrict__ out_sum_o,
    int64_t* __restrict__ out_scored,
    float*   __restrict__ out_expected,
    int32_t* __restrict__ out_sets
) {
    traverse_multiwarp_body<Traits, 4, false>(
        qh, q_dtype, meta, C, scale, budget_kind, mass_p, k_hard, 0, 0,
        max_k, max_b, T_sum, T_sets,
        out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
        out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets
    );
}

template <typename Traits>
__global__ void __launch_bounds__(Traits::TRAV_MW_WARPS * WARP_SIZE, 2)
gtree_traverse_multiwarp_d256_kernel(
    const void* __restrict__ qh,
    int32_t q_dtype,
    GTreeMetaDesc meta,
    int32_t C,
    float scale,
    int32_t budget_kind,
    float mass_p,
    const int32_t* __restrict__ k_hard,
    int32_t jensen_sel,
    int32_t jensen_log,
    int32_t max_k,
    int32_t max_b,
    int32_t T_sum,
    int32_t T_sets,
    int32_t* __restrict__ out_leaf_ids,
    uint8_t* __restrict__ out_leaf_act,
    int32_t* __restrict__ out_sum_gids,
    float*   __restrict__ out_sum_logits,
    uint8_t* __restrict__ out_sum_valid,
    float*   __restrict__ out_sum_m,
    float*   __restrict__ out_sum_l,
    float*   __restrict__ out_sum_o,
    int64_t* __restrict__ out_scored,
    float*   __restrict__ out_expected,
    int32_t* __restrict__ out_sets
) {
    traverse_multiwarp_body<Traits, 8, true>(
        qh, q_dtype, meta, C, scale, budget_kind, mass_p, k_hard, jensen_sel, jensen_log,
        max_k, max_b, T_sum, T_sets,
        out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
        out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets
    );
}

}  // namespace gtree_cuda
