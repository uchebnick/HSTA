#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "../common/gtree_types.h"
#include "gtree_cpu_simd.h"

using namespace gtree_cpu;

namespace {

struct CandScore {
    float score;
    int32_t pos;
};

static inline float jensen_term(
    const float* __restrict q,
    const float* __restrict q2,
    float q_norm,
    const float* __restrict var_k,
    float radius,
    float scale,
    int32_t D
) {
    float second = 0.5f * scale * scale * dot_f32(q2, var_k, D);
    float reach  = scale * q_norm * radius;
    return (second < reach) ? second : reach;
}

static inline int32_t head_width_i32(int32_t k_hard, int32_t fanout, int32_t levels_above, int32_t floor_w, int32_t cap) {
    int64_t span = 1;
    for (int32_t l = 0; l < levels_above; ++l) span *= fanout;
    int64_t want = (static_cast<int64_t>(k_hard) + span - 1) / span;
    if (want < floor_w) want = floor_w;
    if (want > cap) want = cap;
    return static_cast<int32_t>(want);
}

}  // namespace

extern "C" {

// Block 1 CPU Kernel: Sublinear Tree Traversal + Inline Online-Softmax Summary Accumulation.
//
// Inputs:
//   qh          : [H, C, D] float32 (selection queries)
//   qlogit      : [H, C, D] float32 or nullptr (when nullptr, uses qh)
//   meta        : GTreeMetaDesc (packed top-down tree node tables)
//   C           : number of query rows per head
//   scale       : attention scale (typically 1 / sqrt(D))
//   budget_kind : GTREE_BUDGET_FIXED / MASS / HEAD
//   mass_p      : coverage P for MASS budget
//   k_hard      : [H, C] int32 for HEAD budget, or nullptr
//   jensen_sel  : 1 to include Jensen term in selection scores
//   jensen_log  : 1 to include Jensen term in summary logits
//   max_threads : thread cap (0 = all hardware threads)
//
// Outputs (pre-allocated by caller):
//   out_leaf_ids   : [H, C, b_leaf] int32
//   out_leaf_act   : [H, C, b_leaf] uint8 (written when budget_kind != FIXED)
//   out_sum_gids   : [H, C, T_sum] int32
//   out_sum_logits : [H, C, T_sum] float32
//   out_sum_valid  : [H, C, T_sum] uint8
//   out_sum_m      : [H, C] float32 (summary online softmax max; -inf if none)
//   out_sum_l      : [H, C] float32 (summary online softmax denom; 0 if none)
//   out_sum_o      : [H, C, Dv] float32 (summary online softmax unnormalized numerator)
//   out_scored     : [H, C] int64
//   out_expected   : [H, C] float32 (written when budget_kind != FIXED)
//   out_sets       : optional flat [H, C, sum(beams)] int32 (or nullptr)
//   out_counters   : optional GTreeKernelCounters*
void gtree_cpu_traverse_f32(
    const float* qh,
    const float* qlogit,
    const GTreeMetaDesc* meta,
    int32_t C,
    float scale,
    int32_t budget_kind,
    float mass_p,
    const int32_t* k_hard,
    int32_t jensen_sel,
    int32_t jensen_log,
    int32_t max_threads,
    int32_t* out_leaf_ids,
    uint8_t* out_leaf_act,
    int32_t* out_sum_gids,
    float* out_sum_logits,
    uint8_t* out_sum_valid,
    float* out_sum_m,
    float* out_sum_l,
    float* out_sum_o,
    int64_t* out_scored,
    float* out_expected,
    int32_t* out_sets,
    GTreeKernelCounters* out_counters
) {
    const int32_t H = meta->H;
    const int32_t D = meta->D;
    const int32_t Dv = meta->Dv;
    const int32_t M_all = meta->M_all;
    const int32_t depth = meta->depth;
    const int32_t fanout = meta->fanout;
    const int32_t b_leaf = meta->beams[depth - 1];
    const bool same_q = (qlogit == nullptr);

    // Precompute T_sum, max_cands, and sets offsets
    std::vector<int32_t> level_k(depth);
    std::vector<int32_t> sum_off(depth);
    std::vector<int32_t> set_off(depth);
    int32_t T_sum = 0;
    int32_t T_sets = 0;
    int32_t max_k = 0;
    int32_t max_b = 0;
    for (int32_t i = 0; i < depth; ++i) {
        int32_t kc = (i == 0) ? meta->level_sizes[0] : (meta->beams[i - 1] * fanout);
        level_k[i] = kc;
        sum_off[i] = T_sum;
        set_off[i] = T_sets;
        T_sum += kc;
        T_sets += meta->beams[i];
        if (kc > max_k) max_k = kc;
        if (meta->beams[i] > max_b) max_b = meta->beams[i];
    }

    std::atomic<int64_t> tot_scored{0};
    std::atomic<int64_t> tot_meta_bytes{0};
    const int64_t total_rows = static_cast<int64_t>(H) * C;

    int32_t n_threads = parallel_for(total_rows, max_threads, [&](int64_t r0, int64_t r1) {
        // Per-thread scratch buffers (allocated once per thread, stays hot in L1 cache)
        std::vector<int32_t> kept_prev(max_b);
        std::vector<int32_t> kept_curr(max_b);
        std::vector<uint8_t> parent_act(max_k);
        std::vector<uint8_t> next_parent(max_k);
        std::vector<int32_t> cand_local(max_k);
        std::vector<int32_t> cand_gid(max_k);
        std::vector<uint8_t> cand_valid(max_k);
        std::vector<float> s_sel(max_k);
        std::vector<float> s_log(max_k);
        std::vector<CandScore> top_buf(max_k);
        std::vector<uint8_t> is_kept(max_k);
        std::vector<float> q2_buf(jensen_sel || jensen_log ? D : 1);
        std::vector<float> ql2_buf((!same_q && jensen_log) ? D : 1);
        std::vector<float> o_acc(Dv);

        int64_t local_scored = 0;
        int64_t local_meta_bytes = 0;

        for (int64_t row = r0; row < r1; ++row) {
            const int32_t h = static_cast<int32_t>(row / C);
            const int32_t c = static_cast<int32_t>(row % C);

            const float* q_ptr  = qh + row * D;
            const float* ql_ptr = same_q ? q_ptr : (qlogit + row * D);

            const float* mk_h   = meta->mean_k + static_cast<int64_t>(h) * M_all * D;
            const float* mv_h   = meta->mean_v + static_cast<int64_t>(h) * M_all * Dv;
            const int32_t* cnt_h = meta->count + static_cast<int64_t>(h) * M_all;
            const float* lc_h   = meta->log_cnt + static_cast<int64_t>(h) * M_all;
            const float* rad_h  = meta->radius ? (meta->radius + static_cast<int64_t>(h) * M_all) : nullptr;
            const float* var_h  = meta->var_k  ? (meta->var_k  + static_cast<int64_t>(h) * M_all * D) : nullptr;

            float q_norm = 0.0f;
            float ql_norm = 0.0f;
            if (jensen_sel || jensen_log) {
                float sq = 0.0f;
                for (int32_t d = 0; d < D; ++d) {
                    float v = q_ptr[d];
                    q2_buf[d] = v * v;
                    sq += v * v;
                }
                q_norm = std::sqrt(sq);
                if (!same_q && jensen_log) {
                    float sql = 0.0f;
                    for (int32_t d = 0; d < D; ++d) {
                        float v = ql_ptr[d];
                        ql2_buf[d] = v * v;
                        sql += v * v;
                    }
                    ql_norm = std::sqrt(sql);
                }
            }

            // Online softmax state for all unexpanded summary terms of this row
            float m_s = -std::numeric_limits<float>::infinity();
            float l_s = 0.0f;
            std::memset(o_acc.data(), 0, sizeof(float) * Dv);

            int64_t row_scored = 0;
            bool has_parent_mask = false;
            const int32_t kh_val = (budget_kind == GTREE_BUDGET_HEAD && k_hard != nullptr) ? k_hard[row] : b_leaf;

            for (int32_t i = 0; i < depth; ++i) {
                const int32_t off = meta->level_offsets[i];
                const int32_t b = meta->beams[i];
                const int32_t kc = level_k[i];

                // Build candidate list (ONLY active children!)
                if (i == 0) {
                    for (int32_t k = 0; k < kc; ++k) {
                        cand_local[k] = k;
                        cand_gid[k] = off + k;
                    }
                } else {
                    const int32_t bp = meta->beams[i - 1];
                    int32_t idx = 0;
                    for (int32_t p = 0; p < bp; ++p) {
                        int32_t base_child = kept_prev[p] * fanout;
                        for (int32_t ch = 0; ch < fanout; ++ch) {
                            cand_local[idx] = base_child + ch;
                            cand_gid[idx] = off + base_child + ch;
                            ++idx;
                        }
                    }
                }

                // Score ONLY valid candidates
                for (int32_t k = 0; k < kc; ++k) {
                    const int32_t g = cand_gid[k];
                    const bool v = (cnt_h[g] > 0) && (!has_parent_mask || parent_act[k] != 0);
                    cand_valid[k] = v ? 1 : 0;
                    if (!v) {
                        s_sel[k] = NEG_LOGIT;
                        s_log[k] = NEG_LOGIT;
                        top_buf[k] = {NEG_LOGIT, k};
                        continue;
                    }
                    ++row_scored;
                    const float* ck = mk_h + static_cast<int64_t>(g) * D;
                    const float base0 = scale * dot_f32(q_ptr, ck, D) + lc_h[g];
                    local_meta_bytes += static_cast<int64_t>(D) * 4 + 8;

                    float j_s = 0.0f;
                    if (jensen_sel) {
                        j_s = jensen_term(q_ptr, q2_buf.data(), q_norm, var_h + static_cast<int64_t>(g) * D, rad_h[g], scale, D);
                        local_meta_bytes += static_cast<int64_t>(D) * 4 + 4;
                    }
                    const float sv = base0 + j_s;
                    s_sel[k] = sv;
                    top_buf[k] = {sv, k};

                    if (same_q) {
                        if (jensen_log == jensen_sel) {
                            s_log[k] = sv;
                        } else if (jensen_log) {
                            float j_l = jensen_term(q_ptr, q2_buf.data(), q_norm, var_h + static_cast<int64_t>(g) * D, rad_h[g], scale, D);
                            s_log[k] = base0 + j_l;
                        } else {
                            s_log[k] = base0;
                        }
                    } else {
                        float bl = scale * dot_f32(ql_ptr, ck, D) + lc_h[g];
                        if (jensen_log) {
                            bl += jensen_term(ql_ptr, ql2_buf.data(), ql_norm, var_h + static_cast<int64_t>(g) * D, rad_h[g], scale, D);
                        }
                        s_log[k] = bl;
                    }
                }

                // Top-b selection via partial_sort
                const int32_t b_eff = (b < kc) ? b : kc;
                std::partial_sort(
                    top_buf.begin(), top_buf.begin() + b_eff, top_buf.begin() + kc,
                    [](const CandScore& a, const CandScore& c_) {
                        return (a.score > c_.score) || (a.score == c_.score && a.pos < c_.pos);
                    }
                );

                // Compute per-slot active mask under dynamic budget
                std::memset(is_kept.data(), 0, kc);
                int32_t n_act = b_eff;
                uint8_t act_slot_buf[256];
                std::vector<uint8_t> act_slot_vec;
                uint8_t* act_slot = (b_eff <= 256) ? act_slot_buf : (act_slot_vec.resize(b_eff), act_slot_vec.data());

                if (budget_kind == GTREE_BUDGET_FIXED) {
                    for (int32_t j = 0; j < b_eff; ++j) {
                        act_slot[j] = 1;
                        is_kept[top_buf[j].pos] = 1;
                        kept_curr[j] = cand_local[top_buf[j].pos];
                    }
                } else if (budget_kind == GTREE_BUDGET_MASS) {
                    // logsumexp over all candidates at this level
                    float mx = top_buf[0].score;
                    float sum_e = 0.0f;
                    for (int32_t k = 0; k < kc; ++k) {
                        sum_e += std::exp(s_sel[k] - mx);
                    }
                    float lse_lv = mx + std::log(sum_e);
                    float cum = 0.0f;
                    for (int32_t j = 0; j < b_eff; ++j) {
                        bool ok = (j == 0);
                        if (!ok) {
                            bool vt = top_buf[j].score > -5e8f;
                            if (mass_p >= 1.0f) {
                                ok = vt;
                            } else {
                                ok = (cum < mass_p) && vt;
                            }
                        }
                        float pj = std::exp(top_buf[j].score - lse_lv);
                        cum += pj;
                        act_slot[j] = ok ? 1 : 0;
                        if (ok) is_kept[top_buf[j].pos] = 1;
                        kept_curr[j] = cand_local[top_buf[j].pos];
                    }
                } else {  // GTREE_BUDGET_HEAD
                    int32_t width = (i == depth - 1)
                        ? kh_val
                        : head_width_i32(kh_val, fanout, depth - 1 - i, 4, b_eff);
                    if (width < 1) width = 1;
                    if (width > b_eff) width = b_eff;
                    n_act = width;
                    for (int32_t j = 0; j < b_eff; ++j) {
                        bool ok = (j < width);
                        act_slot[j] = ok ? 1 : 0;
                        if (ok) is_kept[top_buf[j].pos] = 1;
                        kept_curr[j] = cand_local[top_buf[j].pos];
                    }
                }

                // Write summary outputs & fold unexpanded valid candidates into online softmax (m_s, l_s, o_s)
                int32_t* sg_out = out_sum_gids + row * T_sum + sum_off[i];
                float*   sl_out = out_sum_logits + row * T_sum + sum_off[i];
                uint8_t* sv_out = out_sum_valid + row * T_sum + sum_off[i];

                for (int32_t k = 0; k < kc; ++k) {
                    const int32_t g = cand_gid[k];
                    sg_out[k] = g;
                    const bool is_sum = (cand_valid[k] != 0) && (is_kept[k] == 0);
                    sv_out[k] = is_sum ? 1 : 0;
                    if (!is_sum) {
                        sl_out[k] = NEG_LOGIT;
                        continue;
                    }
                    const float lg = s_log[k];
                    sl_out[k] = lg;
                    const float* cv = mv_h + static_cast<int64_t>(g) * Dv;
                    local_meta_bytes += static_cast<int64_t>(Dv) * 4;

                    if (lg > m_s) {
                        float alpha = std::isfinite(m_s) ? std::exp(m_s - lg) : 0.0f;
                        if (alpha > 0.0f) {
                            l_s *= alpha;
                            scale_f32(o_acc.data(), alpha, Dv);
                        }
                        m_s = lg;
                        l_s += 1.0f;
                        axpy_f32(o_acc.data(), cv, 1.0f, Dv);
                    } else {
                        float w = std::exp(lg - m_s);
                        l_s += w;
                        axpy_f32(o_acc.data(), cv, w, Dv);
                    }
                }

                // Record optional keep_sets
                if (out_sets != nullptr) {
                    int32_t* dst_s = out_sets + row * T_sets + set_off[i];
                    const int32_t k0 = (b_eff > 0) ? kept_curr[0] : 0;
                    for (int32_t j = 0; j < b; ++j) {
                        if (j < b_eff) {
                            dst_s[j] = (budget_kind == GTREE_BUDGET_FIXED || act_slot[j]) ? kept_curr[j] : k0;
                        } else {
                            dst_s[j] = k0;
                        }
                    }
                }

                // Propagate kept + parent active mask to next level or emit leaf outputs
                if (i < depth - 1) {
                    for (int32_t j = 0; j < b; ++j) {
                        kept_prev[j] = (j < b_eff) ? kept_curr[j] : 0;
                    }
                    if (budget_kind != GTREE_BUDGET_FIXED) {
                        has_parent_mask = true;
                        int32_t idx = 0;
                        for (int32_t j = 0; j < b; ++j) {
                            uint8_t a = (j < b_eff) ? act_slot[j] : 0;
                            for (int32_t ch = 0; ch < fanout; ++ch) next_parent[idx++] = a;
                        }
                        parent_act.swap(next_parent);
                    }
                } else {
                    int32_t* leaf_dst = out_leaf_ids + row * b_leaf;
                    float exp_tok = 0.0f;
                    for (int32_t j = 0; j < b_leaf; ++j) {
                        if (j < b_eff) {
                            leaf_dst[j] = kept_curr[j];
                            if (budget_kind != GTREE_BUDGET_FIXED) {
                                out_leaf_act[row * b_leaf + j] = act_slot[j];
                                if (act_slot[j]) {
                                    exp_tok += static_cast<float>(cnt_h[off + kept_curr[j]]);
                                }
                            }
                        } else {
                            leaf_dst[j] = 0;
                            if (budget_kind != GTREE_BUDGET_FIXED) {
                                out_leaf_act[row * b_leaf + j] = 0;
                            }
                        }
                    }
                    if (budget_kind != GTREE_BUDGET_FIXED && out_expected != nullptr) {
                        out_expected[row] = exp_tok;
                    }
                }
            }

            out_sum_m[row] = m_s;
            out_sum_l[row] = l_s;
            std::memcpy(out_sum_o + row * Dv, o_acc.data(), sizeof(float) * Dv);
            out_scored[row] = row_scored;
            local_scored += row_scored;
        }

        tot_scored.fetch_add(local_scored, std::memory_order_relaxed);
        tot_meta_bytes.fetch_add(local_meta_bytes, std::memory_order_relaxed);
    });

    if (out_counters != nullptr) {
        out_counters->queries_processed = total_rows;
        out_counters->candidates_scored = tot_scored.load();
        out_counters->leaves_read = 0;
        out_counters->tokens_read = 0;
        out_counters->bytes_meta_read = tot_meta_bytes.load();
        out_counters->bytes_leaf_read = 0;
        out_counters->threads_or_warps_used = n_threads;
        out_counters->smem_bytes_per_block = static_cast<int32_t>((max_k * 16 + Dv * 4));
    }
}

}  // extern "C"
