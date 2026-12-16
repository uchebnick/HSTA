#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "../common/gtree_types.h"
#include "gtree_cpu_simd.h"

using namespace gtree_cpu;

namespace {

// Helper to resolve pointer to token `s` inside leaf `lid` of head `h`.
// Supports:
//   1. TieredLeafStore (SSD-paged): page_table[h, lid] -> contiguous page slot
//   2. ResidentLeafStore leaf-layout: lid < n_full_pages -> contiguous page; tail leaf -> keys_flat[tok]
//   3. Token-layout: keys_flat[tok]
struct LeafAccessor {
    const uint8_t* k_pages_h;
    const uint8_t* v_pages_h;
    const uint8_t* k_flat_h;
    const uint8_t* v_flat_h;
    const int64_t* tok_h;
    const int32_t* pt_h;
    int32_t n_full_pages;
    int32_t leaf;
    int32_t D;
    int32_t Dv;
    int32_t k_dtype;
    int32_t v_dtype;
    size_t k_row_bytes;
    size_t v_row_bytes;
    size_t k_page_bytes;
    size_t v_page_bytes;
    bool has_page_table;

    LeafAccessor(const GTreeLeafPageDesc* desc, int32_t h)
        : n_full_pages(desc->n_full_pages),
          leaf(desc->leaf_size),
          D(desc->D),
          Dv(desc->Dv),
          k_dtype(desc->key_dtype),
          v_dtype(desc->val_dtype),
          k_row_bytes(static_cast<size_t>(desc->D) * dtype_bytes(desc->key_dtype)),
          v_row_bytes(static_cast<size_t>(desc->Dv) * dtype_bytes(desc->val_dtype)),
          k_page_bytes(static_cast<size_t>(desc->leaf_size) * k_row_bytes),
          v_page_bytes(static_cast<size_t>(desc->leaf_size) * v_row_bytes),
          has_page_table(desc->has_page_table != 0 && desc->page_table != nullptr) {
        const size_t k_eb = dtype_bytes(desc->key_dtype);
        const size_t v_eb = dtype_bytes(desc->val_dtype);
        const size_t kp_stride_bytes = (desc->k_pages_head_stride > 0)
            ? static_cast<size_t>(desc->k_pages_head_stride) * k_eb
            : static_cast<size_t>(desc->n_full_pages) * k_page_bytes;
        const size_t vp_stride_bytes = (desc->v_pages_head_stride > 0)
            ? static_cast<size_t>(desc->v_pages_head_stride) * v_eb
            : static_cast<size_t>(desc->n_full_pages) * v_page_bytes;
        const size_t kf_stride_bytes = (desc->k_flat_head_stride > 0)
            ? static_cast<size_t>(desc->k_flat_head_stride) * k_eb
            : static_cast<size_t>(desc->N) * k_row_bytes;
        const size_t vf_stride_bytes = (desc->v_flat_head_stride > 0)
            ? static_cast<size_t>(desc->v_flat_head_stride) * v_eb
            : static_cast<size_t>(desc->N) * v_row_bytes;
        k_pages_h = desc->keys_pages
            ? static_cast<const uint8_t*>(desc->keys_pages) + static_cast<size_t>(h) * kp_stride_bytes
            : nullptr;
        v_pages_h = desc->values_pages
            ? static_cast<const uint8_t*>(desc->values_pages) + static_cast<size_t>(h) * vp_stride_bytes
            : nullptr;
        k_flat_h = static_cast<const uint8_t*>(desc->keys_flat) + static_cast<size_t>(h) * kf_stride_bytes;
        v_flat_h = static_cast<const uint8_t*>(desc->values_flat) + static_cast<size_t>(h) * vf_stride_bytes;
        tok_h    = desc->tok + static_cast<size_t>(h) * desc->L * desc->leaf_size;
        pt_h     = has_page_table ? (desc->page_table + static_cast<size_t>(h) * desc->L) : nullptr;
    }

    inline bool is_contiguous_leaf(int32_t lid, const uint8_t*& k_page, const uint8_t*& v_page) const {
        if (has_page_table) {
            int32_t slot = pt_h[lid];
            if (slot < 0 || slot >= n_full_pages || k_pages_h == nullptr || v_pages_h == nullptr) return false;
            k_page = k_pages_h + static_cast<size_t>(slot) * k_page_bytes;
            v_page = v_pages_h + static_cast<size_t>(slot) * v_page_bytes;
            return true;
        }
        if (k_pages_h != nullptr && v_pages_h != nullptr && lid >= 0 && lid < n_full_pages) {
            k_page = k_pages_h + static_cast<size_t>(lid) * k_page_bytes;
            v_page = v_pages_h + static_cast<size_t>(lid) * v_page_bytes;
            return true;
        }
        return false;
    }
};

}  // namespace

extern "C" {

// Block 2 CPU Forward Kernel: Flash-style tiled online softmax over selected leaves + exact LSE merge.
// Zero materialization of [H, C, B, leaf, D] tensors!
void gtree_cpu_leaf_fwd_f32(
    const float* ql,                 // [H, C, D] float32
    const GTreeLeafPageDesc* pages,  // resident or SSD-paged LeafPageView
    const int32_t* leaf_ids,         // [H, C, B] int32
    const uint8_t* leaf_active,      // [H, C, B] uint8 or nullptr (ignored when leaf_bias != nullptr)
    const float* leaf_bias,          // [H, C, B] float32 or nullptr (soft gates log g)
    const float* sum_m,              // [H, C] float32 (from Block 1)
    const float* sum_l,              // [H, C] float32 (from Block 1)
    const float* sum_o,              // [H, C, Dv] float32 (from Block 1)
    int32_t C,
    int32_t B,
    float scale,
    int32_t max_threads,
    float* out,                      // [H, C, Dv] float32
    float* out_lse,                  // [H, C] float32
    GTreeKernelCounters* out_counters
) {
    const int32_t H = pages->H;
    const int32_t D = pages->D;
    const int32_t Dv = pages->Dv;
    const int32_t leaf = pages->leaf_size;
    const bool use_active = (leaf_active != nullptr && leaf_bias == nullptr);
    const int64_t total_rows = static_cast<int64_t>(H) * C;

    std::atomic<int64_t> tot_leaves{0};
    std::atomic<int64_t> tot_tokens{0};
    std::atomic<int64_t> tot_bytes{0};

    int32_t n_threads = parallel_for(total_rows, max_threads, [&](int64_t r0, int64_t r1) {
        std::vector<float> scores(leaf);
        std::vector<float> o_e(Dv);
        int64_t loc_leaves = 0;
        int64_t loc_tokens = 0;

        int32_t cur_h = -1;
        std::unique_ptr<LeafAccessor> acc;

        for (int64_t row = r0; row < r1; ++row) {
            const int32_t h = static_cast<int32_t>(row / C);
            if (h != cur_h) {
                cur_h = h;
                acc = std::make_unique<LeafAccessor>(pages, h);
            }

            const float* q_ptr = ql + row * D;
            const int32_t* ids_row = leaf_ids + row * B;
            const uint8_t* act_row = use_active ? (leaf_active + row * B) : nullptr;
            const float* bias_row  = leaf_bias ? (leaf_bias + row * B) : nullptr;

            float m_e = -std::numeric_limits<float>::infinity();
            float l_e = 0.0f;
            std::memset(o_e.data(), 0, sizeof(float) * Dv);

            for (int32_t bi = 0; bi < B; ++bi) {
                if (use_active && act_row[bi] == 0) continue;
                const int32_t lid = ids_row[bi];
                const float lb = bias_row ? bias_row[bi] : 0.0f;
                const int64_t* t_ptr = acc->tok_h + static_cast<size_t>(lid) * leaf;
                ++loc_leaves;

                const uint8_t* k_page = nullptr;
                const uint8_t* v_page = nullptr;
                const bool contig = acc->is_contiguous_leaf(lid, k_page, v_page);

                // Pass 1 over leaf tokens: dot products + tile max
                float m_tile = -std::numeric_limits<float>::infinity();
                int32_t valid_cnt = 0;
                if (contig && acc->k_dtype == GTREE_F32 && t_ptr[leaf - 1] >= 0) {
                    // Fast path: full contiguous fp32 leaf with zero padding slots (4x unrolled)
                    const float* kf = reinterpret_cast<const float*>(k_page);
                    int32_t s = 0;
                    for (; s + 4 <= leaf; s += 4) {
                        float r0, r1, r2, r3;
                        dot_f32_4x(q_ptr, kf + (s + 0) * D, kf + (s + 1) * D, kf + (s + 2) * D, kf + (s + 3) * D, D, r0, r1, r2, r3);
                        r0 = r0 * scale + lb; r1 = r1 * scale + lb; r2 = r2 * scale + lb; r3 = r3 * scale + lb;
                        scores[s + 0] = r0; scores[s + 1] = r1; scores[s + 2] = r2; scores[s + 3] = r3;
                        float m01 = (r0 > r1) ? r0 : r1;
                        float m23 = (r2 > r3) ? r2 : r3;
                        float m4 = (m01 > m23) ? m01 : m23;
                        if (m4 > m_tile) m_tile = m4;
                    }
                    for (; s < leaf; ++s) {
                        float sc = dot_f32(q_ptr, kf + s * D, D) * scale + lb;
                        scores[s] = sc;
                        if (sc > m_tile) m_tile = sc;
                    }
                    valid_cnt = leaf;
                } else {
                    for (int32_t s = 0; s < leaf; ++s) {
                        int64_t tid = t_ptr[s];
                        if (tid < 0) {
                            scores[s] = -std::numeric_limits<float>::infinity();
                            continue;
                        }
                        const void* kp = contig
                            ? static_cast<const void*>(k_page + static_cast<size_t>(s) * acc->k_row_bytes)
                            : static_cast<const void*>(acc->k_flat_h + static_cast<size_t>(tid) * acc->k_row_bytes);
                        float sc = dot_generic(q_ptr, kp, acc->k_dtype, D) * scale + lb;
                        scores[s] = sc;
                        if (sc > m_tile) m_tile = sc;
                        ++valid_cnt;
                    }
                }
                if (valid_cnt == 0) continue;
                loc_tokens += valid_cnt;

                // Online softmax rescale
                float m_new = (m_tile > m_e) ? m_tile : m_e;
                if (std::isfinite(m_e) && m_new > m_e) {
                    float alpha = std::exp(m_e - m_new);
                    l_e *= alpha;
                    scale_f32(o_e.data(), alpha, Dv);
                }
                m_e = m_new;

                // Pass 2 over leaf tokens: exp & accumulate V
                for (int32_t s = 0; s < leaf; ++s) {
                    int64_t tid = t_ptr[s];
                    if (tid < 0) continue;
                    float w = std::exp(scores[s] - m_e);
                    l_e += w;
                    const void* vp = contig
                        ? static_cast<const void*>(v_page + static_cast<size_t>(s) * acc->v_row_bytes)
                        : static_cast<const void*>(acc->v_flat_h + static_cast<size_t>(tid) * acc->v_row_bytes);
                    axpy_generic(o_e.data(), vp, acc->v_dtype, w, Dv);
                }
            }

            // Exact LSE merge with Block 1 summary state
            const float ms = sum_m[row];
            const float ls = sum_l[row];
            const float* os = sum_o + row * Dv;

            const float m_tot = (m_e > ms) ? m_e : ms;
            const float safe_mt = std::isfinite(m_tot) ? m_tot : 0.0f;
            const float ae = std::isfinite(m_e) ? std::exp(m_e - safe_mt) : 0.0f;
            const float as = std::isfinite(ms)  ? std::exp(ms  - safe_mt) : 0.0f;
            const float l_tot = l_e * ae + ls * as;
            const float denom = (l_tot > 1e-30f) ? l_tot : 1e-30f;
            const float inv_denom = 1.0f / denom;

            out_lse[row] = safe_mt + std::log(denom);
            float* out_row = out + row * Dv;
            const float ce = ae * inv_denom;
            const float cs = as * inv_denom;
            for (int32_t d = 0; d < Dv; ++d) {
                out_row[d] = o_e[d] * ce + os[d] * cs;
            }
        }

        tot_leaves.fetch_add(loc_leaves, std::memory_order_relaxed);
        tot_tokens.fetch_add(loc_tokens, std::memory_order_relaxed);
        if (acc) {
            tot_bytes.fetch_add(loc_tokens * static_cast<int64_t>(acc->k_row_bytes + acc->v_row_bytes), std::memory_order_relaxed);
        }
    });

    if (out_counters != nullptr) {
        out_counters->queries_processed = total_rows;
        out_counters->candidates_scored = 0;
        out_counters->leaves_read = tot_leaves.load();
        out_counters->tokens_read = tot_tokens.load();
        out_counters->bytes_meta_read = 0;
        out_counters->bytes_leaf_read = tot_bytes.load();
        out_counters->threads_or_warps_used = n_threads;
        out_counters->smem_bytes_per_block = static_cast<int32_t>((leaf + Dv) * 4);
    }
}

// Block 2 CPU Backward Kernel: Recomputed Flash-style backward over leaves + summary terms.
// Computes exact dQ (and optionally d_leaf_bias and d_sum_logits).
void gtree_cpu_leaf_bwd_f32(
    const float* d_out,              // [H, C, Dv] float32
    const float* d_lse,              // [H, C] float32 or nullptr
    const float* ql,                 // [H, C, D] float32
    const float* out,                // [H, C, Dv] float32
    const float* lse,                // [H, C] float32
    const GTreeLeafPageDesc* pages,
    const GTreeMetaDesc* meta,
    const int32_t* leaf_ids,         // [H, C, B] int32
    const uint8_t* leaf_active,      // [H, C, B] uint8 or nullptr
    const float* leaf_bias,          // [H, C, B] float32 or nullptr
    const int32_t* sum_gids,         // [H, C, T_sum] int32
    const float* sum_logits,         // [H, C, T_sum] float32
    const uint8_t* sum_valid,        // [H, C, T_sum] uint8
    int32_t C,
    int32_t B,
    int32_t T_sum,
    float scale,
    int32_t need_d_leaf_bias,
    int32_t need_d_sum_logits,
    int32_t jensen_logits,
    int32_t max_threads,
    float* out_d_ql,                 // [H, C, D] float32
    float* out_d_leaf_bias,          // [H, C, B] float32 or nullptr
    float* out_d_sum_logits          // [H, C, T_sum] float32 or nullptr
) {
    const int32_t H = pages->H;
    const int32_t D = pages->D;
    const int32_t Dv = pages->Dv;
    const int32_t leaf = pages->leaf_size;
    const int32_t M_all = meta->M_all;
    const bool use_active = (leaf_active != nullptr && leaf_bias == nullptr);
    const int64_t total_rows = static_cast<int64_t>(H) * C;

    parallel_for(total_rows, max_threads, [&](int64_t r0, int64_t r1) {
        std::vector<float> dq_acc(D);
        int32_t cur_h = -1;
        std::unique_ptr<LeafAccessor> acc;

        for (int64_t row = r0; row < r1; ++row) {
            const int32_t h = static_cast<int32_t>(row / C);
            if (h != cur_h) {
                cur_h = h;
                acc = std::make_unique<LeafAccessor>(pages, h);
            }

            const float* q_ptr  = ql + row * D;
            const float* do_ptr = d_out + row * Dv;
            const float* o_ptr  = out + row * Dv;
            const float lse_r   = lse[row];

            float d_row = dot_f32(do_ptr, o_ptr, Dv);
            if (d_lse != nullptr) d_row -= d_lse[row];

            std::memset(dq_acc.data(), 0, sizeof(float) * D);

            const int32_t* ids_row = leaf_ids + row * B;
            const uint8_t* act_row = use_active ? (leaf_active + row * B) : nullptr;
            const float* bias_row  = leaf_bias ? (leaf_bias + row * B) : nullptr;
            float* dlb_row = (need_d_leaf_bias && out_d_leaf_bias) ? (out_d_leaf_bias + row * B) : nullptr;

            // Exact leaves backward
            for (int32_t bi = 0; bi < B; ++bi) {
                if (dlb_row) dlb_row[bi] = 0.0f;
                if (use_active && act_row[bi] == 0) continue;
                const int32_t lid = ids_row[bi];
                const float lb = bias_row ? bias_row[bi] : 0.0f;
                const int64_t* t_ptr = acc->tok_h + static_cast<size_t>(lid) * leaf;

                const uint8_t* k_page = nullptr;
                const uint8_t* v_page = nullptr;
                const bool contig = acc->is_contiguous_leaf(lid, k_page, v_page);

                float dlb_acc = 0.0f;
                for (int32_t s = 0; s < leaf; ++s) {
                    int64_t tid = t_ptr[s];
                    if (tid < 0) continue;
                    const void* kp = contig
                        ? static_cast<const void*>(k_page + static_cast<size_t>(s) * acc->k_row_bytes)
                        : static_cast<const void*>(acc->k_flat_h + static_cast<size_t>(tid) * acc->k_row_bytes);
                    const void* vp = contig
                        ? static_cast<const void*>(v_page + static_cast<size_t>(s) * acc->v_row_bytes)
                        : static_cast<const void*>(acc->v_flat_h + static_cast<size_t>(tid) * acc->v_row_bytes);
                    float sc = dot_generic(q_ptr, kp, acc->k_dtype, D) * scale + lb;
                    float p = std::exp(sc - lse_r);
                    float dp = dot_generic(do_ptr, vp, acc->v_dtype, Dv);
                    float ds = p * (dp - d_row);
                    axpy_generic(dq_acc.data(), kp, acc->k_dtype, scale * ds, D);
                    dlb_acc += ds;
                }
                if (dlb_row) dlb_row[bi] = dlb_acc;
            }

            // Summary terms backward
            const float* mk_h = meta->mean_k + static_cast<int64_t>(h) * M_all * D;
            const float* mv_h = meta->mean_v + static_cast<int64_t>(h) * M_all * Dv;
            const float* var_h = meta->var_k  ? (meta->var_k  + static_cast<int64_t>(h) * M_all * D) : nullptr;
            const float* rad_h = meta->radius ? (meta->radius + static_cast<int64_t>(h) * M_all)     : nullptr;
            const int32_t* sg_row = sum_gids + row * T_sum;
            const float*   sl_row = sum_logits + row * T_sum;
            const uint8_t* sv_row = sum_valid + row * T_sum;
            float* dsl_row = (need_d_sum_logits && out_d_sum_logits) ? (out_d_sum_logits + row * T_sum) : nullptr;
            const bool fold_jensen = (dsl_row == nullptr) && (jensen_logits != 0) && (var_h != nullptr) && (rad_h != nullptr);
            const float q_norm = fold_jensen ? std::sqrt(dot_f32(q_ptr, q_ptr, D)) : 0.0f;

            for (int32_t u = 0; u < T_sum; ++u) {
                if (sv_row[u] == 0) {
                    if (dsl_row) dsl_row[u] = 0.0f;
                    continue;
                }
                const int32_t g = sg_row[u];
                const float p = std::exp(sl_row[u] - lse_r);
                const float dp = dot_f32(do_ptr, mv_h + static_cast<int64_t>(g) * Dv, Dv);
                const float ds = p * (dp - d_row);
                if (dsl_row) {
                    dsl_row[u] = ds;
                } else {
                    axpy_f32(dq_acc.data(), mk_h + static_cast<int64_t>(g) * D, scale * ds, D);
                    if (fold_jensen) {
                        const float* vk = var_h + static_cast<int64_t>(g) * D;
                        float dot_q2v = 0.0f;
                        for (int32_t d = 0; d < D; ++d) {
                            float qv = q_ptr[d];
                            dot_q2v += (qv * qv) * vk[d];
                        }
                        const float second = 0.5f * scale * scale * dot_q2v;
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
                        for (int32_t d = 0; d < D; ++d) {
                            dq_acc[d] += (w_var * vk[d] + w_rad) * q_ptr[d];
                        }
                    }
                }
            }

            std::memcpy(out_d_ql + row * D, dq_acc.data(), sizeof(float) * D);
        }
    });
}

}  // extern "C"
