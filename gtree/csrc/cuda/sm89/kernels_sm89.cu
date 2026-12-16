#include "traits_sm89.cuh"
#include "../common/gtree_launch_impl.cuh"

namespace gtree_cuda {

using Traits89 = ArchTraits<89>;

void launch_traverse_sm89(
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
    launch_traverse_arch<Traits89>(
        qh, q_dtype, qlogit, ql_dtype, meta, C, scale, budget_kind, mass_p, k_hard,
        jensen_sel, jensen_log, max_k, max_b, T_sum, T_sets,
        out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
        out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets,
        out_counters, stream
    );
}

void launch_leaf_fwd_sm89(
    const void* ql, int32_t q_dtype, const GTreeLeafPageDesc& pages,
    const int32_t* leaf_ids, const uint8_t* leaf_act, const float* leaf_bias,
    const float* sum_m, const float* sum_l, const float* sum_o,
    int32_t C, int32_t B, float scale,
    float* out, float* out_lse,
    float* split_part_m, float* split_part_l, float* split_part_o, int32_t split_cap,
    GTreeKernelCounters* out_counters, cudaStream_t stream
) {
    launch_leaf_fwd_arch<Traits89>(
        ql, q_dtype, pages, leaf_ids, leaf_act, leaf_bias, sum_m, sum_l, sum_o,
        C, B, scale, out, out_lse, split_part_m, split_part_l, split_part_o, split_cap,
        out_counters, stream
    );
}

void launch_leaf_bwd_sm89(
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
    launch_leaf_bwd_arch<Traits89>(
        d_out, d_lse, ql, q_dtype, out, lse, pages, meta, leaf_ids, leaf_act, leaf_bias,
        sum_gids, sum_logits, sum_valid, C, B, T_sum, scale,
        need_d_leaf_bias, need_d_sum_logits, jensen_logits, out_d_ql, out_d_leaf_bias, out_d_sum_logits,
        out_counters, stream
    );
}

}  // namespace gtree_cuda
