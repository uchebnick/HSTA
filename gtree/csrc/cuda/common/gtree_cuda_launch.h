#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#include "../../common/gtree_types.h"

namespace gtree_cuda {

// Per-architecture launcher signatures (implemented in sm80/kernels_sm80.cu, sm89/kernels_sm89.cu, ...).
#define DECLARE_ARCH_LAUNCHERS(SUFFIX)                                                                   \
    void launch_traverse_##SUFFIX(                                                                       \
        const void* qh, int32_t q_dtype, const void* qlogit, int32_t ql_dtype,                           \
        const GTreeMetaDesc& meta,                                                                       \
        int32_t C, float scale, int32_t budget_kind, float mass_p, const int32_t* k_hard,                \
        int32_t jensen_sel, int32_t jensen_log,                                                          \
        int32_t max_k, int32_t max_b, int32_t T_sum, int32_t T_sets,                                     \
        int32_t* out_leaf_ids, uint8_t* out_leaf_act,                                                    \
        int32_t* out_sum_gids, float* out_sum_logits, uint8_t* out_sum_valid,                            \
        float* out_sum_m, float* out_sum_l, float* out_sum_o,                                            \
        int64_t* out_scored, float* out_expected, int32_t* out_sets,                                     \
        GTreeKernelCounters* out_counters, cudaStream_t stream);                                         \
                                                                                                         \
    void launch_leaf_fwd_##SUFFIX(                                                                       \
        const void* ql, int32_t q_dtype, const GTreeLeafPageDesc& pages,                                 \
        const int32_t* leaf_ids, const uint8_t* leaf_act, const float* leaf_bias,                        \
        const float* sum_m, const float* sum_l, const float* sum_o,                                      \
        int32_t C, int32_t B, float scale,                                                               \
        float* out, float* out_lse,                                                                      \
        float* split_part_m, float* split_part_l, float* split_part_o, int32_t split_cap,                \
        GTreeKernelCounters* out_counters, cudaStream_t stream);                                         \
                                                                                                         \
    void launch_leaf_bwd_##SUFFIX(                                                                       \
        const float* d_out, const float* d_lse, const void* ql, int32_t q_dtype,                         \
        const float* out, const float* lse,                                                              \
        const GTreeLeafPageDesc& pages, const GTreeMetaDesc& meta,                                       \
        const int32_t* leaf_ids, const uint8_t* leaf_act, const float* leaf_bias,                        \
        const int32_t* sum_gids, const float* sum_logits, const uint8_t* sum_valid,                      \
        int32_t C, int32_t B, int32_t T_sum, float scale,                                                \
        int32_t need_d_leaf_bias, int32_t need_d_sum_logits, int32_t jensen_logits,                     \
        float* out_d_ql, float* out_d_leaf_bias, float* out_d_sum_logits,                                \
        GTreeKernelCounters* out_counters, cudaStream_t stream);

DECLARE_ARCH_LAUNCHERS(sm80)
DECLARE_ARCH_LAUNCHERS(sm89)

#undef DECLARE_ARCH_LAUNCHERS

}  // namespace gtree_cuda
