#pragma once

#include "../common/gtree_arch_traits.cuh"

namespace gtree_cuda {

// Ampere (A100, sm_80):
//   - 64 max warps / SM, 164 KB configurable SMEM / SM, 65536 regs / SM, 40 MB L2.
//   - 8 warps/CTA (256 threads) maximizes latency hiding for HBM reads and fits >=2 CTAs/SM.
template <>
struct ArchTraits<80> {
    static constexpr int SM_VERSION            = 80;
    static constexpr int MAX_SMEM_BYTES        = 164 * 1024;
    static constexpr int MAX_WARPS_PER_SM      = 64;
    static constexpr int TRAV_WARPS_PER_CTA    = 8;
    static constexpr int TRAV_MIN_BLOCKS       = 3;
    static constexpr int TRAV_MIN_BLOCKS_D256  = 2;
    static constexpr int TRAV_MIN_BLOCKS_LARGE = 1;
    static constexpr int TRAV_MW_WARPS         = 8;
    static constexpr int LEAF_WARPS_PER_CTA    = 8;
    static constexpr int LEAF_MIN_BLOCKS_FWD   = 4;
    static constexpr int LEAF_MIN_BLOCKS_D256  = 2;
    static constexpr int LEAF_MIN_BLOCKS_LARGE = 2;
    static constexpr int SPLIT_WARPS_PER_CTA   = 4;
    static constexpr int SPLIT_MIN_BLOCKS      = 6;
    static constexpr int BWD_WARPS_PER_CTA     = 8;
    static constexpr int BWD_MIN_BLOCKS        = 3;
    static constexpr int BWD_MIN_BLOCKS_D256   = 2;
    static constexpr int BWD_MIN_BLOCKS_LARGE  = 2;
    static constexpr int LEAF_STAGES           = 2;
};

}  // namespace gtree_cuda
