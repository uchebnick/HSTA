#pragma once

#include "../common/gtree_arch_traits.cuh"

namespace gtree_cuda {

// Ada Lovelace (RTX 6000 Ada / 4090 / L40S, sm_89):
//   - 48 max warps / SM, 100 KB configurable SMEM / SM, 65536 regs / SM, 72-96 MB L2 cache.
//   - 4 warps/CTA (128 threads) with minBlocks=8 (<=64 regs) / minBlocks=6 (<=80 regs)
//     lifts occupancy from 16.7-33.3% to 50-66.7% with zero register spills.
template <>
struct ArchTraits<89> {
    static constexpr int SM_VERSION            = 89;
    static constexpr int MAX_SMEM_BYTES        = 100 * 1024;
    static constexpr int MAX_WARPS_PER_SM      = 48;
    static constexpr int TRAV_WARPS_PER_CTA    = 4;
    static constexpr int TRAV_MIN_BLOCKS       = 6;
    static constexpr int TRAV_MIN_BLOCKS_D256  = 4;
    static constexpr int TRAV_MIN_BLOCKS_LARGE = 3;
    static constexpr int TRAV_MW_WARPS         = 8;
    static constexpr int LEAF_WARPS_PER_CTA    = 4;
    static constexpr int LEAF_MIN_BLOCKS_FWD   = 8;
    static constexpr int LEAF_MIN_BLOCKS_D256  = 5;
    static constexpr int LEAF_MIN_BLOCKS_LARGE = 4;
    static constexpr int SPLIT_WARPS_PER_CTA   = 4;
    static constexpr int SPLIT_MIN_BLOCKS      = 6;
    static constexpr int BWD_WARPS_PER_CTA     = 4;
    static constexpr int BWD_MIN_BLOCKS        = 6;
    static constexpr int BWD_MIN_BLOCKS_D256   = 4;
    static constexpr int BWD_MIN_BLOCKS_LARGE  = 3;
    static constexpr int LEAF_STAGES           = 2;
};

}  // namespace gtree_cuda
