#pragma once

namespace gtree_cuda {

// Architecture traits template specialized per SM family (sm_80, sm_89, and future sm_90/sm_100).
// Every specialization tunes warps-per-CTA, SMEM staging budget, and register tile width for its SM.
template <int SM>
struct ArchTraits;

}  // namespace gtree_cuda
