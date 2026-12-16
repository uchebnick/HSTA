#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// KV tensor element data types supported by CPU and CUDA engines.
enum GTreeDType : int32_t {
    GTREE_F32  = 0,
    GTREE_F16  = 1,
    GTREE_BF16 = 2,
};

// Dynamic budget kind for Block 1 (Tree Traversal).
enum GTreeBudgetKind : int32_t {
    GTREE_BUDGET_FIXED = 0,
    GTREE_BUDGET_MASS  = 1,
    GTREE_BUDGET_HEAD  = 2,
};

// Runtime hardware / kernel counters returned by native engines.
struct GTreeKernelCounters {
    int64_t queries_processed;
    int64_t candidates_scored;
    int64_t leaves_read;
    int64_t tokens_read;
    int64_t bytes_meta_read;
    int64_t bytes_leaf_read;
    int32_t threads_or_warps_used;
    int32_t smem_bytes_per_block;
};

// Constant descriptor for packed top-down tree metadata (always in VRAM / RAM).
struct GTreeMetaDesc {
    const float*   mean_k;        // [H, M_all, D] float32
    const float*   mean_v;        // [H, M_all, Dv] float32
    const int32_t* count;         // [H, M_all] int32
    const float*   log_cnt;       // [H, M_all] float32
    const float*   radius;        // [H, M_all] float32 (optional, for Jensen)
    const float*   var_k;         // [H, M_all, D] float32 (optional, for Jensen)
    const int32_t* level_offsets; // [depth]
    const int32_t* level_sizes;   // [depth]
    const int32_t* beams;         // [depth]
    int32_t H;
    int32_t M_all;
    int32_t D;
    int32_t Dv;
    int32_t depth;
    int32_t fanout;
    int32_t leaf_size;
};

// Paged leaf payload descriptor (Stage 1.5 -> Block 2).
// Works identically for ResidentLeafStore (page_table == nullptr) and SSD-backed TieredLeafStore.
struct GTreeLeafPageDesc {
    const void*    keys_pages;    // [H, n_pages, leaf, D] when is_paged, else keys_flat [H, N, D]
    const void*    values_pages;  // [H, n_pages, leaf, Dv] when is_paged, else values_flat [H, N, Dv]
    const void*    keys_flat;     // [H, N, D] (for partial tail page or token layout)
    const void*    values_flat;   // [H, N, Dv]
    const int64_t* tok;           // [H, L, leaf] int64 (-1 on padding)
    const int32_t* page_table;    // [H, L] int32 leaf_id -> resident page slot, or nullptr (identity)
    int32_t H;
    int32_t N;
    int32_t L;
    int32_t n_full_pages;         // > 0 when leaf-layout whole pages are contiguous
    int32_t leaf_size;
    int32_t D;
    int32_t Dv;
    int32_t key_dtype;            // GTreeDType
    int32_t val_dtype;            // GTreeDType
    int32_t has_page_table;       // 1 if page_table != nullptr (Tiered/SSD cache)
    int64_t k_pages_head_stride;  // elements between head h and h+1 in keys_pages (0 => packed)
    int64_t v_pages_head_stride;  // elements between head h and h+1 in values_pages (0 => packed)
    int64_t k_flat_head_stride;   // elements between head h and h+1 in keys_flat (0 => packed)
    int64_t v_flat_head_stride;   // elements between head h and h+1 in values_flat (0 => packed)
};

#ifdef __cplusplus
}
#endif
