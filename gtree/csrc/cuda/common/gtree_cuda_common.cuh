#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../../common/gtree_types.h"

namespace gtree_cuda {

static constexpr float NEG_LOGIT = -1e9f;
static constexpr float NEG_INF   = -3.402823466e+38f;
static constexpr int   WARP_SIZE = 32;

// TensorLean-friendly explicit invariants (compiled out on device, preserved as specs/asserts).
#if defined(GTREE_TENSORLEAN_SPEC)
  #define GTREE_INVARIANT(cond) do { if (!(cond)) __trap(); } while (0)
#else
  #define GTREE_INVARIANT(cond) ((void)0)
#endif

// Full-mask deterministic warp sum reduction (all 32 lanes active, race-free).
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return __shfl_sync(0xFFFFFFFFu, val, 0);
}

// Full-mask deterministic warp max reduction (all 32 lanes active).
__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        val = fmaxf(val, other);
    }
    return __shfl_sync(0xFFFFFFFFu, val, 0);
}

// Warp-level argmax: returns (max_val, min_pos_on_tie) broadcast to all 32 lanes.
struct ValPos {
    float val;
    int32_t pos;
};

__device__ __forceinline__ ValPos warp_reduce_argmax(float val, int32_t pos, int32_t invalid_pos = 0x7FFFFFFF) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float   ov = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        int32_t op = __shfl_down_sync(0xFFFFFFFFu, pos, offset);
        bool valid_self  = (pos >= 0 && pos < invalid_pos);
        bool valid_other = (op >= 0 && op < invalid_pos);
        bool take = valid_other && (
            !valid_self || (ov > val) || (ov == val && op < pos) || (isnan(val) && !isnan(ov))
        );
        if (take) {
            val = ov;
            pos = op;
        }
    }
    ValPos res;
    res.val = __shfl_sync(0xFFFFFFFFu, val, 0);
    res.pos = __shfl_sync(0xFFFFFFFFu, pos, 0);
    return res;
}

// Generic scalar element load converting F32 / F16 / BF16 -> float32.
__device__ __forceinline__ float load_elem_f32(const void* ptr, int64_t idx, int32_t dtype) {
    if (dtype == GTREE_F32) {
        return __ldg(reinterpret_cast<const float*>(ptr) + idx);
    } else if (dtype == GTREE_F16) {
        return __half2float(__ldg(reinterpret_cast<const __half*>(ptr) + idx));
    } else {
        return __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(ptr) + idx));
    }
}

__device__ __forceinline__ bool is_vec4_ptr_aligned(const void* ptr, int32_t dtype) {
    const uintptr_t mask = (dtype == GTREE_F32) ? uintptr_t(15) : uintptr_t(7);
    return (ptr == nullptr) || ((reinterpret_cast<uintptr_t>(ptr) & mask) == 0);
}

// Vectorized 4-element load (float4 for F32, uint2 = 2x half2 / bf162 for F16/BF16).
// Caller guarantees d_base % 4 == 0, d_base + 3 < D, and 8/16-byte row alignment.
__device__ __forceinline__ void load_vec4_f32(const void* ptr, int32_t d_base, int32_t dtype, float out[4]) {
    if (dtype == GTREE_F32) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ptr) + d_base));
        out[0] = v.x;
        out[1] = v.y;
        out[2] = v.z;
        out[3] = v.w;
    } else if (dtype == GTREE_F16) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(ptr) + d_base));
        __half2 h0, h1;
        memcpy(&h0, &v.x, sizeof(__half2));
        memcpy(&h1, &v.y, sizeof(__half2));
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    } else {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(ptr) + d_base));
        __nv_bfloat162 b0, b1;
        memcpy(&b0, &v.x, sizeof(__nv_bfloat162));
        memcpy(&b1, &v.y, sizeof(__nv_bfloat162));
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
    }
}

__device__ __forceinline__ void load_vec4_fp32(const float* ptr, int32_t d_base, float out[4]) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(ptr + d_base));
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
}

__device__ __forceinline__ void load_vec4_fp32_smem(const float* ptr, int32_t d_base, float out[4]) {
    const float4 v = *reinterpret_cast<const float4*>(ptr + d_base);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
}

__device__ __forceinline__ void store_vec4_fp32(float* ptr, int32_t d_base, const float in[4]) {
    float4 v;
    v.x = in[0];
    v.y = in[1];
    v.z = in[2];
    v.w = in[3];
    *reinterpret_cast<float4*>(ptr + d_base) = v;
}

__device__ __forceinline__ bool is_vec8_ptr_aligned(const void* ptr) {
    return (ptr == nullptr) || ((reinterpret_cast<uintptr_t>(ptr) & uintptr_t(15)) == 0);
}

// Vectorized 8-element load (2x float4 for F32, 1x uint4 128-bit for F16/BF16).
// Caller guarantees d_base % 8 == 0, d_base + 7 < D, and 16-byte row alignment.
__device__ __forceinline__ void load_vec8_f32(const void* ptr, int32_t d_base, int32_t dtype, float out[8]) {
    if (dtype == GTREE_F32) {
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ptr) + d_base));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ptr) + d_base + 4));
        out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
        out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
    } else if (dtype == GTREE_F16) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(ptr) + d_base));
        __half2 h0, h1, h2, h3;
        memcpy(&h0, &v.x, sizeof(__half2));
        memcpy(&h1, &v.y, sizeof(__half2));
        memcpy(&h2, &v.z, sizeof(__half2));
        memcpy(&h3, &v.w, sizeof(__half2));
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    } else {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(ptr) + d_base));
        __nv_bfloat162 b0, b1, b2, b3;
        memcpy(&b0, &v.x, sizeof(__nv_bfloat162));
        memcpy(&b1, &v.y, sizeof(__nv_bfloat162));
        memcpy(&b2, &v.z, sizeof(__nv_bfloat162));
        memcpy(&b3, &v.w, sizeof(__nv_bfloat162));
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    }
}

__device__ __forceinline__ void load_vec8_fp32(const float* ptr, int32_t d_base, float out[8]) {
    const float4 v0 = __ldg(reinterpret_cast<const float4*>(ptr + d_base));
    const float4 v1 = __ldg(reinterpret_cast<const float4*>(ptr + d_base + 4));
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
}

__device__ __forceinline__ void load_vec8_fp32_smem(const float* ptr, int32_t d_base, float out[8]) {
    const float4 v0 = *reinterpret_cast<const float4*>(ptr + d_base);
    const float4 v1 = *reinterpret_cast<const float4*>(ptr + d_base + 4);
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
}

__device__ __forceinline__ void store_vec8_fp32(float* ptr, int32_t d_base, const float in[8]) {
    float4 v0, v1;
    v0.x = in[0]; v0.y = in[1]; v0.z = in[2]; v0.w = in[3];
    v1.x = in[4]; v1.y = in[5]; v1.z = in[6]; v1.w = in[7];
    *reinterpret_cast<float4*>(ptr + d_base)     = v0;
    *reinterpret_cast<float4*>(ptr + d_base + 4) = v1;
}

__device__ __forceinline__ uint32_t dtype_bytes_dev(int32_t dtype) {
    return (dtype == GTREE_F32) ? 4u : 2u;
}

// Device helper to resolve byte pointer to token `s` of leaf `lid` in head `h`.
// Supports ResidentLeafStore (contiguous whole pages + partial tail + token layout)
// AND SSD-paged TieredLeafStore via `page_table`.
struct DeviceLeafAccessor {
    const uint8_t* k_pages_h;
    const uint8_t* v_pages_h;
    const uint8_t* k_flat_h;
    const uint8_t* v_flat_h;
    const int64_t* tok_h;
    const int32_t* pt_h;
    int32_t  n_full_pages;
    int32_t  leaf;
    int32_t  D;
    int32_t  Dv;
    int32_t  k_dtype;
    int32_t  v_dtype;
    uint32_t k_row_bytes;
    uint32_t v_row_bytes;
    uint32_t k_page_bytes;
    uint32_t v_page_bytes;
    bool     has_page_table;

    __device__ __forceinline__ DeviceLeafAccessor(const GTreeLeafPageDesc& desc, int32_t h)
        : n_full_pages(desc.n_full_pages),
          leaf(desc.leaf_size),
          D(desc.D),
          Dv(desc.Dv),
          k_dtype(desc.key_dtype),
          v_dtype(desc.val_dtype),
          k_row_bytes(static_cast<uint32_t>(desc.D) * dtype_bytes_dev(desc.key_dtype)),
          v_row_bytes(static_cast<uint32_t>(desc.Dv) * dtype_bytes_dev(desc.val_dtype)),
          k_page_bytes(static_cast<uint32_t>(desc.leaf_size) * k_row_bytes),
          v_page_bytes(static_cast<uint32_t>(desc.leaf_size) * v_row_bytes),
          has_page_table(desc.has_page_table != 0 && desc.page_table != nullptr) {
        const size_t k_eb = dtype_bytes_dev(desc.key_dtype);
        const size_t v_eb = dtype_bytes_dev(desc.val_dtype);
        const size_t kp_stride_bytes = (desc.k_pages_head_stride > 0)
            ? static_cast<size_t>(desc.k_pages_head_stride) * k_eb
            : static_cast<size_t>(desc.n_full_pages) * k_page_bytes;
        const size_t vp_stride_bytes = (desc.v_pages_head_stride > 0)
            ? static_cast<size_t>(desc.v_pages_head_stride) * v_eb
            : static_cast<size_t>(desc.n_full_pages) * v_page_bytes;
        const size_t kf_stride_bytes = (desc.k_flat_head_stride > 0)
            ? static_cast<size_t>(desc.k_flat_head_stride) * k_eb
            : static_cast<size_t>(desc.N) * k_row_bytes;
        const size_t vf_stride_bytes = (desc.v_flat_head_stride > 0)
            ? static_cast<size_t>(desc.v_flat_head_stride) * v_eb
            : static_cast<size_t>(desc.N) * v_row_bytes;
        k_pages_h = desc.keys_pages
            ? reinterpret_cast<const uint8_t*>(desc.keys_pages) + static_cast<size_t>(h) * kp_stride_bytes
            : nullptr;
        v_pages_h = desc.values_pages
            ? reinterpret_cast<const uint8_t*>(desc.values_pages) + static_cast<size_t>(h) * vp_stride_bytes
            : nullptr;
        k_flat_h = reinterpret_cast<const uint8_t*>(desc.keys_flat) + static_cast<size_t>(h) * kf_stride_bytes;
        v_flat_h = reinterpret_cast<const uint8_t*>(desc.values_flat) + static_cast<size_t>(h) * vf_stride_bytes;
        tok_h    = desc.tok + static_cast<size_t>(h) * desc.L * desc.leaf_size;
        pt_h     = has_page_table ? (desc.page_table + static_cast<size_t>(h) * desc.L) : nullptr;
    }

    __device__ __forceinline__ bool leaf_ptrs(int32_t lid, const uint8_t*& kp, const uint8_t*& vp) const {
        if (has_page_table) {
            int32_t slot = pt_h[lid];
            if (slot < 0 || slot >= n_full_pages || k_pages_h == nullptr || v_pages_h == nullptr) return false;
            kp = k_pages_h + static_cast<size_t>(slot) * k_page_bytes;
            vp = v_pages_h + static_cast<size_t>(slot) * v_page_bytes;
            return true;
        }
        if (k_pages_h != nullptr && v_pages_h != nullptr && lid >= 0 && lid < n_full_pages) {
            kp = k_pages_h + static_cast<size_t>(lid) * k_page_bytes;
            vp = v_pages_h + static_cast<size_t>(lid) * v_page_bytes;
            return true;
        }
        return false;
    }
};

__device__ __forceinline__ bool resolve_leaf_bases_cmem(
    const GTreeLeafPageDesc& desc, int32_t h, int32_t lid,
    uint32_t k_row_bytes, uint32_t v_row_bytes,
    const uint8_t*& k_base, const uint8_t*& v_base
) {
    const size_t k_eb = dtype_bytes_dev(desc.key_dtype);
    const size_t v_eb = dtype_bytes_dev(desc.val_dtype);
    if (desc.keys_pages != nullptr && desc.values_pages != nullptr) {
        int32_t slot = lid;
        if (desc.has_page_table != 0 && desc.page_table != nullptr) {
            slot = __ldg(desc.page_table + static_cast<size_t>(h) * desc.L + lid);
        }
        if (slot >= 0 && slot < desc.n_full_pages) {
            const size_t k_page_bytes = static_cast<size_t>(desc.leaf_size) * k_row_bytes;
            const size_t v_page_bytes = static_cast<size_t>(desc.leaf_size) * v_row_bytes;
            const size_t kp_stride = (desc.k_pages_head_stride > 0)
                ? static_cast<size_t>(desc.k_pages_head_stride) * k_eb
                : static_cast<size_t>(desc.n_full_pages) * k_page_bytes;
            const size_t vp_stride = (desc.v_pages_head_stride > 0)
                ? static_cast<size_t>(desc.v_pages_head_stride) * v_eb
                : static_cast<size_t>(desc.n_full_pages) * v_page_bytes;
            k_base = reinterpret_cast<const uint8_t*>(desc.keys_pages)
                + static_cast<size_t>(h) * kp_stride + static_cast<size_t>(slot) * k_page_bytes;
            v_base = reinterpret_cast<const uint8_t*>(desc.values_pages)
                + static_cast<size_t>(h) * vp_stride + static_cast<size_t>(slot) * v_page_bytes;
            return true;
        }
    }
    const size_t kf_stride = (desc.k_flat_head_stride > 0)
        ? static_cast<size_t>(desc.k_flat_head_stride) * k_eb
        : static_cast<size_t>(desc.N) * k_row_bytes;
    const size_t vf_stride = (desc.v_flat_head_stride > 0)
        ? static_cast<size_t>(desc.v_flat_head_stride) * v_eb
        : static_cast<size_t>(desc.N) * v_row_bytes;
    k_base = reinterpret_cast<const uint8_t*>(desc.keys_flat) + static_cast<size_t>(h) * kf_stride;
    v_base = reinterpret_cast<const uint8_t*>(desc.values_flat) + static_cast<size_t>(h) * vf_stride;
    return false;
}

__device__ __forceinline__ int32_t head_width_dev(
    int32_t k_hard, int32_t fanout, int32_t levels_above, int32_t floor_w, int32_t cap
) {
    int64_t span = 1;
    for (int32_t l = 0; l < levels_above; ++l) span *= fanout;
    int64_t want = (static_cast<int64_t>(k_hard) + span - 1) / span;
    if (want < floor_w) want = floor_w;
    if (want > cap) want = cap;
    return static_cast<int32_t>(want);
}

}  // namespace gtree_cuda
