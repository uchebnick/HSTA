#pragma once

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_neon.h>
  #define GTREE_CPU_NEON 1
#elif defined(__AVX2__)
  #include <immintrin.h>
  #define GTREE_CPU_AVX2 1
#endif

#include "../common/gtree_types.h"

namespace gtree_cpu {

static constexpr float NEG_LOGIT = -1e9f;

// Portable IEEE-754 float16 -> float32 conversion (fallback if no native fp16 instruction).
static inline float fp16_bits_to_f32_scalar(uint16_t h) {
#if defined(GTREE_CPU_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

static inline float bf16_bits_to_f32_scalar(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Fast SIMD dot product: float32 . float32
static inline float dot_f32(const float* __restrict a, const float* __restrict b, int32_t D) {
#if defined(GTREE_CPU_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    int32_t d = 0;
    for (; d + 16 <= D; d += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + d),      vld1q_f32(b + d));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + d + 4),  vld1q_f32(b + d + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + d + 8),  vld1q_f32(b + d + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + d + 12), vld1q_f32(b + d + 12));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; d + 4 <= D; d += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + d), vld1q_f32(b + d));
    }
    float sum = vaddvq_f32(acc0);
    for (; d < D; ++d) sum += a[d] * b[d];
    return sum;
#elif defined(GTREE_CPU_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t d = 0;
    for (; d + 16 <= D; d += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d),     _mm256_loadu_ps(b + d),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; d + 8 <= D; d += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc0);
    }
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    float sum = _mm_cvtss_f32(s4);
    for (; d < D; ++d) sum += a[d] * b[d];
    return sum;
#else
    float sum = 0.0f;
    for (int32_t d = 0; d < D; ++d) sum += a[d] * b[d];
    return sum;
#endif
}

// Fast SIMD axpy: dst[d] += w * src[d] (float32)
static inline void axpy_f32(float* __restrict dst, const float* __restrict src, float w, int32_t D) {
#if defined(GTREE_CPU_NEON)
    float32x4_t vw = vdupq_n_f32(w);
    int32_t d = 0;
    for (; d + 16 <= D; d += 16) {
        vst1q_f32(dst + d,      vfmaq_f32(vld1q_f32(dst + d),      vld1q_f32(src + d),      vw));
        vst1q_f32(dst + d + 4,  vfmaq_f32(vld1q_f32(dst + d + 4),  vld1q_f32(src + d + 4),  vw));
        vst1q_f32(dst + d + 8,  vfmaq_f32(vld1q_f32(dst + d + 8),  vld1q_f32(src + d + 8),  vw));
        vst1q_f32(dst + d + 12, vfmaq_f32(vld1q_f32(dst + d + 12), vld1q_f32(src + d + 12), vw));
    }
    for (; d + 4 <= D; d += 4) {
        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(src + d), vw));
    }
    for (; d < D; ++d) dst[d] += w * src[d];
#elif defined(GTREE_CPU_AVX2)
    __m256 vw = _mm256_set1_ps(w);
    int32_t d = 0;
    for (; d + 8 <= D; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(_mm256_loadu_ps(src + d), vw, _mm256_loadu_ps(dst + d)));
    }
    for (; d < D; ++d) dst[d] += w * src[d];
#else
    for (int32_t d = 0; d < D; ++d) dst[d] += w * src[d];
#endif
}

// Fast SIMD scale: dst[d] *= s
static inline void scale_f32(float* __restrict dst, float s, int32_t D) {
#if defined(GTREE_CPU_NEON)
    float32x4_t vs = vdupq_n_f32(s);
    int32_t d = 0;
    for (; d + 8 <= D; d += 8) {
        vst1q_f32(dst + d,     vmulq_f32(vld1q_f32(dst + d),     vs));
        vst1q_f32(dst + d + 4, vmulq_f32(vld1q_f32(dst + d + 4), vs));
    }
    for (; d + 4 <= D; d += 4) {
        vst1q_f32(dst + d, vmulq_f32(vld1q_f32(dst + d), vs));
    }
    for (; d < D; ++d) dst[d] *= s;
#elif defined(GTREE_CPU_AVX2)
    __m256 vs = _mm256_set1_ps(s);
    int32_t d = 0;
    for (; d + 8 <= D; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(dst + d), vs));
    }
    for (; d < D; ++d) dst[d] *= s;
#else
    for (int32_t d = 0; d < D; ++d) dst[d] *= s;
#endif
}

// Dot product with generic KV row (F32 / F16 / BF16) against float32 query vector.
static inline float dot_generic(const float* __restrict q, const void* __restrict kv, int32_t dtype, int32_t D) {
    if (dtype == GTREE_F32) {
        return dot_f32(q, static_cast<const float*>(kv), D);
    }
    const uint16_t* p = static_cast<const uint16_t*>(kv);
    if (dtype == GTREE_F16) {
#if defined(GTREE_CPU_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        int32_t d = 0;
        const __fp16* hp = reinterpret_cast<const __fp16*>(p);
        for (; d + 8 <= D; d += 8) {
            float16x8_t h8 = vld1q_f16(hp + d);
            acc0 = vfmaq_f32(acc0, vld1q_f32(q + d),     vcvt_f32_f16(vget_low_f16(h8)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4), vcvt_f32_f16(vget_high_f16(h8)));
        }
        float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        for (; d < D; ++d) sum += q[d] * static_cast<float>(hp[d]);
        return sum;
#elif defined(GTREE_CPU_AVX2) && defined(__F16C__)
        __m256 acc = _mm256_setzero_ps();
        int32_t d = 0;
        for (; d + 8 <= D; d += 8) {
            __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + d));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_cvtph_ps(h8), acc);
        }
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        float sum = _mm_cvtss_f32(s4);
        for (; d < D; ++d) sum += q[d] * fp16_bits_to_f32_scalar(p[d]);
        return sum;
#else
        float sum = 0.0f;
        for (int32_t d = 0; d < D; ++d) sum += q[d] * fp16_bits_to_f32_scalar(p[d]);
        return sum;
#endif
    }
    // BF16
#if defined(GTREE_CPU_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int32_t d = 0;
    for (; d + 8 <= D; d += 8) {
        uint16x8_t b8 = vld1q_u16(p + d);
        uint32x4_t lo = vshlq_n_u32(vmovl_u16(vget_low_u16(b8)), 16);
        uint32x4_t hi = vshlq_n_u32(vmovl_u16(vget_high_u16(b8)), 16);
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + d),     vreinterpretq_f32_u32(lo));
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4), vreinterpretq_f32_u32(hi));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; d < D; ++d) sum += q[d] * bf16_bits_to_f32_scalar(p[d]);
    return sum;
#else
    float sum = 0.0f;
    for (int32_t d = 0; d < D; ++d) sum += q[d] * bf16_bits_to_f32_scalar(p[d]);
    return sum;
#endif
}

// AXPY with generic KV row (F32 / F16 / BF16): dst += w * kv
static inline void axpy_generic(float* __restrict dst, const void* __restrict kv, int32_t dtype, float w, int32_t D) {
    if (dtype == GTREE_F32) {
        axpy_f32(dst, static_cast<const float*>(kv), w, D);
        return;
    }
    const uint16_t* p = static_cast<const uint16_t*>(kv);
    if (dtype == GTREE_F16) {
#if defined(GTREE_CPU_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
        float32x4_t vw = vdupq_n_f32(w);
        const __fp16* hp = reinterpret_cast<const __fp16*>(p);
        int32_t d = 0;
        for (; d + 8 <= D; d += 8) {
            float16x8_t h8 = vld1q_f16(hp + d);
            vst1q_f32(dst + d,     vfmaq_f32(vld1q_f32(dst + d),     vcvt_f32_f16(vget_low_f16(h8)),  vw));
            vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vcvt_f32_f16(vget_high_f16(h8)), vw));
        }
        for (; d < D; ++d) dst[d] += w * static_cast<float>(hp[d]);
        return;
#elif defined(GTREE_CPU_AVX2) && defined(__F16C__)
        __m256 vw = _mm256_set1_ps(w);
        int32_t d = 0;
        for (; d + 8 <= D; d += 8) {
            __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + d));
            _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(_mm256_cvtph_ps(h8), vw, _mm256_loadu_ps(dst + d)));
        }
        for (; d < D; ++d) dst[d] += w * fp16_bits_to_f32_scalar(p[d]);
        return;
#else
        for (int32_t d = 0; d < D; ++d) dst[d] += w * fp16_bits_to_f32_scalar(p[d]);
        return;
#endif
    }
    // BF16
#if defined(GTREE_CPU_NEON)
    float32x4_t vw = vdupq_n_f32(w);
    int32_t d = 0;
    for (; d + 8 <= D; d += 8) {
        uint16x8_t b8 = vld1q_u16(p + d);
        uint32x4_t lo = vshlq_n_u32(vmovl_u16(vget_low_u16(b8)), 16);
        uint32x4_t hi = vshlq_n_u32(vmovl_u16(vget_high_u16(b8)), 16);
        vst1q_f32(dst + d,     vfmaq_f32(vld1q_f32(dst + d),     vreinterpretq_f32_u32(lo), vw));
        vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vreinterpretq_f32_u32(hi), vw));
    }
    for (; d < D; ++d) dst[d] += w * bf16_bits_to_f32_scalar(p[d]);
#else
    for (int32_t d = 0; d < D; ++d) dst[d] += w * bf16_bits_to_f32_scalar(p[d]);
#endif
}

// Element byte size for GTreeDType
static inline size_t dtype_bytes(int32_t dtype) {
    return (dtype == GTREE_F32) ? 4u : 2u;
}

// Persistent lightweight static thread pool to eliminate per-call pthread spawn overhead.
class StaticThreadPool {
public:
    StaticThreadPool() {
        int32_t hw = static_cast<int32_t>(std::thread::hardware_concurrency());
        if (hw < 1) hw = 1;
        n_workers_ = hw - 1;
        workers_.reserve(n_workers_);
        for (int32_t i = 0; i < n_workers_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i + 1); });
        }
    }

    ~StaticThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) w.join();
    }

    int32_t total_threads() const { return n_workers_ + 1; }

    int32_t run(int64_t total, int32_t max_threads, const std::function<void(int64_t, int64_t)>& fn) {
        int32_t avail = n_workers_ + 1;
        int32_t nt = (max_threads > 0 && max_threads < avail) ? max_threads : avail;
        if (total < 16 || nt <= 1) {
            fn(0, total);
            return 1;
        }
        if (nt > total) nt = static_cast<int32_t>(total);
        // Serialize concurrent callers cleanly
        std::lock_guard<std::mutex> call_lk(call_mu_);
        int64_t grain = (total >= nt * 8) ? 4 : 1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            total_ = total;
            grain_ = grain;
            active_nt_ = nt;
            next_idx_.store(0, std::memory_order_relaxed);
            remaining_.store(nt - 1, std::memory_order_relaxed);
            ++gen_;
        }
        cv_start_.notify_all();

        // Main thread participates in dynamic work stealing
        drain_work(fn, total, grain);

        // Wait for worker threads
        if (remaining_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lk(done_mu_);
            cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
        return nt;
    }

private:
    void drain_work(const std::function<void(int64_t, int64_t)>& fn, int64_t total, int64_t grain) {
        for (;;) {
            int64_t s = next_idx_.fetch_add(grain, std::memory_order_relaxed);
            if (s >= total) break;
            int64_t e = s + grain;
            if (e > total) e = total;
            fn(s, e);
        }
    }

    void worker_loop(int32_t tid) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(int64_t, int64_t)>* fn = nullptr;
            int64_t total = 0;
            int64_t grain = 1;
            int32_t nt = 1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                fn = fn_;
                total = total_;
                grain = grain_;
                nt = active_nt_;
            }
            if (tid < nt) {
                drain_work(*fn, total, grain);
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(done_mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int32_t n_workers_ = 0;
    std::vector<std::thread> workers_;
    std::mutex call_mu_;
    std::mutex mu_;
    std::mutex done_mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    const std::function<void(int64_t, int64_t)>* fn_ = nullptr;
    int64_t total_ = 0;
    int64_t grain_ = 1;
    int32_t active_nt_ = 1;
    std::atomic<int64_t> next_idx_{0};
    std::atomic<int32_t> remaining_{0};
};

static inline StaticThreadPool& global_pool() {
    static StaticThreadPool pool;
    return pool;
}

static inline int32_t parallel_for(int64_t total, int32_t max_threads, const std::function<void(int64_t, int64_t)>& fn) {
    if (total <= 0) return 1;
    return global_pool().run(total, max_threads, fn);
}

// 4-way unrolled dot product for float32 contiguous leaf blocks: loads q once per 4 keys.
static inline void dot_f32_4x(
    const float* __restrict q,
    const float* __restrict k0,
    const float* __restrict k1,
    const float* __restrict k2,
    const float* __restrict k3,
    int32_t D,
    float& r0, float& r1, float& r2, float& r3
) {
#if defined(GTREE_CPU_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    int32_t d = 0;
    for (; d + 4 <= D; d += 4) {
        float32x4_t vq = vld1q_f32(q + d);
        a0 = vfmaq_f32(a0, vq, vld1q_f32(k0 + d));
        a1 = vfmaq_f32(a1, vq, vld1q_f32(k1 + d));
        a2 = vfmaq_f32(a2, vq, vld1q_f32(k2 + d));
        a3 = vfmaq_f32(a3, vq, vld1q_f32(k3 + d));
    }
    r0 = vaddvq_f32(a0);
    r1 = vaddvq_f32(a1);
    r2 = vaddvq_f32(a2);
    r3 = vaddvq_f32(a3);
    for (; d < D; ++d) {
        float qv = q[d];
        r0 += qv * k0[d]; r1 += qv * k1[d]; r2 += qv * k2[d]; r3 += qv * k3[d];
    }
#elif defined(GTREE_CPU_AVX2)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int32_t d = 0;
    for (; d + 8 <= D; d += 8) {
        __m256 vq = _mm256_loadu_ps(q + d);
        a0 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k0 + d), a0);
        a1 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k1 + d), a1);
        a2 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k2 + d), a2);
        a3 = _mm256_fmadd_ps(vq, _mm256_loadu_ps(k3 + d), a3);
    }
    auto hsum = [](__m256 v) {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };
    r0 = hsum(a0); r1 = hsum(a1); r2 = hsum(a2); r3 = hsum(a3);
    for (; d < D; ++d) {
        float qv = q[d];
        r0 += qv * k0[d]; r1 += qv * k1[d]; r2 += qv * k2[d]; r3 += qv * k3[d];
    }
#else
    r0 = r1 = r2 = r3 = 0.0f;
    for (int32_t d = 0; d < D; ++d) {
        float qv = q[d];
        r0 += qv * k0[d]; r1 += qv * k1[d]; r2 += qv * k2[d]; r3 += qv * k3[d];
    }
#endif
}

}  // namespace gtree_cpu
