#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <emmintrin.h>
#endif

namespace ink {

// Median of `n` timing samples (n >= 1; the input is not modified). Used by the hybrid-MoE startup
// calibration so a single cold page-fault / NVMe spike cannot skew the CPU-vs-PCIe crossover.
inline double calibration_median(const double* samples, int n) {
    if (samples == nullptr || n <= 0) return 0.0;
    std::vector<double> v(samples, samples + n);
    std::sort(v.begin(), v.end());
    const int mid = n / 2;
    return (n % 2) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

enum class MoeQuantKind : uint8_t {
    NVFP4 = 0,
    MXFP8 = 1,
    Q3_G64 = 2,
    Q2_G64 = 3,
};

struct ExpertWeightView {
    MoeQuantKind kind = MoeQuantKind::NVFP4;
    const uint8_t* w13_a = nullptr; // NVFP4: w13_u8, MXFP8: w13_u8, Q3: w13_lo, Q2: w13_u8
    const uint8_t* w13_b = nullptr; // NVFP4: w13_scale_e4m3, MXFP8: w13_scale_ue8m0, Q3: w13_hi, Q2: nullptr
    const uint16_t* w13_sc_f16 = nullptr; // Q3/Q2 F16 scale
    const uint16_t* w13_mn_f16 = nullptr; // Q3/Q2 F16 min
    float w13_gscale = 1.0f;              // NVFP4 amax / denom

    const uint8_t* w2_a = nullptr;
    const uint8_t* w2_b = nullptr;
    const uint16_t* w2_sc_f16 = nullptr;
    const uint16_t* w2_mn_f16 = nullptr;
    float w2_gscale = 1.0f;
};

namespace cpu_detail {

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#else
    std::this_thread::yield();
#endif
}

inline float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    // Round-to-nearest-even matching CUDA __float2bfloat16
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

inline float round_bf16(float f) {
    return bf16_to_f32(f32_to_bf16(f));
}

inline float fp16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

inline const float* e4m3_lut() {
    static const struct Table {
        float v[256];
        Table() {
            for (int b = 0; b < 256; ++b) {
                float s = (b & 0x80) ? -1.0f : 1.0f;
                int e = (b >> 3) & 0xF;
                int m = b & 0x7;
                float val = 0.0f;
                if (e == 0) {
                    val = (m / 8.0f) * std::ldexp(1.0f, -6);
                } else if (e == 15 && m == 7) {
                    val = 0.0f;
                } else {
                    val = (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7);
                }
                v[b] = s * val;
            }
        }
    } tbl;
    return tbl.v;
}

inline const float* e2m1_lut() {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut;
}

inline float ue8m0_to_f32(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f;
    if (e == 255) return NAN;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float safe_tanh(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    return std::tanh(x);
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

// Unpack 4 bytes of 2-bit packed codes (16 elements in [0..3]) directly into 16 int16 lanes.
inline __m256i unpack_16x2b_i16(uint32_t lo32, __m128i shuf4, __m256i mul_sh, __m256i mask3) {
    __m128i b16 = _mm_shuffle_epi8(_mm_cvtsi32_si128(static_cast<int>(lo32)), shuf4);
    __m256i v16 = _mm256_cvtepu8_epi16(b16);
    return _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(v16, mul_sh), 6), mask3);
}

// Unpack 2 bytes of 1-bit high flags (16 elements in {0, 4}) directly into 16 int16 lanes.
inline __m256i unpack_16x1b_bit4_i16(uint16_t hi16, __m256i bitmask16, __m256i four16) {
    __m256i v = _mm256_set1_epi16(static_cast<short>(hi16));
    __m256i hit = _mm256_cmpeq_epi16(_mm256_and_si256(v, bitmask16), bitmask16);
    return _mm256_and_si256(hit, four16);
}

// Exact FP32 sum_i q_i * x_i over one 64-element Q3_G64 / Q2_G64 group. Only used for the rare
// activation groups that quantize_act_g64_i16 flags (x_sc64[g] < 0) because INT16 cannot hold them
// without losing signal (e.g. one 2^24 outlier next to 63 ones).
inline float group_qdot_q3_f32(const uint8_t* lp, const uint8_t* hp, const float* xp) {
    float qx = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const uint32_t q = ((static_cast<uint32_t>(lp[i >> 2]) >> ((i & 3) * 2)) & 3u)
                         | (((static_cast<uint32_t>(hp[i >> 3]) >> (i & 7)) & 1u) << 2);
        qx = std::fma(static_cast<float>(q), xp[i], qx);
    }
    return qx;
}

inline float group_qdot_q2_f32(const uint8_t* lp, const float* xp) {
    float qx = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const uint32_t q = (static_cast<uint32_t>(lp[i >> 2]) >> ((i & 3) * 2)) & 3u;
        qx = std::fma(static_cast<float>(q), xp[i], qx);
    }
    return qx;
}

// Integer-inner-loop AVX2 VPMADDWD Q3_G64 2-row dot product (ZERO floats inside the 64-elem group!).
// Uses symmetric per-group-64 INT16 activations xq_i16 in [-32767..32767] with scale x_sc64[g],
// and exact FP32 x_grp_sum[g] for the min-offset term:
//   - Max partial = 7 * 32767 * 64 = 14.68M << 2^31 (100% overflow-free in int32)
//   - 15-bit integer fidelity (~1.5e-5 max err vs FP32, >200x tighter than INT8, zero quality loss)
//   - Deferred horizontal sum (1x hsum256_ps per row) + cache-line-stride prefetch for dual-channel RAM.
//   - Groups flagged by quantize_act_g64_i16 (x_sc64[g] < 0) take the exact FP32 path on `x`
//     (1 predicted-not-taken branch per 64 weights on normal activations).
inline void dot_q3_rows2_i16(
    const uint8_t* lo0, const uint8_t* hi0, const uint16_t* sc0, const uint16_t* mn0,
    const uint8_t* lo1, const uint8_t* hi1, const uint16_t* sc1, const uint16_t* mn1,
    const float* x, const int16_t* xq, const float* x_sc64, const float* x_grp_sum, int K,
    float& out0, float& out1)
{
    const int n_grp = K >> 6;
    const __m128i shuf4 = _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m256i mul_sh = _mm256_setr_epi16(64,16,4,1, 64,16,4,1, 64,16,4,1, 64,16,4,1);
    const __m256i mask3 = _mm256_set1_epi16(3);
    const __m256i four16 = _mm256_set1_epi16(4);
    const __m256i bitmask16 = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, static_cast<short>(32768));

    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    float macc0 = 0.0f, macc1 = 0.0f;

    for (int g = 0; g < n_grp; ++g) {
        if ((g & 3) == 0 && g + 8 < n_grp) {
            _mm_prefetch(reinterpret_cast<const char*>(lo0 + (g + 8) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(lo1 + (g + 8) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(hi0 + (g + 8) * 8), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(hi1 + (g + 8) * 8), _MM_HINT_T0);
        }
        const float xsc = x_sc64[g];
        const float xsum = x_grp_sum[g];
        macc0 = std::fma(xsum, fp16_to_f32(mn0[g]), macc0);
        macc1 = std::fma(xsum, fp16_to_f32(mn1[g]), macc1);
        if (__builtin_expect(xsc < 0.0f, 0)) {
            const float* xf = x + g * 64;
            macc0 = std::fma(group_qdot_q3_f32(lo0 + g * 16, hi0 + g * 8, xf), fp16_to_f32(sc0[g]), macc0);
            macc1 = std::fma(group_qdot_q3_f32(lo1 + g * 16, hi1 + g * 8, xf), fp16_to_f32(sc1[g]), macc1);
            continue;
        }
        const int16_t* xp = xq + g * 64;
        const uint8_t* lp0 = lo0 + g * 16;
        const uint8_t* lp1 = lo1 + g * 16;
        const uint8_t* hp0 = hi0 + g * 8;
        const uint8_t* hp1 = hi1 + g * 8;

        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        for (int q = 0; q < 4; ++q) {
            uint32_t l0 = 0, l1 = 0;
            uint16_t h0 = 0, h1 = 0;
            std::memcpy(&l0, lp0 + q * 4, 4);
            std::memcpy(&l1, lp1 + q * 4, 4);
            std::memcpy(&h0, hp0 + q * 2, 2);
            std::memcpy(&h1, hp1 + q * 2, 2);
            __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + q * 16));
            __m256i q0 = _mm256_or_si256(
                unpack_16x2b_i16(l0, shuf4, mul_sh, mask3),
                unpack_16x1b_bit4_i16(h0, bitmask16, four16));
            __m256i q1 = _mm256_or_si256(
                unpack_16x2b_i16(l1, shuf4, mul_sh, mask3),
                unpack_16x1b_bit4_i16(h1, bitmask16, four16));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(q0, vx));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(q1, vx));
        }

        vacc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(fp16_to_f32(sc0[g]) * xsc), vacc0);
        vacc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(fp16_to_f32(sc1[g]) * xsc), vacc1);
    }
    out0 = hsum256_ps(vacc0) + macc0;
    out1 = hsum256_ps(vacc1) + macc1;
}

// Integer-inner-loop AVX2 VPMADDWD Q2_G64 2-row dot product
inline void dot_q2_rows2_i16(
    const uint8_t* lo0, const uint16_t* sc0, const uint16_t* mn0,
    const uint8_t* lo1, const uint16_t* sc1, const uint16_t* mn1,
    const float* x, const int16_t* xq, const float* x_sc64, const float* x_grp_sum, int K,
    float& out0, float& out1)
{
    const int n_grp = K >> 6;
    const __m128i shuf4 = _mm_setr_epi8(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m256i mul_sh = _mm256_setr_epi16(64,16,4,1, 64,16,4,1, 64,16,4,1, 64,16,4,1);
    const __m256i mask3 = _mm256_set1_epi16(3);

    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    float macc0 = 0.0f, macc1 = 0.0f;

    for (int g = 0; g < n_grp; ++g) {
        if ((g & 3) == 0 && g + 8 < n_grp) {
            _mm_prefetch(reinterpret_cast<const char*>(lo0 + (g + 8) * 16), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(lo1 + (g + 8) * 16), _MM_HINT_T0);
        }
        const float xsc = x_sc64[g];
        const float xsum = x_grp_sum[g];
        macc0 = std::fma(xsum, fp16_to_f32(mn0[g]), macc0);
        macc1 = std::fma(xsum, fp16_to_f32(mn1[g]), macc1);
        if (__builtin_expect(xsc < 0.0f, 0)) {
            const float* xf = x + g * 64;
            macc0 = std::fma(group_qdot_q2_f32(lo0 + g * 16, xf), fp16_to_f32(sc0[g]), macc0);
            macc1 = std::fma(group_qdot_q2_f32(lo1 + g * 16, xf), fp16_to_f32(sc1[g]), macc1);
            continue;
        }
        const int16_t* xp = xq + g * 64;
        const uint8_t* lp0 = lo0 + g * 16;
        const uint8_t* lp1 = lo1 + g * 16;

        __m256i s0 = _mm256_setzero_si256();
        __m256i s1 = _mm256_setzero_si256();
        for (int q = 0; q < 4; ++q) {
            uint32_t l0 = 0, l1 = 0;
            std::memcpy(&l0, lp0 + q * 4, 4);
            std::memcpy(&l1, lp1 + q * 4, 4);
            __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + q * 16));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(unpack_16x2b_i16(l0, shuf4, mul_sh, mask3), vx));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(unpack_16x2b_i16(l1, shuf4, mul_sh, mask3), vx));
        }

        vacc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(fp16_to_f32(sc0[g]) * xsc), vacc0);
        vacc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(fp16_to_f32(sc1[g]) * xsc), vacc1);
    }
    out0 = hsum256_ps(vacc0) + macc0;
    out1 = hsum256_ps(vacc1) + macc1;
}
#endif

// Quantize FP32 activation [K] -> symmetric per-group-64 INT16 [-32767..32767] for VPMADDWD Q3/Q2.
//
// Outlier guard (zero quality loss): a per-group amax scale lets one extreme element wipe out the
// rest of its group (x = [2^24, 1, ..., 1] quantizes to [32767, 0, ..., 0]). The weights are unknown
// here and may put code 0 on the outlier, so the INT16 rounding error must stay small against the
// group *without* its outliers. A group keeps the INT16 fast path only if
//     sum_i |x_i - xq_i * sc|  <=  2^-10 * (L1 of the group minus its kOutlierTop largest |x_i|),
// i.e. below half the BF16 representation error of the non-outlier signal (robust to up to
// kOutlierTop extreme outliers per group). Otherwise, or for non-finite input, x_sc64[g] = -1 and the
// dot kernels compute that group exactly in FP32. Normal activations pass the cheap O(64) bound
// (top-k mass <= kOutlierTop * amax) with a ~30x margin; only failing groups run the exact top-k.
inline void quantize_act_g64_i16(const float* x, int K, int16_t* xq, float* x_sc64) {
    constexpr int kOutlierTop = 8;
    constexpr float kResidTol = 1.0f / 1024.0f;
    const int n_grp = K >> 6;
    for (int g = 0; g < n_grp; ++g) {
        const float* xp = x + g * 64;
        int16_t* qp = xq + g * 64;
        float amax = 0.0f;
        float l1 = 0.0f;
        bool finite = true;
        for (int i = 0; i < 64; ++i) {
            const float a = std::fabs(xp[i]);
            finite = finite && std::isfinite(a);
            l1 += a;
            if (a > amax) amax = a;
        }
        if (!finite) {
            std::memset(qp, 0, 64 * sizeof(int16_t));
            x_sc64[g] = -1.0f;
            continue;
        }
        const float sc = (amax > 1e-12f) ? (amax / 32767.0f) : 0.0f;
        const float inv = (amax > 1e-12f) ? (32767.0f / amax) : 0.0f;
        float resid = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const int q = std::clamp(static_cast<int>(std::lrintf(xp[i] * inv)), -32767, 32767);
            qp[i] = static_cast<int16_t>(q);
            resid += std::fabs(xp[i] - static_cast<float>(q) * sc);
        }
        bool use_fp32 = false;
        if (resid > 0.0f && resid > kResidTol * (l1 - kOutlierTop * amax)) {
            float ax[64];
            for (int i = 0; i < 64; ++i) ax[i] = std::fabs(xp[i]);
            std::nth_element(ax, ax + (64 - kOutlierTop), ax + 64);
            float tail = 0.0f;
            for (int i = 0; i < 64 - kOutlierTop; ++i) tail += ax[i];
            use_fp32 = resid > kResidTol * tail;
        }
        x_sc64[g] = use_fp32 ? -1.0f : sc;
    }
}

// Parse a Linux sysfs cpulist ("0-3,8,10-11") into sorted CPU ids. Malformed input -> empty.
inline std::vector<int> parse_cpulist(const std::string& s) {
    std::vector<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n')) ++i;
        if (i >= s.size()) break;
        char* endp = nullptr;
        long a = std::strtol(s.c_str() + i, &endp, 10);
        size_t j = static_cast<size_t>(endp - s.c_str());
        if (j == i || a < 0) return {};
        long b = a;
        if (j < s.size() && s[j] == '-') {
            const char* bstart = s.c_str() + j + 1;
            b = std::strtol(bstart, &endp, 10);
            if (endp == bstart || b < a) return {};
            j = static_cast<size_t>(endp - s.c_str());
        }
        if (b - a > 65536) return {};
        for (long c = a; c <= b; ++c) out.push_back(static_cast<int>(c));
        i = j;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// One allowed, online logical CPU as read from /sys/devices/system/cpu/cpuN.
struct CpuTopoEntry {
    int cpu_id = -1;
    int pkg = 0;          // topology/physical_package_id (0 when absent)
    int core = -1;        // topology/core_id, -1 when absent
    int max_khz = 0;      // cpufreq/cpuinfo_max_freq, 0 when absent
    int sibling_min = -1; // lowest CPU in topology/thread_siblings_list, -1 when absent
};

struct PCoreSelection {
    std::vector<int> cpus;  // logical CPUs on the selected P-cores (SMT siblings included), sorted
    int num_physical = 0;   // physical P-core count (worker thread count)
};

// Pure topology policy (unit-testable, no sysfs access):
//  (a) cpuinfo_max_freq present: P-cores = CPUs within 90% of the highest max frequency;
//  (b) otherwise, the Intel hybrid P-core list (/sys/devices/cpu_core/cpus) when present;
//  (c) otherwise every allowed CPU (no way to tell E-cores apart).
// Physical cores are counted by thread_siblings_list, else (package_id, core_id). With no SMT
// metadata at all the count is capped to max(1, n / 2) so SMT threads are never mistaken for cores.
inline PCoreSelection select_physical_p_cores_from_topology(
    const std::vector<CpuTopoEntry>& all, const std::vector<int>& hybrid_p_cpus)
{
    PCoreSelection out;
    if (all.empty()) return out;
    int global_max = 0;
    for (const auto& e : all) global_max = std::max(global_max, e.max_khz);

    std::vector<const CpuTopoEntry*> sel;
    if (global_max > 0) {
        for (const auto& e : all) {
            if (e.max_khz <= 0 || e.max_khz >= (global_max * 9) / 10) sel.push_back(&e);
        }
    } else if (!hybrid_p_cpus.empty()) {
        for (const auto& e : all) {
            if (std::binary_search(hybrid_p_cpus.begin(), hybrid_p_cpus.end(), e.cpu_id)) sel.push_back(&e);
        }
    }
    if (sel.empty()) {
        for (const auto& e : all) sel.push_back(&e);
    }

    bool have_siblings = true;
    bool have_core_id = true;
    for (const auto* e : sel) {
        out.cpus.push_back(e->cpu_id);
        have_siblings = have_siblings && e->sibling_min >= 0;
        have_core_id = have_core_id && e->core >= 0;
    }
    std::sort(out.cpus.begin(), out.cpus.end());
    out.cpus.erase(std::unique(out.cpus.begin(), out.cpus.end()), out.cpus.end());

    if (have_siblings || have_core_id) {
        std::vector<std::pair<int, int>> phys;
        phys.reserve(sel.size());
        for (const auto* e : sel) {
            phys.emplace_back(e->pkg, have_siblings ? e->sibling_min : e->core);
        }
        std::sort(phys.begin(), phys.end());
        phys.erase(std::unique(phys.begin(), phys.end()), phys.end());
        out.num_physical = static_cast<int>(phys.size());
    } else {
        out.num_physical = std::max(1, static_cast<int>(out.cpus.size()) / 2);
    }
    return out;
}

// Detect P-core topology permitted by the process cpuset (sched_getaffinity) on Linux:
// - returns physical P-core count (optimal thread count for dual-channel RAM without SMT thrashing)
// - fills `p_core_cpus` with ALL logical CPUs belonging to those P-cores (including SMT siblings,
//   excluding lower-clock E-cores) so concurrent main-thread DMA/packing never starves a worker!
inline int detect_p_core_topology(std::vector<int>& p_core_cpus) {
    p_core_cpus.clear();
    int num_phys_p_cores = 0;
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    bool have_allowed = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    auto read_int = [](const std::string& p, int def) -> int {
        std::ifstream f(p);
        int v = def;
        if (f >> v) return v;
        return def;
    };
    auto read_str = [](const std::string& p) -> std::string {
        std::ifstream f(p);
        std::string v;
        std::getline(f, v);
        return v;
    };
    std::vector<CpuTopoEntry> all;
    DIR* dir = opendir("/sys/devices/system/cpu");
    if (dir) {
        while (dirent* ent = readdir(dir)) {
            if (std::strncmp(ent->d_name, "cpu", 3) != 0) continue;
            char* endp = nullptr;
            long cid = std::strtol(ent->d_name + 3, &endp, 10);
            if (!endp || *endp != '\0' || cid < 0 || cid >= CPU_SETSIZE) continue;
            if (have_allowed && !CPU_ISSET(static_cast<int>(cid), &allowed)) continue;
            std::string base = std::string("/sys/devices/system/cpu/") + ent->d_name;
            if (read_int(base + "/online", 1) == 0) continue;
            CpuTopoEntry e;
            e.cpu_id = static_cast<int>(cid);
            e.pkg = read_int(base + "/topology/physical_package_id", 0);
            e.core = read_int(base + "/topology/core_id", -1);
            e.max_khz = read_int(base + "/cpufreq/cpuinfo_max_freq", 0);
            const std::vector<int> sib = parse_cpulist(read_str(base + "/topology/thread_siblings_list"));
            e.sibling_min = sib.empty() ? -1 : sib.front();
            all.push_back(e);
        }
        closedir(dir);
    }
    const PCoreSelection selp = select_physical_p_cores_from_topology(
        all, parse_cpulist(read_str("/sys/devices/cpu_core/cpus")));
    p_core_cpus = selp.cpus;
    num_phys_p_cores = selp.num_physical;
#endif
    return num_phys_p_cores;
}

inline std::vector<int> detect_physical_p_cores() {
    std::vector<int> cpus;
    detect_p_core_topology(cpus);
    return cpus;
}

// Bind thread to the full physical P-core set (avoids E-core stragglers while letting the OS
// scheduler route around temporary contention from main-thread DMA or background tasks).
inline void pin_thread_to_cpus(const std::vector<int>& cpus) {
#if defined(__linux__)
    if (cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    bool any = false;
    for (int cid : cpus) {
        if (cid >= 0 && cid < CPU_SETSIZE) {
            CPU_SET(cid, &set);
            any = true;
        }
    }
    if (any) {
#if defined(__ANDROID__)
        (void)sched_setaffinity(0, sizeof(cpu_set_t), &set);
#else
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set);
#endif
    }
#else
    (void)cpus;
#endif
}

// 2-row fused Q3_G64 dot product (shares x loads from L1 & defers hsum to 1x per row!).
inline void dot_q3_rows2(
    const uint8_t* lo0, const uint8_t* hi0, const uint16_t* sc0, const uint16_t* mn0,
    const uint8_t* lo1, const uint8_t* hi1, const uint16_t* sc1, const uint16_t* mn1,
    const float* x, const float* x_grp_sum, int K,
    float& out0, float& out1)
{
    const int n_grp = K >> 6;
#if defined(__AVX2__)
    const __m256i v_mask3 = _mm256_set1_epi32(3);
    const __m256i v_shift_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i v_bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i v_four = _mm256_set1_epi32(4);
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    float macc0 = 0.0f, macc1 = 0.0f;

    for (int g = 0; g < n_grp; ++g) {
        const __m256 vsc0 = _mm256_set1_ps(fp16_to_f32(sc0[g]));
        const __m256 vsc1 = _mm256_set1_ps(fp16_to_f32(sc1[g]));
        macc0 = std::fma(x_grp_sum[g], fp16_to_f32(mn0[g]), macc0);
        macc1 = std::fma(x_grp_sum[g], fp16_to_f32(mn1[g]), macc1);

        const uint8_t* lp0 = lo0 + g * 16;
        const uint8_t* hp0 = hi0 + g * 8;
        const uint8_t* lp1 = lo1 + g * 16;
        const uint8_t* hp1 = hi1 + g * 8;
        const float* xp = x + g * 64;

        __m256 vs0 = _mm256_setzero_ps();
        __m256 vs1 = _mm256_setzero_ps();
        for (int s = 0; s < 8; ++s) {
            __m256 fx = _mm256_loadu_ps(xp + s * 8);

            uint16_t l0 = static_cast<uint16_t>(lp0[2 * s]) | (static_cast<uint16_t>(lp0[2 * s + 1]) << 8);
            __m256i vlo0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)l0), v_shift_lo), v_mask3);
            __m256i vhi0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)hp0[s]), v_bit_mask), v_bit_mask);
            __m256 fq0 = _mm256_cvtepi32_ps(_mm256_or_si256(vlo0, _mm256_and_si256(vhi0, v_four)));
            vs0 = _mm256_fmadd_ps(fq0, fx, vs0);

            uint16_t l1 = static_cast<uint16_t>(lp1[2 * s]) | (static_cast<uint16_t>(lp1[2 * s + 1]) << 8);
            __m256i vlo1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)l1), v_shift_lo), v_mask3);
            __m256i vhi1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)hp1[s]), v_bit_mask), v_bit_mask);
            __m256 fq1 = _mm256_cvtepi32_ps(_mm256_or_si256(vlo1, _mm256_and_si256(vhi1, v_four)));
            vs1 = _mm256_fmadd_ps(fq1, fx, vs1);
        }
        vacc0 = _mm256_fmadd_ps(vs0, vsc0, vacc0);
        vacc1 = _mm256_fmadd_ps(vs1, vsc1, vacc1);
    }
    out0 = hsum256_ps(vacc0) + macc0;
    out1 = hsum256_ps(vacc1) + macc1;
#else
    auto one = [&](const uint8_t* lo_row, const uint8_t* hi_row, const uint16_t* sc_row, const uint16_t* mn_row) {
        float acc = 0.0f;
        for (int g = 0; g < n_grp; ++g) {
            const float sc = fp16_to_f32(sc_row[g]);
            const float mn = fp16_to_f32(mn_row[g]);
            const uint8_t* lp = lo_row + g * 16;
            const uint8_t* hp = hi_row + g * 8;
            const float* xp = x + g * 64;
            float qx = 0.0f;
            for (int s = 0; s < 8; ++s) {
                uint32_t b0 = lp[2 * s], b1 = lp[2 * s + 1], hb = hp[s];
                const float* xs = xp + s * 8;
                qx += static_cast<float>((b0 & 3u) | ((hb & 1u) << 2)) * xs[0]
                    + static_cast<float>(((b0 >> 2) & 3u) | ((hb & 2u) << 1)) * xs[1]
                    + static_cast<float>(((b0 >> 4) & 3u) | (hb & 4u)) * xs[2]
                    + static_cast<float>(((b0 >> 6) & 3u) | ((hb & 8u) >> 1)) * xs[3]
                    + static_cast<float>((b1 & 3u) | ((hb & 16u) >> 2)) * xs[4]
                    + static_cast<float>(((b1 >> 2) & 3u) | ((hb & 32u) >> 3)) * xs[5]
                    + static_cast<float>(((b1 >> 4) & 3u) | ((hb & 64u) >> 4)) * xs[6]
                    + static_cast<float>(((b1 >> 6) & 3u) | ((hb & 128u) >> 5)) * xs[7];
            }
            acc = std::fma(qx, sc, std::fma(x_grp_sum[g], mn, acc));
        }
        return acc;
    };
    out0 = one(lo0, hi0, sc0, mn0);
    out1 = one(lo1, hi1, sc1, mn1);
#endif
}

inline float dot_q3_row(
    const uint8_t* lo_row, const uint8_t* hi_row,
    const uint16_t* sc_row, const uint16_t* mn_row,
    const float* x, const float* x_grp_sum, int K)
{
    float o0 = 0.0f, o1 = 0.0f;
    dot_q3_rows2(lo_row, hi_row, sc_row, mn_row, lo_row, hi_row, sc_row, mn_row, x, x_grp_sum, K, o0, o1);
    return o0;
}

inline void dot_q2_rows2(
    const uint8_t* lo0, const uint16_t* sc0, const uint16_t* mn0,
    const uint8_t* lo1, const uint16_t* sc1, const uint16_t* mn1,
    const float* x, const float* x_grp_sum, int K,
    float& out0, float& out1)
{
    const int n_grp = K >> 6;
#if defined(__AVX2__)
    const __m256i v_mask3 = _mm256_set1_epi32(3);
    const __m256i v_shift_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    float macc0 = 0.0f, macc1 = 0.0f;
    for (int g = 0; g < n_grp; ++g) {
        const __m256 vsc0 = _mm256_set1_ps(fp16_to_f32(sc0[g]));
        const __m256 vsc1 = _mm256_set1_ps(fp16_to_f32(sc1[g]));
        macc0 = std::fma(x_grp_sum[g], fp16_to_f32(mn0[g]), macc0);
        macc1 = std::fma(x_grp_sum[g], fp16_to_f32(mn1[g]), macc1);
        const uint8_t* lp0 = lo0 + g * 16;
        const uint8_t* lp1 = lo1 + g * 16;
        const float* xp = x + g * 64;
        __m256 vs0 = _mm256_setzero_ps();
        __m256 vs1 = _mm256_setzero_ps();
        for (int s = 0; s < 8; ++s) {
            __m256 fx = _mm256_loadu_ps(xp + s * 8);
            uint16_t l0 = static_cast<uint16_t>(lp0[2 * s]) | (static_cast<uint16_t>(lp0[2 * s + 1]) << 8);
            __m256 fq0 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)l0), v_shift_lo), v_mask3));
            vs0 = _mm256_fmadd_ps(fq0, fx, vs0);

            uint16_t l1 = static_cast<uint16_t>(lp1[2 * s]) | (static_cast<uint16_t>(lp1[2 * s + 1]) << 8);
            __m256 fq1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)l1), v_shift_lo), v_mask3));
            vs1 = _mm256_fmadd_ps(fq1, fx, vs1);
        }
        vacc0 = _mm256_fmadd_ps(vs0, vsc0, vacc0);
        vacc1 = _mm256_fmadd_ps(vs1, vsc1, vacc1);
    }
    out0 = hsum256_ps(vacc0) + macc0;
    out1 = hsum256_ps(vacc1) + macc1;
#else
    auto one = [&](const uint8_t* lo_row, const uint16_t* sc_row, const uint16_t* mn_row) {
        float acc = 0.0f;
        for (int g = 0; g < n_grp; ++g) {
            const float sc = fp16_to_f32(sc_row[g]);
            const float mn = fp16_to_f32(mn_row[g]);
            const uint8_t* lp = lo_row + g * 16;
            const float* xp = x + g * 64;
            float qx = 0.0f;
            for (int b = 0; b < 16; ++b) {
                uint32_t v = lp[b];
                const float* xb = xp + b * 4;
                qx += static_cast<float>(v & 3u) * xb[0]
                    + static_cast<float>((v >> 2) & 3u) * xb[1]
                    + static_cast<float>((v >> 4) & 3u) * xb[2]
                    + static_cast<float>((v >> 6) & 3u) * xb[3];
            }
            acc = std::fma(qx, sc, std::fma(x_grp_sum[g], mn, acc));
        }
        return acc;
    };
    out0 = one(lo0, sc0, mn0);
    out1 = one(lo1, sc1, mn1);
#endif
}

inline float dot_q2_row(
    const uint8_t* lo_row, const uint16_t* sc_row, const uint16_t* mn_row,
    const float* x, const float* x_grp_sum, int K)
{
    float o0 = 0.0f, o1 = 0.0f;
    dot_q2_rows2(lo_row, sc_row, mn_row, lo_row, sc_row, mn_row, x, x_grp_sum, K, o0, o1);
    return o0;
}

// Vectorized 2-row NVFP4 (E2M1x2 + E4M3 blk16 scale) using AVX2 PSHUFB 16-entry LUT (2x integers -> 0.5x scale)!
inline void dot_nvfp4_rows2(
    const uint8_t* w0, const uint8_t* sc0,
    const uint8_t* w1, const uint8_t* sc1,
    float gscale, const float* x, int K,
    float& out0, float& out1)
{
    const float* e4 = e4m3_lut();
    const int n_blk = K >> 4;
#if defined(__AVX2__)
    // Exact 2x integer representation of E2M1 nibbles (0..15): {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
    const __m128i lut_e2m1_x2 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();

    auto decode16_to_2x8 = [&](const uint8_t* wp, __m256& f_lo, __m256& f_hi) {
        uint64_t raw;
        std::memcpy(&raw, wp, 8);
        __m128i bytes = _mm_cvtsi64_si128((long long)raw);
        __m128i lo_nib = _mm_and_si128(bytes, mask_0f);
        __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_0f);
        __m128i nibs16 = _mm_unpacklo_epi8(lo_nib, hi_nib); // 16 nibbles in lane order [0..15]
        __m128i val16_i8 = _mm_shuffle_epi8(lut_e2m1_x2, nibs16);
        f_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(val16_i8));
        f_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(val16_i8, 8)));
    };

    for (int blk = 0; blk < n_blk; ++blk) {
        if ((blk & 7) == 0 && blk + 16 < n_blk) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + (blk + 16) * 8), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + (blk + 16) * 8), _MM_HINT_T0);
        }
        const float* xp = x + blk * 16;
        __m256 x_lo = _mm256_loadu_ps(xp);
        __m256 x_hi = _mm256_loadu_ps(xp + 8);

        __m256 w0_lo, w0_hi, w1_lo, w1_hi;
        decode16_to_2x8(w0 + blk * 8, w0_lo, w0_hi);
        decode16_to_2x8(w1 + blk * 8, w1_lo, w1_hi);

        __m256 p0 = _mm256_fmadd_ps(w0_hi, x_hi, _mm256_mul_ps(w0_lo, x_lo));
        __m256 p1 = _mm256_fmadd_ps(w1_hi, x_hi, _mm256_mul_ps(w1_lo, x_lo));

        vacc0 = _mm256_fmadd_ps(p0, _mm256_set1_ps(e4[sc0[blk]]), vacc0);
        vacc1 = _mm256_fmadd_ps(p1, _mm256_set1_ps(e4[sc1[blk]]), vacc1);
    }
    const float half_gs = 0.5f * gscale;
    out0 = hsum256_ps(vacc0) * half_gs;
    out1 = hsum256_ps(vacc1) * half_gs;
#else
    const float* e2 = e2m1_lut();
    auto one = [&](const uint8_t* w_row, const uint8_t* sc_row) {
        float acc = 0.0f;
        for (int blk = 0; blk < n_blk; ++blk) {
            const float sc = e4[sc_row[blk]];
            const uint8_t* wp = w_row + blk * 8;
            const float* xp = x + blk * 16;
            float loc = 0.0f;
            for (int b = 0; b < 8; ++b) {
                uint8_t byte = wp[b];
                loc += e2[byte & 0xFu] * xp[2 * b] + e2[(byte >> 4) & 0xFu] * xp[2 * b + 1];
            }
            acc = std::fma(loc, sc, acc);
        }
        return acc * gscale;
    };
    out0 = one(w0, sc0);
    out1 = one(w1, sc1);
#endif
}

inline float dot_nvfp4_row(const uint8_t* w_row, const uint8_t* sc_row, float gscale, const float* x, int K) {
    float o0 = 0.0f, o1 = 0.0f;
    dot_nvfp4_rows2(w_row, sc_row, w_row, sc_row, gscale, x, K, o0, o1);
    return o0;
}

inline void dot_mxfp8_rows2(
    const uint8_t* w0, const uint8_t* sc0,
    const uint8_t* w1, const uint8_t* sc1,
    const float* x, int K,
    float& out0, float& out1)
{
    const float* e4 = e4m3_lut();
    const int n_blk = K >> 5;
#if defined(__AVX2__)
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    for (int blk = 0; blk < n_blk; ++blk) {
        const float* xp = x + blk * 32;
        const uint8_t* wp0 = w0 + blk * 32;
        const uint8_t* wp1 = w1 + blk * 32;
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        for (int s = 0; s < 4; ++s) {
            const int o = s * 8;
            __m256 fx = _mm256_loadu_ps(xp + o);
            __m256 fw0 = _mm256_setr_ps(
                e4[wp0[o+0]], e4[wp0[o+1]], e4[wp0[o+2]], e4[wp0[o+3]],
                e4[wp0[o+4]], e4[wp0[o+5]], e4[wp0[o+6]], e4[wp0[o+7]]);
            __m256 fw1 = _mm256_setr_ps(
                e4[wp1[o+0]], e4[wp1[o+1]], e4[wp1[o+2]], e4[wp1[o+3]],
                e4[wp1[o+4]], e4[wp1[o+5]], e4[wp1[o+6]], e4[wp1[o+7]]);
            s0 = _mm256_fmadd_ps(fw0, fx, s0);
            s1 = _mm256_fmadd_ps(fw1, fx, s1);
        }
        vacc0 = _mm256_fmadd_ps(s0, _mm256_set1_ps(ue8m0_to_f32(sc0[blk])), vacc0);
        vacc1 = _mm256_fmadd_ps(s1, _mm256_set1_ps(ue8m0_to_f32(sc1[blk])), vacc1);
    }
    out0 = hsum256_ps(vacc0);
    out1 = hsum256_ps(vacc1);
#else
    auto one = [&](const uint8_t* w_row, const uint8_t* sc_row) {
        float acc = 0.0f;
        for (int blk = 0; blk < n_blk; ++blk) {
            const float sc = ue8m0_to_f32(sc_row[blk]);
            const uint8_t* wp = w_row + blk * 32;
            const float* xp = x + blk * 32;
            float loc = 0.0f;
            for (int k = 0; k < 32; ++k) loc += e4[wp[k]] * xp[k];
            acc = std::fma(loc, sc, acc);
        }
        return acc;
    };
    out0 = one(w0, sc0);
    out1 = one(w1, sc1);
#endif
}

inline float dot_mxfp8_row(const uint8_t* w_row, const uint8_t* sc_row, const float* x, int K) {
    float o0 = 0.0f, o1 = 0.0f;
    dot_mxfp8_rows2(w_row, sc_row, w_row, sc_row, x, K, o0, o1);
    return o0;
}

} // namespace cpu_detail

// Ultra-low-latency spin-then-sleep persistent thread pool for CPU-offloaded MoE experts.
// Uses atomic spin-wait for ~150 us between consecutive layers (<2 us barrier latency), then
// sleeps on a condition variable when idle so background CPU usage stays ~0%.
class CpuMoeExecutor {
    struct WorkItem {
        const ExpertWeightView* w = nullptr;
        const float* x_f32 = nullptr;
        const float* x_gsum = nullptr;
        const int16_t* x_q16 = nullptr;
        const float* x_sc = nullptr;
        float* act = nullptr;
        const float* a_gsum = nullptr;
        const int16_t* a_q16 = nullptr;
        const float* a_sc = nullptr;
        const int32_t* tok_idx = nullptr;
        const float* gammas = nullptr;
        float* out_fp32 = nullptr;
        int M = 0;
        int D = 0;
        int inter = 0;
        float gate_cap = 4.0f;
        float up_cap = 25.0f;
        int phase = 0; // 0 = w13, 1 = w2
    };

    std::vector<std::thread> workers_;
    std::vector<int> pinned_cpus_;
    std::mutex sleep_mu_;
    std::condition_variable sleep_cv_;
    alignas(64) std::atomic<uint64_t> generation_{0};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<int> sleeping_count_{0};
    WorkItem cur_{};
    int num_threads_ = 1;

    // Async batch coordinator thread so main thread can pack & DMA PCIe stream_misses
    // concurrently while the CPU worker pool computes cpu_misses in parallel!
    struct AsyncBatch {
        std::vector<ExpertWeightView> views;
        std::vector<const int32_t*> tok_ptrs;
        std::vector<const float*> gam_ptrs;
        std::vector<int> ms;
        const uint16_t* x_bf16 = nullptr;
        float* out_fp32 = nullptr;
        int T = 0;
        int D = 0;
        int inter = 0;
        float gate_cap = 4.0f;
        float up_cap = 25.0f;
    };
    AsyncBatch async_batch_{};
    std::thread bg_coord_;
    std::mutex bg_mu_;
    std::condition_variable bg_cv_;
    alignas(64) std::atomic<uint64_t> bg_gen_{0};
    alignas(64) std::atomic<bool> bg_busy_{false};
    alignas(64) std::atomic<bool> bg_sleeping_{false};

    // Reusable scratch buffers (zero per-expert heap allocation!)
    std::vector<float> x_f32_buf_;
    std::vector<float> x_gsum_buf_;
    std::vector<int16_t> x_q16_buf_;
    std::vector<float> x_sc_buf_;
    std::vector<float> act_buf_;
    std::vector<float> a_gsum_buf_;
    std::vector<int16_t> a_q16_buf_;
    std::vector<float> a_sc_buf_;

    static void exec_phase_range(const WorkItem& it, int tid, int nthreads) {
        const ExpertWeightView& w = *it.w;
        const int M = it.M;
        const int D = it.D;
        const int inter = it.inter;
        const int g_D = D >> 6;
        const int g_I = inter >> 6;

        if (it.phase == 0) {
            int chunk = (inter + nthreads - 1) / nthreads;
            int j0 = tid * chunk;
            int j1 = std::min(inter, j0 + chunk);
            if (j0 >= j1) return;

            const int64_t lo_D = D >> 2;
            const int64_t hi_D = D >> 3;
            const int64_t half_D = D >> 1;
            const int64_t sb16_D = D >> 4;
            const int64_t sb32_D = D >> 5;

            for (int j = j0; j < j1; ++j) {
                const int64_t rg = 2 * j;
                const int64_t ru = rg + 1;
                for (int m = 0; m < M; ++m) {
                    const float* xm = it.x_f32 + (size_t)m * D;
                    const float* gsm = it.x_gsum + (size_t)m * g_D;
                    float ag = 0.0f, au = 0.0f;
                    switch (w.kind) {
                        case MoeQuantKind::Q3_G64:
#if defined(__AVX2__)
                            if (it.x_q16 && (D & 63) == 0) {
                                cpu_detail::dot_q3_rows2_i16(
                                    w.w13_a + rg * lo_D, w.w13_b + rg * hi_D, w.w13_sc_f16 + rg * g_D, w.w13_mn_f16 + rg * g_D,
                                    w.w13_a + ru * lo_D, w.w13_b + ru * hi_D, w.w13_sc_f16 + ru * g_D, w.w13_mn_f16 + ru * g_D,
                                    xm, it.x_q16 + (size_t)m * D, it.x_sc + (size_t)m * g_D, gsm, D, ag, au);
                                break;
                            }
#endif
                            cpu_detail::dot_q3_rows2(
                                w.w13_a + rg * lo_D, w.w13_b + rg * hi_D, w.w13_sc_f16 + rg * g_D, w.w13_mn_f16 + rg * g_D,
                                w.w13_a + ru * lo_D, w.w13_b + ru * hi_D, w.w13_sc_f16 + ru * g_D, w.w13_mn_f16 + ru * g_D,
                                xm, gsm, D, ag, au);
                            break;
                        case MoeQuantKind::Q2_G64:
#if defined(__AVX2__)
                            if (it.x_q16 && (D & 63) == 0) {
                                cpu_detail::dot_q2_rows2_i16(
                                    w.w13_a + rg * lo_D, w.w13_sc_f16 + rg * g_D, w.w13_mn_f16 + rg * g_D,
                                    w.w13_a + ru * lo_D, w.w13_sc_f16 + ru * g_D, w.w13_mn_f16 + ru * g_D,
                                    xm, it.x_q16 + (size_t)m * D, it.x_sc + (size_t)m * g_D, gsm, D, ag, au);
                                break;
                            }
#endif
                            cpu_detail::dot_q2_rows2(
                                w.w13_a + rg * lo_D, w.w13_sc_f16 + rg * g_D, w.w13_mn_f16 + rg * g_D,
                                w.w13_a + ru * lo_D, w.w13_sc_f16 + ru * g_D, w.w13_mn_f16 + ru * g_D,
                                xm, gsm, D, ag, au);
                            break;
                        case MoeQuantKind::NVFP4:
                            cpu_detail::dot_nvfp4_rows2(
                                w.w13_a + rg * half_D, w.w13_b + rg * sb16_D,
                                w.w13_a + ru * half_D, w.w13_b + ru * sb16_D,
                                w.w13_gscale, xm, D, ag, au);
                            break;
                        case MoeQuantKind::MXFP8:
                            cpu_detail::dot_mxfp8_rows2(
                                w.w13_a + rg * D, w.w13_b + rg * sb32_D,
                                w.w13_a + ru * D, w.w13_b + ru * sb32_D,
                                xm, D, ag, au);
                            break;
                    }
                    float sig = 1.0f / (1.0f + std::exp(-ag));
                    float gc = cpu_detail::safe_tanh(ag / it.gate_cap) * it.gate_cap;
                    float uc = cpu_detail::safe_tanh(au / it.up_cap) * it.up_cap;
                    it.act[(size_t)m * inter + j] = cpu_detail::round_bf16((gc * sig * uc) * it.gammas[m]);
                }
            }
        } else {
            int chunk = ((D + nthreads - 1) / nthreads);
            // Align chunk to even rows so 2-row fused microkernel covers almost every row
            if (chunk > 1 && (chunk & 1)) ++chunk;
            int d0 = tid * chunk;
            int d1 = std::min(D, d0 + chunk);
            if (d0 >= d1) return;

            const int64_t lo_I = inter >> 2;
            const int64_t hi_I = inter >> 3;
            const int64_t half_I = inter >> 1;
            const int64_t sb16_I = inter >> 4;
            const int64_t sb32_I = inter >> 5;

            int d = d0;
            for (; d + 1 < d1; d += 2) {
                const int64_t r0 = d;
                const int64_t r1 = d + 1;
                for (int m = 0; m < M; ++m) {
                    const float* am = it.act + (size_t)m * inter;
                    const float* gsm = it.a_gsum + (size_t)m * g_I;
                    float v0 = 0.0f, v1 = 0.0f;
                    switch (w.kind) {
                        case MoeQuantKind::Q3_G64:
#if defined(__AVX2__)
                            if (it.a_q16 && (inter & 63) == 0) {
                                cpu_detail::dot_q3_rows2_i16(
                                    w.w2_a + r0 * lo_I, w.w2_b + r0 * hi_I, w.w2_sc_f16 + r0 * g_I, w.w2_mn_f16 + r0 * g_I,
                                    w.w2_a + r1 * lo_I, w.w2_b + r1 * hi_I, w.w2_sc_f16 + r1 * g_I, w.w2_mn_f16 + r1 * g_I,
                                    am, it.a_q16 + (size_t)m * inter, it.a_sc + (size_t)m * g_I, gsm, inter, v0, v1);
                                break;
                            }
#endif
                            cpu_detail::dot_q3_rows2(
                                w.w2_a + r0 * lo_I, w.w2_b + r0 * hi_I, w.w2_sc_f16 + r0 * g_I, w.w2_mn_f16 + r0 * g_I,
                                w.w2_a + r1 * lo_I, w.w2_b + r1 * hi_I, w.w2_sc_f16 + r1 * g_I, w.w2_mn_f16 + r1 * g_I,
                                am, gsm, inter, v0, v1);
                            break;
                        case MoeQuantKind::Q2_G64:
#if defined(__AVX2__)
                            if (it.a_q16 && (inter & 63) == 0) {
                                cpu_detail::dot_q2_rows2_i16(
                                    w.w2_a + r0 * lo_I, w.w2_sc_f16 + r0 * g_I, w.w2_mn_f16 + r0 * g_I,
                                    w.w2_a + r1 * lo_I, w.w2_sc_f16 + r1 * g_I, w.w2_mn_f16 + r1 * g_I,
                                    am, it.a_q16 + (size_t)m * inter, it.a_sc + (size_t)m * g_I, gsm, inter, v0, v1);
                                break;
                            }
#endif
                            cpu_detail::dot_q2_rows2(
                                w.w2_a + r0 * lo_I, w.w2_sc_f16 + r0 * g_I, w.w2_mn_f16 + r0 * g_I,
                                w.w2_a + r1 * lo_I, w.w2_sc_f16 + r1 * g_I, w.w2_mn_f16 + r1 * g_I,
                                am, gsm, inter, v0, v1);
                            break;
                        case MoeQuantKind::NVFP4:
                            cpu_detail::dot_nvfp4_rows2(
                                w.w2_a + r0 * half_I, w.w2_b + r0 * sb16_I,
                                w.w2_a + r1 * half_I, w.w2_b + r1 * sb16_I,
                                w.w2_gscale, am, inter, v0, v1);
                            break;
                        case MoeQuantKind::MXFP8:
                            cpu_detail::dot_mxfp8_rows2(
                                w.w2_a + r0 * inter, w.w2_b + r0 * sb32_I,
                                w.w2_a + r1 * inter, w.w2_b + r1 * sb32_I,
                                am, inter, v0, v1);
                            break;
                    }
                    const size_t base = (size_t)it.tok_idx[m] * D;
                    it.out_fp32[base + r0] += v0;
                    it.out_fp32[base + r1] += v1;
                }
            }
            for (; d < d1; ++d) {
                for (int m = 0; m < M; ++m) {
                    const float* am = it.act + (size_t)m * inter;
                    const float* gsm = it.a_gsum + (size_t)m * g_I;
                    float val = 0.0f;
                    switch (w.kind) {
                        case MoeQuantKind::Q3_G64:
                            val = cpu_detail::dot_q3_row(w.w2_a + (int64_t)d * lo_I, w.w2_b + (int64_t)d * hi_I,
                                                         w.w2_sc_f16 + (int64_t)d * g_I, w.w2_mn_f16 + (int64_t)d * g_I, am, gsm, inter);
                            break;
                        case MoeQuantKind::Q2_G64:
                            val = cpu_detail::dot_q2_row(w.w2_a + (int64_t)d * lo_I,
                                                         w.w2_sc_f16 + (int64_t)d * g_I, w.w2_mn_f16 + (int64_t)d * g_I, am, gsm, inter);
                            break;
                        case MoeQuantKind::NVFP4:
                            val = cpu_detail::dot_nvfp4_row(w.w2_a + (int64_t)d * half_I, w.w2_b + (int64_t)d * sb16_I, w.w2_gscale, am, inter);
                            break;
                        case MoeQuantKind::MXFP8:
                            val = cpu_detail::dot_mxfp8_row(w.w2_a + (int64_t)d * inter, w.w2_b + (int64_t)d * sb32_I, am, inter);
                            break;
                    }
                    it.out_fp32[(size_t)it.tok_idx[m] * D + d] += val;
                }
            }
        }
    }

    void worker_loop(int tid) {
        if (!pinned_cpus_.empty()) {
            cpu_detail::pin_thread_to_cpus(pinned_cpus_);
        }
        uint64_t my_gen = 0;
        while (true) {
            // Brief spin-wait across consecutive layers (~200-400 us) before falling back to CV sleep
            int spins = 0;
            while (generation_.load(std::memory_order_acquire) == my_gen) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (++spins < 12000) {
                    cpu_detail::cpu_pause();
                } else {
                    sleeping_count_.fetch_add(1, std::memory_order_acq_rel);
                    std::unique_lock<std::mutex> lk(sleep_mu_);
                    sleep_cv_.wait(lk, [&] {
                        return stop_.load(std::memory_order_acquire) ||
                               generation_.load(std::memory_order_acquire) != my_gen;
                    });
                    sleeping_count_.fetch_sub(1, std::memory_order_acq_rel);
                    spins = 0;
                    if (stop_.load(std::memory_order_acquire)) return;
                }
            }
            my_gen = generation_.load(std::memory_order_acquire);
            exec_phase_range(cur_, tid, num_threads_);
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }

    void dispatch_phase(int phase) {
        cur_.phase = phase;
        if (num_threads_ <= 1) {
            exec_phase_range(cur_, 0, 1);
            return;
        }
        remaining_.store(num_threads_ - 1, std::memory_order_release);
        generation_.fetch_add(1, std::memory_order_release);
        if (sleeping_count_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mu_);
            sleep_cv_.notify_all();
        }
        exec_phase_range(cur_, 0, num_threads_);
        while (remaining_.load(std::memory_order_acquire) != 0) {
            cpu_detail::cpu_pause();
        }
    }

    void bg_coord_loop() {
        if (!pinned_cpus_.empty()) {
            cpu_detail::pin_thread_to_cpus(pinned_cpus_);
        }
        uint64_t my_gen = 0;
        while (true) {
            int spins = 0;
            while (bg_gen_.load(std::memory_order_acquire) == my_gen) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (++spins < 12000) {
                    cpu_detail::cpu_pause();
                } else {
                    bg_sleeping_.store(true, std::memory_order_release);
                    std::unique_lock<std::mutex> lk(bg_mu_);
                    bg_cv_.wait(lk, [&] {
                        return stop_.load(std::memory_order_acquire) ||
                               bg_gen_.load(std::memory_order_acquire) != my_gen;
                    });
                    bg_sleeping_.store(false, std::memory_order_release);
                    spins = 0;
                    if (stop_.load(std::memory_order_acquire)) return;
                }
            }
            my_gen = bg_gen_.load(std::memory_order_acquire);
            std::memset(async_batch_.out_fp32, 0, (size_t)async_batch_.T * async_batch_.D * sizeof(float));
            for (size_t i = 0; i < async_batch_.views.size(); ++i) {
                run_single_expert(
                    async_batch_.views[i], async_batch_.x_bf16,
                    async_batch_.tok_ptrs[i], async_batch_.gam_ptrs[i],
                    async_batch_.out_fp32, async_batch_.ms[i],
                    async_batch_.D, async_batch_.inter,
                    async_batch_.gate_cap, async_batch_.up_cap);
            }
            bg_busy_.store(false, std::memory_order_release);
        }
    }

public:
    explicit CpuMoeExecutor(int threads = 0) {
        int phys_p = cpu_detail::detect_p_core_topology(pinned_cpus_);
        if (threads <= 0) {
            if (phys_p > 0) {
                threads = phys_p;
            } else {
                unsigned hw = std::thread::hardware_concurrency();
                threads = (hw >= 12) ? 6 : std::max<int>(1, (int)hw);
            }
        }
        num_threads_ = std::max(1, threads);
        if (num_threads_ > 1) {
            workers_.reserve(num_threads_ - 1);
            for (int t = 1; t < num_threads_; ++t) {
                workers_.emplace_back(&CpuMoeExecutor::worker_loop, this, t);
            }
        }
        bg_coord_ = std::thread(&CpuMoeExecutor::bg_coord_loop, this);
    }

    ~CpuMoeExecutor() {
        wait_batch_async();
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(sleep_mu_);
            sleep_cv_.notify_all();
        }
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            bg_cv_.notify_all();
        }
        if (bg_coord_.joinable()) bg_coord_.join();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void start_batch_async(
        std::vector<ExpertWeightView> views,
        std::vector<const int32_t*> tok_ptrs,
        std::vector<const float*> gam_ptrs,
        std::vector<int> ms,
        const uint16_t* x_bf16,
        float* out_fp32,
        int T, int D, int inter,
        float gate_cap, float up_cap)
    {
        wait_batch_async();
        async_batch_.views = std::move(views);
        async_batch_.tok_ptrs = std::move(tok_ptrs);
        async_batch_.gam_ptrs = std::move(gam_ptrs);
        async_batch_.ms = std::move(ms);
        async_batch_.x_bf16 = x_bf16;
        async_batch_.out_fp32 = out_fp32;
        async_batch_.T = T;
        async_batch_.D = D;
        async_batch_.inter = inter;
        async_batch_.gate_cap = gate_cap;
        async_batch_.up_cap = up_cap;
        bg_busy_.store(true, std::memory_order_release);
        bg_gen_.fetch_add(1, std::memory_order_release);
        if (bg_sleeping_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(bg_mu_);
            bg_cv_.notify_one();
        }
    }

    void wait_batch_async() {
        int spins = 0;
        while (bg_busy_.load(std::memory_order_acquire)) {
            if (++spins < 2000) {
                cpu_detail::cpu_pause();
            } else {
                std::this_thread::yield();
            }
        }
    }

    CpuMoeExecutor(const CpuMoeExecutor&) = delete;
    CpuMoeExecutor& operator=(const CpuMoeExecutor&) = delete;

    int num_threads() const { return num_threads_; }

    // Execute one expert for M tokens on CPU, accumulating into out_fp32[tok_idx[m] * D + d].
    // x_bf16 points to [T, D] BF16 activations (stored as uint16_t).
    void run_single_expert(
        const ExpertWeightView& w,
        const uint16_t* x_bf16,
        const int32_t* tok_idx,
        const float* gammas,
        float* out_fp32,
        int M, int D, int inter,
        float gate_cap, float up_cap)
    {
        if (M <= 0) return;
        const int g_D = D >> 6;
        const int g_I = inter >> 6;
        x_f32_buf_.resize((size_t)M * D);
        x_gsum_buf_.assign((size_t)M * g_D, 0.0f);
        for (int m = 0; m < M; ++m) {
            const uint16_t* xr = x_bf16 + (size_t)tok_idx[m] * D;
            float* xd = x_f32_buf_.data() + (size_t)m * D;
            float* gs = x_gsum_buf_.data() + (size_t)m * g_D;
            for (int d = 0; d < D; ++d) {
                float v = cpu_detail::bf16_to_f32(xr[d]);
                xd[d] = v;
                gs[d >> 6] += v;
            }
        }

        const bool use_i16_g64 = (w.kind == MoeQuantKind::Q3_G64 || w.kind == MoeQuantKind::Q2_G64) && ((D & 63) == 0);
        cur_.x_q16 = nullptr;
        cur_.x_sc = nullptr;
        if (use_i16_g64) {
            x_q16_buf_.resize((size_t)M * D);
            x_sc_buf_.resize((size_t)M * g_D);
            for (int m = 0; m < M; ++m) {
                cpu_detail::quantize_act_g64_i16(
                    x_f32_buf_.data() + (size_t)m * D, D,
                    x_q16_buf_.data() + (size_t)m * D,
                    x_sc_buf_.data() + (size_t)m * g_D);
            }
            cur_.x_q16 = x_q16_buf_.data();
            cur_.x_sc = x_sc_buf_.data();
        }

        act_buf_.resize((size_t)M * inter);
        cur_.w = &w;
        cur_.x_f32 = x_f32_buf_.data();
        cur_.x_gsum = x_gsum_buf_.data();
        cur_.act = act_buf_.data();
        cur_.a_gsum = nullptr;
        cur_.a_q16 = nullptr;
        cur_.a_sc = nullptr;
        cur_.tok_idx = tok_idx;
        cur_.gammas = gammas;
        cur_.out_fp32 = out_fp32;
        cur_.M = M;
        cur_.D = D;
        cur_.inter = inter;
        cur_.gate_cap = gate_cap;
        cur_.up_cap = up_cap;

        dispatch_phase(0);

        a_gsum_buf_.assign((size_t)M * g_I, 0.0f);
        for (int m = 0; m < M; ++m) {
            const float* am = act_buf_.data() + (size_t)m * inter;
            float* gs = a_gsum_buf_.data() + (size_t)m * g_I;
            for (int j = 0; j < inter; ++j) gs[j >> 6] += am[j];
        }
        cur_.a_gsum = a_gsum_buf_.data();
        if ((w.kind == MoeQuantKind::Q3_G64 || w.kind == MoeQuantKind::Q2_G64) && ((inter & 63) == 0)) {
            a_q16_buf_.resize((size_t)M * inter);
            a_sc_buf_.resize((size_t)M * g_I);
            for (int m = 0; m < M; ++m) {
                cpu_detail::quantize_act_g64_i16(
                    act_buf_.data() + (size_t)m * inter, inter,
                    a_q16_buf_.data() + (size_t)m * inter,
                    a_sc_buf_.data() + (size_t)m * g_I);
            }
            cur_.a_q16 = a_q16_buf_.data();
            cur_.a_sc = a_sc_buf_.data();
        }
        dispatch_phase(1);
    }
};

} // namespace ink
