#include "models/ergo/cuda/kernels.cuh"
#include <cuda_fp8.h>
#include <cmath>
#include <cfloat>

namespace ink {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    float out = (threadIdx.x < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0) out = warp_sum(out);
    __shared__ float total;
    if (threadIdx.x == 0) total = out;
    __syncthreads();
    return total;
}

__device__ __forceinline__ float q_code_f32(uint32_t q) {
    return __uint_as_float(0x4B000000u | q) - 8388608.0f;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ __forceinline__ float e2m1_nib(uint32_t n) {
    uint32_t sign = (n & 8u) << 28;
    uint32_t mag3 = n & 7u;
    uint32_t e = mag3 >> 1;
    uint32_t m = mag3 & 1u;
    uint32_t bits = (e == 0u) ? (m ? 0x3F000000u : 0u)
                              : (((e + 126u) << 23) | (m << 22));
    return __uint_as_float(sign | bits);
}
#endif

__device__ __forceinline__ float2 e2m1x2_f32(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h2;
    asm("{\n\t"
        ".reg .b8 b;\n\t"
        "cvt.u8.u32 b, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b;\n\t"
        "}"
        : "=r"(h2) : "r"(byte_val));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(e2m1_nib(byte_val & 0xFu), e2m1_nib((byte_val >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float ue8m0_f32(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f;
    if (e == 255) return NAN;
    return __uint_as_float(uint32_t(e) << 23);
}

__device__ __forceinline__ float e4m3_f32(uint8_t b) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(__half(h));
}

__global__ void embed_lookup_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ tokens,
    __nv_bfloat16* __restrict__ out,
    int T, int D)
{
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    int32_t tok = tokens[t];
    out[(int64_t)t * D + d] = embed[(int64_t)tok * D + d];
}

__global__ void rmsnorm_f32w_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D, float eps)
{
    int t = blockIdx.x;
    const __nv_bfloat16* xr = x + (int64_t)t * D;
    __nv_bfloat16* yr = out + (int64_t)t * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * inv * w[d];
        yr[d] = __float2bfloat16(v);
    }
}

__global__ void residual_scale_add_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ residual_scale,
    const __nv_bfloat16* __restrict__ sub_out,
    __nv_bfloat16* __restrict__ out,
    int T, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    float r = __bfloat162float(residual[idx]) * residual_scale[d] + __bfloat162float(sub_out[idx]);
    out[idx] = __float2bfloat16(r);
}

__global__ void qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int start_pos, int n_heads, int n_kv_heads, int head_dim,
    bool apply_rope, float rope_theta, float eps)
{
    int t = blockIdx.y;
    int h = blockIdx.x;
    int qkv_stride = (n_heads + 2 * n_kv_heads) * head_dim;
    bool is_q = (h < n_heads);
    const float* nw = is_q ? q_norm_w : k_norm_w;
    __nv_bfloat16* vec = qkv + (int64_t)t * qkv_stride + (int64_t)h * head_dim;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(vec[i]);
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss) / (float)head_dim + eps);

    int half = head_dim >> 1;
    int pos = start_pos + t;
    if (apply_rope) {
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float x0 = __bfloat162float(vec[i]) * inv * nw[i];
            float x1 = __bfloat162float(vec[i + half]) * inv * nw[i + half];
            float freq = powf(rope_theta, -2.0f * (float)i / (float)head_dim);
            float ang = (float)pos * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            vec[i] = __float2bfloat16(x0 * c - x1 * s);
            vec[i + half] = __float2bfloat16(x0 * s + x1 * c);
        }
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            float v = __bfloat162float(vec[i]) * inv * nw[i];
            vec[i] = __float2bfloat16(v);
        }
    }
}

__global__ void kv_write_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int T, int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim)
{
    int kv_dim = n_kv_heads * head_dim;
    int qkv_stride = (n_heads + 2 * n_kv_heads) * head_dim;
    int t = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= kv_dim) return;
    int pos = start_pos + t;
    int slot = pos % kv_capacity;
    const __nv_bfloat16* row = qkv + (int64_t)t * qkv_stride;
    k_cache[(int64_t)slot * kv_dim + idx] = row[n_heads * head_dim + idx];
    v_cache[(int64_t)slot * kv_dim + idx] = row[(n_heads + n_kv_heads) * head_dim + idx];
}

__global__ void gqa_attn_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ attn_out,
    int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim,
    int window_size, float attn_scale)
{
    int t = blockIdx.y;
    int h = blockIdx.x;
    int kv_h = h / (n_heads / n_kv_heads);
    int qkv_stride = (n_heads + 2 * n_kv_heads) * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int pos = start_pos + t;
    int k_start = (window_size > 0 && pos + 1 > window_size) ? (pos + 1 - window_size) : 0;
    int k_end = pos + 1;

    const __nv_bfloat16* q = qkv + (int64_t)t * qkv_stride + (int64_t)h * head_dim;
    __nv_bfloat16* out = attn_out + (int64_t)t * (n_heads * head_dim) + (int64_t)h * head_dim;

    extern __shared__ float sh_q[];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        sh_q[d] = __bfloat162float(q[d]);
    }
    __syncthreads();

    float max_score = -FLT_MAX;
    float sum_exp = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int p = k_start; p < k_end; ++p) {
        int slot = p % kv_capacity;
        const __nv_bfloat16* k = k_cache + (int64_t)slot * kv_dim + (int64_t)kv_h * head_dim;
        const __nv_bfloat16* v = v_cache + (int64_t)slot * kv_dim + (int64_t)kv_h * head_dim;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dot += sh_q[d] * __bfloat162float(k[d]);
        }
        float score = block_sum(dot) * attn_scale;
        float new_max = fmaxf(max_score, score);
        float rescale = expf(max_score - new_max);
        float w = expf(score - new_max);
        sum_exp = sum_exp * rescale + w;
        int reg = 0;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            acc[reg] = acc[reg] * rescale + w * __bfloat162float(v[d]);
            ++reg;
        }
        max_score = new_max;
    }

    float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    int reg = 0;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        out[d] = __float2bfloat16(acc[reg] * inv);
        ++reg;
    }
}

__global__ void relu2_inplace_kernel(__nv_bfloat16* __restrict__ x, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(x[i]);
    float r = (v > 0.0f) ? (v * v) : 0.0f;
    x[i] = __float2bfloat16(r);
}

__global__ void router_sigmoid_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ router_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_wts,
    int E, int K, float scaling_factor)
{
    int t = blockIdx.x;
    if (threadIdx.x != 0) return;
    const float* row = logits + (int64_t)t * E;
    int32_t* ids = topk_ids + (int64_t)t * K;
    float* wts = topk_wts + (int64_t)t * K;

    float sel_scores[16];
    float sel_probs[16];
    int32_t sel_ids[16];
    for (int k = 0; k < K; ++k) {
        sel_scores[k] = -FLT_MAX;
        sel_probs[k] = 0.0f;
        sel_ids[k] = 0;
    }

    for (int e = 0; e < E; ++e) {
        float prob = 1.0f / (1.0f + expf(-row[e]));
        float biased = prob + router_bias[e];
        if (biased > sel_scores[K - 1]) {
            int pos = K - 1;
            while (pos > 0 && biased > sel_scores[pos - 1]) {
                sel_scores[pos] = sel_scores[pos - 1];
                sel_probs[pos] = sel_probs[pos - 1];
                sel_ids[pos] = sel_ids[pos - 1];
                --pos;
            }
            sel_scores[pos] = biased;
            sel_probs[pos] = prob;
            sel_ids[pos] = e;
        }
    }

    float denom = 0.0f;
    for (int k = 0; k < K; ++k) denom += sel_probs[k];
    float inv = (denom > 0.0f) ? (scaling_factor / denom) : 0.0f;
    for (int k = 0; k < K; ++k) {
        ids[k] = sel_ids[k];
        wts[k] = sel_probs[k] * inv;
    }
}

__global__ void expert_output_rmsnorm_accum_kernel(
    const float* __restrict__ expert_out,
    const float* __restrict__ norm_scale,
    float weight,
    float* __restrict__ accum_out,
    int D, float eps)
{
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = expert_out[d];
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float norm_v = expert_out[d] * inv * norm_scale[d];
        accum_out[d] += weight * norm_v;
    }
}

__global__ void bf16_output_rmsnorm_accum_kernel(
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ norm_scale,
    float weight,
    float* __restrict__ accum_out,
    int D, float eps)
{
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(shared_out[d]);
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float norm_v = __bfloat162float(shared_out[d]) * inv * norm_scale[d];
        accum_out[d] += weight * norm_v;
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void fp8_rowwise_dequant_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int cols)
{
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    int64_t idx = (int64_t)r * cols + c;
    out_bf16[idx] = __float2bfloat16(e4m3_f32(w_fp8[idx]) * w_scale[r]);
}

__global__ void fp8_rowwise_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int N, int K)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const uint8_t* wr = w_fp8 + (int64_t)row * K;
    float acc = 0.0f;
    for (int k = threadIdx.x; k < K; k += 32) {
        acc += e4m3_f32(wr[k]) * __bfloat162float(x[k]);
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) {
        y[row] = __float2bfloat16(acc * w_scale[row]);
    }
}

template <typename InputT, bool ApplyRelu2>
__global__ void moe_mxfp4_gemv_kernel(
    const InputT* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint8_t* wr = w_packed + (int64_t)r * (cols >> 1);
    const uint8_t* sr = w_scale + (int64_t)r * (cols >> 5);
    float acc = 0.0f;
    int n_groups = cols >> 5;
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        float sc = ue8m0_f32(sr[g]);
        int c0 = g << 5;
        const uint8_t* wp = wr + (g << 4);
        float gsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float2 w2 = e2m1x2_f32(wp[j]);
            float x0 = (sizeof(InputT) == 2) ? __bfloat162float(((const __nv_bfloat16*)x)[c0 + 2 * j]) : ((const float*)x)[c0 + 2 * j];
            float x1 = (sizeof(InputT) == 2) ? __bfloat162float(((const __nv_bfloat16*)x)[c0 + 2 * j + 1]) : ((const float*)x)[c0 + 2 * j + 1];
            gsum = fmaf(w2.x, x0, fmaf(w2.y, x1, gsum));
        }
        acc = fmaf(gsum, sc, acc);
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) {
        if constexpr (ApplyRelu2) {
            y[r] = (acc > 0.0f) ? (acc * acc) : 0.0f;
        } else {
            y[r] = acc;
        }
    }
}

template <typename InputT, bool ApplyRelu2>
__global__ void moe_q3_g32_gemv_kernel(
    const InputT* __restrict__ x,
    const uint8_t* __restrict__ w_lo,
    const uint8_t* __restrict__ w_hi,
    const __half* __restrict__ w_sc,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint8_t* lr = w_lo + (int64_t)r * (cols >> 2);
    const uint8_t* hr = w_hi + (int64_t)r * (cols >> 3);
    const __half* sr = w_sc + (int64_t)r * (cols >> 5);
    float acc = 0.0f;
    int n_groups = cols >> 5;
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        float sc = __half2float(sr[g]);
        int c0 = g << 5;
        float gsum = 0.0f;
        float xsum = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint32_t lo_b = lr[(g << 3) + b];
            uint32_t hi_b = hr[(g << 2) + (b >> 1)];
            uint32_t hb = (hi_b >> ((b & 1) << 2)) & 0xFu;
            int c = c0 + (b << 2);
            float x0 = (sizeof(InputT) == 2) ? __bfloat162float(((const __nv_bfloat16*)x)[c + 0]) : ((const float*)x)[c + 0];
            float x1 = (sizeof(InputT) == 2) ? __bfloat162float(((const __nv_bfloat16*)x)[c + 1]) : ((const float*)x)[c + 1];
            float x2 = (sizeof(InputT) == 2) ? __bfloat162float(((const __nv_bfloat16*)x)[c + 2]) : ((const float*)x)[c + 2];
            float x3 = (sizeof(InputT) == 2) ? __bfloat162float(((const __nv_bfloat16*)x)[c + 3]) : ((const float*)x)[c + 3];
            float q0 = q_code_f32((lo_b & 3u) | ((hb & 1u) << 2));
            float q1 = q_code_f32(((lo_b >> 2) & 3u) | ((hb & 2u) << 1));
            float q2 = q_code_f32(((lo_b >> 4) & 3u) | (hb & 4u));
            float q3 = q_code_f32(((lo_b >> 6) & 3u) | ((hb & 8u) >> 1));
            gsum = fmaf(q0, x0, fmaf(q1, x1, fmaf(q2, x2, fmaf(q3, x3, gsum))));
            xsum += x0 + x1 + x2 + x3;
        }
        acc = fmaf(gsum - 3.5f * xsum, sc, acc);
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) {
        if constexpr (ApplyRelu2) {
            y[r] = (acc > 0.0f) ? (acc * acc) : 0.0f;
        } else {
            y[r] = acc;
        }
    }
}

template <typename InputT, bool ApplyRelu2, int GroupSize>
__global__ void moe_q2_g_gemv_kernel(
    const InputT* __restrict__ x,
    const uint8_t* __restrict__ w_lo,
    const __half* __restrict__ w_sc,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint8_t* lr = w_lo + (int64_t)r * (cols >> 2);
    const __half* sr = w_sc + (int64_t)r * (cols / GroupSize);
    float acc = 0.0f;
    int n_groups = cols / GroupSize;
    constexpr int kBytesPerGroup = GroupSize >> 2;
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        float sc = __half2float(sr[g]);
        int c0 = g * GroupSize;
        float gsum = 0.0f;
        float xsum = 0.0f;
        #pragma unroll
        for (int b = 0; b < kBytesPerGroup; ++b) {
            uint32_t lo_b = lr[g * kBytesPerGroup + b];
            int c = c0 + (b << 2);
            float x0 = (sizeof(InputT) == 2) ? __bfloat162float(((const __nv_bfloat16*)x)[c + 0]) : ((const float*)x)[c + 0];
            float x1 = (sizeof(InputT) == 2) ? __bfloat162float(((const __nv_bfloat16*)x)[c + 1]) : ((const float*)x)[c + 1];
            float x2 = (sizeof(InputT) == 2) ? __bfloat162float(((const __nv_bfloat16*)x)[c + 2]) : ((const float*)x)[c + 2];
            float x3 = (sizeof(InputT) == 2) ? __bfloat162float(((const __nv_bfloat16*)x)[c + 3]) : ((const float*)x)[c + 3];
            float q0 = q_code_f32(lo_b & 3u);
            float q1 = q_code_f32((lo_b >> 2) & 3u);
            float q2 = q_code_f32((lo_b >> 4) & 3u);
            float q3 = q_code_f32((lo_b >> 6) & 3u);
            gsum = fmaf(q0, x0, fmaf(q1, x1, fmaf(q2, x2, fmaf(q3, x3, gsum))));
            xsum += x0 + x1 + x2 + x3;
        }
        acc = fmaf(gsum - 1.5f * xsum, sc, acc);
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) {
        if constexpr (ApplyRelu2) {
            y[r] = (acc > 0.0f) ? (acc * acc) : 0.0f;
        } else {
            y[r] = acc;
        }
    }
}

__global__ void argmax_bf16_kernel(const __nv_bfloat16* __restrict__ logits, int32_t* __restrict__ out_tok, int V) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    float best = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(logits[i]);
        if (v > best) {
            best = v;
            best_i = i;
        }
    }
    s_val[threadIdx.x] = best;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) {
            s_val[threadIdx.x] = s_val[threadIdx.x + s];
            s_idx[threadIdx.x] = s_idx[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_tok = s_idx[0];
}

}

void ergo_embed_lookup(
    const __nv_bfloat16* d_embed, const int32_t* d_tokens, __nv_bfloat16* d_out,
    int T, int D, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((D + 255) / 256, T);
    embed_lookup_kernel<<<grid, block, 0, stream>>>(d_embed, d_tokens, d_out, T, D);
}

void ergo_rmsnorm_f32w(
    const __nv_bfloat16* x, const float* w, __nv_bfloat16* out,
    int T, int D, float eps, cudaStream_t stream)
{
    rmsnorm_f32w_kernel<<<T, 256, 0, stream>>>(x, w, out, D, eps);
}

void ergo_residual_scale_add(
    const __nv_bfloat16* residual, const float* residual_scale,
    const __nv_bfloat16* sub_out, __nv_bfloat16* out,
    int T, int D, cudaStream_t stream)
{
    int64_t total = (int64_t)T * D;
    int blocks = (int)((total + 255) / 256);
    residual_scale_add_kernel<<<blocks, 256, 0, stream>>>(residual, residual_scale, sub_out, out, T, D);
}

void ergo_qk_norm_rope(
    __nv_bfloat16* qkv, const float* q_norm_w, const float* k_norm_w,
    int T, int start_pos, int n_heads, int n_kv_heads, int head_dim,
    bool apply_rope, float rope_theta, float eps, cudaStream_t stream)
{
    dim3 grid(n_heads + n_kv_heads, T);
    qk_norm_rope_kernel<<<grid, 64, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, start_pos, n_heads, n_kv_heads, head_dim, apply_rope, rope_theta, eps);
}

void ergo_kv_write_and_attn(
    const __nv_bfloat16* qkv, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    __nv_bfloat16* attn_out, int T, int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim,
    int window_size, float attn_scale, cudaStream_t stream)
{
    int kv_dim = n_kv_heads * head_dim;
    int qkv_stride = (n_heads + 2 * n_kv_heads) * head_dim;
    int out_stride = n_heads * head_dim;
    int safe_step = T;
    if (window_size > 0 && kv_capacity < window_size + T) {
        safe_step = (kv_capacity > window_size) ? (kv_capacity - window_size) : 1;
    }
    for (int off = 0; off < T; off += safe_step) {
        int cur_T = (off + safe_step <= T) ? safe_step : (T - off);
        const __nv_bfloat16* cur_qkv = qkv + (int64_t)off * qkv_stride;
        __nv_bfloat16* cur_out = attn_out + (int64_t)off * out_stride;

        dim3 wgrid((kv_dim + 255) / 256, cur_T);
        kv_write_kernel<<<wgrid, 256, 0, stream>>>(
            cur_qkv, k_cache, v_cache, cur_T, start_pos + off, kv_capacity, n_heads, n_kv_heads, head_dim);

        dim3 agrid(n_heads, cur_T);
        size_t smem = (size_t)head_dim * sizeof(float);
        gqa_attn_kernel<<<agrid, 64, smem, stream>>>(
            cur_qkv, k_cache, v_cache, cur_out, start_pos + off, kv_capacity,
            n_heads, n_kv_heads, head_dim, window_size, attn_scale);
    }
}

void ergo_relu2_inplace(__nv_bfloat16* x, int64_t n, cudaStream_t stream) {
    int blocks = (int)((n + 255) / 256);
    relu2_inplace_kernel<<<blocks, 256, 0, stream>>>(x, n);
}

void ergo_router_sigmoid_topk(
    const float* logits, const float* router_bias,
    int32_t* topk_ids, float* topk_wts,
    int T, int E, int K, float scaling_factor, cudaStream_t stream)
{
    router_sigmoid_topk_kernel<<<T, 1, 0, stream>>>(logits, router_bias, topk_ids, topk_wts, E, K, scaling_factor);
}

void ergo_expert_output_rmsnorm_accum(
    const float* expert_out, const float* norm_scale, float weight,
    float* accum_out, int D, float eps, cudaStream_t stream)
{
    expert_output_rmsnorm_accum_kernel<<<1, 256, 0, stream>>>(expert_out, norm_scale, weight, accum_out, D, eps);
}

void ergo_bf16_output_rmsnorm_accum(
    const __nv_bfloat16* shared_out, const float* norm_scale, float weight,
    float* accum_out, int D, float eps, cudaStream_t stream)
{
    bf16_output_rmsnorm_accum_kernel<<<1, 256, 0, stream>>>(shared_out, norm_scale, weight, accum_out, D, eps);
}

void ergo_f32_to_bf16(const float* src, __nv_bfloat16* dst, int64_t n, cudaStream_t stream) {
    int blocks = (int)((n + 255) / 256);
    f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(src, dst, n);
}

void ergo_fp8_rowwise_dequant_bf16(
    const uint8_t* w_fp8, const float* w_scale, __nv_bfloat16* out_bf16,
    int rows, int cols, cudaStream_t stream)
{
    dim3 grid((cols + 255) / 256, rows);
    fp8_rowwise_dequant_bf16_kernel<<<grid, 256, 0, stream>>>(w_fp8, w_scale, out_bf16, rows, cols);
}

void ergo_fp8_rowwise_gemv(
    const __nv_bfloat16* x, const uint8_t* w_fp8, const float* w_scale,
    __nv_bfloat16* y, int N, int K, cudaStream_t stream)
{
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4);
    fp8_rowwise_gemv_kernel<<<grid, block, 0, stream>>>(x, w_fp8, w_scale, y, N, K);
}

void ergo_moe_expert_up_relu2(
    const __nv_bfloat16* x, const uint8_t* blob, const ErgoExpertLayout& l,
    float* inter_out, cudaStream_t stream)
{
    dim3 block(32, 4);
    dim3 grid((l.moe_inter + 3) / 4);
    if (l.quant == ErgoExpertQuant::MXFP4) {
        moe_mxfp4_gemv_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
            x, blob + l.off_up_a, blob + l.off_up_sc, inter_out, l.moe_inter, l.hidden_size);
    } else if (l.quant == ErgoExpertQuant::Q3_G32) {
        moe_q3_g32_gemv_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
            x, blob + l.off_up_a, blob + l.off_up_b,
            reinterpret_cast<const __half*>(blob + l.off_up_sc), inter_out, l.moe_inter, l.hidden_size);
    } else if (l.quant == ErgoExpertQuant::Q2_G32) {
        moe_q2_g_gemv_kernel<__nv_bfloat16, true, 32><<<grid, block, 0, stream>>>(
            x, blob + l.off_up_a,
            reinterpret_cast<const __half*>(blob + l.off_up_sc), inter_out, l.moe_inter, l.hidden_size);
    } else {
        moe_q2_g_gemv_kernel<__nv_bfloat16, true, 64><<<grid, block, 0, stream>>>(
            x, blob + l.off_up_a,
            reinterpret_cast<const __half*>(blob + l.off_up_sc), inter_out, l.moe_inter, l.hidden_size);
    }
}

void ergo_moe_expert_down(
    const float* inter_in, const uint8_t* blob, const ErgoExpertLayout& l,
    float* out_f32, cudaStream_t stream)
{
    dim3 block(32, 4);
    dim3 grid((l.hidden_size + 3) / 4);
    if (l.quant == ErgoExpertQuant::MXFP4) {
        moe_mxfp4_gemv_kernel<float, false><<<grid, block, 0, stream>>>(
            inter_in, blob + l.off_down_a, blob + l.off_down_sc, out_f32, l.hidden_size, l.moe_inter);
    } else if (l.quant == ErgoExpertQuant::Q3_G32) {
        moe_q3_g32_gemv_kernel<float, false><<<grid, block, 0, stream>>>(
            inter_in, blob + l.off_down_a, blob + l.off_down_b,
            reinterpret_cast<const __half*>(blob + l.off_down_sc), out_f32, l.hidden_size, l.moe_inter);
    } else if (l.quant == ErgoExpertQuant::Q2_G32) {
        moe_q2_g_gemv_kernel<float, false, 32><<<grid, block, 0, stream>>>(
            inter_in, blob + l.off_down_a,
            reinterpret_cast<const __half*>(blob + l.off_down_sc), out_f32, l.hidden_size, l.moe_inter);
    } else {
        moe_q2_g_gemv_kernel<float, false, 64><<<grid, block, 0, stream>>>(
            inter_in, blob + l.off_down_a,
            reinterpret_cast<const __half*>(blob + l.off_down_sc), out_f32, l.hidden_size, l.moe_inter);
    }
}

void ergo_argmax_bf16(const __nv_bfloat16* logits, int32_t* d_out_tok, int V, cudaStream_t stream) {
    argmax_bf16_kernel<<<1, 256, 0, stream>>>(logits, d_out_tok, V);
}

}
