#pragma once
#include "models/ergo/config.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {

void ergo_embed_lookup(
    const __nv_bfloat16* d_embed,
    const int32_t* d_tokens,
    __nv_bfloat16* d_out,
    int T, int D, cudaStream_t stream);

void ergo_rmsnorm_f32w(
    const __nv_bfloat16* x,
    const float* w,
    __nv_bfloat16* out,
    int T, int D, float eps, cudaStream_t stream);

void ergo_residual_scale_add(
    const __nv_bfloat16* residual,
    const float* residual_scale,
    const __nv_bfloat16* sub_out,
    __nv_bfloat16* out,
    int T, int D, cudaStream_t stream);

void ergo_qk_norm_rope(
    __nv_bfloat16* qkv,
    const float* q_norm_w,
    const float* k_norm_w,
    int T, int start_pos,
    int n_heads, int n_kv_heads, int head_dim,
    bool apply_rope, float rope_theta, float eps,
    cudaStream_t stream);

void ergo_kv_write_and_attn(
    const __nv_bfloat16* qkv,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    __nv_bfloat16* attn_out,
    int T, int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim,
    int window_size, float attn_scale,
    cudaStream_t stream);

void ergo_relu2_inplace(__nv_bfloat16* x, int64_t n, cudaStream_t stream);

void ergo_router_sigmoid_topk(
    const float* logits,
    const float* router_bias,
    int32_t* topk_ids,
    float* topk_wts,
    int T, int E, int K, float scaling_factor,
    cudaStream_t stream);

void ergo_expert_output_rmsnorm_accum(
    const float* expert_out,
    const float* norm_scale,
    float weight,
    float* accum_out,
    int D, float eps, cudaStream_t stream);

void ergo_bf16_output_rmsnorm_accum(
    const __nv_bfloat16* shared_out,
    const float* norm_scale,
    float weight,
    float* accum_out,
    int D, float eps, cudaStream_t stream);

void ergo_f32_to_bf16(const float* src, __nv_bfloat16* dst, int64_t n, cudaStream_t stream);

void ergo_fp8_rowwise_dequant_bf16(
    const uint8_t* w_fp8,
    const float* w_scale,
    __nv_bfloat16* out_bf16,
    int rows, int cols, cudaStream_t stream);

void ergo_fp8_rowwise_gemv(
    const __nv_bfloat16* x,
    const uint8_t* w_fp8,
    const float* w_scale,
    __nv_bfloat16* y,
    int N, int K, cudaStream_t stream);

void ergo_moe_expert_up_relu2(
    const __nv_bfloat16* x,
    const uint8_t* blob,
    const ErgoExpertLayout& layout,
    float* inter_out,
    cudaStream_t stream);

void ergo_moe_expert_down(
    const float* inter_in,
    const uint8_t* blob,
    const ErgoExpertLayout& layout,
    float* out_f32,
    cudaStream_t stream);

void ergo_argmax_bf16(
    const __nv_bfloat16* logits,
    int32_t* d_out_tok,
    int V, cudaStream_t stream);

}
