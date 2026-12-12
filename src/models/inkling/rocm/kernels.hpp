#pragma once
#include "sampling.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {

bool rocm_is_gfx950();
bool rocm_is_wave64();

void launch_embed_norm(
    const int32_t* token_ids,
    const __hip_bfloat16* embed_w,
    const __hip_bfloat16* norm_w,
    __hip_bfloat16* out,
    int T, int D, float eps, hipStream_t stream);

void launch_rmsnorm(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* out,
    int T, int D, float eps, hipStream_t stream,
    uint8_t* out_fp8 = nullptr);

void launch_add_bf16(
    const __hip_bfloat16* a,
    const __hip_bfloat16* b,
    __hip_bfloat16* out,
    int N, hipStream_t stream);

void launch_split_qrgs(
    const __hip_bfloat16* qrgs,
    __hip_bfloat16* Q, __hip_bfloat16* R, __hip_bfloat16* gate, __hip_bfloat16* sinks,
    int T, int q_dim, int r_dim, int n_heads, hipStream_t stream, int row_stride = 0);

void launch_split_kv(
    const __hip_bfloat16* kv,
    __hip_bfloat16* K, __hip_bfloat16* V,
    int T, int kv_dim, hipStream_t stream);

void launch_attn_res(
    const __hip_bfloat16* stack,
    int num_stack,
    int stack_stride,
    const __hip_bfloat16* last,
    const __hip_bfloat16* addend,
    const float* queries,
    int num_q,
    const __hip_bfloat16* norm_w,
    __hip_bfloat16* out_bf16,
    float* out_fp32,
    int T, int D, float eps, hipStream_t stream,
    const float* pair_msg = nullptr,
    __hip_bfloat16* pair_out = nullptr,
    uint8_t* out_fp8 = nullptr);

void launch_pair_rms_norm(
    const float* dest,
    const float* message,
    __hip_bfloat16* pair_out,
    int T, int D, float eps, hipStream_t stream);

void launch_fused_ctrl_blend_rmsnorm(
    const __hip_bfloat16* ctrl_h,
    const __hip_bfloat16* gain_w,
    const __hip_bfloat16* forget_w,
    const float* dest,
    const float* message,
    const __hip_bfloat16* norm_w,
    __hip_bfloat16* out,
    int T, int D, int rank, float eps, hipStream_t stream,
    float* tmp_fp32 = nullptr,
    bool transposed_weights = false,
    uint8_t* out_fp8 = nullptr);

void launch_ctrl_blend_rmsnorm_bf16_gf(
    const __hip_bfloat16* gain_bf16,
    const __hip_bfloat16* forget_bf16,
    const float* dest,
    const float* message,
    const __hip_bfloat16* norm_w,
    __hip_bfloat16* out,
    int T, int D, float eps, hipStream_t stream);

void launch_ctrl_qkv_3x(
    const float* dest0, const float* dest1, const float* dest2,
    const float* msg_base,
    const __hip_bfloat16* down0, const __hip_bfloat16* down1, const __hip_bfloat16* down2,
    const __hip_bfloat16* gain0, const __hip_bfloat16* gain1, const __hip_bfloat16* gain2,
    const __hip_bfloat16* forget0, const __hip_bfloat16* forget1, const __hip_bfloat16* forget2,
    const __hip_bfloat16* nw0, const __hip_bfloat16* nw1, const __hip_bfloat16* nw2,
    __hip_bfloat16* pair_buf, __hip_bfloat16* ctrl_h, float* ctrl_tmp,
    __hip_bfloat16* out_base,
    int T, int D, int rank, float eps, hipStream_t stream,
    bool skip_pair_rms = false, bool transposed_weights = false,
    uint8_t* out_fp8_base = nullptr);

void launch_bf16_gemv(
    const __hip_bfloat16* X,
    const __hip_bfloat16* W,
    __hip_bfloat16* Y,
    int M, int N, int K,
    hipStream_t stream,
    const __hip_bfloat16* sconv_w = nullptr,
    __hip_bfloat16* sconv_state = nullptr);

void launch_bf16_gemv_dual(
    const __hip_bfloat16* X,
    const __hip_bfloat16* W1, __hip_bfloat16* Y1, int N1,
    const __hip_bfloat16* W2, __hip_bfloat16* Y2, int N2,
    int M, int K,
    hipStream_t stream);

void launch_bf16_gemv_triple(
    const __hip_bfloat16* X1, const __hip_bfloat16* W1, __hip_bfloat16* Y1, int N1,
    const __hip_bfloat16* X2, const __hip_bfloat16* W2, __hip_bfloat16* Y2, int N2,
    const __hip_bfloat16* X3, const __hip_bfloat16* W3, __hip_bfloat16* Y3, int N3,
    int M, int K,
    hipStream_t stream);

void launch_bf16_gemv_fp32(
    const __hip_bfloat16* X,
    const __hip_bfloat16* W,
    float* Y,
    int M, int N, int K,
    hipStream_t stream);

void launch_quantize_bf16_to_nvfp4(
    const __hip_bfloat16* W_bf16,
    uint8_t* W_fp4,
    uint8_t* W_sc,
    int N, int K,
    hipStream_t stream);

void launch_nvfp4_gemv(
    const __hip_bfloat16* X,
    const uint8_t* W_fp4,
    const uint8_t* W_sc,
    __hip_bfloat16* Y,
    int M, int N, int K,
    hipStream_t stream,
    const __hip_bfloat16* sconv_w = nullptr,
    __hip_bfloat16* sconv_state = nullptr,
    float global_scale = 1.0f);

void launch_nvfp4_gemv_dual(
    const __hip_bfloat16* X,
    const uint8_t* W1_fp4, const uint8_t* W1_sc, __hip_bfloat16* Y1, int N1,
    const uint8_t* W2_fp4, const uint8_t* W2_sc, __hip_bfloat16* Y2, int N2,
    int M, int K,
    hipStream_t stream);

void launch_nvfp4_gemv_triple(
    const __hip_bfloat16* X1, const uint8_t* W1_fp4, const uint8_t* W1_sc, __hip_bfloat16* Y1, int N1,
    const __hip_bfloat16* X2, const uint8_t* W2_fp4, const uint8_t* W2_sc, __hip_bfloat16* Y2, int N2,
    const __hip_bfloat16* X3, const uint8_t* W3_fp4, const uint8_t* W3_sc, __hip_bfloat16* Y3, int N3,
    int M, int K,
    hipStream_t stream);

void launch_nvfp4_gemv_fp32(
    const __hip_bfloat16* X,
    const uint8_t* W_fp4,
    const uint8_t* W_sc,
    float* Y,
    int M, int N, int K,
    hipStream_t stream,
    float global_scale = 1.0f);

void launch_sconv_static(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    __hip_bfloat16* state,
    __hip_bfloat16* out,
    int T, int C, hipStream_t stream,
    __hip_bfloat16* snap = nullptr,
    const __hip_bfloat16* add_a = nullptr,
    const __hip_bfloat16* add_b = nullptr);

void launch_sconv_static_kv(
    const __hip_bfloat16* xk, const __hip_bfloat16* wk, __hip_bfloat16* sk, __hip_bfloat16* ok,
    const __hip_bfloat16* xv, const __hip_bfloat16* wv, __hip_bfloat16* sv, __hip_bfloat16* ov,
    int T, int C, hipStream_t stream,
    __hip_bfloat16* snap_k = nullptr, __hip_bfloat16* snap_v = nullptr);

void launch_sconv_dynamic(
    const __hip_bfloat16* x,
    const __hip_bfloat16* static_w,
    const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state,
    __hip_bfloat16* out,
    int T, int num_kv_heads, int head_dim, hipStream_t stream,
    __hip_bfloat16* snap = nullptr);

void launch_sconv_static_batched(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    __hip_bfloat16* state_pool,
    const int32_t* d_slot_ids,
    __hip_bfloat16* out,
    int B, int C, hipStream_t stream);

void launch_sconv_dynamic_batched(
    const __hip_bfloat16* x,
    const __hip_bfloat16* static_w,
    const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state_pool,
    const int32_t* d_slot_ids,
    __hip_bfloat16* out,
    int B, int num_kv_heads, int head_dim, hipStream_t stream);

void launch_sconv_static_batch_verify(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    __hip_bfloat16* state_pool,
    __hip_bfloat16* snap_pool,
    const int32_t* d_slot_ids,
    __hip_bfloat16* out,
    int B, int L, int C, hipStream_t stream,
    const __hip_bfloat16* add_a = nullptr,
    const __hip_bfloat16* add_b = nullptr);

void launch_sconv_dynamic_batch_verify(
    const __hip_bfloat16* x,
    const __hip_bfloat16* static_w,
    const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state_pool,
    __hip_bfloat16* snap_pool,
    const int32_t* d_slot_ids,
    __hip_bfloat16* out,
    int B, int L, int num_kv_heads, int head_dim, hipStream_t stream);

void launch_attn_prep(
    __hip_bfloat16* Q,
    const __hip_bfloat16* K_in,
    const __hip_bfloat16* V_in,
    __hip_bfloat16* R,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8 = nullptr, uint8_t* v_cache_fp8 = nullptr,
    float* k_scale_fp8 = nullptr, float* v_scale_fp8 = nullptr,
    const int32_t* block_table = nullptr,
    __hip_bfloat16* k_bf16_out = nullptr, __hip_bfloat16* v_bf16_out = nullptr,
    bool kv_head_major = false);

void launch_qrgs_prep_rel_fused(
    const __hip_bfloat16* qrgs,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    int start_pos, const int32_t* d_pos, int T, bool is_local,
    int n_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha,
    hipStream_t stream);

void launch_kv_sconv_prep_fused(
    const __hip_bfloat16* kv_in,
    const __hip_bfloat16* wk, __hip_bfloat16* sk,
    const __hip_bfloat16* wv, __hip_bfloat16* sv,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    hipStream_t stream,
    __hip_bfloat16* snap_k = nullptr, __hip_bfloat16* snap_v = nullptr,
    uint8_t* k_cache_fp8 = nullptr, uint8_t* v_cache_fp8 = nullptr,
    float* k_scale_fp8 = nullptr, float* v_scale_fp8 = nullptr,
    const __hip_bfloat16* v_in = nullptr,
    bool kv_head_major = false);

void launch_qrgs_kv_local_prep_fused(
    const __hip_bfloat16* qrgs,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    const __hip_bfloat16* kv_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* wk, __hip_bfloat16* sk,
    const __hip_bfloat16* wv, __hip_bfloat16* sv,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap,
    int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    __hip_bfloat16* snap_k = nullptr, __hip_bfloat16* snap_v = nullptr,
    uint8_t* k_cache_fp8 = nullptr, uint8_t* v_cache_fp8 = nullptr,
    float* k_scale_fp8 = nullptr, float* v_scale_fp8 = nullptr,
    int qrgs_stride = 0, int kv_in_stride = 0, bool kv_head_major = false);

void launch_qrgs_kv_global_prep_fused(
    const __hip_bfloat16* k_in, const __hip_bfloat16* k_sconv_proj,
    const __hip_bfloat16* v_in_act, const __hip_bfloat16* v_sconv_proj,
    __hip_bfloat16* dyn_w_buf,
    const __hip_bfloat16* qrgs,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    const __hip_bfloat16* d_K, const __hip_bfloat16* d_V,
    const __hip_bfloat16* wk, __hip_bfloat16* sk,
    const __hip_bfloat16* wv, __hip_bfloat16* sv,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int cache_cap,
    int D, int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8,
    const int32_t* block_table,
    bool kv_head_major = false);

void launch_qrgs_prep_rel_batched(
    const __hip_bfloat16* qrgs,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    const int32_t* d_positions, int B, int L, bool is_local,
    int n_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha,
    hipStream_t stream, int qrgs_stride = 0);

void launch_kv_sconv_prep_local_batched(
    const __hip_bfloat16* kv_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* wk, __hip_bfloat16* sk_pool,
    const __hip_bfloat16* wv, __hip_bfloat16* sv_pool,
    __hip_bfloat16* k_cache_pool, __hip_bfloat16* v_cache_pool,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int cache_cap, int n_kv_heads, int head_dim,
    float qk_clip, float eps, hipStream_t stream,
    uint8_t* k_cache_fp8_pool = nullptr, uint8_t* v_cache_fp8_pool = nullptr,
    float* k_scale_fp8_pool = nullptr, float* v_scale_fp8_pool = nullptr,
    int kv_in_stride = 0, bool kv_head_major = false);

void launch_qrgs_kv_local_prep_batched_fused(
    const __hip_bfloat16* qrgs, int qrgs_stride,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    const __hip_bfloat16* kv_in, int kv_in_stride,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* wk, __hip_bfloat16* sk_pool,
    const __hip_bfloat16* wv, __hip_bfloat16* sv_pool,
    __hip_bfloat16* k_cache_pool, __hip_bfloat16* v_cache_pool,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int cache_cap, int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float eps, hipStream_t stream,
    uint8_t* k_cache_fp8_pool = nullptr, uint8_t* v_cache_fp8_pool = nullptr,
    float* k_scale_fp8_pool = nullptr, float* v_scale_fp8_pool = nullptr,
    bool kv_head_major = false);

void launch_attn_prep_kv_only(
    const __hip_bfloat16* K_in,
    const __hip_bfloat16* V_in,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8 = nullptr, uint8_t* v_cache_fp8 = nullptr,
    float* k_scale_fp8 = nullptr, float* v_scale_fp8 = nullptr,
    const int32_t* block_table = nullptr,
    __hip_bfloat16* k_bf16_out = nullptr, __hip_bfloat16* v_bf16_out = nullptr,
    bool kv_head_major = false);

void launch_attn_prep_batched(
    __hip_bfloat16* Q,
    const __hip_bfloat16* K_in,
    const __hip_bfloat16* V_in,
    __hip_bfloat16* R,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    __hip_bfloat16* k_cache_pool,
    __hip_bfloat16* v_cache_pool,
    const int32_t* d_slot_ids,
    const int32_t* d_positions,
    int B, int L, int cache_cap, bool is_local,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8_pool = nullptr, uint8_t* v_cache_fp8_pool = nullptr,
    float* k_scale_fp8_pool = nullptr, float* v_scale_fp8_pool = nullptr,
    const int32_t* block_tables = nullptr, int max_blocks_per_seq = 0,
    bool kv_head_major = false);

void launch_attention(
    const __hip_bfloat16* Q,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    const __hip_bfloat16* rel_logits,
    const __hip_bfloat16* gate,
    const __hip_bfloat16* sinks,
    __hip_bfloat16* out,
    float* split_scratch,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    hipStream_t stream,
    const uint8_t* k_cache_fp8 = nullptr, const uint8_t* v_cache_fp8 = nullptr,
    const float* k_scale_fp8 = nullptr, const float* v_scale_fp8 = nullptr,
    const int32_t* block_table = nullptr,
    bool kv_head_major = false);

void launch_attention_batched(
    const __hip_bfloat16* Q,
    const __hip_bfloat16* k_cache_pool,
    const __hip_bfloat16* v_cache_pool,
    const __hip_bfloat16* rel_logits,
    const __hip_bfloat16* gate,
    const __hip_bfloat16* sinks,
    __hip_bfloat16* out,
    const int32_t* d_slot_ids,
    const int32_t* d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    hipStream_t stream,
    const uint8_t* k_cache_fp8_pool = nullptr, const uint8_t* v_cache_fp8_pool = nullptr,
    const float* k_scale_fp8_pool = nullptr, const float* v_scale_fp8_pool = nullptr,
    const int32_t* block_tables = nullptr, int max_blocks_per_seq = 0,
    float* split_scratch = nullptr,
    bool kv_head_major = false,
    uint8_t* out_fp8 = nullptr);

void launch_moe_router_topk_only(
    const float* logits,
    const float* bias,
    int32_t* topk_ids,
    float* topk_weights,
    int T, int E, int K, float route_scale,
    hipStream_t stream);

void launch_moe_router(
    const __hip_bfloat16* x,
    const __hip_bfloat16* weight,
    const float* bias,
    float* logits_scratch,
    int32_t* topk_ids,
    float* topk_weights,
    int T, int D, int E, int K, float route_scale,
    hipStream_t stream);

void launch_moe_nvfp4(
    const __hip_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w13_u8,
    const uint8_t* w13_scale_e4m3,
    const float* w13_amax,
    const float* w13_denom,
    const uint8_t* w2_u8,
    const uint8_t* w2_scale_e4m3,
    const float* w2_amax,
    const float* w2_denom,
    float* act_scratch,
    __hip_bfloat16* out,
    int T, int D, int inter, int K,
    float gate_cap, float up_cap,
    hipStream_t stream,
    const __hip_bfloat16* sconv_w = nullptr,
    __hip_bfloat16* sconv_state = nullptr,
    const __hip_bfloat16* add_a = nullptr,
    const __hip_bfloat16* add_b = nullptr);

void launch_moe_mxfp8(
    const __hip_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* w13_e4m3,
    const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3,
    const uint8_t* w2_scale_ue8m0,
    float* act_scratch,
    __hip_bfloat16* out,
    int T, int D, int inter, int K,
    float gate_cap, float up_cap,
    hipStream_t stream);

void launch_moe_build_tiles_gpu(
    const int32_t* topk_ids,
    const float* topk_weights,
    int32_t* tok_idx,
    float* gammas,
    int32_t* tile_expert,
    int32_t* tile_m_off,
    int32_t* tile_m_len,
    int32_t* d_num_tiles,
    int T, int K, int E, int m_tile,
    hipStream_t stream,
    int32_t* inv_idx = nullptr);

void launch_gather_bf16_to_fp8_128(
    const __hip_bfloat16* src,
    const int32_t* idx,
    uint8_t* dst_fp8,
    uint8_t* dst_sc,
    int M, int D,
    hipStream_t stream);

void launch_quantize_bf16_to_fp8_128(
    const __hip_bfloat16* src,
    uint8_t* dst_fp8,
    uint8_t* dst_sc,
    int M, int K,
    hipStream_t stream);

void launch_moe_nvfp4_grouped_fp8_mfma(
    const uint8_t* x_fp8,
    const uint8_t* x_sc,
    const float* gammas,
    const int32_t* tile_expert,
    const int32_t* tile_m_off,
    const int32_t* tile_m_len,
    const int32_t* d_num_tiles,
    int max_tiles,
    const uint8_t* w13_u8,
    const uint8_t* w13_scale_e4m3,
    const float* w13_amax,
    const float* w13_denom,
    const uint8_t* w2_u8,
    const uint8_t* w2_scale_e4m3,
    const float* w2_amax,
    const float* w2_denom,
    __hip_bfloat16* act_bf16,
    uint8_t* act_fp8,
    uint8_t* act_sc,
    __hip_bfloat16* y_exp_bf16,
    int TK, int D, int inter,
    float gate_cap, float up_cap,
    hipStream_t stream,
    int m_tile = 64);

void launch_moe_mxfp8_grouped_fp8_mfma(
    const uint8_t* x_fp8,
    const uint8_t* x_sc,
    const float* gammas,
    const int32_t* tile_expert,
    const int32_t* tile_m_off,
    const int32_t* tile_m_len,
    const int32_t* d_num_tiles,
    int max_tiles,
    const uint8_t* w13_e4m3,
    const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3,
    const uint8_t* w2_scale_ue8m0,
    __hip_bfloat16* act_bf16,
    uint8_t* act_fp8,
    uint8_t* act_sc,
    __hip_bfloat16* y_exp_bf16,
    int TK, int D, int inter,
    float gate_cap, float up_cap,
    hipStream_t stream,
    int m_tile = 64);

void launch_moe_reduce_topk_bf16(
    const __hip_bfloat16* y_exp_bf16,
    const int32_t* inv_idx,
    __hip_bfloat16* out,
    int T, int D, int K,
    hipStream_t stream,
    const __hip_bfloat16* sconv_w = nullptr,
    __hip_bfloat16* sconv_state_pool = nullptr,
    const int32_t* d_slot_ids = nullptr,
    const __hip_bfloat16* add_a = nullptr,
    const __hip_bfloat16* add_b = nullptr);

void launch_moe_nvfp4_grouped_mfma(
    const __hip_bfloat16* x_gathered,
    const int32_t* tok_idx,
    const float* gammas,
    const int32_t* tile_expert,
    const int32_t* tile_m_off,
    const int32_t* tile_m_len,
    const int32_t* d_num_tiles,
    int max_tiles,
    const uint8_t* w13_u8,
    const uint8_t* w13_scale_e4m3,
    const float* w13_amax,
    const float* w13_denom,
    const uint8_t* w2_u8,
    const uint8_t* w2_scale_e4m3,
    const float* w2_amax,
    const float* w2_denom,
    __hip_bfloat16* act_bf16,
    float* out_fp32,
    int D, int inter,
    float gate_cap, float up_cap,
    hipStream_t stream);

void launch_moe_mxfp8_grouped_mfma(
    const __hip_bfloat16* x_gathered,
    const int32_t* tok_idx,
    const float* gammas,
    const int32_t* tile_expert,
    const int32_t* tile_m_off,
    const int32_t* tile_m_len,
    const int32_t* d_num_tiles,
    int max_tiles,
    const uint8_t* w13_e4m3,
    const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3,
    const uint8_t* w2_scale_ue8m0,
    __hip_bfloat16* act_bf16,
    float* out_fp32,
    int D, int inter,
    float gate_cap, float up_cap,
    hipStream_t stream);

void launch_moe_nvfp4_grouped_smallm(
    const __hip_bfloat16* x_gathered,
    const int32_t* tok_idx,
    const float* gammas,
    const int32_t* tile_expert,
    const int32_t* tile_m_off,
    const int32_t* tile_m_len,
    const int32_t* d_num_tiles,
    int max_tiles,
    const uint8_t* w13_u8,
    const uint8_t* w13_scale_e4m3,
    const float* w13_amax,
    const float* w13_denom,
    const uint8_t* w2_u8,
    const uint8_t* w2_scale_e4m3,
    const float* w2_amax,
    const float* w2_denom,
    __hip_bfloat16* act_bf16,
    float* out_fp32,
    int D, int inter,
    float gate_cap, float up_cap,
    hipStream_t stream);

void launch_moe_mxfp8_grouped_smallm(
    const __hip_bfloat16* x_gathered,
    const int32_t* tok_idx,
    const float* gammas,
    const int32_t* tile_expert,
    const int32_t* tile_m_off,
    const int32_t* tile_m_len,
    const int32_t* d_num_tiles,
    int max_tiles,
    const uint8_t* w13_e4m3,
    const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3,
    const uint8_t* w2_scale_ue8m0,
    __hip_bfloat16* act_bf16,
    float* out_fp32,
    int D, int inter,
    float gate_cap, float up_cap,
    hipStream_t stream);

void launch_dequant_nvfp4_matrix(
    const uint8_t* w_u8, const uint8_t* scale_e4m3,
    const float* amax_ptr, const float* denom_ptr, int expert,
    __hip_bfloat16* out_bf16, int N, int K, hipStream_t stream);

void launch_dequant_mxfp8_matrix(
    const uint8_t* w_e4m3, const uint8_t* scale_ue8m0, int expert,
    __hip_bfloat16* out_bf16, int N, int K, hipStream_t stream);

void launch_gather_bf16(
    const __hip_bfloat16* src, const int32_t* idx, __hip_bfloat16* dst,
    int M, int D, hipStream_t stream);

void launch_swiglu_softcap_bf16(
    const __hip_bfloat16* gate_up, const float* gammas, __hip_bfloat16* act_out,
    int M, int inter, float gate_cap, float up_cap, hipStream_t stream);

void launch_scatter_add_bf16_to_fp32(
    const __hip_bfloat16* src, const int32_t* idx, float* dst_fp32,
    int M, int D, hipStream_t stream);

void launch_fp32_to_bf16(
    const float* src, __hip_bfloat16* dst, int N, hipStream_t stream);

void launch_softcap_argmax(
    float* logits,
    int32_t* out_token,
    int vocab_size, float softcap, hipStream_t stream);

void launch_softcap_inplace(
    float* logits,
    int M, int vocab_size, float softcap, hipStream_t stream);

void launch_batched_argmax(
    const float* logits, int32_t* out_tokens,
    int M, int vocab_size, hipStream_t stream);

void launch_sampled_verify_extract(
    const float* logits,
    SampledRowSummary* out_summaries,
    SampledCand* out_cands,
    int M, int row_base, int vocab_local, int vocab_offset, int vocab_full,
    float softcap, SampledVerifyExtractArgs args, hipStream_t stream,
    const SparseDryEntry* dry_entries = nullptr,
    const int32_t* dry_offsets = nullptr);

void launch_gpu_block_verify(
    const SampledRowSummary* summaries,
    const SampledCand* cands,
    const DraftTokenDist* draft_dists,
    const int32_t* verify_tokens,
    SpecVerifyResult* out_results,
    int B, int L,
    GpuBlockVerifyParams params,
    hipStream_t stream);

void launch_rollback_conv_states_batch(
    __hip_bfloat16* k_state, const __hip_bfloat16* k_snap,
    __hip_bfloat16* v_state, const __hip_bfloat16* v_snap,
    __hip_bfloat16* attn_state, const __hip_bfloat16* attn_snap,
    __hip_bfloat16* mlp_state, const __hip_bfloat16* mlp_snap,
    const int32_t* d_accepted_lens, const int32_t* d_slot_ids,
    int B, int kv_dim, int D, hipStream_t stream);

void launch_dflash2_concat_taps_indexed(
    const __hip_bfloat16* aux_states, int aux_stride,
    const int32_t* d_aux_idx,
    __hip_bfloat16* out_cat, int T, int D, hipStream_t stream);

void launch_dflash2_k_norm_rope_indexed(
    __hip_bfloat16* K, const __hip_bfloat16* k_norm,
    const int32_t* d_pos, int T, int kv_heads, int head_dim,
    float rope_theta, float eps, hipStream_t stream);

void launch_dflash2_write_ctx_kv_indexed(
    const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* k_cache_pool, __hip_bfloat16* v_cache_pool,
    const int32_t* d_slots, const int32_t* d_pos,
    int T, int kv_cap, int kv_heads, int head_dim, hipStream_t stream);

void launch_dflash2_concat_taps(
    const __hip_bfloat16* aux_states, int aux_stride,
    __hip_bfloat16* out, int T, int D, hipStream_t stream);

void launch_dflash2_grouped_dyn_conv(
    const __hip_bfloat16* x, const __hip_bfloat16* base_k, const __hip_bfloat16* dyn_k,
    __hip_bfloat16* out, int T, int D, int group_size, int half_idx, hipStream_t stream,
    const __hip_bfloat16* add_res = nullptr);

void launch_dflash2_qk_norm_rope(
    __hip_bfloat16* Q, __hip_bfloat16* K,
    const __hip_bfloat16* q_norm, const __hip_bfloat16* k_norm,
    int start_pos, int T, int n_heads, int n_kv_heads, int head_dim,
    float rope_theta, float eps, hipStream_t stream,
    const int32_t* d_pos = nullptr);

void launch_dflash2_write_ctx_kv(
    const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, int T, int cap, int n_kv_heads, int head_dim, hipStream_t stream);

void launch_dflash2_block_attn(
    const __hip_bfloat16* q_blk, const __hip_bfloat16* k_blk, const __hip_bfloat16* v_blk,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache, __hip_bfloat16* out,
    int anchor_pos, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim, hipStream_t stream,
    const int32_t* d_anchor_pos = nullptr);

void launch_dflash2_silu_mul(
    const __hip_bfloat16* g, const __hip_bfloat16* u, __hip_bfloat16* out,
    int N, hipStream_t stream);

void launch_dflash2_topk16(
    const float* logits, float* top_vals, int32_t* top_ids,
    const int32_t* draft_to_target, int M, int V, hipStream_t stream);

void launch_dflash2_select_path(
    const int32_t* d_anchor_tok, const float* top_vals, const int32_t* top_ids,
    const __hip_bfloat16* h_sel, const __hip_bfloat16* pred_cb, const __hip_bfloat16* succ_cb,
    int32_t* out_tok, int nd, int rank, hipStream_t stream,
    const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* out_q = nullptr);

void launch_dflash2_grouped_dyn_conv_batched(
    const __hip_bfloat16* x, const __hip_bfloat16* base_k, const __hip_bfloat16* dyn_k,
    __hip_bfloat16* out, int B_seq, int blk, int D, int group_size, int half_idx, hipStream_t stream,
    const __hip_bfloat16* add_res = nullptr);

void launch_dflash2_qk_norm_rope_batched(
    __hip_bfloat16* Q, __hip_bfloat16* K,
    const __hip_bfloat16* q_norm, const __hip_bfloat16* k_norm,
    const int32_t* d_anchor_pos, int B_seq, int blk, int n_heads, int n_kv_heads, int head_dim,
    float rope_theta, float eps, hipStream_t stream);

void launch_dflash2_block_attn_batched(
    const __hip_bfloat16* q_blk, const __hip_bfloat16* k_blk, const __hip_bfloat16* v_blk,
    const __hip_bfloat16* k_cache_pool, const __hip_bfloat16* v_cache_pool, __hip_bfloat16* out,
    const int32_t* d_slot_ids, const int32_t* d_anchor_pos,
    int B_seq, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim, hipStream_t stream);

void launch_dflash2_extract_draft_rows(
    const __hip_bfloat16* res, __hip_bfloat16* out,
    int B_seq, int blk, int nd, int D, hipStream_t stream);

void launch_dflash2_select_path_batched(
    const int32_t* d_anchor_toks, const float* top_vals, const int32_t* top_ids,
    const __hip_bfloat16* h_sel, const __hip_bfloat16* pred_cb, const __hip_bfloat16* succ_cb,
    int32_t* out_toks, int B_seq, int nd, int rank, hipStream_t stream,
    const DFlash2SelectParams* sel_params = nullptr, DraftTokenDist* out_q = nullptr);

void launch_vision_layernorm(
    const __hip_bfloat16* x, const __hip_bfloat16* w, const __hip_bfloat16* b,
    __hip_bfloat16* out, int S, int D, float eps, hipStream_t stream);

void launch_vision_bidir_attn(
    const __hip_bfloat16* Q, const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* out, int S, int n_heads, int head_dim, hipStream_t stream);

void launch_vision_spatial_merge(
    const __hip_bfloat16* hidden, __hip_bfloat16* merged,
    int gh, int gw, int D, hipStream_t stream);

void launch_vision_scatter_embeds(
    __hip_bfloat16* stack, const __hip_bfloat16* img_embeds,
    const int32_t* img_positions, int n_img_toks,
    int start_pos, int T, int D, hipStream_t stream);

void launch_reset_conv_states_slot(
    __hip_bfloat16* const* d_ptrs, int slot_id, int kv_dim, int D, int n_visits, hipStream_t stream);

void launch_inkling_swizzle_bf16_mfma(
    const __hip_bfloat16* w_in, __hip_bfloat16* w_out, int N, int K, hipStream_t stream);

void launch_inkling_swizzle_nvfp4_w13_mfma(
    const uint8_t* w13_in, const uint8_t* sc13_in,
    uint8_t* w13_swz, uint8_t* sc13_swz,
    int E, int inter, int D, hipStream_t stream);

void launch_inkling_swizzle_nvfp4_w2_mfma(
    const uint8_t* w2_in, const uint8_t* sc2_in,
    uint8_t* w2_swz, uint8_t* sc2_swz,
    int E, int D, int inter, hipStream_t stream);

void launch_inkling_swizzle_mxfp8_w13_mfma(
    const uint8_t* w13_in, const uint8_t* sc13_in,
    uint8_t* w13_swz, uint8_t* sc13_swz,
    int E, int inter, int D, hipStream_t stream);

void launch_inkling_swizzle_mxfp8_w2_mfma(
    const uint8_t* w2_in, const uint8_t* sc2_in,
    uint8_t* w2_swz, uint8_t* sc2_swz,
    int E, int D, int inter, hipStream_t stream);

void launch_inkling_quantize_mxfp8_to_nvfp4(
    const uint8_t* w_e4m3, const uint8_t* sc_ue8m0,
    uint8_t* w_fp4, uint8_t* sc_e4m3, float* amax_out, float* denom_out,
    int E, int N, int K, hipStream_t stream);

void launch_inkling_router_b1(
    const __hip_bfloat16* x, const __hip_bfloat16* gate_weight, const float* gate_bias,
    float* logits_scratch, int32_t* topk_ids, float* topk_weights,
    int D, int E, int K, float route_scale, hipStream_t stream,
    int32_t* d_router_done = nullptr);

void launch_inkling_router_mfma_topk_tiles(
    const __hip_bfloat16* x, const __hip_bfloat16* gate_swz, const float* gate_bias,
    float* logits_scratch, int32_t* topk_ids, float* topk_weights,
    int32_t* tok_idx, float* gammas,
    int32_t* tile_expert, int32_t* tile_m_off, int32_t* tile_m_len,
    int32_t* d_num_tiles, int32_t* inv_idx,
    int T, int D, int E, int K, int m_tile, float route_scale, hipStream_t stream,
    int32_t* d_router_done = nullptr);

void launch_inkling_moe_nvfp4_direct_mfma(
    const __hip_bfloat16* x,
    const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_swz, const uint8_t* w13_sc_swz, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_swz, const uint8_t* w2_sc_swz, const float* w2_amax, const float* w2_denom,
    __hip_bfloat16* act_bf16, __hip_bfloat16* y_exp_bf16,
    int D, int inter, float gate_cap, float up_cap, hipStream_t stream);

void launch_inkling_moe_mxfp8_direct_mfma(
    const __hip_bfloat16* x,
    const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_swz, const uint8_t* w13_sc_swz,
    const uint8_t* w2_swz, const uint8_t* w2_sc_swz,
    __hip_bfloat16* act_bf16, __hip_bfloat16* y_exp_bf16,
    int D, int inter, float gate_cap, float up_cap, hipStream_t stream);

void launch_inkling_moe_nvfp4_b1_swz(
    const __hip_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_swz, const uint8_t* w13_sc_swz, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_swz, const uint8_t* w2_sc_swz, const float* w2_amax, const float* w2_denom,
    __hip_bfloat16* act_bf16, __hip_bfloat16* out,
    int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream,
    const __hip_bfloat16* sconv_w = nullptr, __hip_bfloat16* sconv_state = nullptr,
    const __hip_bfloat16* add_a = nullptr, const __hip_bfloat16* add_b = nullptr);

void launch_inkling_moe_mxfp8_b1_swz(
    const __hip_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_swz, const uint8_t* w13_sc_swz,
    const uint8_t* w2_swz, const uint8_t* w2_sc_swz,
    __hip_bfloat16* act_bf16, __hip_bfloat16* out,
    int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream,
    const __hip_bfloat16* sconv_w = nullptr, __hip_bfloat16* sconv_state = nullptr,
    const __hip_bfloat16* add_a = nullptr, const __hip_bfloat16* add_b = nullptr);

void launch_inkling_swizzle_nvfp4_dense_mfma(
    const uint8_t* w_in, const uint8_t* sc_in,
    uint8_t* w_swz, uint8_t* sc_swz,
    int N, int K, hipStream_t stream);

void launch_inkling_nvfp4_dense_mfma(
    const __hip_bfloat16* x, const uint8_t* w_swz, const uint8_t* sc_swz,
    __hip_bfloat16* y, int M, int N, int K, hipStream_t stream,
    int y_stride = 0,
    const __hip_bfloat16* sconv_w = nullptr,
    __hip_bfloat16* sconv_state_pool = nullptr,
    const int32_t* d_slot_ids = nullptr);

void launch_inkling_nvfp4_head_mfma_fp32(
    const __hip_bfloat16* x, const uint8_t* w_swz, const uint8_t* sc_swz,
    float* y, int M, int N, int K, hipStream_t stream);

void launch_bf16_gemm_triple_mfma_gfx950(
    const __hip_bfloat16* x0, const __hip_bfloat16* w0, __hip_bfloat16* y0, int N0,
    const __hip_bfloat16* x1, const __hip_bfloat16* w1, __hip_bfloat16* y1, int N1,
    const __hip_bfloat16* x2, const __hip_bfloat16* w2, __hip_bfloat16* y2, int N2,
    int M, int K, hipStream_t stream);

void launch_inkling_quantize_bf16_to_fp8_pertensor(
    const __hip_bfloat16* src, uint8_t* dst, float* d_scale,
    int N, int N_pad, int K, hipStream_t stream);

void launch_inkling_cast_bf16_to_fp8_unit(
    const __hip_bfloat16* src, uint8_t* dst, size_t n, hipStream_t stream);

void launch_inkling_swizzle_nvfp4_w13_fp8_k128(
    const uint8_t* w13_in, const uint8_t* sc13_in,
    uint8_t* w13_k128, uint8_t* s13_k128,
    int E, int inter, int D, hipStream_t stream);

void launch_inkling_swizzle_nvfp4_w2_fp8_k128(
    const uint8_t* w2_in, const uint8_t* sc2_in,
    uint8_t* w2_k128, uint8_t* s2_k128,
    int E, int D, int inter, hipStream_t stream);

void launch_inkling_moe_nvfp4_fp8_k128_mfma(
    const uint8_t* x_fp8,
    const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_k128, const uint8_t* s13_k128, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_k128, const uint8_t* s2_k128, const float* w2_amax, const float* w2_denom,
    uint8_t* act_fp8, __hip_bfloat16* y_exp_bf16,
    int D, int inter, float gate_cap, float up_cap, hipStream_t stream);

void launch_inkling_moe_mxfp4_b1_k128(
    const uint8_t* x_fp8,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_k128, const uint8_t* s13_k128, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_k128, const uint8_t* s2_k128, const float* w2_amax, const float* w2_denom,
    uint8_t* act_fp8, __hip_bfloat16* y_exp_bf16, __hip_bfloat16* out,
    int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream,
    const __hip_bfloat16* sconv_w = nullptr, __hip_bfloat16* sconv_state = nullptr,
    const __hip_bfloat16* add_a = nullptr, const __hip_bfloat16* add_b = nullptr);

}
