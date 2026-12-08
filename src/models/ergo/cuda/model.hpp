#pragma once
#include "models/ergo/config.hpp"
#include "models/ergo/cuda/kernels.cuh"
#include "models/ergo/cuda/tier_pool.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "runtime_profile.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace ink {

struct ErgoLinearWeight {
    __nv_bfloat16* bf16 = nullptr;
    uint8_t* fp8 = nullptr;
    float* scale = nullptr;
    int rows = 0;
    int cols = 0;
    bool is_fp8() const { return fp8 != nullptr && scale != nullptr; }
};

struct ErgoLayerWeights {
    bool is_dense = false;
    bool is_global_attn = false;
    int moe_layer_idx = -1;

    float* attn_norm = nullptr;
    float* post_attn_norm = nullptr;
    float* post_attn_res_scale = nullptr;
    float* ffn_norm = nullptr;
    float* post_ffn_norm = nullptr;
    float* post_ffn_res_scale = nullptr;

    float* q_norm = nullptr;
    float* k_norm = nullptr;
    ErgoLinearWeight wqkv;
    ErgoLinearWeight wo;

    ErgoLinearWeight dense_up;
    ErgoLinearWeight dense_down;

    __nv_bfloat16* gate_kernel = nullptr;
    float* router_bias = nullptr;
    ErgoLinearWeight shared_up;
    ErgoLinearWeight shared_down;
    float* shared_out_norm = nullptr;
    float* expert_out_norm = nullptr;
};

struct ErgoSlotState {
    std::vector<__nv_bfloat16*> k_cache;
    std::vector<__nv_bfloat16*> v_cache;
    std::vector<int> kv_capacity;
};

class ErgoModel {
public:
    ErgoConfig cfg;
    int max_seq_len = 32768;
    int max_chunk = 512;
    int max_batch_tokens = 512;
    int max_slots = 1;
    int num_snapshots = 0;
    int num_kv_blocks = 0;
    int draft_k = 0;
    int tp_size = 1;
    std::string dflash2_dir;
    size_t vram_expert_budget_bytes = 0;
    bool use_uva_zerocopy = false;
    double model_load_s = 0.0;

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    __nv_bfloat16* d_tok_embeddings = nullptr;
    float* d_final_norm = nullptr;
    ErgoLinearWeight lm_head;

    std::vector<ErgoLayerWeights> layers;
    std::vector<ErgoSlotState> slots;
    ErgoTierPool tier_pool;

    std::vector<void*> owned_allocs;

    int32_t* d_tok_ids = nullptr;
    __nv_bfloat16* d_hidden = nullptr;
    __nv_bfloat16* d_norm = nullptr;
    __nv_bfloat16* d_qkv = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    __nv_bfloat16* d_proj_out = nullptr;
    __nv_bfloat16* d_ffn_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    __nv_bfloat16* d_fp8_dequant_scratch = nullptr;
    size_t fp8_scratch_elems = 0;

    float* d_router_logits = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_wts = nullptr;
    std::vector<int32_t> h_topk_ids;
    std::vector<float> h_topk_wts;

    float* d_expert_inter = nullptr;
    float* d_expert_out = nullptr;
    float* d_moe_accum = nullptr;
    __nv_bfloat16* d_logits = nullptr;
    int32_t* d_argmax_out = nullptr;

    ~ErgoModel();

    void load(const std::string& model_dir, int max_seq = 32768, int chunk = 512, int n_slots = 1);
    void reset_cache(int slot_id = 0);

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0);
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0);

    void forward_batch_decode_greedy(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, int32_t* h_out_tokens);
    void forward_batch_decode_logits(const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
                                     int B, std::vector<float>& h_logits_flat);
    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    bool has_vision() const { return false; }
    bool ssd_cache_enabled() const { return false; }
    bool supports_ragged_prefill() const { return false; }
    int max_dspark_slots() const { return 0; }
    int dspark_swa_window() const { return 0; }
    int effective_batch_draft_k(int, int, bool = false) const { return 0; }
    void fill_runtime_profile(RuntimeProfile& p) const;

    template <typename... Args> void clear_slot_vision(Args&&...) {}
    template <typename... Args> void prepare_slot_vision(Args&&...) {}
    template <typename... Args> void set_slot_block_table(Args&&...) {}
    void set_common_prefix_pages(int) {}
    template <typename... Args> void save_boundary_snapshot(Args&&...) {}
    template <typename... Args> void restore_boundary_snapshot(Args&&...) {}
    template <typename... Args> bool export_prefix_to_ssd(Args&&...) { return false; }
    template <typename... Args> bool import_prefix_from_ssd(Args&&...) { return false; }
    template <typename... Args> void commit_dspark_context(Args&&...) {}
    template <typename... Args> void commit_dspark_context_batch(Args&&...) {}
    template <typename... Args> void draft_tokens(Args&&...) {}
    template <typename... Args> void draft_tokens_batch(Args&&...) {}
    template <typename... Args> void forward_verify_greedy(Args&&...) {}
    template <typename... Args> void forward_batch_verify_greedy(Args&&...) {}
    template <typename... Args> SpecVerifyResult forward_verify_sampled(Args&&...) { return {}; }
    template <typename... Args> void forward_batch_verify_sampled(Args&&...) {}
    template <typename... Args> void rollback_conv_states(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}

private:
    void* gpu_alloc(size_t bytes);
    float* upload_f32(const SafetensorsFile& st, const std::string& name);
    __nv_bfloat16* upload_bf16(const SafetensorsFile& st, const std::string& name);
    ErgoLinearWeight upload_linear(const SafetensorsFile& st, const std::string& name, int rows, int cols);
    void gemm_bf16(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C);
    void gemm_bf16_to_f32_nt(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, float* C);
    void linear_proj(int M, const __nv_bfloat16* A, const ErgoLinearWeight& W, __nv_bfloat16* C);
    void forward_hidden(const int32_t* h_tokens, int T, int start_pos, int slot_id);
};

}
