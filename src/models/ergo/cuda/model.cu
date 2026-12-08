#include "models/ergo/cuda/model.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace ink {

ErgoModel::~ErgoModel() {
    tier_pool.destroy();
    for (void* p : owned_allocs) {
        if (p) cudaFree(p);
    }
    owned_allocs.clear();
    if (cublas) {
        cublasDestroy(cublas);
        cublas = nullptr;
    }
    if (stream) {
        cudaStreamDestroy(stream);
        stream = nullptr;
    }
}

void* ErgoModel::gpu_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("ErgoModel cudaMalloc failed (") +
                                 std::to_string(bytes) + " B): " + cudaGetErrorString(err));
    }
    owned_allocs.push_back(p);
    return p;
}

float* ErgoModel::upload_f32(const SafetensorsFile& st, const std::string& name) {
    const auto& meta = st.info(name);
    std::vector<uint8_t> buf(meta.nbytes);
    st.read_into(name, buf.data(), buf.size());
    float* d = static_cast<float*>(gpu_alloc(meta.nbytes));
    cudaMemcpy(d, buf.data(), meta.nbytes, cudaMemcpyHostToDevice);
    return d;
}

__nv_bfloat16* ErgoModel::upload_bf16(const SafetensorsFile& st, const std::string& name) {
    const auto& meta = st.info(name);
    std::vector<uint8_t> buf(meta.nbytes);
    st.read_into(name, buf.data(), buf.size());
    if (meta.dtype == "F32") {
        size_t n = meta.nbytes / sizeof(float);
        const float* src = reinterpret_cast<const float*>(buf.data());
        std::vector<__nv_bfloat16> bf(n);
        for (size_t i = 0; i < n; ++i) {
            bf[i] = __float2bfloat16(src[i]);
        }
        __nv_bfloat16* d = static_cast<__nv_bfloat16*>(gpu_alloc(n * sizeof(__nv_bfloat16)));
        cudaMemcpy(d, bf.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        return d;
    }
    __nv_bfloat16* d = static_cast<__nv_bfloat16*>(gpu_alloc(meta.nbytes));
    cudaMemcpy(d, buf.data(), meta.nbytes, cudaMemcpyHostToDevice);
    return d;
}

ErgoLinearWeight ErgoModel::upload_linear(const SafetensorsFile& st, const std::string& name, int rows, int cols) {
    ErgoLinearWeight w{};
    w.rows = rows;
    w.cols = cols;
    const std::string fp8_name = name + "_fp8";
    const std::string sc_name = name + "_scale";
    if (st.has(fp8_name) && st.has(sc_name)) {
        const auto& m_fp8 = st.info(fp8_name);
        std::vector<uint8_t> buf(m_fp8.nbytes);
        st.read_into(fp8_name, buf.data(), buf.size());
        w.fp8 = static_cast<uint8_t*>(gpu_alloc(m_fp8.nbytes));
        cudaMemcpy(w.fp8, buf.data(), m_fp8.nbytes, cudaMemcpyHostToDevice);
        w.scale = upload_f32(st, sc_name);
        fp8_scratch_elems = std::max(fp8_scratch_elems, (size_t)rows * (size_t)cols);
        return w;
    }
    w.bf16 = upload_bf16(st, name);
    return w;
}

void ErgoModel::gemm_bf16(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void ErgoModel::gemm_bf16_to_f32_nt(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, float* C) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasGemmEx(
        cublas,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, N,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void ErgoModel::linear_proj(int M, const __nv_bfloat16* A, const ErgoLinearWeight& W, __nv_bfloat16* C) {
    if (W.is_fp8()) {
        if (M == 1) {
            ergo_fp8_rowwise_gemv(A, W.fp8, W.scale, C, W.rows, W.cols, stream);
            return;
        }
        ergo_fp8_rowwise_dequant_bf16(W.fp8, W.scale, d_fp8_dequant_scratch, W.rows, W.cols, stream);
        gemm_bf16(M, W.rows, W.cols, A, d_fp8_dequant_scratch, C);
        return;
    }
    gemm_bf16(M, W.rows, W.cols, A, W.bf16, C);
}

void ErgoModel::load(const std::string& model_dir, int max_seq, int chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    cfg = ErgoConfig::load(model_dir + "/config.json");
    max_seq_len = std::min(max_seq, cfg.max_position_embeddings);
    max_chunk = std::max(1, chunk);
    max_batch_tokens = max_chunk;
    max_slots = std::max(1, n_slots);

    cudaStreamCreate(&stream);
    cublasCreate(&cublas);
    cublasSetStream(cublas, stream);

    SafetensorsFile st;
    st.open_dir(model_dir);

    const int D = cfg.hidden_size;
    const int V = cfg.vocab_size;
    const int QKV = (cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim;

    d_tok_embeddings = upload_bf16(st, "tok_embeddings.weight");
    d_final_norm = upload_f32(st, "norm.weight");
    lm_head = upload_linear(st, "output.weight", V, D);

    layers.resize(cfg.num_hidden_layers);
    int moe_idx = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = layers[l];
        lw.is_dense = cfg.is_dense_layer(l);
        lw.is_global_attn = cfg.is_global_attention(l);
        const std::string p = "layers." + std::to_string(l) + ".";

        lw.attn_norm = upload_f32(st, p + "attention_norm.weight");
        lw.post_attn_norm = upload_f32(st, p + "post_attention_norm.weight");
        lw.post_attn_res_scale = upload_f32(st, p + "post_attention_residual.scale");
        lw.ffn_norm = upload_f32(st, p + "ffn_norm.weight");
        lw.post_ffn_norm = upload_f32(st, p + "post_ffn_norm.weight");
        lw.post_ffn_res_scale = upload_f32(st, p + "post_ffn_residual.scale");

        lw.q_norm = upload_f32(st, p + "attention.q_norm.weight");
        lw.k_norm = upload_f32(st, p + "attention.k_norm.weight");
        lw.wqkv = upload_linear(st, p + "attention.wqkv.weight", QKV, D);
        lw.wo = upload_linear(st, p + "attention.wo.weight", D, D);

        if (lw.is_dense) {
            lw.dense_up = upload_linear(st, p + "feed_forward.up.weight", cfg.first_dense_intermediate_size, D);
            lw.dense_down = upload_linear(st, p + "feed_forward.down.weight", D, cfg.first_dense_intermediate_size);
        } else {
            lw.moe_layer_idx = moe_idx++;
            lw.gate_kernel = upload_bf16(st, p + "feed_forward.gate_kernel");
            lw.router_bias = upload_f32(st, p + "feed_forward.router_bias");
            lw.shared_up = upload_linear(st, p + "feed_forward.shared_up_proj", cfg.shared_intermediate_size, D);
            lw.shared_down = upload_linear(st, p + "feed_forward.shared_down_proj", D, cfg.shared_intermediate_size);
            lw.shared_out_norm = upload_f32(st, p + "feed_forward.shared_expert_output_norm.scale");
            lw.expert_out_norm = upload_f32(st, p + "feed_forward.expert_output_norm.scale");
        }
    }

    if (fp8_scratch_elems > 0) {
        d_fp8_dequant_scratch = static_cast<__nv_bfloat16*>(gpu_alloc(fp8_scratch_elems * sizeof(__nv_bfloat16)));
    }

    slots.resize(max_slots);
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (int s = 0; s < max_slots; ++s) {
        slots[s].k_cache.resize(cfg.num_hidden_layers, nullptr);
        slots[s].v_cache.resize(cfg.num_hidden_layers, nullptr);
        slots[s].kv_capacity.resize(cfg.num_hidden_layers, 0);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            int cap = cfg.is_global_attention(l)
                ? max_seq_len
                : std::min(max_seq_len, cfg.local_attention_window + max_chunk);
            slots[s].kv_capacity[l] = cap;
            size_t kv_bytes = (size_t)cap * (size_t)kv_dim * sizeof(__nv_bfloat16);
            slots[s].k_cache[l] = static_cast<__nv_bfloat16*>(gpu_alloc(kv_bytes));
            slots[s].v_cache[l] = static_cast<__nv_bfloat16*>(gpu_alloc(kv_bytes));
            cudaMemsetAsync(slots[s].k_cache[l], 0, kv_bytes, stream);
            cudaMemsetAsync(slots[s].v_cache[l], 0, kv_bytes, stream);
        }
    }

    d_tok_ids = static_cast<int32_t*>(gpu_alloc((size_t)max_chunk * sizeof(int32_t)));
    d_hidden = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * D * sizeof(__nv_bfloat16)));
    d_norm = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * D * sizeof(__nv_bfloat16)));
    d_qkv = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * QKV * sizeof(__nv_bfloat16)));
    d_attn_out = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * D * sizeof(__nv_bfloat16)));
    d_proj_out = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * D * sizeof(__nv_bfloat16)));
    d_ffn_inter = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * cfg.first_dense_intermediate_size * sizeof(__nv_bfloat16)));
    d_shared_inter = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_chunk * cfg.shared_intermediate_size * sizeof(__nv_bfloat16)));

    d_router_logits = static_cast<float*>(gpu_alloc((size_t)max_chunk * cfg.num_experts * sizeof(float)));
    d_topk_ids = static_cast<int32_t*>(gpu_alloc((size_t)max_chunk * cfg.num_experts_per_tok * sizeof(int32_t)));
    d_topk_wts = static_cast<float*>(gpu_alloc((size_t)max_chunk * cfg.num_experts_per_tok * sizeof(float)));
    h_topk_ids.resize((size_t)max_chunk * cfg.num_experts_per_tok);
    h_topk_wts.resize((size_t)max_chunk * cfg.num_experts_per_tok);

    d_expert_inter = static_cast<float*>(gpu_alloc((size_t)cfg.moe_intermediate_size * sizeof(float)));
    d_expert_out = static_cast<float*>(gpu_alloc((size_t)D * sizeof(float)));
    d_moe_accum = static_cast<float*>(gpu_alloc((size_t)D * sizeof(float)));
    d_logits = static_cast<__nv_bfloat16*>(gpu_alloc((size_t)V * sizeof(__nv_bfloat16)));
    d_argmax_out = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));

    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);
    size_t auto_budget = (vram_free > ((size_t)4u << 30)) ? (vram_free - ((size_t)4u << 30)) : (vram_free / 2u);
    size_t pool_budget = (vram_expert_budget_bytes > 0) ? vram_expert_budget_bytes : auto_budget;

    const auto mxfp4_layout = ErgoExpertLayout::make(ErgoExpertQuant::MXFP4, D, cfg.moe_intermediate_size);
    size_t max_blob_bytes = cfg.warpgrid_smart_quant
        ? std::max(ErgoExpertLayout::make(cfg.hot_expert_quant, D, cfg.moe_intermediate_size).total_bytes,
                   ErgoExpertLayout::make(cfg.cold_expert_quant, D, cfg.moe_intermediate_size).total_bytes)
        : mxfp4_layout.total_bytes;

    tier_pool.init(cfg.num_moe_layers(), cfg.num_experts, D, cfg.moe_intermediate_size,
                   pool_budget, max_blob_bytes, use_uva_zerocopy);

    std::vector<uint8_t> tmp_expert(max_blob_bytes);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (layers[l].is_dense) continue;
        const int ml = layers[l].moe_layer_idx;
        const std::string p = "layers." + std::to_string(l) + ".feed_forward.";
        if (st.has(p + "experts_packed") && st.has(p + "expert_quant_map") && st.has(p + "expert_offsets")) {
            std::vector<uint8_t> qmap(cfg.num_experts);
            std::vector<int64_t> offsets(cfg.num_experts + 1);
            st.read_into(p + "expert_quant_map", qmap.data(), qmap.size());
            st.read_into(p + "expert_offsets", offsets.data(), offsets.size() * sizeof(int64_t));

            std::vector<bool> to_vram(cfg.num_experts, false);
            int rem_slots = tier_pool.remaining_pinned_vram_slots();
            int per_layer_quota = std::max(0, rem_slots / std::max(1, cfg.num_moe_layers() - ml));
            for (int e = 0; e < cfg.num_experts && per_layer_quota > 0; ++e) {
                if (static_cast<ErgoExpertQuant>(qmap[e]) == cfg.hot_expert_quant) {
                    to_vram[e] = true;
                    --per_layer_quota;
                }
            }
            for (int e = 0; e < cfg.num_experts && per_layer_quota > 0; ++e) {
                if (!to_vram[e]) {
                    to_vram[e] = true;
                    --per_layer_quota;
                }
            }

            size_t ram_bytes = 0;
            for (int e = 0; e < cfg.num_experts; ++e) {
                if (!to_vram[e]) ram_bytes += (size_t)(offsets[e + 1] - offsets[e]);
            }
            uint8_t* h_pin = tier_pool.alloc_layer_pinned_buffer(ram_bytes);
            size_t ram_cur = 0;
            for (int e = 0; e < cfg.num_experts; ++e) {
                size_t off = (size_t)offsets[e];
                size_t len = (size_t)(offsets[e + 1] - offsets[e]);
                ErgoExpertQuant q = static_cast<ErgoExpertQuant>(qmap[e]);
                if (to_vram[e]) {
                    if (tmp_expert.size() < len) tmp_expert.resize(len);
                    st.read_slice(p + "experts_packed", off, tmp_expert.data(), len);
                    tier_pool.register_vram_pinned_expert(ml, e, q, tmp_expert.data(), len, stream);
                    cudaStreamSynchronize(stream);
                } else {
                    st.read_slice(p + "experts_packed", off, h_pin + ram_cur, len);
                    tier_pool.register_ram_expert(ml, e, q, h_pin + ram_cur, len);
                    ram_cur += len;
                }
            }
        } else {
            int rem_slots = tier_pool.remaining_pinned_vram_slots();
            int vram_n = std::min(cfg.num_experts, std::max(0, rem_slots / std::max(1, cfg.num_moe_layers() - ml)));
            size_t ram_bytes = (size_t)(cfg.num_experts - vram_n) * mxfp4_layout.total_bytes;
            uint8_t* h_pin = tier_pool.alloc_layer_pinned_buffer(ram_bytes);
            size_t ram_cur = 0;
            for (int e = 0; e < cfg.num_experts; ++e) {
                uint8_t* dst = (e < vram_n) ? tmp_expert.data() : (h_pin + ram_cur);
                st.read_slice(p + "up_proj", (size_t)e * mxfp4_layout.len_up_a, dst + mxfp4_layout.off_up_a, mxfp4_layout.len_up_a);
                st.read_slice(p + "up_proj_scale", (size_t)e * mxfp4_layout.len_up_sc, dst + mxfp4_layout.off_up_sc, mxfp4_layout.len_up_sc);
                st.read_slice(p + "down_proj", (size_t)e * mxfp4_layout.len_down_a, dst + mxfp4_layout.off_down_a, mxfp4_layout.len_down_a);
                st.read_slice(p + "down_proj_scale", (size_t)e * mxfp4_layout.len_down_sc, dst + mxfp4_layout.off_down_sc, mxfp4_layout.len_down_sc);
                if (e < vram_n) {
                    tier_pool.register_vram_pinned_expert(ml, e, ErgoExpertQuant::MXFP4, dst, mxfp4_layout.total_bytes, stream);
                    cudaStreamSynchronize(stream);
                } else {
                    tier_pool.register_ram_expert(ml, e, ErgoExpertQuant::MXFP4, dst, mxfp4_layout.total_bytes);
                    ram_cur += mxfp4_layout.total_bytes;
                }
            }
        }
    }

    cudaStreamSynchronize(stream);
    model_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void ErgoModel::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        size_t kv_bytes = (size_t)slots[slot_id].kv_capacity[l] * (size_t)kv_dim * sizeof(__nv_bfloat16);
        cudaMemsetAsync(slots[slot_id].k_cache[l], 0, kv_bytes, stream);
        cudaMemsetAsync(slots[slot_id].v_cache[l], 0, kv_bytes, stream);
    }
    cudaStreamSynchronize(stream);
}

void ErgoModel::forward_hidden(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    const int D = cfg.hidden_size;
    const int K = cfg.num_experts_per_tok;

    int offset = 0;
    while (offset < T) {
        int cur_T = std::min(max_chunk, T - offset);
        int cur_pos = start_pos + offset;

        cudaMemcpyAsync(d_tok_ids, h_tokens + offset, (size_t)cur_T * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        ergo_embed_lookup(d_tok_embeddings, d_tok_ids, d_hidden, cur_T, D, stream);

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[l];

            ergo_rmsnorm_f32w(d_hidden, lw.attn_norm, d_norm, cur_T, D, cfg.rms_norm_eps, stream);
            linear_proj(cur_T, d_norm, lw.wqkv, d_qkv);
            ergo_qk_norm_rope(
                d_qkv, lw.q_norm, lw.k_norm, cur_T, cur_pos,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                cfg.uses_rope(l), cfg.rope_theta, cfg.rms_norm_eps, stream);

            int win = lw.is_global_attn ? 0 : cfg.local_attention_window;
            ergo_kv_write_and_attn(
                d_qkv, slots[slot_id].k_cache[l], slots[slot_id].v_cache[l], d_attn_out,
                cur_T, cur_pos, slots[slot_id].kv_capacity[l],
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                win, cfg.attention_scale(l), stream);

            linear_proj(cur_T, d_attn_out, lw.wo, d_proj_out);
            ergo_rmsnorm_f32w(d_proj_out, lw.post_attn_norm, d_norm, cur_T, D, cfg.rms_norm_eps, stream);
            ergo_residual_scale_add(d_hidden, lw.post_attn_res_scale, d_norm, d_hidden, cur_T, D, stream);

            ergo_rmsnorm_f32w(d_hidden, lw.ffn_norm, d_norm, cur_T, D, cfg.rms_norm_eps, stream);

            if (lw.is_dense) {
                linear_proj(cur_T, d_norm, lw.dense_up, d_ffn_inter);
                ergo_relu2_inplace(d_ffn_inter, (int64_t)cur_T * cfg.first_dense_intermediate_size, stream);
                linear_proj(cur_T, d_ffn_inter, lw.dense_down, d_proj_out);
            } else {
                gemm_bf16_to_f32_nt(cur_T, cfg.num_experts, D, d_norm, lw.gate_kernel, d_router_logits);
                ergo_router_sigmoid_topk(
                    d_router_logits, lw.router_bias, d_topk_ids, d_topk_wts,
                    cur_T, cfg.num_experts, K, cfg.moe_routed_scaling_factor, stream);

                linear_proj(cur_T, d_norm, lw.shared_up, d_shared_inter);
                ergo_relu2_inplace(d_shared_inter, (int64_t)cur_T * cfg.shared_intermediate_size, stream);
                linear_proj(cur_T, d_shared_inter, lw.shared_down, d_attn_out);

                cudaMemcpyAsync(h_topk_ids.data(), d_topk_ids, (size_t)cur_T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(h_topk_wts.data(), d_topk_wts, (size_t)cur_T * K * sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);

                for (int t = 0; t < cur_T; ++t) {
                    cudaMemsetAsync(d_moe_accum, 0, (size_t)D * sizeof(float), stream);
                    const __nv_bfloat16* x_t = d_norm + (int64_t)t * D;
                    for (int k = 0; k < K; ++k) {
                        int eid = h_topk_ids[t * K + k];
                        float wt = h_topk_wts[t * K + k];
                        ErgoExpertQuant eq = ErgoExpertQuant::MXFP4;
                        const uint8_t* blob = tier_pool.acquire_expert_blob(lw.moe_layer_idx, eid, eq, stream);
                        const auto& layout = tier_pool.layout_for(eq);
                        ergo_moe_expert_up_relu2(x_t, blob, layout, d_expert_inter, stream);
                        ergo_moe_expert_down(d_expert_inter, blob, layout, d_expert_out, stream);
                        const float* e_norm = lw.expert_out_norm + (int64_t)eid * D;
                        ergo_expert_output_rmsnorm_accum(d_expert_out, e_norm, wt, d_moe_accum, D, cfg.rms_norm_eps, stream);
                    }
                    ergo_bf16_output_rmsnorm_accum(
                        d_attn_out + (int64_t)t * D,
                        lw.shared_out_norm,
                        1.0f,
                        d_moe_accum,
                        D, cfg.rms_norm_eps, stream);
                    ergo_f32_to_bf16(d_moe_accum, d_proj_out + (int64_t)t * D, D, stream);
                }
            }

            ergo_rmsnorm_f32w(d_proj_out, lw.post_ffn_norm, d_norm, cur_T, D, cfg.rms_norm_eps, stream);
            ergo_residual_scale_add(d_hidden, lw.post_ffn_res_scale, d_norm, d_hidden, cur_T, D, stream);
        }
        offset += cur_T;
    }

    int last_row = (T - 1) % max_chunk;
    ergo_rmsnorm_f32w(d_hidden + (int64_t)last_row * D, d_final_norm, d_norm, 1, D, cfg.rms_norm_eps, stream);
    linear_proj(1, d_norm, lm_head, d_logits);
}

int32_t ErgoModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    forward_hidden(h_tokens, T, start_pos, slot_id);
    ergo_argmax_bf16(d_logits, d_argmax_out, cfg.vocab_size, stream);
    int32_t tok = 0;
    cudaMemcpyAsync(&tok, d_argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    return tok;
}

void ErgoModel::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    forward_hidden(h_tokens, T, start_pos, slot_id);
    std::vector<__nv_bfloat16> bf(cfg.vocab_size);
    cudaMemcpyAsync(bf.data(), d_logits, (size_t)cfg.vocab_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    h_logits.resize(cfg.vocab_size);
    for (int i = 0; i < cfg.vocab_size; ++i) {
        h_logits[i] = __bfloat162float(bf[i]);
    }
}

void ErgoModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens)
{
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
    }
}

void ErgoModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, std::vector<float>& h_logits_flat)
{
    h_logits_flat.resize((size_t)B * cfg.vocab_size);
    std::vector<float> row;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots[b]);
        std::memcpy(h_logits_flat.data() + (size_t)b * cfg.vocab_size, row.data(), (size_t)cfg.vocab_size * sizeof(float));
    }
}

void ErgoModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps, const DryRepetitionTracker* const* dry_trackers)
{
    std::vector<float> row;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots[b]);
        int32_t bias_tok = -1;
        float bias_val = 0.0f;
        if (think_trackers && think_trackers[b]) {
            bias_tok = think_trackers[b]->end_message_id;
            bias_val = think_trackers[b]->end_message_bias();
        }
        std::vector<std::pair<int32_t, float>> dry_pen;
        const std::vector<std::pair<int32_t, float>>* dry_ptr = nullptr;
        if (dry_trackers && dry_trackers[b] && dry_trackers[b]->enabled()) {
            dry_trackers[b]->compute_penalties(nullptr, 0, dry_pen);
            if (!dry_pen.empty()) dry_ptr = &dry_pen;
        }
        int tk = top_ks ? top_ks[b] : 0;
        float mp = min_ps ? min_ps[b] : 0.0f;
        h_out_tokens[b] = sample_token(
            row, temps[b], top_ps[b], *rngs[b], 0.0f, bias_tok, bias_val, tk, mp, dry_ptr);
    }
}

void ErgoModel::fill_runtime_profile(RuntimeProfile& p) const {
    p.kv_format = "BF16 (3:1 SWA-512 + NoPE)";
    p.kv_compression_ratio = 4.0;
    p.kv_bytes_per_token = (double)(cfg.num_global_layers() * 2 * cfg.num_key_value_heads * cfg.head_dim * 2);
    p.kv_total_mib = (double)cfg.kv_cache_bytes_for(max_seq_len, max_slots, false) / (1024.0 * 1024.0);
    p.weight_format = cfg.warpgrid_smart_quant
        ? (cfg.dense_quant + "+" + ergo_expert_quant_name(cfg.hot_expert_quant) + "/" + ergo_expert_quant_name(cfg.cold_expert_quant))
        : cfg.quant_method;
    p.model_load_s = model_load_s;
    p.hybrid_moe = true;
    p.vram_expert_slots = tier_pool.num_vram_slots();
    p.total_experts = cfg.num_moe_layers() * cfg.num_experts;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        p.gpu_name = prop.name;
        p.vram_total_mib = (double)prop.totalGlobalMem / (1024.0 * 1024.0);
    }
}

}
