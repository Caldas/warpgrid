#pragma once
#include "json.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ink {

enum class Qwen4LoopMode {
    Off = 0,
    Auto = 1,
    T1 = 2,
    T2 = 3,
    T3 = 4,
};

inline const char* qwen4_loop_mode_str(Qwen4LoopMode m) {
    switch (m) {
        case Qwen4LoopMode::Off:  return "off";
        case Qwen4LoopMode::Auto: return "auto";
        case Qwen4LoopMode::T1:   return "t1";
        case Qwen4LoopMode::T2:   return "t2";
        case Qwen4LoopMode::T3:   return "t3";
    }
    return "off";
}

inline Qwen4LoopMode parse_qwen4_loop_mode(const std::string& raw) {
    std::string s = raw;
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (s.empty() || s == "auto") return Qwen4LoopMode::Auto;
    if (s == "t1" || s == "1") return Qwen4LoopMode::T1;
    if (s == "t2" || s == "2") return Qwen4LoopMode::T2;
    if (s == "t3" || s == "3") return Qwen4LoopMode::T3;
    if (s == "off" || s == "none" || s == "0") return Qwen4LoopMode::Off;
    throw std::runtime_error("Invalid --loop-mode '" + raw + "' (expected auto|t1|t2|t3)");
}

struct Qwen4LoopConfig {
    int core_start = 12;
    int core_end = 28;
    int num_passes = 3;
    int max_trained_passes = 3;
    int hc_count = 4;
    int hidden_size = 2048;
    int entry_rank = 128;
    int mixer_rank = 128;
    bool per_pass_conditioning = true;
    bool delta_rms_match = true;
    std::string s_hat_mode = "rms_match"; // "rms_match" | "mul_ref_rms"
    std::vector<int> mixer_layers = {15, 19, 23, 27};
    float tau_p1 = 2.536153f;
    float tau_p2 = 2.607781f;
    float rms_eps = 1e-6f;
    float loop_cd_omega = 0.0f;

    int stream_dim() const { return hc_count * hidden_size; }
    int max_trained_slot() const { return std::max(0, max_trained_passes - 2); }
    int mixer_index_for_layer(int layer_idx) const {
        for (size_t i = 0; i < mixer_layers.size(); ++i) {
            if (mixer_layers[i] == layer_idx) return static_cast<int>(i);
        }
        return -1;
    }
};

struct Qwen4LoopStats {
    uint64_t tokens = 0;
    uint64_t passes_sum = 0;
    uint64_t p1 = 0;
    uint64_t p2 = 0;
    uint64_t p3 = 0;

    void reset() {
        tokens = passes_sum = p1 = p2 = p3 = 0;
    }

    void record(int depth) {
        ++tokens;
        passes_sum += static_cast<uint64_t>(depth);
        if (depth <= 1) ++p1;
        else if (depth == 2) ++p2;
        else ++p3;
    }

    double t_bar() const {
        return tokens > 0 ? static_cast<double>(passes_sum) / static_cast<double>(tokens) : 0.0;
    }

    void print_summary(const char* tag) const {
        if (tokens == 0) return;
        double dtok = static_cast<double>(tokens);
        std::fprintf(stderr,
                     "[%s] Loop stats: tokens=%llu T_bar=%.4f | T=1: %llu (%.1f%%) T=2: %llu (%.1f%%) T=3: %llu (%.1f%%)\n",
                     tag,
                     (unsigned long long)tokens,
                     t_bar(),
                     (unsigned long long)p1, 100.0 * static_cast<double>(p1) / dtok,
                     (unsigned long long)p2, 100.0 * static_cast<double>(p2) / dtok,
                     (unsigned long long)p3, 100.0 * static_cast<double>(p3) / dtok);
    }
};

struct Qwen4LoopSidecarHost {
    bool loaded = false;
    Qwen4LoopConfig cfg;
    Qwen4LoopMode mode = Qwen4LoopMode::Off;
    int effective_passes = 1; // 1 for t1, 2 for t2, 3 for t3/auto
    bool adaptive = false;    // true iff mode == Auto && effective_passes == 3
    std::string ckpt_path;

    // Shared across passes (p = 1..effective_passes-1)
    std::vector<float> entry_norm_s_w; // [hc_count * hidden_size], pre-folded (1 + w)
    std::vector<float> entry_norm_a_w; // [hc_count * hidden_size], pre-folded (1 + w)
    std::vector<uint16_t> entry_a_bf16; // [entry_rank, 2 * stream_dim] row-major
    std::vector<uint16_t> entry_b_bf16; // [stream_dim, entry_rank] row-major

    // Per extra pass p_idx = 0..(effective_passes - 2)
    std::vector<std::vector<float>> entry_gs_tanh; // [n_extra][stream_dim]
    std::vector<std::vector<float>> entry_gm_eff;  // [n_extra][stream_dim]

    // Per mixer layer m = 0..mixer_layers.size()-1
    std::vector<std::vector<float>> mixer_norm_w;     // [M][stream_dim], pre-folded (1 + w)
    std::vector<std::vector<uint16_t>> mixer_a_bf16;  // [M][mixer_rank, stream_dim]
    std::vector<std::vector<uint16_t>> mixer_b_bf16;  // [M][stream_dim, mixer_rank]
    std::vector<std::vector<std::vector<float>>> mixer_g_eff;  // [n_extra][M][stream_dim]
    std::vector<std::vector<std::vector<float>>> mixer_dk_eff; // [n_extra][M][stream_dim]

    bool active() const { return loaded && effective_passes > 1; }

    static float bf16_to_f32(uint16_t b) {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    }

    static uint16_t f32_to_bf16(float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(float));
        uint32_t lsb = (u >> 16) & 1u;
        uint32_t rounding_bias = 0x7FFFu + lsb;
        return static_cast<uint16_t>((u + rounding_bias) >> 16);
    }

    static int clamp_slot(int idx, int n_slots, int max_trained_slot) {
        if (n_slots <= 0) return 0;
        int cap = std::min(n_slots - 1, max_trained_slot);
        return std::max(0, std::min(idx, cap));
    }

    static std::pair<std::string, std::string> resolve_paths(const std::string& spec) {
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path p(spec);
        if (fs::is_regular_file(p, ec)) {
            fs::path mp = p;
            mp.replace_extension(".json");
            return {p.string(), fs::is_regular_file(mp, ec) ? mp.string() : std::string()};
        }
        if (fs::is_directory(p, ec)) {
            fs::path cand = p / "loop_sidecar.safetensors";
            if (!fs::is_regular_file(cand, ec)) cand = p / "ckpt_final.safetensors";
            if (!fs::is_regular_file(cand, ec)) {
                std::vector<fs::path> sfs;
                for (const auto& entry : fs::directory_iterator(p, ec)) {
                    if (entry.is_regular_file(ec) && entry.path().extension() == ".safetensors") {
                        sfs.push_back(entry.path());
                    }
                }
                std::sort(sfs.begin(), sfs.end());
                if (sfs.size() == 1) cand = sfs[0];
            }
            if (!fs::is_regular_file(cand, ec)) {
                throw std::runtime_error("No loop_sidecar.safetensors found in directory: " + spec);
            }
            fs::path mp = cand;
            mp.replace_extension(".json");
            return {cand.string(), fs::is_regular_file(mp, ec) ? mp.string() : std::string()};
        }
        throw std::runtime_error("Loop sidecar path does not exist: " + spec);
    }

    static std::vector<float> read_tensor_f32(const SafetensorsFile& st, const std::string& name) {
        const auto& m = st.info(name);
        size_t numel = 1;
        for (int64_t d : m.shape) numel *= static_cast<size_t>(d);
        std::vector<float> out(numel);
        if (m.dtype == "F32") {
            st.read_slice(name, 0, out.data(), numel * sizeof(float));
        } else if (m.dtype == "BF16") {
            std::vector<uint16_t> tmp(numel);
            st.read_slice(name, 0, tmp.data(), numel * sizeof(uint16_t));
            for (size_t i = 0; i < numel; ++i) out[i] = bf16_to_f32(tmp[i]);
        } else {
            throw std::runtime_error("Unsupported loop sidecar tensor dtype " + m.dtype + " for " + name);
        }
        return out;
    }

    static std::vector<uint16_t> read_tensor_bf16(const SafetensorsFile& st, const std::string& name) {
        const auto& m = st.info(name);
        size_t numel = 1;
        for (int64_t d : m.shape) numel *= static_cast<size_t>(d);
        std::vector<uint16_t> out(numel);
        if (m.dtype == "BF16") {
            st.read_slice(name, 0, out.data(), numel * sizeof(uint16_t));
        } else if (m.dtype == "F32") {
            std::vector<float> tmp(numel);
            st.read_slice(name, 0, tmp.data(), numel * sizeof(float));
            for (size_t i = 0; i < numel; ++i) out[i] = f32_to_bf16(tmp[i]);
        } else {
            throw std::runtime_error("Unsupported loop sidecar tensor dtype " + m.dtype + " for " + name);
        }
        return out;
    }

    void load(const std::string& spec, const std::string& mode_str,
              int model_hc_count, int model_hidden_size, int model_num_layers = 40) {
        loaded = false;
        mode = parse_qwen4_loop_mode(mode_str);
        if (spec.empty() || mode == Qwen4LoopMode::Off) {
            mode = Qwen4LoopMode::Off;
            effective_passes = 1;
            adaptive = false;
            return;
        }

        auto [sf_path, json_path] = resolve_paths(spec);
        ckpt_path = sf_path;
        cfg = Qwen4LoopConfig{};

        if (!json_path.empty()) {
            std::ifstream jf(json_path);
            if (!jf) throw std::runtime_error("Failed to open loop sidecar JSON: " + json_path);
            std::stringstream ss;
            ss << jf.rdbuf();
            auto root = json::parse(ss.str());
            const auto& lc = root.contains("loop_config") ? root["loop_config"] : root;
            if (lc.contains("core_start")) cfg.core_start = lc["core_start"].as_int(cfg.core_start);
            if (lc.contains("core_end")) cfg.core_end = lc["core_end"].as_int(cfg.core_end);
            if (lc.contains("num_passes")) cfg.num_passes = lc["num_passes"].as_int(cfg.num_passes);
            if (lc.contains("max_trained_passes")) {
                cfg.max_trained_passes = lc["max_trained_passes"].as_int(cfg.max_trained_passes);
            } else if (root.contains("T_max")) {
                cfg.max_trained_passes = root["T_max"].as_int(cfg.max_trained_passes);
            }
            if (lc.contains("hc_count")) cfg.hc_count = lc["hc_count"].as_int(cfg.hc_count);
            if (lc.contains("hidden_size")) cfg.hidden_size = lc["hidden_size"].as_int(cfg.hidden_size);
            if (lc.contains("entry_rank")) cfg.entry_rank = lc["entry_rank"].as_int(cfg.entry_rank);
            if (lc.contains("mixer_rank")) cfg.mixer_rank = lc["mixer_rank"].as_int(cfg.mixer_rank);
            if (lc.contains("per_pass_conditioning")) {
                cfg.per_pass_conditioning = lc["per_pass_conditioning"].as_bool(cfg.per_pass_conditioning);
            }
            if (lc.contains("delta_rms_match")) {
                cfg.delta_rms_match = lc["delta_rms_match"].as_bool(cfg.delta_rms_match);
            }
            if (lc.contains("s_hat_mode") && lc["s_hat_mode"].is_string()) {
                cfg.s_hat_mode = lc["s_hat_mode"].as_str();
            }
            if (lc.contains("mixer_layers") && lc["mixer_layers"].is_array()) {
                cfg.mixer_layers.clear();
                for (const auto& x : lc["mixer_layers"].arr) {
                    cfg.mixer_layers.push_back(x.as_int());
                }
                std::sort(cfg.mixer_layers.begin(), cfg.mixer_layers.end());
            }
            if (lc.contains("tau_p1")) cfg.tau_p1 = static_cast<float>(lc["tau_p1"].as_double(cfg.tau_p1));
            if (lc.contains("tau_p2")) cfg.tau_p2 = static_cast<float>(lc["tau_p2"].as_double(cfg.tau_p2));
            if (lc.contains("loop_cd_omega")) {
                cfg.loop_cd_omega = static_cast<float>(lc["loop_cd_omega"].as_double(0.0));
            }
        }

        if (cfg.hc_count != model_hc_count || cfg.hidden_size != model_hidden_size) {
            throw std::runtime_error("Loop sidecar dims mismatch model (sidecar hc=" +
                                     std::to_string(cfg.hc_count) + " H=" + std::to_string(cfg.hidden_size) +
                                     " vs model hc=" + std::to_string(model_hc_count) +
                                     " H=" + std::to_string(model_hidden_size) + ")");
        }
        if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > model_num_layers) {
            throw std::runtime_error("Invalid loop sidecar core range [" +
                                     std::to_string(cfg.core_start) + ", " + std::to_string(cfg.core_end) + ")");
        }
        if (cfg.s_hat_mode != "rms_match" && cfg.s_hat_mode != "mul_ref_rms") {
            throw std::runtime_error("Unsupported loop sidecar s_hat_mode: " + cfg.s_hat_mode);
        }

        switch (mode) {
            case Qwen4LoopMode::T1:   effective_passes = 1; adaptive = false; break;
            case Qwen4LoopMode::T2:   effective_passes = std::min(2, cfg.num_passes); adaptive = false; break;
            case Qwen4LoopMode::T3:   effective_passes = std::min(3, cfg.num_passes); adaptive = false; break;
            case Qwen4LoopMode::Auto: effective_passes = std::min(3, cfg.num_passes); adaptive = (effective_passes == 3); break;
            case Qwen4LoopMode::Off:  effective_passes = 1; adaptive = false; break;
        }

        SafetensorsFile st;
        st.open(sf_path);

        // Check if checkpoint uses raw core_steps.* schema (needs -1.0 before 1+w, matching _normalize_vllm_ckpt_tensors)
        bool has_core_steps_schema = false;
        if (!cfg.mixer_layers.empty()) {
            int rel = cfg.mixer_layers[0] - cfg.core_start;
            has_core_steps_schema = st.has("core_steps." + std::to_string(rel) + ".mixer.norm.weight");
        }

        const size_t SD = static_cast<size_t>(cfg.stream_dim());
        const size_t ER = static_cast<size_t>(cfg.entry_rank);
        const size_t MR = static_cast<size_t>(cfg.mixer_rank);

        auto load_norm_one_plus = [&](const std::string& key) -> std::vector<float> {
            auto w = read_tensor_f32(st, key);
            if (w.size() != SD) {
                throw std::runtime_error("Unexpected norm weight size for " + key);
            }
            if (!has_core_steps_schema) {
                for (float& v : w) v = 1.0f + v;
            }
            // Note: for core_steps.* schema, _normalize_vllm_ckpt_tensors subtracts 1.0 and
            // GroupedOnePlusRMSNorm adds 1.0 back, so net weight is w itself!
            return w;
        };

        entry_norm_s_w = load_norm_one_plus("workspace_entry.norm_s.weight");
        entry_norm_a_w = load_norm_one_plus("workspace_entry.norm_a.weight");
        entry_a_bf16 = read_tensor_bf16(st, "workspace_entry.entry_a");
        entry_b_bf16 = read_tensor_bf16(st, "workspace_entry.entry_b");
        if (entry_a_bf16.size() != ER * 2 * SD || entry_b_bf16.size() != SD * ER) {
            throw std::runtime_error("Unexpected workspace_entry projection shape");
        }

        const int n_extra = std::max(1, effective_passes - 1);
        auto gs_base = read_tensor_f32(st, "workspace_entry.g_state_base");
        auto gm_base = read_tensor_f32(st, "workspace_entry.g_mix_base");
        bool has_entry_pp = cfg.per_pass_conditioning && st.has("workspace_entry.g_state_pass");
        std::vector<float> gs_pass, gs_rem, gm_pass, gm_rem;
        int entry_ns = 0;
        if (has_entry_pp) {
            entry_ns = static_cast<int>(st.info("workspace_entry.g_state_pass").shape[0]);
            gs_pass = read_tensor_f32(st, "workspace_entry.g_state_pass");
            gs_rem  = read_tensor_f32(st, "workspace_entry.g_state_rem");
            gm_pass = read_tensor_f32(st, "workspace_entry.g_mix_pass");
            gm_rem  = read_tensor_f32(st, "workspace_entry.g_mix_rem");
        }

        entry_gs_tanh.assign(n_extra, std::vector<float>(SD));
        entry_gm_eff.assign(n_extra, std::vector<float>(SD));
        for (int p = 1; p <= n_extra; ++p) {
            int p_idx = p - 1;
            int rem_idx = std::max(0, (effective_passes - 1) - p);
            int pi = has_entry_pp ? clamp_slot(p_idx, entry_ns, cfg.max_trained_slot()) : 0;
            int ri = has_entry_pp ? clamp_slot(rem_idx, entry_ns, cfg.max_trained_slot()) : 0;
            for (size_t i = 0; i < SD; ++i) {
                float gs = gs_base[i];
                float gm = gm_base[i];
                if (has_entry_pp) {
                    gs += gs_pass[static_cast<size_t>(pi) * SD + i] + gs_rem[static_cast<size_t>(ri) * SD + i];
                    gm += gm_pass[static_cast<size_t>(pi) * SD + i] + gm_rem[static_cast<size_t>(ri) * SD + i];
                }
                entry_gs_tanh[p_idx][i] = std::tanh(gs);
                entry_gm_eff[p_idx][i] = cfg.delta_rms_match ? std::tanh(gm) : gm;
            }
        }

        const size_t M = cfg.mixer_layers.size();
        mixer_norm_w.resize(M);
        mixer_a_bf16.resize(M);
        mixer_b_bf16.resize(M);
        mixer_g_eff.assign(n_extra, std::vector<std::vector<float>>(M, std::vector<float>(SD)));
        mixer_dk_eff.assign(n_extra, std::vector<std::vector<float>>(M, std::vector<float>(SD)));

        for (size_t m = 0; m < M; ++m) {
            int lid = cfg.mixer_layers[m];
            std::string pfx = has_core_steps_schema
                ? ("core_steps." + std::to_string(lid - cfg.core_start) + ".mixer.")
                : ("cross_pass_mixers." + std::to_string(lid) + ".");
            mixer_norm_w[m] = load_norm_one_plus(pfx + "norm.weight");
            mixer_a_bf16[m] = read_tensor_bf16(st, pfx + "mix_a");
            mixer_b_bf16[m] = read_tensor_bf16(st, pfx + "mix_b");
            if (mixer_a_bf16[m].size() != MR * SD || mixer_b_bf16[m].size() != SD * MR) {
                throw std::runtime_error("Unexpected cross_pass_mixer projection shape at layer " + std::to_string(lid));
            }
            auto g_base = read_tensor_f32(st, pfx + "gamma");
            auto dk_base = read_tensor_f32(st, pfx + "delta_kappa");
            bool has_m_pp = cfg.per_pass_conditioning && st.has(pfx + "gamma_pass");
            std::vector<float> g_pass, g_rem, dk_pass, dk_rem;
            int m_ns = 0;
            if (has_m_pp) {
                m_ns = static_cast<int>(st.info(pfx + "gamma_pass").shape[0]);
                g_pass  = read_tensor_f32(st, pfx + "gamma_pass");
                g_rem   = read_tensor_f32(st, pfx + "gamma_rem");
                dk_pass = read_tensor_f32(st, pfx + "dkappa_pass");
                dk_rem  = read_tensor_f32(st, pfx + "dkappa_rem");
            }
            for (int p = 1; p <= n_extra; ++p) {
                int p_idx = p - 1;
                int rem_idx = std::max(0, (effective_passes - 1) - p);
                int pi = has_m_pp ? clamp_slot(p_idx, m_ns, cfg.max_trained_slot()) : 0;
                int ri = has_m_pp ? clamp_slot(rem_idx, m_ns, cfg.max_trained_slot()) : 0;
                for (size_t i = 0; i < SD; ++i) {
                    float g = g_base[i];
                    float dk = dk_base[i];
                    if (has_m_pp) {
                        g  += g_pass[static_cast<size_t>(pi) * SD + i]  + g_rem[static_cast<size_t>(ri) * SD + i];
                        dk += dk_pass[static_cast<size_t>(pi) * SD + i] + dk_rem[static_cast<size_t>(ri) * SD + i];
                    }
                    mixer_g_eff[p_idx][m][i]  = cfg.delta_rms_match ? std::tanh(g)  : g;
                    mixer_dk_eff[p_idx][m][i] = cfg.delta_rms_match ? std::tanh(dk) : dk;
                }
            }
        }

        loaded = true;
    }

    // ---- CPU reference math (for exact unit tests) ----
    static float hc_syndrome_l27_cpu(const float* h, int hc = 4, int H = 2048) {
        std::vector<float> s_vec(static_cast<size_t>(H), 0.0f);
        for (int c = 0; c < hc; ++c) {
            const float* xc = h + static_cast<size_t>(c) * H;
            double sq = 0.0;
            for (int d = 0; d < H; ++d) sq += static_cast<double>(xc[d]) * static_cast<double>(xc[d]);
            float inv = 1.0f / (static_cast<float>(std::sqrt(sq)) + 1e-8f);
            for (int d = 0; d < H; ++d) s_vec[d] += xc[d] * inv;
        }
        double sum_sq = 0.0;
        for (int d = 0; d < H; ++d) sum_sq += static_cast<double>(s_vec[d]) * static_cast<double>(s_vec[d]);
        return static_cast<float>(hc) - static_cast<float>(sum_sq) / static_cast<float>(hc);
    }

    void entry_forward_cpu(const float* anchor, const float* s_prev, int p_idx, float* out) const {
        const int hc = cfg.hc_count;
        const int H = cfg.hidden_size;
        const int SD = hc * H;
        const int R = cfg.entry_rank;
        const float eps = cfg.rms_eps;

        std::vector<float> ns(SD), na(SD), s_hat(SD), af_rms(hc);
        for (int c = 0; c < hc; ++c) {
            double sq_s = 0.0, sq_a = 0.0;
            for (int d = 0; d < H; ++d) {
                float sv = s_prev[c * H + d];
                float av = anchor[c * H + d];
                sq_s += sv * sv;
                sq_a += av * av;
            }
            float inv_s = 1.0f / std::sqrt(static_cast<float>(sq_s / H) + eps);
            float inv_a = 1.0f / std::sqrt(static_cast<float>(sq_a / H) + eps);
            af_rms[c] = std::sqrt(static_cast<float>(sq_a / H) + eps);
            double sq_ns = 0.0;
            for (int d = 0; d < H; ++d) {
                int idx = c * H + d;
                ns[idx] = s_prev[idx] * inv_s * entry_norm_s_w[idx];
                na[idx] = anchor[idx] * inv_a * entry_norm_a_w[idx];
                sq_ns += ns[idx] * ns[idx];
            }
            float ns_rms = std::sqrt(static_cast<float>(sq_ns / H) + eps);
            float s_scale = (cfg.s_hat_mode == "mul_ref_rms") ? af_rms[c] : (af_rms[c] / ns_rms);
            for (int d = 0; d < H; ++d) s_hat[c * H + d] = ns[c * H + d] * s_scale;
        }

        std::vector<float> mid(R, 0.0f);
        for (int r = 0; r < R; ++r) {
            const uint16_t* row = entry_a_bf16.data() + static_cast<size_t>(r) * (2 * SD);
            float acc = 0.0f;
            for (int i = 0; i < SD; ++i) acc += ns[i] * bf16_to_f32(row[i]);
            for (int i = 0; i < SD; ++i) acc += na[i] * bf16_to_f32(row[SD + i]);
            mid[r] = acc;
        }

        std::vector<float> delta(SD, 0.0f);
        for (int i = 0; i < SD; ++i) {
            const uint16_t* row = entry_b_bf16.data() + static_cast<size_t>(i) * R;
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) acc += mid[r] * bf16_to_f32(row[r]);
            delta[i] = acc;
        }

        for (int c = 0; c < hc; ++c) {
            float d_scale = 1.0f;
            if (cfg.delta_rms_match) {
                double sq_d = 0.0;
                for (int d = 0; d < H; ++d) sq_d += delta[c * H + d] * delta[c * H + d];
                float d_rms = std::sqrt(static_cast<float>(sq_d / H) + eps);
                d_scale = af_rms[c] / d_rms;
            }
            for (int d = 0; d < H; ++d) {
                int idx = c * H + d;
                float av = anchor[idx];
                out[idx] = av + entry_gs_tanh[p_idx][idx] * (s_hat[idx] - av)
                         + entry_gm_eff[p_idx][idx] * (delta[idx] * d_scale);
            }
        }
    }

    void mixer_forward_cpu(const float* x, const float* m_prev, int m_idx, int p_idx, float* out) const {
        const int hc = cfg.hc_count;
        const int H = cfg.hidden_size;
        const int SD = hc * H;
        const int R = cfg.mixer_rank;
        const float eps = cfg.rms_eps;

        std::vector<float> u(SD);
        for (int c = 0; c < hc; ++c) {
            double sq_m = 0.0;
            for (int d = 0; d < H; ++d) sq_m += m_prev[c * H + d] * m_prev[c * H + d];
            float inv_m = 1.0f / std::sqrt(static_cast<float>(sq_m / H) + eps);
            for (int d = 0; d < H; ++d) {
                int idx = c * H + d;
                u[idx] = m_prev[idx] * inv_m * mixer_norm_w[m_idx][idx];
            }
        }

        std::vector<float> mid(R, 0.0f);
        for (int r = 0; r < R; ++r) {
            const uint16_t* row = mixer_a_bf16[m_idx].data() + static_cast<size_t>(r) * SD;
            float acc = 0.0f;
            for (int i = 0; i < SD; ++i) acc += u[i] * bf16_to_f32(row[i]);
            mid[r] = acc;
        }

        std::vector<float> delta(SD, 0.0f);
        for (int i = 0; i < SD; ++i) {
            const uint16_t* row = mixer_b_bf16[m_idx].data() + static_cast<size_t>(i) * R;
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) acc += mid[r] * bf16_to_f32(row[r]);
            delta[i] = acc;
        }

        for (int c = 0; c < hc; ++c) {
            float d_scale = 1.0f;
            if (cfg.delta_rms_match) {
                double sq_x = 0.0, sq_d = 0.0;
                for (int d = 0; d < H; ++d) {
                    sq_x += x[c * H + d] * x[c * H + d];
                    sq_d += delta[c * H + d] * delta[c * H + d];
                }
                d_scale = std::sqrt(static_cast<float>(sq_x / H) + eps) /
                          std::sqrt(static_cast<float>(sq_d / H) + eps);
            }
            for (int d = 0; d < H; ++d) {
                int idx = c * H + d;
                out[idx] = x[idx] + mixer_dk_eff[p_idx][m_idx][idx] * x[idx]
                         + mixer_g_eff[p_idx][m_idx][idx] * (delta[idx] * d_scale);
            }
        }
    }
};

} // namespace ink
