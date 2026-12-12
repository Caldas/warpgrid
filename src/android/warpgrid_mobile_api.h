#pragma once
// WarpGrid Mobile C Embedding API (Android / Embedded ARM64 / Desktop Host-Testable).
//
// Zero external SDK dependencies: wraps WarpGrid's pure C++20 GenericTransformerModel,
// GGUF loader, Tokenizer, Sampler, hybrid big.LITTLE thread pool, and optional Vulkan
// compute backend behind a stable C ABI suitable for JNI (libwarpgrid_android.so),
// Kotlin/Java, Swift, Flutter FFI, or C/C++ mobile apps.
//
// Thread-safety & lifetime guarantees:
//   - wg_mobile_generate() does NOT hold the engine mutex during prefill/decode/callbacks:
//     callbacks may safely call wg_mobile_metrics_json(), wg_mobile_hw_info_json(),
//     wg_mobile_cancel(), or wg_mobile_unload() without deadlocking. Reentrant
//     wg_mobile_generate() / wg_mobile_load_model() returns WG_MOBILE_ERR_BUSY (-4).
//   - wg_mobile_unload() never blocks on an active generation; it signals cooperative
//     cancellation and marks deferred unload so the model frees immediately upon exit.
//   - wg_mobile_hw_info_json(), wg_mobile_metrics_json(), and wg_mobile_last_error()
//     return pointers into thread_local storage (valid until the next call to the same
//     function on the same thread; zero cross-thread UAF/race).
//
// Desktop CLI builds (warpgrid / warpgrid-nocuda) do NOT include this header unless
// explicitly enabled (ANDROID_JNI=1 or unit tests), adding zero bytes to CLI binaries.

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define WG_MOBILE_API __attribute__((visibility("default")))
#else
#define WG_MOBILE_API
#endif

#define WG_MOBILE_OK            0
#define WG_MOBILE_ERR_INVALID  -1
#define WG_MOBILE_ERR_LOAD     -2
#define WG_MOBILE_ERR_RUNTIME  -3
#define WG_MOBILE_ERR_BUSY     -4

#ifdef __cplusplus
extern "C" {
#endif

// Streaming token callback invoked during wg_mobile_generate().
// `utf8_piece` is a NUL-terminated strictly valid UTF-8 string chunk.
// Return 0 to continue generation, or non-zero to request immediate cancellation.
typedef int (*wg_mobile_token_cb)(const char* utf8_piece, void* user_data);

// Initialize WarpGrid mobile runtime & probe host CPU/RAM/Vulkan topology.
// Idempotent; returns 0 on success, negative on error.
WG_MOBILE_API int wg_mobile_init(void);

// Load a GGUF model for single-user mobile inference.
//   model_path : absolute path to a .gguf file
//   max_seq    : context length (<= 0 defaults to 2048)
//   threads    : worker thread count (<= 0 uses topology-recommended P-cores)
//   use_vulkan : non-zero to enable Vulkan GPU offload (graceful CPU fallback if unavailable)
//   kv_q8      : 0 = F16 KV, 1 = Q8_0 (INT8) KV, 2 = Q4 (K=Q8_0, V=Q4_1) KV
// Returns 0 on success, negative error code on failure (see wg_mobile_last_error()).
WG_MOBILE_API int wg_mobile_load_model(const char* model_path,
                                       int max_seq,
                                       int threads,
                                       int use_vulkan,
                                       int kv_q8);

// Run prefill + streaming autoregressive decode for `prompt`.
//   prompt     : UTF-8 prompt text (formatted with model chat template when applicable)
//   max_tokens : maximum tokens to generate (<= 0 defaults to 256)
//   temp       : <= 0.0f for greedy decoding; > 0.0f for top-k/top-p temperature sampling
//   callback   : optional streaming token callback (may be NULL)
//   user_data  : opaque pointer passed back to `callback`
// Returns number of generated tokens (>= 0) on success, or negative error code on failure.
WG_MOBILE_API int wg_mobile_generate(const char* prompt,
                                     int max_tokens,
                                     float temp,
                                     wg_mobile_token_cb callback,
                                     void* user_data);

// Thread-safe, lock-free cancellation signal for an in-flight wg_mobile_generate().
// Safe to call from Android UI / main thread while generation runs on a background thread.
WG_MOBILE_API void wg_mobile_cancel(void);

// Unload the active model and release mmap + KV buffers (LMK-friendly, non-blocking).
// If generation is currently active, signals cancellation and defers release to its exit.
WG_MOBILE_API void wg_mobile_unload(void);

// Returns 1 if a model is currently loaded and not pending unload, 0 otherwise.
WG_MOBILE_API int wg_mobile_is_loaded(void);

// Returns JSON describing CPU topology, ISA, RAM budget, and Vulkan devices.
// Backed by thread_local storage; valid until the next call on the same thread.
WG_MOBILE_API const char* wg_mobile_hw_info_json(void);

// Returns JSON describing loaded model state, memory usage (RSS/KV), and last-run tok/s metrics.
// Backed by thread_local storage; valid until the next call on the same thread.
WG_MOBILE_API const char* wg_mobile_metrics_json(void);

// Returns the last error message (empty string if last call succeeded).
// Backed by thread_local storage; valid until the next call on the same thread.
WG_MOBILE_API const char* wg_mobile_last_error(void);

#ifdef __cplusplus
}  // extern "C"
#endif

// ============================================================================
// Header-only C++20 implementation (compiled into libwarpgrid_android.so or tests)
// ============================================================================
#if defined(__cplusplus) && defined(WARPGRID_MOBILE_API_IMPLEMENTATION)

#include "../generic_model.hpp"
#include "../hw_affinity.hpp"
#include "../json.hpp"
#include "../model_family.hpp"
#include "../sampling.hpp"
#include "../tokenizer.hpp"
#include "../version_stamp.hpp"
#ifdef WARPGRID_VULKAN
#include "../vulkan/vulkan_runtime.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#define WG_MOBILE_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "WarpGrid", __VA_ARGS__)
#define WG_MOBILE_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "WarpGrid", __VA_ARGS__)
#else
#define WG_MOBILE_LOGI(...) ((void)0)
#define WG_MOBILE_LOGE(...) ((void)0)
#endif

namespace warpgrid::mobile::detail {

// Strict RFC 3629 UTF-8 classification for one sequence starting at p[0..len-1].
// Returns:
//   > 0 : exact byte length (1..4) of a valid UTF-8 scalar value (codepoint written to `cp`)
//     0 : valid incomplete prefix (need more bytes to complete a 2..4 byte sequence)
//   < 0 : invalid byte sequence; `-ret` (1..3) is the maximal ill-formed subpart to replace with U+FFFD
inline int utf8_classify_one(const unsigned char* p, size_t len, uint32_t& cp) {
    if (len == 0) return 0;
    const unsigned char b0 = p[0];
    if (b0 <= 0x7Fu) {
        cp = b0;
        return 1;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (len < 2) return 0;
        const unsigned char b1 = p[1];
        if ((b1 & 0xC0u) != 0x80u) return -1;
        cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        return 2;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (len < 2) return 0;
        const unsigned char b1 = p[1];
        const unsigned char lo1 = (b0 == 0xE0u) ? 0xA0u : 0x80u;  // reject overlong < U+0800
        const unsigned char hi1 = (b0 == 0xEDu) ? 0x9Fu : 0xBFu;  // reject UTF-16 surrogates U+D800..U+DFFF
        if (b1 < lo1 || b1 > hi1) return -1;
        if (len < 3) return 0;
        const unsigned char b2 = p[2];
        if ((b2 & 0xC0u) != 0x80u) return -2;
        cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        return 3;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (len < 2) return 0;
        const unsigned char b1 = p[1];
        const unsigned char lo1 = (b0 == 0xF0u) ? 0x90u : 0x80u;  // reject overlong < U+10000
        const unsigned char hi1 = (b0 == 0xF4u) ? 0x8Fu : 0xBFu;  // reject > U+10FFFF
        if (b1 < lo1 || b1 > hi1) return -1;
        if (len < 3) return 0;
        const unsigned char b2 = p[2];
        if ((b2 & 0xC0u) != 0x80u) return -2;
        if (len < 4) return 0;
        const unsigned char b3 = p[3];
        if ((b3 & 0xC0u) != 0x80u) return -3;
        cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
             ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
        return 4;
    }
    // 0x80..0xC1 (stray continuation or 2-byte overlong lead) and 0xF5..0xFF (> U+10FFFF)
    return -1;
}

inline void append_utf8_replacement(std::string& out) {
    out.push_back(static_cast<char>(0xEFu));
    out.push_back(static_cast<char>(0xBFu));
    out.push_back(static_cast<char>(0xBDu));
}

// Escape arbitrary bytes into strictly valid UTF-8 JSON string content.
// Invalid UTF-8 sequences (overlongs, surrogates, > U+10FFFF, truncated bytes) emit \uFFFD.
inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    const auto* data = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0;
        const int r = utf8_classify_one(data + i, n - i, cp);
        if (r == 1) {
            const unsigned char c = data[i];
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20u) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
            i += 1;
        } else if (r > 1) {
            out.append(s.data() + i, static_cast<size_t>(r));
            i += static_cast<size_t>(r);
        } else if (r == 0) {
            // Truncated trailing UTF-8 prefix at end of string
            out += "\\uFFFD";
            break;
        } else {
            // Ill-formed UTF-8 byte(s)
            out += "\\uFFFD";
            i += static_cast<size_t>(-r);
        }
    }
    return out;
}

inline const char* platform_name() {
#if defined(__ANDROID__)
    return "android";
#elif defined(__APPLE__)
    return "darwin";
#elif defined(__linux__)
    return "linux";
#elif defined(_WIN32)
    return "windows";
#else
    return "unknown";
#endif
}

inline const char* arch_name() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "aarch64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__riscv) && (__riscv_xlen == 64)
    return "riscv64";
#elif defined(__arm__)
    return "armv7";
#else
    return "unknown";
#endif
}

struct MemStats {
    double ram_total_mb = 0.0;
    double ram_available_mb = 0.0;
    double process_rss_mb = 0.0;
};

inline MemStats read_mem_stats() {
    MemStats st;
#if defined(__linux__)
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        uint64_t kb = 0;
        std::string unit;
        while (f >> key >> kb) {
            std::getline(f, unit);
            if (key == "MemTotal:") st.ram_total_mb = (double)kb / 1024.0;
            else if (key == "MemAvailable:") st.ram_available_mb = (double)kb / 1024.0;
        }
    }
    {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("VmRSS:", 0) == 0) {
                const char* p = line.c_str() + 6;
                while (*p == ' ' || *p == '\t') ++p;
                unsigned long long kb = std::strtoull(p, nullptr, 10);
                st.process_rss_mb = (double)kb / 1024.0;
                break;
            }
        }
    }
#endif
    return st;
}

inline std::string read_cpu_brand() {
#if defined(__linux__)
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("Hardware", 0) == 0 || line.rfind("model name", 0) == 0 || line.rfind("Model", 0) == 0) {
            auto colon = line.find(':');
            if (colon != std::string::npos) {
                std::string v = line.substr(colon + 1);
                while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
                if (!v.empty()) return v;
            }
        }
    }
#endif
    return {};
}

// Strict RFC 3629 UTF-8 streaming accumulator for byte-level BPE token pieces.
// Only buffers valid incomplete trailing prefixes; immediately replaces ill-formed
// sequences (overlongs, encoded surrogates, > U+10FFFF, stray continuations) with U+FFFD.
struct Utf8StreamBuffer {
    std::string pending;

    std::string push(const std::string& piece) {
        pending += piece;
        std::string out;
        out.reserve(pending.size());
        const auto* data = reinterpret_cast<const unsigned char*>(pending.data());
        const size_t n = pending.size();
        size_t i = 0;
        while (i < n) {
            uint32_t cp = 0;
            const int r = utf8_classify_one(data + i, n - i, cp);
            if (r > 0) {
                out.append(pending.data() + i, static_cast<size_t>(r));
                i += static_cast<size_t>(r);
            } else if (r == 0) {
                break;  // valid incomplete UTF-8 prefix at tail; wait for next token
            } else {
                append_utf8_replacement(out);
                i += static_cast<size_t>(-r);
            }
        }
        pending.erase(0, i);
        return out;
    }

    std::string flush() {
        std::string out;
        if (!pending.empty()) {
            const auto* data = reinterpret_cast<const unsigned char*>(pending.data());
            const size_t n = pending.size();
            size_t i = 0;
            while (i < n) {
                uint32_t cp = 0;
                const int r = utf8_classify_one(data + i, n - i, cp);
                if (r > 0) {
                    out.append(pending.data() + i, static_cast<size_t>(r));
                    i += static_cast<size_t>(r);
                } else if (r == 0) {
                    append_utf8_replacement(out);
                    break;
                } else {
                    append_utf8_replacement(out);
                    i += static_cast<size_t>(-r);
                }
            }
            pending.clear();
        }
        return out;
    }
};

struct MobileMetrics {
    double load_time_ms = 0.0;
    double kv_allocated_mb = 0.0;
    int last_prompt_tokens = 0;
    int last_generated_tokens = 0;
    double last_prefill_ms = 0.0;
    double last_decode_ms = 0.0;
    double last_ttft_ms = 0.0;
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;
    bool last_cancelled = false;
    bool vulkan_requested = false;
    bool vulkan_fallback = false;
    uint64_t total_requests = 0;
    uint64_t total_generated_tokens = 0;
};

// Immutable snapshot metadata + owned model/tokenizer stored behind std::shared_ptr.
// Allows wg_mobile_generate() to release engine mutex before running prefill/decode/callbacks
// and lets wg_mobile_metrics_json() read static model metadata without blocking on model->mu_.
struct LoadedModel {
    std::unique_ptr<ink::GenericTransformerModel> model;
    std::unique_ptr<ink::Tokenizer> tok;
    std::string model_path;

    // Immutable metadata captured once at load time (lock-free metrics reads during inference)
    std::string model_name;
    std::string model_arch;
    std::string model_family;
    std::string backend;
    std::string cpu_isa;
    std::string kv_format;
    int threads = 0;
    int max_seq_len = 0;
    double model_file_mb = 0.0;
    int vulkan_offloaded_matrices = 0;
    int vulkan_resident_layers = 0;
};

struct MobileEngine {
    std::mutex mu;
    std::mutex err_mu;
    std::atomic<bool> initialized{false};
    std::atomic<bool> loaded{false};
    std::atomic<bool> loading{false};
    std::atomic<bool> generating{false};
    std::atomic<bool> unload_pending{false};
    std::atomic<bool> cancel_flag{false};

    std::shared_ptr<LoadedModel> active_model;
    MobileMetrics metrics;
    std::string last_error;

    void set_error(const std::string& msg) {
        std::lock_guard<std::mutex> lk(err_mu);
        last_error = msg;
        if (!msg.empty()) {
            WG_MOBILE_LOGE("%s", msg.c_str());
        }
    }

    std::string get_error_copy() {
        std::lock_guard<std::mutex> lk(err_mu);
        return last_error;
    }

    std::string build_hw_info_json() {
        const auto& topo = ink::hw::host_cpu_topology();
        const std::string brand = read_cpu_brand();
        const auto plan = ink::hw::classify_portable_soc_profile(arch_name(), brand, topo, ink::gguf::cpu_has_riscv_rvv());
        const auto mem = read_mem_stats();
        const char* isa = ink::gguf::q8_isa_name(ink::gguf::q8_active_isa());

        std::ostringstream os;
        os << "{";
        os << "\"version\":\"" << json_escape(WARPGRID_VERSION) << "\",";
        os << "\"platform\":\"" << platform_name() << "\",";
        os << "\"arch\":\"" << arch_name() << "\",";
        os << "\"cpu_brand\":\"" << json_escape(brand) << "\",";
        os << "\"cpu_isa\":\"" << json_escape(isa) << "\",";
        os << "\"cpu_logical_cores\":" << topo.cores.size() << ",";
        os << "\"cpu_p_cores\":" << topo.physical_p_cores << ",";
        os << "\"cpu_e_cores\":" << topo.physical_e_cores << ",";
        os << "\"is_hybrid\":" << (topo.is_hybrid ? "true" : "false") << ",";
        os << "\"soc_class\":\"" << ink::hw::portable_soc_class_name(plan.soc_class) << "\",";
        os << "\"recommended_threads\":" << plan.recommended_decode_threads << ",";
        os << "\"ram_total_mb\":" << (int64_t)(mem.ram_total_mb + 0.5) << ",";
        os << "\"ram_available_mb\":" << (int64_t)(mem.ram_available_mb + 0.5) << ",";
        os << "\"process_rss_mb\":" << (int64_t)(mem.process_rss_mb + 0.5) << ",";
#ifdef WARPGRID_VULKAN
        os << "\"vulkan_compiled\":true,\"vulkan_devices\":[";
        try {
            warpgrid::vulkan::Instance inst;
            const auto& devs = inst.devices();
            for (size_t i = 0; i < devs.size(); ++i) {
                if (i) os << ",";
                os << "{\"index\":" << devs[i].index
                   << ",\"name\":\"" << json_escape(devs[i].name) << "\""
                   << ",\"vendor\":\"" << warpgrid::vulkan::vendor_name(devs[i].vendor) << "\""
                   << ",\"type\":\"" << warpgrid::vulkan::device_type_name(devs[i].type) << "\""
                   << ",\"vram_mb\":" << (devs[i].device_local_bytes / (1024ull * 1024ull))
                   << ",\"is_uma\":" << (devs[i].unified_memory ? "true" : "false")
                   << "}";
            }
        } catch (...) {
            // Device without Vulkan driver or disabled in emulator: keep empty list cleanly.
        }
        os << "]";
#else
        os << "\"vulkan_compiled\":false,\"vulkan_devices\":[]";
#endif
        os << "}";
        return os.str();
    }

    std::string build_metrics_json() {
        std::shared_ptr<LoadedModel> lm;
        MobileMetrics m_snap;
        bool is_gen = false;
        bool is_unloading = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            lm = active_model;
            m_snap = metrics;
            is_gen = generating.load(std::memory_order_acquire);
            is_unloading = unload_pending.load(std::memory_order_acquire);
        }

        const auto mem = read_mem_stats();
        std::ostringstream os;
        os.setf(std::ios::fixed);
        os.precision(2);
        const bool is_ld = (lm != nullptr && !is_unloading);
        os << "{";
        os << "\"loaded\":" << (is_ld ? "true" : "false") << ",";
        os << "\"generating\":" << (is_gen ? "true" : "false") << ",";
        os << "\"version\":\"" << json_escape(WARPGRID_VERSION) << "\",";
        os << "\"process_rss_mb\":" << mem.process_rss_mb << ",";
        os << "\"ram_available_mb\":" << mem.ram_available_mb << ",";
        if (lm != nullptr) {
            os << "\"model_name\":\"" << json_escape(lm->model_name) << "\",";
            os << "\"model_arch\":\"" << json_escape(lm->model_arch) << "\",";
            os << "\"model_family\":\"" << json_escape(lm->model_family) << "\",";
            os << "\"backend\":\"" << json_escape(lm->backend) << "\",";
            os << "\"cpu_isa\":\"" << json_escape(lm->cpu_isa) << "\",";
            os << "\"threads\":" << lm->threads << ",";
            os << "\"max_seq_len\":" << lm->max_seq_len << ",";
            os << "\"kv_format\":\"" << json_escape(lm->kv_format) << "\",";
            os << "\"kv_allocated_mb\":" << m_snap.kv_allocated_mb << ",";
            os << "\"model_file_mb\":" << lm->model_file_mb << ",";
            os << "\"vulkan_offloaded_matrices\":" << lm->vulkan_offloaded_matrices << ",";
            os << "\"vulkan_resident_layers\":" << lm->vulkan_resident_layers << ",";
        } else {
            os << "\"model_name\":\"\",\"model_arch\":\"\",\"model_family\":\"None\",\"backend\":\"none\",";
            os << "\"cpu_isa\":\"" << json_escape(ink::gguf::q8_isa_name(ink::gguf::q8_active_isa())) << "\",";
            os << "\"threads\":0,\"max_seq_len\":0,\"kv_format\":\"none\",\"kv_allocated_mb\":0.00,";
            os << "\"model_file_mb\":0.00,\"vulkan_offloaded_matrices\":0,\"vulkan_resident_layers\":0,";
        }
        os << "\"vulkan_requested\":" << (m_snap.vulkan_requested ? "true" : "false") << ",";
        os << "\"vulkan_fallback\":" << (m_snap.vulkan_fallback ? "true" : "false") << ",";
        os << "\"load_time_ms\":" << m_snap.load_time_ms << ",";
        os << "\"last_prompt_tokens\":" << m_snap.last_prompt_tokens << ",";
        os << "\"last_generated_tokens\":" << m_snap.last_generated_tokens << ",";
        os << "\"last_prefill_ms\":" << m_snap.last_prefill_ms << ",";
        os << "\"last_decode_ms\":" << m_snap.last_decode_ms << ",";
        os << "\"last_ttft_ms\":" << m_snap.last_ttft_ms << ",";
        os << "\"last_prefill_tps\":" << m_snap.last_prefill_tps << ",";
        os << "\"last_decode_tps\":" << m_snap.last_decode_tps << ",";
        os << "\"last_cancelled\":" << (m_snap.last_cancelled ? "true" : "false") << ",";
        os << "\"total_requests\":" << m_snap.total_requests << ",";
        os << "\"total_generated_tokens\":" << m_snap.total_generated_tokens;
        os << "}";
        return os.str();
    }
};

inline MobileEngine& engine() {
    static MobileEngine inst;
    return inst;
}

}  // namespace warpgrid::mobile::detail

extern "C" {

WG_MOBILE_API int wg_mobile_init(void) {
    using namespace warpgrid::mobile::detail;
    try {
        auto& eng = engine();
        (void)ink::hw::host_cpu_topology();
        (void)ink::gguf::q8_active_isa();
        eng.initialized.store(true, std::memory_order_release);
        eng.set_error("");
        WG_MOBILE_LOGI("WarpGrid mobile initialized (%s, %s, ISA=%s)",
                       WARPGRID_VERSION, arch_name(),
                       ink::gguf::q8_isa_name(ink::gguf::q8_active_isa()));
        return WG_MOBILE_OK;
    } catch (const std::exception& e) {
        engine().set_error(e.what());
        return WG_MOBILE_ERR_INVALID;
    } catch (...) {
        engine().set_error("unknown error in wg_mobile_init");
        return WG_MOBILE_ERR_INVALID;
    }
}

WG_MOBILE_API int wg_mobile_load_model(const char* model_path,
                                       int max_seq,
                                       int threads,
                                       int use_vulkan,
                                       int kv_q8) {
    using namespace warpgrid::mobile::detail;
    if (!model_path || model_path[0] == '\0') {
        engine().set_error("model_path is null or empty");
        return WG_MOBILE_ERR_INVALID;
    }
    auto& eng = engine();
    if (!eng.initialized.load(std::memory_order_acquire)) {
        const int init_rc = wg_mobile_init();
        if (init_rc != WG_MOBILE_OK) return init_rc;
    }

    // Refuse concurrent load while a generation or another load is actively running; release previous model
    // before mapping the new GGUF so peak RAM never doubles on 4 GB Android devices.
    std::shared_ptr<LoadedModel> prev_model;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        if (eng.generating.load(std::memory_order_acquire) || eng.loading.load(std::memory_order_acquire)) {
            eng.set_error("cannot load model while generation or another load is in progress");
            return WG_MOBILE_ERR_BUSY;
        }
        eng.loading.store(true, std::memory_order_release);
        eng.cancel_flag.store(false, std::memory_order_relaxed);
        eng.unload_pending.store(false, std::memory_order_relaxed);
        prev_model = std::move(eng.active_model);
        eng.loaded.store(false, std::memory_order_release);
    }
    struct LoadGuard {
        MobileEngine& e;
        ~LoadGuard() { e.loading.store(false, std::memory_order_release); }
    } load_guard{eng};
    prev_model.reset();  // free old mmap & KV outside engine mutex

    const int eff_seq = (max_seq > 0) ? max_seq : 2048;
    const int eff_chunk = std::min(256, eff_seq);
    const ink::KvCacheType kv_type =
        (kv_q8 >= 2) ? ink::KvCacheType::Q4 : ((kv_q8 == 1) ? ink::KvCacheType::Q8 : ink::KvCacheType::F16);

    auto try_load = [&](bool enable_vk) -> std::unique_ptr<ink::GenericTransformerModel> {
        auto m = std::make_unique<ink::GenericTransformerModel>();
        m->quiet = true;
        m->kv_type = kv_type;
        m->n_threads = (threads > 0) ? threads : 0;
        m->cpu_pin = true;
        m->use_vulkan = enable_vk;
        m->load(model_path, eff_seq, eff_chunk, /*n_slots=*/1);
        return m;
    };

    try {
        const auto t0 = std::chrono::steady_clock::now();
        const bool vk_req = (use_vulkan != 0);
        bool vk_fallback = false;
        std::unique_ptr<ink::GenericTransformerModel> m;

#ifdef WARPGRID_VULKAN
        if (vk_req) {
            try {
                m = try_load(true);
            } catch (const std::exception& vk_err) {
                WG_MOBILE_LOGI("Vulkan load unavailable (%s); falling back to ARM/CPU backend", vk_err.what());
                vk_fallback = true;
                m = try_load(false);
            }
        } else {
            m = try_load(false);
        }
#else
        if (vk_req) vk_fallback = true;
        m = try_load(false);
#endif
        auto tk = std::make_unique<ink::Tokenizer>();
        ink::configure_tokenizer_from_gguf(m->gguf, m->family_info, *tk, /*quiet=*/true);

        const auto t1 = std::chrono::steady_clock::now();
        ink::RuntimeProfile rp;
        m->fill_runtime_profile(rp);

        auto lm = std::make_shared<LoadedModel>();
        lm->model_path = model_path;
        lm->model_name = m->cfg.name;
        lm->model_arch = m->cfg.arch;
        lm->model_family = ink::model_family_name(m->family_info.family);
        lm->backend = m->backend_name();
        lm->cpu_isa = rp.cpu_isa;
        lm->kv_format = rp.kv_format;
        lm->threads = rp.cpu_threads;
        lm->max_seq_len = m->max_seq_len;
        lm->model_file_mb = static_cast<double>(m->gguf.file_size()) / (1024.0 * 1024.0);
        lm->vulkan_offloaded_matrices = m->vulkan_offloaded_matrices();
        lm->vulkan_resident_layers = m->vulkan_resident_layers();
        const double init_kv_mb = static_cast<double>(m->kv_bytes_allocated()) / (1024.0 * 1024.0);
        lm->model = std::move(m);
        lm->tok = std::move(tk);

        const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const std::shared_ptr<LoadedModel> installed = lm;
        {
            std::lock_guard<std::mutex> lk(eng.mu);
            if (eng.unload_pending.load(std::memory_order_acquire)) {
                eng.unload_pending.store(false, std::memory_order_relaxed);
                eng.loaded.store(false, std::memory_order_release);
                eng.set_error("model load cancelled by unload");
                return WG_MOBILE_ERR_LOAD;
            }
            if (eng.generating.load(std::memory_order_acquire)) {
                eng.set_error("cannot install model while generation is in progress");
                return WG_MOBILE_ERR_BUSY;
            }
            eng.active_model = std::move(lm);
            eng.metrics = MobileMetrics{};
            eng.metrics.load_time_ms = load_ms;
            eng.metrics.kv_allocated_mb = init_kv_mb;
            eng.metrics.vulkan_requested = vk_req;
            eng.metrics.vulkan_fallback = vk_fallback;
            eng.unload_pending.store(false, std::memory_order_relaxed);
            eng.loaded.store(true, std::memory_order_release);
        }
        eng.set_error("");
        WG_MOBILE_LOGI("Loaded model '%s' (%s, backend=%s, seq=%d, kv=%s) in %.1f ms",
                       installed->model_name.c_str(), installed->model_arch.c_str(),
                       installed->backend.c_str(), installed->max_seq_len,
                       installed->kv_format.c_str(), load_ms);
        return WG_MOBILE_OK;
    } catch (const std::exception& e) {
        eng.loaded.store(false, std::memory_order_release);
        eng.set_error(e.what());
        return WG_MOBILE_ERR_LOAD;
    } catch (...) {
        eng.loaded.store(false, std::memory_order_release);
        eng.set_error("unknown error in wg_mobile_load_model");
        return WG_MOBILE_ERR_LOAD;
    }
}

WG_MOBILE_API int wg_mobile_generate(const char* prompt,
                                     int max_tokens,
                                     float temp,
                                     wg_mobile_token_cb callback,
                                     void* user_data) {
    using namespace warpgrid::mobile::detail;
    if (!prompt) {
        engine().set_error("prompt is null");
        return WG_MOBILE_ERR_INVALID;
    }

    auto& eng = engine();
    std::shared_ptr<LoadedModel> lm;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        if (eng.generating.load(std::memory_order_acquire)) {
            eng.set_error("generation already in progress");
            return WG_MOBILE_ERR_BUSY;
        }
        if (!eng.active_model || eng.unload_pending.load(std::memory_order_acquire)) {
            eng.set_error("no model loaded");
            return WG_MOBILE_ERR_INVALID;
        }
        lm = eng.active_model;
        eng.cancel_flag.store(false, std::memory_order_release);
        eng.generating.store(true, std::memory_order_release);
    }
    // Engine mutex `eng.mu` is RELEASED before prefill, decode, and callbacks!

    struct RunResult {
        bool valid = false;
        int prompt_tokens = 0;
        int generated_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        double ttft_ms = 0.0;
        double prefill_tps = 0.0;
        double decode_tps = 0.0;
        double kv_allocated_mb = 0.0;
        bool cancelled = false;
    } run_res;

    struct GenFinishGuard {
        MobileEngine& eng;
        RunResult& res;
        std::shared_ptr<LoadedModel>& local_lm;
        ~GenFinishGuard() {
            std::shared_ptr<LoadedModel> doomed;
            {
                std::lock_guard<std::mutex> lk(eng.mu);
                if (res.valid) {
                    eng.metrics.last_prompt_tokens = res.prompt_tokens;
                    eng.metrics.last_generated_tokens = res.generated_tokens;
                    eng.metrics.last_prefill_ms = res.prefill_ms;
                    eng.metrics.last_decode_ms = res.decode_ms;
                    eng.metrics.last_ttft_ms = res.ttft_ms;
                    eng.metrics.last_prefill_tps = res.prefill_tps;
                    eng.metrics.last_decode_tps = res.decode_tps;
                    eng.metrics.kv_allocated_mb = res.kv_allocated_mb;
                    eng.metrics.last_cancelled = res.cancelled;
                    eng.metrics.total_requests += 1;
                    eng.metrics.total_generated_tokens += static_cast<uint64_t>(res.generated_tokens);
                }
                eng.generating.store(false, std::memory_order_release);
                if (eng.unload_pending.exchange(false, std::memory_order_acq_rel)) {
                    doomed = std::move(eng.active_model);
                    eng.loaded.store(false, std::memory_order_release);
                }
            }
            // Drop references outside `eng.mu` so model destruction never holds the lock.
            doomed.reset();
            local_lm.reset();
        }
    } guard{eng, run_res, lm};

    const int limit_tokens = (max_tokens > 0) ? max_tokens : 256;

    try {
        auto& model = *lm->model;
        auto& tok = *lm->tok;
        const std::string prompt_str(prompt);

        std::vector<int32_t> ids;
        const bool looks_formatted =
            (prompt_str.rfind("<|", 0) == 0 || prompt_str.rfind("<bos>", 0) == 0 ||
             prompt_str.rfind("<start_of_turn>", 0) == 0);
        if (!looks_formatted) {
            json::Value req;
            req["messages"].type = json::Value::Array;
            json::Value m;
            m["role"] = json::Value{json::Value::String, false, 0, "user"};
            m["content"] = json::Value{json::Value::String, false, 0, prompt_str};
            req["messages"].arr.push_back(std::move(m));
            ids = tok.encode_chat(req);
        }
        if (ids.empty()) {
            ids = tok.encode(prompt_str, /*allow_special=*/true);
        }
        if (ids.empty()) {
            ids.push_back(tok.bos_id >= 0 ? tok.bos_id : 0);
        }

        if ((int)ids.size() >= model.max_seq_len) {
            eng.set_error("prompt token count exceeds max_seq_len");
            return WG_MOBILE_ERR_LOAD;
        }

        model.reset_cache(0);
        std::mt19937 rng(static_cast<uint32_t>(
            std::chrono::steady_clock::now().time_since_epoch().count() ^ 0x9e3779b9u));
        std::vector<float> logits;

        const auto t_start = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        const int prompt_len = static_cast<int>(ids.size());
        bool cancelled = false;

        for (int p = 0; p < prompt_len;) {
            if (eng.cancel_flag.load(std::memory_order_acquire)) {
                cancelled = true;
                break;
            }
            const int n = std::min(model.max_batch_tokens, prompt_len - p);
            const bool is_last_chunk = (p + n >= prompt_len);
            if (is_last_chunk && temp > 0.0f) {
                model.forward_logits(ids.data() + p, n, p, logits, 0);
                next_tok = ink::sample_token(logits, temp, /*top_p=*/0.95f, rng, 0.0f, -1, 0.0f, /*top_k=*/40);
            } else {
                next_tok = model.forward_and_greedy(ids.data() + p, n, p, 0);
            }
            p += n;
        }
        const auto t_prefill = std::chrono::steady_clock::now();

        Utf8StreamBuffer utf8;
        int generated = 0;
        int pos = prompt_len;

        auto emit_token = [&](int32_t tid) -> bool {
            if (callback == nullptr) return true;
            std::string piece = tok.decode_token(tid, /*skip_special=*/true);
            std::string ready = utf8.push(piece);
            if (!ready.empty()) {
                if (callback(ready.c_str(), user_data) != 0) {
                    cancelled = true;
                    return false;
                }
            }
            return true;
        };

        if (!cancelled && !tok.is_stop_token(next_tok)) {
            generated = 1;
            if (emit_token(next_tok)) {
                while (!cancelled && generated < limit_tokens && pos < model.max_seq_len) {
                    if (eng.cancel_flag.load(std::memory_order_acquire)) {
                        cancelled = true;
                        break;
                    }
                    if (temp > 0.0f) {
                        model.forward_logits(&next_tok, 1, pos++, logits, 0);
                        next_tok = ink::sample_token(logits, temp, /*top_p=*/0.95f, rng, 0.0f, -1, 0.0f, /*top_k=*/40);
                    } else {
                        next_tok = model.forward_and_greedy(&next_tok, 1, pos++, 0);
                    }
                    if (tok.is_stop_token(next_tok)) break;
                    ++generated;
                    if (!emit_token(next_tok)) break;
                }
            }
            if (!cancelled && callback != nullptr) {
                std::string tail = utf8.flush();
                if (!tail.empty()) {
                    if (callback(tail.c_str(), user_data) != 0) {
                        cancelled = true;
                    }
                }
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        const double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
        const int decode_steps = std::max(0, generated - 1);

        run_res.valid = true;
        run_res.prompt_tokens = prompt_len;
        run_res.generated_tokens = generated;
        run_res.prefill_ms = prefill_ms;
        run_res.decode_ms = decode_ms;
        run_res.ttft_ms = prefill_ms;
        run_res.prefill_tps = (prefill_ms > 1e-6) ? ((double)prompt_len * 1000.0 / prefill_ms) : 0.0;
        run_res.decode_tps = (decode_steps > 0 && decode_ms > 1e-6) ? ((double)decode_steps * 1000.0 / decode_ms) : 0.0;
        run_res.kv_allocated_mb = static_cast<double>(model.kv_bytes_allocated()) / (1024.0 * 1024.0);
        run_res.cancelled = cancelled;
        eng.set_error("");
        return generated;
    } catch (const std::exception& e) {
        eng.set_error(e.what());
        return WG_MOBILE_ERR_RUNTIME;
    } catch (...) {
        eng.set_error("unknown error in wg_mobile_generate");
        return WG_MOBILE_ERR_RUNTIME;
    }
}

WG_MOBILE_API void wg_mobile_cancel(void) {
    warpgrid::mobile::detail::engine().cancel_flag.store(true, std::memory_order_release);
}

WG_MOBILE_API void wg_mobile_unload(void) {
    auto& eng = warpgrid::mobile::detail::engine();
    eng.cancel_flag.store(true, std::memory_order_release);
    std::shared_ptr<warpgrid::mobile::detail::LoadedModel> doomed;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        if (eng.generating.load(std::memory_order_acquire) || eng.loading.load(std::memory_order_acquire)) {
            // Non-blocking: defer actual model destruction to wg_mobile_generate()/wg_mobile_load_model().
            eng.unload_pending.store(true, std::memory_order_release);
            eng.loaded.store(false, std::memory_order_release);
            return;
        }
        doomed = std::move(eng.active_model);
        eng.unload_pending.store(false, std::memory_order_relaxed);
        eng.loaded.store(false, std::memory_order_release);
    }
    doomed.reset();
    eng.set_error("");
}

WG_MOBILE_API int wg_mobile_is_loaded(void) {
    return warpgrid::mobile::detail::engine().loaded.load(std::memory_order_acquire) ? 1 : 0;
}

WG_MOBILE_API const char* wg_mobile_hw_info_json(void) {
    static thread_local std::string tl_hw;
    tl_hw = warpgrid::mobile::detail::engine().build_hw_info_json();
    return tl_hw.c_str();
}

WG_MOBILE_API const char* wg_mobile_metrics_json(void) {
    static thread_local std::string tl_metrics;
    tl_metrics = warpgrid::mobile::detail::engine().build_metrics_json();
    return tl_metrics.c_str();
}

WG_MOBILE_API const char* wg_mobile_last_error(void) {
    static thread_local std::string tl_err;
    tl_err = warpgrid::mobile::detail::engine().get_error_copy();
    return tl_err.c_str();
}

}  // extern "C"

#endif  // defined(__cplusplus) && defined(WARPGRID_MOBILE_API_IMPLEMENTATION)
