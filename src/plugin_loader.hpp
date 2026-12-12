#pragma once
// WarpGrid C++20 cross-platform loader for C99 Accelerator / NPU plugins (src/plugin_abi.h).
// Uses dlopen/dlsym on Linux/macOS and LoadLibraryA/GetProcAddress on Windows (zero extra deps).
#include "plugin_abi.h"

#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include "win32_compat.hpp"
#else
#include <dlfcn.h>
#endif

namespace ink {

class AcceleratorPlugin {
public:
    AcceleratorPlugin() = default;
    ~AcceleratorPlugin() { close(); }
    AcceleratorPlugin(const AcceleratorPlugin&) = delete;
    AcceleratorPlugin& operator=(const AcceleratorPlugin&) = delete;

    void load(const std::string& lib_path, const std::string& config = "", uint64_t mem_budget_bytes = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        close_unlocked();
        if (lib_path.empty()) throw std::invalid_argument("plugin: empty library path");

#ifdef _WIN32
#ifndef LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR
#define LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR 0x00000100
#endif
#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif
        std::wstring wpath = ink::win32::utf8_to_wide(lib_path);
        if (wpath.empty()) throw std::runtime_error("plugin: invalid UTF-8 path '" + lib_path + "'");
        DWORD req = GetFullPathNameW(wpath.c_str(), 0, nullptr, nullptr);
        if (req == 0) throw std::runtime_error("plugin: GetFullPathNameW failed for '" + lib_path + "'");
        std::wstring abs_wpath(static_cast<size_t>(req), L'\0');
        DWORD got = GetFullPathNameW(wpath.c_str(), req, abs_wpath.data(), nullptr);
        if (got == 0 || got >= req) throw std::runtime_error("plugin: GetFullPathNameW failed for '" + lib_path + "'");
        abs_wpath.resize(static_cast<size_t>(got));
        HMODULE h = LoadLibraryExW(abs_wpath.c_str(), nullptr,
                                   LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h) throw std::runtime_error("plugin: LoadLibraryExW failed for '" + lib_path + "'");
        auto entry = reinterpret_cast<wg_plugin_entry_fn>(GetProcAddress(h, "warpgrid_plugin_v1"));
        if (!entry) {
            FreeLibrary(h);
            throw std::runtime_error("plugin: missing symbol 'warpgrid_plugin_v1' in '" + lib_path + "'");
        }
        handle_ = static_cast<void*>(h);
#else
        void* h = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            const char* err = dlerror();
            throw std::runtime_error("plugin: dlopen failed for '" + lib_path + "': " + (err ? err : "unknown error"));
        }
        auto entry = reinterpret_cast<wg_plugin_entry_fn>(dlsym(h, "warpgrid_plugin_v1"));
        if (!entry) {
            dlclose(h);
            throw std::runtime_error("plugin: missing symbol 'warpgrid_plugin_v1' in '" + lib_path + "'");
        }
        handle_ = h;
#endif

        wg_plugin_vtable_t vt{};
        if (entry(&vt) != 0 || vt.abi_version != WARPGRID_PLUGIN_ABI_VERSION || !vt.query_info || !vt.init ||
            !vt.shutdown || !vt.upload_matrix || !vt.matmul_f32) {
            close_unlocked();
            throw std::runtime_error("plugin: incompatible ABI or incomplete vtable in '" + lib_path + "'");
        }
        wg_plugin_info_t inf{};
        if (vt.query_info(&inf) != 0 || inf.abi_version != WARPGRID_PLUGIN_ABI_VERSION) {
            close_unlocked();
            throw std::runtime_error("plugin: query_info failed or ABI version mismatch in '" + lib_path + "'");
        }
        void* ctx = nullptr;
        if (vt.init(&ctx, config.empty() ? nullptr : config.c_str(), mem_budget_bytes) != 0) {
            close_unlocked();
            throw std::runtime_error("plugin: init() failed for '" + lib_path + "'");
        }
        vt.ctx = ctx;
        vt_ = vt;
        info_ = inf;
        info_.name[sizeof(info_.name) - 1] = '\0';
        info_.vendor[sizeof(info_.vendor) - 1] = '\0';
        loaded_ = true;
    }

    void close() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        close_unlocked();
    }

    bool ready() const {
        std::lock_guard<std::mutex> lk(mu_);
        return loaded_;
    }
    wg_plugin_info_t info() const {
        std::lock_guard<std::mutex> lk(mu_);
        return info_;
    }
    bool supports_prefill() const {
        std::lock_guard<std::mutex> lk(mu_);
        return loaded_ && (info_.caps & WG_CAP_PREFILL_GEMM) != 0;
    }
    bool supports_decode() const {
        std::lock_guard<std::mutex> lk(mu_);
        return loaded_ && (info_.caps & WG_CAP_DECODE_GEMV) != 0;
    }
    int min_prefill_t() const {
        std::lock_guard<std::mutex> lk(mu_);
        return loaded_ ? static_cast<int>(info_.min_prefill_t > 0 ? info_.min_prefill_t : 16u) : 16;
    }

    bool should_offload(int T) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!loaded_ || T <= 0) return false;
        const int min_t = static_cast<int>(info_.min_prefill_t > 0 ? info_.min_prefill_t : 16u);
        if (T >= min_t) return (info_.caps & WG_CAP_PREFILL_GEMM) != 0;
        return (info_.caps & WG_CAP_DECODE_GEMV) != 0;
    }

    int upload_matrix(uint32_t ggml_type, const void* raw_data, size_t raw_bytes, int64_t K, int64_t N) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!loaded_ || !raw_data || raw_bytes == 0 || K <= 0 || N <= 0) return -1;
        int id = vt_.upload_matrix(vt_.ctx, ggml_type, raw_data, raw_bytes, K, N);
        if (id >= 0) uploaded_ids_.push_back(id);
        return id;
    }

    bool matmul(int mat_id, const float* x, int T, float* y, const std::vector<float>* bias = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!loaded_ || mat_id < 0 || !x || !y || T <= 0) return false;
        const float* bp = (bias && !bias->empty()) ? bias->data() : nullptr;
        return vt_.matmul_f32(vt_.ctx, mat_id, x, T, y, bp) == 0;
    }

private:
    void close_unlocked() noexcept {
        if (loaded_) {
            if (vt_.free_matrix) {
                for (int id : uploaded_ids_) vt_.free_matrix(vt_.ctx, id);
            }
            uploaded_ids_.clear();
            if (vt_.shutdown) vt_.shutdown(vt_.ctx);
            vt_ = {};
            info_ = {};
            loaded_ = false;
        }
        if (handle_) {
#ifdef _WIN32
            FreeLibrary(static_cast<HMODULE>(handle_));
#else
            dlclose(handle_);
#endif
            handle_ = nullptr;
        }
    }

    mutable std::mutex mu_;
    void* handle_ = nullptr;
    wg_plugin_vtable_t vt_{};
    wg_plugin_info_t info_{};
    std::vector<int> uploaded_ids_;
    bool loaded_ = false;
};

}  // namespace ink
