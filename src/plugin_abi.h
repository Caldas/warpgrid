#ifndef WARPGRID_PLUGIN_ABI_H
#define WARPGRID_PLUGIN_ABI_H
/*
 * WarpGrid C99 Accelerator & NPU Plugin ABI (v1)
 *
 * Keeps the WarpGrid core 100% pure C++20 and Zero-CUDA (~2 MB binary, zero proprietary SDKs)
 * while allowing optional runtime plugins (dlopen / LoadLibraryA) for NPUs and custom accelerators:
 *   - Intel AI Boost NPU (intel_vpu / Level Zero NPU / OpenVINO on Core Ultra 265U, 245K, Lunar Lake)
 *   - AMD Ryzen AI NPU   (amdxdna / XRT on Ryzen AI 300 / Strix Halo AI Max+)
 *   - Qualcomm Hexagon   (QNN / HTP on Snapdragon X / Android)
 *   - Apple Neural Engine (CoreML / BNNS)
 *
 * A shared library exports a single C symbol:
 *   int warpgrid_plugin_v1(wg_plugin_vtable_t* out_vtable);
 * returning 0 on success (nonzero on error).
 */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WARPGRID_PLUGIN_ABI_VERSION 1u

#if defined(_WIN32)
#define WG_PLUGIN_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define WG_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define WG_PLUGIN_EXPORT
#endif

typedef enum wg_device_type_e {
    WG_DEVICE_UNKNOWN = 0,
    WG_DEVICE_NPU = 1,
    WG_DEVICE_GPU = 2,
    WG_DEVICE_CPU_ACCEL = 3,
    WG_DEVICE_CUSTOM = 4
} wg_device_type_t;

/* Capability bitmask reported in wg_plugin_info_t::caps */
enum wg_plugin_caps_e {
    WG_CAP_PREFILL_GEMM = (1u << 0), /* Compute-bound prefill GEMM (T >= min_prefill_t) */
    WG_CAP_DECODE_GEMV  = (1u << 1), /* Small-batch / decode GEMV (1 <= T < min_prefill_t) */
    WG_CAP_VISION       = (1u << 2), /* Vision encoder offload */
    WG_CAP_DRAFT        = (1u << 3)  /* Small speculative draft model offload */
};

typedef struct wg_plugin_info_s {
    uint32_t abi_version;      /* Must equal WARPGRID_PLUGIN_ABI_VERSION */
    uint32_t device_type;      /* wg_device_type_t */
    uint32_t caps;             /* Bitmask of wg_plugin_caps_e */
    uint32_t min_prefill_t;    /* Minimum batch T recommended for prefill offload (e.g. 16) */
    double tops_int8;          /* Nominal INT8 TOPS (informational; 0 if unknown) */
    double bw_gbps;            /* Effective memory bandwidth GB/s (informational; 0 if unknown) */
    char name[128];            /* Human-readable device/plugin name */
    char vendor[64];           /* "intel_npu", "amd_xdna", "qualcomm_qnn", "apple_ane", ... */
} wg_plugin_info_t;

typedef struct wg_plugin_vtable_s {
    uint32_t abi_version;
    void* ctx; /* Opaque plugin instance handle owned by the plugin */

    /* Populate plugin info before init(). Return 0 on success. */
    int (*query_info)(wg_plugin_info_t* out_info);

    /* Initialize accelerator with optional key=value config string and memory budget in bytes (0 = auto). */
    int (*init)(void** out_ctx, const char* config, uint64_t mem_budget_bytes);

    /* Shutdown and release all plugin resources. Safe to call with ctx == NULL. */
    void (*shutdown)(void* ctx);

    /*
     * Upload weight matrix W[N, K] (row-major, raw GGUF encoding `ggml_type`: 0=F32, 2=Q4_0, 3=Q4_1,
     * 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K, etc.). Returns matrix handle >= 0 on success, < 0 if
     * unsupported/out-of-budget (WarpGrid falls back cleanly to Vulkan/CPU).
     */
    int (*upload_matrix)(void* ctx, uint32_t ggml_type, const void* raw_data, size_t raw_bytes, int64_t K, int64_t N);

    /* Free a previously uploaded matrix handle. */
    void (*free_matrix)(void* ctx, int mat_id);

    /*
     * Compute y[T, N] = x[T, K] * W[N, K]^T (+ optional bias[N]).
     * Return 0 on success; nonzero causes WarpGrid to fall back to Vulkan/CPU for this call.
     */
    int (*matmul_f32)(void* ctx, int mat_id, const float* x, int T, float* y, const float* bias_or_null);
} wg_plugin_vtable_t;

typedef int (*wg_plugin_entry_fn)(wg_plugin_vtable_t* out_vtable);

#ifdef __cplusplus
}
#endif

#endif /* WARPGRID_PLUGIN_ABI_H */
