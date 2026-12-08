// WarpGrid portable Vulkan backend: device probe, kernel parity vs CPU golden, bandwidth and
// single-token transformer-block benchmark on every selected Vulkan device.
//
//   make VULKAN=1 tests/test_vulkan_kernels
//   ./tests/test_vulkan_kernels --list-devices
//   ./tests/test_vulkan_kernels --device all            # every device (Intel ANV, NVIDIA, RADV, lavapipe...)
//   ./tests/test_vulkan_kernels --device intel,nvidia --shape llama-8b
//   ./tests/test_vulkan_kernels --device auto --no-bench
//
// Exit code: 0 if every host test and every kernel/block check on every selected device passed.
// With no Vulkan device at all, host tests still run; pass --require-device to make that a failure.
// Built with -DWARPGRID_VULKAN: each device also runs GenericTransformerModel --vulkan vs the CPU engine
// end to end on a tiny synthetic GGUF (Q4_0/Q4_1/Q8_0/Q4_K/Q6_K/F32 projections).
#include "../src/vulkan/vulkan_kernels.hpp"
#include "../src/gguf_loader.hpp"
#include "../src/generic_model.hpp"
#include "../src/vulkan/vk_gguf_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <fstream>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace warpgrid::vulkan;

namespace {

int g_passed = 0;
int g_failed = 0;

void report(bool ok, const std::string& what) {
    (ok ? g_passed : g_failed)++;
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
}

constexpr double kTol = 1e-4;  // |got - ref| / max(1, |ref|) vs double-accumulated CPU golden

void parity(const std::string& what, const std::vector<float>& got, const std::vector<float>& want, double tol = kTol) {
    size_t worst = 0;
    const double e = max_err(got.data(), want.data(), got.size(), &worst);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%-44s max_err=%.2e (tol %.0e) worst[%zu] got=%.6g ref=%.6g", what.c_str(), e, tol,
                  worst, static_cast<double>(got[worst]), static_cast<double>(want[worst]));
    report(e <= tol && got.size() == want.size(), buf);
}

// ---------------------------------------------------------------------------
// Host-only tests (no GPU needed)
// ---------------------------------------------------------------------------
uint64_t fnv1a(const std::vector<uint32_t>& w) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t v : w)
        for (int b = 0; b < 4; ++b) h = (h ^ ((v >> (8 * b)) & 0xFF)) * 1099511628211ull;
    return h;
}

double g_spirv_cold_ms = -1, g_spirv_warm_ms = -1;

void host_tests() {
    std::printf("== host tests ==\n");
    // Runtime SPIR-V codegen: first (cold) build of all kernels = the startup cost, then the median of
    // warm rebuilds. Measured before anything else touches the builder.
    {
        auto t0 = std::chrono::steady_clock::now();
        auto cold = spirv::build_all();
        auto t1 = std::chrono::steady_clock::now();
        g_spirv_cold_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::vector<double> warm;
        for (int i = 0; i < 25; ++i) {
            auto a = std::chrono::steady_clock::now();
            auto s = spirv::build_all();
            auto z = std::chrono::steady_clock::now();
            warm.push_back(std::chrono::duration<double, std::milli>(z - a).count());
        }
        std::sort(warm.begin(), warm.end());
        g_spirv_warm_ms = warm[warm.size() / 2];
        size_t words = 0;
        for (const auto& s : cold) words += s.code.size();
        char nm[160];
        std::snprintf(nm, sizeof(nm), "runtime SPIR-V codegen: %zu kernels, %zu words in %.3f ms cold / %.3f ms warm (< 2 ms)",
                      cold.size(), words, g_spirv_cold_ms, g_spirv_warm_ms);
        report(g_spirv_cold_ms < 2.0 && g_spirv_warm_ms < 2.0, nm);
    }
    // SPIR-V table sanity + structural validation of every module
    const auto& shaders = spirv::shaders();
    bool ok = static_cast<uint32_t>(Kernel::count) == 19 && shaders.size() == 19;
    std::string why;
    for (const auto& s : shaders) {
        ok = ok && s.code.size() > 5 && s.code[0] == 0x07230203u && s.code[1] == 0x00010000u && s.code[4] == 0 &&
             s.num_bindings >= 1 && s.num_bindings <= 4 && s.push_constant_bytes % 4 == 0 &&
             s.push_constant_bytes <= 128;  // 128 B is the guaranteed maxPushConstantsSize
        const std::string v = spirv::validate(s.code);
        if (!v.empty()) why += std::string(" ") + s.name + ": " + v;
    }
    report(ok && why.empty(), "19 SPIR-V 1.0 modules: magic, version, schema, ids, layout, bindings, push <= 128 B" + why);
    // 6 of the 7 Loop-3A kernels are bit-identical to the SPIR-V that shipped before the C++ builder
    // (FNV-1a 64 of the words of the former generated header). gemv_f32 (was 999 words,
    // 0xad743f6d5a3229e6) changed on purpose in M2B: it gained the batched token dimension (WorkgroupId.z).
    {
        struct Golden { Kernel k; size_t words; uint64_t h; };
        const Golden gold[] = {{Kernel::rmsnorm_f32, 967, 0xb9c72dd324048540ull},
                               {Kernel::silu_mul_f32, 332, 0x6b126627006c237full},
                               {Kernel::rope_f32, 828, 0xf817fe289e30530eull},
                               {Kernel::gemv_q4_0, 3243, 0x96fa3f863fdebe2bull},
                               {Kernel::softmax_f32, 1462, 0x16d11f0095d0bd46ull},
                               {Kernel::attn_decode_f32, 2070, 0x37aad6d370238814ull}};
        bool same = true;
        for (const auto& g : gold) {
            const auto& s = shaders[static_cast<uint32_t>(g.k)];
            same = same && s.code.size() == g.words && fnv1a(s.code) == g.h;
        }
        report(same, "6 unbatched Loop-3A kernels bit-identical to the pre-builder SPIR-V (FNV-1a 64)");
    }

    // Q4_0 round trip: |w - dq(q(w))| <= |d|/2 except the clamped side (nibble 15 instead of 16,
    // error up to |d|, same as llama.cpp), exact zero block, nibble order
    {
        Rng rng(7);
        const size_t M = 5, K = 96;
        std::vector<float> w(M * K), back(M * K);
        rng.fill(w, -2.0f, 2.0f);
        for (size_t i = 0; i < 32; ++i) w[i] = 0.0f;  // first block all-zero
        auto q = quantize_q4_0(w.data(), M, K);
        dequantize_q4_0(q.data(), M, K, back.data());
        bool rt = q.size() == M * (K / 32) * 5;
        for (size_t r = 0; r < M && rt; ++r)
            for (size_t b = 0; b < K / 32; ++b) {
                float d;
                std::memcpy(&d, &q[(r * (K / 32) + b) * 5], 4);
                for (size_t j = 0; j < 32; ++j) {
                    const size_t i = r * K + b * 32 + j;
                    const bool clamped = d != 0.0f && w[i] / d + 8.5f >= 16.0f;
                    const float bound = std::fabs(d) * (clamped ? 1.0f : 0.5f) + 1e-6f;
                    if (std::fabs(w[i] - back[i]) > bound) rt = false;
                }
            }
        for (size_t i = 0; i < 32; ++i) rt = rt && back[i] == 0.0f;
        report(rt, "Q4_0 round trip within |d|/2 (|d| on the clamped side), zero block exact");

        std::vector<float> one(32, 0.0f);
        one[0] = -8.0f;   // d = 1 -> nibble 0 at element 0 (low nibble, byte 0)
        one[16] = 7.0f;   // element 16 -> high nibble of byte 0 = 15
        auto q1 = quantize_q4_0(one.data(), 1, 32);
        float d1;
        std::memcpy(&d1, &q1[0], 4);
        report(d1 == 1.0f && (q1[1] & 0xFF) == 0xF0, "Q4_0 layout: f32 d, elem j = low nibble, elem j+16 = high nibble");
    }

    // fp16 helpers (exact decode, round-to-nearest-even encode)
    {
        bool h = f32_to_fp16(1.0f) == 0x3C00 && f32_to_fp16(-2.0f) == 0xC000 && f32_to_fp16(65504.0f) == 0x7BFF &&
                 f32_to_fp16(65520.0f) == 0x7C00 && f32_to_fp16(0.0f) == 0 && f32_to_fp16(std::ldexp(1.0f, -24)) == 1 &&
                 f32_to_fp16(1.0f + std::ldexp(1.0f, -11)) == 0x3C00 &&                     // tie -> even
                 f32_to_fp16(1.0f + 3 * std::ldexp(1.0f, -11)) == 0x3C02 &&                 // tie -> even (up)
                 fp16_to_f32(0x3555) == 0x1.554p-2f && fp16_to_f32(0x0001) == std::ldexp(1.0f, -24) &&
                 fp16_to_f32(0x8400) == -std::ldexp(1.0f, -14) && std::isinf(fp16_to_f32(0x7C00));
        for (uint32_t v = 0; v < 0x7C00 && h; ++v)  // every finite half round-trips exactly
            h = f32_to_fp16(fp16_to_f32(static_cast<uint16_t>(v))) == v &&
                f32_to_fp16(fp16_to_f32(static_cast<uint16_t>(v | 0x8000))) == (v | 0x8000);
        report(h, "fp16 <-> fp32: exact decode, RNE encode, all 63488 finite halves round-trip");
    }

    // Native GGUF Q4_0 (18 B) / Q4_1 (20 B): byte layout identical to ggml block_q4_0 / block_q4_1
    {
        std::vector<float> one(32, 0.0f);
        one[0] = -8.0f;  // d = 1 -> nibble 0 at element 0 (low nibble, byte 2)
        one[16] = 7.0f;  // element 16 -> high nibble of qs[0] = 15
        auto q0 = quantize_gguf_q4(GgufQ4::Q4_0, one.data(), 1, 32);
        uint16_t dh;
        std::memcpy(&dh, q0.data(), 2);
        bool l0 = q0.size() == 20 && gguf_q4_bytes(GgufQ4::Q4_0, 1, 32) == 18 && dh == 0x3C00 && q0[2] == 0xF0 && q0[3] == 0x88;
        std::vector<float> ramp(32);
        for (int j = 0; j < 32; ++j) ramp[j] = 0.5f * static_cast<float>(j) - 3.0f;  // min -3, d = 15.5/15
        auto q1 = quantize_gguf_q4(GgufQ4::Q4_1, ramp.data(), 1, 32);
        uint16_t d1, m1;
        std::memcpy(&d1, q1.data(), 2);
        std::memcpy(&m1, q1.data() + 2, 2);
        bool l1 = q1.size() == 20 && d1 == f32_to_fp16(15.5f / 15.0f) && m1 == f32_to_fp16(-3.0f) && (q1[4] & 0xF) == 0 &&
                  (q1[4 + 15] >> 4) == 15;
        report(l0 && l1 && gguf_block_bytes(GgufQ4::Q4_0) == 18 && gguf_block_bytes(GgufQ4::Q4_1) == 20,
               "GGUF layout: Q4_0 = fp16 d | qs[16] (18 B), Q4_1 = fp16 d | fp16 m | qs[16] (20 B), ggml nibble order");

        // Round trip within half a step (+ fp16 rounding of d/m) for random rows, odd block counts.
        Rng rng(11);
        const size_t M = 3, K = 96;  // nb = 3 -> blocks alternate 4-byte / 2-byte alignment
        std::vector<float> w(M * K), back(M * K);
        rng.fill(w, -2.0f, 2.0f);
        bool rt = true;
        for (GgufQ4 f : {GgufQ4::Q4_0, GgufQ4::Q4_1}) {
            auto q = quantize_gguf_q4(f, w.data(), M, K);
            dequantize_gguf_q4(f, q.data(), M, K, back.data());
            rt = rt && q.size() == pad4(gguf_q4_bytes(f, M, K));
            for (size_t g = 0; g < M * K / 32; ++g) {
                uint16_t h16;
                std::memcpy(&h16, q.data() + g * gguf_block_bytes(f), 2);
                const float d = std::fabs(fp16_to_f32(h16));
                for (size_t j = 0; j < 32; ++j) {
                    const size_t i = g * 32 + j;
                    // clamped side of Q4_0 (nibble 15 for +8 d) may be off by a full step, like llama.cpp
                    const float bound = d * (f == GgufQ4::Q4_0 ? 1.0f : 0.5f) + 4e-3f * std::fabs(w[i]) + 2e-3f;
                    if (std::fabs(w[i] - back[i]) > bound) rt = false;
                }
            }
            // double golden from raw bytes == double gemv over the float dequantization (to fp32 rounding)
            std::vector<float> x(K), y1(M), y2(M);
            rng.fill(x, -1.0f, 1.0f);
            ref::gemv_gguf_q4(f, q.data(), x.data(), y1.data(), M, K);
            ref::gemv(back.data(), x.data(), y2.data(), M, K);
            rt = rt && max_err(y1.data(), y2.data(), M) < 1e-6;
        }
        report(rt, "GGUF Q4_0/Q4_1 round trip (odd nb), raw-byte double golden == dequantized golden");
    }

    // grid_2d covers every group exactly once-or-more and respects max_x
    {
        bool g = true;
        for (uint64_t groups : {1ull, 1000ull, 65535ull, 65536ull, 200001ull}) {
            auto [x, y] = grid_2d(groups, 65535);
            g = g && x <= 65535 && uint64_t(x) * y >= groups && uint64_t(x) * (y - 1) < groups;
        }
        report(g, "grid_2d splits >65535 workgroups into (x, y) without overflow");
    }

    // --device parsing on a synthetic device list
    {
        std::vector<DeviceInfo> devs(4);
        devs[0].index = 0; devs[0].vendor = Vendor::Intel;    devs[0].type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        devs[1].index = 1; devs[1].vendor = Vendor::NVIDIA;   devs[1].type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        devs[2].index = 2; devs[2].vendor = Vendor::Software; devs[2].type = VK_PHYSICAL_DEVICE_TYPE_CPU;
        devs[3].index = 3; devs[3].vendor = Vendor::AMD;      devs[3].type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        devs[3].device_local_bytes = 16ull << 30;
        devs[1].device_local_bytes = 6ull << 30;
        bool p = select_devices(devs, "all") == std::vector<uint32_t>{0, 1, 2, 3} &&
                 select_devices(devs, "auto") == std::vector<uint32_t>{3} &&
                 select_devices(devs, "intel") == std::vector<uint32_t>{0} &&
                 select_devices(devs, "NVIDIA,intel") == std::vector<uint32_t>{1, 0} &&
                 select_devices(devs, "cpu") == std::vector<uint32_t>{2} &&
                 select_devices(devs, "2,2,0") == std::vector<uint32_t>{2, 0} &&
                 select_devices(devs, "apple").empty();
        bool threw_bad = false, threw_range = false;
        try { select_devices(devs, "geforce"); } catch (const std::invalid_argument&) { threw_bad = true; }
        try { select_devices(devs, "9"); } catch (const std::invalid_argument&) { threw_range = true; }
        report(p && threw_bad && threw_range, "--device all|auto|vendor|index parsing (auto prefers discrete, then VRAM)");
        report(classify_vendor(0x8086, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) == Vendor::Intel &&
                   classify_vendor(0x1002, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) == Vendor::AMD &&
                   classify_vendor(0x10DE, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) == Vendor::NVIDIA &&
                   classify_vendor(0x106B, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) == Vendor::Apple &&
                   classify_vendor(0x10005, VK_PHYSICAL_DEVICE_TYPE_CPU) == Vendor::Software,
               "vendor classification (Intel/AMD/NVIDIA/Apple/Software)");
    }

    // VkGgufBackend --vulkan-device resolution and weight budget (synthetic devices)
    {
        std::vector<DeviceInfo> devs(3);
        devs[0].index = 0; devs[0].vendor = Vendor::Intel; devs[0].type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        devs[0].name = "Intel(R) UHD Graphics (ADL-S GT1)"; devs[0].device_local_bytes = 16ull << 30; devs[0].unified_memory = true;
        devs[1].index = 1; devs[1].vendor = Vendor::NVIDIA; devs[1].type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        devs[1].name = "NVIDIA GeForce RTX 4050 Laptop GPU"; devs[1].device_local_bytes = 6ull << 30;
        devs[2].index = 2; devs[2].vendor = Vendor::Software; devs[2].type = VK_PHYSICAL_DEVICE_TYPE_CPU;
        devs[2].name = "llvmpipe (LLVM 20.1.2, 256 bits)"; devs[2].device_local_bytes = 32ull << 30;
        auto throws = [&](const std::vector<DeviceInfo>& d, const char* spec) {
            try { ink::vkb::pick_device(d, spec); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        const std::vector<DeviceInfo> sw_only{devs[2]}, igpu_sw{devs[0], devs[2]};
        bool p = ink::vkb::pick_device(devs, "") == 1 && ink::vkb::pick_device(devs, "auto") == 1 &&
                 ink::vkb::pick_device(devs, "intel") == 0 && ink::vkb::pick_device(devs, "UHD") == 0 &&
                 ink::vkb::pick_device(devs, "rtx") == 1 && ink::vkb::pick_device(devs, "NVIDIA") == 1 &&
                 ink::vkb::pick_device(devs, "llvmpipe") == 2 && ink::vkb::pick_device(devs, "lavapipe") == 2 &&
                 ink::vkb::pick_device(devs, "2") == 2 && ink::vkb::pick_device(igpu_sw, "") == 0 &&
                 throws(devs, "amd") && throws(devs, "7") && throws(sw_only, "") &&
                 ink::vkb::pick_device(sw_only, "llvmpipe") == 2;
        report(p, "--vulkan-device: auto = discrete > integrated (never llvmpipe), index, name/vendor substring");
        const uint64_t G = 1000000000ull;
        DeviceInfo nv = devs[1];
        bool b = ink::vkb::weight_budget_bytes(nv, 0.0, 64 * G) == (6ull << 30) / 10 * 7 &&
                 ink::vkb::weight_budget_bytes(nv, 3.0, 64 * G) == 3 * G;
        nv.device_local_budget = 2ull << 30;  // VK_EXT_memory_budget says only 2 GiB are free
        b = b && ink::vkb::weight_budget_bytes(nv, 0.0, 64 * G) == (2ull << 30) / 10 * 9;
        b = b && ink::vkb::weight_budget_bytes(devs[0], 0.0, 64 * G) == (16ull << 30) / 10 * 7 &&
            ink::vkb::weight_budget_bytes(devs[0], 0.0, 16 * G) == 12 * G &&
            ink::vkb::weight_budget_bytes(devs[0], 14.0, 16 * G) == 12 * G &&
            ink::vkb::weight_budget_bytes(devs[0], 0.0, 4 * G) == 3 * G;
        report(b, "Vulkan weight budget: --vram-budget, 70% heap, 90% EXT budget, iGPU <= 75% host envelope");

        const uint64_t MiB = 1ull << 20;
        bool c = ink::vkb::resident_kv_cap_bytes(false, 4000 * MiB, 1000 * MiB) == 1000 * MiB &&
                 ink::vkb::resident_kv_cap_bytes(true, 4000 * MiB, 1000 * MiB) == 4000 * MiB - 1000 * MiB - 4000 * MiB / 16 &&
                 ink::vkb::resident_kv_cap_bytes(true, 4000 * MiB, 3500 * MiB) == 1000 * MiB &&
                 ink::vkb::resident_kv_cap_bytes(true, 4000 * MiB, 5000 * MiB) == 1000 * MiB &&
                 ink::vkb::resident_kv_cap_bytes(true, 0, 0) == 0;
        report(c, "resident KV cap: discrete 25% of budget; shared RAM gets the budget the dense weights leave");

        const uint64_t kvd = 1024, layers = 28, big_range = 1ull << 32;
        const uint64_t fp32_16k = layers * 2 * 16384 * kvd * 4;
        auto p32 = ink::vkb::plan_resident_kv(fp32_16k, big_range, layers, kvd, 16384);
        auto p16 = ink::vkb::plan_resident_kv(fp32_16k - 1, big_range, layers, kvd, 16384);
        auto p16e = ink::vkb::plan_resident_kv(fp32_16k / 2, big_range, layers, kvd, 16384);
        auto none = ink::vkb::plan_resident_kv(fp32_16k / 2 - 1, big_range, layers, kvd, 16384);
        auto rng16 = ink::vkb::plan_resident_kv(fp32_16k, 16384 * kvd * 2, layers, kvd, 16384);
        auto rng0 = ink::vkb::plan_resident_kv(fp32_16k, 16384 * kvd * 2 - 1, layers, kvd, 16384);
        auto zero = ink::vkb::plan_resident_kv(fp32_16k, big_range, layers, kvd, 0);
        auto forced = ink::vkb::plan_resident_kv(fp32_16k, big_range, layers, kvd, 16384, true);
        bool pk = p32.seq == 16384 && p32.elem_bytes == 4 && p16.seq == 16384 && p16.elem_bytes == 2 &&
                  p16e.seq == 16384 && p16e.elem_bytes == 2 && none.seq == 0 && none.elem_bytes == 0 &&
                  rng16.seq == 16384 && rng16.elem_bytes == 2 && rng0.seq == 0 && zero.seq == 0 &&
                  forced.seq == 16384 && forced.elem_bytes == 2;
        report(pk, "resident KV plan: FP32 when the whole context fits, FP16 when only half does or forced, else none");
    }
}

// ---------------------------------------------------------------------------
// Device kernel parity
// ---------------------------------------------------------------------------
std::vector<float> rand_vec(Rng& rng, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    rng.fill(v, lo, hi);
    return v;
}

void run_one(VkContext& ctx, const std::function<void(VkBatch&)>& rec) {
    VkBatch b(ctx, 16);
    b.begin();
    rec(b);
    b.end();
    b.submit_wait();
}

uint32_t ggml_type_of(GgufFmt f) {
    switch (f) {
        case GgufFmt::Q4_0: return ink::gguf::GGML_Q4_0;
        case GgufFmt::Q4_1: return ink::gguf::GGML_Q4_1;
        case GgufFmt::Q8_0: return ink::gguf::GGML_Q8_0;
        case GgufFmt::Q4_K: return ink::gguf::GGML_Q4_K;
        case GgufFmt::Q5_K: return ink::gguf::GGML_Q5_K;
        default: return ink::gguf::GGML_Q6_K;
    }
}

// Native GGUF Q8_0 (34 B) / Q4_K (144 B) / Q5_K (176 B) / Q6_K (210 B) GEMV (T = 1) and batched GEMM (T = 4)
void gguf_kquant_parity(VkContext& ctx, const VkKernels& k, Rng& rng) {
    using Shape = std::pair<uint32_t, uint32_t>;
    const std::vector<Shape> s32 = {{513, 2048}, {77, 4128}, {1, 32}, {3, 96}, {9, 352}};
    const std::vector<Shape> s256 = {{513, 2048}, {77, 768}, {1, 256}, {9, 1280}, {130, 4352}};
    for (GgufFmt f : {GgufFmt::Q8_0, GgufFmt::Q4_K, GgufFmt::Q5_K, GgufFmt::Q6_K, GgufFmt::Q4_0, GgufFmt::Q4_1}) {
        const bool fresh = f == GgufFmt::Q8_0 || f == GgufFmt::Q4_K || f == GgufFmt::Q5_K || f == GgufFmt::Q6_K;
        const auto& shapes = gguf_fmt_block_elems(f) == 32 ? s32 : s256;
        const uint32_t type = ggml_type_of(f);
        char fname[48];
        std::snprintf(fname, sizeof(fname), "gemv_%s_gguf(%uB)", gguf_fmt_name(f), gguf_fmt_block_bytes(f));
        for (auto [M, K] : shapes) {
            if (!fresh && M != 77) continue;  // Q4_0 / Q4_1 single-token paths are covered above; batch one shape
            const size_t rb = ink::gguf::row_bytes(type, K), raw = size_t(M) * rb;
            if (raw != gguf_fmt_bytes(f, M, K)) {
                report(false, std::string(fname) + " row size disagrees with gguf_loader");
                continue;
            }
            auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f);
            std::vector<uint8_t> q(pad4(raw), 0);
            std::vector<float> deq(size_t(M) * K);
            for (uint32_t r = 0; r < M; ++r) {
                ink::gguf::quantize_row(type, W.data() + size_t(r) * K, q.data() + size_t(r) * rb, K);
                ink::gguf::dequant_row(type, q.data() + size_t(r) * rb, deq.data() + size_t(r) * K, K);
            }
            VkBuf bW = make_gguf_weight_buffer(ctx, q.data(), raw);
            for (uint32_t T : {1u, 4u}) {
                if (!fresh && T == 1) continue;
                auto x = rand_vec(rng, size_t(T) * K, -1.0f, 1.0f), y0 = rand_vec(rng, size_t(T) * M, -1.0f, 1.0f);
                VkBuf bx(ctx, x.size() * 4), by(ctx, y0.size() * 4);
                bx.upload(x);
                for (bool acc : {false, true}) {
                    std::vector<float> want = y0;
                    for (uint32_t t = 0; t < T; ++t)
                        ref::gemv(deq.data(), x.data() + size_t(t) * K, want.data() + size_t(t) * M, M, K, acc);
                    by.upload(y0);
                    run_one(ctx, [&](VkBatch& b) { k.gemv_gguf(b, f, bW, bx, by, M, K, acc, T); });
                    char nm[128];
                    std::snprintf(nm, sizeof(nm), "%s M=%u K=%u T=%u%s%s", fname, M, K, T, acc ? " +=" : "",
                                  rb % 4 ? " (row 2 mod 4 B)" : "");
                    parity(nm, by.download_vec<float>(y0.size()), want);
                }
            }
        }
    }
    // gemv_f32 batched
    for (auto [M, K] : {std::pair<uint32_t, uint32_t>{130, 1024}, {3, 4}}) {
        const uint32_t T = 4;
        auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, size_t(T) * K, -1.0f, 1.0f);
        auto y0 = rand_vec(rng, size_t(T) * M, -1.0f, 1.0f);
        VkBuf bW(ctx, W.size() * 4), bx(ctx, x.size() * 4), by(ctx, y0.size() * 4);
        bW.upload(W);
        bx.upload(x);
        for (bool acc : {false, true}) {
            std::vector<float> want = y0;
            for (uint32_t t = 0; t < T; ++t) ref::gemv(W.data(), x.data() + size_t(t) * K, want.data() + size_t(t) * M, M, K, acc);
            by.upload(y0);
            run_one(ctx, [&](VkBatch& b) { k.gemv_f32(b, bW, bx, by, M, K, acc, T); });
            parity("gemv_f32 M=" + std::to_string(M) + " K=" + std::to_string(K) + " T=4" + (acc ? " +=" : ""),
                   by.download_vec<float>(y0.size()), want);
        }
    }
    // T = 1 and T = 4 must agree bit for bit on token 0 (z only offsets x / y)
    {
        const uint32_t M = 37, K = 512;
        auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, size_t(4) * K, -1.0f, 1.0f);
        std::vector<uint8_t> q(pad4(gguf_fmt_bytes(GgufFmt::Q6_K, M, K)), 0);
        const size_t rb = ink::gguf::row_bytes(ink::gguf::GGML_Q6_K, K);
        for (uint32_t r = 0; r < M; ++r) ink::gguf::quantize_row(ink::gguf::GGML_Q6_K, W.data() + size_t(r) * K, q.data() + r * rb, K);
        VkBuf bW = make_gguf_weight_buffer(ctx, q.data(), size_t(M) * rb), bx(ctx, x.size() * 4), b1(ctx, M * 4), b4(ctx, 4 * M * 4);
        bx.upload(x);
        run_one(ctx, [&](VkBatch& b) {
            k.gemv_q6_k_gguf(b, bW, bx, b1, M, K, false, 1);
            k.gemv_q6_k_gguf(b, bW, bx, b4, M, K, false, 4);
        });
        const auto y1 = b1.download_vec<float>(M), y4 = b4.download_vec<float>(4 * M);
        report(std::memcmp(y1.data(), y4.data(), M * 4) == 0, "gemv_q6_k_gguf T=1 == token 0 of T=4 (bit-exact)");
    }
    // argument checks
    {
        const uint32_t M = 8, K = 256;
        std::vector<uint8_t> q(pad4(gguf_fmt_bytes(GgufFmt::Q4_K, M, K)), 0);
        VkBuf bW = make_gguf_weight_buffer(ctx, q.data(), q.size()), bx(ctx, K * 4), by(ctx, 4 * M * 4);
        auto throws = [&](auto&& fn) {
            try { run_one(ctx, fn); } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        const uint32_t zmax = ctx.info().max_wg_count[2];
        report(throws([&](VkBatch& b) { k.gemv_q4_k_gguf(b, bW, bx, by, M, K, false, 2); }) &&    // x holds 1 token
                   throws([&](VkBatch& b) { k.gemv_q4_k_gguf(b, bW, bx, by, M, 160, false, 1); }) &&  // K % 256
                   throws([&](VkBatch& b) { k.gemv_q4_k_gguf(b, bW, bx, by, M, K, false, 0); }) &&
                   (zmax == UINT32_MAX || throws([&](VkBatch& b) { k.gemv_q4_k_gguf(b, bW, bx, by, M, K, false, zmax + 1); })),
               "batched GGUF GEMM rejects short x/y bindings, K % block != 0, T = 0, T > maxWorkGroupCount.z");
    }
}

void kernel_parity(VkContext& ctx, const VkKernels& k) {
    Rng rng(42);

    for (auto [rows, n] : {std::pair<uint32_t, uint32_t>{3, 1000}, {2, 4096}, {1, 7}}) {
        auto x = rand_vec(rng, size_t(rows) * n, -3.0f, 3.0f), w = rand_vec(rng, n, 0.5f, 1.5f);
        std::vector<float> want(x.size());
        ref::rmsnorm(x.data(), w.data(), want.data(), rows, n, 1e-6f);
        VkBuf bx(ctx, x.size() * 4), bw(ctx, w.size() * 4), by(ctx, x.size() * 4);
        bx.upload(x);
        bw.upload(w);
        run_one(ctx, [&](VkBatch& b) { k.rmsnorm(b, bx, bw, by, rows, n, 1e-6f); });
        parity("rmsnorm_f32 rows=" + std::to_string(rows) + " n=" + std::to_string(n), by.download_vec<float>(x.size()), want);
    }

    for (uint32_t n : {1u, 1000u, 100003u}) {
        auto g = rand_vec(rng, n, -12.0f, 12.0f), u = rand_vec(rng, n, -2.0f, 2.0f);
        std::vector<float> want(n);
        ref::silu_mul(g.data(), u.data(), want.data(), n);
        VkBuf bg(ctx, n * 4), bu(ctx, n * 4), bo(ctx, n * 4);
        bg.upload(g);
        bu.upload(u);
        run_one(ctx, [&](VkBatch& b) { k.silu_mul(b, bg, bu, bo, n); });
        parity("silu_mul_f32 n=" + std::to_string(n), bo.download_vec<float>(n), want);
    }

    struct RopeCase { uint32_t pos, hd, heads; float theta; };
    for (auto c : {RopeCase{0, 64, 4, 10000.0f}, RopeCase{7, 128, 8, 10000.0f}, RopeCase{123, 64, 32, 500000.0f},
                   RopeCase{1023, 128, 8, 500000.0f}, RopeCase{32767, 128, 2, 1000000.0f},
                   RopeCase{131071, 128, 4, 10000000.0f}, RopeCase{spirv::kRopeMaxPos - 1, 64, 2, 10000.0f},
                   // fp32 floor(ph/2pi + 0.5) picks the adjacent period here (r = -3.1698 before the wrap fix)
                   RopeCase{1647492, 128, 4, 10000.0f}, RopeCase{1647492, 128, 4, 500000.0f}}) {
        auto x = rand_vec(rng, size_t(c.heads) * c.hd, -2.0f, 2.0f);
        auto want = x;
        ref::rope(want.data(), c.pos, c.hd, c.heads, c.theta);
        VkBuf bx(ctx, x.size() * 4);
        bx.upload(x);
        run_one(ctx, [&](VkBatch& b) { k.rope(b, bx, c.pos, c.hd, c.heads, c.theta); });
        char nm[96];
        std::snprintf(nm, sizeof(nm), "rope_f32 pos=%u hd=%u heads=%u theta=%.0f", c.pos, c.hd, c.heads, c.theta);
        parity(nm, bx.download_vec<float>(x.size()), want);
    }

    for (auto [M, K] : {std::pair<uint32_t, uint32_t>{513, 1024}, {64, 4096}, {3, 4}}) {
        auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, K, -1.0f, 1.0f);
        auto y0 = rand_vec(rng, M, -1.0f, 1.0f);
        for (bool acc : {false, true}) {
            std::vector<float> want = y0;
            ref::gemv(W.data(), x.data(), want.data(), M, K, acc);
            VkBuf bW(ctx, W.size() * 4), bx(ctx, K * 4), by(ctx, M * 4);
            bW.upload(W);
            bx.upload(x);
            by.upload(y0);
            run_one(ctx, [&](VkBatch& b) { k.gemv_f32(b, bW, bx, by, M, K, acc); });
            parity("gemv_f32 M=" + std::to_string(M) + " K=" + std::to_string(K) + (acc ? " +=" : ""),
                   by.download_vec<float>(M), want);
        }
    }

    for (auto [M, K] : {std::pair<uint32_t, uint32_t>{513, 2048}, {128, 14336}, {1, 32}}) {
        auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, K, -1.0f, 1.0f);
        auto q = quantize_q4_0(W.data(), M, K);
        dequantize_q4_0(q.data(), M, K, W.data());  // golden = exact GPU weights
        auto y0 = rand_vec(rng, M, -1.0f, 1.0f);
        for (bool acc : {false, true}) {
            std::vector<float> want = y0;
            ref::gemv(W.data(), x.data(), want.data(), M, K, acc);
            VkBuf bW(ctx, q.size() * 4), bx(ctx, K * 4), by(ctx, M * 4);
            bW.upload(q);
            bx.upload(x);
            by.upload(y0);
            run_one(ctx, [&](VkBatch& b) { k.gemv_q4_0(b, bW, bx, by, M, K, acc); });
            parity("gemv_q4_0 M=" + std::to_string(M) + " K=" + std::to_string(K) + (acc ? " +=" : ""),
                   by.download_vec<float>(M), want);
        }
    }

    // Native GGUF Q4_0 (18 B) / Q4_1 (20 B) straight from the raw tensor bytes vs the exact double golden.
    // nb odd (K = 96, 4128) makes consecutive blocks alternate between 4-byte and 2-byte alignment and
    // leaves M*nb*18 = 2 mod 4 (padded tail); M % 8 != 0 exercises the tail rows of the row tile.
    for (GgufQ4 f : {GgufQ4::Q4_0, GgufQ4::Q4_1}) {
        const char* fname = f == GgufQ4::Q4_0 ? "gemv_q4_0_gguf(18B)" : "gemv_q4_1_gguf(20B)";
        for (auto [M, K] : {std::pair<uint32_t, uint32_t>{513, 2048}, {128, 14336}, {1, 32}, {3, 96}, {77, 4128},
                            {2048, 8192}}) {
            auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, K, -1.0f, 1.0f);
            auto q = quantize_gguf_q4(f, W.data(), M, K);
            auto y0 = rand_vec(rng, M, -1.0f, 1.0f);
            const size_t raw = gguf_q4_bytes(f, M, K);
            VkBuf bW = make_gguf_weight_buffer(ctx, q.data(), raw), bx(ctx, K * 4), by(ctx, M * 4);
            bx.upload(x);
            for (bool acc : {false, true}) {
                std::vector<float> want = y0;
                ref::gemv_gguf_q4(f, q.data(), x.data(), want.data(), M, K, acc);
                by.upload(y0);
                run_one(ctx, [&](VkBatch& b) { k.gemv_gguf_q4(b, f, bW, bx, by, M, K, acc); });
                parity(std::string(fname) + " M=" + std::to_string(M) + " K=" + std::to_string(K) + (acc ? " +=" : ""),
                       by.download_vec<float>(M), want);
            }
        }
        // Tensor living inside a bigger "mmap'd file" buffer: bound at an aligned offset, no copy/requant.
        {
            const uint32_t M = 33, K = 160;  // nb = 5 (odd)
            auto W = rand_vec(rng, size_t(M) * K, -1.0f, 1.0f), x = rand_vec(rng, K, -1.0f, 1.0f);
            auto q = quantize_gguf_q4(f, W.data(), M, K);
            const uint64_t align = std::max<uint64_t>(32, ctx.info().min_storage_offset_align);
            const uint64_t off = ((1000 + align - 1) / align) * align, raw = gguf_q4_bytes(f, M, K);
            std::vector<uint8_t> file(off + pad4(raw), 0xA5);  // junk before and after the tensor
            std::memcpy(file.data() + off, q.data(), raw);
            VkBuf bfile(ctx, file.size()), bx(ctx, K * 4), by(ctx, M * 4);
            bfile.upload(file.data(), file.size());
            bx.upload(x);
            std::vector<float> want(M);
            ref::gemv_gguf_q4(f, q.data(), x.data(), want.data(), M, K);
            run_one(ctx, [&](VkBatch& b) { k.gemv_gguf_q4(b, f, BufView(bfile, off, pad4(raw)), bx, by, M, K); });
            parity(std::string(fname) + " tensor @offset " + std::to_string(off) + " of a file buffer",
                   by.download_vec<float>(M), want);
            bool threw = false;
            try {
                run_one(ctx, [&](VkBatch& b) { k.gemv_gguf_q4(b, f, BufView(bfile, off, raw - 4), bx, by, M, K); });
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            report(threw, std::string(fname) + " rejects a weight binding shorter than the padded tensor");
        }
    }

    // fp16 subnormal d/m scales must decode exactly (GLSL UnpackHalf2x16 may flush them to zero). One
    // row per scale pattern; nibbles and x are chosen so every product in a row has the same sign (no
    // cancellation), and x ~ 2^24 so the outputs are O(1): a flushed scale gives a relative error of 1
    // (parity()'s max(1, |ref|) floor would hide it), so the check is relative per row and got != 0.
    // nb = 3 (odd) puts Q4_0 blocks on both 4-byte and 2-byte offsets.
    for (GgufQ4 f : {GgufQ4::Q4_0, GgufQ4::Q4_1}) {
        const char* fname = f == GgufQ4::Q4_0 ? "gemv_q4_0_gguf(18B)" : "gemv_q4_1_gguf(20B)";
        // {d, m}: subnormals of both signs (min, max, mid), signed zero m, normal controls.
        const std::vector<std::pair<uint16_t, uint16_t>> scales = {
            {0x0001, 0x0001}, {0x03FF, 0x0200}, {0x8001, 0x8001}, {0x83FF, 0x8000}, {0x0200, 0x03FF},
            {0x0001, 0x0000}, {0x8200, 0x83FF}, {0x0400, 0x0001}, {0x3C00, 0x0002}};
        const uint32_t M = static_cast<uint32_t>(scales.size()), K = 96, nb = K / 32;  // M = 9: tail rows
        const size_t bb = gguf_block_bytes(f), raw = gguf_q4_bytes(f, M, K);
        Rng srng(f == GgufQ4::Q4_0 ? 401 : 402);  // own stream: leaves the shared rng sequence untouched
        std::vector<uint8_t> q(raw);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t b = 0; b < nb; ++b) {
                uint8_t* blk = q.data() + (size_t(r) * nb + b) * bb;
                std::memcpy(blk, &scales[r].first, 2);
                if (f == GgufQ4::Q4_1) std::memcpy(blk + 2, &scales[r].second, 2);
                // Q4_0: nibbles 9..15 (q - 8 > 0); Q4_1: 1..15 (d and m share a sign).
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint32_t lo = f == GgufQ4::Q4_0 ? 9 + srng.next() % 7 : 1 + srng.next() % 15;
                    const uint32_t hi = f == GgufQ4::Q4_0 ? 9 + srng.next() % 7 : 1 + srng.next() % 15;
                    blk[(f == GgufQ4::Q4_0 ? 2 : 4) + j] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        auto x = rand_vec(srng, K, 0.5f, 1.0f);
        for (float& v : x) v *= 0x1.0p24f;
        std::vector<float> want(M);
        ref::gemv_gguf_q4(f, q.data(), x.data(), want.data(), M, K);
        VkBuf bW = make_gguf_weight_buffer(ctx, q.data(), raw), bx(ctx, K * 4), by(ctx, M * 4);
        bx.upload(x);
        run_one(ctx, [&](VkBatch& b) { k.gemv_gguf_q4(b, f, bW, bx, by, M, K); });
        const auto got = by.download_vec<float>(M);
        bool ok = true;
        double worst = 0;
        size_t wi = 0;
        for (uint32_t r = 0; r < M; ++r) {
            const double rel = std::fabs(double(got[r]) - want[r]) / std::fabs(double(want[r]));
            if (!(rel <= worst)) worst = rel, wi = r;
            ok = ok && want[r] != 0.0f && got[r] != 0.0f && rel <= 1e-5;
        }
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s fp16 subnormal d/m exact (no flush) rel_err=%.2e worst d=0x%04X got=%.6g ref=%.6g",
                      fname, worst, scales[wi].first, double(got[wi]), double(want[wi]));
        report(ok, buf);
    }

    gguf_kquant_parity(ctx, k, rng);

    for (auto [rows, n, amp] : {std::tuple<uint32_t, uint32_t, float>{4, 1000, 20.0f}, {1, 151936, 30.0f}, {2, 1, 5.0f}}) {
        auto x = rand_vec(rng, size_t(rows) * n, -amp, amp);
        std::vector<float> want(x.size());
        ref::softmax(x.data(), want.data(), rows, n);
        VkBuf bx(ctx, x.size() * 4), by(ctx, x.size() * 4);
        bx.upload(x);
        run_one(ctx, [&](VkBatch& b) { k.softmax(b, bx, by, rows, n); });
        auto got = by.download_vec<float>(x.size());
        parity("softmax_f32 rows=" + std::to_string(rows) + " n=" + std::to_string(n), got, want);
        double s = 0;
        for (uint32_t i = 0; i < n; ++i) s += got[i];
        report(std::fabs(s - 1.0) < 1e-4, "softmax_f32 row sums to 1 (n=" + std::to_string(n) + ")");
    }

    struct AttnCase { uint32_t seq, heads, kv, D; };
    for (auto c : {AttnCase{1, 8, 2, 64}, AttnCase{77, 8, 2, 64}, AttnCase{300, 32, 8, 128}, AttnCase{1024, 16, 4, 128},
                   AttnCase{129, 4, 4, 256}, AttnCase{4096, 8, 1, 64}}) {
        auto q = rand_vec(rng, size_t(c.heads) * c.D, -1.0f, 1.0f);
        auto Kc = rand_vec(rng, size_t(c.seq) * c.kv * c.D, -1.0f, 1.0f);
        auto Vc = rand_vec(rng, size_t(c.seq) * c.kv * c.D, -1.0f, 1.0f);
        // Sharpen some rows so the online-softmax rescaling path is exercised with large score gaps.
        for (size_t i = 0; i < q.size(); i += 3) q[i] *= 4.0f;
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.D));
        std::vector<float> want(q.size());
        ref::attn_decode(q.data(), Kc.data(), Vc.data(), want.data(), c.seq, c.heads, c.kv, c.D, scale);
        VkBuf bq(ctx, q.size() * 4), bK(ctx, Kc.size() * 4), bV(ctx, Vc.size() * 4), bO(ctx, q.size() * 4);
        bq.upload(q);
        bK.upload(Kc);
        bV.upload(Vc);
        run_one(ctx, [&](VkBatch& b) { k.attn_decode(b, bq, bK, bV, bO, c.seq, c.heads, c.kv, c.D, scale); });
        char nm[96];
        std::snprintf(nm, sizeof(nm), "attn_decode_f32 seq=%u heads=%u kv=%u D=%u", c.seq, c.heads, c.kv, c.D);
        parity(nm, bO.download_vec<float>(q.size()), want);
    }
}

// Several threads share one VkContext + VkKernels: each records its own batches, fills the RoPE
// frequency cache with a fresh (head_dim, theta) and submits on the shared queue; staging uploads /
// downloads go through the shared command pool. Exercises the queue / pool / RoPE-cache mutexes.
void backend_file_upload_test(const DeviceInfo& di) {
    const std::string path = "/var/tmp/warpgrid_vk_upload_" + std::to_string((int)getpid()) + ".bin";
    const uint32_t K = 256, N = 96, head = 37;
    Rng rng(4321);
    auto W = rand_vec(rng, size_t(N) * K, -1.0f, 1.0f);
    auto x = rand_vec(rng, size_t(2) * K, -1.0f, 1.0f);
    {
        std::ofstream f(path, std::ios::binary);
        std::vector<char> pad(head, 7);
        f.write(pad.data(), (std::streamsize)pad.size());
        f.write(reinterpret_cast<const char*>(W.data()), (std::streamsize)(W.size() * 4));
        f.write(pad.data(), 11);
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    const size_t len = size_t(head) + W.size() * 4 + 11;
    void* map = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    bool ok = map != MAP_FAILED;
    if (ok) {
        const uint8_t* base = static_cast<const uint8_t*>(map);
        ink::VkGgufBackend file_be, heap_be;
        file_be.init(std::to_string(di.index), 0.0);
        heap_be.init(std::to_string(di.index), 0.0);
        file_be.set_weight_source(path, base, len);
        const int idf = file_be.upload(ink::gguf::GGML_F32, base + head, K, N);
        const uint64_t after_mapped = file_be.file_upload_bytes();
        const int idh = heap_be.upload(ink::gguf::GGML_F32, reinterpret_cast<const uint8_t*>(W.data()), K, N);
        const int idx = file_be.upload(ink::gguf::GGML_F32, reinterpret_cast<const uint8_t*>(W.data()), K, N);
        std::vector<float> yf(size_t(2) * N), yh(size_t(2) * N), yx(size_t(2) * N);
        ok = idf >= 0 && idh >= 0 && idx >= 0 && after_mapped == uint64_t(W.size()) * 4 &&
             file_be.file_upload_bytes() == after_mapped && heap_be.file_upload_bytes() == 0;
        if (ok) {
            file_be.matmul(idf, x.data(), 2, yf.data());
            heap_be.matmul(idh, x.data(), 2, yh.data());
            file_be.matmul(idx, x.data(), 2, yx.data());
            ok = yf == yh && yx == yh;
        }
        ::munmap(map, len);
    }
    ::unlink(path.c_str());
    report(ok, "VkGgufBackend uploads weights inside the registered GGUF mapping by file read, bit-identical to a memory upload");
}

void concurrency_test(VkContext& ctx, const VkKernels& k) {
    constexpr int kThreads = 4, kIters = 6;
    std::vector<int> bad(kThreads, 0);
    std::vector<std::string> err(kThreads);
    std::vector<std::thread> th;
    for (int t = 0; t < kThreads; ++t) {
        th.emplace_back([&, t] {
            try {
                Rng rng(1000 + t);
                for (int it = 0; it < kIters; ++it) {
                    const uint32_t hd = 64, heads = 4, pos = 77 + 13 * it;
                    const float theta = 10000.0f + 1000.0f * (t * kIters + it);  // new cache entry every time
                    auto x = rand_vec(rng, size_t(heads) * hd, -2.0f, 2.0f);
                    auto want = x;
                    ref::rope(want.data(), pos, hd, heads, theta);
                    VkBuf bx(ctx, x.size() * 4);
                    bx.upload(x);
                    run_one(ctx, [&](VkBatch& b) { k.rope(b, bx, pos, hd, heads, theta); });
                    auto got = bx.download_vec<float>(x.size());
                    if (max_err(got.data(), want.data(), got.size()) > kTol) ++bad[t];
                }
            } catch (const std::exception& e) {
                err[t] = e.what();
                ++bad[t];
            }
        });
    }
    for (auto& t : th) t.join();
    int total_bad = 0;
    std::string msg;
    for (int t = 0; t < kThreads; ++t) {
        total_bad += bad[t];
        if (!err[t].empty()) msg += " [" + err[t] + "]";
    }
    report(total_bad == 0, std::to_string(kThreads) + " threads x " + std::to_string(kIters) +
                               " concurrent rope+submit on one context (queue/pool/RoPE-cache mutexes)" + msg);
}

// ---------------------------------------------------------------------------
// Bandwidth + transformer block benchmark
// ---------------------------------------------------------------------------
constexpr WeightFormat kFormats[] = {WeightFormat::F32, WeightFormat::Q4_0, WeightFormat::GGUF_Q4_0,
                                     WeightFormat::GGUF_Q4_1};

struct DeviceSummary {
    std::string name;
    int passed = 0, failed = 0;
    double gemv_gbps[4] = {0, 0, 0, 0};             // per WeightFormat
    double block_ms[4] = {-1, -1, -1, -1}, block_gbps[4] = {0, 0, 0, 0};
    double l1b_gguf_ms = -1, l1b_gguf_gbps = 0;     // llama-1b GGUF Q4_0 (18 B) layer, every device
    uint32_t layers = 0;
    std::string shape;
    std::string error;
};

size_t weight_bytes_of(WeightFormat f, uint32_t M, uint32_t K) {
    switch (f) {
        case WeightFormat::Q4_0: return q4_0_words(M, K) * 4;
        case WeightFormat::GGUF_Q4_0: return gguf_q4_bytes(GgufQ4::Q4_0, M, K);
        case WeightFormat::GGUF_Q4_1: return gguf_q4_bytes(GgufQ4::Q4_1, M, K);
        default: return size_t(M) * K * 4;
    }
}

double gemv_bandwidth(VkContext& ctx, const VkKernels& k, WeightFormat f, uint32_t M, uint32_t K, int iters) {
    Rng rng(99);
    const size_t wbytes = weight_bytes_of(f, M, K);
    VkBuf bW(ctx, pad4(wbytes)), bx(ctx, K * 4), by(ctx, M * 4);
    {
        // Content does not matter for bandwidth; fill in 64 MiB chunks to bound host memory.
        // Masks keep f32 values / f32 scales finite and fp16 scales (GGUF) finite and < 1.
        const uint32_t mask = f == WeightFormat::GGUF_Q4_0 || f == WeightFormat::GGUF_Q4_1 ? 0x3B7F3B7Fu : 0x3F7F7F7Fu;
        std::vector<uint32_t> chunk(std::min<size_t>(pad4(wbytes) / 4, 16u << 20));
        for (auto& v : chunk) v = static_cast<uint32_t>(rng.next()) & mask;
        for (size_t off = 0; off < pad4(wbytes); off += chunk.size() * 4)
            bW.upload(chunk.data(), std::min<size_t>(chunk.size() * 4, pad4(wbytes) - off), off);
        bx.upload(rand_vec(rng, K, -1.0f, 1.0f));
    }
    const int reps = 10;
    VkBatch b(ctx, reps + 2);
    b.begin();
    for (int r = 0; r < reps; ++r) {
        switch (f) {
            case WeightFormat::Q4_0: k.gemv_q4_0(b, bW, bx, by, M, K); break;
            case WeightFormat::GGUF_Q4_0: k.gemv_q4_0_gguf(b, bW, bx, by, M, K); break;
            case WeightFormat::GGUF_Q4_1: k.gemv_q4_1_gguf(b, bW, bx, by, M, K); break;
            default: k.gemv_f32(b, bW, bx, by, M, K);
        }
        b.barrier();
    }
    b.end();
    b.submit_wait();
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) {
        double w = b.submit_wait();
        t.push_back(b.last_gpu_ms() > 0 ? b.last_gpu_ms() : w);
    }
    std::sort(t.begin(), t.end());
    const double ms = t[t.size() / 2] / reps;
    return (static_cast<double>(wbytes) + K * 4.0 + M * 4.0) / (ms * 1e-3) / 1e9;
}

struct Options {
    std::string device = "all";
    std::string shape = "auto";
    bool list_only = false;
    bool bench = true;
    bool require_device = false;
    int iters = 10;
};

uint32_t layers_of(const std::string& shape) { return shape == "llama-8b" ? 32 : shape == "llama-1b" ? 16 : 1; }

DeviceSummary run_device(const Instance& inst, const DeviceInfo& di, const Options& opt) {
    DeviceSummary s;
    s.name = di.name;
    const int p0 = g_passed, f0 = g_failed;
    std::printf("\n== device [%u] %s (%s, %s) ==\n", di.index, di.name.c_str(), vendor_name(di.vendor),
                device_type_name(di.type));
    try {
        VkContext ctx(inst, di);
        VkKernels k(ctx);
        report(true, "19 compute pipelines created from runtime-built SPIR-V");
        kernel_parity(ctx, k);
        // Marco A1 full-layer resident kernels parity: rope_batch (NeoX + Llama norm), add_bias, kv_write, attn_causal.
        {
            Rng rrng(7711);
            const uint32_t T = 4, Hq = 8, Hkv = 2, D = 64, pos0 = 137;
            const float theta = 500000.0f, mscale = 1.05f;
            auto fr = VkKernels::rope_freq_table(D, theta);
            VkBuf bfr(ctx, fr.size() * 4);
            bfr.upload(fr);
            for (bool neox : {true, false}) {
                auto x = rand_vec(rrng, size_t(T) * Hq * D, -2.0f, 2.0f);
                auto want = x;
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t h = 0; h < Hq; ++h) {
                        float* p = want.data() + (size_t(t) * Hq + h) * D;
                        for (uint32_t i = 0; i < D / 2; ++i) {
                            const double ang = double(pos0 + t) * std::pow(double(theta), -2.0 * i / double(D));
                            const double c = std::cos(ang) * mscale, s = std::sin(ang) * mscale;
                            const uint32_t i0 = neox ? i : 2 * i, i1 = neox ? (i + D / 2) : (2 * i + 1);
                            const double v0 = p[i0], v1 = p[i1];
                            p[i0] = static_cast<float>(v0 * c - v1 * s);
                            p[i1] = static_cast<float>(v0 * s + v1 * c);
                        }
                    }
                }
                VkBuf bx(ctx, x.size() * 4);
                bx.upload(x);
                VkBatch b(ctx, 8);
                b.begin();
                k.rope_batch(b, bx, bfr, pos0, D, Hq, D, neox, mscale, T);
                b.end();
                b.submit_wait();
                auto got = bx.download_vec<float>(x.size());
                parity(neox ? "rope_batch_f32 (NeoX T=4 + mscale)" : "rope_batch_f32 (Llama-norm T=4 + mscale)", got, want);
            }
            // add_bias_f32 (T=4)
            {
                const uint32_t N = 513;
                auto y = rand_vec(rrng, size_t(T) * N, -1.0f, 1.0f), bs = rand_vec(rrng, N, -0.5f, 0.5f);
                auto want = y;
                for (uint32_t t = 0; t < T; ++t)
                    for (uint32_t i = 0; i < N; ++i) want[size_t(t) * N + i] += bs[i];
                VkBuf by(ctx, y.size() * 4), bb(ctx, bs.size() * 4);
                by.upload(y); bb.upload(bs);
                VkBatch b(ctx, 8);
                b.begin();
                k.add_bias(b, by, bb, N, T);
                b.end();
                b.submit_wait();
                parity("add_bias_f32 (T=4 N=513)", by.download_vec<float>(y.size()), want);
            }
            // kv_write_f32 + attn_causal_f32 (full causal + sliding window)
            {
                const uint32_t S0 = 12, kvd = Hkv * D, qd = Hq * D;
                auto Kfull = rand_vec(rrng, size_t(S0 + T) * kvd, -1.0f, 1.0f);
                auto Vfull = rand_vec(rrng, size_t(S0 + T) * kvd, -1.0f, 1.0f);
                auto Q = rand_vec(rrng, size_t(T) * qd, -1.0f, 1.0f);
                std::vector<float> Knew(Kfull.begin() + S0 * kvd, Kfull.end());
                std::vector<float> Vnew(Vfull.begin() + S0 * kvd, Vfull.end());
                std::vector<float> Kinit = Kfull, Vinit = Vfull;
                for (size_t i = size_t(S0) * kvd; i < Kinit.size(); ++i) { Kinit[i] = 0.0f; Vinit[i] = 0.0f; }
                VkBuf bK(ctx, Kinit.size() * 4), bV(ctx, Vinit.size() * 4), bKn(ctx, Knew.size() * 4),
                      bVn(ctx, Vnew.size() * 4), bQ(ctx, Q.size() * 4), bO(ctx, Q.size() * 4);
                bK.upload(Kinit); bV.upload(Vinit); bKn.upload(Knew); bVn.upload(Vnew); bQ.upload(Q);
                const float scale = 1.0f / std::sqrt(float(D));
                for (uint32_t win : {0u, 6u}) {
                    VkBatch b(ctx, 8);
                    b.begin();
                    k.kv_write(b, bKn, bVn, bK, bV, S0, kvd, T);
                    b.barrier();
                    k.attn_causal(b, bQ, bK, bV, bO, S0, Hq, Hkv, D, win, scale, T);
                    b.end();
                    b.submit_wait();
                    std::vector<float> want(size_t(T) * qd);
                    for (uint32_t t = 0; t < T; ++t) {
                        const uint32_t end_p = S0 + t + 1;
                        const uint32_t lo = (win > 0 && end_p > win) ? (end_p - win) : 0;
                        ref::attn_decode(Q.data() + size_t(t) * qd, Kfull.data() + size_t(lo) * kvd,
                                         Vfull.data() + size_t(lo) * kvd, want.data() + size_t(t) * qd,
                                         end_p - lo, Hq, Hkv, D, scale);
                    }
                    parity(win == 0 ? "kv_write + attn_causal_f32 (full causal T=4)"
                                    : "kv_write + attn_causal_f32 (sliding window=6 T=4)",
                           bO.download_vec<float>(want.size()), want);
                }
            }
            {
                const uint32_t S0 = 12, kvd = Hkv * D, qd = Hq * D;
                auto Kfull = rand_vec(rrng, size_t(S0 + T) * kvd, -1.0f, 1.0f);
                auto Vfull = rand_vec(rrng, size_t(S0 + T) * kvd, -1.0f, 1.0f);
                auto Q = rand_vec(rrng, size_t(T) * qd, -1.0f, 1.0f);
                std::vector<float> Knew(Kfull.begin() + S0 * kvd, Kfull.end());
                std::vector<float> Vnew(Vfull.begin() + S0 * kvd, Vfull.end());
                std::vector<uint16_t> Kh(Kfull.size()), Vh(Vfull.size());
                std::vector<float> Kr(Kfull.size()), Vr(Vfull.size());
                for (size_t i = 0; i < Kfull.size(); ++i) {
                    Kh[i] = ink::gguf::f32_to_fp16(Kfull[i]);
                    Vh[i] = ink::gguf::f32_to_fp16(Vfull[i]);
                    Kr[i] = ink::gguf::fp16_to_f32(Kh[i]);
                    Vr[i] = ink::gguf::fp16_to_f32(Vh[i]);
                }
                std::vector<uint16_t> Kinit = Kh, Vinit = Vh;
                for (size_t i = size_t(S0) * kvd; i < Kinit.size(); ++i) { Kinit[i] = 0x7E00u; Vinit[i] = 0x7E00u; }
                VkBuf bK(ctx, Kinit.size() * 2), bV(ctx, Vinit.size() * 2), bKn(ctx, Knew.size() * 4),
                      bVn(ctx, Vnew.size() * 4), bQ(ctx, Q.size() * 4), bO(ctx, Q.size() * 4);
                bK.upload(Kinit); bV.upload(Vinit); bKn.upload(Knew); bVn.upload(Vnew); bQ.upload(Q);
                const float scale = 1.0f / std::sqrt(float(D));
                bool written_ok = false;
                for (uint32_t win : {0u, 6u}) {
                    VkBatch b(ctx, 8);
                    b.begin();
                    k.kv_write(b, bKn, bVn, bK, bV, S0, kvd, T, true);
                    b.barrier();
                    k.attn_causal(b, bQ, bK, bV, bO, S0, Hq, Hkv, D, win, scale, T, true);
                    b.end();
                    b.submit_wait();
                    std::vector<float> want(size_t(T) * qd);
                    for (uint32_t t = 0; t < T; ++t) {
                        const uint32_t end_p = S0 + t + 1;
                        const uint32_t lo = (win > 0 && end_p > win) ? (end_p - win) : 0;
                        ref::attn_decode(Q.data() + size_t(t) * qd, Kr.data() + size_t(lo) * kvd,
                                         Vr.data() + size_t(lo) * kvd, want.data() + size_t(t) * qd,
                                         end_p - lo, Hq, Hkv, D, scale);
                    }
                    parity(win == 0 ? "kv_write_f16 + attn_causal_f16kv (full causal T=4)"
                                    : "kv_write_f16 + attn_causal_f16kv (sliding window=6 T=4)",
                           bO.download_vec<float>(want.size()), want, 2e-3);
                    if (win == 0) {
                        const auto kh = bK.download_vec<uint16_t>(Kh.size());
                        const auto vh = bV.download_vec<uint16_t>(Vh.size());
                        size_t close = 0;
                        for (size_t i = size_t(S0) * kvd; i < Kh.size(); ++i) {
                            const int dk = int(kh[i]) - int(Kh[i]), dv = int(vh[i]) - int(Vh[i]);
                            close += (dk >= -1 && dk <= 1 && dv >= -1 && dv <= 1) ? 1 : 0;
                        }
                        written_ok = close == Kh.size() - size_t(S0) * kvd &&
                                     std::equal(kh.begin(), kh.begin() + size_t(S0) * kvd, Kh.begin());
                    }
                }
                report(written_ok, "kv_write_f16 packs new K/V to fp16 (within 1 ulp) and leaves older positions untouched");
                bool threw = false;
                try {
                    VkBatch b(ctx, 4);
                    b.begin();
                    k.kv_write(b, bKn, bVn, bK, bV, S0 + 1, kvd, T, true);
                    b.end();
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                report(threw, "kv_write_f16 rejects a range past the end of the fp16 cache");
            }
        }
        concurrency_test(ctx, k);
        backend_file_upload_test(di);

        if (opt.bench) {
            const bool gpu = di.is_gpu();
            // GEMV bandwidth: 128 MiB FP32 matrix on GPUs (well above any LLC), 16 MiB on CPU devices.
            uint32_t M = gpu ? 8192 : 2048, K = 4096;
            const uint64_t maxbytes = std::min<uint64_t>(di.max_storage_buffer_range, di.device_local_bytes / 4);
            while (uint64_t(M) * K * 4 > maxbytes && M > 256) M /= 2;
            std::printf("  gemv %ux%u (weight bytes streamed):", M, K);
            for (WeightFormat f : kFormats) {
                s.gemv_gbps[static_cast<int>(f)] = gemv_bandwidth(ctx, k, f, M, K, opt.iters);
                std::printf("  %s %.1f GB/s", weight_format_name(f), s.gemv_gbps[static_cast<int>(f)]);
            }
            std::printf("\n");
            auto run_block = [&](const BlockShape& S, WeightFormat f, int iters, uint32_t lps, uint32_t layers) {
                BlockResult r = bench_transformer_block(ctx, k, S, f, iters, lps);
                // End-to-end layer (K up to 14336 reductions, 13 dispatches) vs double golden.
                char nm[160];
                std::snprintf(nm, sizeof(nm), "transformer block %s %s (13 dispatches) vs CPU golden max_err=%.2e (tol 1e-4)",
                              S.name.c_str(), weight_format_name(f), r.max_err);
                report(r.verified && r.max_err <= kTol, nm);
                const double ms = r.ms_gpu > 0 ? r.ms_gpu : r.ms_wall;
                std::printf("  block %-8s %-14s: %.3f ms/layer (gpu %s, wall %.3f) %.1f MiB/layer -> %.1f GB/s; "
                            "~%.1f tok/s for %u layers (no lm_head)\n",
                            S.name.c_str(), weight_format_name(f), ms, r.ms_gpu > 0 ? "ts" : "n/a", r.ms_wall,
                            r.bytes / (1 << 20), r.gbps, 1000.0 / (ms * layers), layers);
                return std::pair<double, double>{ms, r.gbps};
            };

            std::string shape = opt.shape;
            if (shape == "auto") shape = gpu ? "llama-1b" : "tiny";
            BlockShape S = shape == "llama-8b" ? BlockShape::llama_8b() : shape == "llama-1b" ? BlockShape::llama_1b()
                                                                                           : BlockShape::tiny();
            s.shape = S.name;
            // Not a failure: e.g. lavapipe caps maxStorageBufferRange at 128 MiB, below one llama-8b FP32 matrix.
            const bool fits = S.largest_matrix_bytes() <= di.max_storage_buffer_range &&
                              S.weight_elems() * 4 <= di.device_local_bytes / 2;
            if (!fits)
                std::printf("  block %s SKIPPED: %.0f MiB matrix vs maxStorageBufferRange %.0f MiB / %.0f MiB memory\n",
                            S.name.c_str(), S.largest_matrix_bytes() / 1048576.0, di.max_storage_buffer_range / 1048576.0,
                            di.device_local_bytes / 1048576.0);
            s.layers = layers_of(S.name);
            const int block_iters = gpu ? opt.iters : 2;
            const uint32_t lps = gpu ? 8 : 1;
            for (WeightFormat f : kFormats) {
                if (!fits) break;
                auto [ms, gbps] = run_block(S, f, block_iters, lps, s.layers);
                s.block_ms[static_cast<int>(f)] = ms;
                s.block_gbps[static_cast<int>(f)] = gbps;
                if (S.name == "llama-1b" && f == WeightFormat::GGUF_Q4_0) s.l1b_gguf_ms = ms, s.l1b_gguf_gbps = gbps;
            }
            // llama-1b with native GGUF Q4_0 (18 B) weights on every device (CPU devices default to `tiny`
            // above; a Q4 llama-1b layer is ~40 MiB, well inside lavapipe's 128 MiB SSBO range).
            if (s.l1b_gguf_ms < 0) {
                const BlockShape L = BlockShape::llama_1b();
                if (uint64_t(L.ffn) * L.hidden / 32 * 18 <= di.max_storage_buffer_range &&
                    L.weight_elems() <= di.device_local_bytes / 2) {
                    auto [ms, gbps] = run_block(L, WeightFormat::GGUF_Q4_0, gpu ? opt.iters : 2, gpu ? 8 : 1,
                                                layers_of(L.name));
                    s.l1b_gguf_ms = ms;
                    s.l1b_gguf_gbps = gbps;
                }
            }
        }
    } catch (const std::exception& e) {
        s.error = e.what();
        report(false, std::string("device error: ") + e.what());
    }
    s.passed = g_passed - p0;
    s.failed = g_failed - f0;
    return s;
}

void usage(const char* argv0) {
    std::printf(
        "usage: %s [--list-devices] [--device all|auto|intel|amd|nvidia|apple|cpu|<idx>[,...]]\n"
        "          [--shape auto|tiny|llama-1b|llama-8b] [--no-bench] [--iters N] [--require-device]\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage(argv[0]);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--list-devices") opt.list_only = true;
        else if (a == "--device") opt.device = next();
        else if (a == "--shape") opt.shape = next();
        else if (a == "--no-bench") opt.bench = false;
        else if (a == "--iters") opt.iters = std::max(1, std::atoi(next().c_str()));
        else if (a == "--require-device") opt.require_device = true;
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { usage(argv[0]); return 2; }
    }
    if (opt.shape != "auto" && opt.shape != "tiny" && opt.shape != "llama-1b" && opt.shape != "llama-8b") {
        usage(argv[0]);
        return 2;
    }

    if (!opt.list_only) host_tests();

    std::unique_ptr<Instance> inst;
    try {
        inst = std::make_unique<Instance>();
    } catch (const std::exception& e) {
        std::printf("\nVulkan unavailable: %s\n", e.what());
    }
    const size_t ndev = inst ? inst->devices().size() : 0;
    std::printf("\n== Vulkan devices (instance api %s) ==\n",
                inst ? (std::to_string(VK_API_VERSION_MAJOR(inst->api_version())) + "." +
                        std::to_string(VK_API_VERSION_MINOR(inst->api_version()))).c_str()
                     : "n/a");
    if (inst)
        for (const auto& d : inst->devices()) print_device(d);
    if (ndev == 0) std::printf("  (none)\n");
    if (opt.list_only) return ndev ? 0 : 1;

    std::vector<DeviceSummary> sums;
    if (ndev) {
        std::vector<uint32_t> sel;
        try {
            sel = select_devices(inst->devices(), opt.device);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
        if (sel.empty()) {
            std::printf("\nno device matches --device %s\n", opt.device.c_str());
            report(!opt.require_device, "--device " + opt.device + " matched at least one device");
        }
        for (uint32_t idx : sel) sums.push_back(run_device(*inst, inst->devices()[idx], opt));
    } else {
        report(!opt.require_device, "at least one Vulkan device present (--require-device)");
    }

    std::printf("\n== summary ==\n");
    for (const auto& s : sums) {
        std::printf("  %-40s %3d pass %2d fail", s.name.c_str(), s.passed, s.failed);
        if (s.gemv_gbps[0] > 0) {
            std::printf("\n      gemv GB/s: f32 %.1f | q4_0 %.1f | gguf-q4_0(18B) %.1f | gguf-q4_1(20B) %.1f", s.gemv_gbps[0],
                        s.gemv_gbps[1], s.gemv_gbps[2], s.gemv_gbps[3]);
            std::printf("\n      %s layer ms: f32 %.3f | q4_0 %.3f | gguf-q4_0 %.3f | gguf-q4_1 %.3f", s.shape.c_str(),
                        s.block_ms[0], s.block_ms[1], s.block_ms[2], s.block_ms[3]);
            if (s.l1b_gguf_ms > 0)
                std::printf("\n      llama-1b GGUF Q4_0(18B) layer: %.3f ms (%.1f GB/s)", s.l1b_gguf_ms, s.l1b_gguf_gbps);
        }
        std::printf("\n");
    }
    std::printf("SPIR-V codegen: %.3f ms cold, %.3f ms warm (%zu kernels, pure C++20)\n", g_spirv_cold_ms, g_spirv_warm_ms,
                warpgrid::vulkan::spirv::shaders().size());
    std::printf("TOTAL: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
