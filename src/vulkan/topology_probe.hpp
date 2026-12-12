#pragma once
// WarpGrid SPEC-04 Marco PC-1: Vulkan Heterogeneous Multi-GPU Topology Probe & Proportional TP Planner.
//
// Probes every selected Vulkan device in <100 ms total:
//   - BW_vram[i]     : device-local streaming bandwidth (GB/s)
//   - BW_h2d/d2h[i]  : host<->device PCIe/UMA link bandwidth (GB/s)
//   - sync_lat_us[i] : small-vector (10 KiB) ReBAR/mapped submit+fence roundtrip latency (us)
//   - has_rebar[i]   : discrete GPU with >256 MiB DEVICE_LOCAL|HOST_VISIBLE heap (zero-staging <=64 KiB)
//   - is_uma[i]      : unified memory (iGPU / APU / CPU rasterizer)
//   - has_dma_buf[i] : VK_KHR_external_memory_fd + VK_EXT_external_memory_dma_buf support
//   - has_ext_host[i]: VK_EXT_external_memory_host support
//
// Anti-straggler roofline guard (plan_heterogeneous_tp):
//   - Never mixes UMA iGPUs into a discrete Tensor Parallel group unless tp_force == true.
//   - Only adds GPU k to the TP group if estimated step time t_tp < t_single_best (strict net gain),
//     computing proportional bandwidth weights w_i = BW_vram[i] / sum(BW_vram[j]).
//   - Slower / chipset-attached GPUs are assigned ExpertOrPipeline or Auxiliary roles automatically.
#include "vulkan_runtime.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace warpgrid::vulkan {

enum class GpuRole : uint8_t {
    TensorParallel = 0,
    ExpertOrPipeline = 1,
    Auxiliary = 2,
    Excluded = 3,
};

inline const char* gpu_role_name(GpuRole r) {
    switch (r) {
        case GpuRole::TensorParallel: return "TP";
        case GpuRole::ExpertOrPipeline: return "Expert/Pipeline";
        case GpuRole::Auxiliary: return "Auxiliary";
        default: return "Excluded";
    }
}

struct GpuTopologyEntry {
    DeviceInfo info;
    double bw_vram_gbps = 0.0;
    double bw_h2d_gbps = 0.0;
    double bw_d2h_gbps = 0.0;
    double sync_lat_us = 0.0;
    bool has_rebar = false;
    bool is_uma = false;
    bool has_dma_buf = false;
    bool has_external_host = false;
    GpuRole role = GpuRole::Excluded;
    double tp_weight = 0.0;
};

struct TpPlan {
    std::vector<uint32_t> tp_entry_indices;   // indices into the probed GpuTopologyEntry vector
    std::vector<double> tp_weights;           // sum == 1.0, proportional to bw_vram_gbps
    std::vector<uint32_t> aux_entry_indices;  // Expert/Pipeline/Auxiliary entries
    bool anti_straggler_triggered = false;
    bool forced = false;
    double single_best_step_ms = 0.0;
    double tp_est_step_ms = 0.0;
    double aggregate_bw_gbps = 0.0;
    std::string summary;
};

struct ShardSlice {
    uint32_t offset = 0;
    uint32_t count = 0;
};

// Partition `total` units proportionally to `weights` aligned to `align` (with total % align == 0).
// Guarantees exact coverage (sum(count) == total), contiguous non-overlapping ranges, and gives
// every positive-weight shard >= align units whenever total / align >= num_positive_weights.
inline std::vector<ShardSlice> partition_units(uint32_t total, const std::vector<double>& weights, uint32_t align = 1) {
    if (align == 0) align = 1;
    if (weights.empty()) throw std::invalid_argument("partition_units: empty weights");
    if (total % align != 0) throw std::invalid_argument("partition_units: total must be a multiple of align");
    const uint32_t units = total / align;
    const size_t n = weights.size();
    std::vector<ShardSlice> out(n);
    if (units == 0) return out;

    double wsum = 0.0;
    std::vector<double> nw(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        nw[i] = (std::isfinite(weights[i]) && weights[i] > 0.0) ? weights[i] : 0.0;
        wsum += nw[i];
    }
    if (wsum <= 0.0) {
        for (size_t i = 0; i < n; ++i) nw[i] = 1.0 / static_cast<double>(n);
    } else {
        for (size_t i = 0; i < n; ++i) nw[i] /= wsum;
    }

    std::vector<uint32_t> counts(n, 0);
    std::vector<double> frac(n, 0.0);
    uint32_t assigned = 0;
    for (size_t i = 0; i < n; ++i) {
        const double exact = nw[i] * static_cast<double>(units);
        counts[i] = static_cast<uint32_t>(std::floor(exact));
        frac[i] = exact - static_cast<double>(counts[i]);
        assigned += counts[i];
    }
    // Ensure any positive-weight GPU gets at least 1 unit when units >= active GPUs.
    // Clear frac[i] on zero-bumped shards so the Hamilton remainder loop never awards them a 2nd unit.
    size_t pos_cnt = 0;
    for (size_t i = 0; i < n; ++i)
        if (nw[i] > 0.0) ++pos_cnt;
    if (units >= pos_cnt) {
        for (size_t i = 0; i < n; ++i) {
            if (nw[i] > 0.0 && counts[i] == 0) {
                counts[i] = 1;
                frac[i] = -1.0;
                ++assigned;
            }
        }
        // If we over-assigned by bumping zeros, trim from the largest shard(s), breaking ties by lowest frac.
        while (assigned > units) {
            size_t best = 0;
            for (size_t i = 1; i < n; ++i) {
                if (counts[i] > counts[best] || (counts[i] == counts[best] && frac[i] < frac[best])) best = i;
            }
            if (counts[best] <= 1) break;
            --counts[best];
            --assigned;
        }
    }
    // Distribute remaining units by largest fractional remainder (Hamilton / largest-remainder method).
    while (assigned < units) {
        size_t best = 0;
        double best_f = -1.0;
        for (size_t i = 0; i < n; ++i) {
            if (nw[i] > 0.0 && frac[i] > best_f) {
                best_f = frac[i];
                best = i;
            }
        }
        ++counts[best];
        frac[best] = -1.0;
        ++assigned;
    }

    uint32_t off = 0;
    for (size_t i = 0; i < n; ++i) {
        out[i] = ShardSlice{off * align, counts[i] * align};
        off += counts[i];
    }
    return out;
}

// Query device extensions without creating a VkDevice.
inline void probe_device_extensions(VkPhysicalDevice pd, bool& has_dma_buf, bool& has_ext_host) {
    has_dma_buf = false;
    has_ext_host = false;
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, nullptr) != VK_SUCCESS || count == 0) return;
    std::vector<VkExtensionProperties> props(count);
    if (vkEnumerateDeviceExtensionProperties(pd, nullptr, &count, props.data()) != VK_SUCCESS) return;
    bool has_fd = false, has_dmabuf_ext = false;
    for (const auto& p : props) {
        if (std::strcmp(p.extensionName, "VK_KHR_external_memory_fd") == 0) has_fd = true;
        if (std::strcmp(p.extensionName, "VK_EXT_external_memory_dma_buf") == 0) has_dmabuf_ext = true;
        if (std::strcmp(p.extensionName, "VK_EXT_external_memory_host") == 0) has_ext_host = true;
    }
    has_dma_buf = has_fd && has_dmabuf_ext;
}

// Resolve `--vulkan-devices <spec>` into a deduplicated list of device indices:
//   "auto" / "all" : all hardware GPUs (discrete first, then integrated; excludes software unless named)
//   "0,1" / "nvidia,intel" / "amd,intel" : comma-separated indices or case-insensitive substrings
inline std::vector<uint32_t> resolve_vulkan_devices(const std::vector<DeviceInfo>& devs, const std::string& spec_in) {
    if (devs.empty()) throw std::invalid_argument("resolve_vulkan_devices: no Vulkan device found");
    auto lower_s = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return s;
    };
    auto trim_s = [](std::string s) {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
        return s;
    };
    const std::string spec = lower_s(trim_s(spec_in));
    auto is_sw = [](const DeviceInfo& d) {
        return d.type == VK_PHYSICAL_DEVICE_TYPE_CPU || d.vendor == Vendor::Software;
    };
    auto rank = [&](const DeviceInfo& d) {
        if (is_sw(d)) return 0;
        if (d.type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 4;
        if (d.type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) return 3;
        if (d.type == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) return 2;
        return 1;
    };

    std::vector<uint32_t> out;
    auto push_unique = [&](uint32_t idx) {
        if (std::find(out.begin(), out.end(), idx) == out.end()) out.push_back(idx);
    };

    if (spec.empty() || spec == "auto" || spec == "all") {
        std::vector<const DeviceInfo*> gpus;
        for (const auto& d : devs)
            if (!is_sw(d)) gpus.push_back(&d);
        std::sort(gpus.begin(), gpus.end(), [&](const DeviceInfo* a, const DeviceInfo* b) {
            if (rank(*a) != rank(*b)) return rank(*a) > rank(*b);
            return a->device_local_bytes > b->device_local_bytes;
        });
        for (const auto* d : gpus) push_unique(d->index);
        if (out.empty())
            throw std::invalid_argument("resolve_vulkan_devices: no hardware Vulkan GPU found");
        return out;
    }

    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        // trim whitespace
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.erase(tok.begin());
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
        if (tok.empty()) continue;
        if (std::all_of(tok.begin(), tok.end(), [](unsigned char c) { return std::isdigit(c); })) {
            const unsigned long v = std::strtoul(tok.c_str(), nullptr, 10);
            bool found = false;
            for (const auto& d : devs) {
                if (d.index == v) {
                    push_unique(d.index);
                    found = true;
                    break;
                }
            }
            if (!found) throw std::invalid_argument("--vulkan-devices: index " + tok + " out of range");
        } else {
            const DeviceInfo* best = nullptr;
            for (const auto& d : devs) {
                const bool hit = lower_s(d.name).find(tok) != std::string::npos ||
                                 lower_s(vendor_name(d.vendor)).find(tok) != std::string::npos ||
                                 ((tok == "lavapipe" || tok == "software" || tok == "cpu") && is_sw(d));
                if (hit && (!best || rank(d) > rank(*best) ||
                            (rank(d) == rank(*best) && d.device_local_bytes > best->device_local_bytes))) {
                    best = &d;
                }
            }
            if (!best) throw std::invalid_argument("--vulkan-devices: token '" + tok + "' matched no device");
            push_unique(best->index);
        }
    }
    if (out.empty()) throw std::invalid_argument("--vulkan-devices: empty device list");
    return out;
}

// Fast (<100 ms) hardware topology probe for a single Vulkan device.
inline GpuTopologyEntry probe_single_gpu(Instance& inst, const DeviceInfo& di) {
    GpuTopologyEntry e;
    e.info = di;
    e.is_uma = di.unified_memory || di.type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
               di.type == VK_PHYSICAL_DEVICE_TYPE_CPU;
    e.has_rebar = di.has_rebar();
    probe_device_extensions(di.pd, e.has_dma_buf, e.has_external_host);

    VkContext ctx(inst, di);

    // 1) Measure device-local VRAM streaming bandwidth with a 32 MiB device-to-device copy (64 MiB R+W),
    //    exceeding L2 caches (18-24 MiB on consumer dGPUs) so bw_vram_gbps reflects true DRAM bandwidth.
    const VkDeviceSize vram_cap = std::min<VkDeviceSize>(di.max_storage_buffer_range / 4,
                                                         std::max<VkDeviceSize>(1ull << 20, di.device_local_bytes / 16));
    const VkDeviceSize vram_bytes = std::min<VkDeviceSize>(32ull << 20, std::max<VkDeviceSize>(1ull << 20, vram_cap));
    {
        VkBuf src(ctx, vram_bytes), dst(ctx, vram_bytes);
        VkBatch b(ctx, 4);
        b.begin();
        b.copy(src, dst, vram_bytes);
        b.end();
        b.submit_wait();  // warmup
        double best_ms = 1e9;
        for (int it = 0; it < 2; ++it) {
            const double w_ms = b.submit_wait();
            const double ms = (b.last_gpu_ms() > 0.0) ? b.last_gpu_ms() : w_ms;
            best_ms = std::min(best_ms, ms);
        }
        // Copy reads vram_bytes and writes vram_bytes = 2 * vram_bytes moved.
        e.bw_vram_gbps = (2.0 * static_cast<double>(vram_bytes)) / (std::max(1e-4, best_ms) * 1e6);
    }

    // 2) Measure host <-> device link bandwidth with a 2 MiB staging transfer.
    const VkDeviceSize link_bytes = 2ull << 20;
    {
        VkBuf dev_b(ctx, link_bytes), host_b(ctx, link_bytes, /*force_host_visible=*/true);
        VkBatch bh2d(ctx, 4), bd2h(ctx, 4);
        bh2d.begin();
        bh2d.copy(host_b, dev_b, link_bytes);
        bh2d.end();
        bd2h.begin();
        bd2h.copy(dev_b, host_b, link_bytes);
        bd2h.end();
        bh2d.submit_wait();
        bd2h.submit_wait();
        double best_h2d = 1e9, best_d2h = 1e9;
        for (int it = 0; it < 2; ++it) {
            best_h2d = std::min(best_h2d, bh2d.submit_wait());
            best_d2h = std::min(best_d2h, bd2h.submit_wait());
        }
        e.bw_h2d_gbps = static_cast<double>(link_bytes) / (std::max(1e-4, best_h2d) * 1e6);
        e.bw_d2h_gbps = static_cast<double>(link_bytes) / (std::max(1e-4, best_d2h) * 1e6);
    }

    // 3) Measure small-vector (10 KiB = DeepSeek-V4.1 D=5120 FP16) sync latency via ReBAR/mapped submit+fence.
    const VkDeviceSize small_bytes = 10240;
    {
        VkBuf a(ctx, small_bytes, /*force_host_visible=*/!e.has_rebar && !e.is_uma, /*prefer_rebar=*/true);
        VkBuf b(ctx, small_bytes, /*force_host_visible=*/true, /*prefer_rebar=*/false);
        VkBatch batch(ctx, 4);
        batch.begin();
        batch.copy(a, b, small_bytes);
        batch.end();
        batch.submit_wait();  // warmup
        std::vector<double> us;
        for (int it = 0; it < 3; ++it) {
            if (a.host_mapped()) std::memset(a.mapped(), it & 0xFF, small_bytes);
            us.push_back(batch.submit_wait() * 1000.0);
        }
        std::sort(us.begin(), us.end());
        e.sync_lat_us = us[us.size() / 2];
    }

    return e;
}

inline std::vector<GpuTopologyEntry> probe_gpu_topology(Instance& inst, const std::vector<uint32_t>& device_indices) {
    const size_t n = device_indices.size();
    for (uint32_t idx : device_indices) {
        if (idx >= inst.devices().size())
            throw std::invalid_argument("probe_gpu_topology: device index out of range");
    }
    std::vector<GpuTopologyEntry> out(n);
    if (n <= 1) {
        for (size_t i = 0; i < n; ++i) out[i] = probe_single_gpu(inst, inst.devices()[device_indices[i]]);
        return out;
    }
    // Probe all candidate GPUs concurrently so total startup latency is max(gpu_i), not sum(gpu_i).
    // Uses RAII-joined std::thread (portable to Android NDK libc++ without experimental std::jthread).
    std::vector<std::exception_ptr> errs(n, nullptr);
    {
        struct ThreadJoinGuard {
            std::vector<std::thread> threads;
            ~ThreadJoinGuard() {
                for (auto& t : threads) {
                    if (t.joinable()) t.join();
                }
            }
        } guard;
        guard.threads.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            guard.threads.emplace_back([&, i] {
                try {
                    out[i] = probe_single_gpu(inst, inst.devices()[device_indices[i]]);
                } catch (...) {
                    errs[i] = std::current_exception();
                }
            });
        }
    }
    for (auto& ep : errs) {
        if (ep) std::rethrow_exception(ep);
    }
    return out;
}

// Pure-math heterogeneous Tensor Parallel planner with anti-straggler roofline guard.
// Mutates `entries[i].role` and `entries[i].tp_weight` and returns the selected TpPlan.
inline TpPlan plan_heterogeneous_tp(std::vector<GpuTopologyEntry>& entries, bool tp_force = false,
                                    uint64_t model_bytes = 5'000'000'000ull, uint32_t n_layers = 32,
                                    uint32_t hidden_dim = 4096) {
    TpPlan plan;
    plan.forced = tp_force;
    if (entries.empty()) return plan;

    // Reset roles
    for (auto& e : entries) {
        e.role = GpuRole::Excluded;
        e.tp_weight = 0.0;
    }

    // Sort entry indices by measured VRAM bandwidth descending
    std::vector<uint32_t> order(entries.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const bool ad = !entries[a].is_uma, bd = !entries[b].is_uma;
        if (ad != bd) return ad;  // discrete GPUs first
        return entries[a].bw_vram_gbps > entries[b].bw_vram_gbps;
    });

    const uint32_t primary = order[0];
    const double primary_bw = std::max(1.0, entries[primary].bw_vram_gbps);
    const double model_gb = static_cast<double>(model_bytes) / 1e9;
    plan.single_best_step_ms = (model_gb / primary_bw) * 1e3;

    auto estimate_tp_ms = [&](const std::vector<uint32_t>& grp) {
        double sum_bw = 0.0;
        double max_lat_us = 0.0;
        double min_link_gbps = 1e9;
        for (uint32_t idx : grp) {
            sum_bw += std::max(1.0, entries[idx].bw_vram_gbps);
            max_lat_us = std::max(max_lat_us, entries[idx].sync_lat_us);
            const double link = std::max(0.5, std::min(entries[idx].bw_h2d_gbps, entries[idx].bw_d2h_gbps));
            min_link_gbps = std::min(min_link_gbps, link);
        }
        const double compute_ms = (model_gb / std::max(1.0, sum_bw)) * 1e3;
        if (grp.size() <= 1) return compute_ms;
        // 2 AllReduces per layer (O + Down), 1 token vector of hidden_dim * 4 bytes
        const double vec_gb = static_cast<double>(hidden_dim) * 4.0 / 1e9;
        const double ar_barriers = 2.0 * static_cast<double>(n_layers);
        const double comm_ms = ar_barriers * (max_lat_us * 1e-3 + (2.0 * vec_gb / min_link_gbps) * 1e3);
        return compute_ms + comm_ms;
    };

    plan.tp_entry_indices.push_back(primary);
    double cur_ms = plan.single_best_step_ms;

    for (size_t k = 1; k < order.size(); ++k) {
        const uint32_t idx = order[k];
        const auto& cand = entries[idx];
        if (!tp_force) {
            // Never mix UMA iGPU into a discrete TP group (avoids DDR5 contention + straggler).
            if (!entries[primary].is_uma && cand.is_uma) {
                entries[idx].role = GpuRole::Auxiliary;
                plan.aux_entry_indices.push_back(idx);
                plan.anti_straggler_triggered = true;
                continue;
            }
            // Roofline check: adding `idx` must strictly reduce estimated step time.
            std::vector<uint32_t> trial = plan.tp_entry_indices;
            trial.push_back(idx);
            const double trial_ms = estimate_tp_ms(trial);
            if (trial_ms < cur_ms) {
                plan.tp_entry_indices.push_back(idx);
                cur_ms = trial_ms;
            } else {
                entries[idx].role = GpuRole::ExpertOrPipeline;
                plan.aux_entry_indices.push_back(idx);
                plan.anti_straggler_triggered = true;
            }
        } else {
            plan.tp_entry_indices.push_back(idx);
            cur_ms = estimate_tp_ms(plan.tp_entry_indices);
        }
    }

    // Compute normalized proportional bandwidth weights w_i = BW_i / sum(BW)
    double sum_bw = 0.0;
    for (uint32_t idx : plan.tp_entry_indices) sum_bw += std::max(1.0, entries[idx].bw_vram_gbps);
    plan.aggregate_bw_gbps = sum_bw;
    plan.tp_est_step_ms = cur_ms;
    plan.tp_weights.reserve(plan.tp_entry_indices.size());
    for (uint32_t idx : plan.tp_entry_indices) {
        const double w = std::max(1.0, entries[idx].bw_vram_gbps) / sum_bw;
        entries[idx].role = GpuRole::TensorParallel;
        entries[idx].tp_weight = w;
        plan.tp_weights.push_back(w);
    }

    // Build readable summary string
    std::ostringstream os;
    os << plan.tp_entry_indices.size() << " TP GPU(s) [";
    for (size_t i = 0; i < plan.tp_entry_indices.size(); ++i) {
        const auto& e = entries[plan.tp_entry_indices[i]];
        char buf[320];
        std::snprintf(buf, sizeof(buf), "%s#%u %s %.1f%% (%.0f GB/s%s%s)", i ? " + " : "", e.info.index,
                      e.info.name.c_str(), plan.tp_weights[i] * 100.0, e.bw_vram_gbps,
                      e.has_rebar ? ", ReBAR" : "", e.has_dma_buf ? ", dma-buf" : "");
        os << buf;
    }
    os << "]";
    if (plan.anti_straggler_triggered) {
        os << " (anti-straggler held " << plan.aux_entry_indices.size() << " aux GPU)";
    }
    plan.summary = os.str();
    return plan;
}

}  // namespace warpgrid::vulkan
