#pragma once
// WarpGrid SPEC-04 Marco PC-2: Hardware Affinity, NUMA-Aware Explicit 2 MiB HugePages,
// Hybrid P+E / Big.LITTLE CPU Topology & Dual-Drain RAM MoE Scheduler.
//
// 100% pure C++20, zero external dependencies (no libnuma, no Python):
//   - Hybrid CPU topology probe (/sys/devices/system/cpu/cpu*/ respecting sched_getaffinity):
//     distinguishes Intel P-cores vs E-cores (both SMT Raptor Lake & non-SMT Arrow/Lunar Lake via
//     L2 cluster asymmetry + max_freq) and ARM64 Prime/Big/Little (authoritative cpu_capacity),
//     plus multi-socket NUMA nodes (AMD EPYC SP3/SP5, Threadripper WRX90, dual-socket Xeon).
//   - Explicit 2 MiB HugePages allocator (MAP_HUGETLB|MAP_HUGE_2MB when per-node free hugepages
//     exist, else 2 MiB-aligned anonymous mmap with guaranteed MADV_NOHUGEPAGE — NEVER MADV_HUGEPAGE
//     on file-backed mmap!).
//   - Direct Linux SYS_mbind (32/64-bit ABI-safe nodemask, up to 1024 NUMA nodes, zero libnuma).
//   - DualDrainRamScheduler: splits RAM-resident MoE experts across CPU P-cores + PCIe DMA
//     proportionally to measured bandwidth (with optional aggregate DDR5 cap).
//   - ExpLruHugePool: 2 MiB-aligned fixed-slot LRU cache for hot RAM experts (O(1) touch/evict,
//     zero buffer reallocations).
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#elif defined(_MSC_VER) && defined(_M_ARM64)
#include <intrin.h>
#endif
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace ink::hw {

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __yield();
#elif defined(__aarch64__)
    asm volatile("yield");
#elif defined(__riscv)
    // RISC-V Zihintpause `pause` hint (decodes as a harmless fence NOP on cores without Zihintpause).
    asm volatile(".insn i 0x0F, 0, x0, x0, 0x010" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

constexpr size_t kHugePage2M = 2ull << 20;

enum class CoreTier : uint8_t {
    Performance = 0,  // Intel P-core, ARM Prime/Big, or homogeneous desktop/server core
    Efficiency = 1,   // Intel E-core or ARM Little core
};

struct CpuCoreInfo {
    int cpu_id = -1;
    int physical_core_id = -1;
    int socket_id = 0;
    int numa_node = 0;
    uint32_t capacity = 1024;     // ARM cpu_capacity (0..1024); x86 typically reports 1024
    uint64_t max_freq_khz = 0;    // cpufreq/cpuinfo_max_freq
    int smt_siblings = 1;         // number of logical CPUs sharing topology/core_cpus_list
    int l2_cluster_cpus = 1;      // number of logical CPUs sharing L2 cache
    bool is_smt_primary = true;   // lowest logical cpu_id in its physical core
    CoreTier tier = CoreTier::Performance;
};

struct CpuTopology {
    std::vector<CpuCoreInfo> cores;
    std::vector<int> p_primary_cpus;  // 1 logical CPU per physical P-core (interleaved across NUMA nodes)
    std::vector<int> p_smt_cpus;      // secondary SMT threads on P-cores
    std::vector<int> e_cpus;          // Efficiency / Little cores
    std::vector<int> compute_cpus;    // ordered for GEMM/GEMV workers: p_primary -> p_smt -> e_cpus
    std::vector<int> io_cpus;         // dedicated I/O / io_uring / prewarm workers (E-cores first)
    std::vector<int> numa_nodes;      // distinct NUMA node IDs in ascending order
    std::map<int, std::vector<int>> numa_compute_cpus;  // per-NUMA ordered compute CPUs
    std::map<int, std::vector<int>> numa_p_cpus;        // per-NUMA Performance-tier CPUs (for tier+NUMA set pinning)
    bool is_hybrid = false;
    int physical_p_cores = 0;
    int physical_e_cores = 0;

    int physical_cores() const {
        const int pc = physical_p_cores + physical_e_cores;
        return pc > 0 ? pc : static_cast<int>(cores.size());
    }

    int recommended_compute_threads() const {
        if (!p_primary_cpus.empty() || !p_smt_cpus.empty()) {
            if (is_hybrid) {
                return static_cast<int>(p_primary_cpus.size() + p_smt_cpus.size());
            }
            return static_cast<int>(compute_cpus.size());
        }
        return static_cast<int>(std::max<size_t>(1, compute_cpus.size()));
    }

    int numa_node_of_cpu(int cpu_id) const {
        for (const auto& c : cores) {
            if (c.cpu_id == cpu_id) return c.numa_node;
        }
        return 0;
    }

    CoreTier tier_of_cpu(int cpu_id) const {
        for (const auto& c : cores) {
            if (c.cpu_id == cpu_id) return c.tier;
        }
        return CoreTier::Performance;
    }

    std::string summary() const {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%zu logical (%dP+%dE physical, hybrid=%s, numa=%zu, io_cpus=%zu)",
                      cores.size(), physical_p_cores, physical_e_cores, is_hybrid ? "yes" : "no",
                      numa_nodes.size(), io_cpus.size());
        return std::string(buf);
    }
};

enum class PortableSocClass : uint8_t {
    GenericDesktop = 0,
    SnapdragonX = 1,       // Qualcomm Oryon laptop/desktop ARM64 (Windows/Linux)
    SnapdragonMobile = 2,  // Qualcomm Snapdragon 8 Gen x / 8 Elite (Prime+Perf+Eff)
    ArmBigLittleSbc = 3,   // ARM64 Big.LITTLE SBC / Mobile (RK3588, RPi 5, Tensor, Dimensity)
    RiscvRvvBoard = 4,     // RISC-V 64-bit Vector 1.0 SBC/Workstation (SpacemiT K1, SG2044, P670)
    RiscvScalarBoard = 5,  // RISC-V 64-bit scalar rv64gc board (JH7110 / VisionFive 2)
};

inline const char* portable_soc_class_name(PortableSocClass c) {
    switch (c) {
        case PortableSocClass::SnapdragonX: return "snapdragon-x";
        case PortableSocClass::SnapdragonMobile: return "snapdragon-mobile";
        case PortableSocClass::ArmBigLittleSbc: return "arm-big-little-sbc";
        case PortableSocClass::RiscvRvvBoard: return "riscv-rvv";
        case PortableSocClass::RiscvScalarBoard: return "riscv-scalar";
        default: return "generic";
    }
}

struct PortableDevicePlan {
    PortableSocClass soc_class = PortableSocClass::GenericDesktop;
    int recommended_decode_threads = 1;
    int recommended_prefill_threads = 1;
    bool prefer_uma_zero_copy = false;
    bool thermal_cap_efficiency_cores = false;
};

// Pure-function portable device planner (unit-testable across Snapdragon X, Snapdragon 8 Elite,
// ARM Big.LITTLE SBCs, and RISC-V RVV/scalar boards).
inline PortableDevicePlan classify_portable_soc_profile(
    const std::string& arch_name,
    const std::string& cpu_brand_or_model,
    const CpuTopology& topo,
    bool has_rvv_vector = false) {
    PortableDevicePlan plan;
    std::string low_arch = arch_name;
    std::string low_brand = cpu_brand_or_model;
    for (char& ch : low_arch) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    for (char& ch : low_brand) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));

    const int p_cnt = std::max(1, topo.physical_p_cores > 0 ? topo.physical_p_cores : (int)topo.p_primary_cpus.size());
    const int tot_cnt = std::max(1, (int)topo.cores.size());
    plan.recommended_decode_threads = p_cnt;
    plan.recommended_prefill_threads = topo.recommended_compute_threads();

    if (low_arch.find("riscv") != std::string::npos) {
        plan.soc_class = has_rvv_vector ? PortableSocClass::RiscvRvvBoard : PortableSocClass::RiscvScalarBoard;
        plan.prefer_uma_zero_copy = true;
        plan.recommended_decode_threads = p_cnt;
        plan.recommended_prefill_threads = topo.is_hybrid ? p_cnt : tot_cnt;
        return plan;
    }

    const bool is_arm = (low_arch.find("aarch64") != std::string::npos || low_arch.find("arm64") != std::string::npos);
    if (is_arm) {
        plan.prefer_uma_zero_copy = true;
        if (low_brand.find("oryon") != std::string::npos || low_brand.find("snapdragon x") != std::string::npos ||
            low_brand.find("x1e") != std::string::npos || low_brand.find("x1p") != std::string::npos) {
            plan.soc_class = PortableSocClass::SnapdragonX;
            plan.recommended_decode_threads = std::min(p_cnt, 8);
            plan.recommended_prefill_threads = p_cnt;
        } else if (low_brand.find("snapdragon") != std::string::npos || low_brand.find("qualcomm") != std::string::npos ||
                   low_brand.find("sm8") != std::string::npos) {
            plan.soc_class = PortableSocClass::SnapdragonMobile;
            plan.recommended_decode_threads = std::min(p_cnt, 6);
            plan.recommended_prefill_threads = p_cnt;
            plan.thermal_cap_efficiency_cores = true;
        } else if (topo.is_hybrid || low_brand.find("cortex") != std::string::npos ||
                   low_brand.find("rk3588") != std::string::npos || low_brand.find("raspberry") != std::string::npos) {
            plan.soc_class = PortableSocClass::ArmBigLittleSbc;
            plan.recommended_decode_threads = p_cnt;
            plan.recommended_prefill_threads = p_cnt;
            plan.thermal_cap_efficiency_cores = topo.is_hybrid;
        }
    }
    return plan;
}

// Parse Linux CPU list format like "0-1", "12-15", "0,2,4-5" into sorted unique CPU IDs.
// Rejects malformed range tokens such as "-1" or "0-".
inline std::vector<int> parse_cpu_list(const std::string& s) {
    auto parse_nonneg = [](const std::string& part, long& out) -> bool {
        if (part.empty() || !std::isdigit(static_cast<unsigned char>(part[0]))) return false;
        char* end = nullptr;
        long v = std::strtol(part.c_str(), &end, 10);
        if (!end || *end != '\0' || v < 0 || v >= 65536) return false;
        out = v;
        return true;
    };
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.erase(tok.begin());
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
        if (tok.empty()) continue;
        const size_t dash = tok.find('-');
        if (dash == std::string::npos) {
            long v = 0;
            if (parse_nonneg(tok, v)) out.push_back(static_cast<int>(v));
        } else {
            long a = 0, b = 0;
            if (parse_nonneg(tok.substr(0, dash), a) && parse_nonneg(tok.substr(dash + 1), b) && b >= a) {
                for (long v = a; v <= b; ++v) out.push_back(static_cast<int>(v));
            }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// Pure-function topology classifier (deterministic, unit-testable for Intel SMT/non-SMT P+E,
// ARM64 3-tier Prime+Big+Little, and AMD EPYC/Threadripper multi-NUMA).
inline CpuTopology classify_cpu_topology(std::vector<CpuCoreInfo> raw_cores) {
    CpuTopology topo;
    if (raw_cores.empty()) {
        int n = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
        for (int i = 0; i < n; ++i) {
            CpuCoreInfo c;
            c.cpu_id = i;
            c.physical_core_id = i;
            raw_cores.push_back(c);
        }
    }
    std::sort(raw_cores.begin(), raw_cores.end(), [](const CpuCoreInfo& a, const CpuCoreInfo& b) {
        return a.cpu_id < b.cpu_id;
    });

    uint32_t max_cap = 0, min_cap = std::numeric_limits<uint32_t>::max();
    uint64_t max_freq = 0, min_freq = std::numeric_limits<uint64_t>::max();
    bool has_private_l2 = false, has_nonsmt_l2_cluster = false;
    for (const auto& c : raw_cores) {
        if (c.capacity > 0) {
            max_cap = std::max(max_cap, c.capacity);
            min_cap = std::min(min_cap, c.capacity);
        }
        if (c.max_freq_khz > 0) {
            max_freq = std::max(max_freq, c.max_freq_khz);
            min_freq = std::min(min_freq, c.max_freq_khz);
        }
        if (c.l2_cluster_cpus <= std::max(1, c.smt_siblings)) has_private_l2 = true;
        if (c.smt_siblings == 1 && c.l2_cluster_cpus >= 4) has_nonsmt_l2_cluster = true;
    }

    // Consistent thresholds & strict precedence:
    //   1. ARM64 cpu_capacity (authoritative when present; never falls through to freq_hybrid so Big cores stay P-tier!)
    //   2. Intel L2 cluster asymmetry (detects BOTH SMT Raptor Lake & non-SMT Arrow/Lunar Lake 245K regardless of turbo ratio)
    //   3. Frequency ratio fallback when neither capacity nor L2 cluster info distinguishes tiers.
    const bool cap_hybrid = (max_cap > 0 && min_cap < max_cap && static_cast<double>(min_cap) < 0.75 * static_cast<double>(max_cap));
    const bool l2_cluster_hybrid = (has_private_l2 && has_nonsmt_l2_cluster);
    const bool freq_hybrid = (max_freq > 0 && min_freq < max_freq && static_cast<double>(min_freq) <= 0.88 * static_cast<double>(max_freq));

    for (auto& c : raw_cores) {
        bool is_e = false;
        if (cap_hybrid) {
            is_e = (c.capacity > 0 && static_cast<double>(c.capacity) < 0.75 * static_cast<double>(max_cap));
        } else if (l2_cluster_hybrid) {
            is_e = (c.smt_siblings == 1 && c.l2_cluster_cpus >= 4);
        } else if (freq_hybrid) {
            is_e = (c.max_freq_khz > 0 && static_cast<double>(c.max_freq_khz) <= 0.88 * static_cast<double>(max_freq));
        }
        c.tier = is_e ? CoreTier::Efficiency : CoreTier::Performance;
    }

    // Collect distinct NUMA nodes and group P-primaries, P-SMT, and E-cores per NUMA node.
    // Physical cores are keyed by (socket_id, numa_node, physical_core_id) regardless of is_smt_primary
    // so offline primary SMT siblings or multi-die EPYC sockets never undercount physical cores.
    std::set<int> node_set;
    std::map<int, std::vector<int>> pp_by_node, ps_by_node, e_by_node;
    std::set<std::tuple<int, int, int>> p_phys_seen, e_phys_seen;
    for (const auto& c : raw_cores) {
        node_set.insert(c.numa_node);
        const auto pkey = std::make_tuple(c.socket_id, c.numa_node, c.physical_core_id >= 0 ? c.physical_core_id : c.cpu_id);
        if (c.tier == CoreTier::Performance) {
            p_phys_seen.insert(pkey);
            if (c.is_smt_primary) pp_by_node[c.numa_node].push_back(c.cpu_id);
            else ps_by_node[c.numa_node].push_back(c.cpu_id);
        } else {
            e_phys_seen.insert(pkey);
            e_by_node[c.numa_node].push_back(c.cpu_id);
        }
    }

    topo.cores = std::move(raw_cores);
    topo.numa_nodes.assign(node_set.begin(), node_set.end());
    topo.physical_p_cores = static_cast<int>(p_phys_seen.size());
    topo.physical_e_cores = static_cast<int>(e_phys_seen.size());
    topo.is_hybrid = (topo.physical_p_cores > 0 && topo.physical_e_cores > 0);

    // Round-robin interleave across NUMA nodes so partial thread counts saturate all memory controllers!
    auto interleave = [&](const std::map<int, std::vector<int>>& m, std::vector<int>& dst) {
        size_t max_len = 0;
        for (const auto& kv : m) max_len = std::max(max_len, kv.second.size());
        for (size_t k = 0; k < max_len; ++k) {
            for (int n : topo.numa_nodes) {
                auto it = m.find(n);
                if (it != m.end() && k < it->second.size()) dst.push_back(it->second[k]);
            }
        }
    };

    interleave(pp_by_node, topo.p_primary_cpus);
    interleave(ps_by_node, topo.p_smt_cpus);
    interleave(e_by_node, topo.e_cpus);

    topo.compute_cpus.insert(topo.compute_cpus.end(), topo.p_primary_cpus.begin(), topo.p_primary_cpus.end());
    topo.compute_cpus.insert(topo.compute_cpus.end(), topo.p_smt_cpus.begin(), topo.p_smt_cpus.end());
    topo.compute_cpus.insert(topo.compute_cpus.end(), topo.e_cpus.begin(), topo.e_cpus.end());

    for (int n : topo.numa_nodes) {
        auto& vp = topo.numa_p_cpus[n];
        if (pp_by_node.count(n)) vp.insert(vp.end(), pp_by_node[n].begin(), pp_by_node[n].end());
        if (ps_by_node.count(n)) vp.insert(vp.end(), ps_by_node[n].begin(), ps_by_node[n].end());
        auto& vc = topo.numa_compute_cpus[n];
        vc = vp;
        if (e_by_node.count(n)) vc.insert(vc.end(), e_by_node[n].begin(), e_by_node[n].end());
    }

    // Dedicated I/O / io_uring / AsyncPrewarm CPUs: E-cores first when hybrid; else tail CPUs.
    if (!topo.e_cpus.empty()) {
        topo.io_cpus = topo.e_cpus;
    } else if (!topo.p_smt_cpus.empty()) {
        topo.io_cpus = topo.p_smt_cpus;
    } else if (!topo.compute_cpus.empty()) {
        topo.io_cpus.push_back(topo.compute_cpus.back());
    }
    return topo;
}

namespace detail {
inline bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::getline(f, out);
    while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
    return !out.empty();
}
inline bool read_u64_file(const std::string& path, uint64_t& val) {
    std::string s;
    if (!read_text_file(path, s)) return false;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (!end || *end != '\0') return false;
    val = static_cast<uint64_t>(v);
    return true;
}
}  // namespace detail

// Probe the live host CPU topology (cached once per process; respects cgroup/taskset sched_getaffinity).
inline const CpuTopology& host_cpu_topology() {
    static const CpuTopology kTopo = []() -> CpuTopology {
        std::vector<CpuCoreInfo> raw;
#if defined(__linux__)
        int allowed_cpus = CPU_SETSIZE;
        cpu_set_t* allowed_set = nullptr;
        size_t allowed_size = 0;
        bool have_affinity = false;
        while (allowed_cpus <= 65536) {
            cpu_set_t* tmp_set = CPU_ALLOC(allowed_cpus);
            if (!tmp_set) break;
            size_t tmp_size = CPU_ALLOC_SIZE(allowed_cpus);
            CPU_ZERO_S(tmp_size, tmp_set);
            if (sched_getaffinity(0, tmp_size, tmp_set) == 0) {
                allowed_set = tmp_set;
                allowed_size = tmp_size;
                have_affinity = true;
                break;
            }
            const int err = errno;
            CPU_FREE(tmp_set);
            if (err != EINVAL) break;
            allowed_cpus *= 2;
        }

        const std::string base = "/sys/devices/system/cpu";
        DIR* dir = opendir(base.c_str());
        if (dir) {
            while (struct dirent* ent = readdir(dir)) {
                const char* nm = ent->d_name;
                if (std::strncmp(nm, "cpu", 3) != 0 || !std::isdigit(static_cast<unsigned char>(nm[3]))) continue;
                char* end = nullptr;
                long cid = std::strtol(nm + 3, &end, 10);
                if (!end || *end != '\0' || cid < 0 || cid >= 65536) continue;
                if (have_affinity && (cid >= allowed_cpus || !CPU_ISSET_S(static_cast<size_t>(cid), allowed_size, allowed_set))) continue;

                const std::string cdir = base + "/" + nm;
                uint64_t onl = 1;
                if (detail::read_u64_file(cdir + "/online", onl) && onl == 0) continue;

                CpuCoreInfo info;
                info.cpu_id = static_cast<int>(cid);
                uint64_t tmp = 0;
                if (detail::read_u64_file(cdir + "/topology/core_id", tmp))
                    info.physical_core_id = static_cast<int>(tmp);
                else
                    info.physical_core_id = info.cpu_id;
                if (detail::read_u64_file(cdir + "/topology/physical_package_id", tmp))
                    info.socket_id = static_cast<int>(tmp);
                if (detail::read_u64_file(cdir + "/cpu_capacity", tmp))
                    info.capacity = static_cast<uint32_t>(tmp);
                if (detail::read_u64_file(cdir + "/cpufreq/cpuinfo_max_freq", tmp))
                    info.max_freq_khz = tmp;

                std::string sibs;
                if (detail::read_text_file(cdir + "/topology/core_cpus_list", sibs) ||
                    detail::read_text_file(cdir + "/topology/thread_siblings_list", sibs)) {
                    auto list = parse_cpu_list(sibs);
                    if (!list.empty()) {
                        info.smt_siblings = static_cast<int>(list.size());
                        info.is_smt_primary = (list.front() == info.cpu_id);
                    }
                }
                // Find L2 cache dynamically via cache/index*/level == 2 (safe across x86 & ARM64 kernels)
                const std::string cache_dir = cdir + "/cache";
                DIR* kdp = opendir(cache_dir.c_str());
                if (kdp) {
                    while (struct dirent* ke = readdir(kdp)) {
                        if (std::strncmp(ke->d_name, "index", 5) != 0) continue;
                        uint64_t lvl = 0;
                        const std::string idir = cache_dir + "/" + ke->d_name;
                        if (detail::read_u64_file(idir + "/level", lvl) && lvl == 2) {
                            std::string l2s;
                            if (detail::read_text_file(idir + "/shared_cpu_list", l2s)) {
                                auto list = parse_cpu_list(l2s);
                                if (!list.empty()) info.l2_cluster_cpus = static_cast<int>(list.size());
                            }
                            break;
                        }
                    }
                    closedir(kdp);
                }
                // Detect NUMA node via node<N> symlink inside /sys/devices/system/cpu/cpu<id>/
                DIR* cdp = opendir(cdir.c_str());
                if (cdp) {
                    while (struct dirent* ce = readdir(cdp)) {
                        if (std::strncmp(ce->d_name, "node", 4) == 0 &&
                            std::isdigit(static_cast<unsigned char>(ce->d_name[4]))) {
                            char* ne = nullptr;
                            long nid = std::strtol(ce->d_name + 4, &ne, 10);
                            if (ne && *ne == '\0' && nid >= 0 && nid < 1024) {
                                info.numa_node = static_cast<int>(nid);
                                break;
                            }
                        }
                    }
                    closedir(cdp);
                }
                raw.push_back(info);
            }
            closedir(dir);
        }
        if (allowed_set) CPU_FREE(allowed_set);
#endif
        return classify_cpu_topology(std::move(raw));
    }();
    return kTopo;
}

#if defined(__linux__)
inline bool set_current_thread_affinity(size_t sz, const cpu_set_t* set) {
#if defined(__ANDROID__)
    return ::sched_setaffinity(0, sz, set) == 0;
#else
    return ::pthread_setaffinity_np(::pthread_self(), sz, set) == 0;
#endif
}
#endif

// Pin calling thread to a specific logical CPU (Linux pthread_setaffinity_np / Android sched_setaffinity; safe no-op elsewhere).
inline bool pin_current_thread(int cpu_id) {
#if defined(__linux__)
    if (cpu_id < 0 || cpu_id >= 65536) return false;
    if (cpu_id < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_id, &set);
        return set_current_thread_affinity(sizeof(set), &set);
    }
    const int ncpus = cpu_id + 1;
    cpu_set_t* set = CPU_ALLOC(ncpus);
    if (!set) return false;
    const size_t sz = CPU_ALLOC_SIZE(ncpus);
    CPU_ZERO_S(sz, set);
    CPU_SET_S(static_cast<size_t>(cpu_id), sz, set);
    const bool ok = set_current_thread_affinity(sz, set);
    CPU_FREE(set);
    return ok;
#else
    (void)cpu_id;
    return false;
#endif
}

inline bool pin_current_thread_set(const std::vector<int>& cpu_ids) {
#if defined(__linux__)
    if (cpu_ids.empty()) return false;
    int max_cpu = -1;
    for (int c : cpu_ids) {
        if (c >= 0 && c < 65536 && c > max_cpu) max_cpu = c;
    }
    if (max_cpu < 0) return false;
    if (max_cpu < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : cpu_ids) {
            if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
        }
        return set_current_thread_affinity(sizeof(set), &set);
    }
    const int ncpus = max_cpu + 1;
    cpu_set_t* set = CPU_ALLOC(ncpus);
    if (!set) return false;
    const size_t sz = CPU_ALLOC_SIZE(ncpus);
    CPU_ZERO_S(sz, set);
    for (int c : cpu_ids) {
        if (c >= 0 && c < ncpus) CPU_SET_S(static_cast<size_t>(c), sz, set);
    }
    const bool ok = set_current_thread_affinity(sz, set);
    CPU_FREE(set);
    return ok;
#else
    (void)cpu_ids;
    return false;
#endif
}

// Query free explicit 2 MiB HugePages on Linux (per-NUMA node when numa_node >= 0, else global).
// Disabled on Android where SELinux denies /sys/kernel/mm/hugepages and MAP_HUGETLB is unavailable to apps.
inline uint64_t free_explicit_hugepages_2m(int numa_node = -1) {
#if defined(__linux__) && !defined(__ANDROID__)
    uint64_t free_hp = 0;
    if (numa_node >= 0) {
        const std::string npath = "/sys/devices/system/node/node" + std::to_string(numa_node) +
                                  "/hugepages/hugepages-2048kB/free_hugepages";
        if (detail::read_u64_file(npath, free_hp)) return free_hp;
        return 0;  // Node-specific file unavailable -> do not risk SIGBUS under NUMA policy
    }
    if (detail::read_u64_file("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages", free_hp)) {
        return free_hp;
    }
    return 0;
#else
    (void)numa_node;
    return 0;
#endif
}

// Direct Linux SYS_mbind (32/64-bit ABI-safe nodemask supporting up to 1024 NUMA nodes, zero libnuma).
// Disabled on Android where untrusted_app seccomp policies reject SYS_mbind with SIGSYS.
// `preferred = true` uses MPOL_PREFERRED (1, safe with MAP_HUGETLB so TOCTOU races never SIGBUS);
// `preferred = false` uses MPOL_BIND (2, strict local placement for anonymous fallback buffers).
inline bool bind_memory_numa_node(void* ptr, size_t bytes, int numa_node, bool preferred = false) {
#if defined(__linux__) && defined(SYS_mbind) && !defined(__ANDROID__)
    constexpr int kBitsPerLong = static_cast<int>(sizeof(unsigned long) * 8);
    constexpr int kMaxNodes = 1024;
    constexpr size_t kWords = (kMaxNodes + kBitsPerLong - 1) / kBitsPerLong;
    if (!ptr || bytes == 0 || numa_node < 0 || numa_node >= kMaxNodes) return false;
    constexpr int kMpolPreferred = 1;
    constexpr int kMpolBind = 2;
    constexpr unsigned kMpolMfMove = 1u << 1;
    unsigned long nodemask[kWords]{};
    nodemask[numa_node / kBitsPerLong] = 1ul << static_cast<unsigned>(numa_node % kBitsPerLong);
    const unsigned long maxnode = static_cast<unsigned long>(kMaxNodes) + 1ul;
    long r = syscall(SYS_mbind, ptr, bytes, preferred ? kMpolPreferred : kMpolBind, nodemask, maxnode, kMpolMfMove);
    return r == 0;
#else
    (void)ptr;
    (void)bytes;
    (void)numa_node;
    (void)preferred;
    return false;
#endif
}

// Explicit 2 MiB HugePages + NUMA-aware anonymous memory buffer.
// NEVER uses MADV_HUGEPAGE (Linux THP causes 80x page-fault regression on large mmaps).
// Uses explicit MAP_HUGETLB|MAP_HUGE_2MB when per-node free 2 MiB hugepages exist; otherwise falls
// back to 2 MiB-aligned anonymous mmap with explicit MADV_NOHUGEPAGE!
class HugeBuffer {
public:
    enum class AllocKind : uint8_t {
        Empty = 0,
        ExplicitHuge2M = 1,
        Aligned2MNoThp = 2,
    };

    HugeBuffer() = default;
    explicit HugeBuffer(size_t bytes, int numa_node = -1, bool prefer_hugepages = true) {
        allocate(bytes, numa_node, prefer_hugepages);
    }
    ~HugeBuffer() { reset(); }

    HugeBuffer(const HugeBuffer&) = delete;
    HugeBuffer& operator=(const HugeBuffer&) = delete;
    HugeBuffer(HugeBuffer&& o) noexcept { *this = std::move(o); }
    HugeBuffer& operator=(HugeBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            raw_ = o.raw_;
            raw_bytes_ = o.raw_bytes_;
            ptr_ = o.ptr_;
            size_ = o.size_;
            alloc_bytes_ = o.alloc_bytes_;
            kind_ = o.kind_;
            numa_node_ = o.numa_node_;
            numa_bound_ = o.numa_bound_;
            o.raw_ = nullptr;
            o.raw_bytes_ = 0;
            o.ptr_ = nullptr;
            o.size_ = 0;
            o.alloc_bytes_ = 0;
            o.kind_ = AllocKind::Empty;
            o.numa_node_ = -1;
            o.numa_bound_ = false;
        }
        return *this;
    }

    void allocate(size_t bytes, int numa_node = -1, bool prefer_hugepages = true) {
        reset();
        if (bytes == 0) return;
        if (bytes > std::numeric_limits<size_t>::max() - 2 * kHugePage2M) throw std::bad_alloc();
        const size_t rounded = ((bytes + kHugePage2M - 1) / kHugePage2M) * kHugePage2M;

#if defined(__linux__)
#if defined(MAP_HUGETLB) && (defined(MAP_HUGE_2MB) || defined(MAP_HUGE_SHIFT))
        if (prefer_hugepages) {
            const uint64_t need_pages = rounded / kHugePage2M;
            if (free_explicit_hugepages_2m(numa_node) >= need_pages) {
                int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB;
#if defined(MAP_HUGE_2MB)
                flags |= MAP_HUGE_2MB;
#else
                flags |= (21 << MAP_HUGE_SHIFT);
#endif
                void* p = mmap(nullptr, rounded, PROT_READ | PROT_WRITE, flags, -1, 0);
                if (p != MAP_FAILED) {
                    raw_ = p;
                    raw_bytes_ = rounded;
                    ptr_ = p;
                    size_ = bytes;
                    alloc_bytes_ = rounded;
                    kind_ = AllocKind::ExplicitHuge2M;
                    numa_node_ = numa_node;
                    if (numa_node >= 0) numa_bound_ = bind_memory_numa_node(ptr_, alloc_bytes_, numa_node, /*preferred=*/true);
                    return;
                }
            }
        }
#endif
        // Fallback: over-allocate by 2 MiB to guarantee exact 2 MiB virtual alignment + explicit MADV_NOHUGEPAGE.
        const size_t over = rounded + kHugePage2M;
        void* p = mmap(nullptr, over, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        const uintptr_t aligned = (addr + kHugePage2M - 1) & ~(kHugePage2M - 1);
        const size_t lead = aligned - addr;
        const size_t trail = over - lead - rounded;
        if (lead > 0) munmap(p, lead);
        if (trail > 0) munmap(reinterpret_cast<void*>(aligned + rounded), trail);
        raw_ = reinterpret_cast<void*>(aligned);
        raw_bytes_ = rounded;
        ptr_ = raw_;
        size_ = bytes;
        alloc_bytes_ = rounded;
        kind_ = AllocKind::Aligned2MNoThp;
        numa_node_ = numa_node;
#if defined(MADV_NOHUGEPAGE)
        (void)madvise(ptr_, alloc_bytes_, MADV_NOHUGEPAGE);
#endif
        if (numa_node >= 0) numa_bound_ = bind_memory_numa_node(ptr_, alloc_bytes_, numa_node, /*preferred=*/false);
#elif defined(_WIN32)
        (void)prefer_hugepages;
        void* p = _aligned_malloc(rounded, kHugePage2M);
        if (!p) throw std::bad_alloc();
        raw_ = p;
        raw_bytes_ = rounded;
        ptr_ = p;
        size_ = bytes;
        alloc_bytes_ = rounded;
        kind_ = AllocKind::Aligned2MNoThp;
        numa_node_ = numa_node;
#else
        (void)prefer_hugepages;
        void* p = std::aligned_alloc(kHugePage2M, rounded);
        if (!p) throw std::bad_alloc();
        raw_ = p;
        raw_bytes_ = rounded;
        ptr_ = p;
        size_ = bytes;
        alloc_bytes_ = rounded;
        kind_ = AllocKind::Aligned2MNoThp;
        numa_node_ = numa_node;
#endif
    }

    void reset() noexcept {
        if (raw_) {
#if defined(__linux__)
            munmap(raw_, raw_bytes_);
#elif defined(_WIN32)
            _aligned_free(raw_);
#else
            std::free(raw_);
#endif
        }
        raw_ = nullptr;
        raw_bytes_ = 0;
        ptr_ = nullptr;
        size_ = 0;
        alloc_bytes_ = 0;
        kind_ = AllocKind::Empty;
        numa_node_ = -1;
        numa_bound_ = false;
    }

    uint8_t* data() { return static_cast<uint8_t*>(ptr_); }
    const uint8_t* data() const { return static_cast<const uint8_t*>(ptr_); }
    size_t size() const { return size_; }
    size_t alloc_bytes() const { return alloc_bytes_; }
    AllocKind kind() const { return kind_; }
    int numa_node() const { return numa_node_; }
    bool numa_bound() const { return numa_bound_; }
    bool is_2m_aligned() const { return ptr_ && (reinterpret_cast<uintptr_t>(ptr_) % kHugePage2M) == 0; }
    const char* kind_name() const {
        switch (kind_) {
            case AllocKind::ExplicitHuge2M: return "MAP_HUGETLB(2MiB)";
            case AllocKind::Aligned2MNoThp: return "Aligned2M(MADV_NOHUGEPAGE)";
            default: return "empty";
        }
    }

private:
    void* raw_ = nullptr;
    size_t raw_bytes_ = 0;
    void* ptr_ = nullptr;
    size_t size_ = 0;
    size_t alloc_bytes_ = 0;
    AllocKind kind_ = AllocKind::Empty;
    int numa_node_ = -1;
    bool numa_bound_ = false;
};

// ---------------------------------------------------------------------------
// Dual-Drain RAM MoE Scheduler (SPEC-04 §2.2.4)
// ---------------------------------------------------------------------------
// Splits RAM-resident active experts in a MoE step between CPU P-cores (AVX-VNNI / i8mm)
// and PCIe H2D DMA streaming to the N Vulkan GPUs so both engines drain DDR5 simultaneously.
struct DualDrainPlan {
    std::vector<int> vram_experts;      // already resident in GPU VRAM L1
    std::vector<int> cpu_ram_experts;   // computed directly from RAM on P-cores
    std::vector<int> pcie_ram_experts;  // streamed over PCIe DMA to GPU(s)
    double est_step_ms = 0.0;
};

inline DualDrainPlan plan_dual_drain_moe(const std::vector<int>& active_experts,
                                         const std::vector<bool>& in_vram,
                                         double expert_bytes,
                                         double bw_cpu_ram_gbps,
                                         double bw_pcie_dma_gbps,
                                         double pcie_launch_us = 25.0,
                                         double bw_ddr_total_gbps = 0.0) {
    DualDrainPlan p;
    std::vector<int> ram_exps;
    for (size_t i = 0; i < active_experts.size(); ++i) {
        if (i < in_vram.size() && in_vram[i]) p.vram_experts.push_back(active_experts[i]);
        else ram_exps.push_back(active_experts[i]);
    }
    const size_t k = ram_exps.size();
    if (k == 0) return p;

    const double cpu_bw = (std::isfinite(bw_cpu_ram_gbps) && bw_cpu_ram_gbps > 0.1) ? bw_cpu_ram_gbps : 0.1;
    const double pcie_bw = (std::isfinite(bw_pcie_dma_gbps) && bw_pcie_dma_gbps > 0.0) ? bw_pcie_dma_gbps : 0.0;
    const double eb = (std::isfinite(expert_bytes) && expert_bytes > 0.0) ? expert_bytes : 0.0;
    const double launch_ms = (std::isfinite(pcie_launch_us) && pcie_launch_us > 0.0) ? pcie_launch_us * 1e-3 : 0.0;
    const double ddr_cap_ms = (std::isfinite(bw_ddr_total_gbps) && bw_ddr_total_gbps > 0.0)
                                  ? (static_cast<double>(k) * eb) / (bw_ddr_total_gbps * 1e6)
                                  : 0.0;

    // Exhaustive search over split m in [k..0] (m experts on CPU, k-m on PCIe DMA):
    // minimizes max({t_cpu(m), t_pcie(k-m), t_ddr_total}); iterating k->0 prefers CPU on exact ties!
    size_t best_m = k;
    double best_ms = std::numeric_limits<double>::infinity();
    for (size_t step = 0; step <= k; ++step) {
        const size_t m = k - step;
        const size_t d = k - m;
        if (d > 0 && pcie_bw <= 0.0) continue;
        const double t_cpu = (m > 0) ? (static_cast<double>(m) * eb) / (cpu_bw * 1e6) : 0.0;
        const double t_pcie = (d > 0) ? ((static_cast<double>(d) * eb) / (pcie_bw * 1e6) + launch_ms) : 0.0;
        const double t_step = std::max({t_cpu, t_pcie, ddr_cap_ms});
        if (t_step < best_ms) {
            best_ms = t_step;
            best_m = m;
        }
    }
    for (size_t i = 0; i < best_m; ++i) p.cpu_ram_experts.push_back(ram_exps[i]);
    for (size_t i = best_m; i < k; ++i) p.pcie_ram_experts.push_back(ram_exps[i]);
    p.est_step_ms = std::isfinite(best_ms) ? best_ms : 0.0;
    return p;
}

// ---------------------------------------------------------------------------
// ExpLruHugePool: 2 MiB-aligned fixed-slot LRU pool for RAM-resident experts
// ---------------------------------------------------------------------------
// Backed by HugeBuffer (explicit 2 MiB MAP_HUGETLB or 2 MiB-aligned MADV_NOHUGEPAGE + optional NUMA mbind).
// Zero buffer reallocations; O(1) lookup, touch, and LRU eviction.
class ExpLruHugePool {
public:
    ExpLruHugePool() = default;
    ExpLruHugePool(const ExpLruHugePool&) = delete;
    ExpLruHugePool& operator=(const ExpLruHugePool&) = delete;

    void init(size_t num_slots, size_t slot_bytes, int numa_node = -1, bool prefer_hugepages = true) {
        if (num_slots == 0 || slot_bytes == 0)
            throw std::invalid_argument("ExpLruHugePool::init: num_slots and slot_bytes must be > 0");
        if (slot_bytes > std::numeric_limits<size_t>::max() - 4095ull) throw std::bad_alloc();
        const size_t stride = ((slot_bytes + 4095ull) / 4096ull) * 4096ull;
        if (num_slots > std::numeric_limits<size_t>::max() / stride) throw std::bad_alloc();

        // Allocate into a temporary HugeBuffer first for strong exception safety.
        HugeBuffer tmp;
        tmp.allocate(num_slots * stride, numa_node, prefer_hugepages);

        buf_ = std::move(tmp);
        slot_stride_ = stride;
        num_slots_ = num_slots;
        slots_.assign(num_slots_, Slot{});
        for (size_t i = 0; i < num_slots_; ++i) {
            slots_[i].prev = (i == 0) ? kNone : (i - 1);
            slots_[i].next = (i + 1 == num_slots_) ? kNone : (i + 1);
        }
        head_ = 0;
        tail_ = num_slots_ - 1;
        key_to_slot_.clear();
        key_to_slot_.reserve(num_slots_ * 2);
        hits_ = 0;
        misses_ = 0;
        evictions_ = 0;
    }

    size_t num_slots() const { return num_slots_; }
    size_t slot_stride() const { return slot_stride_; }
    const HugeBuffer& buffer() const { return buf_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t evictions() const { return evictions_; }

    // Look up key; if present, promotes to MRU head and returns pointer. Returns nullptr on miss.
    uint8_t* get(uint64_t key) {
        if (slots_.empty()) return nullptr;
        auto it = key_to_slot_.find(key);
        if (it == key_to_slot_.end()) {
            ++misses_;
            return nullptr;
        }
        ++hits_;
        move_to_front(it->second);
        return slot_ptr(it->second);
    }

    // Acquire a slot for `key` (returns existing slot on hit, or evicts LRU tail on miss).
    // Sets `was_hit` so caller only loads data on miss. Returns nullptr if uninitialized.
    uint8_t* acquire(uint64_t key, bool& was_hit) {
        if (slots_.empty() || tail_ == kNone) {
            was_hit = false;
            return nullptr;
        }
        auto it = key_to_slot_.find(key);
        if (it != key_to_slot_.end()) {
            was_hit = true;
            ++hits_;
            move_to_front(it->second);
            return slot_ptr(it->second);
        }
        was_hit = false;
        ++misses_;
        const size_t victim = tail_;
        if (slots_[victim].occupied) {
            key_to_slot_.erase(slots_[victim].key);
            ++evictions_;
        }
        slots_[victim].occupied = true;
        slots_[victim].key = key;
        key_to_slot_[key] = victim;
        move_to_front(victim);
        return slot_ptr(victim);
    }

private:
    static constexpr size_t kNone = std::numeric_limits<size_t>::max();
    struct Slot {
        uint64_t key = 0;
        bool occupied = false;
        size_t prev = kNone;
        size_t next = kNone;
    };

    uint8_t* slot_ptr(size_t idx) { return buf_.data() + idx * slot_stride_; }

    void move_to_front(size_t idx) {
        if (idx == head_) return;
        const size_t p = slots_[idx].prev;
        const size_t n = slots_[idx].next;
        if (p != kNone) slots_[p].next = n;
        if (n != kNone) slots_[n].prev = p;
        if (idx == tail_) tail_ = p;
        slots_[idx].prev = kNone;
        slots_[idx].next = head_;
        if (head_ != kNone) slots_[head_].prev = idx;
        head_ = idx;
        if (tail_ == kNone) tail_ = idx;
    }

    HugeBuffer buf_;
    size_t num_slots_ = 0;
    size_t slot_stride_ = 0;
    std::vector<Slot> slots_;
    size_t head_ = kNone, tail_ = kNone;
    std::unordered_map<uint64_t, size_t> key_to_slot_;
    uint64_t hits_ = 0, misses_ = 0, evictions_ = 0;
};

}  // namespace ink::hw
