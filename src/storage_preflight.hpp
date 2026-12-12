#pragma once
// WarpGrid storage preflight: detects NVMe volumes backed by Host Memory Buffer (HMB-only / DRAM-less)
// so Cold-MoE streaming and --ssd-cache warn early about random-read p99 tail-latency cliffs.
//
// Linux: resolves any path (including uncreated subdirectories and dm-crypt/LVM/mdraid slave chains)
// via stat() -> /sys/dev/block/<maj>:<min> -> /sys/class/nvme/<ctrl>/{hmb,model,firmware_rev}.
// Zero root privileges, zero external binaries, pure POSIX/C++20 stdlib.

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <queue>
#include <set>
#include <string>
#include <vector>

#ifdef __linux__
#include <sys/stat.h>
#include <sys/sysmacros.h>
#endif

namespace ink::storage {

struct StorageVolumeInfo {
    std::string query_path;
    std::string block_device;
    std::string nvme_ctrl;
    std::string model;
    std::string firmware;
    bool is_nvme = false;
    bool hmb_active = false;
    bool dram_less_suspected = false;
    std::string warning;
};

inline std::string trim_ascii(std::string s) {
    auto is_ws = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

inline std::string read_small_sysfs_file(const std::filesystem::path& p) {
    std::ifstream ifs(p);
    if (!ifs.is_open()) return {};
    std::string line;
    std::getline(ifs, line);
    return trim_ascii(std::move(line));
}

// Extract NVMe controller name ("nvme0", "nvme12") from a block device name such as
// "nvme0n1", "nvme0n1p3", "nvme0", or Linux multipath "nvme0c1n1" (-> controller "nvme1").
// Returns "" for non-NVMe devices.
inline std::string extract_nvme_ctrl_name(const std::string& dev_name) {
    if (dev_name.size() < 5 || dev_name.compare(0, 4, "nvme") != 0) return {};
    size_t i = 4;
    if (!std::isdigit(static_cast<unsigned char>(dev_name[i]))) return {};
    while (i < dev_name.size() && std::isdigit(static_cast<unsigned char>(dev_name[i]))) ++i;
    if (i == dev_name.size() || dev_name[i] == 'n') return dev_name.substr(0, i);
    // Multipath namespace form: nvme<subsys>c<ctrl>n<ns>[p<part>] -> controller is nvme<ctrl>.
    if (dev_name[i] == 'c') {
        const size_t c_start = i + 1;
        size_t j = c_start;
        while (j < dev_name.size() && std::isdigit(static_cast<unsigned char>(dev_name[j]))) ++j;
        if (j > c_start && (j == dev_name.size() || dev_name[j] == 'n')) {
            return "nvme" + dev_name.substr(c_start, j - c_start);
        }
    }
    return {};
}

// Inspect a single /sys/class/nvme/<ctrl> directory.
// Pure and deterministic so unit tests can pass synthetic sysfs fixtures.
inline StorageVolumeInfo probe_nvme_ctrl_sysfs(const std::filesystem::path& ctrl_dir,
                                               const std::string& ctrl_name,
                                               const std::string& block_device = "",
                                               const std::string& query_path = "") {
    StorageVolumeInfo info;
    info.query_path = query_path;
    info.block_device = block_device;
    info.nvme_ctrl = ctrl_name;
    info.is_nvme = !ctrl_name.empty();
    if (!info.is_nvme) return info;

    info.model = read_small_sysfs_file(ctrl_dir / "model");
    info.firmware = read_small_sysfs_file(ctrl_dir / "firmware_rev");
    const std::string hmb_val = read_small_sysfs_file(ctrl_dir / "hmb");
    if (!hmb_val.empty()) {
        // Linux nvme driver exposes /sys/class/nvme/nvmeX/hmb as "1" when Host Memory Buffer is active.
        info.hmb_active = (hmb_val == "1");
        info.dram_less_suspected = info.hmb_active;
    }

    if (info.hmb_active) {
        std::string label = info.model.empty() ? info.nvme_ctrl : (info.model + " (" + info.nvme_ctrl + ")");
        info.warning = "NVMe " + label +
                       " is using Host Memory Buffer (HMB-only / DRAM-less); random-read p99 latency degrades under "
                       "Cold-MoE streaming and --ssd-cache load. Prefer a dedicated-DRAM NVMe volume when available.";
    }
    return info;
}

// Walk dm-crypt / LVM / mdraid slave chains under sysfs (e.g. dm-1 -> dm-0 -> nvme0n1p3)
// up to max_hops to locate the underlying NVMe controller name and leaf block device.
inline std::pair<std::string, std::string> resolve_nvme_ctrl_from_sysfs_block(
    const std::string& initial_block_dev,
    const std::filesystem::path& sys_class_block_root = "/sys/class/block",
    int max_hops = 8) {
    if (initial_block_dev.empty()) return {{}, {}};

    std::queue<std::pair<std::string, int>> q;
    std::set<std::string> visited;
    q.push({initial_block_dev, 0});
    visited.insert(initial_block_dev);

    while (!q.empty()) {
        auto [dev, depth] = q.front();
        q.pop();

        std::string ctrl = extract_nvme_ctrl_name(dev);
        if (!ctrl.empty()) return {ctrl, dev};
        if (depth >= max_hops) continue;

        std::error_code ec;
        std::filesystem::path slaves_dir = sys_class_block_root / dev / "slaves";
        if (!std::filesystem::exists(slaves_dir, ec) || !std::filesystem::is_directory(slaves_dir, ec)) continue;

        std::vector<std::string> next_devs;
        for (const auto& entry : std::filesystem::directory_iterator(slaves_dir, ec)) {
            if (ec) break;
            std::string child = entry.path().filename().string();
            if (!child.empty() && visited.insert(child).second) {
                next_devs.push_back(std::move(child));
            }
        }
        std::sort(next_devs.begin(), next_devs.end());
        for (auto& child : next_devs) {
            q.push({std::move(child), depth + 1});
        }
    }
    return {{}, initial_block_dev};
}

inline StorageVolumeInfo probe_storage_volume(const std::string& path,
                                              const std::filesystem::path& sys_dev_block_root = "/sys/dev/block",
                                              const std::filesystem::path& sys_class_block_root = "/sys/class/block",
                                              const std::filesystem::path& sys_class_nvme_root = "/sys/class/nvme") {
    StorageVolumeInfo info;
    info.query_path = path;
#ifdef __linux__
    if (path.empty()) return info;
    std::error_code ec;
    std::filesystem::path cur(path);
    // Walk up until we find an existing path (supports not-yet-created --ssd-cache subdirectories).
    while (!cur.empty() && !std::filesystem::exists(cur, ec)) {
        auto parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    if (cur.empty()) cur = ".";

    struct stat st{};
    if (::stat(cur.c_str(), &st) != 0) return info;

    const unsigned int maj = major(st.st_dev);
    const unsigned int min_dev = minor(st.st_dev);
    std::filesystem::path dev_link = sys_dev_block_root / (std::to_string(maj) + ":" + std::to_string(min_dev));
    std::filesystem::path resolved = std::filesystem::canonical(dev_link, ec);
    if (ec || resolved.empty()) return info;

    const std::string top_dev = resolved.filename().string();
    auto [ctrl, leaf_dev] = resolve_nvme_ctrl_from_sysfs_block(top_dev, sys_class_block_root);
    info.block_device = leaf_dev.empty() ? top_dev : leaf_dev;
    if (ctrl.empty()) return info;

    return probe_nvme_ctrl_sysfs(sys_class_nvme_root / ctrl, ctrl, info.block_device, path);
#else
    (void)sys_dev_block_root;
    (void)sys_class_block_root;
    (void)sys_class_nvme_root;
    return info;
#endif
}

// Split a comma-separated list of directories (e.g. --ssd-cache /mnt/a,/mnt/b) and probe unique NVMe controllers.
inline std::vector<StorageVolumeInfo> collect_storage_preflight(const std::vector<std::string>& raw_paths) {
    std::vector<StorageVolumeInfo> results;
    std::set<std::string> seen_ctrls;
    for (const auto& entry : raw_paths) {
        size_t pos = 0;
        while (pos <= entry.size()) {
            size_t comma = entry.find(',', pos);
            std::string p = trim_ascii(entry.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
            if (!p.empty()) {
                StorageVolumeInfo vi = probe_storage_volume(p);
                if (vi.is_nvme && seen_ctrls.insert(vi.nvme_ctrl).second) {
                    results.push_back(std::move(vi));
                }
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    return results;
}

inline void log_storage_preflight(const std::vector<std::string>& raw_paths, FILE* out = stderr) {
    if (!out) return;
    auto vols = collect_storage_preflight(raw_paths);
    for (const auto& v : vols) {
        std::fprintf(out, "[warpgrid] storage: %s -> %s (%s, model=%s, hmb=%s)\n",
                     v.query_path.c_str(),
                     v.block_device.c_str(),
                     v.nvme_ctrl.c_str(),
                     v.model.empty() ? "unknown" : v.model.c_str(),
                     v.hmb_active ? "on/DRAM-less" : "off");
        if (!v.warning.empty()) {
            std::fprintf(out, "[warpgrid] warn: %s\n", v.warning.c_str());
        }
    }
}

}  // namespace ink::storage
