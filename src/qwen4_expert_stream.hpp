#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "expert_eviction.hpp"

namespace ink {

/** One expert read the caller must perform: copy expert `expert` of layer `layer` into pool slot `slot`. */
struct Qwen4ExpertLoad {
    int slot = -1;
    int layer = -1;
    int expert = -1;
};

/**
 * Host bookkeeping for a fixed pool of NVFP4 expert slots shared by every MoE layer. The kernels
 * index experts by slot, so each layer call maps its routed expert ids to slots and reads the
 * missing experts first. Slots handed out by the last acquire stay pinned until the next acquire,
 * because the kernel that reads them is still in flight while the next layer is prefetched.
 */
class Qwen4ExpertSlotPool {
public:
    struct Stats {
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t prefetch_issued = 0;
        uint64_t prefetch_hits = 0;
    };

    Qwen4ExpertSlotPool(int num_slots, int num_layers, int num_experts)
        : num_slots_(num_slots), num_layers_(num_layers), num_experts_(num_experts),
          slot_layer_(static_cast<size_t>(num_slots), -1), slot_expert_(static_cast<size_t>(num_slots), -1),
          slot_touch_(static_cast<size_t>(num_slots), 0), slot_rehits_(static_cast<size_t>(num_slots), 0),
          slot_pinned_(static_cast<size_t>(num_slots), 0), slot_prefetched_(static_cast<size_t>(num_slots), 0),
          map_(static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts), -1),
          usage_freq_(static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts), 0) {
        if (num_slots <= 0 || num_layers <= 0 || num_experts <= 0) {
            throw std::runtime_error("Qwen4ExpertSlotPool needs positive slots, layers and experts");
        }
    }

    int num_slots() const { return num_slots_; }

    /** Slot holding expert `expert` of `layer`, or -1 when it is not resident. */
    int slot_of(int layer, int expert) const {
        if (!valid(layer, expert)) return -1;
        return map_[key(layer, expert)];
    }

    /**
     * Releases the previous pins, maps the n routed ids of `layer` to slots in out_slots (an id
     * outside [0, num_experts) maps to -1, which the kernels skip) and pins them. Returns the loads
     * for experts that were not resident; their slots count as resident from now on. Throws when the
     * layer routes to more distinct experts than the pool holds.
     */
    std::vector<Qwen4ExpertLoad> acquire(int layer, const int32_t* ids, int n, int32_t* out_slots,
                                         bool is_prefill = false) {
        for (int s : pinned_) slot_pinned_[static_cast<size_t>(s)] = 0;
        pinned_.clear();
        if (layer < 0 || layer >= num_layers_) throw std::runtime_error("Qwen4ExpertSlotPool: layer out of range");
        std::vector<int> distinct;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            if (!valid(layer, e)) continue;
            bool seen = false;
            for (int d : distinct) seen = seen || d == e;
            if (!seen) distinct.push_back(e);
        }
        if (static_cast<int>(distinct.size()) > num_slots_) {
            throw std::runtime_error("Qwen4ExpertSlotPool: a layer routes to more experts than the pool has slots");
        }
        schedule_.on_layer(layer);
        std::vector<Qwen4ExpertLoad> loads;
        for (int e : distinct) {
            const size_t k = key(layer, e);
            const int s = map_[k];
            if (s < 0) continue;
            ++stats_.hits;
            if (slot_prefetched_[static_cast<size_t>(s)]) {
                ++stats_.prefetch_hits;
                slot_prefetched_[static_cast<size_t>(s)] = 0;
                bump_freq(k, is_prefill ? 1u : 2u);
            } else {
                ++slot_rehits_[static_cast<size_t>(s)];
                bump_freq(k, is_prefill ? 1u : 4u);
            }
            touch_and_pin(s);
        }
        for (int e : distinct) {
            const size_t k = key(layer, e);
            if (map_[k] >= 0) continue;
            const int s = pick_victim([](int) { return true; });
            if (s < 0) throw std::runtime_error("Qwen4ExpertSlotPool: no unpinned slot left");
            assign(s, layer, e, false);
            if (!is_prefill) {
                bump_freq(k, 2u);
                if (++decode_loads_since_aging_ >= static_cast<uint64_t>(num_slots_) * 4ull) {
                    decode_loads_since_aging_ = 0;
                    for (uint32_t& f : usage_freq_) f >>= 1;
                }
            }
            touch_and_pin(s);
            ++stats_.misses;
            loads.push_back({s, layer, e});
        }
        for (int i = 0; i < n; ++i) out_slots[i] = valid(layer, ids[i]) ? map_[key(layer, ids[i])] : -1;
        return loads;
    }

    /**
     * Reserves slots for up to max_loads predicted experts of `layer` that are not resident, never
     * evicting a pinned slot or another expert predicted in the same call, and returns their loads.
     */
    std::vector<Qwen4ExpertLoad> prefetch(int layer, const int32_t* ids, int n, int max_loads) {
        std::vector<Qwen4ExpertLoad> loads;
        if (layer < 0 || layer >= num_layers_) return loads;
        std::vector<uint8_t> reserved(static_cast<size_t>(num_slots_), 0);
        for (int i = 0; i < n && static_cast<int>(loads.size()) < max_loads; ++i) {
            const int e = ids[i];
            if (!valid(layer, e) || map_[key(layer, e)] >= 0) continue;
            const int s = pick_victim([&](int c) { return reserved[static_cast<size_t>(c)] == 0; });
            if (s < 0) break;
            assign(s, layer, e, true);
            slot_touch_[static_cast<size_t>(s)] = ++clock_;
            reserved[static_cast<size_t>(s)] = 1;
            ++stats_.prefetch_issued;
            loads.push_back({s, layer, e});
        }
        return loads;
    }

    /** Forgets the expert in `slot` after its read failed, so the slot is reused as empty. */
    void invalidate(int slot) {
        if (slot < 0 || slot >= num_slots_) return;
        const size_t s = static_cast<size_t>(slot);
        if (slot_layer_[s] >= 0) map_[key(slot_layer_[s], slot_expert_[s])] = -1;
        slot_layer_[s] = -1;
        slot_expert_[s] = -1;
        slot_rehits_[s] = 0;
        slot_prefetched_[s] = 0;
    }

    const Stats& stats() const { return stats_; }

private:
    bool valid(int layer, int expert) const {
        return layer >= 0 && layer < num_layers_ && expert >= 0 && expert < num_experts_;
    }
    size_t key(int layer, int expert) const {
        return static_cast<size_t>(layer) * static_cast<size_t>(num_experts_) + static_cast<size_t>(expert);
    }

    void bump_freq(size_t k, uint32_t delta) {
        constexpr uint32_t kMaxFreq = 1024u;
        const uint32_t cur = usage_freq_[k];
        usage_freq_[k] = (cur + delta > kMaxFreq) ? kMaxFreq : (cur + delta);
    }

    uint32_t slot_score(int i) const {
        const size_t s = static_cast<size_t>(i);
        if (slot_prefetched_[s]) return 0u;
        const int l = slot_layer_[s];
        const int e = slot_expert_[s];
        if (l < 0 || e < 0) return 0u;
        return usage_freq_[key(l, e)];
    }

    /**
     * Scan-resistant LFU victim selection:
     * 1. Empty slots first.
     * 2. Lowest usage frequency first (so wide prefill scans recycle cold/scan slots instead of
     *    evicting hot decode experts).
     * 3. Among tied zero-frequency slots: furthest Belady layer distance first, then oldest touch (LRU).
     * 4. Among tied positive-frequency slots: oldest touch (LRU).
     */
    template <typename Extra>
    int pick_victim(Extra extra) const {
        int victim = -1;
        uint32_t best_score = std::numeric_limits<uint32_t>::max();
        uint64_t best_distance = 0;
        uint64_t best_touch = std::numeric_limits<uint64_t>::max();
        for (int i = 0; i < num_slots_; ++i) {
            if (slot_pinned_[static_cast<size_t>(i)] != 0 || !extra(i)) continue;
            const int layer = slot_layer_[static_cast<size_t>(i)];
            if (layer < 0) return i;
            const uint32_t score = slot_score(i);
            const uint64_t distance = (score == 0u) ? schedule_.distance_to_next_use(layer) : 0ull;
            const uint64_t touch = slot_touch_[static_cast<size_t>(i)];
            bool better = victim < 0;
            if (!better && score != best_score) better = score < best_score;
            if (!better && score == best_score) {
                better = distance > best_distance || (distance == best_distance && touch < best_touch);
            }
            if (better) {
                victim = i;
                best_score = score;
                best_distance = distance;
                best_touch = touch;
            }
        }
        return victim;
    }

    void assign(int slot, int layer, int expert, bool prefetched) {
        invalidate(slot);
        const size_t s = static_cast<size_t>(slot);
        slot_layer_[s] = layer;
        slot_expert_[s] = expert;
        slot_prefetched_[s] = prefetched ? 1 : 0;
        map_[key(layer, expert)] = slot;
    }

    void touch_and_pin(int slot) {
        const size_t s = static_cast<size_t>(slot);
        slot_touch_[s] = ++clock_;
        if (!slot_pinned_[s]) {
            slot_pinned_[s] = 1;
            pinned_.push_back(slot);
        }
    }

    int num_slots_;
    int num_layers_;
    int num_experts_;
    std::vector<int> slot_layer_;
    std::vector<int> slot_expert_;
    std::vector<uint64_t> slot_touch_;
    std::vector<uint32_t> slot_rehits_;
    std::vector<uint8_t> slot_pinned_;
    std::vector<uint8_t> slot_prefetched_;
    std::vector<int> map_;
    std::vector<uint32_t> usage_freq_;
    std::vector<int> pinned_;
    uint64_t clock_ = 0;
    uint64_t decode_loads_since_aging_ = 0;
    LayerScheduleTracker schedule_;
    Stats stats_;
};

/** Expert streaming decision: whether to stream and the pool size in slots. */
struct Qwen4StreamPlan {
    bool stream = false;
    int slots = 0;
};

/** Memory kept free for the CUDA context, activations and the OS when the pool is sized automatically. */
constexpr uint64_t kQwen4StreamReserveBytes = 512ull << 20;

/**
 * Decides whether Qwen4 experts stream from storage. force < 0 never streams, force > 0 always
 * streams, force == 0 streams only when resident_bytes plus every expert plus the reserve exceed
 * avail_bytes. The pool takes what is left of avail_bytes after resident_bytes and the reserve, or
 * pool_gb GiB when pool_gb > 0 and that is smaller; it never exceeds one slot per expert. Throws when
 * the pool cannot hold one full layer (num_experts slots).
 */
inline Qwen4StreamPlan qwen4_plan_expert_stream(uint64_t avail_bytes, uint64_t resident_bytes, uint64_t expert_bytes,
                                                int num_layers, int num_experts, int force, double pool_gb) {
    Qwen4StreamPlan plan;
    if (force < 0 || expert_bytes == 0 || num_layers <= 0 || num_experts <= 0) return plan;
    const uint64_t all_slots = static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(num_experts);
    const uint64_t needed = resident_bytes + expert_bytes * all_slots + kQwen4StreamReserveBytes;
    if (force == 0 && needed <= avail_bytes) return plan;
    uint64_t pool_bytes = 0;
    if (avail_bytes > resident_bytes + kQwen4StreamReserveBytes) {
        pool_bytes = avail_bytes - resident_bytes - kQwen4StreamReserveBytes;
    }
    if (pool_gb > 0.0) {
        pool_bytes = std::min(pool_bytes, static_cast<uint64_t>(pool_gb * static_cast<double>(1ull << 30)));
    }
    const uint64_t slots = std::min<uint64_t>(pool_bytes / expert_bytes, all_slots);
    if (slots < static_cast<uint64_t>(num_experts)) {
        throw std::runtime_error("Qwen4 expert streaming: the pool cannot hold one layer's experts");
    }
    plan.stream = true;
    plan.slots = static_cast<int>(slots);
    return plan;
}

/**
 * Whether Qwen4 experts stream from storage at load: never with no_hybrid, always with hybrid, and
 * otherwise only on an integrated GPU with tp_size 1 when the checkpoint plus the reserve exceeds the
 * available memory.
 */
inline bool qwen4_should_stream_experts(bool integrated, int tp_size, bool hybrid, bool no_hybrid, uint64_t file_bytes,
                                        uint64_t avail_bytes) {
    if (no_hybrid) return false;
    if (hybrid) return true;
    return integrated && tp_size == 1 && file_bytes + kQwen4StreamReserveBytes > avail_bytes;
}

/** Token history the PLE lookup keeps after a forward of T tokens, as qwen4_ple_update_hist_kernel does. */
inline void qwen4_ple_advance_hist(int64_t hist[2], const int32_t* tokens, int T) {
    if (T >= 2) {
        hist[0] = tokens[T - 2];
        hist[1] = tokens[T - 1];
    } else if (T == 1) {
        hist[0] = hist[1];
        hist[1] = tokens[0];
    }
}

}
