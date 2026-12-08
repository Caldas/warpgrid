#pragma once
#include "models/ergo/config.hpp"
#include "models/ergo/cuda/kernels.cuh"
#include "tier_manager.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ink {

struct ErgoExpertEntry {
    ErgoExpertQuant quant = ErgoExpertQuant::MXFP4;
    size_t blob_bytes = 0;
    uint8_t* h_pinned = nullptr;
    uint8_t* d_uva = nullptr;
    int vram_slot = -1;
    bool vram_pinned = false;
};

class ErgoTierPool {
    struct VramSlot {
        int moe_layer = -1;
        int expert = -1;
        uint64_t last_step = 0;
        bool promo_inflight = false;
        bool pinned = false;
        cudaEvent_t done_ev = nullptr;
        cudaEvent_t use_done_ev = nullptr;
    };

    int num_moe_layers_ = 0;
    int num_experts_ = 0;
    int hidden_size_ = 0;
    int moe_inter_ = 0;
    size_t slot_stride_ = 0;
    int num_vram_slots_ = 0;
    int pinned_vram_slots_used_ = 0;
    int dynamic_slot_base_ = 0;
    int num_dynamic_slots_ = 0;
    uint64_t step_counter_ = 0;
    uint64_t decay_period_ = 256;
    bool initialized_ = false;
    bool use_uva_zerocopy_ = false;

    uint8_t* d_vram_pool_ = nullptr;
    uint8_t* d_stage_[2] = {nullptr, nullptr};
    int stage_toggle_ = 0;
    cudaStream_t promo_stream_ = nullptr;

    std::vector<uint8_t*> pinned_blocks_;
    std::vector<ErgoExpertEntry> entries_;
    std::vector<uint32_t> hit_counts_;
    std::vector<VramSlot> vram_slots_;
    ErgoExpertLayout layouts_[4];
    TierManagerStats stats_{};

    int flat_idx(int moe_layer, int expert) const {
        return moe_layer * num_experts_ + expert;
    }

    uint8_t* slot_ptr(int slot) const {
        return d_vram_pool_ + (size_t)slot * slot_stride_;
    }

public:
    ~ErgoTierPool() { destroy(); }

    void destroy() {
        if (!initialized_) return;
        if (promo_stream_) {
            cudaStreamSynchronize(promo_stream_);
            cudaStreamDestroy(promo_stream_);
            promo_stream_ = nullptr;
        }
        for (auto& s : vram_slots_) {
            if (s.done_ev) {
                cudaEventDestroy(s.done_ev);
                s.done_ev = nullptr;
            }
            if (s.use_done_ev) {
                cudaEventDestroy(s.use_done_ev);
                s.use_done_ev = nullptr;
            }
        }
        if (d_vram_pool_) {
            cudaFree(d_vram_pool_);
            d_vram_pool_ = nullptr;
        }
        for (int i = 0; i < 2; ++i) {
            if (d_stage_[i]) {
                cudaFree(d_stage_[i]);
                d_stage_[i] = nullptr;
            }
        }
        for (void* p : pinned_blocks_) {
            if (p) cudaFreeHost(p);
        }
        pinned_blocks_.clear();
        entries_.clear();
        hit_counts_.clear();
        vram_slots_.clear();
        pinned_vram_slots_used_ = 0;
        dynamic_slot_base_ = 0;
        num_dynamic_slots_ = 0;
        initialized_ = false;
    }

    void init(int num_moe_layers, int num_experts, int hidden_size, int moe_inter,
              size_t vram_budget_bytes, size_t slot_stride_override = 0,
              bool use_uva_zerocopy = false, int reserve_dynamic_slots = 64) {
        destroy();
        num_moe_layers_ = num_moe_layers;
        num_experts_ = num_experts;
        hidden_size_ = hidden_size;
        moe_inter_ = moe_inter;
        use_uva_zerocopy_ = use_uva_zerocopy;

        layouts_[(int)ErgoExpertQuant::MXFP4] = ErgoExpertLayout::make(ErgoExpertQuant::MXFP4, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::Q3_G32] = ErgoExpertLayout::make(ErgoExpertQuant::Q3_G32, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::Q2_G32] = ErgoExpertLayout::make(ErgoExpertQuant::Q2_G32, hidden_size, moe_inter);
        layouts_[(int)ErgoExpertQuant::Q2_G64] = ErgoExpertLayout::make(ErgoExpertQuant::Q2_G64, hidden_size, moe_inter);

        slot_stride_ = (slot_stride_override > 0)
            ? slot_stride_override
            : layouts_[(int)ErgoExpertQuant::MXFP4].total_bytes;
        const int total_experts = num_moe_layers * num_experts;
        entries_.assign(total_experts, ErgoExpertEntry{});
        hit_counts_.assign(total_experts, 0u);

        size_t stage_bytes = slot_stride_ * 2u;
        size_t pool_budget = (vram_budget_bytes > stage_bytes) ? (vram_budget_bytes - stage_bytes) : 0u;
        num_vram_slots_ = (slot_stride_ > 0)
            ? std::min(total_experts, (int)(pool_budget / slot_stride_))
            : 0;

        if (num_vram_slots_ > 0) {
            cudaError_t err = cudaMalloc(&d_vram_pool_, (size_t)num_vram_slots_ * slot_stride_);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("ErgoTierPool VRAM alloc failed: ") + cudaGetErrorString(err));
            }
        }
        for (int i = 0; i < 2; ++i) {
            cudaError_t err = cudaMalloc(&d_stage_[i], slot_stride_);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("ErgoTierPool staging alloc failed: ") + cudaGetErrorString(err));
            }
        }
        cudaStreamCreateWithFlags(&promo_stream_, cudaStreamNonBlocking);

        vram_slots_.resize(num_vram_slots_);
        for (auto& s : vram_slots_) {
            cudaEventCreateWithFlags(&s.done_ev, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&s.use_done_ev, cudaEventDisableTiming);
        }
        int dyn = (num_vram_slots_ < total_experts) ? std::min(reserve_dynamic_slots, num_vram_slots_) : 0;
        dynamic_slot_base_ = num_vram_slots_ - dyn;
        num_dynamic_slots_ = dyn;
        pinned_vram_slots_used_ = 0;
        decay_period_ = TierLfuAgedLruPolicy::decay_period(std::max(1, num_dynamic_slots_));
        initialized_ = true;
    }

    int max_pinned_vram_slots() const { return dynamic_slot_base_; }
    int remaining_pinned_vram_slots() const { return std::max(0, dynamic_slot_base_ - pinned_vram_slots_used_); }

    bool register_vram_pinned_expert(int moe_layer, int expert, ErgoExpertQuant q,
                                     const uint8_t* h_src, size_t blob_bytes, cudaStream_t stream) {
        if (pinned_vram_slots_used_ >= dynamic_slot_base_ || blob_bytes > slot_stride_) return false;
        int slot = pinned_vram_slots_used_++;
        cudaMemcpyAsync(slot_ptr(slot), h_src, blob_bytes, cudaMemcpyHostToDevice, stream);
        int idx = flat_idx(moe_layer, expert);
        auto& e = entries_[idx];
        e.quant = q;
        e.blob_bytes = blob_bytes;
        e.h_pinned = nullptr;
        e.d_uva = nullptr;
        e.vram_slot = slot;
        e.vram_pinned = true;

        auto& vs = vram_slots_[slot];
        vs.moe_layer = moe_layer;
        vs.expert = expert;
        vs.last_step = 0;
        vs.promo_inflight = false;
        vs.pinned = true;
        return true;
    }

    uint8_t* alloc_layer_pinned_buffer(size_t total_bytes) {
        if (total_bytes == 0) return nullptr;
        uint8_t* ptr = nullptr;
        unsigned int flags = use_uva_zerocopy_ ? cudaHostAllocMapped : cudaHostAllocDefault;
        cudaError_t err = cudaHostAlloc(&ptr, total_bytes, flags);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("ErgoTierPool pinned DDR5 alloc failed: ") + cudaGetErrorString(err));
        }
        pinned_blocks_.push_back(ptr);
        return ptr;
    }

    void register_ram_expert(int moe_layer, int expert, ErgoExpertQuant q, uint8_t* h_pinned_ptr, size_t blob_bytes) {
        int idx = flat_idx(moe_layer, expert);
        auto& e = entries_[idx];
        e.quant = q;
        e.blob_bytes = blob_bytes;
        e.h_pinned = h_pinned_ptr;
        e.vram_slot = -1;
        e.vram_pinned = false;
        if (use_uva_zerocopy_ && h_pinned_ptr) {
            void* dptr = nullptr;
            if (cudaHostGetDevicePointer(&dptr, h_pinned_ptr, 0) == cudaSuccess) {
                e.d_uva = static_cast<uint8_t*>(dptr);
            }
        }
    }

    const ErgoExpertLayout& layout_for(ErgoExpertQuant q) const {
        return layouts_[(int)q];
    }

    const uint8_t* acquire_expert_blob(int moe_layer, int expert, ErgoExpertQuant& out_q, cudaStream_t compute_stream) {
        ++step_counter_;
        ++stats_.total_expert_calls;
        if (decay_period_ > 0 && (step_counter_ % decay_period_) == 0) {
            TierLfuAgedLruPolicy::decay(hit_counts_);
            ++stats_.lfu_decays;
        }

        const int idx = flat_idx(moe_layer, expert);
        auto& ent = entries_[idx];
        out_q = ent.quant;
        uint32_t score = ++hit_counts_[idx];

        if (ent.vram_slot >= 0) {
            auto& vs = vram_slots_[ent.vram_slot];
            if (vs.pinned || !vs.promo_inflight || cudaEventQuery(vs.done_ev) == cudaSuccess) {
                vs.promo_inflight = false;
                vs.last_step = step_counter_;
                ++stats_.vram_hits;
                return slot_ptr(ent.vram_slot);
            }
        }

        const uint8_t* exec_ptr = nullptr;
        if (use_uva_zerocopy_ && ent.d_uva) {
            ++stats_.ram_uva_zerocopy;
            exec_ptr = ent.d_uva;
        } else {
            int buf = stage_toggle_;
            stage_toggle_ ^= 1;
            cudaMemcpyAsync(d_stage_[buf], ent.h_pinned, ent.blob_bytes, cudaMemcpyHostToDevice, compute_stream);
            ++stats_.ram_pinned_dmas;
            ++stats_.pcie_streams;
            exec_ptr = d_stage_[buf];
        }

        if (num_dynamic_slots_ > 0 && ent.vram_slot < 0 && ent.h_pinned != nullptr) {
            int rel_victim = TierLfuAgedLruPolicy::select_slot(
                num_dynamic_slots_,
                (uint64_t)score,
                step_counter_,
                [&](int s) { return vram_slots_[dynamic_slot_base_ + s].moe_layer >= 0; },
                [&](int s) {
                    const auto& vs = vram_slots_[dynamic_slot_base_ + s];
                    return (uint64_t)hit_counts_[flat_idx(vs.moe_layer, vs.expert)];
                },
                [&](int s) { return vram_slots_[dynamic_slot_base_ + s].last_step; });
            if (rel_victim >= 0) {
                int victim = dynamic_slot_base_ + rel_victim;
                auto& vs = vram_slots_[victim];
                if (!vs.promo_inflight) {
                    if (vs.moe_layer >= 0) {
                        entries_[flat_idx(vs.moe_layer, vs.expert)].vram_slot = -1;
                        cudaEventRecord(vs.use_done_ev, compute_stream);
                        cudaStreamWaitEvent(promo_stream_, vs.use_done_ev, 0);
                    }
                    vs.moe_layer = moe_layer;
                    vs.expert = expert;
                    vs.last_step = step_counter_;
                    vs.promo_inflight = true;
                    ent.vram_slot = victim;
                    cudaMemcpyAsync(slot_ptr(victim), ent.h_pinned, ent.blob_bytes, cudaMemcpyHostToDevice, promo_stream_);
                    cudaEventRecord(vs.done_ev, promo_stream_);
                    ++stats_.vram_promotions;
                }
            }
        }
        return exec_ptr;
    }

    int num_vram_slots() const { return num_vram_slots_; }
    int num_pinned_vram_slots() const { return pinned_vram_slots_used_; }
    const TierManagerStats& stats() const { return stats_; }
};

}
