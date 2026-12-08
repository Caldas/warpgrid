#pragma once
// WarpGrid SPEC-04 Marco PC-1: VkDevicePool — Heterogeneous Multi-GPU Proportional Tensor Parallelism.
//
// Coordinates N >= 1 heterogeneous Vulkan devices (e.g. 2x Intel Arc B580, Intel Arc + AMD Radeon,
// or NVIDIA RTX + Intel UHD via --tp-force) with zero CUDA and zero NVLink:
//   - Proportional bandwidth sharding (w_i = BW_vram[i] / sum(BW_vram[j])) via TopologyProbe
//   - Column-parallel (row-sharded) uploads: Q/K/V, Gate/Up, LM head — verbatim GGUF rows, zero requant
//   - Row-parallel (column-sharded) uploads: O, Down — verbatim GGUF super-blocks split on block_elems
//     boundaries (256 for K-quants, 32 for Q4_0/Q4_1/Q8_0, 4 for F32), zero requant
//   - Concurrent multi-GPU execution via VkBatch::submit_async() + wait() (no per-call thread spawn,
//     zero vkQueueWaitIdle)
//   - ReBAR zero-staging for small vectors (<= 64 KiB) + Host-Pinned coherent AllReduce ring buffer
//     (probes VK_EXT_external_memory_dma_buf P2P availability, falls back cleanly to pinned ring)
//   - Per-GPU --vram-budget enforcement + zero-leak RAII lifecycle.
#include "../gguf_loader.hpp"
#include "topology_probe.hpp"
#include "vk_gguf_backend.hpp"
#include "vulkan_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

class VkDevicePool {
public:
    enum class ShardKind : uint8_t { RowSharded = 0, ColSharded = 1 };

    VkDevicePool() = default;
    ~VkDevicePool() {
        mats_.clear();
        slots_.clear();
        inst_.reset();
    }
    VkDevicePool(const VkDevicePool&) = delete;
    VkDevicePool& operator=(const VkDevicePool&) = delete;

    // Probe `devices_spec` ("auto", "all", "0,1", "nvidia,intel", ...), run anti-straggler roofline
    // planner, and initialize all GPUs in the selected Tensor Parallel group (unless num_tp < min_tp_gpus).
    void init(const std::string& devices_spec, double per_gpu_budget_gb, uint64_t host_envelope_bytes = 0,
              bool tp_force = false, uint64_t model_bytes = 5'000'000'000ull, uint32_t n_layers = 32,
              uint32_t hidden_dim = 4096, size_t min_tp_gpus = 1) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        // Strict reverse dependency teardown before creating a new Instance (prevents UAF on re-init).
        mats_.clear();
        slots_.clear();
        probed_.clear();
        plan_ = {};
        all_rebar_ = false;
        all_dma_buf_ = false;
        inst_.reset();

        inst_ = std::make_unique<wv::Instance>("warpgrid-port-channel");
        const auto dev_indices = wv::resolve_vulkan_devices(inst_->devices(), devices_spec);
        probed_ = wv::probe_gpu_topology(*inst_, dev_indices);
        plan_ = wv::plan_heterogeneous_tp(probed_, tp_force, model_bytes, n_layers, hidden_dim);

        if (plan_.tp_entry_indices.size() < min_tp_gpus) {
            return;  // Caller will use single-GPU full-resident path without compiling pipelines twice.
        }

        const uint64_t env = host_envelope_bytes > 0 ? host_envelope_bytes : (vkb::host_available_ram_bytes() * 7 / 10);
        // Split unified host RAM envelope cleanly if multiple UMA devices ever share RAM.
        size_t uma_cnt = 0;
        for (uint32_t pi : plan_.tp_entry_indices)
            if (probed_[pi].is_uma) ++uma_cnt;
        const uint64_t uma_env_each = uma_cnt > 0 ? (env / uma_cnt) : env;

        slots_.reserve(plan_.tp_entry_indices.size());
        all_rebar_ = !plan_.tp_entry_indices.empty();
        all_dma_buf_ = !plan_.tp_entry_indices.empty();

        for (size_t i = 0; i < plan_.tp_entry_indices.size(); ++i) {
            const auto& pe = probed_[plan_.tp_entry_indices[i]];
            auto s = std::make_unique<GpuSlot>();
            s->topo = pe;
            s->weight = plan_.tp_weights[i];
            s->ctx = std::make_unique<wv::VkContext>(*inst_, pe.info);
            s->k = std::make_unique<wv::VkKernels>(*s->ctx);
            s->batch = std::make_unique<wv::VkBatch>(*s->ctx, 16);
            s->budget = vkb::weight_budget_bytes(pe.info, per_gpu_budget_gb, pe.is_uma ? uma_env_each : env);
            s->reserve = std::min<uint64_t>(s->budget / 32, 96ull << 20);
            s->used = 0;
            all_rebar_ = all_rebar_ && pe.has_rebar;
            all_dma_buf_ = all_dma_buf_ && pe.has_dma_buf;
            slots_.push_back(std::move(s));
        }
    }

    bool ready() const { return !slots_.empty(); }
    size_t num_tp_gpus() const { return slots_.size(); }
    const warpgrid::vulkan::TpPlan& plan() const { return plan_; }
    const std::vector<warpgrid::vulkan::GpuTopologyEntry>& probed_topology() const { return probed_; }
    bool all_rebar() const { return all_rebar_; }
    bool all_dma_buf() const { return all_dma_buf_; }

    uint64_t total_resident_bytes() const {
        uint64_t t = 0;
        for (const auto& s : slots_) t += s->used;
        return t;
    }
    uint64_t uma_resident_bytes() const {
        uint64_t t = 0;
        for (const auto& s : slots_) {
            if (s->topo.is_uma) t += s->used;
        }
        return t;
    }
    uint64_t total_vram_bytes() const {
        uint64_t t = 0;
        for (const auto& s : slots_) t += s->topo.info.device_local_bytes;
        return t;
    }
    uint64_t gpu_used_bytes(size_t i) const { return slots_[i]->used; }
    uint64_t gpu_budget_bytes(size_t i) const { return slots_[i]->budget; }
    double gpu_weight(size_t i) const { return slots_[i]->weight; }
    const std::string& gpu_name(size_t i) const { return slots_[i]->topo.info.name; }

    // Upload W[N, K] row-sharded (column-parallel: Q/K/V, gate/up, lm_head) proportionally across TP GPUs.
    // Zero requantization: each GPU gets verbatim contiguous GGUF rows [row0, row0 + rows_i).
    int upload_row_sharded(uint32_t ggml_type, const void* raw, int64_t K, int64_t N, uint32_t row_align = 1) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_.empty() || !raw || K <= 0 || N <= 0 || K > (1LL << 30) || N > (1LL << 30)) return -1;
        bool is_f32 = false;
        wv::GgufFmt fmt = wv::GgufFmt::Q4_0;
        if (!vkb::vk_format_of(ggml_type, K, is_f32, fmt)) return -1;
        if (row_align == 0 || (N % row_align) != 0) row_align = 1;

        const auto slices = wv::partition_units(static_cast<uint32_t>(N), plan_.tp_weights, row_align);
        const size_t rb = is_f32 ? static_cast<size_t>(K) * 4ull : gguf::row_bytes(ggml_type, static_cast<int>(K));

        // Pre-flight budget & maxStorageBufferRange check across ALL GPUs before allocating any shard.
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slices[i].count == 0) continue;
            const uint64_t raw_b = static_cast<uint64_t>(slices[i].count) * rb;
            const uint64_t pad_b = wv::pad4(raw_b);
            if (pad_b > slots_[i]->topo.info.max_storage_buffer_range) return -1;
            if (slots_[i]->used + pad_b + slots_[i]->reserve > slots_[i]->budget) return -1;
        }

        auto sh = std::make_unique<ShardedMat>();
        sh->kind = ShardKind::RowSharded;
        sh->f32 = is_f32;
        sh->fmt = fmt;
        sh->K = static_cast<uint32_t>(K);
        sh->N = static_cast<uint32_t>(N);
        sh->shards.resize(slots_.size());

        const auto* base = static_cast<const uint8_t*>(raw);
        std::vector<uint64_t> added(slots_.size(), 0);
        constexpr uint64_t kChunkBytes = 64ull << 20;
        try {
            for (size_t i = 0; i < slots_.size(); ++i) {
                sh->shards[i].slice = slices[i];
                if (slices[i].count == 0) continue;
                const uint64_t raw_b = static_cast<uint64_t>(slices[i].count) * rb;
                const uint64_t pad_b = wv::pad4(raw_b);
                sh->shards[i].buf = wv::VkBuf(*slots_[i]->ctx, pad_b);
                const uint8_t* src = base + static_cast<size_t>(slices[i].offset) * rb;
                for (uint64_t off = 0; off < raw_b; off += kChunkBytes) {
                    const uint64_t n = std::min<uint64_t>(kChunkBytes, raw_b - off);
                    sh->shards[i].buf.upload(src + off, n, off);
                }
                slots_[i]->used += pad_b;
                added[i] = pad_b;
            }
        } catch (const std::exception&) {
            for (size_t i = 0; i < slots_.size(); ++i) slots_[i]->used -= added[i];
            return -1;
        }
        mats_.push_back(std::move(sh));
        return static_cast<int>(mats_.size()) - 1;
    }

    // Upload W[N, K] column-sharded (row-parallel: O, down) proportionally across TP GPUs on exact
    // quantization block boundaries (block_elems: 256 for K-quants, 32 for Q4_0/Q4_1/Q8_0, 16/4 for F32).
    // Zero requantization: extracts each GPU's contiguous K-blocks verbatim row-by-row in bounded strips.
    int upload_col_sharded(uint32_t ggml_type, const void* raw, int64_t K, int64_t N) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_.empty() || !raw || K <= 0 || N <= 0 || K > (1LL << 30) || N > (1LL << 30)) return -1;
        bool is_f32 = false;
        wv::GgufFmt fmt = wv::GgufFmt::Q4_0;
        if (!vkb::vk_format_of(ggml_type, K, is_f32, fmt)) return -1;

        // Align F32 col-shards to 16 when K % 16 == 0 so 2D tiled prefill GEMM (kPrefillTileK=16) stays active.
        const uint32_t blk_elems = is_f32 ? ((K % 16 == 0) ? 16u : 4u) : wv::gguf_fmt_block_elems(fmt);
        const uint32_t blk_bytes = is_f32 ? (blk_elems * 4u) : wv::gguf_fmt_block_bytes(fmt);
        if (K % blk_elems != 0) return -1;

        const auto slices = wv::partition_units(static_cast<uint32_t>(K), plan_.tp_weights, blk_elems);
        const size_t full_rb = static_cast<size_t>(K / blk_elems) * blk_bytes;

        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slices[i].count == 0) continue;
            const size_t shard_rb = static_cast<size_t>(slices[i].count / blk_elems) * blk_bytes;
            const uint64_t pad_b = wv::pad4(static_cast<uint64_t>(N) * shard_rb);
            if (pad_b > slots_[i]->topo.info.max_storage_buffer_range) return -1;
            if (slots_[i]->used + pad_b + slots_[i]->reserve > slots_[i]->budget) return -1;
        }

        auto sh = std::make_unique<ShardedMat>();
        sh->kind = ShardKind::ColSharded;
        sh->f32 = is_f32;
        sh->fmt = fmt;
        sh->K = static_cast<uint32_t>(K);
        sh->N = static_cast<uint32_t>(N);
        sh->shards.resize(slots_.size());

        const auto* base = static_cast<const uint8_t*>(raw);
        std::vector<uint64_t> added(slots_.size(), 0);
        constexpr uint64_t kStripTargetBytes = 32ull << 20;
        try {
            for (size_t i = 0; i < slots_.size(); ++i) {
                sh->shards[i].slice = slices[i];
                if (slices[i].count == 0) continue;
                const size_t col_off_b = static_cast<size_t>(slices[i].offset / blk_elems) * blk_bytes;
                const size_t shard_rb = static_cast<size_t>(slices[i].count / blk_elems) * blk_bytes;
                const uint64_t raw_b = static_cast<uint64_t>(N) * shard_rb;
                const uint64_t pad_b = wv::pad4(raw_b);
                sh->shards[i].buf = wv::VkBuf(*slots_[i]->ctx, pad_b);
                // Pack & upload in bounded strips (aligned to 4 rows when shard_rb % 4 != 0 so byte offset % 4 == 0).
                const int64_t row_step = (shard_rb % 4 == 0) ? 1 : 4;
                int64_t strip_rows = std::max<int64_t>(row_step, static_cast<int64_t>(kStripTargetBytes / std::max<size_t>(1, shard_rb)));
                strip_rows = (strip_rows / row_step) * row_step;
                std::vector<uint8_t> strip(static_cast<size_t>(std::min<int64_t>(N, strip_rows)) * shard_rb);
                for (int64_t r0 = 0; r0 < N; r0 += strip_rows) {
                    const int64_t rc = std::min<int64_t>(strip_rows, N - r0);
                    const uint64_t chunk_b = static_cast<uint64_t>(rc) * shard_rb;
                    for (int64_t j = 0; j < rc; ++j) {
                        std::memcpy(strip.data() + static_cast<size_t>(j) * shard_rb,
                                    base + static_cast<size_t>(r0 + j) * full_rb + col_off_b, shard_rb);
                    }
                    sh->shards[i].buf.upload(strip.data(), chunk_b, static_cast<uint64_t>(r0) * shard_rb);
                }
                slots_[i]->used += pad_b;
                added[i] = pad_b;
            }
        } catch (const std::exception&) {
            for (size_t i = 0; i < slots_.size(); ++i) slots_[i]->used -= added[i];
            return -1;
        }
        mats_.push_back(std::move(sh));
        return static_cast<int>(mats_.size()) - 1;
    }

    // Execute a sharded projection across all TP GPUs in parallel:
    //   RowSharded: broadcasts x[T, K], gathers disjoint output rows y_i into y[T, N]
    //   ColSharded: scatters K-slices of x[T, K], performs Host-Pinned / ReBAR AllReduce sum into y[T, N]
    void matmul(int mat_id, const float* x, int T, float* y, const std::vector<float>* bias = nullptr) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        if (slots_.empty() || !x || !y || mat_id < 0 || static_cast<size_t>(mat_id) >= mats_.size() || T <= 0)
            throw std::invalid_argument("VkDevicePool::matmul: invalid arguments");

        const ShardedMat& m = *mats_[static_cast<size_t>(mat_id)];
        const uint32_t N = m.N, K = m.K;
        if (bias && !bias->empty() && bias->size() != N)
            throw std::invalid_argument("VkDevicePool::matmul: bias size mismatch");
        const size_t ng = slots_.size();

        // Cap chunk T against smallest max_wg_count[2] and max_storage_buffer_range across TP GPUs.
        uint64_t tmax_u = 128ull;
        for (const auto& s : slots_) {
            tmax_u = std::min<uint64_t>(tmax_u, s->topo.info.max_wg_count[2]);
            const uint64_t max_vec_b = std::max<uint64_t>(K, N) * 4ull;
            tmax_u = std::min<uint64_t>(tmax_u, s->topo.info.max_storage_buffer_range / std::max<uint64_t>(1, max_vec_b));
        }
        const int tmax = static_cast<int>(std::max<uint64_t>(1, tmax_u));

        // RAII guard ensures no submitted GPU batch is ever left in flight if any submit/wait throws.
        struct FlightGuard {
            std::vector<std::unique_ptr<GpuSlot>>& slots;
            ~FlightGuard() {
                for (auto& s : slots) {
                    if (s && s->batch && s->batch->in_flight()) {
                        try { s->batch->wait(); } catch (...) {}
                    }
                }
            }
        } guard{slots_};

        for (int t0 = 0; t0 < T; t0 += tmax) {
            const uint32_t tc = static_cast<uint32_t>(std::min(tmax, T - t0));

            // 1) Prepare inputs & record command buffers on all active GPUs
            for (size_t i = 0; i < ng; ++i) {
                const auto& sh = m.shards[i];
                if (sh.slice.count == 0) continue;
                GpuSlot& s = *slots_[i];
                const uint32_t loc_K = (m.kind == ShardKind::RowSharded) ? K : sh.slice.count;
                const uint32_t loc_N = (m.kind == ShardKind::RowSharded) ? sh.slice.count : N;
                const uint64_t xb = static_cast<uint64_t>(tc) * loc_K * 4ull;
                const uint64_t yb = static_cast<uint64_t>(tc) * loc_N * 4ull;
                // Dedicated 64 KiB ReBAR WC buffer for small CPU->GPU writes (remains active during decode
                // even after large prefill chunks > 64 KiB!). Output y_dev stays pure DEVICE_LOCAL + HOST_CACHED
                // y_stg DMA readback on discrete GPUs (never CPU-read uncached PCIe BAR memory).
                const bool use_rebar_x = (xb <= 65536ull && s.topo.has_rebar);
                if (use_rebar_x && s.x_rebar.size() < 65536ull) {
                    s.x_rebar = wv::VkBuf(*s.ctx, 65536ull, /*force_host_visible=*/false, /*prefer_rebar=*/true);
                }
                wv::VkBuf& x_buf = (use_rebar_x && s.x_rebar.host_mapped()) ? s.x_rebar : s.x_dev;
                if (&x_buf == &s.x_dev) ensure_slot_buf(s, s.x_dev, xb, /*host_vis=*/false, /*rebar=*/false);
                ensure_slot_buf(s, s.y_dev, yb, /*host_vis=*/false, /*rebar=*/false);
                if (!x_buf.host_mapped()) ensure_slot_buf(s, s.x_stg, xb, /*host_vis=*/true, false);
                if (!s.y_dev.host_mapped()) ensure_slot_buf(s, s.y_stg, yb, /*host_vis=*/true, false);

                float* x_dst = static_cast<float*>(x_buf.host_mapped() ? x_buf.mapped() : s.x_stg.mapped());
                if (m.kind == ShardKind::RowSharded) {
                    std::memcpy(x_dst, x + static_cast<size_t>(t0) * K, xb);
                } else {
                    for (uint32_t t = 0; t < tc; ++t) {
                        std::memcpy(x_dst + static_cast<size_t>(t) * loc_K,
                                    x + static_cast<size_t>(t0 + t) * K + sh.slice.offset,
                                    static_cast<size_t>(loc_K) * 4ull);
                    }
                }

                s.batch->begin();
                if (!x_buf.host_mapped()) s.batch->copy(s.x_stg, x_buf, xb);
                const wv::BufView xv(x_buf, 0, xb), yv(s.y_dev, 0, yb);
                if (m.f32) s.k->gemv_f32(*s.batch, sh.buf, xv, yv, loc_N, loc_K, false, tc);
                else s.k->gemv_gguf(*s.batch, m.fmt, sh.buf, xv, yv, loc_N, loc_K, false, tc);
                if (!s.y_dev.host_mapped()) s.batch->copy(s.y_dev, s.y_stg, yb);
                s.batch->end();
            }

            // 2) Submit ALL GPUs concurrently (non-blocking submit_async)
            for (size_t i = 0; i < ng; ++i) {
                if (m.shards[i].slice.count == 0) continue;
                slots_[i]->batch->submit_async();
            }

            // 3) Wait on all fences and gather (RowSharded) or AllReduce-sum (ColSharded)
            if (m.kind == ShardKind::RowSharded) {
                for (size_t i = 0; i < ng; ++i) {
                    const auto& sh = m.shards[i];
                    if (sh.slice.count == 0) continue;
                    GpuSlot& s = *slots_[i];
                    s.batch->wait();
                    const float* y_src = static_cast<const float*>(s.y_dev.host_mapped() ? s.y_dev.mapped() : s.y_stg.mapped());
                    for (uint32_t t = 0; t < tc; ++t) {
                        std::memcpy(y + static_cast<size_t>(t0 + t) * N + sh.slice.offset,
                                    y_src + static_cast<size_t>(t) * sh.slice.count,
                                    static_cast<size_t>(sh.slice.count) * 4ull);
                    }
                }
            } else {
                // ColSharded AllReduce: sum partial outputs from all active GPUs directly from HOST_CACHED/UMA memory
                bool first = true;
                for (size_t i = 0; i < ng; ++i) {
                    const auto& sh = m.shards[i];
                    if (sh.slice.count == 0) continue;
                    GpuSlot& s = *slots_[i];
                    s.batch->wait();
                    const float* y_src = static_cast<const float*>(s.y_dev.host_mapped() ? s.y_dev.mapped() : s.y_stg.mapped());
                    float* y_dst = y + static_cast<size_t>(t0) * N;
                    const size_t total = static_cast<size_t>(tc) * N;
                    if (first) {
                        std::memcpy(y_dst, y_src, total * 4ull);
                        first = false;
                    } else {
                        for (size_t j = 0; j < total; ++j) y_dst[j] += y_src[j];
                    }
                }
            }

            if (bias && !bias->empty()) {
                for (uint32_t t = 0; t < tc; ++t) {
                    float* yt = y + static_cast<size_t>(t0 + t) * N;
                    for (uint32_t r = 0; r < N; ++r) yt[r] += (*bias)[r];
                }
            }
        }
    }

    struct AllReduceBenchResult {
        double ring_reduce_bcast_us = 0.0;   // HOST_CACHED partial sum + ReBAR WC broadcast (CPU+PCIe WC ring)
        double full_gpu_barrier_us = 0.0;    // Full GPU D2H copy + vkWaitForFences + CPU sum + ReBAR WC broadcast
    };

    // AllReduce 10 KiB microbenchmark (SPEC-04 PC-1): reports both the pure Host-Pinned+ReBAR WC ring exchange
    // latency AND the full GPU submit+fence+D2H+reduce+broadcast barrier latency.
    AllReduceBenchResult bench_allreduce_10kib_us(int iters = 100) {
        namespace wv = warpgrid::vulkan;
        std::lock_guard<std::mutex> lk(mu_);
        AllReduceBenchResult res;
        if (slots_.empty()) return res;
        constexpr size_t kFloats = 2560;  // 10 KiB (2560 fp32 / 5120 fp16)
        constexpr VkDeviceSize kBytes = kFloats * 4ull;
        const size_t ng = slots_.size();

        std::vector<wv::VkBuf> dev_src, partial_host, bcast_dev;
        dev_src.reserve(ng);
        partial_host.reserve(ng);
        bcast_dev.reserve(ng);
        for (size_t i = 0; i < ng; ++i) {
            dev_src.emplace_back(*slots_[i]->ctx, kBytes, /*force_host_visible=*/false, /*prefer_rebar=*/false);
            partial_host.emplace_back(*slots_[i]->ctx, kBytes, /*force_host_visible=*/true, /*prefer_rebar=*/false);
            const bool hv = !slots_[i]->topo.has_rebar && !slots_[i]->topo.info.unified_memory;
            bcast_dev.emplace_back(*slots_[i]->ctx, kBytes, hv, /*prefer_rebar=*/true);
            if (!bcast_dev.back().host_mapped()) {
                bcast_dev.back() = wv::VkBuf(*slots_[i]->ctx, kBytes, /*force_host_visible=*/true, /*prefer_rebar=*/false);
            }
            std::vector<float> init_v(kFloats, static_cast<float>(i + 1) * 0.25f);
            dev_src.back().upload(init_v);
            std::memcpy(partial_host.back().mapped(), init_v.data(), kBytes);
        }

        std::vector<float> reduced(kFloats, 0.0f);
        auto run_ring = [&] {
            const float* p0 = static_cast<const float*>(partial_host[0].mapped());
            std::memcpy(reduced.data(), p0, kBytes);
            for (size_t i = 1; i < ng; ++i) {
                const float* pi = static_cast<const float*>(partial_host[i].mapped());
                for (size_t j = 0; j < kFloats; ++j) reduced[j] += pi[j];
            }
            for (size_t i = 0; i < ng; ++i) {
                std::memcpy(bcast_dev[i].mapped(), reduced.data(), kBytes);
            }
        };
        for (int w = 0; w < 20; ++w) run_ring();
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) run_ring();
        auto t1 = std::chrono::steady_clock::now();
        res.ring_reduce_bcast_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);

        // Full GPU barrier: pre-record D2H 10 KiB copy on each GPU, submit_async all, wait all fences, reduce+bcast.
        for (size_t i = 0; i < ng; ++i) {
            slots_[i]->batch->begin();
            slots_[i]->batch->copy(dev_src[i], partial_host[i], kBytes);
            slots_[i]->batch->end();
        }
        const int gpu_iters = std::min(iters, 30);
        auto run_full = [&] {
            for (size_t i = 0; i < ng; ++i) slots_[i]->batch->submit_async();
            for (size_t i = 0; i < ng; ++i) slots_[i]->batch->wait();
            run_ring();
        };
        for (int w = 0; w < 5; ++w) run_full();
        auto g0 = std::chrono::steady_clock::now();
        for (int it = 0; it < gpu_iters; ++it) run_full();
        auto g1 = std::chrono::steady_clock::now();
        res.full_gpu_barrier_us = std::chrono::duration<double, std::micro>(g1 - g0).count() / static_cast<double>(gpu_iters);
        return res;
    }

private:
    struct GpuSlot {
        warpgrid::vulkan::GpuTopologyEntry topo;
        double weight = 1.0;
        std::unique_ptr<warpgrid::vulkan::VkContext> ctx;
        std::unique_ptr<warpgrid::vulkan::VkKernels> k;
        std::unique_ptr<warpgrid::vulkan::VkBatch> batch;
        uint64_t budget = 0, reserve = 0, used = 0;
        warpgrid::vulkan::VkBuf x_rebar, x_dev, x_stg, y_dev, y_stg;
    };
    struct Shard {
        warpgrid::vulkan::ShardSlice slice;
        warpgrid::vulkan::VkBuf buf;
    };
    struct ShardedMat {
        ShardKind kind = ShardKind::RowSharded;
        bool f32 = false;
        warpgrid::vulkan::GgufFmt fmt = warpgrid::vulkan::GgufFmt::Q4_0;
        uint32_t K = 0, N = 0;
        std::vector<Shard> shards;
    };

    static void ensure_slot_buf(GpuSlot& s, warpgrid::vulkan::VkBuf& b, uint64_t bytes, bool host_vis, bool rebar) {
        if (b.size() >= bytes) return;
        uint64_t cap = std::max<uint64_t>(4096ull, b.size());
        while (cap < bytes) cap *= 2ull;
        b = warpgrid::vulkan::VkBuf(*s.ctx, cap, host_vis, rebar);
    }

    mutable std::mutex mu_;
    std::unique_ptr<warpgrid::vulkan::Instance> inst_;
    std::vector<warpgrid::vulkan::GpuTopologyEntry> probed_;
    warpgrid::vulkan::TpPlan plan_;
    std::vector<std::unique_ptr<GpuSlot>> slots_;
    std::vector<std::unique_ptr<ShardedMat>> mats_;
    bool all_rebar_ = false;
    bool all_dma_buf_ = false;
};

}  // namespace ink
