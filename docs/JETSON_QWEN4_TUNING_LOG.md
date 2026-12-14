# Jetson Orin Nano — Qwen4-35B-A3B-NVFP4 Tuning Log

- **Hardware:** NVIDIA Jetson Orin Nano 8 GB (7.31 GiB unified RAM/VRAM, `sm_87`, 6-core ARMv8.2-A `+dotprod`)
- **Storage:** WD Blue SN5100 1 TB NVMe (`nvme0n1p1`, `hmb=off`, kernel params `nvme_core.default_ps_max_latency_us=0 nvme_core.io_timeout=2`)
- **Model:** `Qwen4-35B-A3B-NVFP4` (43.7 GiB safetensors, 40 layers, 256 experts top-8, `--max-seq-len 8192`)
- **Branch:** `feat/jetson-integrated-memory` (synced with `origin/main` `b5969cc` / `v0.8.1+`)
- **Eval harness:** [`scripts/jetson_qwen4_eval.py`](../scripts/jetson_qwen4_eval.py) — 6 deterministic (`temperature=0.0`) quality + speed gates (`math`, `code`, `utf8`, `tool`, `needle_2k`, `determinism`).

---

## Summary Table (Full 6-Gate Eval)

| Round | Commit | Description | Quality | Wall (s) | NVMe (GiB) | Peak RSS (MiB) | `math` dec | `code` dec | `utf8` dec | `needle_2k` prefill / dec / wall | Decision |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure v0.8.0** | `d28f1b3` | Upstream `v0.8.0` (3-tier hybrid, BF16 dense) | **OOM** | 10s (fail) | 4.08 | OOM | — | — | — | — | Baseline reference |
| **Baseline** | `a6c35ac` | Reconciled `feat/jetson-integrated-memory` on `v0.8.0` + `prequant` NVFP4 fix (`O_DIRECT=yes`, `max_chunk=32`, `io_threads=8`) | 5/6* | 692.5 | 294.88 | 6603 | 1.06 | 1.10 | 1.13 | 5.7 / 1.20 tok/s / 270.9s | Baseline |
| **Opt 1** | `062d40b` | Persistent `Qwen4StreamIoPool`, pre-resolved expert slices + preloaded 120 KiB global scales, `O_DIRECT=no` default on UMA | 5/6* | 599.4 | 286.24 | 6587 | 1.23 | 1.18 | 1.62 | 7.7 / 0.97 tok/s / 224.3s | **KEPT** (-93.1s, +8.4% decode) |
| **Opt 2** | `1869fe1` | Pure scan-resistant LFU eviction in `Qwen4ExpertSlotPool` | 6/6 | 609.0 | 286.19 | 6575 | 1.31 | 1.04 | 0.98 | 6.7 / **0.63** tok/s / 254.8s | **REVERTED** (`4963792` — LFU staleness hurt `needle_2k`) |
| **Round 1b** | `b05d7d6` | Synced `main` (`b5969cc`), removed duplicate `max_chunk=32` clamp → **`max_chunk=512`**, freed 64 MiB `d_nvfp4_dequant_scratch`, LBA-sorted expert I/O | 5/6† | **427.8** | **118.12** | 6592 | **1.33** | 0.90 | 1.23 | **41.6** / 0.96 tok/s / **87.2s** | **KEPT** (-264.7s vs baseline, **-60% NVMe**, **5.4x prefill**) |
| **Round 2** | `fa00bb2` | Default `io_threads=16`, 2-queue scan-resistant LRU eviction with aging (`is_prefill` flag), `tool` turn 2 `reasoning_effort=low` | 5/6* | 444.3 | **109.35** | 6634 | **1.36** | 1.03 | 0.88 | 38.9 / 0.71 tok/s / 108.7s | **KEPT** (**-8.8 GiB NVMe** vs R1b, `tool` PASS, faster prefill across gates; NVFP4 decode at NVMe physics ceiling) |
| **Round 3 (Q3)** | `d95b980` | `Q3_G32_SYM_FP8` streaming support in `Qwen4ExpertStream` (`3333` slots = 83.3/layer, 5.63s load) + `Qwen4-35B-A3B-Q3` | **6/6** | **389.0** | **67.67** | **6415** | **1.47** | **1.60** | 0.83 | 11.0 / **1.26** tok/s / 160.5s | **KEPT** (**6/6 PASS**, **-77% NVMe** vs baseline, **1.54 med / 2.03 peak tok/s** decode; next bottleneck: ungrouped Q3 prefill) |
| **Round 4 (Q3)** | `4baf811` | Grouped `BM=8` `launch_qwen4_moe_q3_prefill` kernels + clean `tool_calls` decode metric | **6/6** | 344.8 | 68.56 | 6450 | **1.67** | **1.95** | 1.11 | 16.8 / 1.20 tok/s / 127.8s | **KEPT** (**2.01x total wall speedup vs baseline**, **-44.2s vs R3**, **1.41 mean / 1.95 code tok/s**) |
| **Round 5 (Q3)** | `d1c4241` | **BF16 WMMA Tensor Core** `qwen4_moe_q3_{gate_up,down}_wmma_kernel` prefill | **6/6** | **272.7** | **68.21** | 6508 | 1.33 | 1.85 | **1.15** | **62.7** / **1.29** tok/s / **62.4s** | **KEPT (PR #92 base)** (**2.54x total wall**, **11.0x prefill**, **-77% NVMe**, **6/6 PASS**) |
| **Round 6a (Q3)** | `ba8f6ab` | **Cache-aware expert skipping** (`skip_miss_w=0.12`, `min_k=5`, renormalized decode weights) | **6/6** | **194.5** | **53.66** | 6411 | **2.71** | **3.81** | **2.55** | **80.4** / **1.65** tok/s / **47.0s** | **KEPT** (**2.01x decode vs R5**, **-78.2s wall**, **-14.6 GiB NVMe**) |
| **Round 6b (Q3)** | `ba8f6ab` | **Cache-aware expert skipping** (`skip_miss_w=0.14`, `min_k=4`, renormalized decode weights) | **6/6** | **158.7** | **49.36** | **6350** | **4.45** | **3.41** | **2.72** | **78.7** / **2.01** tok/s / **41.8s** | **KEPT** (**2.23x decode vs R5 [2.85 mean]**, **4.36x wall vs baseline**, **-83.3% NVMe**) |
| **Round 7 (Q3)** | `ba8f6ab` | Confidence-gated lookahead prefetch (`min_w=0.14..0.25`, `max_k=1..3`) | sweep | — | 3.80–3.83 GiB (48t) | — | — | — | — | — | **REVERTED** (80–100% accuracy, but 2.9–3.4x slower I/O: tiny 1–2 expert prefetches stall CPU/NVMe vs batched `acquire`) |
| **Round 9 (Q3)** | `29f4854` | **Single-DMA `preadv`** contiguous 1.22 MiB expert read (1 syscall vs 6, zero repack) + R6b default | **6/6** | **136.1** | 78.20* | 6454 | **3.94** | **4.30** | **4.89** | 66.2 / **3.48** tok/s / **31.0s** | **KEPT** (**3.95 tok/s mean decode [3.09x vs R5]**, **5.09x wall vs baseline**, **6/6 PASS**) |
| **Round 10 (Q3)** | `29f4854` | **`io_uring` (`IORING_OP_READV`)** zero-dep Linux ring submitting full miss batch in 1 syscall | **6/6** | **126.5** | 80.22* | **6327** | **5.10** | **5.33** | **4.91** | 53.7 / **4.83** tok/s / 35.0s | **KEPT** (**4.69 mean / 4.93 med tok/s [3.66x vs R5]**, **5.47x wall vs baseline**, **6/6 PASS**) |
| **Round 8 (Q3)** | `29f4854` | Prompt-Lookup N-gram speculative decoding (`WARPGRID_Q4_PLD_K=4`) on top of R10 | 6/6 | 151.6 | 88.60* | 6466 | 3.44 | 3.74 | 4.43 | 52.4 / 4.30 tok/s / 34.2s | **REVERTED** (0.82x decode vs R10: 450 MiB SSM verify snaps shrunk expert pool by ~370 slots + rejected drafts loaded extra experts) |
| **Round 11a (Q2)** | `80200e0` | `Q2_G32_SYM_FP8` (2.25 bpw, 4,769 slots = 46.6% resident) + `skip_miss_w=0.14` + R9 + R10 | 3/6 | 95.3 | 19.55 | 6412 | 6.40 | FAIL | 6.38 | 83.0 / FAIL / 26.0s | **REVERTED** (`6.33 tok/s` mean decode, but failed `code`, `tool`, `needle_2k`) |
| **Round 11b (Q2)** | `80200e0` | `Q2_G32_SYM_FP8` full top-8 (`skip_miss_w=0.0`, no skipping) + R9 + R10 | 3/6 | 111.8 | 25.69 | 6359 | FAIL | FAIL | 5.41 | 97.2 / 5.16 tok/s / 25.1s | **REVERTED** (`4.95 tok/s`, but 2.25 bpw degraded `math`, `code`, `tool`; Q3 + R6b + R9 + R10 remains champion) |
| **Round 12a (Mix)** | `v3` | **Dual-pool mixed `Q3+Q2_G32` (`0-3,36-39`: 8 Q3 + 32 Q2, 3,847–4,455 slots)** + R6b + R9 + R10 | **6/6** | **100.6** | **32.41** | 6439 | **6.12** | **6.24** | **6.07** | **87.2** / **5.76** tok/s / **24.5s** | **KEPT (NEW CHAMPION)** (**6.03 mean / 6.05 med tok/s [+28.6% vs R10, 4.71x vs R5]**, **6.88x wall vs baseline**, **-59.6% NVMe vs R10**, **6/6 PASS**) |
| **Round 12b (Mix)** | `v3` | Dual-pool mixed `Q3+Q2_G32` (`0-1,38-39`: 4 Q3 + 36 Q2) + R6b + R9 + R10 | 3/6 | 105.7 | 28.65 | 6243 | FAIL | FAIL | 6.16 | 83.9 / FAIL / 26.1s | **REJECTED** (`6.20 tok/s`, but dropping L2–L3 broke `math`, `code`, `needle_2k`) |
| **Round 12c (Mix)** | `v3` | Dual-pool mixed `Q3+Q2_G32` (`0-3,38-39`: 6 Q3 + 34 Q2) + R6b + R9 + R10 | 4/6 | 86.5 | 27.27 | 6301 | 6.23 | FAIL | 6.08 | 86.0 / 5.80 tok/s / 24.7s | **REJECTED** (`6.11 tok/s`; keeping L0–L3 fixed `math`+`needle_2k`, but dropping L36–L37 broke `code`+`tool`) |
| **Round 12d (Mix)** | `v3` | Dual-pool mixed `Q3+Q2_G32` (`0-5,34-39`: 12 Q3 + 28 Q2) + R6b + R9 + R10 | **6/6** | **112.2** | 39.30 | **6222** | 6.05 | 6.14 | 5.83 | 80.8 / 5.64 tok/s / 25.7s | **VALIDATED ALT** (`5.57 mean / 5.74 med tok/s`, **6/6 PASS**, extra Q3 margin if needed) |

\* *In Baseline and Opt 1, `determinism` produced two semantically identical correct answers (`red, green, and blue`) differing only in markdown bold formatting.*  
† *In Round 1b, `determinism` passed bit-identically; `tool` turn 2 emitted a second valid `bash` tool call instead of prose under `reasoning_effort="off"`.*

---

## Diagnostic Sweeps (Single-Prompt `--bench-tokens 48 --profile`)

### NVMe Queue Depth (`WARPGRID_Q4_STREAM_THREADS`) & Pre-Gating Prefetch (`b05d7d6`)

| Config | Pool Slots | Hit Rate | Prefill (43 tok) | Decode (47 tok) | Stream I/O (s) | NVMe Read (GiB) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `io_threads=4`, `prefetch=off` | 2444 | 56.4% | 1.3 tok/s (34.0s) | 0.93 tok/s | 75.87 | 13.33 | Under-utilizes NVMe |
| `io_threads=8`, `prefetch=off` | 2487 | 57.0% | 9.6 tok/s (4.46s) | 1.01 tok/s | 42.09 | 13.14 | Default before Round 2 |
| **`io_threads=16`, `prefetch=off`** | 2480 | 57.3% | **9.6 tok/s** (avg 2 runs) | **1.23 tok/s** (1.32, 1.14) | **34.25** (avg) | **13.05** | **Sweet spot**: consistently faster than 8/24, no prefill contention |
| `io_threads=24`, `prefetch=off` | 2484 | 57.1% | 8.6 tok/s (5.01s) | 0.84 tok/s | 52.39 | 13.13 | Oversubscribed / NVMe contention |
| `io_threads=32`, `prefetch=off` | 2479 | 57.6% | 7.2 tok/s (10.1, 4.3) | 1.50 tok/s (1.86, 1.14) | 31.59 (avg) | 12.96 | High variance; hurts prefill on run 2 |
| `io_threads=8`, `prefetch=1` | 2489 | 68.4% | 9.7 tok/s (4.44s) | 0.72 tok/s | 62.36 (27.8+34.5) | 15.89 | **Rejected**: 42.3% pred accuracy (1604/3791) wastes NVMe BW |

---

## Round Details & Engineering Notes

### Baseline (`a6c35ac`)
- Reconciled `feat/jetson-integrated-memory` with upstream `v0.8.0` (`d28f1b3`).
- Fixed NVFP4 scale boost mismatch in `linear_proj()` / `linear_proj_on_stream()`: on-the-fly quantized dense weights (`launch_quantize_bf16_to_nvfp4`) carry `kNvfp4ScaleBoost` even when `B_bf16 == nullptr`, so added `Qwen4Nvfp4Weight::prequant` flag to distinguish pre-quantized checkpoints from on-the-fly quantized weights.
- Fixed dense compute latency (~1.7x faster across `LinProj`, `FullProj`, `Shared`, `LMHead`).

### Opt 1 (`062d40b`)
- Set `stream_direct_io = false` default on integrated GPUs (buffered I/O beat `O_DIRECT` by +30% decode and 2.3x prefill on WD Blue SN5100).
- Pre-resolved all `40 * 256 * 6` expert `SafetensorsFile::ResolvedSlice` entries and preloaded all `40 * 256 * 3` global scales (120 KiB) once at load time.
- Added persistent `Qwen4StreamIoPool` to eliminate per-layer `std::thread` creation/joining.

### Opt 2 (`1869fe1` → reverted in `4963792`)
- Tested pure LFU eviction with aging in `Qwen4ExpertSlotPool`.
- Proved via eval that high-frequency experts from earlier prompts (`math`/`code`/`tool`) caused cache staleness on domain switch (`needle_2k` decode dropped `0.97 -> 0.63 tok/s`). Reverted immediately per no-regression policy.

### Round 1b (`2b91b81` + `b05d7d6`)
- Synced `main` to `origin/main` (`b5969cc`, `v0.8.1+`).
- Released `d_nvfp4_dequant_scratch` (64 MiB) after `lm_head` chunk-quantization when `!dense_nvfp4_prequant`.
- Removed duplicate `max_chunk = std::min(max_chunk, 32)` clamp so `max_batch_tokens = 512` activated cleanly.
- Sorted `FastJob`s in `read_experts()` by `(shard_idx, file_offset)`.
### Round 2 (`fa00bb2`)
- Raised default `io_threads` from `8` → `16` based on NVMe queue-depth sweep.
- Implemented 2-queue scan-resistant LRU eviction with `age_rehits_after_load` (prefill hits/misses stay in cold queue; decode hits promote to LRU protected queue without LFU staleness).
- Reduced total NVMe reads further (`118.12 → 109.35 GiB`, `-7.4%`) and improved prefill on `math`/`code`/`tool`/`determinism`, with `tool` passing cleanly. NVFP4 decode plateaued at the NVMe bandwidth ceiling (`~1.0–1.36 tok/s`).

### Round 3 (`1526a6f` + `d95b980`)
- Added native `Q3_G32_SYM_FP8` support to `Qwen4ExpertStream` (`xstream`) on integrated/UMA GPUs (auto-detects `checkpoint_moe_q3`, uses `.weight_q3*` tensors and `launch_qwen4_moe_q3_resident`).
- Fixed `stream_experts` BF16 weight release to preserve `lin_in_proj_a`/`b` (releasing `lin_in_proj_ab` instead) when pre-quantized dense checkpoints have no stacked `qkvz`.
- Quantized `Qwen4-35B-A3B-NVFP4` → `Qwen4-35B-A3B-Q3` (`dense=2.200 GiB + moe=12.188 GiB = 14.388 GiB`, `cos=0.985–0.987`).
### Round 4 (`4baf811`)
- Added `launch_qwen4_moe_q3_prefill` (`qwen4_moe_q3_prefill_gate_up_kernel<8>` + `qwen4_moe_q3_prefill_down_kernel<8>`) reusing the deterministic `count_experts`/`prefix_sum`/`scatter_route`/`gather_x`/`scatter_add` pipeline.
- Result: **6/6 PASS**, total eval wall dropped **389.0s → 344.8s (-44.2s, 2.01x faster than baseline 692.5s)**, `needle_2k` prefill jumped `11.0 → 16.8 tok/s` (`-32.7s`), `math` decode hit **1.67 tok/s** and `code` decode hit **1.95 tok/s** (mean **1.41 tok/s** across all 6 gates, **68.56 GiB** NVMe).

### Round 5 (`d1c4241`) — Final Plateau
- Profiling 512-token Q3 prefill showed 25.55s GPU compute vs 5.60s NVMe I/O (82% scalar CUDA core compute).
- Implemented BF16 Tensor Core `wmma::mma_sync` Q3 prefill kernels (`qwen4_moe_q3_gate_up_wmma_kernel` + `qwen4_moe_q3_down_wmma_kernel` with `q4_dequant_16_q3_to_bf16_vec` in shared memory).
- Result: **6/6 PASS**, `needle_2k` prefill surged **16.8 → 62.7 tok/s (3.7x vs R4, 11.0x vs baseline)**, `needle_2k` wall dropped **127.8s → 62.4s**, total eval wall dropped **344.8s → 272.7s (-72.1s, 2.54x faster than baseline 692.5s)**, **68.21 GiB** NVMe (**4.32x less I/O**).
- Stopping point: both prefill (~1.13 GB/s NVMe + Tensor Cores) and decode (1.28–1.95 tok/s, 83.3/256 experts resident in 4 GiB) are now bounded by the Jetson Orin Nano's physical NVMe bandwidth and 8 GB unified memory without sacrificing output quality.

---

## v2 Optimization Campaign (`feat/jetson-qwen4-v2-optimizations`, Rounds 6–11)

Tested all 6 follow-up optimization proposals systematically on top of PR #92 (`3107aea`):

- **Round 6 — Cache-Aware Expert Skipping (`skip_miss_w=0.14`, `min_k=4`) — KEPT:** Drops non-resident experts below 14% normalized router weight during decode while keeping all resident experts and at least 4 experts/token, renormalizing kept weights. Doubled decode speed (`1.28 -> 2.85 tok/s`, `2.23x vs R5`), cut wall `272.7 -> 158.7 s`, cut NVMe `68.21 -> 49.36 GiB`, **6/6 PASS**.
- **Round 7 — Confidence-Gated Lookahead Prefetch (`min_w=0.14..0.25`, `max_k=1..3`) — REVERTED:** Confidence gating raised pre-gating accuracy from `42.3%` to `80–100%`, but total I/O time regressed `2.9–3.4x` (`1.70 s -> 4.98–5.83 s` over 48 tokens) because 1–2 expert prefetches stall the CPU/NVMe queue vs batched `acquire()`.
- **Round 9 — Single-DMA Contiguous Expert Read (`preadv`) — KEPT:** Detected all 6 tensors of each Q3 expert are already contiguous in `.safetensors` (1,277,964 B span, zero offline repacking). Replaced 6 `pread` syscalls per miss with 1 vectored `preadv` syscall. Jumped mean decode `2.85 -> 3.95 tok/s` (`3.09x vs R5`), wall `158.7 -> 136.1 s`, **6/6 PASS**.
- **Round 10 — Zero-Dependency Linux `io_uring` (`IORING_OP_READV`) — KEPT (NEW CHAMPION):** Direct `<linux/io_uring.h>` ring submits the entire expert miss batch in 1 `io_uring_enter` syscall, eliminating 16-thread pool wakeups/futex contention. Hit **`4.69 tok/s` mean decode (`4.93` median, `5.33` code, `5.10` math)** — **3.66x vs PR #92 Round 5**, **`126.5 s` total wall (5.47x vs original baseline)**, **`6327 MiB` peak RSS**, **6/6 PASS**.
- **Round 8 — Prompt-Lookup N-gram Speculative Decoding (`WARPGRID_Q4_PLD_K=4`) — REVERTED:** Exact SSM+PLE rollback passed **6/6**, but regressed decode `4.69 -> 3.83 tok/s` (`126.5 -> 151.6 s`) because 30-layer SSM verify snapshots consumed ~450 MiB (~370 fewer expert slots) and rejected drafts loaded extra experts. (Requires a dedicated lightweight neural draft model such as DFlash2 with >2.5 accepted tokens/step to pay for the snapshot RAM.)
- **Round 11 — `Q2_G32_SYM_FP8` (2.25 bpw, 4,769 slots = 46.6% resident) — REVERTED:** Reached `6.33 tok/s` (`95.3 s`, `19.55 GiB` NVMe) with skipping and `4.95 tok/s` (`111.8 s`) with full top-8 (`skip_miss_w=0.0`), but failed **3/6 quality gates** in both configs (`code` syntax corruption, `tool` missed call, `math` wrong answer in full top-8). Reverted Q2 kernels; `Q3_G32_SYM_FP8` + R6b + R9 + R10 remains the quality-preserving champion (**6/6 PASS, `4.69 tok/s` mean / `5.33` code, `126.5 s` wall**).

---

## v3 Optimization Campaign (`feat/jetson-qwen4-v3-optimizations`, Round 12+)

- **Round 12 — Dual-Pool Per-Layer Mixed `Q3+Q2_G32` Streaming (`0-3,36-39`: 8 Q3 + 32 Q2) — KEPT (NEW CHAMPION):**
  - Added per-layer format detection (`NVFP4` / `Q3_G32` / `Q2_G32`) and a dual-pool memory planner (`qwen4_plan_mixed_expert_stream`) that partitions available host-mapped UMA memory into separate Q3 (`1.22 MiB/slot`) and Q2 (`0.84 MiB/slot`) pools with equal slots-per-layer coverage (`~96.2 slots/layer` vs `83.3` pure Q3, `single_dma=yes(10240/10240)`, `io_uring=yes`), eliminating the 30.8% RAM waste a single-stride pool would incur while reusing the pure Q3 and Q2 CUDA/WMMA kernels per layer with zero branching overhead.
  - Added `scripts/qwen4/make_mixed_q3q2_dir.py` to assemble zero-copy symlinked mixed checkpoints from existing Q3 and Q2 directories in <1 second.
  - **Empirical sensitivity sweep (Pareto frontier):**
    - `0-1,38-39` (4 Q3 + 36 Q2): `6.20 tok/s`, **3/6 FAIL** (`math`, `code`, `needle_2k` failed — first full-attention layer L3 needs Q3).
    - `0-3,38-39` (6 Q3 + 34 Q2): `6.11 tok/s`, **4/6 FAIL** (keeping L0–L3 fixed `math` and `needle_2k`, but dropping L36–L37 broke `code` and `tool`).
    - **`0-3,36-39` (8 Q3 + 32 Q2 — NEW CHAMPION):** **`6.03 tok/s` mean decode (`6.05` median, `6.24` code, `6.12` math, `6.07` utf8)**, **`87.2 tok/s` `needle_2k` prefill**, **`100.6 s` total 6-gate wall (6.88x vs original baseline, +28.6% decode vs R10)**, **`32.41 GiB` NVMe (-59.6% vs R10)**, `6439 MiB` peak RSS, **6/6 PASS** (9/9 code unit tests, exact bash tool call, 2/2 needles, bit-identical determinism).
    - `0-5,34-39` (12 Q3 + 28 Q2): `5.57 tok/s` mean (`5.74` median), `112.2 s` wall, `39.30 GiB` NVMe, `6222 MiB` peak RSS, **6/6 PASS** (validated higher-margin fallback).




