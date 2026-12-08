# Community Benchmarks — Consumer GPUs, Integrated GPUs & CPUs

This page collects `warpgrid` results from **small boxes**: 6 GB laptop GPUs, integrated GPUs, and plain x86 CPUs.
Each number here comes from a benchmark run on the reference host, with the exact GitLab MR / `main` commit cited next
to it. If a model or backend was not run on the reference host, the table says so and gives the reason; the row is not
left out.

- **Reference host (all numbers on this page):** Intel Core i5-13450HX (AVX2/FMA/AVX-VNNI, 16 threads) · 37 GiB RAM ·
  NVIDIA GeForce RTX 4050 Laptop GPU (`sm_89`, 6 GiB, driver `580.178.04`) · Intel Raptor Lake-S integrated graphics
  (`Intel(R) Graphics (RPL-S)`, Mesa `26.0.8` ANV) · Linux.
- **Code:** WarpGrid `v0.7.0+` (`main` including GitLab MRs `!1` [`4cc0792`] Striped SSD Cache, `!2` [`f3c463d`] CUDA SealKV INT4, `!3` [`e8b6336`] Pure C++20 Vulkan, `!4` [`a54a754`] Hybrid INT16/Tiering/Snapshots, `!5` [`80ce683`] Zero-NVIDIA `NO_CUDA=1` GGUF AVX-VNNI/AVX-512/NEON + Prefix Cache, `!7` [`4002a0c`] Dashboard Telemetry; plus Draft `!6` ROCm Consumer RDNA).
- **Peak VRAM / RSS:** **not captured** for most 2026-12-04 runs (except where explicitly noted, e.g. 96.8K NIAH). The
  tables report what the engine logged (KV cache size, VRAM expert pool, KV bytes per token). New submissions must
  include peak VRAM/RAM (see [Verification checklist](#verification-checklist)).

---

## 1. Hardware & Model Compatibility Matrix

Status values:

- **VERIFIED** — run end to end on the reference host (2026-12-04 benchmark suite).
- **KERNEL-ONLY** — the backend has kernels and a synthetic block benchmark, but no end-to-end model path.
- **NOT SUPPORTED** — the code refuses or does not implement this combination yet (reason given).
- **NOT TESTED ON THIS HOST** — the code path exists in `main` (or Draft MR), but the hardware or checkpoint is not on the reference host.

All "131K" rows use `--max-seq-len 131072`: the KV cache is sized for 131,072 tokens, but the bench prompt is short
(21–36 tokens). The filled long-context runs are the 48,415-token and 96,833-token NIAH runs in [Measured results](#measured-results-mini-boxes-up-to-32-gb).

| Model family | Backend | Status | Verified result / reason | Source / MR |
|---|---|---|---|---|
| **Inkling-2-Mini** (`Q3_G64` MoE + DFlash 2 FP8 W8A16) | NVIDIA CUDA, RTX 4050 6 GB | **VERIFIED** | `Q3` + SealKV-INT4 KV + DFlash 2: **25.71 tok/s** decode at 131K (`k=4`, **7.16×** vs FP8 baseline, `1.04 s` warm load, `num_snapshots=2 +0 VRAM`), **32.87 tok/s** at 16K (`k=5`); NIAH 48,415 tokens **3/3 needles** and 96,833 tokens **3/3 needles** (peak VRAM `5,333 / 6,141 MiB`); `NVFP4` (20 GB) verified at 131K (**3.60 tok/s** no-spec, exact `323`). | `!1` (`4cc0792`), `!2` (`f3c463d`), `!4` (`a54a754`) |
| Inkling-2-Mini | NVIDIA Vulkan, RTX 4050 | **NOT SUPPORTED** | The Vulkan backend (`!3`) ships 9 kernels (`rmsnorm`, `silu_mul`, `rope`, `gemv_f32`, `gemv_q4_0`, `gemv_q4_0_gguf`, `gemv_q4_1_gguf`, `softmax`, `attn_decode`) and no MoE, `Q3_G64`, NVFP4 or SealKV kernels. `src/main.cpp` has no Vulkan model path. | `src/vulkan/`, `tests/test_vulkan_kernels.cpp` (`!3` / `e8b6336`) |
| Inkling-2-Mini | Intel RPL-S UHD, Mesa ANV Vulkan | **NOT SUPPORTED** | Same as NVIDIA Vulkan: 9 kernels only, no model path. | `src/vulkan/` (`!3` / `e8b6336`) |
| Inkling-2-Mini | x86_64 AVX2 CPU | **NOT SUPPORTED** standalone | The generic CPU engine does not run Inkling. AVX2 runs only as a tier of the CUDA `--hybrid` path: **10,326 of 33,276** expert calls ran on CPU in the 131K DFlash 2 run. | `src/cpu_moe.hpp` (`!4` / `a54a754`) |
| Inkling-2-Mini | AMD ROCm RDNA2/3/3.5/4 | **NOT TESTED ON THIS HOST** | No AMD GPU on the reference host. Consumer RDNA2/3/3.5/4 (`gfx1030,gfx1100,gfx1150,gfx1151,gfx1152,gfx1201`) support is tracked in Draft MR `!6`. In ROCm builds, `--kv-int4` falls back to FP8 KV, and `--low-mem` / `--hybrid` are not wired (`src/main.cpp`), so the 6 GB tiering recipe on this page does not apply. Datacenter MI350X results are in the README. | `Makefile`, `src/main.cpp`, Draft `!6` |
| Inkling-2-Mini | Apple Metal | **NOT TESTED ON THIS HOST** | Linux/NVIDIA host. M5 Max and 16 GB M4 Mac mini results are in the README. | `README.md` |
| **DeepSeek-R1-Distill-Qwen-1.5B** (`Q4_0` GGUF) | NVIDIA CUDA, RTX 4050 | **NOT SUPPORTED** | GGUF dense families route to the generic **CPU** engine (`GenericTransformerModel`) in every build. | `src/main.cpp` (`run_generic_model`) |
| DeepSeek-R1-Distill-Qwen-1.5B | NVIDIA Vulkan, RTX 4050 | **KERNEL-ONLY** | `gemv_q4_0` / `gemv_q4_0_gguf` / `gemv_q4_1_gguf` and a llama-1b-shaped Q4_0 block run on Vulkan (see [2.1](#21-vulkan-compute-kernels-intel-anv--rtx-4050)); there is no end-to-end GGUF model runner on Vulkan in `main` yet. | `tests/test_vulkan_kernels.cpp` (`!3` / `e8b6336`) |
| DeepSeek-R1-Distill-Qwen-1.5B | Intel RPL-S UHD, Mesa ANV Vulkan | **KERNEL-ONLY** | Same as above. | `tests/test_vulkan_kernels.cpp` (`!3` / `e8b6336`) |
| DeepSeek-R1-Distill-Qwen-1.5B | x86_64 AVX2/AVX-VNNI CPU | **VERIFIED** | 131K capacity (`AVX-VNNI` INT8 GEMM + `K=Q8_0/V=Q4_1` + Sink-16 F16): **33.03 tok/s** decode (**3.28×** vs pre-VNNI `10.06`), **23.1 tok/s** prefill, 11.8 KB/token (1.59 GB @131K), exact **`\boxed{323}`**. | `!5` (`80ce683`) |
| DeepSeek-R1-Distill-Qwen-1.5B | AMD ROCm RDNA2/3/3.5/4 | **NOT TESTED ON THIS HOST** | No AMD GPU. In a ROCm build this model still runs on the host CPU (generic engine), not on the GPU. | `src/main.cpp` |
| DeepSeek-R1-Distill-Qwen-1.5B | Apple Metal | **NOT TESTED ON THIS HOST** | No Mac. In a Metal build (or `make NO_CUDA=1` on Apple Silicon with NEON `sdot`) this model runs on the CPU (generic engine). | `src/main.cpp`, `!5` (`80ce683`) |
| **Qwen3-1.7B** (`Q4_0` GGUF) | NVIDIA CUDA, RTX 4050 | **NOT SUPPORTED** | Generic CPU engine only. | `src/main.cpp` |
| Qwen3-1.7B | NVIDIA Vulkan, RTX 4050 | **KERNEL-ONLY** | No end-to-end GGUF model runner on Vulkan in `main` yet. | `tests/test_vulkan_kernels.cpp` |
| Qwen3-1.7B | Intel RPL-S UHD, Mesa ANV Vulkan | **KERNEL-ONLY** | No end-to-end GGUF model runner on Vulkan in `main` yet. | `tests/test_vulkan_kernels.cpp` |
| Qwen3-1.7B | x86_64 AVX2/AVX-VNNI CPU | **VERIFIED** | 131K capacity (`AVX-VNNI`): **28.77 tok/s** decode (**2.66×** vs pre-VNNI `10.82`), **24.8 tok/s** prefill, exact **`323`**; live server multi-slot (`max_slots=8`) prefix cache **2,816/2,877 cached** (**25.1×** server TTFT speedup: `80.4 s -> 3.21 s`). | `!5` (`80ce683`) |
| Qwen3-1.7B | AMD ROCm RDNA2/3/3.5/4 | **NOT TESTED ON THIS HOST** | No AMD GPU; runs on CPU in a ROCm build. | `src/main.cpp` |
| Qwen3-1.7B | Apple Metal | **NOT TESTED ON THIS HOST** | No Mac; runs on CPU in a Metal / `NO_CUDA=1` build. | `src/main.cpp` |
| **SmolLM3-3B** (`Q4_0` GGUF, NoPE every 4th layer) | NVIDIA CUDA, RTX 4050 | **NOT SUPPORTED** | Generic CPU engine only. | `src/main.cpp` |
| SmolLM3-3B | NVIDIA Vulkan, RTX 4050 | **KERNEL-ONLY** | No end-to-end GGUF model runner on Vulkan in `main` yet. | `tests/test_vulkan_kernels.cpp` |
| SmolLM3-3B | Intel RPL-S UHD, Mesa ANV Vulkan | **KERNEL-ONLY** | No end-to-end GGUF model runner on Vulkan in `main` yet. | `tests/test_vulkan_kernels.cpp` |
| SmolLM3-3B | x86_64 AVX2/AVX-VNNI CPU | **VERIFIED** | 131K capacity (`AVX-VNNI`): **17.81 tok/s** decode (**2.56×** vs pre-VNNI `6.97`), **13.8 tok/s** prefill, 30.4 KB/token (4.08 GB @131K), exact **`323`**. | `!5` (`80ce683`) |
| **DeepSeek-R1-Distill-Llama-8B** (`Q4_K_M` GGUF, 4.92 GB) | x86_64 AVX-VNNI CPU | **VERIFIED** | 131K native Llama-3 RoPE + `Q4_K+Q6_K` AVX-VNNI + `K=Q8_0/V=Q4_1` KV (7.25 GB @131K): **5.62 tok/s** decode (6 threads; up to **7.00 tok/s** with zero-CUDA build), 4.1 tok/s prefill, exact **`\boxed{323}`**. | `!5` (`80ce683`) |
| **Qwen3-14B** (`Q4_K_M` GGUF, 9.00 GB, 40L) | x86_64 AVX-VNNI CPU | **VERIFIED** | 131K capacity + `Q4_K+Q6_K` AVX-VNNI + `K=Q8_0/V=Q4_1` KV (9.06 GB @131K): **2.09–2.11 tok/s** decode, 2.4–2.9 tok/s prefill, exact **`323`**. | `!5` (`80ce683`) |
| SmolLM3-3B | AMD ROCm RDNA2/3/3.5/4 | **NOT TESTED ON THIS HOST** | No AMD GPU; runs on CPU in a ROCm build. | `src/main.cpp` |
| SmolLM3-3B | Apple Metal | **NOT TESTED ON THIS HOST** | No Mac; runs on CPU in a Metal / `NO_CUDA=1` build. | `src/main.cpp` |
| **Qwen3.5-4B** (`Q5_K_M` GGUF) | NVIDIA CUDA, RTX 4050 | **NOT SUPPORTED** | Qwen3.5 has hybrid Gated-DeltaNet linear attention. The generic engine detects it and refuses: *"hybrid Gated-DeltaNet linear attention … is detected but not yet executed by the generic CPU engine"*. `Q5_K` dequant/dot kernels already exist. | `src/model_family.hpp` |
| Qwen3.5-4B | NVIDIA Vulkan, RTX 4050 | **NOT SUPPORTED** | No DeltaNet, no `Q5_K` kernel, no model path on Vulkan. | `src/vulkan/` |
| Qwen3.5-4B | Intel RPL-S UHD, Mesa ANV Vulkan | **NOT SUPPORTED** | Same as above. | `src/vulkan/` |
| Qwen3.5-4B | x86_64 AVX2 CPU | **NOT SUPPORTED** | Same DeltaNet refusal in the generic CPU engine. The checkpoint is on the host (3,143,656,608 bytes) but was not run. | `src/model_family.hpp` |
| Qwen3.5-4B | AMD ROCm RDNA2/3/3.5/4 | **NOT SUPPORTED** | Generic engine refuses DeltaNet in every build. | `src/model_family.hpp` |
| Qwen3.5-4B | Apple Metal | **NOT SUPPORTED** | Generic engine refuses DeltaNet in every build. | `src/model_family.hpp` |
| **Qwen4-35B-A3B** (`NVFP4` / `Q3` MoE + Gated DeltaNet) | NVIDIA CUDA, RTX 4050 6 GB | **NOT TESTED ON THIS HOST** | The checkpoint is not on this host. The CUDA `Qwen4Model` (`src/models/qwen4/cuda/model.cu`) targets high-memory GPUs without 6 GB VRAM+RAM+NVMe tiering, and 35B parameters at ~4 bits/weight are ≥ 17.5 GB before scales (~3× the 6 GB VRAM). DGX Spark (`sm_121a`) results are in `PLAN-QWEN4.md` and `README.md`. | `src/models/qwen4/cuda/model.cu`, `PLAN-QWEN4.md` |
| Qwen4-35B-A3B | NVIDIA Vulkan, RTX 4050 | **NOT SUPPORTED** | No model path on Vulkan. | `src/vulkan/` |
| Qwen4-35B-A3B | Intel RPL-S UHD, Mesa ANV Vulkan | **NOT SUPPORTED** | No model path on Vulkan. | `src/vulkan/` |
| Qwen4-35B-A3B | x86_64 AVX2 CPU | **NOT SUPPORTED** | Qwen4 routes to the CUDA, Metal, and ROCm `Qwen4Model` backends; the generic CPU engine refuses MoE and DeltaNet. | `src/main.cpp`, `src/model_family.hpp` |
| Qwen4-35B-A3B | AMD ROCm | **NOT TESTED ON THIS HOST** | Shipped in `main` (`src/models/qwen4/rocm/`, including MI350X `gfx950` prefill/decode); no AMD GPU on the reference host. | `src/models/qwen4/rocm/` |
| Qwen4-35B-A3B | Apple Metal | **NOT TESTED ON THIS HOST** | Shipped in `main` (`src/models/qwen4/metal/`, including 16 GB Mac mini cold-MoE 131K recipes and M5 Max DFlash2); Linux/NVIDIA reference host. | `src/models/qwen4/metal/`, `README.md` |

---

<!-- bench:begin (generated by python3 -m bench.render; do not edit inside this block) -->
## Measured results: Mini boxes (up to 32 GB)

### Apple M4 Mac mini 16 GB

Apple M4 · Metal · 16 GB · 14 GB usable · 99.22 GB/s measured bandwidth

#### Qwen4-35B-A3B Q3_G32_SYM_FP8 (`qwen4-35b-a3b-q3`)

Fits: one server at 4,096 tokens for `prose`, `code`, up to 45 concurrent (ladder c=1, 8, 32).

Legacy figures `v0.7.5-1-gedd549f` (commit `edd549f`, hand-measured 2026-12-07; source: BENCHMARKS.md (hand-written, before the suite), small-box footnote):

| Mode | Workload | Method | c | Shape | SSE Wall (tok/s) | Pure Decode (tok/s) | Tool calls |
|---|---|---|---:|---|---:|---:|---:|
| fast-fp8 | long-context-131k | sse | 1 | max_seq_len=131072 | 13.5 | 15.8 | 5/5 |

> - Q3_G32_SYM_FP8 (3.25 bpw, cos=0.986), wired LRU + MTLIOCommandQueue + --ssd-cache, zero swap.

Legacy figures `v0.7.5-22-gb93a0ff` (commit `b93a0ff`, hand-measured 2026-12-07; source: BENCHMARKS.md (hand-written, before the suite), small-box extended-context capacity):

| Mode | Workload | Method | c | Shape | Decode (tok/s) |
|---|---|---|---:|---|---:|
| fast-fp8 | capacity-512k | cli | 1 | max_seq_len=524288, prompt_tokens=38 | 9.4 |
| fast-fp8 | capacity-1m | cli | 1 | max_seq_len=1048576, prompt_tokens=38 | 11.2 |

> - QSA sparse KV NVMe offload, --max-slots 1, auto-enabled when --max-seq-len > 131,072 exceeds the KV RAM budget. 38-token --bench prompt: capacity, not filled-context throughput. Both runs answered 17*19=323.
> - 512K: idx_comp_k 0.31 GiB (est KV 0.43 GiB), Cold-MoE pool 5,218 → 7,071 hot experts (8.42 GiB). 1M: idx_comp_k 0.63 GiB (est KV 0.74 GiB), 6,808 hot experts (8.10 GiB).

Legacy figures `v0.7.5-23-g34ac462` (commit `34ac462`, hand-measured 2026-12-07; source: BENCHMARKS.md (hand-written, before the suite), small-box NIAH):

| Mode | Workload | Method | c | Shape | Context (tokens) | NIAH |
|---|---|---|---:|---|---:|---:|
| fast-fp8 | niah-6k | sse | 1 | max_seq_len=524288, needle_depth=15% | 6,045 | 1/1 |
| fast-fp8 | niah-18k | sse | 1 | max_seq_len=524288, needle_depth=35% | 18,190 | 1/1 |

> - Offload auto-enabled by --max-seq-len 524288; prompts below 131K; wall times 58.9 s (6K) and 154.2 s (18K).
> - Recovered needles: TG-49281 (6,045 tokens, 15% depth) and Pistachio gelato (18,190 tokens, 35% depth).

Legacy figures `v0.7.5-24-ge3e6410` (commit `e3e6410`, hand-measured 2026-12-07; source: BENCHMARKS.md (hand-written, before the suite), small-box filled-context NIAH):

| Mode | Workload | Method | c | Shape | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak RSS (GiB) | Context (tokens) | NIAH |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| fast-fp8 | niah-154k | sse | 1 | max_seq_len=262144, needle_depth=25%, output_tokens=63 | 7.6 | 79.4 | 1,936.27 | 8.77 | 153,781 | 1/1 |

> - Q3_G32 + --fast-fp8 + Cold-MoE, --max-slots 1, temp=0, thinking off, offload auto-enabled, idx_comp_k 0.16 GiB, 7,202 hot experts (8.57 GiB).
> - Decode at 153.8K depth: 131.8 ms/tok; KV pread() 42.0 MB/tok (0.32 GB/s); disk0 I/O during decode 1,516.8 MB (185.8 MB/s, ~57% SSD / ~43% page cache); zero swap growth (796.6 → 788.6 MB).
> - Needle at 25% depth (~38.4K tokens) recovered TG-49281, Halifax, Dr. Elena Vance and the exact surrounding sections 0750–0751.
> - Cold 154K one-shot prefill is a worst case; real sessions grow incrementally (see the 10-turn session).

Legacy figures `v0.7.5-28-g7239304` (commit `7239304`, hand-measured 2026-12-07; source: BENCHMARKS.md (hand-written, before the suite), small-box 10-turn coding session):

| Mode | Workload | Method | c | Shape | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak RSS (GiB) | Context (tokens) | NIAH |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| fast-fp8 | session-turn-01 | sse | 1 | cached_tokens=0, new_tokens=25800, output_tokens=64, swap_used_mb=783.8 | 12.0 | 75.9 | 340.01 | 8.67 | 25,800 | — |
| fast-fp8 | session-turn-02 | sse | 1 | cached_tokens=25863, new_tokens=8991, output_tokens=64, swap_used_mb=783.8 | 11.6 | 52.6 | 170.81 | 8.66 | 34,854 | — |
| fast-fp8 | session-turn-03 | sse | 1 | cached_tokens=34917, new_tokens=13386, output_tokens=64, swap_used_mb=775.8 | 11.1 | 53.8 | 248.81 | 8.69 | 48,303 | — |
| fast-fp8 | session-turn-04 | sse | 1 | cached_tokens=48366, new_tokens=13390, output_tokens=64, swap_used_mb=775.8 | 11.4 | 46.4 | 288.48 | 8.69 | 61,756 | — |
| fast-fp8 | session-turn-05 | sse | 1 | cached_tokens=61819, new_tokens=15800, output_tokens=64, swap_used_mb=775.8 | 9.5 | 53.3 | 296.64 | 8.71 | 77,619 | — |
| fast-fp8 | session-turn-06 | sse | 1 | cached_tokens=77682, new_tokens=16119, output_tokens=64, swap_used_mb=775.8 | 8.8 | 55.1 | 292.52 | 8.73 | 93,801 | — |
| fast-fp8 | session-turn-07 | sse | 1 | cached_tokens=93864, new_tokens=18951, output_tokens=64, swap_used_mb=775.8 | 9.4 | 54.5 | 347.66 | 8.74 | 112,815 | — |
| fast-fp8 | session-turn-08 | sse | 1 | cached_tokens=112878, new_tokens=13562, output_tokens=64, swap_used_mb=775.8 | 9.3 | 52.6 | 257.98 | 8.77 | 126,440 | — |
| fast-fp8 | session-turn-09 | sse | 1 | cached_tokens=126503, new_tokens=15339, output_tokens=64, swap_used_mb=775.8 | 8.1 | 49.6 | 309.38 | 8.76 | 141,842 | — |
| fast-fp8 | session-turn-10 | sse | 1 | cached_tokens=141905, new_tokens=11501, output_tokens=24, swap_used_mb=775.8 | 6.4 | 41.4 | 277.65 | 8.76 | 153,406 | 1/1 |

> - Server: Q3_G32 + --fast-fp8 + Cold-MoE MTLIOCommandQueue, --max-seq-len 262144 --max-slots 1, temp=0, thinking off, idx_comp_k 0.16 GiB, 7,202 hot experts (8.57 GiB).
> - Incremental multi-turn coding session 25.8K → 153.4K tokens on slot 0: exact assistant replies plus ~9K–19K-token C++/Metal tool-output chunks per turn; slot-0 prefix cache hit on turns 2–10.
> - QSA sparse KV NVMe offload active from turn 1 (dense attention for pos <= 2,048); zero swap growth (788.6 → 775.8 MB). Turn 10 recalled the turn-1 needle (RETRY_BACKOFF_SEED = 0x7A4F) at 153,406 tokens.

Legacy figures `v0.7.5-30-g54ae5fd` (commit `54ae5fd`, hand-measured 2026-12-07; source: BENCHMARKS.md (hand-written, before the suite), small-box 100K+ incremental prefill profile (added in 5966544)):

| Mode | Workload | Method | c | Shape | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak RSS (GiB) | Context (tokens) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| fast-fp8-baseline | prefill-turn-1 | sse | 1 | cached_tokens=0, new_tokens=116182, output_tokens=32 | 7.6 | 60.4 | 1,922.71 | — | 116,182 |
| fast-fp8 | prefill-turn-1 | sse | 1 | cached_tokens=0, new_tokens=116182, output_tokens=32, swap_used_mb=820.9 | 7.0 | 233.6 | 497.34 | 8.73 | 116,182 |
| fast-fp8-baseline | prefill-turn-2 | sse | 1 | cached_tokens=116213, new_tokens=13694, output_tokens=32 | 8.7 | 52.4 | 261.15 | — | 129,907 |
| fast-fp8 | prefill-turn-2 | sse | 1 | cached_tokens=116213, new_tokens=13694, output_tokens=32, swap_used_mb=821.8 | 7.0 | 188.1 | 72.81 | 8.70 | 129,907 |
| fast-fp8-baseline | prefill-turn-3 | sse | 1 | cached_tokens=129938, new_tokens=4786, output_tokens=32 | 8.2 | 56.4 | 84.83 | — | 134,724 |
| fast-fp8 | prefill-turn-3 | sse | 1 | cached_tokens=129938, new_tokens=4786, output_tokens=32, swap_used_mb=822.1 | 6.3 | 155.9 | 30.70 | 8.71 | 134,724 |

> - 3-turn real C++/Metal session (0 → 116.2K → 129.9K → 134.7K tokens), --fast-fp8 --max-slots 1 with QSA sparse KV NVMe offload, temp=0, 32 generated tokens per turn. fast-fp8 = 54ae5fd (forward_depth_first_mega enabled with mega_T=4096, df_min_T=512, plus sorted contiguous-run NVMe KV gather of <= 512 KiB per run).
> - fast-fp8-baseline = the code before 54ae5fd; its exact commit was not recorded. cold_depth_first_ready() disabled forward_depth_first_mega whenever kv_nvme_active was true.
> - Baseline profile: 80.6% of incremental chunk time (T=256, 4,719 ms/chunk) sat in moe_gpu (1,667 ms, 35.3%, ungrouped Q3 MoE), kv_pr (1,321 ms, 28.0%, ~174K uncoalesced 4 KiB pread()s per chunk after breadth-first Cold-MoE evicted the 10-layer KV files from page cache) and moe_io (817 ms, 17.3%, synchronous Cold-MoE LRU misses).
> - Prefill speedup 3.87× / 3.59× / 2.76× (turns 1–3), bit-exact, zero swap growth, peak RSS 8.70–8.73 GiB.

Legacy figures `v0.7.6` (commit `5966544`, hand-measured 2026-12-07; source: Solo v0.7.6 realistic 9-turn coding session on 16 GB M4 Mac mini (2026-12-07)):

| Mode | Workload | Method | c | Shape | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Peak RSS (GiB) | Context (tokens) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| fast-fp8 | coding-turn-1 | sse | 1 | cached_tokens=0, new_tokens=23762, output_tokens=128, swap_used_mb=1030.9 | 11.8 | 66.0 | 360.28 | 8.67 | 23,762 |
| fast-fp8 | coding-turn-2 | sse | 1 | cached_tokens=23889, new_tokens=3295, output_tokens=128, swap_used_mb=1085.3 | 11.7 | 64.6 | 51.04 | 8.68 | 27,184 |
| fast-fp8 | coding-turn-3 | sse | 1 | cached_tokens=27311, new_tokens=4165, output_tokens=128, swap_used_mb=1096.4 | 13.2 | 61.6 | 67.64 | 8.64 | 31,476 |
| fast-fp8 | coding-turn-4 | sse | 1 | cached_tokens=31603, new_tokens=4564, output_tokens=128, swap_used_mb=1094.6 | 13.2 | 57.0 | 80.05 | 8.65 | 36,167 |
| fast-fp8 | coding-turn-5 | sse | 1 | cached_tokens=36294, new_tokens=3572, output_tokens=128, swap_used_mb=1094.9 | 11.5 | 64.5 | 55.42 | 8.65 | 39,866 |
| fast-fp8 | coding-turn-6 | sse | 1 | cached_tokens=39993, new_tokens=4531, output_tokens=128, swap_used_mb=1087.1 | 13.6 | 57.3 | 79.09 | 8.65 | 44,524 |
| fast-fp8 | coding-turn-7 | sse | 1 | cached_tokens=44651, new_tokens=6596, output_tokens=128, swap_used_mb=1086.2 | 11.1 | 63.7 | 103.59 | 8.64 | 51,247 |
| fast-fp8 | coding-turn-8 | sse | 1 | cached_tokens=51374, new_tokens=3871, output_tokens=128, swap_used_mb=1046.2 | 10.5 | 62.3 | 62.11 | 8.66 | 55,245 |
| fast-fp8 | coding-turn-9-recall | sse | 1 | cached_tokens=55372, new_tokens=47, output_tokens=64, swap_used_mb=1046.2 | 11.8 | 11.6 | 4.06 | 3.97 | 55,419 |

> - 9-turn realistic coding session (23.8K → 55.4K tokens) on released v0.7.6 (commit 5966544, post-54ae5fd), --fast-fp8 --max-seq-len 262144 --max-slots 1 with QSA sparse KV NVMe offload auto-enabled (idx_comp_k=0.16 GiB, 7,202 hot Cold-MoE experts / 8.57 GiB, MTLIOCommandQueue 11 shards), temp=0, thinking=off, gen=128 per turn (T9 recall probe gen=64).
> - 100% in-place slot-0 prefix cache hits on turns 2–9. Realistic 128-token replies amortize Cold-MoE LRU warm-up (10.5–13.6 tok/s decode across 23.8K–55.4K context).
> - Peak RSS 8.68 GiB, system swap flat (1,060.6 MB baseline → 1,046.2 MB final, max delta +35.8 MB). Turn-9 needle recall at 55,419 tokens (RETRY_BACKOFF_SEED = 0x7A4F in src/retry_policy.cpp): PASS.

#### Qwen4-35B-A3B Q2_G32_SYM_FP8 (`qwen4-35b-a3b-q2`)

Fits: one server at 4,096 tokens for `prose`, `code`, up to 29 concurrent (ladder c=1, 8).

Legacy figures `v0.7.0` (commit `9a37e49`, hand-measured 2026-12-04; source: BENCHMARKS.md (hand-written, before the suite), small-box footnote):

| Mode | Workload | Method | c | Shape | SSE Wall (tok/s) |
|---|---|---|---:|---|---:|
| lossless | long-context-131k | sse | 1 | max_seq_len=131072 | 30.3 |

> - Q2_G32 fully resident in RAM; reported next to the Q3 HTTP figure.

#### Inkling-2-Mini Q3Core/Q2Outer (`inkling-2-mini-q3`)

Fits: one server at 4,096 tokens for `prose`, `code`, up to 11 concurrent (ladder c=1, 8).

Legacy figures `v0.5.2` (commit `bf616f0`, hand-measured 2026-12-03; source: BENCHMARKS.md (hand-written, before the suite), small-box footnote):

| Mode | Workload | Method | c | Shape | Decode (tok/s) |
|---|---|---|---:|---|---:|
| kv-int4 | decode-16k | cli | 1 | max_seq_len=131072 | 15.5 |

> - Q3Core/Q2Outer with --kv-int4 and --ssd-cache: 131,072 context in 1.56 GiB KV; 15K NVMe prefix restore 585–850 ms.

### NVIDIA RTX 4050 Laptop 6 GB

AD107 (sm_89) · CUDA · 6 GB · 6 GB usable · bandwidth not measured

#### Inkling-2-Mini Q3_G64 (VRAM+RAM+NVMe) (`inkling-2-mini-q3-hybrid`)

Fits: one server at 4,096 tokens for `prose`, `code`, up to 10 concurrent (ladder c=1, 8).

Legacy figures `v0.7.0-8-g4cc0792` (commit `4cc0792`, hand-measured 2026-12-05; source: docs/COMMUNITY_BENCHMARKS.md (hand-written, before the suite), §2.2 NIAH + striped prefix cache):

| Mode | Workload | Method | c | Shape | Decode (tok/s) | Prefill (tok/s) | TTFT (s) | Context (tokens) | NIAH |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| kv-int4 | niah-48k-cold | sse | 1 | max_seq_len=131072 | 8.4 | 79.8 | 606.47 | 48,415 | 3/3 |
| kv-int4 | niah-48k-warm-prefix | sse | 1 | cached_tokens=48384, max_seq_len=131072 | — | — | 1.68 | 48,405 | — |
| kv-int4 | niah-97k-cold | sse | 1 | max_seq_len=131072 | 4.3 | 56.3 | 1,719.92 | 96,833 | 3/3 |

> - SealKV-INT4 KV (1.30 GiB at 131,072), max_slots=1, spec off, --ssd-cache striped over 4 directories (cap 4.0 GiB, !1 4cc0792). 3-needle harness counted content + reasoning; peak VRAM 5,333 / 6,141 MiB on the 97K run.
> - Warm 48K TTFT 1.68 s client / 1,402.1 ms server (360.3× speedup); the stripes were on tmpfs, so it measures the striping path, not NVMe read speed.
> - Server-side log figures: cold 97K TTFT 1,719,271.5 ms and decode 4.18 tok/s (client: 1,719.92 s, 4.30 tok/s); warm 48K TTFT 1,402.1 ms and decode 10.12 tok/s.
> - Stripe sizes after the runs: 520 MiB (130 MiB × 4, 544,733,624 bytes) for 48.4K and 936 MiB (234 MiB × 4) for 96.8K, balanced across d0..d3 with .wg-commit.lock.
> - Inkling emits its answer in the reasoning stream (128 completion tokens, finish=length); the harness checked content + reasoning for FALCON-7391-ZETA, ORION-4826-DELTA and VORTEX-9154-SIGMA.
> - Warm 97K (96,823 prompt tokens) was a cache miss before !4: in --low-mem --max-slots 1 num_snapshots=1, so plan_prefill_checkpoints kept only cp_end = 96,832 inside the question tail. !4 (a54a754) added pinned-RAM snapshot backing (num_snapshots=2, 105 MiB host RAM, +0 VRAM), verified on real NVMe ext4 (2,624/2,661 cached, 98.6% hit).

Legacy figures `v0.7.0-9-gf3c463d` (commit `f3c463d`, hand-measured 2026-12-05; source: docs/COMMUNITY_BENCHMARKS.md (hand-written, before the suite), §2.1 hill-climb table (first two steps)):

| Mode | Workload | Method | c | Shape | Decode (tok/s) |
|---|---|---|---:|---|---:|
| baseline-fp8-kv | decode-131k | cli | 1 | kv_cache_gib=2.26, max_seq_len=131072, vram_expert_pool=386/3072, 1.25 GiB | 3.6 |
| kv-int4 | decode-131k | cli | 1 | kv_cache_gib=1.3, max_seq_len=131072, vram_expert_pool=685/3072, 2.22 GiB | 8.8 |

> - kv-int4 is !2 (f3c463d): SealKV INT4 + 16-token BMS (--kv-int4); 114.18 ms/tok at 131K.
> - baseline-fp8-kv was measured before !2 landed (FP8 KV, head FP8+BF16); its exact commit was not recorded; 278.89 ms/tok at 131K.
> - Q3_G64 checkpoint (3.32 MiB expert slot), --max-slots 1, --no-vision, auto --low-mem; 17 × 19 prompt (31 tokens, 36 with DFlash 2), every run reached 323. Decode token counts differ between rows (63, 101, 85, 124, 127): compare as trends, not exact A/B pairs.
> - sm_89 lacks Blackwell FP4/MXFP8 tensor cores, so the engine loads head FP8+BF16; the gain does not come from an NVFP4 head.

Legacy figures `v0.7.0-10-ga54a754` (commit `a54a754`, hand-measured 2026-12-05; source: docs/COMMUNITY_BENCHMARKS.md (hand-written, before the suite), §2.1 hill-climb table (!4 steps)):

| Mode | Workload | Method | c | Shape | Decode (tok/s) | Load (s) |
|---|---|---|---:|---|---:|---:|
| kv-int4+uva | decode-131k | cli | 1 | kv_cache_gib=1.3, max_seq_len=131072, vram_expert_pool=685/3072, 2.22 GiB | 5.7 | — |
| kv-int4+uva | decode-16k | cli | 1 | max_seq_len=16384 | 19.2 | — |
| kv-int4+dma3 | decode-131k | cli | 1 | kv_cache_gib=1.3, max_seq_len=131072, vram_expert_pool=685/3072, 2.22 GiB | 13.0 | — |
| kv-int4+dma3 | decode-16k | cli | 1 | max_seq_len=16384 | 17.6 | — |
| kv-int4+mmap-direct | decode-131k | cli | 1 | kv_cache_gib=1.3, max_seq_len=131072, vram_expert_pool=693/3072, 2.25 GiB | 14.5 | — |
| kv-int4+mmap-direct | decode-16k | cli | 1 | max_seq_len=16384 | 25.8 | — |
| kv-int4+dflash2-k4 | decode-131k | cli | 1 | kv_cache_gib=1.3, max_seq_len=131072, vram_expert_pool=368/3072, 1.19 GiB | 23.4 | — |
| kv-int4+dflash2-k4 | decode-16k | cli | 1 | max_seq_len=16384 | 21.4 | — |
| kv-int4+dflash2-k5 | decode-131k | cli | 1 | kv_cache_gib=1.3, max_seq_len=131072, vram_expert_pool=368/3072, 1.19 GiB | 22.1 | — |
| kv-int4+dflash2-k5 | decode-16k | cli | 1 | max_seq_len=16384 | 32.9 | — |
| kv-int4+dflash2-k4 | decode-16k-k4-rerun | cli | 1 | max_seq_len=16384 | 27.1 | — |
| kv-int4+dflash2-k4+snapshots | decode-131k | cli | 1 | kv_cache_gib=1.3, max_seq_len=131072, vram_expert_pool=368/3072, 1.19 GiB | 25.7 | 1.04 |
| kv-int4+dflash2-k4+snapshots | decode-16k | cli | 1 | max_seq_len=16384 | 18.0 | — |

> - kv-int4+uva: integration with a UVA=ON pinned RAM pool, a regression; measured before the !4 fix, exact commit not recorded; 175.87 ms/tok at 131K.
> - kv-int4+dma3: UVA=OFF on PCIe + 3-engine async CPU+DMA (!4 a54a754); 76.99 ms/tok at 131K.
> - kv-int4+mmap-direct: fast-head / VRAM pass, tier 3 = mmap-direct (ram_miss=0) (!4 a54a754); 68.90 ms/tok at 131K.
> - kv-int4+dflash2-k4: DFlash 2 drafter k=4, 60.0% accept, mean_a=3.40 (!2 + !4); 42.83 ms/tok at 131K.
> - kv-int4+dflash2-k5: rerun with k=5: 48.8% accept at 131K; 65.8% accept, mean_a=4.27 at 16K. The k=4 rerun at 16K gave 27.09 tok/s.
> - kv-int4+dflash2-k4+snapshots: median calibration + num_snapshots=2 (+0 VRAM pinned RAM) + THP fix, 61.5% accept, mean_a=3.46, 1.04 s warm load; its 16K figure is from a cold OS cache (!4 a54a754).
> - At 16K the KV is 0.34 GiB, leaving 983–991 VRAM experts (3.19–3.22 GiB) without DFlash 2 or 666–667 (2.16 GiB) with it.
> - Q3_G64 checkpoint (3.32 MiB expert slot), --max-slots 1, --no-vision, auto --low-mem; 17 × 19 prompt (31 tokens, 36 with DFlash 2), every run reached 323. Decode token counts differ between rows (63, 101, 85, 124, 127): compare as trends, not exact A/B pairs.
> - sm_89 lacks Blackwell FP4/MXFP8 tensor cores, so the engine loads head FP8+BF16; the gain does not come from an NVFP4 head.
<!-- bench:end -->

---

## 2. Kernel and CPU-Engine Progression

### 2.1 Vulkan compute kernels (Intel ANV + RTX 4050)

`gemv_q4_0` was rewritten as a row-tiled kernel (8 rows per workgroup, `x` reused across rows) in `!3` (`e8b6336`).
The numbers below are the interleaved before/after A/B (2 runs each, `tests/test_vulkan_kernels --device all`).

| Device | Metric | Before | After (`!3`) | Gain |
|---|---|---:|---:|---:|
| Intel RPL-S UHD (Mesa ANV) | `gemv_q4_0` 8192×4096 | 3.1 GB/s | **13.9–14.3 GB/s** | **4.5–4.6×** |
| Intel RPL-S UHD (Mesa ANV) | llama-1b-shaped Q4_0 layer | 14.48 ms | **4.59–4.67 ms** | 3.1–3.2× |
| RTX 4050 (Vulkan) | `gemv_q4_0` 8192×4096 | 72.3 GB/s | 377.3 GB/s² | 5.2× |
| RTX 4050 (Vulkan) | llama-1b-shaped Q4_0 layer | 0.567 ms | **0.337 ms** | 1.7× |
| llvmpipe (CPU Vulkan) | `gemv_q4_0` 2048×4096 | 0.7–0.8 GB/s | 1.5–1.7 GB/s | 1.9–2.4× |

Kernel parity in `!3` (`e8b6336`, pure C++20 `SpvBuilder` emitting **9** SPIR-V 1.0 kernels with zero Python + bit-exact fp16 subnormal decode for native 18-byte GGUF `Q4_0` and 20-byte GGUF `Q4_1` + queue/pool/RoPE mutexes): **237/237 PASS**, SPIR-V codegen **`0.173–0.231 ms` cold / `0.071 ms` warm**, `390 KB` test binary. Intel UHD ANV peak native GGUF throughput: **`14.4 GB/s` (`Q4_0` 18B)** / **`16.1 GB/s` (`Q4_1` 20B)**; RTX 4050 Vulkan: **`0.318 ms/layer`** (`121.7 GB/s`).

² The 21 MB Q4 matrix fits in the RTX 4050's 24 MB L2 across the 10 repeats, so 377.3 GB/s is above DRAM bandwidth.

Initial pre-tiling baseline across all three Vulkan devices (**126/126 PASS**):

| Device | Driver | `gemv_f32` | `gemv_q4_0` | llama-1b layer FP32 | llama-1b layer Q4_0 |
|---|---|---:|---:|---:|---:|
| Intel(R) Graphics (RPL-S), integrated | Mesa 26.0.8 ANV | 16.9 GB/s | 2.9 GB/s | 17.490 ms | 15.265 ms |
| NVIDIA GeForce RTX 4050 Laptop GPU | NVIDIA 580.178.04 | 187.0 GB/s | 81.8 GB/s | 1.437 ms | 0.565 ms |
| llvmpipe (LLVM 21.1.8, 256 bits) | Mesa 26.0.8 | 3.2 GB/s | 0.9 GB/s | tiny layer 9.636 ms | tiny layer 10.603 ms |

The llama-1b layer is a synthetic single-token transformer block with llama-1b shapes, checked against a CPU golden.
It is not a model run, and the "~tok/s for 16 layers" lines in the bench output exclude the LM head.

### 2.2 Generic CPU engine — `K=Q8_0 / V=Q4_1` + Sink-16 F16 KV (AVX2, 6 threads)

MR `!5` (`80ce683`) sets `--kv-int4` in the generic engine to `K=Q8_0`, `V=Q4_1`, with the first 16 positions
(attention sinks) kept in F16 (replacing an earlier `Q4_0` K+V prototype). Same host, same `17 × 19` prompt,
`--max-seq-len 131072`, weights `Q4_0+Q4_1` (mmap), pre-AVX-VNNI baseline vs `K=Q8_0/V=Q4_1` (before adding AVX-VNNI
INT8 GEMM, which brought decode to 33.03 / 28.77 / 17.81 tok/s in Section 1).

| Model | KV before (`Q4_0` K+V) | Output before | KV after (`K=Q8_0/V=Q4_1 + Sink16`) | Output after | Decode before → after (pre-VNNI) |
|---|---|---|---|---|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | 7.9 KB/token · 1.06 GB @131K | **Garbled** (*"17 multiplied by 199 … 111 17 9 99"*) | 11.8 KB/token · 1.59 GB @131K | Coherent step-by-step; exact **`323`** (256-tok rerun) | 13.66 → 10.06–10.24 tok/s |
| Qwen3-1.7B | 31.5 KB/token · 4.23 GB @131K | Partly garbled, then states `17 * 19 = 323` | 47.2 KB/token · 6.34 GB @131K | Coherent reasoning; exact **`323`** (256-tok rerun) | 13.60 → 10.82 tok/s (256-tok) |
| SmolLM3-3B | 20.2 KB/token · 2.72 GB @131K | Correct, `323` | 30.4 KB/token · 4.08 GB @131K | Correct, **`323`** | 7.95 → 6.97 tok/s |

What these runs show and what they do not:

- They show that symmetric `Q4_0` KV broke DeepSeek-R1-Distill output and that `K=Q8_0 / V=Q4_1 + Sink-16 F16` fixes it on a short prompt.
- These runs **do not** measure perplexity, compare against an F16 KV baseline, or fill the 131K window: the prompts are 21–24 tokens. Read them as a sanity check, not a full quality proof.
- Before runs decoded 41–47 tokens; after runs decoded 39–159 tokens. The decode speeds are not a strict A/B.
- KV memory per token grows by about 1.5× in exchange for the fix.

---

## 3. Tested Models & Quantizations

| Model | Source | Format on disk | Size on disk | Weights / KV formats tested | Contexts tested | Logged memory |
|---|---|---|---:|---|---|---|
| Inkling-2-Mini `Q3` | [`cglab-org/Inkling-2-Mini-Q3-warpgrid`](https://huggingface.co/cglab-org/Inkling-2-Mini-Q3-warpgrid) | `Q3_G64` MoE (safetensors) | 13,819,112,671 B | KV: `FP8`, `SealKV-INT4` (INT4 + 16-token BMS); head `FP8+BF16` | 16,384 · 131,072 (cap) · 48,415 & 96,833 filled (NIAH) | KV 0.34 GiB @16K, 1.30 GiB @131K INT4, 2.26 GiB @131K FP8; VRAM expert pool 1.19–3.22 GiB; peak VRAM 5,333 MiB |
| Inkling-2-Mini DFlash 2 drafter | `incoai/Inkling-2-Mini-DFlash2` | 5 layers, FP8 W8A16, draft vocab 65,536, SWA 2048 | 990,280,727 B | `k=4`, `k=5` | 16,384 · 131,072 (cap) | Not logged separately |
| Inkling-2-Mini `NVFP4` | `thinkingmachines/Inkling-2-Mini` | NVFP4 MoE + MXFP8 (safetensors) | 20,191,650,148 B | KV `SealKV-INT4`, `DFlash2` `k=4/5` & no-spec | 16,384 · 131,072 (cap) | 1.30 GiB KV @131K; 292/3072 VRAM experts (2.23 GiB); **3.60 tok/s** @131K no-spec (`323` exact) |
| DeepSeek-R1-Distill-Qwen-1.5B | [`bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF`](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF) (`DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf`) | GGUF, weights `Q4_0+Q4_1` | 1,068,807,776 B | KV `Q4_0` (old), `K=Q8_0/V=Q4_1 + Sink16` (`!5` AVX-VNNI) | 131,072 (cap) | 1.07 GB mmap weights; KV 11.8 KB/token; **33.03 tok/s** CPU 6t |
| Qwen3-1.7B | [`unsloth/Qwen3-1.7B-GGUF`](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF) (`Qwen3-1.7B-Q4_0.gguf`) | GGUF, weights `Q4_0+Q4_1` | 1,056,782,912 B | Same as above + multi-slot prefix cache (`max_slots=8`) | 131,072 (cap; trained 40,960) | 1.06 GB mmap; KV 47.2 KB/token; **28.77 tok/s** CPU 6t |
| SmolLM3-3B | [`unsloth/SmolLM3-3B-GGUF`](https://huggingface.co/unsloth/SmolLM3-3B-GGUF) (`SmolLM3-3B-Q4_0.gguf`) | GGUF, weights `Q4_0+Q4_1`, NoPE every 4th layer | 1,811,456,544 B | Same as above | 131,072 (cap; trained 65,536) | 1.81 GB mmap; KV 30.4 KB/token; **17.81 tok/s** CPU 6t |
| DeepSeek-R1-Distill-Llama-8B | [`bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF`](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF) (`DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf`) | GGUF, weights `Q4_K+Q6_K` | 4,920,733,952 B | `K=Q8_0/V=Q4_1 + Sink16` + AVX-VNNI | 131,072 (native Llama-3 RoPE) | 4.92 GB mmap; KV 54.0 KB/token (7.25 GB @131K); **5.62 tok/s** CPU 6t (`\boxed{323}`) |
| Qwen3-14B | [`unsloth/Qwen3-14B-GGUF`](https://huggingface.co/unsloth/Qwen3-14B-GGUF) (`Qwen3-14B-Q4_K_M.gguf`) | GGUF, weights `Q4_K+Q6_K` (40 layers) | 9,001,754,624 B | `K=Q8_0/V=Q4_1 + Sink16` + AVX-VNNI | 131,072 (cap; trained 40,960) | 9.00 GB mmap; KV 67.5 KB/token (9.06 GB @131K); **2.11 tok/s** CPU 6t |
| Qwen3.5-4B | [`unsloth/Qwen3.5-4B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | GGUF `Q5_K_M` | 3,143,656,608 B | **Not run** (DeltaNet not in the generic engine) | — | — |
| Qwen4-35B-A3B | `RadixArk/Qwen4-35B-A3B-NVFP4` (per `PLAN-QWEN4.md`) | NVFP4 MoE + Gated DeltaNet | Not on this host | **Not run on this host** | — | — |

The GGUF files were downloaded to the host on 2026-12-04 from the Hugging Face repositories listed above. Submissions should include the exact repo and revision (see the checklist).

---

## 4. How to Submit Results

### 4.1 Build

```bash
git clone https://gitlab.com/opensource_cglab/warpgrid && cd warpgrid
git rev-parse HEAD                                  # record this SHA in your submission

# NVIDIA CUDA (Ada laptop GPU shown; use sm_86 for Ampere, default is sm_121a)
make -j ARCH=sm_89 && make test ARCH=sm_89

# Zero-NVIDIA portable CPU build (plain C++20 g++/clang++, x86_64 AVX2/VNNI or ARM64 NEON sdot)
make NO_CUDA=1 && make NO_CUDA=1 test-nocuda

# Vulkan kernel suite + synthetic block bench (Intel ANV, NVIDIA, RADV, llvmpipe)
make VULKAN=1 tests/test_vulkan_kernels && ./tests/test_vulkan_kernels --device all

# AMD ROCm (auto-detects rocminfo; consumer RDNA2/3/3.5/4 preset in Draft !6)
make -j ROCM=1 && make test ROCM=1

# Apple Metal (macOS, Apple Silicon): auto-detected
make -j && make test
```

### 4.2 Inkling-2-Mini decode at 16K and 128K (CUDA, Metal, ROCm)

```bash
hf download cglab-org/Inkling-2-Mini-Q3-warpgrid --local-dir ./Inkling-2-Mini-Q3
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./Inkling-2-Mini-DFlash2
PROMPT='What is 17 * 19? Show exact integer answer first, then briefly explain why.'

for CTX in 16384 131072; do
  ./warpgrid --model ./Inkling-2-Mini-Q3 --dflash2 ./Inkling-2-Mini-DFlash2 --draft-k 5 \
    --max-slots 1 --max-seq-len "$CTX" --max-chunk 256 --kv-int4 --no-vision \
    --bench --bench-tokens 128 --prompt "$PROMPT" 2>&1 | tee "inkling_q3_${CTX}.log"
done
```

- On ROCm, `--kv-int4` falls back to FP8 KV (the engine prints a note). Report the KV type the log shows.
- On GPUs with ≤ 16 GiB VRAM the engine turns on `--low-mem` by itself. Keep the `[warpgrid]` and
  `[warpgrid-tier]` lines in the log: they show KV size, the VRAM expert pool and the Tier 3 mode.
- For a no-speculation baseline, drop `--dflash2` and `--draft-k`.

### 4.3 GGUF models on the generic CPU engine at 16K and 128K (any build, including `NO_CUDA=1`)

```bash
for CTX in 16384 131072; do
  ./warpgrid-nocuda --model ./DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf \
    --max-seq-len "$CTX" --kv-int4 --cpu-threads 6 \
    --bench --bench-tokens 160 --prompt "$PROMPT" 2>&1 | tee "deepseek_r1_1.5b_${CTX}.log"
done
```

Use the same command for `Qwen3-1.7B`, `SmolLM3-3B`, `DeepSeek-R1-Distill-Llama-8B`, or `Qwen3-14B`. Set
`--cpu-threads` to your physical P-core count and report it. If the engine warns that `max_seq_len` exceeds the
trained context, keep that line in the log.

### 4.4 Long context (NIAH) and prefix cache

```bash
./warpgrid --model ./Inkling-2-Mini-Q3 --max-slots 1 --max-seq-len 131072 --max-chunk 256 \
  --kv-int4 --no-vision --ssd-cache /mnt/nvme0/wg,/mnt/nvme1/wg --ssd-cache-gb 4 --port 8888 &
python3 scripts/long_ctx_130k_bench.py http://127.0.0.1:8888       # ~132K tokens, 3 needles
python3 scripts/prefix_cache_bench.py http://127.0.0.1:8888         # cold vs warm TTFT
```

State whether the `--ssd-cache` directories are on NVMe, SATA or `tmpfs`.

### 4.5 Row template

Add one row per run to your merge request:

```markdown
| Model & quant | Backend & hardware | Driver / toolkit | Commit | Context (cap / filled) | KV type | Decode tok/s | Prefill tok/s | Quality check | Peak VRAM / RSS | Log |
|---|---|---|---|---|---|---:|---:|---|---|---|
| Inkling-2-Mini Q3_G64 + DFlash2 k=5 | CUDA, RTX 3060 12 GB (sm_86) | NVIDIA 580.x / CUDA 13.0 | `abcdef0` | 131072 / 36 | SealKV-INT4 | 00.00 | 00.0 | 17*19=323 PASS | 0000 MiB / 0000 MiB | gist/snippet link |
```

### Verification checklist

A submission is accepted only when all of these are present:

- [ ] **Hardware and driver:** GPU or CPU model, VRAM/RAM size, driver version (`nvidia-smi`, `rocminfo`,
      `vulkaninfo --summary`, or macOS version), CUDA/ROCm toolkit version, and for Vulkan the Mesa/driver line
      from `tests/test_vulkan_kernels --device all`.
- [ ] **Exact commit SHA** (`git rev-parse HEAD`) and the full build command, including `ARCH=`, `NO_CUDA=1`,
      `ROCM=1`, or `VULKAN=1`.
- [ ] **Exact model and quant:** Hugging Face repo and revision, file name, size in bytes, and the KV type the log
      prints (`kv=FP8`, `kv=SealKV-INT4`, `K=Q8_0/V=Q4_1 + 16 sink tokens F16`, ...).
- [ ] **Quality sanity check:** the output contains `323` for the `17 * 19` prompt, **or** a NIAH score
      (`needles=N/3`) with the filled prompt length. If decode stops at the token limit before the answer, say so.
- [ ] **Peak VRAM and peak RSS** during the run (e.g. `nvidia-smi --query-gpu=memory.used --format=csv -lms 200`
      and `/usr/bin/time -v`), not just the KV size the engine prints.
- [ ] **The unedited log** (snippet/gist or MR attachment) with the `=== METRICS ===` block.
- [ ] **Context honesty:** state the `--max-seq-len` cap **and** the number of prompt tokens actually filled.
      A short prompt under a 131,072 cap is a capacity test, not a long-context test.
- [ ] Backend and model pairs marked **NOT SUPPORTED** above need a code change first. Open a merge request for the
      implementation instead of a benchmark row.
