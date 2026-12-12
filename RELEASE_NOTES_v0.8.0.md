# WarpGrid v0.8.0 Release Notes

WarpGrid `v0.8.0` introduces full **DeepSeek-V4.1-Flash** TP=2 CUDA serving (EXL3 `2.9 bpw` & GGUF) and **Adaptive-Looped Qwen4-35B-A3B** (`--loop-sidecar`) support for both Metal 4 and CUDA, alongside dual-CUDA release tooling.

## Highlights

### 1. DeepSeek-V4.1-Flash TP=2 CUDA Backend
- **EXL3 & GGUF Kernels:** Custom EXL3 W4/2.9bpw trellis GEMM/GEMV, FP8 MQA, CSA2 compressed-KV attention with **2-stage multi-CTA long-context indexer** (`13.6×–33.4×` faster across `8K–300K` keys on GB10: `12.17 ms → 0.41 ms` at 75K, `60.75 ms → 1.82 ms` at 300K), L2-streaming BF16 router GEMV, no-spill register-resident router top-k, and 2-chunk pipelined Direct ibverbs Dual-Rail 400GbE Big-RDMA all-reduce.
- **DSpark Tree Speculation, Ragged Batch Verify & GPU Chaining:** First-position sibling tree speculation (`--draft-k 5`), GPU-chained ragged batch verify/accept/commit/next-draft (`B=2..8`), exact-tail draft KV reuse across turns (skipping 128-token replay), rolling EWMA latency calibration for adaptive-K (DeepSeek & Qwen4), single & batched lossless `temperature > 0` DSpark speculative decode (`TP=1`/`TP=2`), batched long-context incremental prefill, and pending-queue preservation so DSpark stays active when all slots are occupied.
- **`4 × 300K` KV Ring Buffer:** Ring-buffered SWA KV + CSA2 compressed-KV scratch cuts `4 × 300K` KV memory from `50.16 GiB` down to `4.35 GiB` (`45.81 GiB` saved).
- **Per-Slot Prefix Caching & Persistent NVMe Spill (`--ssd-cache`):** `SlotPrefixCache` with longest-prefix routing, ring-wraparound safety, and DSpark priming preservation (`99.6%` cache hit, `0.32s` TTFT at 28.9K context, `36.43 tok/s` sustained at 43.2K context), backed by `--ssd-cache` / `--ssd-cache-gb` `.wgds` active-range slot spill/restore (`179.4 MiB` at 70K ctx, `760.3 MiB` at 300K ctx) with TP=2 state broadcast for `> max_slots` multi-developer workloads.
- **Built-in `/dashboard` Parity:** Full `--dashboard` / `--dashboard-cors-origin`, `/dashboard`, `/status`, and `/metrics` parity across DeepSeek-V4.1, Qwen4, Inkling, and GGUF servers.
- **Native DSML Tool Calling:** Full DeepSeek-V4.1 chat template, pre-tokenizer sequence, non-special added token handling, DSML prompt rendering, and streaming/non-streaming DSML tool-call parser.
- **Configurable Router Pruning:** Opt-in `--router-top-p` and `--router-min-k` flags (default off).

#### 2× DGX Spark (`TP=2`, `sm_121a`, EXL3 `2.9 bpw`, `--draft-k 5 --router-top-p 0.85 --router-min-k 3`, 3-run localhost medians)
| Workload / Concurrency | R580 / CUDA 13.0 | R620 / CUDA 13.5 | Peak (R620) | Gain |
|---|---:|---:|---:|---:|
| `c=1 prose` | `67.97 / 65.45` | **`72.97 / 70.32`** | `74.23` | `+7.4%` |
| `c=1 code` | `79.01 / 75.37` | **`88.55 / 84.27`** | `88.68` | `+12.1%` |
| `c=2` | `98.82 / 87.19` | **`106.21 / 90.62`** | `110.15` | `+7.5% / +3.9%` |
| `c=4` | `152.37 / 119.11` | **`162.64 / 125.53`** | — | `+6.7% / +5.4%` |
| `c=8` | `188.52 / 153.13` | **`203.05 / 162.18`** | `208.66` | `+7.7% / +5.9%` |
| `prefill_2k` | `1,908.8 tok/s` | **`1,954.8 tok/s`** | — | `+2.4%` |
| `prefill_4k` | `2,126.1 tok/s` | **`2,190.5 tok/s`** | — | `+3.0%` |

#### Multi-Developer Long-Context Dogfood (`2× DGX Spark`, `--max-slots 8 --max-seq-len 300000 --ssd-cache 64 GiB`, `~75K–90K` ctx, `Exp(20s)` think, `300s`/rung, `0` errors across all `251` turns)
| Concurrent Devs | Turn Latency p50 | TTFT p50 | Peak Decode | Cache Hit p50 | Turns / 5 min | Head RAM Avail |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | **`2.13s`** | **`0.80s`** | `85.7 tok/s` | `99.7%` | `14` | `5.0 GiB` |
| `2` | **`2.59s`** | **`0.88s`** | `75.3 tok/s` | `99.6%` | `24` | `5.0 GiB` |
| `4` | **`3.21s`** | **`0.88s`** | `97.5 tok/s` | `99.6%` | `48` | `4.8 GiB` |
| `6` | **`4.21s`** | **`1.45s`** | `86.4 tok/s` | `99.7%` | `72` | `4.6 GiB` |
| `8` | **`6.01s`** | **`1.71s`** | `75.6 tok/s` | `99.7%` | `93` | `4.6 GiB` |

### 2. Adaptive-Looped Qwen4-35B-A3B (`--loop-sidecar`)
- **Metal 4 & CUDA Support:** Load the `rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B` Apache-2.0 sidecar (`23.9 MB`, `1.00×` KV/GDN cache footprint) via `--loop-sidecar <path>` and `--loop-mode auto|t1|t2|t3`.
- **CUDA Pinned Host-Mapped PLE:** Automatic pinned host-mapped PLE fallback on `< 46 GiB` GPUs (e.g., 32 GB RTX 5090) alongside `--low-mem`.
- **Recommended Pairing:** Use with lossless NVFP4 (do not pair with `--fast-fp8`).

#### Throughput (`c=1`, 128-tok)
- **RTX 5090 (`--low-mem`, CUDA):** Stock `217.29 tok/s` (`t1`: `217.37`) → `auto` (`T_bar=2.006`): `148.31 tok/s` (`-31.7%`).
- **M5 Max (Metal 4):** Stock/`t1` `79.35 tok/s` → `auto` (`T_bar=2.018`): `55.20 tok/s` (`-30.4%`); 3-turn `RadixPrefixCache` sustained `37.6–51.4 tok/s` up to 32K.

#### Quality (`google-deepmind/gbench`, RTX 5090, `--eval-thinking`, `temp=1.0`, `c=8`, `max_output_tokens=4096`)
Stock baseline is WarpGrid's own lossless NVFP4 `t1` run:
- **LiveCodeBench (`N=40`, 10-att):** `52.50%` → **`65.00%`** (`+12.50 pp`)
- **IFEval (`N=50`, 1-att):** `74.00%` → **`84.00%`** (`+10.00 pp`)
- **SEAL-Tools (`N=50`, 1-att):** `68.68%` → **`74.34%`** (`+5.66 pp`)
- **CRUXEval (`500` draws):** `96.60%` → **`96.91%`** (`+0.31 pp`)

### 3. Release & Build Tooling
- Added `scripts/release.sh` and `scripts/dogfood_gate.py`.
- Updated Linux CUDA `Makefile` to honor `NVCC` and `CUDA_ARCH` overrides cleanly across CUDA `13.0` and CUDA `13.5` toolchains.
