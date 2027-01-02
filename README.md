# ninfer-alp — NInfer-all fork for Mistral 5 Nano on dual Volta V100/S (`sm_70`)

> [!CAUTION]
> **SPECIFICALLY tuned to one architecture:** a ThinkStation P520 with a Xeon W-2235
> host and **two Tesla V100-class GPUs — V100-PCIE-32GB + V100S-PCIE-32GB (Volta,
> `sm_70`)**. The kernels, tensor split, calibration, and serving recipe below are
> fitted to that machine. Running this fork unchanged on any other GPU, GPU pair,
> or host CPU will need rework and re-optimisation, and may not work at all.
> Do not copy the split or flags blindly.

> **Status: active WIP.** This is a public mirror of the private Forgejo fork
> `alper/ninfer-alp` (`main`), kept current commit-for-commit while work is live.
> **There is no long-term maintenance commitment — this fork can be dropped or
> archived at any time, without notice.** Upstream remains
> [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all).

## Current architecture & serving recipe

```text
ThinkStation P520 · Xeon W-2235 (AVX-512/VNNI host: CPU experts + host KV cache)
├─ cuda:1  Tesla V100S-PCIE-32GB (1107 MHz HBM2 stock)     ─┐
└─ cuda:0  Tesla V100-PCIE-32GB  (1053 MHz HBM2 OC, +20%)  ─┴─ PCIe P2P (no NVLink), --tensor-split 47,53
        │
        └─ ninfer-serve :8096 — NemoChonk-Nano-95B-A7B-Preview (MXFP4, .ninfer v4)
             1M ctx · fp8 KV (K8 floor) · host experts (on-load QPN w1 + ColumnTiles w2), 48 GiB host cache
             MTP-3 + lookup-15 drafting (marginal-gated DynamicBorrow) · GPU vision (overlay) · c=1..4
```

All benchmark numbers for this recipe are collected in
[Performance / benchmarks](#performance--benchmarks-200-w-capped) below — note
the hard **200 W/GPU cap** they were measured under. Other hardware (or another
power cap) will differ.

### Host RAM breakdown (128 GB DDR4-2400, 125 GiB visible)

Host RAM is a first-class part of this design, not spare capacity — the model
artifact's routed experts and embeddings are host-resident, the CPU runs some
experts directly, and spilled KV lives in a large host L2 cache:

| Host RAM use | Size / notes |
|---|---|
| L2 host KV/context cache (shared pages, 4 slots; idle-slot spill target) | **48 GiB** (`--host-cache-mib 49152`) |
| Host-resident experts + embeddings, read from the 56.9 GiB `.ninfer` artifact (bandwidth-balanced ~49% / 51% split across ranks at 1053/1107 MHz HBM2, repacked on-load in ~4.9 s to `w1` QPN + `w2` ColumnTiles) | bulk of the remaining process footprint |
| Pinned vision encoder blocks (streamed 208 MiB window) + media caches | ~3 GiB pinned + 1 GiB cache / 2 GiB live |
| OS, page cache, headroom | ~20 GiB available observed alongside the live server |

Components overlap/share pages; observed live, `ninfer-serve` sits at ~102 GiB
RSS of the 125 GiB total. `free -g >= 115` is the pre-flight check before any
benchmark on the target host.

```bash
export NINFER_MISTRAL5_TP_PREFILL_BF16=1
export NINFER_TRACE_JSONL=./ninfer-trace.jsonl
export NINFER_TRACE_STEPS_JSONL=./ninfer-trace-steps.jsonl

./build-sm70/apps/ninfer-serve \
  /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  --host 0.0.0.0 --port 8096 \
  --devices 1,0 --tensor-parallel --tensor-split 47,53 \
  --expert-residency host --embedding-residency host \
  --kv-dtype fp8 \
  --spec mtp --draft-tokens 3 --adaptive-mtp \
  --lookup-ngram 6 --lookup-draft-tokens 15 \
  --max-concurrency 4 --max-context 1048576 --prefill-chunk 4096 \
  --decode-rounds-per-prefill 16 --prefill-stall-budget-ms 700 \
  --reasoning-loop conclude \
  --vision --vision-residency overlay \
  --host-cache-mib 49152 --host-cache-sharing --auto-prefix-grid
```

Standing rules of this fork: `fp8` is the hard KV floor (never 4-bit KV);
host experts and full 1M context are mandatory (no short-context
`--expert-residency device` configs).

## Performance / benchmarks (200 W-capped)

> [!IMPORTANT]
> **Every number in this section was measured under a hard 200 W cap per GPU**
> (enforced on both GPUs by UUID), with `--tensor-split 47,53`, `fp8` KV
> (`K8` floor), `--max-concurrency 4`, `--max-context 1048576`. Prefill speed is
> heavily power-sensitive; do not compare against uncapped/250 W runs without
> stating the cap. Synthetic/quality rows carry their measurement checkpoint.

### Throughput (Stage 2 + V100 `1053 MHz` HBM2 OC + Stage 3A/3B Waves 1–4)

| Probe | Result (200 W/GPU, Wave 4) |
|---|---|
| Classical single-stream decode (`512` out): `code` / `prose` | **239.2–245.5 / 165.9 tok/s** (up from 182.9 / 144.9 pre-Wave) |
| Cold prefill, 16K / 64K / 128K / 256K (pp) | **3,994 / 3,805 / 3,744 / 3,618 tok/s** |
| Cold prefill, 16K / 64K / 128K / 256K (`64`-tok decode) | **240.1 / 224.8 / 243.2 / 207.4 tok/s** |
| S4a concurrent prefill + decode (`D=2` / `D=3`, 64K cold) | **2,836 pp / 59.6 agg (575 ms max gap)** \| **2,593–2,669 pp / 86.9 agg (65 ms p95 gap)** |
| S4b multi-prefill burst (`D=2`, 64K cold + 32K warm 98.2% cached) | **2,736 cold pp / 0.77–0.85 s cached TTFT / 59.7 agg** |
| High-KV `c=4` multi-session replay (~600K KV, 5 sessions) | **53.7–54.6 tok/s worst-slot `t1` p10** (+28–30% vs 41.9 legacy), **215.8–216.2 s** total wall (-19 s), **1,660 pp / 164.1 tg** L2 restore (`s2_t2`) |
| Historical 2K decode ladder, `c=1..4` (`123e1b240`, pre-OC/Stage 3) | `155.9 / 234.6 / 272.5 / 321.6 tok/s` wall |

### Live telemetry — historical pre-Stage-2/3 baseline (`123e1b240`, 3,385 requests, 200 W)

Passive JSONL across two launches — 2026-12-28 03:00–13:55 UTC (1,326) and
2026-12-28 23:23–2026-12-29 07:18 UTC (2,059). Mixed real sessions, cache hits,
tool calls and long prompts; **not** a controlled synthetic benchmark. Request
IDs reset on relaunch.

| Metric | Result |
|---|---|
| Completed / cancelled / failed | **3,385 / 0 / 0** (zero KV, queue, context-pressure, or recovery failures) |
| Prompt-weighted cache | **98.15%** (598.2M / 609.5M prompt tokens); 47.1% draft acceptance |
| Decode med / p10 / out-weighted | **126.6 / 69.5 / 95.6 tok/s** |
| Graphs / residency | **`tg_ng=0`**, `non_graph=0`; `res=2` 95.0%; device KV max **31.7%** of physical |
| Effective prefill (`>15K` uncached, n=222) | **1,772 tok/s** median; max queue **1.5 s**; worst completed TTFT **114.5 s**, no ~300 s timeouts |

| Concurrency proxy | n | Live med / p10 | Live out-wtd | Synthetic 2K wall per-user |
|---:|---:|---:|---:|---:|
| c=1 | 1,201 | **171.3 / 129.0** | 153.0 | 155.9 |
| c=2 | 1,162 | **122.1 / 87.5** | 105.0 | 117.3 |
| c=3 | 587 | **83.0 / 52.8** | 68.5 | 90.8 |
| c=4 | 435 | **77.3 / 50.4** | 68.1 | 80.4 |

Live medians are **110% / 104% / 91% / 96%** of the synthetic wall per-user
rates at c=1..4. `peak_conc` includes prefill overlap, so this is a workload
comparison, not a paired A/B. For c=4, 79/435 were multi-prefill, 111/435
paced, and 329/435 had ≥500K KV; single-prefill c=4 median was **79.4 tok/s**
vs **57.0** for multi-prefill.

### Effective prefill (prompt refill) during decode concurrency

`dec_start` = active decoding sequences when the prefill started; `pp_eff` =
uncached tokens / TTFT (includes queue and pacing). The last column is a 5 s
window cross-check of aggregate prefill tok/s on windows with ≥4K prefill
tokens and one active prefill. Isolated zero-decoder cold prefill reference:
**3,792 / 3,677 / 3,562 / 3,490 tok/s** at 16K / 64K / 128K / 256K.

| Active decoders at prefill start | `>2K` uncached n | Refill med (`>2K`) | `>15K` uncached n | Refill med (`>15K`) | 5 s aggregate prefill med |
|---:|---:|---:|---:|---:|---:|
| 0 | 336 | **3,074 tok/s** | 80 | **3,123 tok/s** | **2,050 tok/s** (n=185) |
| 1 | 291 | **1,801 tok/s** | 82 | **1,621 tok/s** | **1,740 tok/s** (n=312) |
| 2 | 150 | **1,480 tok/s** | 50 | **1,544 tok/s** | **1,540 tok/s** (n=279) |
| 3 | 47 | **1,428 tok/s** | 10 | **1,289 tok/s** | **1,120 tok/s** (n=43) |

### Quality gates

| Gate | Result |
|---|---|
| Upstream `perplexity-1m --quick` (`4096/2048`, 258,738 scored tokens, `fp8` KV) | **PASS — `4.360672`** vs upstream `4.361330` (RTX 5090) / `4.361083` (RTX 3090) — 1:1 parity (`d20096487`) |
| Dual-path perplexity (decode `ctx=16` / prefill `ctx=2048`, Wave 4) | **PASS** — `216.329414` (`mean_nll 5.376802`, **`@587.4 tok/s`**, +17.2% vs 501.2) / `5.112534` (**`@1,783–1,816 tok/s`**, +39.4% vs 1,303) |
| 3-point needle (32K/128K/240K @ 50%, Wave 3/4) | **3/3 FOUND** — `3,837 / 3,630 / 3,400 tok/s` prefill, `171.6 / 148.9–172.0 / 152.5–171.3 tok/s` decode (`+25.9%` at 291K vs pre-Wave `136.1`) |
| Static `sm_70` register/stack spill gate (`./tools/check_sm70_spills.sh`) | **PASS — `0 spills across 127/127 hot Mistral 5 sm_70 kernels`** (`STACK:0 LOCAL:0`) |
| S3 OpenCode replay, `res=2` | **`together_graphs` 100.0%** (38,145/38,145, `7a37d9178`); `#1453` A/B: `58/59` vs `33/34`, decode median `+33.9%`, c=4 `+36%` (`123e1b240`) |

## How this fork differs from upstream — in brief

- **Scope:** production `sm_70` build dedicated to Mistral 5 Nano (MXFP4); the 7
  non-Mistral standalone families are culled from the build/`SequenceCore` path.
- **Hybrid on-load MXFP4 repack (`w1 → QPN` + `w2 → ColumnTiles`):** 12-thread
  in-place host repack at load (~4.9 s total, `-7 MiB` net VRAM, opt-outs
  `NINFER_MISTRAL5_QPN_W1=0` / `NINFER_MISTRAL5_TILED_W2=0`), paired with pure
  Cascade Lake AVX-512F CPU fallback kernels (`cpu_rows_qpn_avx512`,
  `cpu_tiles_avx512` — zero `AVX512_VBMI`).
- **Volta `sm_70` MoE kernels (Waves 1–4, `STACK:0`):**
  - Decode `w1` `narrow_qpn_w1_sm70_kernel` (`BN=64, kSplit=2`, `REG:72 STACK:0`, 7 CTAs/SM) and `w2` `narrow_tiled_sm70_kernel` (`REG:72–77 STACK:0`).
  - Prefill `w1` `volta_qpn_pf_bm128_w1_kernel` (`BM=128` `HMMA.884` with `b1f678f` tall-tile barrier fix, `REG:128 STACK:0`) and `w2` `volta_tiled_kernel` (`e2m1_f16_x2m14_hi` bitwise FP16 widening + `__byte_perm` transpose, `REG:121 STACK:0`, 4 CTAs/SM).
  - 1-warp zero-barrier `route_warp_kernel` + `__match_any_sync` zero-atomic `compact_narrow_warp_kernel` (`NINFER_MISTRAL5_FAST_ROUTER=0` opt-out).
- **Volta `sm_70` Gated Delta Product (GDP) kernels (`gdp_sm70.cuh`):**
  - Chunkwise parallel WY `HMMA.884` GDP prefill (`gdp_chunk_wy_prep_kernel` `REG:84 STACK:0` + `gdp_chunk_recurrent_kernel` `REG:111 STACK:0`, `0 B` Rank-0 VRAM overhead, `NINFER_MISTRAL5_GDP_WY=0` opt-out).
  - Single-launch fused graph-safe GDP decode (`gdp_decode_kernel<G, FullHead>` at `512t`/CTA, `REG:76–80 STACK:0`, `delta_tp` V-row splitting, `NINFER_MISTRAL5_GDP_FUSED=0` opt-out).
- **Volta `sm_70` Attention & Projections:**
  - `hmma_attention()` enabled for all `n >= 1` on `KvForm::Exact`, `index_hmma_kernel<G, 8>` (4-warp 16-key split for `m <= 8`), 4-pass warp-aggregated MSB radix `select_kernel` (`STACK:0`), and `index_rows()` clamp `128→16` (`-264 MiB` Rank-0 workspace = `+82 r0_c` slots).
  - `project_tc_sm70_form_kernel` (`N=8` `REG:111–120 STACK:0`, `select_part<kRows>`, `#pragma unroll 4`, `__ldcs` streaming loads).
- **Dual-GPU data movement & host experts:** fused TP=2 FFN with local-combine
  MoE over 1-hop tagged P2P ring, `p2p_ring2_allreduce_connect`, direct P2P push,
  bank-lending thrash fix (reclaim all lent banks), bandwidth-balanced placement,
  elastic expert-cache auto-refill, and idle-slot KV spill into 48 GiB host L2.
- **Preset #2 Concurrency Scheduler (`alpsim_policy.h`):** `EvictionAdaptive` R4
  prefill pacing (`--prefill-stall-budget-ms 700`, `0.35` decode duty share,
  `768..2048` chunk bounds, `8 s` idle KV spill), `ThreeLaneLpm` SRPT + 10 s
  starvation guard, marginal-gated `DynamicBorrow` draft allocation, plus
  `NINFER_POLICY_LEGACY=1` A/B toggle and upstream `#1822` / `#1831`.
- **Observability & Hygiene:** always-on bounded JSONL request + per-step traces
  (`NINFER_TRACE_JSONL`, `NINFER_TRACE_STEPS_JSONL` with `restore_ms` & `dec_b_ms`),
  permanent `./tools/check_sm70_spills.sh` static `cuobjdump` spill gate, and
  mandatory dual-path PPL + 3-point needle + ECC/thermal gates.

## Build (`sm_70`, CUDA 12.8.93 only)

> [!CAUTION]
> CUDA **12.8.93** + driver `580.x` only. CUDA 12.9 is not used on the target host;
> CUDA 13 dropped `sm_70` and cannot compile this build. Always
> `-DCMAKE_CUDA_ARCHITECTURES=70`. `-march=cascadelake` matches the Xeon W-2235
> host — change it for a different CPU.

```bash
git clone <this-repo> ninfer-alp && cd ninfer-alp
scripts/fetch-media-sources.sh   # pinned media-source archives, once

cmake -S . -B build-sm70 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/.local" \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=g++ \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_C_FLAGS=-march=cascadelake \
  -DCMAKE_CXX_FLAGS=-march=cascadelake \
  -DNINFER_BUILD_APPS=ON \
  -DBUILD_TESTING=OFF \
  -DNINFER_BUILD_BENCHMARKS=OFF

cmake --build build-sm70 --parallel 6 \
  --target ninfer ninfer-serve ninfer-perplexity ninfer-calibrate

./build-sm70/apps/ninfer-serve --version   # expect: (nvcc 12.8.93, 70)
./tools/check_sm70_spills.sh build-sm70/apps/ninfer-serve   # expect: 0 spills across 127 hot kernels
build-sm70/apps/ninfer-calibrate --device 0   # both GPUs idle, nothing serving
build-sm70/apps/ninfer-calibrate --device 1
```

Requirements: 2× V100/V100S 32 GB with working PCIe P2P, ~128 GB RAM (host
experts/KV live there), CMake 3.28+, Ninja, GCC/G++, Meson, NASM, zlib/zstd.
Code checkpoint: **Stage 3B Wave 4** (2027-01-02, 90 commits over upstream
merge-base `474a055`); the model artifact (56.9 GiB `.ninfer`, SHA-256
`338618b4…f4792`) is not in this repo.

## Licensing

Upstream NInfer-all and this fork's original changes are licensed under
**Apache-2.0** ([LICENSE](LICENSE)). Select Volta `sm_70` CUDA kernel files
ported/adapted from `1CatAI/1CatRT` (`src/models/mistral5/experts_qpn_sm70.cuh`,
`src/models/mistral5/gdp_sm70.cuh`, and attributed sections in `experts.cu`,
`kernels.cu`, and `projection.cu`) retain their **`LicenseRef-MITNC-1.0`**
attribution headers. Bundled `third_party/` components keep their own licenses
(`third_party/*/LICENSE*`).

---

## Upstream README (preserved verbatim)

> [!WARNING]
> Everything below this heading is the upstream NInfer-all README, kept unchanged
> (heading levels demoted one step) for reference. Its Docker/GHCR images, CUDA
> 12.9 / 13.x instructions, supported-GPU and model lists, and benchmarks describe
> **upstream**, not this fork. Where it conflicts with the section above, the
> section above wins.

## NInfer-all

Run language models on your NVIDIA GPU, from Pascal to consumer Blackwell.
**NInfer-all** is a C++/CUDA inference engine with OpenAI, Anthropic and llama.cpp APIs.
Start with [8 GB of GPU memory](#supported-gpus) by keeping experts in RAM or on disk.
On Linux and Windows, you can split supported models across up to eight GPUs.

[Documentation](https://iamwavecut.github.io/ninfer-all/docs/) · [Quick start](#quick-start) · [Choose a model](https://iamwavecut.github.io/ninfer-all/docs/choose.html) · [HTTP API](https://iamwavecut.github.io/ninfer-all/docs/serving.html) · [Troubleshooting](https://iamwavecut.github.io/ninfer-all/docs/troubleshooting.html)

**Qwen4-35B-A3B reached 921.6 tokens/s on one RTX 5090 and 672.7 on one RTX 4090.**\*
Both peaks came from writing Python tests after a 512-token prompt with GSQ-RCO IQ2_S weights,
INT8 KV and six DFlash2 drafts. The best [three-task medians](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks)
were **873.6** and **589.6 tokens/s**, respectively.

\* The RTX 4090 used IQ4_NL in RAM for this speed test. The RTX 5090 used BF16 on disk.
**Use the BF16 n-gram table for quality.** [Load it into system RAM](https://iamwavecut.github.io/ninfer-all/docs/qwen4-35b-a3b.html#the-n-gram-tables)
if you can spare 38.15 GiB. Otherwise, keep the default disk mode. See the [quality results](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#n-gram-table-quality).

<details>
<summary><b>Qwen4 and Qwen3.8 on RTX 4090 and 5090</b> — peak and median decode speed with drafting on</summary>

![Drafter on. Best medians and single-request peaks after 512 and 32,768 prompt tokens on RTX 4090 and 5090.](docs/assets/geforce-peaks.svg)

[Compare settings and tasks](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#geforce-peaks) · [Compare GPUs from Pascal to Blackwell](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#compare-gpus-without-drafts)

</details>

### What's New

- **2026-12-19** · [Muse Glimmer 1.5 30B](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html) in NVFP4 with image and video input and its [DFlash2 drafter](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#drafting) (7 drafts for one request on a single Ampere or newer GPU), and its [Uncensored build](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#uncensored); faster NVFP4 on [Volta and Turing](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#measurements); host experts that do not all pin [stay in RAM](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#host-experts-that-do-not-all-fit) instead of the artifact's files; Qwen3.8-27B, Qwen3.6-35B-A3B and DeepSeek-V4.1 [draft by default](https://iamwavecut.github.io/ninfer-all/docs/options.html#--spec) when they serve one request, Mistral 5 Nano with RAM experts [also for two](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation); faster image encoding for [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation), [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#what-runs) and [DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#images); opt-in [fast prefill](https://iamwavecut.github.io/ninfer-all/docs/options.html#--fast-prefill) for Qwen3.5-core models, Mistral 5 Nano and Muse Glimmer on Ada; Muse Glimmer's [token table in RAM](https://iamwavecut.github.io/ninfer-all/docs/options.html#--embedding-residency); six more [KV formats](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html#kv-cache) for Muse Glimmer, Flint and Inkling 2; faster [Mistral 5 Nano long prompts on Volta](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements); the sequences of Mistral 5 Nano, Flint, Gemma 4, DeepSeek-V4.1 and Inkling 2 [share their attention caches](https://iamwavecut.github.io/ninfer-all/docs/memory.html#shared-growing-caches) where whole contexts do not fit; [prompt log probabilities](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#--prompt-logprobs) for `/v1/completions` with `echo`. Pipeline stages keep reading a lone prompt with free request slots. [Muse Glimmer](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html) supports two GPUs and streamed vision weights. [Flash-Next disk experts](https://iamwavecut.github.io/ninfer-all/docs/flash-experts.html#long-prompts-with-disk-experts) can share prompt calls and replay decode graphs.
- **2026-12-18** · Mistral 5 Nano [12-bit matrices](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution), [tool calls](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prompts-and-generation), [KV formats](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#model-execution), [expert parallelism](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#expert-parallelism) and [Uncensored v2](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#convert) in MXFP4. Qwen4-35B-A3B [Uncensored DealignAI Q4_K_M](https://iamwavecut.github.io/ninfer-all/docs/qwen4-validation.html#uncensored-dealignai-q4_k_m); [Mistral 5 Flash Uncensored](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#flash-422b-a24b) as a work in progress.
- **2026-12-17** · [Mistral 5 Nano Preview](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html) in MXFP4, [Version 4 artifacts](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html#write-and-repack-v4), [Swift Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#swift-qwen4-35b-a3b) in IQ3_XXS and IQ4_XS, [smaller Qwen4 index keys](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#pooled-index-keys), faster [Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements), faster [disk experts](https://iamwavecut.github.io/ninfer-all/docs/expert-disk-reads.html#how-the-experts-are-read), faster [model switches](https://iamwavecut.github.io/ninfer-all/docs/performance.html#weight-loading), faster [tokenizer loading and encoding](https://iamwavecut.github.io/ninfer-all/docs/maintainer/qwen3_5-model.html#tokenization) for Gemma 4 and Qwen, and faster [Dexter INT8](https://iamwavecut.github.io/ninfer-all/docs/dexter.html#int8-on-the-rtx-3060) on the RTX 3060 when the screen or cursor changes.
- **2026-12-16** · [Qwen4-35B-A3B](https://iamwavecut.github.io/ninfer-all/docs/models.html#qwen4-35b-a3b) is available in NVIDIA’s NVFP4 and ISTA-DASLab’s GSQ-RCO Q3_K and Q4_K_S; the [KV cache](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) can take 2 bits a value.
- **2026-12-15** · [Chat setup](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html) suggests models that fit your GPU.
- **2026-12-14** · [DeepSeek-V4.1-Flash-1214](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#deepseek-v41-flash-1214) is available with its own Engram table.
- **2026-12-13** · Qwen4 and Flash-Next can [reuse image embeddings](https://iamwavecut.github.io/ninfer-all/docs/media.html#vision-embedding-cache) across requests.
- **2026-12-12** · [Qwen4](https://iamwavecut.github.io/ninfer-all/docs/qwen4-performance.html#long-contexts-with-device-experts) generates tokens faster in long conversations.
- **2026-12-10** · The [download and launch scripts](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html) cover every published model.
- **2026-12-08** · [Pascal GPUs](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html#pascal-sm_60-sm_61) can run NInfer-all with CUDA 12.
- [Full changelog](./CHANGELOG)

> [!IMPORTANT]
> ### Looking for long-term sponsors
> I pay for this project's GPU rentals out of my own pocket: several hundred dollars a month
> for prototyping, checks, tests, fixes, and everything else. I can't keep that up indefinitely.
> If you or your company can provide steady funding or compute,
> [get in touch](https://selit.ski/#contact) and we'll work out individual terms.

> [!NOTE]
> **Like NInfer-all? Help it grow.**
>
> Help keep local AI open, accessible, and independent of proprietary platforms.
>
> - ⭐ Star this repository on GitHub.
> - Recommend NInfer-all to friends and your local AI community.
> - Share your setup or benchmarks on X, Reddit, or Discord.
> - **Content creator?** Feature NInfer-all in your next video, article, or review.
> - Help cover GPU costs through [GitHub Sponsors](https://github.com/sponsors/iamwavecut), crypto, or GPU cloud credits ([contact me](https://selit.ski/#contact)).
>
> Every star, mention, and recommendation helps. Thank you!

### Quick start

Run **Ternary Bonsai 2.5 27B PQ2_0** on a 24 GB GPU with [Docker](https://iamwavecut.github.io/ninfer-all/docs/docker.html).
For a smaller card, [choose a model by GPU memory](#supported-gpus).
Use `cuda12.9` for Pascal or Volta.

```bash
image=ghcr.io/iamwavecut/ninfer-all:cuda13.4
docker run --rm -v "$PWD/models:/models" "$image" download bonsai2.5-27b-pq2_0
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models" -v ninfer-cache:/cache "$image" run bonsai2.5-27b-pq2_0
```

When the server is ready, send a chat request from a second terminal.

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"bonsai2.5-27b","messages":[{"role":"user","content":"Hello"}]}'
```

[Linux package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-linux.html) · [Windows package](https://iamwavecut.github.io/ninfer-all/docs/release-archive-windows.html) · [Launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html)

### Supported GPUs

NInfer-all runs on [NVIDIA GPUs](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#cards) from Pascal to consumer Blackwell.
On an 8 GB GPU, [Inkling 2 Mini](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#inkling-2-mini) and
[Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#cards-of-8-to-12-gb) can keep their experts in RAM or on disk.

<details>
<summary><b>Which CUDA build fits my GPU?</b> — Pascal to Blackwell</summary>

![CUDA 12.9 covers Pascal through Ada. CUDA 13.4 covers Turing through consumer Blackwell.](docs/assets/cuda-architectures.svg)

[Build targets and tested cards](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#architectures) · [Docker images](https://iamwavecut.github.io/ninfer-all/docs/docker.html)

The native release pipeline also assembles a portable Windows or Linux package with **both** CUDA
backends: `ninfer-<os>-x64-cuda12.9-13.4-<commit12>`. Its small command executables share one
runtime per CUDA family. The launcher selects CUDA 12 for Pascal and Volta, CUDA 13 for consumer Blackwell,
and prefers CUDA 13 on overlapping targets when the driver supports it. All selected `--devices`
must fit one backend. Use `--cuda-backend auto|12|13` to select it explicitly. No CUDA Toolkit
installation is needed. Keep `backends/` and `help/` beside the executables. Linux also needs the
recorded Debian system libraries. `--help` and `--version` do not load CUDA.

</details>

<details>
<summary><b>Which model fits my GPU?</b> — GPU, RAM and disk options</summary>

![GPU memory examples for dense and MoE models. All seven MoE models shown support experts in RAM or on disk. The 8 GB Qwen4 example is an estimate.](docs/assets/gpu-memory.svg)

For a smaller GPU, [keep routed experts in RAM or on disk](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts).
The GPU still needs space for the other weights, the context and working memory.
The [examples by card](https://iamwavecut.github.io/ninfer-all/docs/gpus.html#what-fits-by-memory) show specific configurations.

- [Qwen4-35B-A3B IQ3_XXS Uncensored](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#qwen4-35b-a3b) has an estimated
  8 GB option for one chat with experts in RAM or on disk. The host can keep all the
  experts in 11.3 GiB of RAM.
- [Ternary Bonsai 2.5](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#ternary-bonsai-25-27b) is dense. On a 16 GB V100,
  start with PTQ1_0 and a 32,768-token context.
- [DeepSeek-V4.1-Flash-1214](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#deepseek-v41-flash) has 123 GiB of routed experts.
  Use the disk recipe if you cannot spare that much RAM.

</details>

### Supported Models

NInfer-all supports the Qwen3.5 family, including Qwen3.6, Qwen3.8 and Ternary Bonsai,
as well as Flash-Next, Qwen4, Edge0, Gemma 4, Flint, [Mistral 5 Nano and Flash](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html), DeepSeek-V4.1-Flash, Hy4-Flash,
Inkling 2 Mini and [Muse Glimmer 1.5](https://iamwavecut.github.io/ninfer-all/docs/muse-glimmer.html). It also serves [Dexter-1](https://iamwavecut.github.io/ninfer-all/docs/dexter.html) for mouse control.

[Launch recipes](https://iamwavecut.github.io/ninfer-all/docs/recipes.html) · [Download catalog](https://iamwavecut.github.io/ninfer-all/docs/models.html) · [Model guides](https://iamwavecut.github.io/ninfer-all/docs/#model-artifacts)

<details>
<summary><b>How much will I download?</b> — model files and required tables</summary>

![Download sizes in GiB for the selected models, their separate n-gram or Engram tables and the combined files.](docs/assets/model-downloads.svg)

The [download script](https://iamwavecut.github.io/ninfer-all/docs/maintainer/launcher-profiles.html) fetches the [n-gram table](https://iamwavecut.github.io/ninfer-all/docs/models.html#n-gram-tables)
with the model. The server reads table rows from disk by default.

</details>

### Highlights

Compare [eight GPUs on the same prompts](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html). The tables separate time to first token from decode speed at 512 and 32,768 tokens.

<details>
<summary>Decode speed by GPU and prompt length</summary>

![Short and long prompt decode rates for Qwen4, Inkling 2, Qwen3.8 and Ternary Bonsai 2.5 with weights on the GPU and drafting off.](docs/assets/gpu-comparison.svg)

</details>

- For Ternary Bonsai 2.5, compare [PTQ1_0 at 512 and 32,768 tokens](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html#ternary-bonsai-25-27b) or [larger windows and other KV formats](https://iamwavecut.github.io/ninfer-all/docs/performance-bonsai.html#ternary-bonsai-25-27b).
- [Expert storage](https://iamwavecut.github.io/ninfer-all/docs/recipes.html#where-to-keep-moe-experts). Keep routed weights on the GPU, in system memory or on disk.
- [Multiple GPUs](https://iamwavecut.github.io/ninfer-all/docs/maintainer/pipeline-stages.html). Split layers or divide work inside each layer.

### Features

Use the [CLI](https://iamwavecut.github.io/ninfer-all/docs/cli.html) for one request or [start a server](https://iamwavecut.github.io/ninfer-all/docs/serving.html) for applications.
The server supports [chat](https://iamwavecut.github.io/ninfer-all/docs/chat-completions.html), [Responses](https://iamwavecut.github.io/ninfer-all/docs/responses.html),
[Anthropic Messages](https://iamwavecut.github.io/ninfer-all/docs/messages.html), [typed decisions](https://iamwavecut.github.io/ninfer-all/docs/decisions.html) and [structured output](https://iamwavecut.github.io/ninfer-all/docs/structured-output.html).

### Docker

[Choose a container tag](https://iamwavecut.github.io/ninfer-all/docs/docker.html) for your GPU. Use a persistent volume for models and the device profile.

### Building

Use the [Linux](https://iamwavecut.github.io/ninfer-all/docs/build-linux.html) or [Windows](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html) instructions for a source build.
See [contributing](https://iamwavecut.github.io/ninfer-all/CONTRIBUTING.html) to change the engine or documentation.

### License

NInfer-all continues [NInfer](https://github.com/Neroued/ninfer) through the NInfer-3090 line and
carries the work of several forks; [CONTRIBUTORS.md](https://iamwavecut.github.io/ninfer-all/CONTRIBUTORS.html) credits each of them.

Apache-2.0, as upstream. The Bonsai artifacts' weights come from PrismML, ProCreations and Qwen,
all Apache-2.0; their cards list the notices. The Qwen3.8-Flash-Next artifacts carry the Qwen
Community License 1.0 of their model.
