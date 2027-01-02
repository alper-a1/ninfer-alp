// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Ported and adapted from 1Cat-vLLM 2.3.0 SM70 MXFP4 QPN decode + BM128 prefill
// kernels for ninfer-alp Mistral 5 (Volta sm_70, single-blob QPN w1).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
// Zero cudaMalloc / host sync inside kernels (100% CUDA-Graph safe). lmem == 0B.
#pragma once

#include "models/mistral5/device_math.cuh"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#define ONECAT_QPN_MMA_8N8K4(C, A0, A1, B0, B1)                      \
  asm(                                                               \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "              \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                 \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]),  \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                           \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))
#else
#define ONECAT_QPN_MMA_8N8K4(C, A0, A1, B0, B1) \
  do {                                          \
    (void)(C);                                  \
    (void)(A0);                                 \
    (void)(A1);                                 \
    (void)(B0);                                 \
    (void)(B1);                                 \
  } while (0)
#endif

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kMaxNarrowPairs  = 320;
constexpr int kMaxNarrowTokens = 16;

struct NarrowPlan {
  int active_count;
  int expert_id[kMaxNarrowPairs];
  int pair_offset[kMaxNarrowPairs + 1];
  int sorted_pairs[kMaxNarrowPairs];
};

static __device__ __forceinline__ __half2 qpn_e8m0_to_half2(std::uint8_t b) {
  if (b == 255u) {
    return __half2half2(__ushort_as_half(0x7E00u));
  }
  const unsigned bits =
      (b == 0u) ? (1u << 22) : (static_cast<unsigned>(b) << 23);
  return __float2half2_rn(__uint_as_float(bits));
}

static __device__ __forceinline__ void qpn_dequant8_tm(std::uint32_t q,
                                                       __half2 sc2p,
                                                       __half2& o0, __half2& o1,
                                                       __half2& o2,
                                                       __half2& o3) {
  constexpr std::uint32_t kSign    = 0x80008000u;
  constexpr std::uint32_t kExpMant = 0x0E000E00u;
  const std::uint32_t v0 = ((q << 12) & kSign) | ((q << 9) & kExpMant);
  const std::uint32_t v1 = ((q << 8) & kSign) | ((q << 5) & kExpMant);
  const std::uint32_t v2 = ((q << 4) & kSign) | ((q << 1) & kExpMant);
  const std::uint32_t v3 = (q & kSign) | ((q >> 3) & kExpMant);
  o0 = __hmul2(*reinterpret_cast<const __half2*>(&v0), sc2p);
  o1 = __hmul2(*reinterpret_cast<const __half2*>(&v1), sc2p);
  o2 = __hmul2(*reinterpret_cast<const __half2*>(&v2), sc2p);
  o3 = __hmul2(*reinterpret_cast<const __half2*>(&v3), sc2p);
}

static __device__ __forceinline__ void mma_k8_qpn(float c[8],
                                                  std::uint32_t qword,
                                                  __half2 sc2, uint4 av) {
  __half2 b0, b1, b2, b3;
  qpn_dequant8_tm(qword, sc2, b0, b1, b2, b3);
  ONECAT_QPN_MMA_8N8K4(c, av.x, av.y,
                       *reinterpret_cast<const std::uint32_t*>(&b0),
                       *reinterpret_cast<const std::uint32_t*>(&b1));
  ONECAT_QPN_MMA_8N8K4(c, av.z, av.w,
                       *reinterpret_cast<const std::uint32_t*>(&b2),
                       *reinterpret_cast<const std::uint32_t*>(&b3));
}

static __device__ __forceinline__ int qpn_fast_div_routes(int slot,
                                                          int routes) {
  if (routes == 10) return slot / 10;
  if (routes == 8) return slot >> 3;
  if (routes == 6) return slot / 6;
  if (routes == 4) return slot >> 2;
  if (routes == 2) return slot >> 1;
  if (routes == 1) return slot;
  return slot / routes;
}

static __device__ __forceinline__ std::uint32_t qpn_pack8_dev(
    const unsigned char* b, int shift) {
  const std::uint32_t n0 = (std::uint32_t(b[0]) >> shift) & 0xFu;
  const std::uint32_t n1 = (std::uint32_t(b[2]) >> shift) & 0xFu;
  const std::uint32_t n2 = (std::uint32_t(b[4]) >> shift) & 0xFu;
  const std::uint32_t n3 = (std::uint32_t(b[6]) >> shift) & 0xFu;
  const std::uint32_t n4 = (std::uint32_t(b[1]) >> shift) & 0xFu;
  const std::uint32_t n5 = (std::uint32_t(b[3]) >> shift) & 0xFu;
  const std::uint32_t n6 = (std::uint32_t(b[5]) >> shift) & 0xFu;
  const std::uint32_t n7 = (std::uint32_t(b[7]) >> shift) & 0xFu;
  return n0 | (n1 << 4) | (n2 << 8) | (n3 << 12) | (n4 << 16) | (n5 << 20) |
         (n6 << 24) | (n7 << 28);
}

// ============================================================================
// 1. Decode / Verify HMMA884 QPN w1 Kernel (M <= 16)
//    Ported from 1CatRT moe_latent_qpn_decode_gemm_kernel<true, false, true>:
//    BN=64 (2 N-tiles/CTA), kSplit=2 (2 warps/tile -> 128t/CTA),
//    __launch_bounds__(128, 7), 2-deep ping-pong prefetch, 2 KiB XOR-swizzled
//    SMEM epilogue, lmem == 0 B. Consumes NarrowPlan + x_fp16 + x_sc directly.
// ============================================================================
template <int K, int N>
__global__ __launch_bounds__(128, 7) void narrow_qpn_w1_sm70_kernel(
    Weight base, const void* const* __restrict__ table,
    const float* __restrict__ w1_ep_scales,
    const NarrowPlan* __restrict__ plan, const __half* __restrict__ x_fp16,
    const float* __restrict__ x_sc, B* __restrict__ y, int routes) {
  static_assert(K % 128 == 0 && N % 64 == 0);
  __shared__ __align__(16) float cs[2][2][128];

  const int grp = static_cast<int>(blockIdx.y);
  if (grp >= plan->active_count) return;
  const int beg = plan->pair_offset[grp];
  const int cnt = plan->pair_offset[grp + 1] - beg;
  if (cnt <= 0) return;

  const int e     = plan->expert_id[grp];
  const int lane  = static_cast<int>(threadIdx.x) & 31;
  const int warp  = static_cast<int>(threadIdx.x) >> 5;
  const int tile  = (static_cast<int>(blockIdx.x) << 1) + (warp >> 1);

  constexpr int SG                 = K >> 5;
  constexpr int n_iters            = SG >> 1;
  constexpr std::size_t kCodesSize = std::size_t(N) * std::size_t(K) / 2;
  constexpr std::size_t kExpBytes  = std::size_t(N) * std::size_t(SG) * 17;

  const auto* exp_ptr =
      table ? static_cast<const unsigned char*>(table[e])
            : static_cast<const unsigned char*>(base) +
                  std::size_t(e) * kExpBytes;
  const std::size_t tile_sg_base =
      std::size_t(tile) * std::size_t(SG) +
      std::size_t((warp & 1) * n_iters);
  const uint2* cb =
      reinterpret_cast<const uint2*>(exp_ptr) + tile_sg_base * 64u + lane;
  const std::uint8_t* sb =
      (exp_ptr + kCodesSize) + tile_sg_base * 32u + lane;

#pragma unroll 1
  for (int base_row = 0; base_row < cnt; base_row += 8) {
    const int rows_pre = min(8, cnt - base_row);
    const int si =
        (lane < rows_pre) ? __ldg(plan->sorted_pairs + beg + base_row + lane) : 0;
    const int si_tok = (lane < rows_pre) ? qpn_fast_div_routes(si, routes) : 0;
    // Pre-multiply ep_sc * x_sc[tok] once before the K-loop so ep_sc, x_sc, and
    // qpn_fast_div_routes are all dead across the K-loop and epilogue (eliminating STACK:8 -> 0).
    const float si_sc =
        (lane < rows_pre)
            ? (__ldg(w1_ep_scales + plan->expert_id[static_cast<int>(blockIdx.y)]) *
               __ldg(x_sc + si_tok))
            : 0.0f;
    const int r        = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int src_row  = __shfl_sync(0xFFFFFFFFu, si_tok, (r < rows_pre) ? r : 0);
    const int sg_start = ((static_cast<int>(threadIdx.x) >> 5) & 1) * n_iters;
    const uint4* xr_u4 =
        reinterpret_cast<const uint4*>(x_fp16 +
                                       std::size_t(src_row) * std::size_t(K)) +
        (std::size_t(sg_start) << 2);

    float c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = 0.0f;

    auto do_step = [&](uint2& cur0, uint2& cur1, std::uint8_t& cs0,
                       auto pf_arg) {
      const uint4 a0    = __ldg(xr_u4 + 0);
      const uint4 a1    = __ldg(xr_u4 + 1);
      const __half2 sc2 = qpn_e8m0_to_half2(cs0);
      mma_k8_qpn(c, cur0.x, sc2, a0);
      const uint4 a2 = __ldg(xr_u4 + 2);
      mma_k8_qpn(c, cur0.y, sc2, a1);
      if constexpr (std::is_same_v<decltype(pf_arg), std::true_type>) {
        cur0 = __ldcs(cb + 128);
        cs0  = __ldcs(sb + 64);
      }
      const uint4 a3 = __ldg(xr_u4 + 3);
      mma_k8_qpn(c, cur1.x, sc2, a2);
      mma_k8_qpn(c, cur1.y, sc2, a3);
      if constexpr (std::is_same_v<decltype(pf_arg), std::true_type>) {
        cur1 = __ldcs(cb + 160);
        cb += 64;
        sb += 32;
      }
      xr_u4 += 4;
    };

    // (K % 128) == 0 guarantees n_iters >= 2 and even:
    // branch-free 2-deep ping-pong register prefetch (q0/q1 + p0/p1).
    uint2 q0          = __ldcs(cb);
    uint2 q1          = __ldcs(cb + 32);
    std::uint8_t s0   = __ldcs(sb);
    uint2 p0          = __ldcs(cb + 64);
    uint2 p1          = __ldcs(cb + 96);
    std::uint8_t ps0  = __ldcs(sb + 32);

#pragma unroll 1
    for (int it = 0; it < n_iters - 2; it += 2) {
      do_step(q0, q1, s0, std::true_type{});
      do_step(p0, p1, ps0, std::true_type{});
    }
    do_step(q0, q1, s0, std::false_type{});
    do_step(p0, p1, ps0, std::false_type{});

    if (base_row + 8 < cnt) {
      cb -= std::size_t(n_iters - 2) * 64u;
      sb -= std::size_t(n_iters - 2) * 32u;
    }

    // Bank-free XOR-swizzled 4-row-pass SMEM epilogue (2 KiB total for BN=64).
    // Re-derive warp/tile/rows here to minimize live registers across the K-loop.
    const int rows       = min(8, cnt - base_row);
    const int ep_warp    = static_cast<int>(threadIdx.x) >> 5;
    const int ep_t_loc   = ep_warp >> 1;
    const int ep_ks      = ep_warp & 1;
    const int ep_tile    = (static_cast<int>(blockIdx.x) << 1) + ep_t_loc;
    const int qp         = (lane >> 2) & 3;
    const int rl0        = lane & 1;
    const int rl2        = rl0 + 2;
    const int col0       = qp * 8 + (lane & 2);
    const int swz        = rl0 << 2;
    const int my_row_off = (lane & 16) >> 2;
    float* wcs           = cs[ep_t_loc][ep_ks];

#pragma unroll 1
    for (int row_off = 0; row_off < rows; row_off += 4) {
      if (base_row > 0 || row_off > 0) __syncthreads();
      const int pass_rows = min(4, rows - row_off);
      if (my_row_off == row_off) {
        if (rl0 < pass_rows) {
          *reinterpret_cast<float2*>(wcs + rl0 * 32 + (col0 ^ swz)) =
              make_float2(c[0], c[1]);
          *reinterpret_cast<float2*>(wcs + rl0 * 32 + ((col0 + 4) ^ swz)) =
              make_float2(c[4], c[5]);
        }
        if (rl2 < pass_rows) {
          *reinterpret_cast<float2*>(wcs + rl2 * 32 + (col0 ^ swz)) =
              make_float2(c[2], c[3]);
          *reinterpret_cast<float2*>(wcs + rl2 * 32 + ((col0 + 4) ^ swz)) =
              make_float2(c[6], c[7]);
        }
      }
      __syncthreads();

#pragma unroll 1
      for (int rl = ep_ks; rl < pass_rows; rl += 2) {
        const int idx      = rl * 32 + (lane ^ ((rl & 1) << 2));
        const int out_slot = __shfl_sync(0xFFFFFFFFu, si, row_off + rl);
        const float row_sc = __shfl_sync(0xFFFFFFFFu, si_sc, row_off + rl);
        const float val = (cs[ep_t_loc][0][idx] + cs[ep_t_loc][1][idx]) * row_sc;
        const std::size_t dst_idx =
            std::size_t(out_slot) * std::size_t(N) +
            std::size_t(ep_tile) * 32u + std::size_t(lane);
        y[dst_idx] = __float2bfloat16_rn(expert_relu2(val));
      }
    }
  }
}

// ============================================================================
// 2. Per-Token BF16 -> FP16 + Power-of-2 Scale Prep Kernel for BM128 Prefill
//    Matches compact_narrow_kernel's exact scaling bit-for-bit.
// ============================================================================
template <int K>
__global__ __launch_bounds__(256) void prepare_w1_fp16_kernel(
    const B* __restrict__ input, __half* __restrict__ x_fp16,
    float* __restrict__ x_sc) {
  static_assert(K % 256 == 0);
  constexpr int kPairs2 = K / 2;
  constexpr int kMaxIt  = (kPairs2 + 255) / 256;
  __shared__ float s_max[8];

  const int tok  = static_cast<int>(blockIdx.x);
  const int tid  = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const auto* src =
      reinterpret_cast<const unsigned*>(input + std::size_t(tok) * std::size_t(K));
  unsigned raw[kMaxIt];
  float m = 0.0f;
#pragma unroll
  for (int it = 0; it < kMaxIt; ++it) {
    const int idx = it * 256 + tid;
    if (idx < kPairs2) {
      const unsigned v = src[idx];
      raw[it]          = v;
      const float2 a   = pair_of(v);
      m                = fmaxf(m, fmaxf(fabsf(a.x), fabsf(a.y)));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
  }
  if (lane == 0) s_max[warp] = m;
  __syncthreads();
  if (warp == 0) {
    float wm = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));
    }
    if (lane == 0) s_max[0] = wm;
  }
  __syncthreads();

  const float max_v = s_max[0];
  float sc = 0.0f, inv_sc = 0.0f;
  if (max_v > 0.0f) {
    const int exp_biased = int((__float_as_uint(max_v) >> 23) & 0xFFu);
    const int sc_biased  = max(1, min(253, exp_biased - 14));
    sc                   = __uint_as_float(unsigned(sc_biased) << 23);
    inv_sc               = __uint_as_float(unsigned(254 - sc_biased) << 23);
  }
  if (tid == 0) x_sc[tok] = sc;

  auto* dst =
      reinterpret_cast<__half2*>(x_fp16 + std::size_t(tok) * std::size_t(K));
#pragma unroll
  for (int it = 0; it < kMaxIt; ++it) {
    const int idx = it * 256 + tid;
    if (idx < kPairs2) {
      const float2 a = pair_of(raw[it]);
      dst[idx]       = __floats2half2_rn(a.x * inv_sc, a.y * inv_sc);
    }
  }
}

// ============================================================================
// 3. Prefill BM=128 HMMA884 QPN w1 Kernel
//    Ported from 1CatRT moe_mxfp4_pf_bm128.cuh (L29-271) with b1f678f
//    tall-tile barrier fix (L71-75). Consumes MoeRouting list 3 (128-pair
//    tiles) directly; packs BF16 during SMEM writeback with ep_sc * x_sc,
//    applies exact expert_relu2 and scatters uint4 via sorted[pos].
// ============================================================================
template <int K, int N>
__global__ __launch_bounds__(256, 2) void volta_qpn_pf_bm128_w1_kernel(
    Weight base, const void* const* __restrict__ table,
    const float* __restrict__ w1_ep_scales, const __half* __restrict__ x_fp16,
    const float* __restrict__ x_sc, const int* __restrict__ sorted,
    const int* __restrict__ bounds, const int* __restrict__ tiles128,
    const int* __restrict__ tile_count128, B* __restrict__ intermediate,
    int routes) {
  static_assert(K % 32 == 0 && N % 128 == 0);
  const int t_idx = static_cast<int>(blockIdx.y);
  if (t_idx >= *tile_count128) return;
  const int tile_entry = tiles128[t_idx];
  const int e          = tile_entry & 0xFFFF;
  const int pos0       = bounds[e] + (tile_entry >> 16) * 128;
  const int rows       = min(128, bounds[e + 1] - pos0);
  if (rows <= 0 || (rows <= 64 && (blockIdx.x & 1))) return;

  constexpr int kStage = 512;
  __shared__ __align__(16) uint4 sm[4 * kStage];

  const int tid     = static_cast<int>(threadIdx.x);
  const int lane    = tid & 31;
  const int wid     = tid >> 5;
  constexpr int n_tiles = N >> 5;
  const int tn0     = static_cast<int>(blockIdx.x) * 4;

  // b1f678f tall-tile barrier fix: both halves of a tall tile take half_up
  // groups so all warps enter the exact same switch arm & barrier count.
  struct Share {
    int tn, g0, groups;
    bool wide, valid;
  };
  auto share_of = [&](int tile_rows) {
    Share v;
    v.wide  = tile_rows <= 64;
    v.tn    = v.wide ? wid : (wid & 3);
    v.valid = tn0 + v.tn < n_tiles;
    const int groups  = (tile_rows + 7) >> 3;
    const int half_up = (groups + 1) >> 1;
    const bool second = !v.wide && wid >= 4;
    v.g0     = second ? half_up : 0;
    v.groups = v.wide ? groups : half_up;
    return v;
  };
  const Share mine = share_of(rows);

  constexpr std::uint32_t kNone = ~0u;
  const uint4* const acts       = reinterpret_cast<const uint4*>(x_fp16);
  auto act_row                  = [&](int row) -> std::uint32_t {
    if (row >= rows) return kNone;
    const int pos = pos0 + row;
    const int src = qpn_fast_div_routes(__ldg(sorted + pos), routes);
    return static_cast<std::uint32_t>(src) * (K >> 3) + (lane >> 3);
  };
  const std::uint32_t act0 = act_row(wid * 8 + (lane & 7));
  const std::uint32_t act1 = act_row(wid * 8 + (lane & 7) + 64);

  constexpr std::size_t kCodesSize = std::size_t(N) * std::size_t(K) / 2;
  constexpr std::size_t kExpBytes  = std::size_t(N) * std::size_t(K >> 5) * 17;
  const auto* exp_ptr =
      table ? static_cast<const unsigned char*>(table[e])
            : static_cast<const unsigned char*>(base) +
                  std::size_t(e) * kExpBytes;
  const uint2* const qcodes_base        = reinterpret_cast<const uint2*>(exp_ptr);
  const std::uint8_t* const qscales_base = exp_ptr + kCodesSize;

  const int w_tile = mine.valid ? (tn0 + mine.tn) : 0;
  const std::uint32_t code0 =
      static_cast<std::uint32_t>(w_tile) * (K >> 4) * 32u + lane;
  const std::uint32_t scale0 =
      static_cast<std::uint32_t>(w_tile) * (K >> 5) * 32u + lane;
  constexpr int n_steps = K >> 5;

  int4* const kept = reinterpret_cast<int4*>(sm + 2 * kStage);
  if (tid == 0) {
    *kept = make_int4(pos0, rows, __float_as_int(__ldg(w1_ep_scales + e)), 0);
  }
  int4 end;

  struct Weights {
    uint2 codes[2];
    std::uint32_t scale;
  };
  struct Step {
    uint4 a0, a1;
    uint2 codes[2];
    std::uint32_t scale;
    __device__ __forceinline__ Weights weights() const {
      return {{codes[0], codes[1]}, scale};
    }
  };
  auto load = [&](Step& v, std::uint32_t s) {
    if (act0 != kNone) v.a0 = __ldg(acts + (act0 + s * 4u));
    if (act1 != kNone) v.a1 = __ldg(acts + (act1 + s * 4u));
    const uint2* const codes = qcodes_base + (code0 + s * 64u);
    v.codes[0]               = __ldcs(codes);
    v.codes[1]               = __ldcs(codes + 32);
    v.scale                  = __ldg(qscales_base + (scale0 + s * 32u));
  };
  auto stage = [&](const Step& v, int s) {
    uint4* const dst = sm + (s & 1) * kStage + wid * 32 + lane;
    if (act0 != kNone) dst[0] = v.a0;
    if (act1 != kNone) dst[kStage / 2] = v.a1;
  };

  auto compute = [&](auto groups_tag) {
    constexpr int G = decltype(groups_tag)::value;
    float acc[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    }

    const int frag_row = mine.g0 * 32 + (lane & 3) + ((lane & 16) ? 4 : 0);
    auto multiply      = [&](const Weights& w, int s) {
      const uint4* const a = sm + (s & 1) * kStage + frag_row;
      const __half2 sca    = qpn_e8m0_to_half2(static_cast<std::uint8_t>(w.scale));
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        const uint2 codes = w.codes[k8 >> 1];
        __half2 b[4];
        qpn_dequant8_tm((k8 & 1) ? codes.y : codes.x, sca, b[0], b[1], b[2],
                        b[3]);
        const std::uint32_t b01 = *reinterpret_cast<const std::uint32_t*>(&b[0]);
        const std::uint32_t b23 = *reinterpret_cast<const std::uint32_t*>(&b[1]);
        const std::uint32_t b45 = *reinterpret_cast<const std::uint32_t*>(&b[2]);
        const std::uint32_t b67 = *reinterpret_cast<const std::uint32_t*>(&b[3]);
#pragma unroll
        for (int g = 0; g < G; ++g) {
          const uint4 av = a[g * 32 + k8 * 8];
          ONECAT_QPN_MMA_8N8K4(acc[g], av.x, av.y, b01, b23);
          ONECAT_QPN_MMA_8N8K4(acc[g], av.z, av.w, b45, b67);
        }
      }
    };

    Weights cur;
    Step next0;
    {
      Step step0;
      load(step0, 0);
      if (1 < n_steps) load(next0, 1);
      stage(step0, 0);
      cur = step0.weights();
    }
    __syncthreads();
#pragma unroll 1
    for (int s = 0;;) {
      multiply(cur, s);
      if (++s == n_steps) break;
      stage(next0, s);
      cur = next0.weights();
      if (s + 1 < n_steps) load(next0, static_cast<std::uint32_t>(s + 1));
      __syncthreads();
    }
    end = *kept;
    __syncthreads();
    const Share part = share_of(end.y);
    if (!part.valid) return;

    // Rows 4..7 swap the halves of every 8 columns to avoid SMEM bank conflicts.
    const float ep_sc = __int_as_float(end.z);
    const int r0      = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int c0      = ((lane >> 2) & 3) * 4 + ((lane & 2) >> 1);
    const int swap    = (lane & 16) ? 2 : 0;
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const int r        = r0 + 2 * v;
        const int full_row = (part.g0 + g) * 8 + r;
        if (full_row >= end.y) continue;
        const float* const c = acc[g] + 2 * v;
        const int pair_id    = __ldg(sorted + end.x + full_row);
        const float sc =
            ep_sc * __ldg(x_sc + qpn_fast_div_routes(pair_id, routes));
        __nv_bfloat162* const dst =
            reinterpret_cast<__nv_bfloat162*>(sm) +
            ((part.g0 + g) * (part.wide ? 8 : 4) + part.tn) * 128 + r * 16;
        dst[c0 ^ swap]       = __floats2bfloat162_rn(c[0] * sc, c[1] * sc);
        dst[(c0 + 2) ^ swap] = __floats2bfloat162_rn(c[4] * sc, c[5] * sc);
      }
    }
  };

  switch (mine.groups) {
    case 1: compute(std::integral_constant<int, 1>{}); break;
    case 2: compute(std::integral_constant<int, 2>{}); break;
    case 3: compute(std::integral_constant<int, 3>{}); break;
    case 4: compute(std::integral_constant<int, 4>{}); break;
    case 5: compute(std::integral_constant<int, 5>{}); break;
    case 6: compute(std::integral_constant<int, 6>{}); break;
    case 7: compute(std::integral_constant<int, 7>{}); break;
    default: compute(std::integral_constant<int, 8>{}); break;
  }
  __syncthreads();

  const int col8_bits = end.y <= 64 ? 5 : 4;
#pragma unroll 1
  for (int i = tid; i < (end.y << col8_bits); i += 256) {
    const int row  = i >> col8_bits;
    const int col8 = i & ((1 << col8_bits) - 1);
    const int col  = tn0 * 32 + col8 * 8;
    if (col >= N) continue;
    uint4 v = sm[(((row >> 3) << (col8_bits - 2)) + (col8 >> 2)) * 32 +
                 (row & 7) * 4 + (col8 & 3)];
    if (row & 4) v = make_uint4(v.z, v.w, v.x, v.y);
    unsigned* const u = &v.x;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 f = pair_of(u[p]);
      u[p]           = pack(expert_relu2(f.x), expert_relu2(f.y));
    }
    const int pair_idx = __ldg(sorted + end.x + row);
    *reinterpret_cast<uint4*>(intermediate +
                              std::size_t(pair_idx) * std::size_t(N) + col) = v;
  }
}

// ============================================================================
// 4. Device-Residency GGUF MXFP4 -> Single-Blob QPN Repack Kernels
// ============================================================================
__global__ __launch_bounds__(256) void repack_w1_qpn_find_shift_kernel(
    const unsigned char* __restrict__ src, int* __restrict__ shifts_out,
    float* __restrict__ ep_scales_out, int expert_count, int N, int K) {
  const int e = static_cast<int>(blockIdx.x);
  if (e >= expert_count) return;
  const int SG              = K >> 5;
  const std::size_t total   = std::size_t(N) * std::size_t(SG);
  const std::size_t exp_sz  = total * 17u;
  const unsigned char* base = src + std::size_t(e) * exp_sz;

  int hi = 0;
  for (std::size_t i = static_cast<std::size_t>(threadIdx.x); i < total;
       i += 256u) {
    const int v = static_cast<int>(base[i * 17u]);
    if (v > 0 && v < 255 && v > hi) hi = v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, off));
  }
  __shared__ int s_hi[8];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  if (lane == 0) s_hi[warp] = hi;
  __syncthreads();
  if (threadIdx.x == 0) {
    int ghi = 0;
    for (int w = 0; w < 8; ++w) {
      if (s_hi[w] > ghi) ghi = s_hi[w];
    }
    const int shift  = (ghi > 0) ? (142 - ghi) : 0;
    shifts_out[e]    = shift;
    ep_scales_out[e] = ldexpf(1.0f, 14 - shift);
  }
}

__global__ __launch_bounds__(128) void repack_w1_qpn_pack_kernel(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ dst,
    const int* __restrict__ shifts, int e_beg, int batch_e, int N, int K) {
  const int e_loc = static_cast<int>(blockIdx.y);
  if (e_loc >= batch_e) return;
  const int e       = e_beg + e_loc;
  const int lane    = static_cast<int>(threadIdx.x) & 31;
  const int warp    = static_cast<int>(threadIdx.x) >> 5;
  const int n_tiles = N >> 5;
  const int SG      = K >> 5;
  const int unit    = static_cast<int>(blockIdx.x) * 4 + warp;
  if (unit >= n_tiles * SG) return;

  const int tile       = unit / SG;
  const int sg         = unit % SG;
  const int row_offset = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row        = tile * 32 + row_offset;

  const std::size_t row_stride = std::size_t(SG) * 17u;
  const std::size_t exp_bytes  = std::size_t(N) * row_stride;
  const std::size_t codes_sz   = std::size_t(N) * std::size_t(K) / 2;

  const unsigned char* blk = src + std::size_t(e_loc) * exp_bytes +
                             std::size_t(row) * row_stride +
                             std::size_t(sg) * 17u;
  uint2* dst_codes =
      reinterpret_cast<uint2*>(dst + std::size_t(e_loc) * exp_bytes);
  const std::size_t c_base =
      (std::size_t(tile) * std::size_t(SG) + std::size_t(sg)) * 64u + lane;
  dst_codes[c_base] =
      make_uint2(qpn_pack8_dev(blk + 1, 0), qpn_pack8_dev(blk + 9, 0));
  dst_codes[c_base + 32] =
      make_uint2(qpn_pack8_dev(blk + 1, 4), qpn_pack8_dev(blk + 9, 4));

  const std::uint8_t s = blk[0];
  const int shift      = shifts[e];
  std::uint8_t sr      = 0u;
  if (s == 255u) {
    sr = 255u;
  } else if (s > 0u) {
    const int v = static_cast<int>(s) + shift;
    if (v >= 103) sr = static_cast<std::uint8_t>(v > 254 ? 254 : v);
  }
  unsigned char* dst_scales =
      dst + std::size_t(e_loc) * exp_bytes + codes_sz;
  dst_scales[(std::size_t(tile) * std::size_t(SG) + std::size_t(sg)) * 32u +
             lane] = sr;
}

}  // namespace
}  // namespace ninfer::models::mistral5::kernels
