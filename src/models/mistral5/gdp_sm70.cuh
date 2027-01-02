// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Direct port of 1CatRT Volta sm_70 Chunkwise Parallel WY HMMA.884 GDP Prefill
// (gdp_chunk_prefill.cuh, C=16, R=3, Dk=128, Dv=64) and Single-Launch Fused GDP Decode
// (gdp_decode.cuh) adapted to ninfer-alp Mistral 5 (BF16 activations/weights, separate
// Q/K/V/beta/decay/gate/out buffers, time-major [3, dim] conv state, FP32 [heads, 64, 128]
// recurrent state, Nano / NanoHalf / Flash / FlashHalf geometries).
#pragma once

#include "models/mistral5/device_math.cuh"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/device_tier.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ninfer::models::mistral5::kernels::sm70 {

inline bool gdp_wy_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("NINFER_MISTRAL5_GDP_WY");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled && ops::current_device_volta();
}

inline bool gdp_fused_decode_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("NINFER_MISTRAL5_GDP_FUSED");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled && ops::current_device_volta();
}

inline constexpr std::size_t kWyAlign = 256;
inline constexpr int kWyMaxGroupChunks = 32;

inline constexpr std::size_t wy_align256(std::size_t n) {
    return (n + kWyAlign - 1u) & ~(kWyAlign - 1u);
}

inline constexpr int wy_ceil_div(int a, int b) { return (a + b - 1) / b; }

// Exact per-(head, chunk) WY scratch bytes across all 6 chunk tensors:
// W (48x128 f16) + U (48x64 f16) + K_rev (48x128 f16) + Q_exp (16x128 f16)
// + M_qk (16x48 f16) + g_end (f32) = 36,356 B.
inline constexpr std::size_t kWyPerSlotBytes =
    48u * 128u * 2u + 48u * 64u * 2u + 48u * 128u * 2u + 16u * 128u * 2u + 16u * 48u * 2u + 4u;

template <class G>
inline constexpr std::size_t wy_workspace_bytes(int n) {
    if constexpr (!ops::kBuildVolta) {
        (void)n;
        return 0;
    }
    if (n < 64) { return 0; }
    const int chunks = std::min(wy_ceil_div(n, 16), kWyMaxGroupChunks);
    const std::size_t n_slots = static_cast<std::size_t>(G::heads) * static_cast<std::size_t>(chunks);
    return kWyAlign + wy_align256(n_slots * 48u * 128u * sizeof(__half)) +
           wy_align256(n_slots * 48u * 64u * sizeof(__half)) +
           wy_align256(n_slots * 48u * 128u * sizeof(__half)) +
           wy_align256(n_slots * 16u * 128u * sizeof(__half)) +
           wy_align256(n_slots * 16u * 48u * sizeof(__half)) +
           wy_align256(n_slots * sizeof(float));
}

#ifdef NINFER_MISTRAL5_GDP_WY_IMPL

inline constexpr float kInvSqrt128 = 0.08838834764831844f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
static __device__ __forceinline__ void gdp_mma_m8n8k4_rc(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, std::uint32_t a0, std::uint32_t a1, std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6), "+f"(c7)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void gdp_mma_m8n8k4_rr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, std::uint32_t a0, std::uint32_t a1, std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6), "+f"(c7)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void gdp_mma_m8n8k4_cr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, std::uint32_t a0, std::uint32_t a1, std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6), "+f"(c7)
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
static __device__ __forceinline__ void gdp_mma_m8n8k4_rc(
    float&, float&, float&, float&, float&, float&, float&, float&, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint32_t) {}
static __device__ __forceinline__ void gdp_mma_m8n8k4_rr(
    float&, float&, float&, float&, float&, float&, float&, float&, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint32_t) {}
static __device__ __forceinline__ void gdp_mma_m8n8k4_cr(
    float&, float&, float&, float&, float&, float&, float&, float&, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint32_t) {}
#endif

// Explicit 8-register MMA accumulator (ZERO arrays -> guaranteed lmem == 0B).
struct GdpMma8x8 {
    float v0, v1, v2, v3, v4, v5, v6, v7;

    __device__ __forceinline__ void zero() {
        v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
        v4 = 0.0f; v5 = 0.0f; v6 = 0.0f; v7 = 0.0f;
    }

    __device__ __forceinline__ void scale(float s) {
        v0 *= s; v1 *= s; v2 *= s; v3 *= s;
        v4 *= s; v5 *= s; v6 *= s; v7 *= s;
    }

    __device__ __forceinline__ void fma_add(float s, const GdpMma8x8& o) {
        v0 = fmaf(s, o.v0, v0); v1 = fmaf(s, o.v1, v1);
        v2 = fmaf(s, o.v2, v2); v3 = fmaf(s, o.v3, v3);
        v4 = fmaf(s, o.v4, v4); v5 = fmaf(s, o.v5, v5);
        v6 = fmaf(s, o.v6, v6); v7 = fmaf(s, o.v7, v7);
    }

    __device__ __forceinline__ float max_abs() const {
        const float a01 = fmaxf(fabsf(v0), fabsf(v1));
        const float a23 = fmaxf(fabsf(v2), fabsf(v3));
        const float a45 = fmaxf(fabsf(v4), fabsf(v5));
        const float a67 = fmaxf(fabsf(v6), fabsf(v7));
        return fmaxf(fmaxf(a01, a23), fmaxf(a45, a67));
    }

    __device__ __forceinline__ void reduce_quads() {
        auto r4 = [](float v) -> float {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            return v;
        };
        v0 = r4(v0); v1 = r4(v1); v2 = r4(v2); v3 = r4(v3);
        v4 = r4(v4); v5 = r4(v5); v6 = r4(v6); v7 = r4(v7);
    }

    __device__ __forceinline__ void mma_rc(std::uint32_t a0, std::uint32_t a1,
                                           std::uint32_t b0, std::uint32_t b1) {
        gdp_mma_m8n8k4_rc(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
    }

    __device__ __forceinline__ void mma_rr(std::uint32_t a0, std::uint32_t a1,
                                           std::uint32_t b0, std::uint32_t b1) {
        gdp_mma_m8n8k4_rr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
    }

    __device__ __forceinline__ void mma_cr(std::uint32_t a0, std::uint32_t a1,
                                           std::uint32_t b0, std::uint32_t b1) {
        gdp_mma_m8n8k4_cr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
    }
};

static __device__ __forceinline__ half2 gdp_clamp_f2h2(float a, float b) {
    return __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f),
                             fminf(fmaxf(b, -65504.0f), 65504.0f));
}

static __device__ __forceinline__ float gdp_warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    }
    return v;
}

static __device__ __forceinline__ void gdp_decode_lower_tri21(std::int32_t id,
                                                              std::int32_t& it,
                                                              std::int32_t& jt) {
    if (id < 1) { it = 0; jt = id; }
    else if (id < 3) { it = 1; jt = id - 1; }
    else if (id < 6) { it = 2; jt = id - 3; }
    else if (id < 10) { it = 3; jt = id - 6; }
    else if (id < 15) { it = 4; jt = id - 10; }
    else { it = 5; jt = id - 15; }
}

// ============================================================================
// Stage 1: Parallel WY Prep Kernel (C = 16 tokens -> M = 48 sub-steps)
// Grid = (group_chunks, G::heads), Block = 128 threads (4 warps).
// SMEM = 28,288 B (~27.6 KiB, 3 CTAs/SM w/ MaxShared), regs <= 96, lmem == 0B.
// ============================================================================

struct __align__(16) GdpPrepSmem {
    union {
        __half s_k[48][136];    // 13,056 B (L2-normalized K, alive through W GEMM)
        __half s_v[48][72];     //  6,912 B (loaded after W GEMM for U GEMM)
    } kv;
    union {
        __half s_q[16][136];    //  4,352 B (L2-normalized Q)
        __half s_twu[48][56];   //  5,376 B (FP16 T_w then T_u for W & U GEMMs)
        float s_tmp[32][17];    //  2,176 B (odd stride 17 for 48x48 block inv)
    } aux;
    float s_T[48][49];          //  9,408 B (odd stride 49 = 0 bank conflicts)
    float s_gamma[16];          //     64 B
    float s_beta[48];           //    192 B
    float s_bexp[48];           //    192 B -> Total = 28,288 B (~27.6 KiB)
};
static_assert(sizeof(GdpPrepSmem) <= 32768u, "GdpPrepSmem <= 32 KiB");

template <class G>
__global__ __launch_bounds__(128, 2) void gdp_chunk_wy_prep_kernel(
    Delta d, Weight a_log, Weight dt, __half* __restrict__ w_out,
    __half* __restrict__ u_out, __half* __restrict__ k_rev_out,
    __half* __restrict__ q_exp_out, __half* __restrict__ m_qk_out,
    float* __restrict__ g_end_out, int n, int c_base, int group_chunks) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ == 700)
    constexpr int heads = G::heads;
    __shared__ alignas(16) std::uint32_t sm_raw[(sizeof(GdpPrepSmem) + 3u) / 4u];
    auto& sm = *reinterpret_cast<GdpPrepSmem*>(sm_raw);

    const std::int32_t c_loc = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t vh    = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t chunk_off = (c_base + c_loc) * 16;
    if (chunk_off >= n) { return; }

    const std::int32_t chunk_len = min(16, n - chunk_off);
    const std::int32_t M         = chunk_len * 3;

    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    const std::int32_t quad = (lane >> 2) & 3;
    const std::int32_t qid  = warp * 4 + quad;

    const std::int64_t out_chunk = static_cast<std::int64_t>(vh) * group_chunks + c_loc;

    // 1. Exact FP32 cumulative log-decay Gamma[0..15] and beta[0..47].
    if (warp == 0) {
        const float neg_exp_a = -expf(get(a_log, vh));
        const float dt_b      = get(dt, vh);
        float g_t             = 0.0f;
        if (lane < chunk_len) {
            const float d_raw = get(d.decay, (chunk_off + lane) * heads + vh);
            const float x     = d_raw + dt_b;
            const float sp    = (x > 20.0f) ? x : log1pf(expf(x));
            g_t               = neg_exp_a * sp;
            if constexpr (G::decay_floor != 0.f) {
                g_t = fmaxf(g_t, G::decay_floor);
            }
        }
        float g_cum = g_t;
#pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            const float prev = __shfl_up_sync(0xFFFFFFFFu, g_cum, s);
            if (lane >= s) { g_cum += prev; }
        }
        if (lane < 16) { sm.s_gamma[lane] = g_cum; }
        if (lane == 15) { g_end_out[out_chunk] = expf(g_cum); }
    } else if (warp == 1) {
        const std::int32_t t = lane / 3;
        const std::int32_t r = lane - t * 3;
        sm.s_beta[lane] =
            (t < chunk_len)
                ? sigmoid(get(d.beta, ((chunk_off + t) * heads + vh) * 3 + r))
                : 0.0f;
    } else if (warp == 2 && lane < 16) {
        const std::int32_t idx = 32 + lane;
        const std::int32_t t   = idx / 3;
        const std::int32_t r   = idx - t * 3;
        sm.s_beta[idx] =
            (t < chunk_len)
                ? sigmoid(get(d.beta, ((chunk_off + t) * heads + vh) * 3 + r))
                : 0.0f;
    }

    // 2. Load BF16 Q[16, 128] & K[48, 128], L2-normalize in FP32, store as FP16 in SMEM.
    for (std::int32_t t = warp; t < 16; t += 4) {
        uint2 out_q = make_uint2(0u, 0u);
        if (t < chunk_len) {
            const B* qp =
                d.q + (static_cast<std::int64_t>(chunk_off + t) * heads + vh) * 128;
            const uint2 qb   = __ldg(reinterpret_cast<const uint2*>(qp) + lane);
            const float2 q01 = pair_of(qb.x);
            const float2 q23 = pair_of(qb.y);
            const float q_sq = warp_sum(
                fmaf(q01.x, q01.x, fmaf(q01.y, q01.y, fmaf(q23.x, q23.x, q23.y * q23.y))));
            const float q_sc = rsqrtf(q_sq + 1e-6f);
            const half2 h01  = __floats2half2_rn(q01.x * q_sc, q01.y * q_sc);
            const half2 h23  = __floats2half2_rn(q23.x * q_sc, q23.y * q_sc);
            out_q = make_uint2(*reinterpret_cast<const std::uint32_t*>(&h01),
                               *reinterpret_cast<const std::uint32_t*>(&h23));
        }
        *reinterpret_cast<uint2*>(&sm.aux.s_q[t][lane * 4]) = out_q;
    }

    for (std::int32_t idx = warp; idx < 48; idx += 4) {
        const std::int32_t t = idx / 3;
        const std::int32_t r = idx - t * 3;
        uint2 out_k          = make_uint2(0u, 0u);
        if (t < chunk_len) {
            const B* kp =
                d.k + ((static_cast<std::int64_t>(chunk_off + t) * heads + vh) * 3 + r) * 128;
            const uint2 kb   = __ldg(reinterpret_cast<const uint2*>(kp) + lane);
            const float2 k01 = pair_of(kb.x);
            const float2 k23 = pair_of(kb.y);
            const float k_sq = warp_sum(
                fmaf(k01.x, k01.x, fmaf(k01.y, k01.y, fmaf(k23.x, k23.x, k23.y * k23.y))));
            const float k_inv = rsqrtf(k_sq + 1e-6f);
            const half2 h01   = __floats2half2_rn(k01.x * k_inv, k01.y * k_inv);
            const half2 h23   = __floats2half2_rn(k23.x * k_inv, k23.y * k_inv);
            out_k = make_uint2(*reinterpret_cast<const std::uint32_t*>(&h01),
                               *reinterpret_cast<const std::uint32_t*>(&h23));
        }
        *reinterpret_cast<uint2*>(&sm.kv.s_k[idx][lane * 4]) = out_k;
    }
    __syncthreads();

    // Emit Q_exp[16, 128] and K_rev[48, 128] + precompute s_bexp[0..47].
    if (tid < 48) {
        sm.s_bexp[tid] = (tid < M) ? (sm.s_beta[tid] * expf(sm.s_gamma[tid / 3])) : 0.0f;
    }
    __half* q_exp_chunk = q_exp_out + out_chunk * (16LL * 128LL);
    for (std::int32_t t = warp; t < 16; t += 4) {
        const float sc   = (t < chunk_len) ? expf(sm.s_gamma[t]) : 0.0f;
        const uint2 qv   = *reinterpret_cast<const uint2*>(&sm.aux.s_q[t][lane * 4]);
        const float2 q01 = __half22float2(*reinterpret_cast<const half2*>(&qv.x));
        const float2 q23 = __half22float2(*reinterpret_cast<const half2*>(&qv.y));
        const half2 h01  = __floats2half2_rn(q01.x * sc, q01.y * sc);
        const half2 h23  = __floats2half2_rn(q23.x * sc, q23.y * sc);
        __stcs(reinterpret_cast<uint2*>(q_exp_chunk + t * 128 + lane * 4),
               make_uint2(*reinterpret_cast<const std::uint32_t*>(&h01),
                          *reinterpret_cast<const std::uint32_t*>(&h23)));
    }

    const float gamma_end = sm.s_gamma[15];
    __half* k_rev_chunk   = k_rev_out + out_chunk * (48LL * 128LL);
    for (std::int32_t idx = warp; idx < 48; idx += 4) {
        const std::int32_t t = idx / 3;
        const float sc       = (t < chunk_len) ? expf(gamma_end - sm.s_gamma[t]) : 0.0f;
        const uint2 kv       = *reinterpret_cast<const uint2*>(&sm.kv.s_k[idx][lane * 4]);
        const float2 k01     = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
        const float2 k23     = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
        const half2 h01      = __floats2half2_rn(k01.x * sc, k01.y * sc);
        const half2 h23      = __floats2half2_rn(k23.x * sc, k23.y * sc);
        __stcs(reinterpret_cast<uint2*>(k_rev_chunk + idx * 128 + lane * 4),
               make_uint2(*reinterpret_cast<const std::uint32_t*>(&h01),
                          *reinterpret_cast<const std::uint32_t*>(&h23)));
    }

    // 3A. Causal M_qk[16, 48] = exp(Gamma_t - Gamma_{j/3}) * (Q @ K^T) via HMMA.884.
    const std::int32_t mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const std::int32_t r_e     = ((lane & 16) ? 4 : 0) | (lane & 1);
    const std::int32_t r_o     = r_e | 2;
    const std::int32_t mma_col = lane & 2;
    const std::int32_t vk      = lane & 3;
    const std::int32_t bn      = (lane & 16) ? 4 : 0;

    if (warp < 3) {
        const std::int32_t qt = qid / 6;
        const std::int32_t kt = qid - qt * 6;
        GdpMma8x8 qk;
        qk.zero();
#pragma unroll
        for (std::int32_t k_off = 0; k_off < 128; k_off += 8) {
            const uint4 qa = *reinterpret_cast<const uint4*>(&sm.aux.s_q[qt * 8 + mma_row][k_off]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&sm.kv.s_k[kt * 8 + mma_row][k_off]);
            qk.mma_rc(qa.x, qa.y, kb.x, kb.y);
            qk.mma_rc(qa.z, qa.w, kb.z, kb.w);
        }
        const std::int32_t r0 = qt * 8 + r_e;
        const std::int32_t r2 = qt * 8 + r_o;
        const std::int32_t cb = kt * 8 + mma_col;
        auto eval_mqk = [&](std::int32_t rr, std::int32_t cc, float val) -> float {
            if (rr < chunk_len && cc < M && cc <= 3 * rr + 2) {
                return val * expf(sm.s_gamma[rr] - sm.s_gamma[cc / 3]);
            }
            return 0.0f;
        };
        __half* mqk_chunk = m_qk_out + out_chunk * (16LL * 48LL);
        *reinterpret_cast<half2*>(mqk_chunk + r0 * 48 + cb + 0) =
            gdp_clamp_f2h2(eval_mqk(r0, cb + 0, qk.v0), eval_mqk(r0, cb + 1, qk.v1));
        *reinterpret_cast<half2*>(mqk_chunk + r2 * 48 + cb + 0) =
            gdp_clamp_f2h2(eval_mqk(r2, cb + 0, qk.v2), eval_mqk(r2, cb + 1, qk.v3));
        *reinterpret_cast<half2*>(mqk_chunk + r0 * 48 + cb + 4) =
            gdp_clamp_f2h2(eval_mqk(r0, cb + 4, qk.v4), eval_mqk(r0, cb + 5, qk.v5));
        *reinterpret_cast<half2*>(mqk_chunk + r2 * 48 + cb + 4) =
            gdp_clamp_f2h2(eval_mqk(r2, cb + 4, qk.v6), eval_mqk(r2, cb + 5, qk.v7));
    }

    // 3B. Strictly-lower -A[48, 48] (+ unit diagonal) into sm.s_T[48][49].
#pragma unroll
    for (std::int32_t pass = 0; pass < 2; ++pass) {
        const std::int32_t tile_id = pass * 16 + qid;
        if (pass == 1 && warp >= 2) { break; }
        const std::int32_t safe_id = (tile_id < 21) ? tile_id : 0;
        std::int32_t it = 0, jt = 0;
        gdp_decode_lower_tri21(safe_id, it, jt);
        GdpMma8x8 kk;
        kk.zero();
#pragma unroll
        for (std::int32_t k_off = 0; k_off < 128; k_off += 8) {
            const uint4 ka = *reinterpret_cast<const uint4*>(&sm.kv.s_k[it * 8 + mma_row][k_off]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&sm.kv.s_k[jt * 8 + mma_row][k_off]);
            kk.mma_rc(ka.x, ka.y, kb.x, kb.y);
            kk.mma_rc(ka.z, ka.w, kb.z, kb.w);
        }
        if (tile_id < 21) {
            const std::int32_t r0 = it * 8 + r_e;
            const std::int32_t r2 = it * 8 + r_o;
            const std::int32_t cb = jt * 8 + mma_col;
            const float br0       = sm.s_beta[r0];
            const float br2       = sm.s_beta[r2];
            const float gr0       = sm.s_gamma[r0 / 3];
            const float gr2       = sm.s_gamma[r2 / 3];
            auto init_t = [&](std::int32_t rr, std::int32_t cc, float br, float gr,
                              float dot) -> float {
                if (rr == cc) { return 1.0f; }
                if (rr > cc && rr < M && cc < M) {
                    return -br * expf(gr - sm.s_gamma[cc / 3]) * dot;
                }
                return 0.0f;
            };
            sm.s_T[r0][cb + 0] = init_t(r0, cb + 0, br0, gr0, kk.v0);
            sm.s_T[r0][cb + 1] = init_t(r0, cb + 1, br0, gr0, kk.v1);
            sm.s_T[r2][cb + 0] = init_t(r2, cb + 0, br2, gr2, kk.v2);
            sm.s_T[r2][cb + 1] = init_t(r2, cb + 1, br2, gr2, kk.v3);
            sm.s_T[r0][cb + 4] = init_t(r0, cb + 4, br0, gr0, kk.v4);
            sm.s_T[r0][cb + 5] = init_t(r0, cb + 5, br0, gr0, kk.v5);
            sm.s_T[r2][cb + 4] = init_t(r2, cb + 4, br2, gr2, kk.v6);
            sm.s_T[r2][cb + 5] = init_t(r2, cb + 5, br2, gr2, kk.v7);
        }
    }
    __syncthreads();

    // 4. Exact 48x48 unit-lower triangular inversion T = (I + A)^{-1}.
    if (warp < 3) {
        const std::int32_t base = warp * 16;
        for (std::int32_t i = 1; i < 16; ++i) {
            const std::int32_t r = base + i;
            const float a_rc     = (lane < i) ? sm.s_T[r][base + lane] : 0.0f;
            float sum            = a_rc;
            for (std::int32_t m = 1; m < i; ++m) {
                const float nl = __shfl_sync(0xFFFFFFFFu, a_rc, m);
                if (lane < m) { sum = fmaf(nl, sm.s_T[base + m][base + lane], sum); }
            }
            if (lane < i) { sm.s_T[r][base + lane] = sum; }
            __syncwarp(0xFFFFFFFFu);
        }
    }
    __syncthreads();

    const std::int32_t inv_r0 = tid >> 4;
    const std::int32_t inv_c  = tid & 15;
    {
#pragma unroll
        for (std::int32_t half_r = 0; half_r < 2; ++half_r) {
            const std::int32_t r = inv_r0 + half_r * 8;
            float p10            = sm.s_T[16 + r][inv_c];
            float p21            = sm.s_T[32 + r][16 + inv_c];
            for (std::int32_t m = inv_c + 1; m < 16; ++m) {
                p10 = fmaf(sm.s_T[16 + r][m], sm.s_T[m][inv_c], p10);
                p21 = fmaf(sm.s_T[32 + r][16 + m], sm.s_T[16 + m][16 + inv_c], p21);
            }
            sm.aux.s_tmp[r][inv_c]      = p10;
            sm.aux.s_tmp[16 + r][inv_c] = p21;
        }
        __syncthreads();
#pragma unroll
        for (std::int32_t half_r = 0; half_r < 2; ++half_r) {
            const std::int32_t r = inv_r0 + half_r * 8;
            float t10            = sm.aux.s_tmp[r][inv_c];
            float t21            = sm.aux.s_tmp[16 + r][inv_c];
            for (std::int32_t m = 0; m < r; ++m) {
                t10 = fmaf(sm.s_T[16 + r][16 + m], sm.aux.s_tmp[m][inv_c], t10);
                t21 = fmaf(sm.s_T[32 + r][32 + m], sm.aux.s_tmp[16 + m][inv_c], t21);
            }
            sm.s_T[16 + r][inv_c]      = t10;
            sm.s_T[32 + r][16 + inv_c] = t21;
        }
        __syncthreads();
#pragma unroll
        for (std::int32_t half_r = 0; half_r < 2; ++half_r) {
            const std::int32_t r = inv_r0 + half_r * 8;
            float p20            = sm.s_T[32 + r][inv_c];
            for (std::int32_t m = inv_c + 1; m < 16; ++m) {
                p20 = fmaf(sm.s_T[32 + r][m], sm.s_T[m][inv_c], p20);
            }
            sm.aux.s_tmp[16 + r][inv_c] = p20;
        }
        __syncthreads();
#pragma unroll
        for (std::int32_t half_r = 0; half_r < 2; ++half_r) {
            const std::int32_t r = inv_r0 + half_r * 8;
            float t20            = sm.aux.s_tmp[16 + r][inv_c];
            for (std::int32_t m = 0; m < r; ++m) {
                t20 = fmaf(sm.s_T[32 + r][32 + m], sm.aux.s_tmp[16 + m][inv_c], t20);
            }
            for (std::int32_t m = 0; m < 16; ++m) {
                t20 = fmaf(sm.s_T[32 + r][16 + m], sm.aux.s_tmp[m][inv_c], t20);
            }
            sm.s_T[32 + r][inv_c] = t20;
        }
        __syncthreads();
    }

    // 5A. T_w = T * diag(beta * exp(Gamma)), W[48, 128] = T_w @ K via HMMA.884.
    for (std::int32_t idx = tid; idx < 48 * 48; idx += 128) {
        const std::int32_t r = idx / 48;
        const std::int32_t c = idx - r * 48;
        float v              = (r >= c && r < M && c < M) ? (sm.s_T[r][c] * sm.s_bexp[c]) : 0.0f;
        v                    = fminf(fmaxf(v, -65504.0f), 65504.0f);
        sm.aux.s_twu[r][c]   = __float2half_rn(v);
    }
    __syncthreads();

    __half* w_chunk = w_out + out_chunk * (48LL * 128LL);
    for (std::int32_t it = 0; it < 6; ++it) {
        const std::int32_t kt    = qid;
        const std::int32_t m_lim = (it + 1) * 8;
        GdpMma8x8 acc;
        acc.zero();
        for (std::int32_t m_off = 0; m_off < m_lim; m_off += 4) {
            const uint2 ta =
                *reinterpret_cast<const uint2*>(&sm.aux.s_twu[it * 8 + mma_row][m_off]);
            const uint2 kb =
                *reinterpret_cast<const uint2*>(&sm.kv.s_k[m_off + vk][kt * 8 + bn]);
            acc.mma_rr(ta.x, ta.y, kb.x, kb.y);
        }
        const std::int32_t r0 = it * 8 + r_e;
        const std::int32_t r2 = it * 8 + r_o;
        const std::int32_t cb = kt * 8 + mma_col;
        *reinterpret_cast<half2*>(w_chunk + r0 * 128 + cb + 0) = gdp_clamp_f2h2(acc.v0, acc.v1);
        *reinterpret_cast<half2*>(w_chunk + r2 * 128 + cb + 0) = gdp_clamp_f2h2(acc.v2, acc.v3);
        *reinterpret_cast<half2*>(w_chunk + r0 * 128 + cb + 4) = gdp_clamp_f2h2(acc.v4, acc.v5);
        *reinterpret_cast<half2*>(w_chunk + r2 * 128 + cb + 4) = gdp_clamp_f2h2(acc.v6, acc.v7);
    }
    __syncthreads();

    // 5B. Load BF16 V[48, 64] -> clamped FP16 in SMEM + form T_u = T * diag(beta),
    //     compute U[48, 64] = T_u @ V via HMMA.884.
    for (std::int32_t idx = tid; idx < 48 * 16; idx += 128) {
        const std::int32_t row = idx >> 4;
        const std::int32_t c4  = (idx & 15) << 2;
        const std::int32_t t   = row / 3;
        const std::int32_t r   = row - t * 3;
        uint2 vv               = make_uint2(0u, 0u);
        if (t < chunk_len) {
            const B* vp =
                d.v + ((static_cast<std::int64_t>(chunk_off + t) * heads + vh) * 3 + r) * 64 + c4;
            const uint2 vb   = __ldg(reinterpret_cast<const uint2*>(vp));
            const float2 v01 = pair_of(vb.x);
            const float2 v23 = pair_of(vb.y);
            const half2 h01  = gdp_clamp_f2h2(v01.x, v01.y);
            const half2 h23  = gdp_clamp_f2h2(v23.x, v23.y);
            vv = make_uint2(*reinterpret_cast<const std::uint32_t*>(&h01),
                            *reinterpret_cast<const std::uint32_t*>(&h23));
        }
        *reinterpret_cast<uint2*>(&sm.kv.s_v[row][c4]) = vv;
    }
    for (std::int32_t idx = tid; idx < 48 * 48; idx += 128) {
        const std::int32_t r = idx / 48;
        const std::int32_t c = idx - r * 48;
        float v              = (r >= c && r < M && c < M) ? (sm.s_T[r][c] * sm.s_beta[c]) : 0.0f;
        v                    = fminf(fmaxf(v, -65504.0f), 65504.0f);
        sm.aux.s_twu[r][c]   = __float2half_rn(v);
    }
    __syncthreads();

    __half* u_chunk = u_out + out_chunk * (48LL * 64LL);
    for (std::int32_t pass = 0; pass < 3; ++pass) {
        const std::int32_t it    = pass * 2 + (qid >> 3);
        const std::int32_t vt    = qid & 7;
        const std::int32_t m_lim = (it + 1) * 8;
        GdpMma8x8 acc;
        acc.zero();
        for (std::int32_t m_off = 0; m_off < m_lim; m_off += 4) {
            const uint2 ta =
                *reinterpret_cast<const uint2*>(&sm.aux.s_twu[it * 8 + mma_row][m_off]);
            const uint2 vb =
                *reinterpret_cast<const uint2*>(&sm.kv.s_v[m_off + vk][vt * 8 + bn]);
            acc.mma_rr(ta.x, ta.y, vb.x, vb.y);
        }
        const std::int32_t r0 = it * 8 + r_e;
        const std::int32_t r2 = it * 8 + r_o;
        const std::int32_t cb = vt * 8 + mma_col;
        *reinterpret_cast<half2*>(u_chunk + r0 * 64 + cb + 0) = gdp_clamp_f2h2(acc.v0, acc.v1);
        *reinterpret_cast<half2*>(u_chunk + r2 * 64 + cb + 0) = gdp_clamp_f2h2(acc.v2, acc.v3);
        *reinterpret_cast<half2*>(u_chunk + r0 * 64 + cb + 4) = gdp_clamp_f2h2(acc.v4, acc.v5);
        *reinterpret_cast<half2*>(u_chunk + r2 * 64 + cb + 4) = gdp_clamp_f2h2(acc.v6, acc.v7);
    }
#else
    (void)d; (void)a_log; (void)dt; (void)w_out; (void)u_out; (void)k_rev_out;
    (void)q_exp_out; (void)m_qk_out; (void)g_end_out; (void)n; (void)c_base; (void)group_chunks;
#endif
}

// ============================================================================
// Stage 2: HMMA.884 Chunk-Recurrent State Update & BF16 Output Readout (BV = 8)
// Grid = (G::heads * 8), Block = 256 threads (8 warps).
// SMEM = 41,632 B (~40.7 KiB, 2 CTAs/SM w/ MaxShared), regs <= 128, lmem == 0B.
// ============================================================================

struct __align__(16) GdpRecurrentSmem {
    __half s_w[48][136];      // 13,056 B
    __half s_krev[48][160];   // 15,360 B
    __half s_qexp[16][136];   //  4,352 B
    __half s_s[8][136];       //  2,176 B
    __half s_mqk[16][56];     //  1,792 B
    __half s_u[48][8];        //    768 B
    float s_vnew_f32[48][8];  //  1,536 B
    __half s_vnew[48][16];    //  1,536 B
    float s_o_inter[16][8];   //    512 B
    float s_o_intra[16][8];   //    512 B
    float s_max[8];           //     32 B -> Total = 41,632 B (~40.7 KiB)
};
static_assert(sizeof(GdpRecurrentSmem) <= 48u * 1024u,
              "two GdpRecurrentSmem fit the 96 KiB of an SM");

template <class G>
__global__ __launch_bounds__(256, 2) void gdp_chunk_recurrent_kernel(
    const __half* __restrict__ w_buf, const __half* __restrict__ u_buf,
    const __half* __restrict__ k_rev_buf, const __half* __restrict__ q_exp_buf,
    const __half* __restrict__ m_qk_buf, const float* __restrict__ g_end_buf,
    float* __restrict__ ssm_state, B* __restrict__ output, int n, int c_base,
    int group_chunks) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ == 700)
    constexpr int heads = G::heads;
    __shared__ alignas(16) std::uint32_t sm_raw[(sizeof(GdpRecurrentSmem) + 3u) / 4u];
    auto& sm = *reinterpret_cast<GdpRecurrentSmem*>(sm_raw);

    const std::int32_t bx     = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t vh     = bx >> 3;
    const std::int32_t v_base = (bx & 7) * 8;
    if (c_base * 16 >= n) { return; }

    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t warp = tid >> 5;
    const std::int32_t lane = tid & 31;
    const std::int32_t quad = (lane >> 2) & 3;

    const std::int32_t mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
    const std::int32_t r_e     = ((lane & 16) ? 4 : 0) | (lane & 1);
    const std::int32_t r_o     = r_e | 2;
    const std::int32_t c_loc   = lane & 2;
    const std::int32_t vk      = lane & 3;
    const std::int32_t am      = (lane & 16) ? 4 : 0;
    const std::int32_t bn      = am;
    const bool holds_s         = warp < 4;
    const std::int32_t k_base  = (warp & 3) * 32 + quad * 8;
    const std::int32_t sk_col  = k_base + c_loc;

    float* st_tile = ssm_state + (static_cast<std::int64_t>(vh) * 64LL + v_base) * 128LL;

    GdpMma8x8 s;
    s.zero();
    if (holds_s) {
        const float* sr0 = st_tile + static_cast<std::int64_t>(r_e) * 128 + sk_col;
        const float* sr2 = st_tile + static_cast<std::int64_t>(r_o) * 128 + sk_col;
        const float2 a01 = *reinterpret_cast<const float2*>(sr0 + 0);
        const float2 a45 = *reinterpret_cast<const float2*>(sr0 + 4);
        const float2 a23 = *reinterpret_cast<const float2*>(sr2 + 0);
        const float2 a67 = *reinterpret_cast<const float2*>(sr2 + 4);
        s.v0 = a01.x; s.v1 = a01.y;
        s.v2 = a23.x; s.v3 = a23.y;
        s.v4 = a45.x; s.v5 = a45.y;
        s.v6 = a67.x; s.v7 = a67.y;
    }

    const std::int32_t rem_chunks = (n - c_base * 16 + 15) / 16;
    const std::int32_t n_chunks   = min(group_chunks, rem_chunks);
    const std::int64_t base_slot  = static_cast<std::int64_t>(vh) * group_chunks;

    uint4 in_w0, in_w1, in_w2, in_k0, in_k1, in_k2, in_q, in_um;
    float in_g               = 0.0f;
    const std::int32_t sr    = tid >> 4;
    const std::int32_t sc8   = (tid & 15) << 3;
    const bool has_u         = tid < 48;
    const std::int32_t m_w   = tid - 128;
    const bool has_m         = m_w >= 0 && m_w < 96;
    const std::int32_t mr    = m_w / 6;
    const std::int32_t mc8   = (m_w - mr * 6) * 8;
    auto load_chunk = [&](std::int32_t c_idx) {
        const std::int64_t chunk_slot = base_slot + c_idx;
        const uint4* w =
            reinterpret_cast<const uint4*>(w_buf + chunk_slot * (48LL * 128LL)) + tid;
        const uint4* k =
            reinterpret_cast<const uint4*>(k_rev_buf + chunk_slot * (48LL * 128LL)) + tid;
        const uint4* q =
            reinterpret_cast<const uint4*>(q_exp_buf + chunk_slot * (16LL * 128LL)) + tid;
        const uint4* u =
            reinterpret_cast<const uint4*>(u_buf + chunk_slot * (48LL * 64LL) + tid * 64 + v_base);
        const uint4* m =
            reinterpret_cast<const uint4*>(m_qk_buf + chunk_slot * (16LL * 48LL) + mr * 48 + mc8);
        in_w0 = __ldg(w);
        in_w1 = __ldg(w + 256);
        in_w2 = __ldg(w + 512);
        in_q  = __ldg(q);
        if (has_u || has_m) { in_um = __ldg(has_u ? u : m); }
        in_k0 = __ldg(k);
        in_k1 = __ldg(k + 256);
        in_k2 = __ldg(k + 512);
        in_g  = __ldg(g_end_buf + chunk_slot);
    };
    auto put = [](__half* at, uint4 v) { *reinterpret_cast<uint4*>(at) = v; };
    auto put_wqu = [&]() {
        put(&sm.s_w[sr][sc8], in_w0);
        put(&sm.s_w[sr + 16][sc8], in_w1);
        put(&sm.s_w[sr + 32][sc8], in_w2);
        put(&sm.s_qexp[sr][sc8], in_q);
        if (has_u) { put(&sm.s_u[tid][0], in_um); }
    };
    auto put_km = [&]() {
        put(&sm.s_krev[sr][sc8], in_k0);
        put(&sm.s_krev[sr + 16][sc8], in_k1);
        put(&sm.s_krev[sr + 32][sc8], in_k2);
        if (has_m) { put(&sm.s_mqk[mr][mc8], in_um); }
    };
    load_chunk(0);
    put_wqu();
    put_km();
    float g_end = in_g;

    auto store_tile = [&](float (*to)[8], const GdpMma8x8& acc, float scale) {
        to[r_e][c_loc + 0] = acc.v0 * scale;
        to[r_e][c_loc + 1] = acc.v1 * scale;
        to[r_o][c_loc + 0] = acc.v2 * scale;
        to[r_o][c_loc + 1] = acc.v3 * scale;
        to[r_e][c_loc + 4] = acc.v4 * scale;
        to[r_e][c_loc + 5] = acc.v5 * scale;
        to[r_o][c_loc + 4] = acc.v6 * scale;
        to[r_o][c_loc + 5] = acc.v7 * scale;
    };

    for (std::int32_t c_idx = 0; c_idx < n_chunks; ++c_idx) {
        const std::int32_t chunk_off = (c_base + c_idx) * 16;
        const std::int32_t chunk_len = min(16, n - chunk_off);
        load_chunk(min(c_idx + 1, n_chunks - 1));

        // 1. Dynamic FP16 scaling of S_0.
        if (holds_s) {
            const float w_smax = gdp_warp_reduce_max(s.max_abs());
            if (lane == 0) { sm.s_max[warp] = w_smax; }
        }
        __syncthreads();

        const float s_max =
            fmaxf(fmaxf(sm.s_max[0], sm.s_max[1]), fmaxf(sm.s_max[2], sm.s_max[3]));
        const bool has_s     = (s_max > 1e-30f);
        const float sc_s     = has_s ? (s_max * (1.0f / 64.0f)) : 0.0f;
        const float inv_sc_s = has_s ? (64.0f / s_max) : 0.0f;

        if (holds_s) {
            *reinterpret_cast<half2*>(&sm.s_s[r_e][sk_col + 0]) =
                gdp_clamp_f2h2(s.v0 * inv_sc_s, s.v1 * inv_sc_s);
            *reinterpret_cast<half2*>(&sm.s_s[r_o][sk_col + 0]) =
                gdp_clamp_f2h2(s.v2 * inv_sc_s, s.v3 * inv_sc_s);
            *reinterpret_cast<half2*>(&sm.s_s[r_e][sk_col + 4]) =
                gdp_clamp_f2h2(s.v4 * inv_sc_s, s.v5 * inv_sc_s);
            *reinterpret_cast<half2*>(&sm.s_s[r_o][sk_col + 4]) =
                gdp_clamp_f2h2(s.v6 * inv_sc_s, s.v7 * inv_sc_s);
        }
        __syncthreads();

        // 2. GEMM #1: V_new[48, 8] = U - sc_s * (W @ S^T) and O_inter = sc_s * (Q_exp @ S^T).
        const bool is_v          = warp < 6;
        const __half (*rows)[136] = is_v ? sm.s_w + warp * 8 : sm.s_qexp + (warp - 6) * 8;
        GdpMma8x8 acc;
        acc.zero();
        const std::int32_t k0 = quad * 32;
#pragma unroll
        for (std::int32_t dk = 0; dk < 32; dk += 8) {
            const uint4 wa = *reinterpret_cast<const uint4*>(&rows[mma_row][k0 + dk]);
            const uint4 sb = *reinterpret_cast<const uint4*>(&sm.s_s[mma_row][k0 + dk]);
            acc.mma_rc(wa.x, wa.y, sb.x, sb.y);
            acc.mma_rc(wa.z, wa.w, sb.z, sb.w);
        }
        acc.reduce_quads();
        if (quad == 0) {
            if (is_v) {
                const std::int32_t rr0 = warp * 8 + r_e;
                const std::int32_t rr2 = warp * 8 + r_o;
                const float2 u01 =
                    __half22float2(*reinterpret_cast<const half2*>(&sm.s_u[rr0][c_loc + 0]));
                const float2 u23 =
                    __half22float2(*reinterpret_cast<const half2*>(&sm.s_u[rr2][c_loc + 0]));
                const float2 u45 =
                    __half22float2(*reinterpret_cast<const half2*>(&sm.s_u[rr0][c_loc + 4]));
                const float2 u67 =
                    __half22float2(*reinterpret_cast<const half2*>(&sm.s_u[rr2][c_loc + 4]));
                sm.s_vnew_f32[rr0][c_loc + 0] = fmaf(-sc_s, acc.v0, u01.x);
                sm.s_vnew_f32[rr0][c_loc + 1] = fmaf(-sc_s, acc.v1, u01.y);
                sm.s_vnew_f32[rr2][c_loc + 0] = fmaf(-sc_s, acc.v2, u23.x);
                sm.s_vnew_f32[rr2][c_loc + 1] = fmaf(-sc_s, acc.v3, u23.y);
                sm.s_vnew_f32[rr0][c_loc + 4] = fmaf(-sc_s, acc.v4, u45.x);
                sm.s_vnew_f32[rr0][c_loc + 5] = fmaf(-sc_s, acc.v5, u45.y);
                sm.s_vnew_f32[rr2][c_loc + 4] = fmaf(-sc_s, acc.v6, u67.x);
                sm.s_vnew_f32[rr2][c_loc + 5] = fmaf(-sc_s, acc.v7, u67.y);
            } else {
                store_tile(sm.s_o_inter + (warp - 6) * 8, acc, sc_s);
            }
        }
        __syncthreads();

        // 3. Dynamic FP16 scaling of V_new[48, 8], while staging next chunk's W, Q_exp, U.
        put_wqu();
        const bool two     = tid < 128;
        const float vn0    = sm.s_vnew_f32[tid >> 3][tid & 7];
        const float vn1    = two ? sm.s_vnew_f32[(tid >> 3) + 32][tid & 7] : 0.0f;
        const float w_vmax = gdp_warp_reduce_max(fmaxf(fabsf(vn0), fabsf(vn1)));
        if (lane == 0) { sm.s_max[warp] = w_vmax; }
        __syncthreads();

        const float v_max = fmaxf(
            fmaxf(fmaxf(sm.s_max[0], sm.s_max[1]), fmaxf(sm.s_max[2], sm.s_max[3])),
            fmaxf(fmaxf(sm.s_max[4], sm.s_max[5]), fmaxf(sm.s_max[6], sm.s_max[7])));
        const bool has_v     = (v_max > 1e-30f);
        const float sc_v     = has_v ? (v_max * (1.0f / 64.0f)) : 0.0f;
        const float inv_sc_v = has_v ? (64.0f / v_max) : 0.0f;
        auto to_vh = [&](float v) -> __half {
            return __float2half_rn(fminf(fmaxf(v * inv_sc_v, -65504.0f), 65504.0f));
        };
        sm.s_vnew[tid >> 3][tid & 7] = to_vh(vn0);
        if (two) { sm.s_vnew[(tid >> 3) + 32][tid & 7] = to_vh(vn1); }
        __syncthreads();

        // 4. GEMM #2: S[8, 128] = g_end * S + sc_v * (V_new^T @ K_rev) and O_intra = M_qk @ V_new.
        if (holds_s) {
            s.scale(g_end);
            GdpMma8x8 ds;
            ds.zero();
#pragma unroll
            for (std::int32_t m_off = 0; m_off < 48; m_off += 4) {
                const uint2 va = *reinterpret_cast<const uint2*>(&sm.s_vnew[m_off + vk][am]);
                const uint2 kb =
                    *reinterpret_cast<const uint2*>(&sm.s_krev[m_off + vk][k_base + bn]);
                ds.mma_cr(va.x, va.y, kb.x, kb.y);
            }
            s.fma_add(sc_v, ds);
        } else if (warp < 6) {
            const std::int32_t qt = warp - 4;
            GdpMma8x8 oacc;
            oacc.zero();
            const std::int32_t m0 = quad * 12;
#pragma unroll
            for (std::int32_t dm = 0; dm < 12; dm += 4) {
                const uint2 ma =
                    *reinterpret_cast<const uint2*>(&sm.s_mqk[qt * 8 + mma_row][m0 + dm]);
                const uint2 vb =
                    *reinterpret_cast<const uint2*>(&sm.s_vnew[m0 + dm + vk][bn]);
                oacc.mma_rr(ma.x, ma.y, vb.x, vb.y);
            }
            oacc.reduce_quads();
            if (quad == 0) { store_tile(sm.s_o_intra + qt * 8, oacc, sc_v); }
        }
        __syncthreads();

        // 5. Warps 4..7 write BF16 O[chunk_len, 8].
        if (!holds_s) {
            const std::int32_t t_loc = (tid - 128) >> 3;
            const std::int32_t v_loc = tid & 7;
            if (t_loc < chunk_len) {
                const float o_val =
                    (sm.s_o_inter[t_loc][v_loc] + sm.s_o_intra[t_loc][v_loc]) * kInvSqrt128;
                const std::int64_t tok = static_cast<std::int64_t>(chunk_off + t_loc);
                output[(tok * heads + vh) * 64 + v_base + v_loc] = __float2bfloat16_rn(o_val);
            }
        }

        // 6. Stage next chunk's K_rev and M_qk.
        put_km();
        g_end = in_g;
    }

    // Persist final FP32 state S[v_base..v_base+7, 0..127].
    if (holds_s) {
        float* sr0                          = st_tile + static_cast<std::int64_t>(r_e) * 128 + sk_col;
        float* sr2                          = st_tile + static_cast<std::int64_t>(r_o) * 128 + sk_col;
        *reinterpret_cast<float2*>(sr0 + 0) = make_float2(s.v0, s.v1);
        *reinterpret_cast<float2*>(sr0 + 4) = make_float2(s.v4, s.v5);
        *reinterpret_cast<float2*>(sr2 + 0) = make_float2(s.v2, s.v3);
        *reinterpret_cast<float2*>(sr2 + 4) = make_float2(s.v6, s.v7);
    }
#else
    (void)w_buf; (void)u_buf; (void)k_rev_buf; (void)q_exp_buf; (void)m_qk_buf; (void)g_end_buf;
    (void)ssm_state; (void)output; (void)n; (void)c_base; (void)group_chunks;
#endif
}

template <class G>
inline void ensure_gdp_chunk_max_smem(cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) { return; }
    static std::atomic<std::uint32_t> mask{0u};
    const std::uint32_t bit = 1u << static_cast<std::uint32_t>(dev);
    if ((mask.load(std::memory_order_acquire) & bit) != 0u) { return; }
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) != cudaSuccess || st != cudaStreamCaptureStatusNone) {
        return;
    }
    (void)cudaFuncSetAttribute(gdp_chunk_wy_prep_kernel<G>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(gdp_chunk_recurrent_kernel<G>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    mask.fetch_or(bit, std::memory_order_release);
}

template <class G>
inline bool try_launch_gdp_chunk_prefill(const Layer& l, Delta d, float* state, void* ws_raw,
                                         std::size_t ws_bytes, int n, cudaStream_t stream) {
    if constexpr (!ops::kBuildVolta) {
        (void)l; (void)d; (void)state; (void)ws_raw; (void)ws_bytes; (void)n; (void)stream;
        return false;
    }
    if (!gdp_wy_enabled() || n < 64 || ws_raw == nullptr || ws_bytes < 65536u) { return false; }
    auto aligned = [](const void* p, std::uintptr_t to) {
        return (reinterpret_cast<std::uintptr_t>(p) & (to - 1u)) == 0u;
    };
    if (!aligned(d.q, 8u) || !aligned(d.k, 8u) || !aligned(d.v, 8u) || !aligned(state, 8u)) {
        return false;
    }

    const int max_chunks = wy_ceil_div(n, 16);
    const std::size_t per_chunk = static_cast<std::size_t>(G::heads) * kWyPerSlotBytes;
    const std::size_t usable    = (ws_bytes > 2048u) ? (ws_bytes - 2048u) : 0u;
    if (per_chunk == 0u || usable < per_chunk) { return false; }

    int group_chunks = static_cast<int>(std::min<std::size_t>(
        static_cast<std::size_t>(max_chunks),
        std::min<std::size_t>(usable / per_chunk, static_cast<std::size_t>(kWyMaxGroupChunks))));
    while (group_chunks > 0) {
        const std::size_t n_slots =
            static_cast<std::size_t>(G::heads) * static_cast<std::size_t>(group_chunks);
        const std::size_t need = wy_align256(n_slots * 48u * 128u * sizeof(__half)) +
                                 wy_align256(n_slots * 48u * 64u * sizeof(__half)) +
                                 wy_align256(n_slots * 48u * 128u * sizeof(__half)) +
                                 wy_align256(n_slots * 16u * 128u * sizeof(__half)) +
                                 wy_align256(n_slots * 16u * 48u * sizeof(__half)) +
                                 wy_align256(n_slots * sizeof(float));
        if (need <= ws_bytes) { break; }
        --group_chunks;
    }
    if (group_chunks <= 0) { return false; }

    const std::size_t n_slots =
        static_cast<std::size_t>(G::heads) * static_cast<std::size_t>(group_chunks);
    auto* base       = static_cast<std::uint8_t*>(ws_raw);
    std::size_t off  = 0;
    auto* w_buf      = reinterpret_cast<__half*>(base + off);
    off += wy_align256(n_slots * 48u * 128u * sizeof(__half));
    auto* u_buf      = reinterpret_cast<__half*>(base + off);
    off += wy_align256(n_slots * 48u * 64u * sizeof(__half));
    auto* k_rev_buf  = reinterpret_cast<__half*>(base + off);
    off += wy_align256(n_slots * 48u * 128u * sizeof(__half));
    auto* q_exp_buf  = reinterpret_cast<__half*>(base + off);
    off += wy_align256(n_slots * 16u * 128u * sizeof(__half));
    auto* m_qk_buf   = reinterpret_cast<__half*>(base + off);
    off += wy_align256(n_slots * 16u * 48u * sizeof(__half));
    auto* g_end_buf  = reinterpret_cast<float*>(base + off);

    ensure_gdp_chunk_max_smem<G>(stream);

    for (int c_base = 0; c_base < max_chunks; c_base += group_chunks) {
        const int cur_chunks = std::min(group_chunks, max_chunks - c_base);
        gdp_chunk_wy_prep_kernel<G>
            <<<dim3(static_cast<unsigned>(cur_chunks), static_cast<unsigned>(G::heads)), 128, 0,
               stream>>>(d, l.a_log, l.dt, w_buf, u_buf, k_rev_buf, q_exp_buf, m_qk_buf, g_end_buf,
                         n, c_base, cur_chunks);
        gdp_chunk_recurrent_kernel<G>
            <<<dim3(static_cast<unsigned>(G::heads * 8)), 256, 0, stream>>>(
                w_buf, u_buf, k_rev_buf, q_exp_buf, m_qk_buf, g_end_buf, state, d.out, n, c_base,
                cur_chunks);
    }
    return true;
}

#endif // NINFER_MISTRAL5_GDP_WY_IMPL

#ifdef NINFER_MISTRAL5_GDP_DECODE_IMPL

// ============================================================================
// Single-Launch Fused GDP Decode (Conv K=4 + SiLU + Rank-3 Householder + Gated RMSNorm)
// Ported from 1CatRT gdp_decode.cuh; supports DeltaBatch (1..16 seqs, 1..16 tok/seq),
// optional Trail checkpoints (MTP / lookup verify), and multi-part V-row splitting.
// Block = 512 threads (16 warps, 32 half-warps -> Volta sm_70 ceiling = 128 regs/thread,
// STACK == 0, LOCAL == 0). SMEM = 13,440 B (FullHead) / 12,424 B (split).
// ============================================================================

inline constexpr int kDecDk       = 128;
inline constexpr int kDecDv       = 64;
inline constexpr int kDecRank     = 3;
inline constexpr int kDecKeys     = kDecDk * (1 + kDecRank);            // 512
inline constexpr int kDecVMax     = kDecRank * kDecDv;                  // 192
inline constexpr int kDecChannels = kDecKeys + kDecVMax;                // 704
inline constexpr int kDecTokens   = 4;
inline constexpr int kDecThreads  = 512;
inline constexpr int kDecStreams  = 32;
inline constexpr int kDecMaxHeads = 256;

static_assert(kDecThreads == kDecKeys, "Pass 1A maps one thread per Q/K channel");
static_assert(kDecVMax + kDecTokens * kDecDv <= kDecThreads - 4 * kDecTokens,
              "Pass 1B V-conv, gate, and factor thread ranges must be disjoint");
static_assert(kDecThreads / 32 >= projection_tokens,
              "Epilogue RMSNorm warps must cover projection_tokens in one pass");

static __device__ std::uint32_t g_gdp_decode_rows_done[kDecStreams * kDecMaxHeads];

static __device__ __forceinline__ float gdp_dec_dot4(const float4 s, const float4 k) {
    return fmaf(s.x, k.x, fmaf(s.y, k.y, fmaf(s.z, k.z, s.w * k.w)));
}

static __device__ __forceinline__ float4 gdp_dec_add(float f, const float4 k, const float4 s) {
    return make_float4(fmaf(f, k.x, s.x), fmaf(f, k.y, s.y), fmaf(f, k.z, s.z), fmaf(f, k.w, s.w));
}

static __device__ __forceinline__ float4 gdp_dec_scale(float f, const float4 s) {
    return make_float4(s.x * f, s.y * f, s.z * f, s.w * f);
}

static __device__ __forceinline__ float gdp_dec_sum16(float v) {
    constexpr unsigned kAll = 0xFFFFFFFFu;
    v = (v + __shfl_xor_sync(kAll, v, 8)) +
        (__shfl_xor_sync(kAll, v, 4) + __shfl_xor_sync(kAll, v, 12));
    return (v + __shfl_xor_sync(kAll, v, 2)) +
           (__shfl_xor_sync(kAll, v, 1) + __shfl_xor_sync(kAll, v, 3));
}

struct GdpDecodeParams {
    Delta d;
    Weight q_conv, k_conv, v_conv, a_log, dt, o_norm;
    DeltaBatch batch;
    float* gated; // [total_n, heads * 64] FP32 scratch when !alone
    int row_shift;
    int counters;
};

// Grid: [G::heads, parts, batch.count].
// FullHead == true (parts == 1, rows == 64): each of the 32 half-warps owns 2 rows
// (row and row + 32), reusing SMEM keys/queries across both rows and skipping the
// cross-part atomic barrier.
// FullHead == false (parts in {2, 4, 8}, rows in {32, 16, 8}): each active half-warp
// owns 1 row (row < rows) and synchronizes via the graph-safe mod-64 counter.
template <class G, bool FullHead>
__global__ __launch_bounds__(kDecThreads, 1) void gdp_decode_kernel(const GdpDecodeParams p) {
    constexpr int heads = G::heads;
    constexpr int q_dim = heads * kDecDk;
    constexpr int k_dim = kDecRank * q_dim;
    constexpr int v_dim = kDecRank * heads * kDecDv;
    constexpr int kHalfRowVec4Stride = 32 * (kDecDk / 4); // 1024 float4s = 32 rows of 128 floats

    __shared__ float s_key[kDecTokens][kDecKeys];
    __shared__ float s_val[kDecTokens][kDecRank][kDecDv];
    __shared__ float s_factors[kDecTokens][8];
    __shared__ float s_gate[kDecTokens][kDecDv];
    __shared__ float s_out[FullHead ? kDecTokens : 1][FullHead ? kDecDv : 1];

    const int tid       = static_cast<int>(threadIdx.x);
    const int lane      = tid & 31;
    const int warp      = tid >> 5;
    const int vh        = static_cast<int>(blockIdx.x);
    const int part      = FullHead ? 0 : static_cast<int>(blockIdx.y);
    const int seq       = static_cast<int>(blockIdx.z);
    const int rows      = FullHead ? kDecDv : (1 << p.row_shift);
    const int first_row = FullHead ? 0 : (part * rows);

    const int row_base = p.batch.first[seq];
    const int m        = p.batch.n[seq];
    if (m <= 0) { return; }

    const Trail tr   = p.batch.trail[seq];
    const bool alone = FullHead && (m <= kDecTokens);

    // Half-warp owns one row (or two rows: row and row + 32 when FullHead) of S[vh, ..., 0..127].
    const int a   = lane & 15;
    const int row = warp * 2 + (lane >> 4);
    const std::int64_t state_off =
        (static_cast<std::int64_t>(vh) * kDecDv + first_row + row) * kDecDk + a * 4;
    float* const mine = p.batch.state[seq] + state_off;
    float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = s0;
    float4 s2 = s0, s3 = s0;
    if (FullHead || row < rows) {
        const float4* from = reinterpret_cast<const float4*>(mine);
        s0                 = __ldcs(from);
        s1                 = __ldcs(from + 16);
        if constexpr (FullHead) {
            s2 = __ldcs(from + kHalfRowVec4Stride);
            s3 = __ldcs(from + kHalfRowVec4Stride + 16);
        }
    }

#pragma unroll 1
    for (int at = 0; at < m; at += kDecTokens) {
        const int tokens  = min(kDecTokens, m - at);
        B* const seq_conv = p.batch.conv[seq];

        // Pass 1A: Q (tid 0..127) and K (tid 128..511) causal K=4 conv -> s_key[t][tid].
        {
            const B* ch_x;
            const B* w_base;
            int ch_dim, ch_c, ch_conv_off;
            if (tid < kDecDk) {
                ch_x        = p.d.q;
                w_base      = static_cast<const B*>(p.q_conv);
                ch_dim      = q_dim;
                ch_c        = vh * kDecDk + tid;
                ch_conv_off = 0;
            } else {
                const int k_loc = tid - kDecDk;
                const int r     = k_loc >> 7;
                const int dk    = k_loc & 127;
                ch_x            = p.d.k;
                w_base          = static_cast<const B*>(p.k_conv);
                ch_dim          = k_dim;
                ch_c            = (vh * kDecRank + r) * kDecDk + dk;
                ch_conv_off     = 3 * q_dim;
            }
            const uint2 w4   = __ldg(reinterpret_cast<const uint2*>(w_base) + ch_c);
            const float2 w01 = pair_of(w4.x);
            const float2 w23 = pair_of(w4.y);
            B u_b, v_b, w_b;
            if (at == 0) {
                u_b = seq_conv[ch_conv_off + ch_c];
                v_b = seq_conv[ch_conv_off + ch_dim + ch_c];
                w_b = seq_conv[ch_conv_off + 2 * ch_dim + ch_c];
            } else {
                u_b = ch_x[static_cast<std::int64_t>(row_base + at - 3) * ch_dim + ch_c];
                v_b = ch_x[static_cast<std::int64_t>(row_base + at - 2) * ch_dim + ch_c];
                w_b = ch_x[static_cast<std::int64_t>(row_base + at - 1) * ch_dim + ch_c];
            }
            float x0  = __bfloat162float(u_b);
            float x1  = __bfloat162float(v_b);
            float x2  = __bfloat162float(w_b);
            float* to = &s_key[0][tid];
#pragma unroll 1
            for (int t = 0; t < tokens; ++t, to += kDecKeys) {
                const B z_b = ch_x[static_cast<std::int64_t>(row_base + at + t) * ch_dim + ch_c];
                const float x3 = __bfloat162float(z_b);
                const float acc =
                    fmaf(x0, w01.x, fmaf(x1, w01.y, fmaf(x2, w23.x, x3 * w23.y)));
                *to = bf16_value(acc * sigmoid(acc));
                x0 = x1; x1 = x2; x2 = x3;
                u_b = v_b; v_b = w_b; w_b = z_b;
                if (tr.p && (at + t + 1 < m) && (FullHead || part == 0)) {
                    B* dst =
                        reinterpret_cast<B*>(tr.p + static_cast<std::size_t>(at + t) * tr.stride +
                                             static_cast<std::size_t>(state_values<G>) *
                                                 sizeof(float)) +
                        ch_conv_off;
                    dst[ch_c]              = u_b;
                    dst[ch_c + ch_dim]     = v_b;
                    dst[ch_c + 2 * ch_dim] = w_b;
                }
            }
        }

        // Pass 1B: Three disjoint thread ranges in [0, 512) run in parallel:
        //   - [0, 3 * rows)            (max 0..191): V causal K=4 conv -> s_val[t][r][vr_loc]
        //   - [192, 192 + tokens*rows) (max 192..447): SiLU gate -> s_gate[t][g]
        //   - [496, 512)               (16 threads): decay & beta -> s_factors[t][0..3]
        const int v_channels = kDecRank * rows;
        if (tid < v_channels) {
            const int r               = FullHead ? (tid >> 6) : (tid >> p.row_shift);
            const int vr_loc          = tid & (rows - 1);
            const int vr              = first_row + vr_loc;
            const int ch_c            = (vh * kDecRank + r) * kDecDv + vr;
            constexpr int ch_conv_off = 3 * (q_dim + k_dim);
            const uint2 w4 =
                __ldg(reinterpret_cast<const uint2*>(static_cast<const B*>(p.v_conv)) + ch_c);
            const float2 w01 = pair_of(w4.x);
            const float2 w23 = pair_of(w4.y);
            B u_b, v_b, w_b;
            if (at == 0) {
                u_b = seq_conv[ch_conv_off + ch_c];
                v_b = seq_conv[ch_conv_off + v_dim + ch_c];
                w_b = seq_conv[ch_conv_off + 2 * v_dim + ch_c];
            } else {
                u_b = p.d.v[static_cast<std::int64_t>(row_base + at - 3) * v_dim + ch_c];
                v_b = p.d.v[static_cast<std::int64_t>(row_base + at - 2) * v_dim + ch_c];
                w_b = p.d.v[static_cast<std::int64_t>(row_base + at - 1) * v_dim + ch_c];
            }
            float x0  = __bfloat162float(u_b);
            float x1  = __bfloat162float(v_b);
            float x2  = __bfloat162float(w_b);
            float* to = &s_val[0][r][vr_loc];
#pragma unroll 1
            for (int t = 0; t < tokens; ++t, to += kDecVMax) {
                const B z_b = p.d.v[static_cast<std::int64_t>(row_base + at + t) * v_dim + ch_c];
                const float x3 = __bfloat162float(z_b);
                const float acc =
                    fmaf(x0, w01.x, fmaf(x1, w01.y, fmaf(x2, w23.x, x3 * w23.y)));
                *to = bf16_value(acc * sigmoid(acc));
                x0 = x1; x1 = x2; x2 = x3;
                u_b = v_b; v_b = w_b; w_b = z_b;
                if (tr.p && (at + t + 1 < m)) {
                    B* dst =
                        reinterpret_cast<B*>(tr.p + static_cast<std::size_t>(at + t) * tr.stride +
                                             static_cast<std::size_t>(state_values<G>) *
                                                 sizeof(float)) +
                        ch_conv_off;
                    dst[ch_c]             = u_b;
                    dst[ch_c + v_dim]     = v_b;
                    dst[ch_c + 2 * v_dim] = w_b;
                }
            }
        } else if (tid >= kDecVMax && tid - kDecVMax < tokens * rows) {
            const int i = tid - kDecVMax;
            const int t = FullHead ? (i >> 6) : (i >> p.row_shift);
            const int g = i & (rows - 1);
            const float zv =
                get(p.d.gate, ((row_base + at + t) * heads + vh) * kDecDv + first_row + g);
            s_gate[t][g] = zv * sigmoid(zv);
        } else if (tid >= kDecThreads - 4 * kDecTokens) {
            const int i = tid - (kDecThreads - 4 * kDecTokens);
            const int t = i >> 2, which = i & 3;
            if (t < tokens) {
                const int th = (row_base + at + t) * heads + vh;
                float val_f;
                if (which == 0) {
                    const float neg_exp_a = -expf(get(p.a_log, vh));
                    const float dt_b      = get(p.dt, vh);
                    const float x         = get(p.d.decay, th) + dt_b;
                    float g               = neg_exp_a * (x > 20.f ? x : log1pf(expf(x)));
                    if constexpr (G::decay_floor != 0.f) { g = fmaxf(g, G::decay_floor); }
                    val_f                 = expf(g);
                } else {
                    val_f = sigmoid(get(p.d.beta, th * kDecRank + which - 1));
                }
                s_factors[t][which] = val_f;
            }
        }
        __syncthreads();

        if (row < 4 * tokens) {
            const int t     = row >> 2;
            const int which = row & 3;
            const float4* k = reinterpret_cast<const float4*>(&s_key[t][which * kDecDk]) + a;
            const float4 k0 = k[0], k1 = k[16];
            const float sq = gdp_dec_sum16(gdp_dec_dot4(k0, k0) + gdp_dec_dot4(k1, k1));
            if (a == 0) {
                s_factors[t][which == 0 ? 7 : 3 + which] =
                    (which == 0) ? rsqrtf(static_cast<float>(kDecDk) * (sq + 1e-6f))
                                 : rsqrtf(sq + 1e-6f);
            }
        }
        __syncthreads();

        if (FullHead || warp * 2 < rows) {
#pragma unroll 1
            for (int t = 0; t < tokens; ++t) {
                const float decay = s_factors[t][0];
                s0                = gdp_dec_scale(decay, s0);
                s1                = gdp_dec_scale(decay, s1);
                if constexpr (FullHead) {
                    s2 = gdp_dec_scale(decay, s2);
                    s3 = gdp_dec_scale(decay, s3);
                }
#pragma unroll 1
                for (int r = 0; r < kDecRank; ++r) {
                    const float4* k =
                        reinterpret_cast<const float4*>(&s_key[t][kDecDk * (1 + r)]) + a;
                    const float4 k0   = k[0], k1 = k[16];
                    const float beta  = s_factors[t][1 + r];
                    const float inv   = s_factors[t][4 + r];
                    const float v_val = s_val[t][r][row];
                    const float dot =
                        gdp_dec_sum16(gdp_dec_dot4(s0, k0) + gdp_dec_dot4(s1, k1));
                    const float delta = beta * (v_val - dot * inv) * inv;
                    s0                = gdp_dec_add(delta, k0, s0);
                    s1                = gdp_dec_add(delta, k1, s1);
                    if constexpr (FullHead) {
                        const float v_val1 = s_val[t][r][row + 32];
                        const float dot1 =
                            gdp_dec_sum16(gdp_dec_dot4(s2, k0) + gdp_dec_dot4(s3, k1));
                        const float delta1 = beta * (v_val1 - dot1 * inv) * inv;
                        s2                 = gdp_dec_add(delta1, k0, s2);
                        s3                 = gdp_dec_add(delta1, k1, s3);
                    }
                }
                const float4* q   = reinterpret_cast<const float4*>(&s_key[t][0]) + a;
                const float4 q0   = q[0], q1 = q[16];
                const float q_inv = s_factors[t][7];
                const float o_raw =
                    gdp_dec_sum16(gdp_dec_dot4(s0, q0) + gdp_dec_dot4(s1, q1)) * q_inv;
                const float o = bf16_value(o_raw) * s_gate[t][row];
                float o1      = 0.f;
                if constexpr (FullHead) {
                    const float o_raw1 =
                        gdp_dec_sum16(gdp_dec_dot4(s2, q0) + gdp_dec_dot4(s3, q1)) * q_inv;
                    o1 = bf16_value(o_raw1) * s_gate[t][row + 32];
                }
                if (a == 0) {
                    if constexpr (FullHead) {
                        if (alone) {
                            s_out[t][row]      = o;
                            s_out[t][row + 32] = o1;
                        } else {
                            float* g_dst = p.gated +
                                           (static_cast<std::int64_t>(row_base + at + t) * heads +
                                            vh) *
                                               kDecDv +
                                           row;
                            __stcg(g_dst, o);
                            __stcg(g_dst + 32, o1);
                        }
                    } else {
                        __stcg(p.gated +
                                   (static_cast<std::int64_t>(row_base + at + t) * heads + vh) *
                                       kDecDv +
                                   first_row + row,
                               o);
                    }
                }
                if (tr.p && at + t + 1 < m) {
                    float4* dst = reinterpret_cast<float4*>(
                        reinterpret_cast<float*>(tr.p + static_cast<std::size_t>(at + t) *
                                                            tr.stride) +
                        state_off);
                    __stcs(dst, s0);
                    __stcs(dst + 16, s1);
                    if constexpr (FullHead) {
                        __stcs(dst + kHalfRowVec4Stride, s2);
                        __stcs(dst + kHalfRowVec4Stride + 16, s3);
                    }
                }
                if (at + t == m - 1) {
                    float4* dst = reinterpret_cast<float4*>(mine);
                    __stcs(dst, s0);
                    __stcs(dst + 16, s1);
                    if constexpr (FullHead) {
                        __stcs(dst + kHalfRowVec4Stride, s2);
                        __stcs(dst + kHalfRowVec4Stride + 16, s3);
                    }
                }
            }
        }
        if (at + kDecTokens < m) { __syncthreads(); }
    }

    if (!alone && a == 0 && (FullHead || row < rows)) { __threadfence(); }
    __syncthreads();
    if constexpr (!FullHead) {
        __shared__ int s_last;
        if (tid == 0) {
            const std::uint32_t done = atomicAdd(
                g_gdp_decode_rows_done + p.counters + seq * heads + vh,
                static_cast<std::uint32_t>(rows));
            s_last = ((done + static_cast<std::uint32_t>(rows)) & 63u) == 0u;
        }
        __syncthreads();
        if (!s_last) { return; }
        __threadfence();
    }

#pragma unroll 1
    for (int tok = warp; tok < m; tok += kDecThreads / 32) {
        float2 x;
        if constexpr (FullHead) {
            x = alone
                    ? *reinterpret_cast<const float2*>(&s_out[tok][lane * 2])
                    : __ldcg(reinterpret_cast<const float2*>(
                                 p.gated +
                                 (static_cast<std::int64_t>(row_base + tok) * heads + vh) *
                                     kDecDv) +
                             lane);
        } else {
            x = __ldcg(reinterpret_cast<const float2*>(
                           p.gated +
                           (static_cast<std::int64_t>(row_base + tok) * heads + vh) * kDecDv) +
                       lane);
        }
        const std::uint32_t wb = __ldg(
            reinterpret_cast<const std::uint32_t*>(static_cast<const B*>(p.o_norm) + vh * kDecDv) +
            lane);
        const float2 w  = pair_of(wb);
        const float sq  = warp_sum(fmaf(x.x, x.x, x.y * x.y));
        const float inv = rsqrtf(fmaf(sq, 1.0f / 64.0f, 1e-5f));
        reinterpret_cast<std::uint32_t*>(
            p.d.out + (static_cast<std::int64_t>(row_base + tok) * heads + vh) * kDecDv)[lane] =
            pack((x.x * inv) * w.x, (x.y * inv) * w.y);
    }

    // Surviving last part (or sole part when FullHead) updates all 704 conv history channels.
    B* const seq_conv = p.batch.conv[seq];
#pragma unroll 1
    for (int c = tid; c < kDecChannels; c += kDecThreads) {
        const B* fx;
        int fdim, fc, foff;
        if (c < kDecDk) {
            fx   = p.d.q;
            fdim = q_dim;
            fc   = vh * kDecDk + c;
            foff = 0;
        } else if (c < kDecKeys) {
            const int kl = c - kDecDk;
            fx           = p.d.k;
            fdim         = k_dim;
            fc           = (vh * kDecRank + (kl >> 7)) * kDecDk + (kl & 127);
            foff         = 3 * q_dim;
        } else {
            const int vl = c - kDecKeys;
            fx           = p.d.v;
            fdim         = v_dim;
            fc           = (vh * kDecRank + (vl >> 6)) * kDecDv + (vl & 63);
            foff         = 3 * (q_dim + k_dim);
        }
        B* present      = seq_conv + foff;
        const auto pick = [&](int tok) -> B {
            return tok < 0 ? present[(3 + tok) * fdim + fc]
                           : fx[static_cast<std::int64_t>(row_base + tok) * fdim + fc];
        };
        const B h0             = pick(m - 3);
        const B h1             = pick(m - 2);
        const B h2             = pick(m - 1);
        present[fc]            = h0;
        present[fc + fdim]     = h1;
        present[fc + 2 * fdim] = h2;
    }
}

inline int gdp_decode_counters_of(cudaStream_t stream) {
    static std::atomic<std::uintptr_t> streams[kDecStreams];
    const auto me = reinterpret_cast<std::uintptr_t>(stream);
    if (me <= 2u) { return -1; }
    for (int i = 0; i < kDecStreams; ++i) {
        std::uintptr_t has = streams[i].load(std::memory_order_acquire);
        if (has == 0u && streams[i].compare_exchange_strong(has, me)) { has = me; }
        if (has == me) { return i * kDecMaxHeads; }
    }
    return -1;
}

template <class G>
inline bool try_launch_gdp_decode(const Layer& l, Delta d, const DeltaBatch& batch, int total_n,
                                  void* workspace, std::size_t workspace_bytes,
                                  cudaStream_t stream) {
    if constexpr (!ops::kBuildVolta) {
        (void)l; (void)d; (void)batch; (void)total_n; (void)workspace; (void)workspace_bytes;
        (void)stream;
        return false;
    }
    if (!gdp_fused_decode_enabled() || batch.count <= 0 || batch.count > projection_tokens ||
        total_n <= 0) {
        return false;
    }
    auto aligned = [](const void* p, std::uintptr_t to) {
        return (reinterpret_cast<std::uintptr_t>(p) & (to - 1u)) == 0u;
    };
    if (!aligned(l.q_conv, 8u) || !aligned(l.k_conv, 8u) || !aligned(l.v_conv, 8u) ||
        !aligned(l.o_norm, 4u) || !aligned(d.out, 4u)) {
        return false;
    }
    int max_m = 0;
    for (int i = 0; i < batch.count; ++i) {
        if (batch.n[i] < 0 || batch.n[i] > projection_tokens) { return false; }
        if (batch.n[i] > 0) {
            if (!aligned(batch.state[i], 16u)) { return false; }
            if (batch.trail[i].p &&
                (!aligned(batch.trail[i].p, 16u) || (batch.trail[i].stride & 15u) != 0u)) {
                return false;
            }
        }
        max_m = std::max(max_m, batch.n[i]);
    }
    if (max_m <= 0) { return false; }

    float* gated_ptr             = nullptr;
    const std::size_t gated_need = static_cast<std::size_t>(total_n) * G::heads * kDecDv * sizeof(float);
    if (workspace != nullptr) {
        const auto base = (reinterpret_cast<std::uintptr_t>(workspace) + 15u) & ~std::uintptr_t(15u);
        const std::size_t pad = base - reinterpret_cast<std::uintptr_t>(workspace);
        if (workspace_bytes >= pad + gated_need) {
            gated_ptr = reinterpret_cast<float*>(base);
        }
    }

    const int sms    = ops::detail::current_device_multiprocessors(80);
    const int blocks = batch.count * G::heads;
    int parts        = 8;
    while (parts > 1 && blocks * parts > sms) { parts >>= 1; }
    if (parts == 1 && blocks > sms && total_n >= 84) { parts = 2; }
    const int counters = parts > 1 ? gdp_decode_counters_of(stream) : 0;
    if (counters < 0 || blocks > kDecMaxHeads || gated_ptr == nullptr) { parts = 1; }
    if (parts == 1 && max_m > kDecTokens && gated_ptr == nullptr) { return false; }

    GdpDecodeParams params{};
    params.d         = d;
    params.q_conv    = l.q_conv;
    params.k_conv    = l.k_conv;
    params.v_conv    = l.v_conv;
    params.a_log     = l.a_log;
    params.dt        = l.dt;
    params.o_norm    = l.o_norm;
    params.batch     = batch;
    params.gated     = gated_ptr;
    params.row_shift = parts == 8 ? 3 : (parts == 4 ? 4 : (parts == 2 ? 5 : 6));
    params.counters  = counters;

    const dim3 grid(static_cast<unsigned>(G::heads), static_cast<unsigned>(parts),
                    static_cast<unsigned>(batch.count));
    if (parts == 1) {
        gdp_decode_kernel<G, true><<<grid, kDecThreads, 0, stream>>>(params);
    } else {
        gdp_decode_kernel<G, false><<<grid, kDecThreads, 0, stream>>>(params);
    }
    return true;
}

#endif // NINFER_MISTRAL5_GDP_DECODE_IMPL

} // namespace ninfer::models::mistral5::kernels::sm70
