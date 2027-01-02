#include "models/mistral5/kv_rows.cuh"
#define NINFER_MISTRAL5_GDP_DECODE_IMPL
#include "models/mistral5/gdp_sm70.cuh"
#include "core/arena.h"
#include "core/paged_kv_view.h"
#include "core/sealed_kv.h"
#include "core/tensor.h"
#include "ops/softmax_attention/dense/sealed/sealed_attention.h"
#include "ops/sparse_attention/sealed.h"

#include "core/device_launch.h"
#include "ops/common/device_tier.h"
#include "ops/common/route_order.cuh"
#include "ops/linear/sm70/sm70_gemm.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

template <bool Max = false>
__device__ float reduce(float x) {
    __shared__ float partial[32];
    int tid = threadIdx.x;
    for (int i = 16; i; i >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, x, i);
        x           = Max ? fmaxf(x, other) : x + other;
    }
    if (!(tid & 31)) { partial[tid / 32] = x; }
    __syncthreads();
    x = (tid & 31) < blockDim.x / 32 ? partial[tid & 31] : (Max ? -FLT_MAX : 0.f);
    __syncthreads();
    for (int i = 16; i; i >>= 1) {
        float other = __shfl_xor_sync(0xffffffff, x, i);
        x           = Max ? fmaxf(x, other) : x + other;
    }
    return x;
}

// Four values a load; G::threads threads take the hidden row of a token in kTurns turns (Nano: 256
// threads, three turns of 3072; Flash: 352 threads, four turns of 5632).
template <class G>
constexpr int kTurns = G::hidden / 4 / G::threads;

__device__ __forceinline__ float4 quad(const B* x, int i) {
    const uint2 bits = reinterpret_cast<const uint2*>(x)[i];
    const float2 a = pair_of(bits.x), b = pair_of(bits.y);
    return {a.x, a.y, b.x, b.y};
}

// Both readers of the token embedding load a row before they use any of it, since the table may be
// in host memory (Residency::Mapped).
template <class G>
__global__ void embed_kernel(const int* ids, Weight embedding, float* residual) {
    constexpr int hidden = G::hidden, T = G::threads, turns = kTurns<G>;
    const int t  = blockIdx.x;
    const B* row = static_cast<const B*>(embedding) + std::int64_t(ids[t]) * hidden;
    float4 x[turns];
#pragma unroll
    for (int j = 0; j < turns; ++j) { x[j] = quad(row, j * T + threadIdx.x); }
    auto* out = reinterpret_cast<float4*>(residual + std::int64_t(t) * 3 * hidden) + threadIdx.x;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
#pragma unroll
        for (int j = 0; j < turns; ++j) { out[(s * turns + j) * T] = x[j]; }
    }
}

// One read of a token's streams `v` (Read).
template <class G>
__device__ __forceinline__ void take(const Read& read, const float4 (&v)[3][kTurns<G>],
                                     std::int64_t pos) {
    constexpr int hidden = G::hidden, T = G::threads, turns = kTurns<G>;
    auto* y          = reinterpret_cast<uint2*>(read.out + pos);
    const float w[3] = {sigmoid(get(read.logit, 0)), sigmoid(get(read.logit, 1)),
                        sigmoid(get(read.logit, 2))};
    float4 z[turns];
    float sq = 0;
#pragma unroll
    for (int j = 0; j < turns; ++j) {
        z[j] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const float4 u = v[s][j];
            z[j].x += w[s] * u.x, z[j].y += w[s] * u.y, z[j].z += w[s] * u.z, z[j].w += w[s] * u.w;
        }
        sq += z[j].x * z[j].x + z[j].y * z[j].y + z[j].z * z[j].z + z[j].w * z[j].w;
    }
    const float inv = rsqrtf(reduce(sq) / hidden + 1e-5f);
#pragma unroll
    for (int j = 0; j < turns; ++j) {
        const int i    = j * T + threadIdx.x;
        const float4 g = quad(static_cast<const B*>(read.norm), i);
        y[i]           = {pack(z[j].x * inv * g.x, z[j].y * inv * g.y),
                          pack(z[j].z * inv * g.z, z[j].w * inv * g.w)};
    }
}

// Block t: token t's three streams, written when Writes, then read `Reads` times (connect()).
template <class G, bool Writes, int Reads>
__global__ void __launch_bounds__(G::threads)
    connect_kernel(float* r, Weight write, Weight retain, const B* update, const B* extra,
                   Read first, Read second) {
    constexpr int hidden = G::hidden, T = G::threads, turns = kTurns<G>;
    const std::int64_t pos = std::int64_t(blockIdx.x) * hidden;
    auto* at               = reinterpret_cast<float4*>(r + 3 * pos) + threadIdx.x;
    float4 v[3][turns];
#pragma unroll
    for (int s = 0; s < 3; ++s) {
#pragma unroll
        for (int j = 0; j < turns; ++j) { v[s][j] = at[(s * turns + j) * T]; }
    }
    if constexpr (Writes) {
        float4 x[turns];
#pragma unroll
        for (int j = 0; j < turns; ++j) {
            const int i = j * T + threadIdx.x;
            x[j]        = quad(update + pos, i);
            if (extra) {
                const float4 e = quad(extra + pos, i);
                x[j].x += e.x, x[j].y += e.y, x[j].z += e.z, x[j].w += e.w;
            }
        }
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const float a = 1.f - 0.1f * sigmoid(-get(retain, s)), b = 2.f * sigmoid(get(write, s));
#pragma unroll
            for (int j = 0; j < turns; ++j) {
                // a·u rounds first and b·x fuses into it, whichever product the compiler would
                // fuse.
                const float4 u = v[s][j];
                v[s][j] = {__fmaf_rn(b, x[j].x, __fmul_rn(a, u.x)),
                           __fmaf_rn(b, x[j].y, __fmul_rn(a, u.y)),
                           __fmaf_rn(b, x[j].z, __fmul_rn(a, u.z)),
                           __fmaf_rn(b, x[j].w, __fmul_rn(a, u.w))};
                at[(s * turns + j) * T] = v[s][j];
            }
        }
    }
    if constexpr (Reads > 0) { take<G>(first, v, pos); }
    if constexpr (Reads > 1) { take<G>(second, v, pos); }
}

// Fused P2P ring2 allreduce + residual stream write + 0/1/2 RMSNorm reads.
// Overlaps loading the 3 FP32 residual streams from local HBM2 with PCIe P2P RTT and eliminates
// the intermediate BF16 allreduce buffer write/read and separate connect_kernel launch.
template <class G, int Reads>
__global__ void __launch_bounds__(G::threads)
    p2p_ring2_allreduce_connect_kernel(std::uint64_t* __restrict__ my_in,
                                       std::uint64_t* __restrict__ peer_in,
                                       const float* __restrict__ local_in,
                                       const B* __restrict__ extra_bf16, float* __restrict__ r,
                                       Weight write, Weight retain, Read first, Read second,
                                       const unsigned* __restrict__ tag_ptr, unsigned call_id) {
    if constexpr (G::hidden % 3 == 0 && (kTurns<G> * 4) % 3 == 0) {
        constexpr int hidden = G::hidden, T = G::threads, turns = kTurns<G>;
        constexpr int kTriplesPerThread = (turns * 4) / 3;
        constexpr int kTriplesPerTok    = hidden / 3;
        const int t                     = int(blockIdx.x);
        const int tid                   = int(threadIdx.x);
        const std::int64_t pos          = std::int64_t(t) * hidden;
        const unsigned tag15            = (((*tag_ptr) * 256u + call_id) & 0x7fffu) | 0x8000u;
        const std::size_t off           = std::size_t(call_id & 3u) * kRingStride +
                                std::size_t(t) * kTriplesPerTok;
        std::uint64_t* my_buf           = my_in + off;
        std::uint64_t* peer_buf         = peer_in + off;

        unsigned short lb[turns * 4];
        const auto* lin4 = reinterpret_cast<const float4*>(local_in + pos);
#pragma unroll
        for (int j = 0; j < turns; ++j) {
            const int i = j * T + tid;
            float4 lv   = lin4[i];
            if (extra_bf16) {
                const float4 ex = quad(extra_bf16 + pos, i);
                lv.x += ex.x, lv.y += ex.y, lv.z += ex.z, lv.w += ex.w;
            }
            lb[4 * j + 0] = __bfloat16_as_ushort(__float2bfloat16_rn(lv.x));
            lb[4 * j + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(lv.y));
            lb[4 * j + 2] = __bfloat16_as_ushort(__float2bfloat16_rn(lv.z));
            lb[4 * j + 3] = __bfloat16_as_ushort(__float2bfloat16_rn(lv.w));
        }

#pragma unroll
        for (int m = 0; m < kTriplesPerThread; ++m) {
            const std::uint64_t w = std::uint64_t(lb[3 * m + 0]) |
                                    (std::uint64_t(lb[3 * m + 1]) << 16) |
                                    (std::uint64_t(lb[3 * m + 2]) << 32) |
                                    (std::uint64_t(tag15) << 48);
            *reinterpret_cast<volatile std::uint64_t*>(peer_buf + m * T + tid) = w;
        }

        auto* at = reinterpret_cast<float4*>(r + 3 * pos) + tid;
        float4 v[3][turns];
#pragma unroll
        for (int s = 0; s < 3; ++s) {
#pragma unroll
            for (int j = 0; j < turns; ++j) { v[s][j] = at[(s * turns + j) * T]; }
        }

        float xf[turns * 4];
#pragma unroll
        for (int m = 0; m < kTriplesPerThread; ++m) {
            const long long t0 = clock64();
            std::uint64_t rv;
            for (;;) {
                rv = *reinterpret_cast<const volatile std::uint64_t*>(my_buf + m * T + tid);
                if (unsigned(rv >> 48) == tag15) { break; }
                if (clock64() - t0 > 4000000000LL) { break; }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(128u);
#endif
            }
            *reinterpret_cast<volatile std::uint64_t*>(my_buf + m * T + tid) = 0ULL;
            const float l0 = __bfloat162float(__ushort_as_bfloat16(lb[3 * m + 0]));
            const float l1 = __bfloat162float(__ushort_as_bfloat16(lb[3 * m + 1]));
            const float l2 = __bfloat162float(__ushort_as_bfloat16(lb[3 * m + 2]));
            const float p0 = __bfloat162float(__ushort_as_bfloat16(std::uint16_t(rv)));
            const float p1 = __bfloat162float(__ushort_as_bfloat16(std::uint16_t(rv >> 16)));
            const float p2 = __bfloat162float(__ushort_as_bfloat16(std::uint16_t(rv >> 32)));
            xf[3 * m + 0]  = bf16_value(l0 + p0);
            xf[3 * m + 1]  = bf16_value(l1 + p1);
            xf[3 * m + 2]  = bf16_value(l2 + p2);
        }

#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const float a = 1.f - 0.1f * sigmoid(-get(retain, s)), b = 2.f * sigmoid(get(write, s));
#pragma unroll
            for (int j = 0; j < turns; ++j) {
                const float4 u = v[s][j];
                v[s][j]        = {__fmaf_rn(b, xf[4 * j + 0], __fmul_rn(a, u.x)),
                                  __fmaf_rn(b, xf[4 * j + 1], __fmul_rn(a, u.y)),
                                  __fmaf_rn(b, xf[4 * j + 2], __fmul_rn(a, u.z)),
                                  __fmaf_rn(b, xf[4 * j + 3], __fmul_rn(a, u.w))};
                at[(s * turns + j) * T] = v[s][j];
            }
        }

        if constexpr (Reads > 0) { take<G>(first, v, pos); }
        if constexpr (Reads > 1) { take<G>(second, v, pos); }
    }
}

constexpr int kWiden = 3; // turns of 256 values a block

__global__ void widen_kernel(const B* from, float* to, int count) {
#pragma unroll
    for (int j = 0; j < kWiden; ++j) {
        const int i = (blockIdx.x * kWiden + j) * 256 + threadIdx.x;
        if (i < count) { to[i] = get(from, i); }
    }
}

// One token a block row: a tile's values of its output of `rows`, which `to` starts at.
__global__ void round_kernel(const float* from, B* to, int tile, int rows) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= tile) { return; }
    const std::int64_t t = blockIdx.y;
    to[t * rows + i]     = __float2bfloat16_rn(from[t * tile + i]);
}

// BF16 pairs to FP16 pairs, saturating at +-65504.
__global__ void half_kernel(const unsigned* from, unsigned* to, std::int64_t words) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < words;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        to[i] = ops::detail::sm70::bf16x2_to_f16x2(from[i]);
    }
}

// A wide product's value of row r and token t: FP32, or rounded to BF16 (with optional fused
// clamped relu2 matching activate_kernel bit-for-bit).
struct Store {
    void* y;
    int stride;
    bool fp32;
    bool apply_relu2 = false;

    __device__ void operator()(int r, int t, float v) const {
        const std::int64_t at = std::int64_t(t) * stride + r;
        if (fp32) {
            static_cast<float*>(y)[at] = v;
        } else {
            const float out_v      = apply_relu2 ? relu2(bf16_value(v)) : v;
            static_cast<B*>(y)[at] = __float2bfloat16_rn(out_v);
        }
    }
};

__global__ void activate_kernel(B* x, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { x[i] = __float2bfloat16_rn(relu2(get(x, i))); }
}

// Adapted from 1CatRT (1Cat-vLLM 2.3.0 moe_latent_router.cuh, LicenseRef-MITNC-1.0,
// Copyright (c) 2025-2026 1CatAI): 1-warp-per-token zero-barrier Volta router (4 warps/CTA,
// zero __syncthreads(), zero local-memory spills). Preserves ninfer-alp's exact ops::route_order()
// NaN/-inf semantics, tie-breaking (smaller expert ID wins), ExpertRouteBias bonus, exact
// k=0..routes-1 FP32 weight summation order, id_map remapping, and local_ids filtering.
__device__ __forceinline__ std::uint32_t route_rank_bits(float rank) {
    // ops::route_order() guarantees rank is in [-FLT_MAX, +INFINITY] (no NaN, no -INFINITY).
    // Canonicalize -0.0f -> +0.0f so -0.0f and +0.0f tie-break identically to IEEE float ==.
    unsigned u = __float_as_uint(rank);
    if (u == 0x80000000u) { u = 0u; }
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__device__ __forceinline__ std::uint64_t route_shfl_u64(std::uint64_t v, int mask) {
    const unsigned lo = __shfl_xor_sync(0xffffffffu, static_cast<unsigned>(v), mask);
    const unsigned hi = __shfl_xor_sync(0xffffffffu, static_cast<unsigned>(v >> 32), mask);
    return (static_cast<std::uint64_t>(hi) << 32) | lo;
}

template <class G, int WarpsPerBlock = 4>
__global__ void __launch_bounds__(WarpsPerBlock * 32, 4)
    route_warp_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                      int* __restrict__ ids, float* __restrict__ weights, ExpertRouteBias held,
                      int n, int routes, int* __restrict__ local_ids, int local_first,
                      int local_last, const int* __restrict__ id_map) {
    static_assert(experts % 32 == 0);
    constexpr int kItems = experts / 32;
    __shared__ std::uint64_t s_pool[WarpsPerBlock][32];
    __shared__ int s_ids[WarpsPerBlock][most_selected];

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int t    = int(blockIdx.x) * WarpsPerBlock + warp;
    if (t >= n) { return; }

    const float* lrow   = logits + std::size_t(t) * experts;
    const bool has_held = held.enabled();
    std::uint32_t p[kItems];
    std::uint32_t top = 0u;
#pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int e       = lane + 32 * i;
        const float logit = __ldg(lrow + e);
        const float base  = G::logit_bias ? logit : sigmoid(logit);
        const float bonus = has_held ? expert_route_bonus(held, e) : 0.0f;
        const float rank  = ops::route_order(base + __ldg(bias + e) + bonus);
        p[i]              = route_rank_bits(rank);
        top               = max(top, p[i]);
    }

    // Bit-bisect the 32 per-lane maxima down to the upper 20 bits of the routes-th largest.
    std::uint32_t cut = 0u, among = 0xffffffffu;
    int left = routes;
#pragma unroll
    for (int bit = 31; bit >= 12; --bit) {
        const unsigned ones = among & __ballot_sync(0xffffffffu, ((top >> bit) & 1u) != 0u);
        const int cnt       = __popc(ones);
        if (cnt >= left) {
            among = ones;
            cut |= (1u << bit);
        } else {
            among &= ~ones;
            left -= cnt;
        }
    }
    cut = max(cut, 1u);

    int own = 0;
#pragma unroll
    for (int i = 0; i < kItems; ++i) { own += (p[i] >= cut) ? 1 : 0; }
    int end = own;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, end, off);
        if (lane >= off) { end += prev; }
    }
    const int passed = __shfl_sync(0xffffffffu, end, 31);

    auto make_key = [&](int i) -> std::uint64_t {
        return (static_cast<std::uint64_t>(p[i]) << 32) |
               ~static_cast<std::uint32_t>(lane + 32 * i);
    };

    std::uint64_t* pool = s_pool[warp];
    int* win_ids        = s_ids[warp];
    if (passed >= routes && passed <= 32) {
        int pos = end - own;
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            if (p[i] >= cut) { pool[pos++] = make_key(i); }
        }
        __syncwarp(0xffffffffu);
        if (lane < passed) {
            const std::uint64_t v = pool[lane];
            int above             = 0;
#pragma unroll 4
            for (int j = 0; j < passed; ++j) { above += (pool[j] > v) ? 1 : 0; }
            if (above < routes) { win_ids[above] = int(~static_cast<std::uint32_t>(v)); }
        }
    } else {
#pragma unroll 1
        for (int step = 0; step < routes; ++step) {
            std::uint64_t mine = 0ull;
#pragma unroll
            for (int i = 0; i < kItems; ++i) {
                if (p[i] != 0u) {
                    const std::uint64_t k = make_key(i);
                    if (k > mine) { mine = k; }
                }
            }
            std::uint64_t v = mine;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const std::uint64_t o = route_shfl_u64(v, mask);
                if (o > v) { v = o; }
            }
#pragma unroll
            for (int i = 0; i < kItems; ++i) {
                if (p[i] != 0u && make_key(i) == v) { p[i] = 0u; }
            }
            if (lane == 0) { win_ids[step] = int(~static_cast<std::uint32_t>(v)); }
        }
    }
    __syncwarp(0xffffffffu);

    const int raw_id = (lane < routes) ? win_ids[lane] : 0;
    const float my_p = (lane < routes) ? sigmoid(__ldg(lrow + raw_id)) : 0.0f;
    float sum        = 0.0f;
    for (int k = 0; k < routes; ++k) { sum += __shfl_sync(0xffffffffu, my_p, k); }
    if (lane < routes) {
        const std::size_t out_idx = std::size_t(t) * routes + lane;
        weights[out_idx]          = my_p * (3.16f / fmaxf(sum, FLT_MIN));
        int id                    = id_map ? __ldg(id_map + raw_id) : raw_id;
        ids[out_idx]              = id;
        if (local_ids) {
            local_ids[out_idx] = (id >= local_first && id < local_last) ? (id - local_first) : -1;
        }
    }
}

// Bias changes only the ranking: of the sigmoid of a logit (Nano) or of the logit (Flash). Break
// ties in favor of the smaller expert ID.
template <class G>
__global__ void route_kernel(const float* logits, const float* bias, int* ids, float* weights,
                             ExpertRouteBias held, int routes, int* local_ids, int local_first,
                             int local_last, const int* id_map) {
    int t = blockIdx.x, i = threadIdx.x;
    const float logit = logits[t * experts + i];
    float p           = sigmoid(logit);
    float rank = ops::route_order((G::logit_bias ? logit : p) + bias[i] + expert_route_bonus(held, i));
    __shared__ int best[16];
    __shared__ float prob[most_selected];
    for (int k = 0; k < routes; ++k) {
        float top    = reduce<true>(rank);
        unsigned tie = __ballot_sync(0xffffffff, rank == top);
        if (!(i & 31)) { best[i / 32] = tie ? i + __ffs(tie) - 1 : experts; }
        __syncthreads();
        int id = i < 16 ? best[i] : experts;
        for (int d = 8; d; d >>= 1) { id = min(id, __shfl_xor_sync(0xffffffff, id, d)); }
        if (i == 0) { ids[t * routes + k] = id; }
        __syncthreads();
        if (i == ids[t * routes + k]) {
            prob[k] = p;
            rank    = -INFINITY; // below every expert that is not chosen yet
        }
    }
    __syncthreads();
    if (i < routes) {
        float sum = 0;
        for (int k = 0; k < routes; ++k) { sum += prob[k]; }
        weights[t * routes + i] = prob[i] * (3.16f / fmaxf(sum, FLT_MIN));
        int id                  = ids[t * routes + i];
        if (id_map) {
            id                  = id_map[id];
            ids[t * routes + i] = id;
        }
        if (local_ids) {
            local_ids[t * routes + i] =
                (id >= local_first && id < local_last) ? (id - local_first) : -1;
        }
    }
}

template <class G>
__global__ void combine_kernel(const B* products, const float* weights, Weight norm, B* y,
                               int routes) {
    constexpr int latent = G::latent, turns = latent / 256;
    int t = blockIdx.x;
    float vals[turns], sq = 0.f;
    for (int j = 0; j < turns; ++j) {
        int i   = j * 256 + threadIdx.x;
        float z = 0;
        for (int k = 0; k < routes; ++k) {
            int pair = t * routes + k;
            z += weights[pair] * get(products, pair * latent + i);
        }
        vals[j] = z;
        sq += z * z;
    }
    float inv = rsqrtf(reduce(sq) / latent + 1e-5f);
    for (int j = 0; j < turns; ++j) {
        int i             = j * 256 + threadIdx.x;
        y[t * latent + i] = __float2bfloat16_rn(vals[j] * inv * get(norm, i));
    }
}

// Keep the last three raw projections, independent of prompt chunk boundaries. A block takes 256
// channels of the queries, the keys or the values: a launch for each would cost more than its work.
// `trail` + t * stride: the three rows that token t + 1 convolves with, for every token but the
// last.
template <class G>
__global__ void conv_kernel(Delta d, Weight q_conv, Weight k_conv, Weight v_conv, B* past, int n,
                            B* trail, std::int64_t stride) {
    constexpr int q = G::heads * key, k = 3 * q, v = 3 * G::heads * value;
    static_assert(q % 256 == 0 && v % 256 == 0);
    int c = blockIdx.x * 256 + threadIdx.x, dim = q, before = 0;
    B* x           = d.q;
    Weight weights = q_conv;
    if (c >= q + k) {
        c -= q + k, dim = v, before = 3 * (q + k);
        x       = d.v;
        weights = v_conv;
    } else if (c >= q) {
        c -= q, dim = k, before = 3 * q;
        x       = d.k;
        weights = k_conv;
    }
    past += before + c;
    trail += before + c;
    float u = get(past, 0), v0 = get(past, dim), w = get(past, 2 * dim);
    float a = get(weights, 4 * c), b = get(weights, 4 * c + 1);
    float e = get(weights, 4 * c + 2), f = get(weights, 4 * c + 3);
    for (int t = 0; t < n; ++t) {
        float z        = get(x, t * dim + c);
        float s        = a * u + b * v0 + e * w + f * z;
        x[t * dim + c] = __float2bfloat16_rn(s * sigmoid(s));
        u              = v0;
        v0             = w;
        w              = z;
        B* to = t + 1 < n ? (stride ? trail + t * stride : nullptr) : past;
        if (to) {
            to[0]       = __float2bfloat16_rn(u);
            to[dim]     = __float2bfloat16_rn(v0);
            to[2 * dim] = __float2bfloat16_rn(w);
        }
    }
}

// Each warp owns one complete row of the transition matrix. Decay once per
// token, then apply the three rank-one corrections in checkpoint order.
template <class G>
__global__ void delta_kernel(Delta d, Weight a_log, Weight dt, float* state, int n, Trail trail) {
    constexpr int heads = G::heads;
    int h = blockIdx.y, j = 8 * blockIdx.x + threadIdx.x / 32, lane = threadIdx.x & 31;
    const int at = (h * value + j) * key + lane;
    state += at;
    float s[4];
    for (int i = 0; i < 4; ++i) { s[i] = state[i * 32]; }
    float neg = -expf(get(a_log, h)), bias = get(dt, h);
    for (int t = 0; t < n; ++t) {
        int th      = t * heads + h;
        float a     = get(d.decay, th) + bias;
        float x     = neg * (a > 20.f ? a : log1pf(expf(a)));
        if constexpr (G::decay_floor != 0.f) { x = fmaxf(x, G::decay_floor); }
        float decay = expf(x);
        for (auto& x : s) { x *= decay; }
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            int sub = th * 3 + u;
            float k[4], sq = 0.f, dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                k[i] = get(d.k, sub * key + i * 32 + lane);
                sq += k[i] * k[i];
                dot += s[i] * k[i];
            }
            float inv   = rsqrtf(warp_sum(sq) + 1e-6f);
            float err   = get(d.v, sub * value + j) - warp_sum(dot) * inv;
            float scale = sigmoid(get(d.beta, sub)) * err * inv;
            for (int i = 0; i < 4; ++i) { s[i] += scale * k[i]; }
        }
        float sq = 0.f, dot = 0.f;
        for (int i = 0; i < 4; ++i) {
            float q = get(d.q, th * key + i * 32 + lane);
            sq += q * q;
            dot += q * s[i];
        }
        float z = warp_sum(dot) * rsqrtf(key * (warp_sum(sq) + 1e-6f));
        if (!lane) { d.out[th * value + j] = __float2bfloat16_rn(z); }
        if (trail.p && t + 1 < n) {
            auto* kept = reinterpret_cast<float*>(trail.p + t * trail.stride) + at;
            for (int i = 0; i < 4; ++i) { kept[i * 32] = s[i]; }
        }
    }
    for (int i = 0; i < 4; ++i) { state[i * 32] = s[i]; }
}

template <class G>
__global__ void gate_kernel(B* out, const B* gate, Weight norm) {
    int i     = blockIdx.x * value + threadIdx.x;
    float g   = get(gate, i);
    float x   = get(out, i) * (g * sigmoid(g));
    float inv = rsqrtf(reduce(x * x) / value + 1e-5f);
    out[i]    = __float2bfloat16_rn(x * inv * get(norm, i % (G::heads * value)));
}

__global__ void norm_kernel(const B* x, Weight w, Weight bias, B* y, int dim) {
    int off   = blockIdx.x * dim;
    float sum = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { sum += get(x, off + i); }
    float mean = reduce(sum) / dim, sq = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float z = get(x, off + i) - mean;
        sq += z * z;
    }
    float inv = rsqrtf(reduce(sq) / dim + 1e-6f);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        y[off + i] = __float2bfloat16_rn((get(x, off + i) - mean) * inv * get(w, i) + get(bias, i));
    }
}

// One shared power of two `s` per 128 elements. Round to E4M3 times s: exactly an E4M3 code times
// s, and a BF16 value.
__device__ float round_fp8(float x, float& s) {
    unsigned bits = __float_as_uint(reduce<true>(fabsf(x)) / 448.f);
    s             = __uint_as_float((bits + 0x7fffffU) & 0x7f800000U);
    if (!s) { return 0.f; }
    float z    = fminf(448.f, fabsf(x) / s);
    float step = fmaxf(0x1p-9f, __uint_as_float(__float_as_uint(z) & 0x7f800000U) * .125f);
    return copysignf(nearbyintf(z / step) * step * s, x);
}

// One 128 of a plane of coding C, whose codes and scales begin at `codes` and `scales` (kv_rows.h):
// thread i holds value i; the rk formats' keys turn by H / 8 first (row128.h).
template <Coding C>
__device__ void store_block(float x, unsigned char* codes, unsigned char* scales, bool rotate) {
    if constexpr (C != Coding::Exact) {
        constexpr auto E = engine_coding(C);
        __shared__ float values[128], scratch[128];
        const int i      = threadIdx.x;
        values[i]        = x;
        __syncthreads();
        if (i < 32) {
            float v[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) { v[r] = values[i + 32 * r]; }
            if (rotate) {
                ops::kv_row::hadamard128(v, i);
#pragma unroll
                for (int r = 0; r < 4; ++r) { v[r] *= ops::kv128::kRotatedRowScale; }
            }
            ops::kv_row::encode_block<E, 4>(v, codes, scales, scratch, i);
        }
    }
}

// Block (token, part): parts 0-1 the keys' 128s, 2-3 the values', 4 the index keys, the rest the
// index queries' 128s (one a head), which round in place. Rows of the index keys alone (`Index`)
// leave the rounded keys and values in place, for the sealed store.
template <class G, KvForm F>
__global__ void store_kernel(Attention a, void* cache, const int* position, int shift) {
    int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x;
    if (*position + t + shift < 0) { return; }
    float s = 0.f;
    if (part >= 5) {
        int q      = (t * G::index_heads + part - 5) * 128 + i;
        a.idx_q[q] = __float2bfloat16_rn(round_fp8(get(a.idx_q, q), s));
        return;
    }
    float x = part < 4 ? get(part < 2 ? a.k : a.v, t * 256 + (part % 2) * 128 + i)
                       : (a.idx_k ? get(a.idx_k, t * 128 + i) : 0.f);
    if (part == 4 || a.round_kv) { x = round_fp8(x, s); }
    if constexpr (F == KvForm::Index) {
        if (part < 4) {
            (part < 2 ? a.k : a.v)[t * 256 + (part % 2) * 128 + i] = __float2bfloat16_rn(x);
            return;
        }
    }
    const std::int64_t at = *position + t + shift;
    if constexpr (F == KvForm::Bf16) {
        static_cast<B*>(cache)[at * cache_width + part * 128 + i] = __float2bfloat16_rn(x);
    } else {
        constexpr RowLayout L = row_layout(F);
        constexpr Coding KC = key_coding(F), VC = value_coding(F);
        auto* row           = static_cast<unsigned char*>(cache) + at * L.bytes;
        const int half      = part % 2;
        const Coding c      = part < 2 ? KC : part < 4 ? VC : Coding::Exact;
        if (c == Coding::Exact) {
            const int code  = part < 2 ? 128 * part : part < 4 ? L.values + 128 * half : L.index;
            const int scale = part < 2 ? L.key_scales + part
                                       : part < 4 ? L.value_scales + half : L.index_scale;
            row[code + i] = s ? __nv_cvt_float_to_fp8(x / s, __NV_SATFINITE, __NV_E4M3) : 0;
            if (!i) { row[scale] = static_cast<unsigned char>(__float_as_uint(s) >> 23); }
        } else if (part < 2) {
            store_block<KC>(x, row + half * code_bytes(KC) / 2,
                            row + L.key_scales + half * scale_bytes(KC) / 2, rotated(F));
        } else {
            store_block<VC>(x, row + L.values + half * code_bytes(VC) / 2,
                            row + L.value_scales + half * scale_bytes(VC) / 2, false);
        }
        if (part == 4 && i < L.bytes - L.index_scale - 1) { row[L.index_scale + 1 + i] = 0; }
    }
}

template <class G>
void store(Attention a, void* cache, const int* position, int n, int parts, int shift,
           cudaStream_t stream) {
    if (a.form == KvForm::Index) {
        store_kernel<G, KvForm::Index>
            <<<dim3(n, parts), 128, 0, stream>>>(a, cache, position, shift);
        return;
    }
    with_form(a.form, [&](auto form) {
        store_kernel<G, form()><<<dim3(n, parts), 128, 0, stream>>>(a, cache, position, shift);
    });
}

// Chunk `lane` (values 8 lane .. 8 lane + 7) of a row's keys (Part 0) or values (1), widened to
// FP32: BF16 values, or the codes of the form's coding with their scales (chunk_values).
template <KvForm F, int Part>
__device__ __forceinline__ void widen8(const unsigned char* r, int lane, float (&v)[8]) {
    if constexpr (F == KvForm::Bf16) {
        const uint4 c        = *reinterpret_cast<const uint4*>(r + 2 * (256 * Part + 8 * lane));
        const unsigned w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i]     = __uint_as_float(w[i] << 16);
            v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000U);
        }
    } else {
        constexpr RowLayout L = row_layout(F);
        if constexpr (Part) {
            chunk_values<value_coding(F)>(r + L.values, r + L.value_scales, lane, v);
        } else {
            chunk_values<key_coding(F)>(r, r + L.key_scales, lane, v);
        }
    }
}

// The warp sums of two values a lane, head 0's landing in lanes 0-15 and head 1's in 16-31: each
// lane keeps its half's head before the butterfly of one value, so both sums take warp_sum's order
// with half the shuffles of two warp_sums.
__device__ __forceinline__ float heads_sum(float d0, float d1) {
    const bool up = threadIdx.x & 16;
    float k       = up ? d1 : d0;
    k += __shfl_xor_sync(0xffffffff, up ? d0 : d1, 16);
#pragma unroll
    for (int i = 8; i; i >>= 1) { k += __shfl_xor_sync(0xffffffff, k, i); }
    return k;
}

// Heads a block of attention_kernel: two share each row it widens, and its 16 KiB of weights leave
// room for four blocks on a Turing SM (four heads a block took 40% longer on the Quadro RTX 6000).
constexpr int kHeads = 2;

// Block (token, kHeads heads, piece), for the calls attend_tiles leaves: the piece's
// share of the token's positions, index_top / gridDim.y of them, for heads that share each key and
// value row the block loads and widens. A lane holds eight consecutive dimensions; a warp takes
// every eighth position. One piece writes the rows; more leave their value sums, largest score and
// total in `parts` for merge_kernel. The rk formats' queries turn as their keys did.
template <class G, KvForm F>
__global__ void __launch_bounds__(256) attention_kernel(Attention a, const void* cache,
                                                        const int* position, float* parts) {
    constexpr int H = kHeads, QH = G::query_heads;
    __shared__ float score[H][index_top]; // the turned queries, the weights, the warps' value sums
    __shared__ float warps[8][H];
    constexpr int row_bytes = row_layout(F).bytes;
    const int t = blockIdx.x / (QH / H), head = blockIdx.x % (QH / H) * H, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid / 32;
    const int end = *position + t + 1, count = min(end, index_top);
    const int span = index_top / int(gridDim.y), first = int(blockIdx.y) * span;
    const int last = min(count, first + span);
    const int* top = a.top + t * index_top;
    const auto* base = static_cast<const unsigned char*>(cache);
    float q[H][8], high[H], sum[H], mine = -FLT_MAX;
    if constexpr (rotated(F)) {
        float* turned = &score[0][0]; // [head][256]
        if (warp < 2 * H) {
            float x[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                x[r] = get(a.q,
                           (t * QH + head + warp / 2) * 256 + 128 * (warp % 2) + lane + 32 * r);
            }
            ops::kv_row::hadamard128(x, lane);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                turned[256 * (warp / 2) + 128 * (warp % 2) + lane + 32 * r] =
                    x[r] * ops::kv128::kRotatedQueryScale;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < H; ++h) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { q[h][i] = turned[256 * h + 8 * lane + i]; }
        }
        __syncthreads(); // every warp has its queries before the scores take their place
    } else {
#pragma unroll
        for (int h = 0; h < H; ++h) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[h][i] = get(a.q, (t * QH + head + h) * 256 + 8 * lane + i);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) { high[h] = -FLT_MAX, sum[h] = 0.f; }
    for (int p = first + warp; p < last; p += 8) {
        const unsigned char* r = base + std::int64_t(end > index_top ? top[p] : p) * row_bytes;
        float k[8];
        widen8<F, 0>(r, lane, k);
        float dot[H];
#pragma unroll
        for (int h = 0; h < H; ++h) {
            dot[h] = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) { dot[h] += q[h][i] * k[i]; }
        }
        const float z = heads_sum(dot[0], dot[1]) * (1.f / 16.f);
        if (!(lane % 16)) { score[lane / 16][p - first] = z; }
        mine = fmaxf(mine, z);
    }
    if (!(lane % 16)) { warps[warp][lane / 16] = mine; }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < H; ++h) {
#pragma unroll
        for (int w = 0; w < 8; ++w) { high[h] = fmaxf(high[h], warps[w][h]); }
    }
    __syncthreads(); // every warp has read the maxima
    for (int p = first + tid; p < last; p += 256) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float w    = expf(score[h][p - first] - high[h]);
            score[h][p - first] = w;
            sum[h] += w;
        }
    }
#pragma unroll
    for (int h = 0; h < H; ++h) { sum[h] = warp_sum(sum[h]); }
    if (!lane) {
#pragma unroll
        for (int h = 0; h < H; ++h) { warps[warp][h] = sum[h]; }
    }
    __syncthreads(); // the weights and the warps' totals are in place
#pragma unroll
    for (int h = 0; h < H; ++h) {
        sum[h] = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { sum[h] += warps[w][h]; }
    }
    float acc[H][8] = {};
    for (int p = first + warp; p < last; p += 8) {
        const unsigned char* r = base + std::int64_t(end > index_top ? top[p] : p) * row_bytes;
        float v[8];
        widen8<F, 1>(r, lane, v);
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float w = score[h][p - first];
#pragma unroll
            for (int i = 0; i < 8; ++i) { acc[h][i] += w * v[i]; }
        }
    }
    __syncthreads(); // every warp has read the weights
    float* sums = &score[0][0]; // [warp][head][256]
#pragma unroll
    for (int h = 0; h < H; ++h) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { sums[(warp * H + h) * 256 + 8 * lane + i] = acc[h][i]; }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < H; ++h) {
        float out = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { out += sums[(w * H + h) * 256 + tid]; }
        const int row = t * QH + head + h;
        if (gridDim.y == 1) {
            a.out[row * 256 + tid] = __float2bfloat16_rn(out / sum[h]);
        } else {
            float* part =
                parts + ((t * int(gridDim.y) + int(blockIdx.y)) * QH + head + h) * (256 + 2);
            part[tid] = out;
            if (!tid) { part[256] = high[h], part[257] = sum[h]; }
        }
    }
}

template <class G>
__global__ void pair_kernel(const int* ids, Weight embedding, const B* prior, const B* current,
                            Weight norm_e, Weight norm_h, B* paired) {
    constexpr int hidden = G::hidden, T = G::threads, turns = kTurns<G>;
    int t         = blockIdx.x;
    const B* emb  = static_cast<const B*>(embedding) + std::int64_t(ids ? ids[t] : t) * hidden;
    const B* prev = prior ? (t ? current + (t - 1) * hidden : prior) : current + t * hidden;
    const B* x    = blockIdx.y ? prev : emb;
    const B* norm = static_cast<const B*>(blockIdx.y ? norm_h : norm_e);
    float4 z[turns];
    float sq = 0;
#pragma unroll
    for (int j = 0; j < turns; ++j) { z[j] = quad(x, j * T + threadIdx.x); }
#pragma unroll
    for (int j = 0; j < turns; ++j) {
        sq += z[j].x * z[j].x + z[j].y * z[j].y + z[j].z * z[j].z + z[j].w * z[j].w;
    }
    const float inv = rsqrtf(reduce(sq) / hidden + 1e-5f);
    auto* y         = reinterpret_cast<uint2*>(paired + (2 * t + blockIdx.y) * hidden);
#pragma unroll
    for (int j = 0; j < turns; ++j) {
        const int i    = j * T + threadIdx.x;
        const float4 w = quad(norm, i);
        y[i]           = {pack(z[j].x * inv * w.x, z[j].y * inv * w.y),
                          pack(z[j].z * inv * w.z, z[j].w * inv * w.w)};
    }
}

template <class G>
__global__ void residual_kernel(const B* residual, const B* a, const B* b, Weight norm, B* sum,
                                B* out) {
    constexpr int hidden = G::hidden;
    static_assert(hidden % 256 == 0);
    const int base = blockIdx.x * hidden;
    float z[hidden / 256], sq = 0;
    for (int j = 0; j < hidden / 256; ++j) {
        int i        = base + j * 256 + threadIdx.x;
        float update = (a ? get(a, i) : 0.f) + (b ? get(b, i) : 0.f);
        z[j]         = get(residual, i) + update;
        sq += z[j] * z[j];
        if (sum) { sum[i] = __float2bfloat16_rn(z[j]); }
    }
    float inv = rsqrtf(reduce(sq) / hidden + 1e-5f);
    for (int j = 0; j < hidden / 256; ++j) {
        int i         = j * 256 + threadIdx.x;
        out[base + i] = __float2bfloat16_rn(z[j] * inv * get(norm, i));
    }
}

} // namespace

template <class G>
void draft_input(const int* ids, Weight embedding, const B* prior, const B* current, Weight norm_e,
                 Weight norm_h, B* paired, int n, cudaStream_t stream) {
    pair_kernel<G><<<dim3(n, 2), G::threads, 0, stream>>>(ids, embedding, prior, current, norm_e,
                                                         norm_h, paired);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void draft_cache(Attention a, void* cache, const int* position, int n, cudaStream_t stream) {
    store<G>(a, cache, position, n, 5, -1, stream);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void residual_norm(const B* residual, const B* a, const B* b, Weight norm, B* sum, B* out, int n,
                   cudaStream_t stream) {
    residual_kernel<G><<<n, 256, 0, stream>>>(residual, a, b, norm, sum, out);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void embed(const int* tokens, Weight embedding, float* streams, int n, cudaStream_t stream) {
    embed_kernel<G><<<n, G::threads, 0, stream>>>(tokens, embedding, streams);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void connect(float* streams, const Write& write, std::initializer_list<Read> reads, int n,
             cudaStream_t stream) {
    const Read* r       = reads.begin();
    const Read first    = reads.size() > 0 ? r[0] : Read{};
    const Read second   = reads.size() > 1 ? r[1] : Read{};
    const Connection* c = write.connection;
    if (reads.size() > 2 || (c && !write.update)) {
        throw std::invalid_argument("mistral5 connect: a write needs its update, at most two reads");
    }
    const auto launch = [&](auto kernel) {
        kernel<<<n, G::threads, 0, stream>>>(streams, c ? c->write : nullptr,
                                             c ? c->retention : nullptr, write.update, write.extra,
                                             first, second);
    };
    switch (reads.size() + (c ? 3 : 0)) {
    case 1: launch(connect_kernel<G, false, 1>); break;
    case 2: launch(connect_kernel<G, false, 2>); break;
    case 3: launch(connect_kernel<G, true, 0>); break;
    case 4: launch(connect_kernel<G, true, 1>); break;
    case 5: launch(connect_kernel<G, true, 2>); break;
    default: return;
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void p2p_ring2_allreduce_connect(std::uint64_t* my_in, std::uint64_t* peer_in,
                                 const float* local_in, const B* extra_bf16, float* streams,
                                 const Connection& write_conn, const Read* reads, int read_count,
                                 int n, const unsigned* tag_ptr, unsigned call_id,
                                 cudaStream_t stream) {
    if (n <= 0) { return; }
    if (read_count < 0 || read_count > 2) {
        throw std::invalid_argument("mistral5 p2p_ring2_allreduce_connect: at most two reads");
    }
    const Read first  = read_count > 0 ? reads[0] : Read{};
    const Read second = read_count > 1 ? reads[1] : Read{};
    const auto launch = [&](auto kernel) {
        kernel<<<n, G::threads, 0, stream>>>(my_in, peer_in, local_in, extra_bf16, streams,
                                             write_conn.write, write_conn.retention, first, second,
                                             tag_ptr, call_id);
    };
    switch (read_count) {
    case 0: launch(p2p_ring2_allreduce_connect_kernel<G, 0>); break;
    case 1: launch(p2p_ring2_allreduce_connect_kernel<G, 1>); break;
    case 2: launch(p2p_ring2_allreduce_connect_kernel<G, 2>); break;
    default: return;
    }
    CUDA_CHECK(cudaGetLastError());
}

void linear_fp32(Weight weights, const B* x, void* y, int stride, int rows, int cols, int n,
                 bool fp32, float* space, cublasHandle_t blas, cudaStream_t stream) {
    const auto widen = [&](const B* from, float* to, int count) {
        constexpr int block = kWiden * 256;
        widen_kernel<<<(count + block - 1) / block, 256, 0, stream>>>(from, to, count);
    };
    const int tokens = std::min(n, product_input / cols);
    const int tile   = std::min({rows, product_weights / cols, product_output / tokens});
    float* inputs    = space + product_weights;
    float* outputs   = inputs + product_input;
    for (int t = 0; t < n; t += tokens) {
        const int m = std::min(tokens, n - t);
        widen(x + std::int64_t(t) * cols, inputs, m * cols);
        for (int r = 0; r < rows; r += tile) {
            const int count = std::min(tile, rows - r);
            widen(static_cast<const B*>(weights) + std::int64_t(r) * cols, space, count * cols);
            const std::int64_t at = std::int64_t(t) * stride + r;
            float* out            = fp32 ? static_cast<float*>(y) + at : outputs;
            const float one = 1.f, zero = 0.f;
            if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, count, m, cols, &one, space, cols,
                            inputs, cols, &zero, out, fp32 ? stride : count) !=
                CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("Mistral 5 Nano: cublasSgemm failed");
            }
            if (!fp32) {
                round_kernel<<<dim3((count + 255) / 256, m), 256, 0, stream>>>(
                    outputs, static_cast<B*>(y) + at, count, stride);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

bool fp16_products() { return ops::detail::sm70::takes_bf16_product(); }

void to_half(B* words, std::int64_t values, cudaStream_t stream) {
    const std::int64_t pairs = values / 2;
    const int blocks         = int(std::min<std::int64_t>((pairs + 255) / 256, 4096));
    auto* in_place           = reinterpret_cast<unsigned*>(words);
    half_kernel<<<blocks, 256, 0, stream>>>(in_place, in_place, pairs);
    CUDA_CHECK(cudaGetLastError());
}

bool linear_fp16_fits_single(int rows, int cols, int n, bool half_weights) {
    namespace sm70              = ops::detail::sm70;
    constexpr std::size_t bytes = std::size_t(product_space) * sizeof(float);
    const std::size_t act_bytes = sm70::activation_bytes(cols, n);
    if (half_weights) {
        const std::size_t min_rows = std::min<std::size_t>(rows, 128);
        return act_bytes + min_rows * std::size_t(n) * sizeof(float) <= bytes;
    }
    return act_bytes + sm70::slab_bytes(rows, cols, n) <= bytes;
}

void convert_activation_fp16(const B* x, int cols, int n, void* space, cudaStream_t stream) {
    ops::detail::sm70::convert_activation(x, cols, n, static_cast<__half*>(space), stream);
}

void linear_fp16(Weight weights, bool half_weights, const B* x, void* y, int stride, int rows,
                 int cols, int n, bool fp32, void* space, cudaStream_t stream, bool relu2,
                 bool x_preconverted) {
    namespace sm70              = ops::detail::sm70;
    constexpr std::size_t bytes = std::size_t(product_space) * sizeof(float);
    const std::size_t act_bytes = sm70::activation_bytes(cols, n);
    if (half_weights && act_bytes + std::min<std::size_t>(rows, 128) * std::size_t(n) * sizeof(float) <= bytes) {
        auto* x16  = static_cast<__half*>(space);
        void* rest = static_cast<std::byte*>(space) + act_bytes;
        if (!x_preconverted) { sm70::convert_activation(x, cols, n, x16, stream); }
        const sm70::Saturation saturation{x, sm70::beyond_columns(x16, cols, n), cols};
        const Store store{y, stride, fp32, relu2 && !fp32};
        sm70::product_predecoded(x16, saturation, n, static_cast<const __half*>(weights), rows,
                                 cols, store, rest, bytes - act_bytes, stream);
        return;
    }
    if (!half_weights && act_bytes + sm70::slab_bytes(rows, cols, n) <= bytes) {
        auto* x16     = static_cast<__half*>(space);
        void* rest    = static_cast<std::byte*>(space) + act_bytes;
        const auto* w = static_cast<const unsigned*>(weights);
        const auto half = [&](int row0, int count, __half* to) {
            const std::int64_t words = std::int64_t(count) * cols / 2;
            const int blocks         = int(std::min<std::int64_t>((words + 255) / 256, 4096));
            half_kernel<<<blocks, 256, 0, stream>>>(w + std::int64_t(row0) * cols / 2,
                                                    reinterpret_cast<unsigned*>(to), words);
            CUDA_CHECK(cudaGetLastError());
            return static_cast<const __half*>(to);
        };
        if (!x_preconverted) { sm70::convert_activation(x, cols, n, x16, stream); }
        const sm70::Saturation saturation{x, sm70::beyond_columns(x16, cols, n), cols};
        const Store store{y, stride, fp32, relu2 && !fp32};
        sm70::product(x16, saturation, n, rows, cols, half, store, rest, stream);
        return;
    }
    const std::size_t slab = std::size_t(sm70::slab_rows(rows, cols));
    // A tile of tokens: its FP16 inputs and their flags, a slab of FP16 weights and the slab's FP32
    // products fit in `space`.
    const std::size_t token = std::size_t(cols) * sizeof(__half) + sizeof(std::uint32_t) +
                              slab * sizeof(float);
    int tokens = int(std::min<std::size_t>(
        n, (bytes - (half_weights ? 0 : slab * cols * sizeof(__half)) - 1024) / token));
    while (tokens > 1 &&
           sm70::activation_bytes(cols, tokens) +
                   (half_weights ? std::min<std::size_t>(rows, 128) * std::size_t(tokens) * sizeof(float)
                                 : sm70::slab_bytes(rows, cols, tokens)) >
               bytes) {
        --tokens;
    }
    auto* x16     = static_cast<__half*>(space);
    void* rest    = static_cast<std::byte*>(space) + sm70::activation_bytes(cols, tokens);
    const auto* w = static_cast<const unsigned*>(weights);
    const auto half = [&](int row0, int count, __half* to) {
        if (half_weights) {
            return reinterpret_cast<const __half*>(w + std::int64_t(row0) * cols / 2);
        }
        const std::int64_t words = std::int64_t(count) * cols / 2;
        const int blocks         = int(std::min<std::int64_t>((words + 255) / 256, 4096));
        half_kernel<<<blocks, 256, 0, stream>>>(w + std::int64_t(row0) * cols / 2,
                                                reinterpret_cast<unsigned*>(to), words);
        CUDA_CHECK(cudaGetLastError());
        return static_cast<const __half*>(to);
    };
    for (int t = 0; t < n; t += tokens) {
        const int m  = std::min(tokens, n - t);
        const B* xt  = x + std::int64_t(t) * cols;
        sm70::convert_activation(xt, cols, m, x16, stream);
        const sm70::Saturation saturation{xt, sm70::beyond_columns(x16, cols, m), cols};
        const Store store{static_cast<std::byte*>(y) +
                              std::int64_t(t) * stride * (fp32 ? sizeof(float) : sizeof(B)),
                          stride, fp32, relu2 && !fp32};
        if (half_weights) {
            const std::size_t ab = sm70::activation_bytes(cols, m);
            sm70::product_predecoded(x16, saturation, m, static_cast<const __half*>(weights), rows,
                                     cols, store, static_cast<std::byte*>(space) + ab, bytes - ab,
                                     stream);
        } else {
            sm70::product(x16, saturation, m, rows, cols, half, store, rest, stream);
        }
    }
}

void activate(B* x, int count, cudaStream_t stream) {
    activate_kernel<<<(count + 255) / 256, 256, 0, stream>>>(x, count);
    CUDA_CHECK(cudaGetLastError());
}

bool fast_router_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("NINFER_MISTRAL5_FAST_ROUTER");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

template <class G>
void route(const float* logits, Weight bias, int* ids, float* weights, int n, int routes,
           cudaStream_t stream, const ExpertRouteBias& held, int* local_ids, int local_first,
           int local_last, const int* id_map) {
    if (n <= 0) { return; }
    constexpr int kWarpsPerBlock = 4;
    if (fast_router_enabled() && (experts % 32 == 0) && routes > 0 && routes <= most_selected) {
        const int blocks  = (n + kWarpsPerBlock - 1) / kWarpsPerBlock;
        const int threads = (n < kWarpsPerBlock ? n : kWarpsPerBlock) * 32;
        route_warp_kernel<G, kWarpsPerBlock><<<blocks, threads, 0, stream>>>(
            logits, static_cast<const float*>(bias), ids, weights, held, n, routes, local_ids,
            local_first, local_last, id_map);
    } else {
        route_kernel<G><<<n, experts, 0, stream>>>(logits, static_cast<const float*>(bias), ids,
                                                   weights, held, routes, local_ids, local_first,
                                                   local_last, id_map);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void moe(const Layer& l, const void* const* table, const int* ids, const float* weights,
         const B* input, B* intermediate, B* products, B* result, void* workspace, int n,
         int routes, cudaStream_t stream, bool fast) {
    expert_products<G>(l, table, experts, ids, input, intermediate, products, workspace, n, routes,
                       stream, fast);
    combine<G>(l, products, weights, result, n, routes, stream);
}

template <class G>
void expert_products(const Layer& l, const void* const* table, int count, const int* ids,
                     const B* input, B* intermediate, B* products, void* workspace, int n,
                     int routes, cudaStream_t stream, bool fast) {
    if (n * routes >= grouped_pairs) {
        grouped_experts<G>(l, table, count, ids, input, intermediate, products, workspace, n,
                           routes, stream, fast);
    } else {
        narrow_experts<G>(l, table, count, ids, input, intermediate, products, workspace, n, routes,
                          stream);
    }
}

template <class G, bool Fp32>
__global__ void combine_local_kernel(const B* __restrict__ products, const float* __restrict__ weights,
                                     const int* __restrict__ local_ids, void* __restrict__ partial,
                                     int routes) {
    constexpr int latent = G::latent, turns = latent / 256;
    const int t = int(blockIdx.x);
    for (int j = 0; j < turns; ++j) {
        const int i = j * 256 + int(threadIdx.x);
        float z     = 0.f;
        for (int k = 0; k < routes; ++k) {
            const int pair = t * routes + k;
            if (local_ids[pair] >= 0) {
                z += weights[pair] * get(products, pair * latent + i);
            }
        }
        if constexpr (Fp32) {
            static_cast<float*>(partial)[t * latent + i] = z;
        } else {
            static_cast<B*>(partial)[t * latent + i] = __float2bfloat16_rn(z);
        }
    }
}

template <class G>
__global__ void combine_local_p2p_push_kernel(const B* __restrict__ products,
                                              const float* __restrict__ weights,
                                              const int* __restrict__ local_ids,
                                              float* __restrict__ peer_partial,
                                              unsigned* local_done, unsigned* peer_flag,
                                              int routes) {
    constexpr int latent = G::latent, turns = latent / 256;
    const int t = int(blockIdx.x);
    for (int j = 0; j < turns; ++j) {
        const int i = j * 256 + int(threadIdx.x);
        float z     = 0.f;
        for (int k = 0; k < routes; ++k) {
            const int pair = t * routes + k;
            if (local_ids[pair] >= 0) {
                z += weights[pair] * get(products, pair * latent + i);
            }
        }
        peer_partial[t * latent + i] = z;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (gridDim.x == 1U) {
            *reinterpret_cast<volatile unsigned*>(peer_flag) = 1U;
        } else {
            const unsigned prev = atomicAdd(local_done, 1U);
            if (prev + 1U == gridDim.x) {
                *local_done                                      = 0U;
                *reinterpret_cast<volatile unsigned*>(peer_flag) = 1U;
            }
        }
    }
}

template <class G, bool Fp32>
__global__ void combine_add_norm_kernel(const B* __restrict__ products0,
                                        const float* __restrict__ weights,
                                        const int* __restrict__ local_ids0,
                                        const void* __restrict__ partial1, Weight norm,
                                        B* __restrict__ y, int routes) {
    constexpr int latent = G::latent, turns = latent / 256;
    const int t = int(blockIdx.x);
    float vals[turns], sq = 0.f;
    for (int j = 0; j < turns; ++j) {
        const int i = j * 256 + int(threadIdx.x);
        float z     = Fp32 ? static_cast<const float*>(partial1)[t * latent + i]
                           : get(static_cast<const B*>(partial1), t * latent + i);
        for (int k = 0; k < routes; ++k) {
            const int pair = t * routes + k;
            if (local_ids0[pair] >= 0) {
                z += weights[pair] * get(products0, pair * latent + i);
            }
        }
        vals[j] = z;
        sq += z * z;
    }
    const float inv = rsqrtf(reduce(sq) / latent + 1e-5f);
    for (int j = 0; j < turns; ++j) {
        const int i       = j * 256 + int(threadIdx.x);
        y[t * latent + i] = __float2bfloat16_rn(vals[j] * inv * get(norm, i));
    }
}

template <class G>
void combine(const Layer& l, const B* products, const float* weights, B* result, int n,
             int routes, cudaStream_t stream) {
    combine_kernel<G><<<n, 256, 0, stream>>>(products, weights, l.latent_norm, result, routes);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void combine_local(const B* products, const float* weights, const int* local_ids, void* partial,
                   bool fp32, int n, int routes, cudaStream_t stream) {
    if (fp32) {
        combine_local_kernel<G, true><<<n, 256, 0, stream>>>(products, weights, local_ids, partial,
                                                             routes);
    } else {
        combine_local_kernel<G, false><<<n, 256, 0, stream>>>(products, weights, local_ids, partial,
                                                              routes);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void combine_local_p2p_push(const B* products, const float* weights, const int* local_ids,
                            void* peer_partial_fp32, unsigned* local_done, unsigned* peer_flag,
                            int n, int routes, cudaStream_t stream) {
    combine_local_p2p_push_kernel<G><<<n, 256, 0, stream>>>(
        products, weights, local_ids, static_cast<float*>(peer_partial_fp32), local_done, peer_flag,
        routes);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void combine_add_norm(const Layer& l, const B* products0, const float* weights,
                      const int* local_ids0, const void* partial1, bool fp32, B* result, int n,
                      int routes, cudaStream_t stream) {
    if (fp32) {
        combine_add_norm_kernel<G, true><<<n, 256, 0, stream>>>(products0, weights, local_ids0,
                                                                partial1, l.latent_norm, result,
                                                                routes);
    } else {
        combine_add_norm_kernel<G, false><<<n, 256, 0, stream>>>(products0, weights, local_ids0,
                                                                 partial1, l.latent_norm, result,
                                                                 routes);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
__global__ void conv_qkv_batched_kernel(Delta d, Weight q_w, Weight k_w, Weight v_w,
                                        DeltaBatch batch) {
    constexpr int q_dim = G::heads * key, k_dim = 3 * q_dim, v_dim = 3 * G::heads * value;
    const int p = int(blockIdx.y);
    const int g = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (g >= q_dim + k_dim + v_dim) { return; }
    B* x;
    Weight w;
    int dim, c, off;
    if (g < q_dim) {
        x = d.q; w = q_w; dim = q_dim; c = g; off = 0;
    } else if (g < q_dim + k_dim) {
        x = d.k; w = k_w; dim = k_dim; c = g - q_dim; off = 3 * q_dim;
    } else {
        x = d.v; w = v_w; dim = v_dim; c = g - q_dim - k_dim; off = 3 * (q_dim + k_dim);
    }
    const int row    = batch.first[p];
    const int m      = batch.n[p];
    B* past          = batch.conv[p] + off;
    const Trail tr   = batch.trail[p];
    B* tr_base       = tr.p ? reinterpret_cast<B*>(tr.p + state_values<G> * sizeof(float)) + off
                            : nullptr;
    const std::int64_t tr_stride = tr.p ? std::int64_t(tr.stride / sizeof(B)) : 0;

    float u = get(past, c), v = get(past, c + dim), ww = get(past, c + 2 * dim);
    const float a = get(w, 4 * c), b = get(w, 4 * c + 1);
    const float cc = get(w, 4 * c + 2), e = get(w, 4 * c + 3);
    for (int t = 0; t < m; ++t) {
        const float z              = get(x, (row + t) * dim + c);
        const float s              = a * u + b * v + cc * ww + e * z;
        x[(row + t) * dim + c]     = __float2bfloat16_rn(s * sigmoid(s));
        u                          = v;
        v                          = ww;
        ww                         = z;
        if (tr_base && t + 1 < m) {
            B* dst          = tr_base + t * tr_stride;
            dst[c]          = __float2bfloat16_rn(u);
            dst[c + dim]    = __float2bfloat16_rn(v);
            dst[c + 2 * dim] = __float2bfloat16_rn(ww);
        }
    }
    past[c]           = __float2bfloat16_rn(u);
    past[c + dim]     = __float2bfloat16_rn(v);
    past[c + 2 * dim] = __float2bfloat16_rn(ww);
}

template <class G>
__global__ void delta_batched_kernel(Delta d, Weight a_log, Weight dt, DeltaBatch batch) {
    constexpr int heads = G::heads;
    const int p = int(blockIdx.z);
    const int h = int(blockIdx.y), j = 8 * int(blockIdx.x) + int(threadIdx.x) / 32;
    const int lane = int(threadIdx.x) & 31;
    const int row  = batch.first[p];
    const int m    = batch.n[p];
    const int at   = (h * value + j) * key + lane;
    float* state   = batch.state[p] + at;
    const Trail tr = batch.trail[p];
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { s[i] = state[i * 32]; }
    const float neg = -expf(get(a_log, h)), bias = get(dt, h);
    for (int t = 0; t < m; ++t) {
        const int th = (row + t) * heads + h;
        const float a = get(d.decay, th) + bias;
        float x       = neg * (a > 20.f ? a : log1pf(expf(a)));
        if constexpr (G::decay_floor != 0.f) { x = fmaxf(x, G::decay_floor); }
        const float decay = expf(x);
#pragma unroll
        for (auto& sv : s) { sv *= decay; }
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int sub = th * 3 + u;
            float k[4], sq = 0.f, dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                k[i] = get(d.k, sub * key + i * 32 + lane);
                sq += k[i] * k[i];
                dot += s[i] * k[i];
            }
            const float inv   = rsqrtf(warp_sum(sq) + 1e-6f);
            const float err   = get(d.v, sub * value + j) - warp_sum(dot) * inv;
            const float scale = sigmoid(get(d.beta, sub)) * err * inv;
#pragma unroll
            for (int i = 0; i < 4; ++i) { s[i] += scale * k[i]; }
        }
        float sq = 0.f, dot = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float q = get(d.q, th * key + i * 32 + lane);
            sq += q * q;
            dot += q * s[i];
        }
        const float z = warp_sum(dot) * rsqrtf(key * (warp_sum(sq) + 1e-6f));
        if (!lane) { d.out[th * value + j] = __float2bfloat16_rn(z); }
        if (tr.p && t + 1 < m) {
            auto* kept = reinterpret_cast<float*>(tr.p + t * tr.stride) + at;
#pragma unroll
            for (int i = 0; i < 4; ++i) { kept[i * 32] = s[i]; }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { state[i * 32] = s[i]; }
}

template <class G>
void delta_batch(const Layer& l, Delta d, const DeltaBatch& batch, int total_n,
                 cudaStream_t stream, void* workspace, std::size_t workspace_bytes) {
    if (sm70::try_launch_gdp_decode<G>(l, d, batch, total_n, workspace, workspace_bytes, stream)) {
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    constexpr int heads = G::heads, q = heads * key, k = 3 * q, v = 3 * heads * value;
    const int conv_blocks = (q + k + v + 255) / 256;
    conv_qkv_batched_kernel<G><<<dim3(conv_blocks, batch.count), 256, 0, stream>>>(
        d, l.q_conv, l.k_conv, l.v_conv, batch);
    delta_batched_kernel<G><<<dim3(value / 8, heads, batch.count), 256, 0, stream>>>(
        d, l.a_log, l.dt, batch);
    gate_kernel<G><<<total_n * heads, value, 0, stream>>>(d.out, d.gate, l.o_norm);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void delta(const Layer& l, Delta d, B* conv, float* state, void* workspace, int n, Trail trail,
           cudaStream_t stream, std::size_t workspace_bytes) {
    constexpr int heads = G::heads, q = heads * key, k = 3 * q, v = 3 * heads * value;
    const bool use_spans = !trail.p && (n >= span_tokens || (n >= 64 && sm70::gdp_wy_enabled()));
    if (use_spans) {
        delta_spans<G>(l, d, conv, state, workspace, n, stream, workspace_bytes);
    } else {
        DeltaBatch single{};
        single.count    = 1;
        single.first[0] = 0;
        single.n[0]     = n;
        single.state[0] = state;
        single.conv[0]  = conv;
        single.trail[0] = trail;
        if (sm70::try_launch_gdp_decode<G>(l, d, single, n, workspace, workspace_bytes, stream)) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        const bool keeps = trail.p && n > 1;
        conv_kernel<G><<<(q + k + v) / 256, 256, 0, stream>>>(
            d, l.q_conv, l.k_conv, l.v_conv, conv, n,
            keeps ? reinterpret_cast<B*>(trail.p + state_values<G> * sizeof(float)) : conv,
            keeps ? std::int64_t(trail.stride / sizeof(B)) : 0);
        delta_kernel<G>
            <<<dim3(value / 8, heads), 256, 0, stream>>>(d, l.a_log, l.dt, state, n, trail);
    }
    gate_kernel<G><<<n * heads, value, 0, stream>>>(d.out, d.gate, l.o_norm);
    CUDA_CHECK(cudaGetLastError());
}

void norm(const B* x, Weight weight, Weight bias, B* out, int dim, int n, cudaStream_t stream) {
    norm_kernel<<<n, 256, 0, stream>>>(x, weight, bias, out, dim);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// Block t: token t's positions -- its index's selection, or every one up to its own -- as the
// blocks of four that hold them (SealedLists). A thread reads eight consecutive positions; each
// that opens a block writes it, and every one sets its row's bit of its block's mask. The reads
// end before the writes begin, so that the blocks may take the selection's place.
__global__ void __launch_bounds__(256) lists_kernel(Attention a, const int* position,
                                                    SealedLists lists) {
    constexpr int kEach = index_top / 256;
    __shared__ unsigned masks[index_top / 4];
    __shared__ int warps[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int end = *position + t + 1, count = min(end, index_top);
    const int* top = end > index_top ? a.top + std::int64_t(t) * index_top : nullptr;
    int p[kEach], before = -1;
#pragma unroll
    for (int k = 0; k < kEach; ++k) {
        const int i = kEach * tid + k;
        p[k]        = i < count ? (top ? top[i] : i) : -1;
    }
    if (kEach * tid > 0 && kEach * tid < count) {
        before = top ? top[kEach * tid - 1] : kEach * tid - 1;
    }
    for (int i = tid; i < index_top / 4; i += 256) { masks[i] = 0; }
    int opens = 0;
#pragma unroll
    for (int k = 0; k < kEach; ++k) {
        const int prior = k ? p[k - 1] : before;
        opens += p[k] >= 0 && (prior < 0 || prior >> 2 != p[k] >> 2);
    }
    // The blocks the threads before this one open.
    int sum = opens;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) { sum += x; }
    }
    if (lane == 31) { warps[warp] = sum; }
    __syncthreads();
    int entry = sum - opens - 1;
    for (int w = 0; w < warp; ++w) { entry += warps[w]; }
    int* blocks = lists.blocks + std::int64_t(t) * index_top;
#pragma unroll
    for (int k = 0; k < kEach; ++k) {
        if (p[k] < 0) { continue; }
        const int prior = k ? p[k - 1] : before;
        if (prior < 0 || prior >> 2 != p[k] >> 2) {
            ++entry;
            blocks[entry] = p[k] >> 2;
        }
        atomicOr(&masks[entry / 4], 1U << (8 * (entry % 4) + (p[k] & 3)));
    }
    __syncthreads();
    int total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) { total += warps[w]; }
    unsigned char* out = lists.masks + std::int64_t(t) * index_top;
    for (int i = tid; i < total; i += 256) { out[i] = (masks[i / 4] >> (8 * (i % 4))) & 15U; }
    if (tid == 0) {
        lists.counts[t]    = total;
        lists.positions[t] = end - 1;
    }
}

} // namespace

template <class G>
void attend_sealed(Attention a, void* index, const PagedKVLayerView& kv, const int* position,
                   int limit, int rows, SealedLists lists, WorkspaceArena& workspace, int n,
                   cudaStream_t stream) {
    store<G>(a, index, position, n, a.idx_q ? 5 + G::index_heads : 5, 0, stream);
    if (limit > index_top) { select_positions<G>(a, index, position, limit, rows, n, stream); }
    lists_kernel<<<n, 256, 0, stream>>>(a, position, lists);
    CUDA_CHECK(cudaGetLastError());
    ops::sealed::store_selected(Tensor(a.k, DType::BF16, {256, 1, n}),
                                Tensor(a.v, DType::BF16, {256, 1, n}),
                                Tensor(lists.positions, DType::I32, {n}), kv, stream);
    const SealedKVEdges& edges = kv.edges;
    const bool windowed        = n > kSealedKVStoreColumns;
    const ops::sealed::SparseCache own{
        .first       = position,
        .key_pages   = static_cast<const std::uint8_t*>(kv.k_pages.data),
        .value_pages = static_cast<const std::uint8_t*>(kv.v_pages.data),
        .table       = static_cast<const std::int32_t*>(kv.block_table.data),
        .key_store   = edges.keys + edges.slot_bytes * edges.slot,
        .value_store = edges.values + edges.slot_bytes * edges.slot};
    ops::sealed::sparse_attention(
        {.q            = a.q,
         .selected     = lists.blocks,
         .counts       = lists.counts,
         .masks        = lists.masks,
         .stride       = index_top,
         .own          = false,
         .key_window   = windowed ? edges.key_window : nullptr,
         .value_window = windowed ? edges.value_window : nullptr,
         .window_pages = sealed_kv_window_pages(n),
         .scale        = 1.f / 16.f,
         .tokens       = n,
         .kv_heads     = 1,
         .group        = 16,
         .head_groups  = G::query_heads / 16,
         .format       = ops::sealed::format_of(kv.storage, ops::sealed::ValueOrder::Runs)},
        std::span(&own, 1), workspace, a.out, {}, stream);
}

template <class G>
void attend(Attention a, void* cache, const int* position, int limit, int rows, float* parts, int n,
            cudaStream_t stream) {
    store<G>(a, cache, position, n, a.idx_q ? 5 + G::index_heads : 5, 0, stream);
    if (limit > index_top) { select_positions<G>(a, cache, position, limit, rows, n, stream); }
    if (!attend_tiles<G>(a, cache, position, parts, n, stream)) {
        // A decode or draft check: a block a head would leave the card nearly idle.
        const int pieces  = n <= piece_tokens ? attention_pieces : 1;
        with_form(a.form, [&](auto form) {
            attention_kernel<G, form()><<<dim3(n * (G::query_heads / kHeads), pieces), 256, 0,
                                          stream>>>(a, cache, position, parts);
        });
        if (pieces > 1) { merge_pieces<G>(a, parts, n, pieces, stream); }
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace {
constexpr int vision_dim = 2048;

__global__ void vision_norm_kernel(B* x, const B* update, Weight norm, B* out) {
    int t = blockIdx.x;
    float z[8], sq = 0;
    for (int j = 0; j < 8; ++j) {
        int i = t * vision_dim + j * 256 + threadIdx.x;
        if (update) { x[i] = __float2bfloat16_rn(get(x, i) + get(update, i)); }
        z[j] = get(x, i);
        sq += z[j] * z[j];
    }
    float inv = rsqrtf(reduce(sq) / vision_dim + 1e-5f);
    for (int j = 0; j < 8; ++j) {
        int c                   = j * 256 + threadIdx.x;
        out[t * vision_dim + c] = __float2bfloat16_rn(z[j] * inv * get(norm, c));
    }
}

// Pixtral concatenates the even y frequencies and the odd x frequencies.
__global__ void vision_rope_kernel(B* q, B* k, int grid_width) {
    int t = blockIdx.x, j = threadIdx.x % 64;
    int position  = j < 32 ? t / grid_width : t % grid_width;
    int frequency = (j % 32) * 2 + (j / 32);
    float s, c;
    sincosf(position * powf(10000.f, -float(frequency) / 64.f), &s, &c);
    for (int i = threadIdx.x; i < vision_dim / 2; i += blockDim.x) {
        int a    = t * vision_dim + 2 * i;
        float q0 = get(q, a), q1 = get(q, a + 1), k0 = get(k, a), k1 = get(k, a + 1);
        q[a]     = __float2bfloat16_rn(q0 * c - q1 * s);
        q[a + 1] = __float2bfloat16_rn(q1 * c + q0 * s);
        k[a]     = __float2bfloat16_rn(k0 * c - k1 * s);
        k[a + 1] = __float2bfloat16_rn(k1 * c + k0 * s);
    }
}

__global__ void vision_act_kernel(B* gate, const B* up, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    float x = get(gate, i);
    float y = up ? x * sigmoid(x) * get(up, i)
                 : .5f * x * (1.f + tanhf(.7978845608028654f * (x + .044715f * x * x * x)));
    gate[i] = __float2bfloat16_rn(y);
}

__global__ void merge_kernel(const B* x, B* out, int grid_width) {
    int cell = blockIdx.x;
    int base = (cell / (grid_width / 2)) * 2 * grid_width + (cell % (grid_width / 2)) * 2;
    for (int i = threadIdx.x; i < vision_dim; i += blockDim.x) {
        for (int j = 0; j < 4; ++j) {
            out[(cell * vision_dim + i) * 4 + j] =
                x[(base + j / 2 * grid_width + j % 2) * vision_dim + i];
        }
    }
}

template <class G>
__global__ void overlay_kernel(float* r, const B* x) {
    constexpr int hidden = G::hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float value = get(x, blockIdx.x * hidden + i);
        for (int s = 0; s < 3; ++s) { r[(3 * blockIdx.x + s) * hidden + i] = value; }
    }
}

template <class G>
__global__ void save_kernel(const float* r, B* out) {
    constexpr int hidden = G::hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        out[blockIdx.x * hidden + i] = __float2bfloat16_rn(r[3 * blockIdx.x * hidden + i]);
    }
}
} // namespace

void vision_norm(B* x, const B* update, Weight norm, B* out, int n, cudaStream_t stream) {
    vision_norm_kernel<<<n, 256, 0, stream>>>(x, update, norm, out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_rope(B* q, B* k, int n, int grid_width, cudaStream_t stream) {
    vision_rope_kernel<<<n, 256, 0, stream>>>(q, k, grid_width);
    CUDA_CHECK(cudaGetLastError());
}

void vision_activation(B* gate, const B* up, int count, cudaStream_t stream) {
    vision_act_kernel<<<(count + 255) / 256, 256, 0, stream>>>(gate, up, count);
    CUDA_CHECK(cudaGetLastError());
}

void vision_merge(const B* x, B* out, int n, int grid_width, cudaStream_t stream) {
    merge_kernel<<<n / 4, 256, 0, stream>>>(x, out, grid_width);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void overlay(float* streams, const B* vectors, int n, cudaStream_t stream) {
    overlay_kernel<G><<<n, 256, 0, stream>>>(streams, vectors);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void save_embeddings(const float* streams, B* out, int n, cudaStream_t stream) {
    save_kernel<G><<<n, 256, 0, stream>>>(streams, out);
    CUDA_CHECK(cudaGetLastError());
}

#define NINFER_MISTRAL5_KERNELS(G)                                                                \
    template void draft_input<G>(const int*, Weight, const B*, const B*, Weight, Weight, B*, int, \
                                 cudaStream_t);                                                   \
    template void draft_cache<G>(Attention, void*, const int*, int, cudaStream_t);                \
    template void residual_norm<G>(const B*, const B*, const B*, Weight, B*, B*, int,             \
                                   cudaStream_t);                                                 \
    template void embed<G>(const int*, Weight, float*, int, cudaStream_t);                        \
    template void connect<G>(float*, const Write&, std::initializer_list<Read>, int,               \
                             cudaStream_t);                                                       \
    template void p2p_ring2_allreduce_connect<G>(std::uint64_t*, std::uint64_t*, const float*,    \
                                                 const B*, float*, const Connection&,             \
                                                 const Read*, int, int, const unsigned*,          \
                                                 unsigned, cudaStream_t);                         \
    template void route<G>(const float*, Weight, int*, float*, int, int, cudaStream_t,            \
                           const ExpertRouteBias&, int*, int, int, const int*);                   \
    template void moe<G>(const Layer&, const void* const*, const int*, const float*, const B*,    \
                         B*, B*, B*, void*, int, int, cudaStream_t, bool);                        \
    template void expert_products<G>(const Layer&, const void* const*, int, const int*,           \
                                     const B*, B*, B*, void*, int, int, cudaStream_t, bool);      \
    template void combine<G>(const Layer&, const B*, const float*, B*, int, int, cudaStream_t);   \
    template void combine_local<G>(const B*, const float*, const int*, void*, bool, int, int,     \
                                   cudaStream_t);                                                 \
    template void combine_local_p2p_push<G>(const B*, const float*, const int*, void*, unsigned*, \
                                            unsigned*, int, int, cudaStream_t);                   \
    template void combine_add_norm<G>(const Layer&, const B*, const float*, const int*,           \
                                      const void*, bool, B*, int, int, cudaStream_t);             \
    template void delta<G>(const Layer&, Delta, B*, float*, void*, int, Trail, cudaStream_t,      \
                           std::size_t);                                                          \
    template void attend<G>(Attention, void*, const int*, int, int, float*, int, cudaStream_t);   \
    template void attend_sealed<G>(Attention, void*, const PagedKVLayerView&, const int*, int, int, \
                                   SealedLists, WorkspaceArena&, int, cudaStream_t);              \
    template void overlay<G>(float*, const B*, int, cudaStream_t);                                \
    template void save_embeddings<G>(const float*, B*, int, cudaStream_t);
NINFER_MISTRAL5_KERNELS(Nano)
NINFER_MISTRAL5_KERNELS(Flash)
template void delta<NanoHalf>(const Layer&, Delta, B*, float*, void*, int, Trail, cudaStream_t,
                              std::size_t);
template void delta<FlashHalf>(const Layer&, Delta, B*, float*, void*, int, Trail, cudaStream_t,
                               std::size_t);
template void delta_batch<Nano>(const Layer&, Delta, const DeltaBatch&, int, cudaStream_t, void*,
                                std::size_t);
template void delta_batch<Flash>(const Layer&, Delta, const DeltaBatch&, int, cudaStream_t, void*,
                                 std::size_t);
template void delta_batch<NanoHalf>(const Layer&, Delta, const DeltaBatch&, int, cudaStream_t,
                                    void*, std::size_t);
template void delta_batch<FlashHalf>(const Layer&, Delta, const DeltaBatch&, int, cudaStream_t,
                                     void*, std::size_t);
#undef NINFER_MISTRAL5_KERNELS
} // namespace ninfer::models::mistral5::kernels
