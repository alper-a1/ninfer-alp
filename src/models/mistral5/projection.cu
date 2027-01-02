// The BF16 projections of a few tokens: several matrices with one input in one launch, so that a
// decode step streams a layer's weights without a launch's ramp for each matrix.
#include "models/mistral5/device_math.cuh"
#include "models/mistral5/activation.h"

#include "core/device_launch.h"
#include "ops/hyper_connection/coded_bf16.cuh"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

// A warp's rows, a load's columns. Two rows a warp instead of four spread a call's rows over twice
// the warps: 256 greedy tokens with drafts and host experts spent 1,564 instead of 1,772 ms in the
// projections on a Quadro RTX 6000 and 762 instead of 801 ms on an RTX 3090, the same answers; one
// row a warp took 1,571 and 758 ms.
constexpr int kWarpRows = 2, kChunk = 256;
// The most input bytes a block stages in shared memory (the limit without an opt-in).
constexpr std::size_t kStagedBytes = 48 << 10;

struct Parts {
    Projection at[projection_parts];
    int count = 0;
};

// A row's storage: BF16 words, their 12-bit form (ops/hyper_connection/coded_bf16.cuh), or MXFP8.
enum class Form { Words, Coded, Mxfp8 };

// Eight columns of a warp's rows: words() as BF16 words, values() (MXFP8) as four FP32 pairs.
template <Form F>
struct Columns;

template <>
struct Columns<Form::Words> {
    uint4 w[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        w[r] = *reinterpret_cast<const uint4*>(at + std::int64_t(r) * cols * 2 + 512 * c +
                                               16 * lane);
    }

    __device__ __forceinline__ uint4 words(int r, int) const { return w[r]; }
};

template <>
struct Columns<Form::Coded> {
    uint2 low[kWarpRows];
    unsigned codes[kWarpRows];
    uint4 tail[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        constexpr std::int64_t bytes = ops::detail::kCodedBytes<kChunk>;
        const auto* p = at + (std::int64_t(r) * (cols / kChunk) + c) * bytes;
        low[r]        = *reinterpret_cast<const uint2*>(p + 8 * lane);
        codes[r]      = *reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane);
        tail[r]       = *reinterpret_cast<const uint4*>(p + kChunk / 2 * 3);
    }

    __device__ __forceinline__ uint4 words(int r, int lane) const {
        uint4 out = ops::detail::coded_words(low[r].x, low[r].y, codes[r],
                                             ops::detail::coded_base4(tail[r]));
        for (int k = 0; k < ops::detail::coded_exceptions(tail[r]); ++k) {
            const unsigned record = ops::detail::coded_exception(tail[r], k);
            const int index       = int(record & 511u) - 8 * lane;
            if (index < 0 || index >= 8) { continue; }
            unsigned& word  = index < 4 ? (index < 2 ? out.x : out.y) : (index < 6 ? out.z : out.w);
            const int shift = index & 1 ? 24 : 8;
            word            = (word & ~(0x7fu << shift)) | (record >> 9) << shift;
        }
        return out;
    }
};

// A code read as FP16 times 2^-8 (ops' x2m8 expansion) times its group's scale times 2^8 is the
// value exactly, as FP32: the value of the matrix's decoded BF16 word.
template <>
struct Columns<Form::Mxfp8> {
    uint2 codes[kWarpRows];
    unsigned scale[kWarpRows];

    __device__ __forceinline__ void load(const unsigned char* at, const unsigned char* scales,
                                         int row, int r, int cols, int c, int lane) {
        codes[r] = *reinterpret_cast<const uint2*>(at + std::int64_t(r) * cols + kChunk * c +
                                                   8 * lane);
        scale[r] = scales[std::int64_t(row) * (cols / 32) + kChunk / 32 * c + lane / 4];
    }

    __device__ __forceinline__ void values(int r, float2 (&v)[4]) const {
        const float s = __uint_as_float((scale[r] + 8u) << 23); // the exponent times 2^8
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned word = j < 2 ? codes[r].x : codes[r].y;
            const float2 x = __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8(word >> 16 * (j & 1)));
            v[j]           = {x.x * s, x.y * s};
        }
    }
};

// Warp w of a block holds kWarpRows rows, each as 32 partial FP32 sums; lane l multiplies columns
// 8 l .. 8 l + 7 of every 256, the next 256 already on their way. With S the block first copies the
// call's input rows to shared memory, where its eight warps read them: they no longer bring every
// token's columns of the next two chunks through L1 into registers, as many bytes as the weights
// they stream or more, and the registers this frees let three blocks of four warps share an SM.
template <int N, Form F, bool S>
__device__ __forceinline__ void project_rows(const Projection& part, int first,
                                             const B* __restrict__ x, int cols, int n) {
    const int lane = threadIdx.x & 31, chunks = cols / kChunk;
    const std::int64_t row_bytes = F == Form::Coded ? chunks * ops::detail::kCodedBytes<kChunk>
                                   : F == Form::Mxfp8 ? std::int64_t(cols)
                                                      : std::int64_t(cols) * 2;
    const auto* w = static_cast<const unsigned char*>(part.weights.data) + first * row_bytes;
    const auto* v = reinterpret_cast<const uint4*>(x) + lane;

    extern __shared__ uint4 staged[]; // S: the call's n input rows
    struct Chunk {
        Columns<F> w;
        uint4 x[S ? 1 : N]; // !S: each token's eight columns
    };

    const auto load = [&](Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            if (first + r >= part.rows) { continue; }
            if constexpr (F == Form::Mxfp8) {
                z.w.load(w, static_cast<const unsigned char*>(part.weights.scales), first + r, r,
                         cols, c, lane);
            } else {
                z.w.load(w, r, cols, c, lane);
            }
        }
        if constexpr (!S) {
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t < n) { z.x[t] = v[t * (cols / 8) + 32 * c]; }
            }
        }
    };
    float sum[kWarpRows][N] = {};
    Chunk even{}, odd{};
    const auto add = [&](const Chunk& z, int c) {
        if (c >= chunks) { return; }
        if constexpr (S) { // the weights first, then each token's input read once from shared memory
            float2 wv[kWarpRows][4];
#pragma unroll
            for (int r = 0; r < kWarpRows; ++r) {
                if constexpr (F == Form::Mxfp8) {
                    z.w.values(r, wv[r]);
                } else {
                    const uint4 words = z.w.words(r, lane);
                    wv[r][0] = pair_of(words.x), wv[r][1] = pair_of(words.y);
                    wv[r][2] = pair_of(words.z), wv[r][3] = pair_of(words.w);
                }
            }
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t >= n) { continue; }
                const uint4 in = staged[t * (cols / 8) + 32 * c + lane];
                const float2 p = pair_of(in.x), q = pair_of(in.y), s = pair_of(in.z),
                             u = pair_of(in.w);
#pragma unroll
                for (int r = 0; r < kWarpRows; ++r) {
                    const float2 a = wv[r][0], b = wv[r][1], d = wv[r][2], e = wv[r][3];
                    float f = sum[r][t];
                    f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                    f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                    f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                    f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                    sum[r][t] = f;
                }
            }
            return;
        }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            float2 a, b, d, e;
            if constexpr (F == Form::Mxfp8) {
                float2 w[4];
                z.w.values(r, w);
                a = w[0], b = w[1], d = w[2], e = w[3];
            } else {
                const uint4 words = z.w.words(r, lane);
                a = pair_of(words.x), b = pair_of(words.y), d = pair_of(words.z), e = pair_of(words.w);
            }
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const float2 p = pair_of(z.x[t].x), q = pair_of(z.x[t].y), s = pair_of(z.x[t].z),
                             u = pair_of(z.x[t].w);
                float f        = sum[r][t];
                f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                sum[r][t] = f;
            }
        }
    };
    load(even, 0);
    load(odd, 1);
    if constexpr (S) {
        const auto* in = reinterpret_cast<const uint4*>(x);
        for (int i = int(threadIdx.x); i < n * cols / 8; i += int(blockDim.x)) { staged[i] = in[i]; }
        __syncthreads();
    }
    for (int c = 0; c < chunks; c += 2) {
        Chunk now = even;
        load(even, c + 2);
        add(now, c);
        now = odd;
        load(odd, c + 3);
        add(now, c + 1);
    }
#pragma unroll
    for (int r = 0; r < kWarpRows; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || t >= n || first + r >= part.rows) { continue; }
            const std::int64_t at = std::int64_t(t) * part.rows + first + r;
            const float out_z = part.relu2 ? relu2(bf16_value(z)) : z;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = out_z;
            } else {
                static_cast<B*>(part.out)[at] = __float2bfloat16_rn(out_z);
            }
        }
    }
}

// Double-buffered K-chunk SMEM projection for medium batches (n = 5..16): stages only 2 * N * 256
// BF16s (8 KiB for N=8, 16 KiB for N=16) so Volta sm_70 keeps 4 warps/block and zero x-register spill.
template <int N, Form F>
__device__ __forceinline__ void project_rows_chunked(const Projection& part, int first,
                                                     const B* __restrict__ x, int cols, int n) {
    const int lane = threadIdx.x & 31, chunks = cols / kChunk;
    const std::int64_t row_bytes = F == Form::Coded ? chunks * ops::detail::kCodedBytes<kChunk>
                                   : F == Form::Mxfp8 ? std::int64_t(cols)
                                                      : std::int64_t(cols) * 2;
    const auto* w   = static_cast<const unsigned char*>(part.weights.data) + first * row_bytes;
    const auto* src = reinterpret_cast<const uint4*>(x);
    extern __shared__ uint4 staged[]; // 2 * N * 32 uint4s

    const auto load_w = [&](Columns<F>& dst, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            if (first + r >= part.rows) { continue; }
            if constexpr (F == Form::Mxfp8) {
                dst.load(w, static_cast<const unsigned char*>(part.weights.scales), first + r, r,
                         cols, c, lane);
            } else {
                dst.load(w, r, cols, c, lane);
            }
        }
    };
    const auto load_x = [&](int buf, int c) {
        if (c >= chunks) { return; }
        uint4* dst      = staged + buf * (N * 32);
        const int total = n * 32;
        const int col8  = cols / 8;
        for (int idx = int(threadIdx.x); idx < total; idx += int(blockDim.x)) {
            const int t = idx >> 5;
            const int l = idx & 31;
            dst[idx]    = src[t * col8 + 32 * c + l];
        }
    };

    float sum[kWarpRows][N] = {};
    Columns<F> w_cur{}, w_nxt{};
    load_w(w_cur, 0);
    load_x(0, 0);
    __syncthreads();

    for (int c = 0; c < chunks; ++c) {
        const int cur = c & 1, nxt = cur ^ 1;
        load_w(w_nxt, c + 1);
        load_x(nxt, c + 1);
        float2 wv[kWarpRows][4];
#pragma unroll
        for (int r = 0; r < kWarpRows; ++r) {
            if constexpr (F == Form::Mxfp8) {
                w_cur.values(r, wv[r]);
            } else {
                const uint4 words = w_cur.words(r, lane);
                wv[r][0] = pair_of(words.x), wv[r][1] = pair_of(words.y);
                wv[r][2] = pair_of(words.z), wv[r][3] = pair_of(words.w);
            }
        }
        const uint4* sbuf = staged + cur * (N * 32);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            if (t >= n) { continue; }
            const uint4 in = sbuf[t * 32 + lane];
            const float2 p = pair_of(in.x), q = pair_of(in.y), s = pair_of(in.z), u = pair_of(in.w);
#pragma unroll
            for (int r = 0; r < kWarpRows; ++r) {
                const float2 a = wv[r][0], b = wv[r][1], d = wv[r][2], e = wv[r][3];
                float f = sum[r][t];
                f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                sum[r][t] = f;
            }
        }
        __syncthreads();
        w_cur = w_nxt;
    }
#pragma unroll
    for (int r = 0; r < kWarpRows; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || t >= n || first + r >= part.rows) { continue; }
            const std::int64_t at = std::int64_t(t) * part.rows + first + r;
            const float out_z = part.relu2 ? relu2(bf16_value(z)) : z;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = out_z;
            } else {
                static_cast<B*>(part.out)[at] = __float2bfloat16_rn(out_z);
            }
        }
    }
}


#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
__device__ __forceinline__ void tc_mma884(float (&c)[8], unsigned a0, unsigned a1,
                                          unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
          "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void tc_mma884(float (&c)[8], unsigned, unsigned, unsigned, unsigned) {
    (void)c;
}
#endif

__device__ __forceinline__ unsigned bf2_to_fp16x2(unsigned bf2) {
    const float2 f  = pair_of(bf2);
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ unsigned bf2_to_fp16x2_sat(unsigned bf2) {
    const float2 f  = pair_of(bf2);
    const float lo  = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
    const float hi  = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

// Compile-time unrolled Parts selector (adapted from 1Cat-vLLM 2.3.0 SM70
// fp16_rows_decode.cu / fp16_rows_verify.cu, Copyright (c) 2025-2026 1CatAI):
// avoids runtime indexing into by-value Parts so nvcc keeps it in constant bank c[0x0]
// with zero local-memory spill.
template <int kRows>
__device__ __forceinline__ void select_part(const Parts& parts, int block_x, Projection& part,
                                            int& tile) {
    part       = parts.at[0];
    tile       = block_x;
    bool found = false;
#pragma unroll
    for (int i = 0; i < projection_parts; ++i) {
        if (!found && i < parts.count) {
            const int ntiles = (parts.at[i].rows + kRows - 1) / kRows;
            if (tile < ntiles) {
                part  = parts.at[i];
                found = true;
            } else {
                tile -= ntiles;
            }
        }
    }
}

// Lightweight 8-row coalesced weight holder for Volta Tensor Core projection (single-register-copy,
// reused for c+1 prefetch right before the mma884 loop once c is unpacked into warp-private SMEM).
// Streaming weights use __ldcs to avoid evicting shared activations (loaded via __ldg) from L2.
template <Form F>
struct TcWeights8;

template <>
struct TcWeights8<Form::Words> {
    uint4 w[8];
    __device__ __forceinline__ void load(const unsigned char* base, const unsigned char*,
                                         int first, int rows, int cols, int c, int lane) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int sr = (first + r < rows) ? r : 0;
            w[r] = __ldcs(reinterpret_cast<const uint4*>(
                base + std::int64_t(sr) * cols * 2 + 512 * c + 16 * lane));
        }
    }
    __device__ __forceinline__ void unpack_to_smem(__half* dst, int stride, int lane) const {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            uint4 h4;
            h4.x = bf2_to_fp16x2(w[r].x);
            h4.y = bf2_to_fp16x2(w[r].y);
            h4.z = bf2_to_fp16x2(w[r].z);
            h4.w = bf2_to_fp16x2(w[r].w);
            *reinterpret_cast<uint4*>(dst + r * stride + ((8 * lane) ^ ((r & 3) << 4))) = h4;
        }
    }
};

template <>
struct TcWeights8<Form::Mxfp8> {
    uint2 codes[8];
    unsigned scale[8];
    __device__ __forceinline__ void load(const unsigned char* base, const unsigned char* scales,
                                         int first, int rows, int cols, int c, int lane) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gr = first + r < rows ? (first + r) : first;
            const int sr = gr - first;
            codes[r] = __ldcs(reinterpret_cast<const uint2*>(
                base + std::int64_t(sr) * cols + kChunk * c + 8 * lane));
            scale[r] =
                __ldg(scales + std::int64_t(gr) * (cols / 32) + (kChunk / 32) * c + (lane >> 2));
        }
    }
    __device__ __forceinline__ void unpack_to_smem(__half* dst, int stride, int lane) const {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const __half2 sc = __float2half2_rn(__uint_as_float((scale[r] + 8u) << 23));
            const __half2 h0 = __hmul2(ops::kv_cache_fp8_code2_to_half2_x2m8(codes[r].x), sc);
            const __half2 h1 = __hmul2(ops::kv_cache_fp8_code2_to_half2_x2m8(codes[r].x >> 16), sc);
            const __half2 h2 = __hmul2(ops::kv_cache_fp8_code2_to_half2_x2m8(codes[r].y), sc);
            const __half2 h3 = __hmul2(ops::kv_cache_fp8_code2_to_half2_x2m8(codes[r].y >> 16), sc);
            uint4 h4;
            h4.x = *reinterpret_cast<const unsigned*>(&h0);
            h4.y = *reinterpret_cast<const unsigned*>(&h1);
            h4.z = *reinterpret_cast<const unsigned*>(&h2);
            h4.w = *reinterpret_cast<const unsigned*>(&h3);
            *reinterpret_cast<uint4*>(dst + r * stride + ((8 * lane) ^ ((r & 3) << 4))) = h4;
        }
    }
};

template <>
struct TcWeights8<Form::Coded> {
    uint2 low[8];
    unsigned codes[8];
    uint4 my_tail; // Only lanes 0..7 hold row 0..7 tails (-28 regs/thread!)
    __device__ __forceinline__ void load(const unsigned char* base, const unsigned char*,
                                         int first, int rows, int cols, int c, int lane) {
        constexpr std::int64_t bytes = ops::detail::kCodedBytes<kChunk>;
        const int chunks = cols / kChunk;
        if (lane < 8) {
            const int sr  = (first + lane < rows) ? lane : 0;
            const auto* p = base + (std::int64_t(sr) * chunks + c) * bytes;
            my_tail       = __ldg(reinterpret_cast<const uint4*>(p + kChunk / 2 * 3));
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int sr  = (first + r < rows) ? r : 0;
            const auto* p = base + (std::int64_t(sr) * chunks + c) * bytes;
            low[r]        = __ldcs(reinterpret_cast<const uint2*>(p + 8 * lane));
            codes[r]      = __ldcs(reinterpret_cast<const unsigned*>(p + kChunk + 4 * lane));
        }
    }
    __device__ __forceinline__ void unpack_to_smem(__half* dst, int stride, int lane) const {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const unsigned t0    = __shfl_sync(0xffffffffu, my_tail.x, r);
            const unsigned base4 = (t0 & 0xffu) * 0x01010101u;
            const int nex        = static_cast<int>((t0 >> 8) & 0xffu);
            uint4 out            = ops::detail::coded_words(low[r].x, low[r].y, codes[r], base4);
            if (nex > 0) {
                uint4 rt;
                rt.x = t0;
                rt.y = __shfl_sync(0xffffffffu, my_tail.y, r);
                rt.z = __shfl_sync(0xffffffffu, my_tail.z, r);
                rt.w = __shfl_sync(0xffffffffu, my_tail.w, r);
                for (int k = 0; k < nex; ++k) {
                    const unsigned record = ops::detail::coded_exception(rt, k);
                    const int index       = int(record & 511u) - 8 * lane;
                    if (index < 0 || index >= 8) { continue; }
                    unsigned& word  = index < 4 ? (index < 2 ? out.x : out.y) : (index < 6 ? out.z : out.w);
                    const int shift = index & 1 ? 24 : 8;
                    word            = (word & ~(0x7fu << shift)) | (record >> 9) << shift;
                }
            }
            uint4 h4;
            h4.x = bf2_to_fp16x2(out.x);
            h4.y = bf2_to_fp16x2(out.y);
            h4.z = bf2_to_fp16x2(out.z);
            h4.w = bf2_to_fp16x2(out.w);
            *reinterpret_cast<uint4*>(dst + r * stride + ((8 * lane) ^ ((r & 3) << 4))) = h4;
        }
    }
};

template <int N, Form F>
__device__ __forceinline__ void project_rows_tc_sm70(const Projection& part, int first,
                                                     const B* __restrict__ x, int cols, int n) {
    // 256 halves = 512B/row -> (2*16+32)*512 = 32 KiB exact -> 3 CTAs/SM in Volta 96 KiB SMEM!
    // XOR swizzle ((row & 3) << 4) preserves 16B alignment and eliminates all bank conflicts.
    constexpr int kStride = kChunk;
    constexpr int kGroups = N / 8;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int q    = (lane >> 2) & 3;
    const int m_r  = (lane & 3) + 4 * h;
    const int n_c  = (lane & 3) + 4 * h;
    const int swiz = (lane & 3) << 4;

    const int chunks = cols / kChunk;
    const std::int64_t row_bytes = F == Form::Coded ? chunks * ops::detail::kCodedBytes<kChunk>
                                   : F == Form::Mxfp8 ? std::int64_t(cols)
                                                      : std::int64_t(cols) * 2;
    const auto* w_base   = static_cast<const unsigned char*>(part.weights.data) + first * row_bytes;
    const auto* w_scales = static_cast<const unsigned char*>(part.weights.scales);
    const auto* x_u4     = reinterpret_cast<const uint4*>(x);
    const int col8       = cols / 8;

    extern __shared__ __half smem_raw[];
    __half* stage_x0 = smem_raw;
    __half* stage_x1 = smem_raw + N * kStride;
    __half* my_sw    = smem_raw + 2 * N * kStride + warp * (8 * kStride);

    auto load_x = [&](int buf, int c) {
        if (c >= chunks) { return; }
        __half* dst = (buf == 0) ? stage_x0 : stage_x1;
        const int total = N * 32;
        for (int idx = tid; idx < total; idx += 128) {
            const int tok = idx >> 5;
            const int seg = idx & 31;
            const int col = (seg * 8) ^ ((tok & 3) << 4);
            if (tok < n) {
                const uint4 v = __ldg(x_u4 + tok * col8 + 32 * c + seg);
                uint4 h4;
                h4.x = bf2_to_fp16x2_sat(v.x);
                h4.y = bf2_to_fp16x2_sat(v.y);
                h4.z = bf2_to_fp16x2_sat(v.z);
                h4.w = bf2_to_fp16x2_sat(v.w);
                *reinterpret_cast<uint4*>(dst + tok * kStride + col) = h4;
            } else {
                *reinterpret_cast<uint4*>(dst + tok * kStride + col) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[kGroups][8];
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[g][i] = 0.0f; }
    }

    TcWeights8<F> w_cur{};
    w_cur.load(w_base, w_scales, first, part.rows, cols, 0, lane);
    load_x(0, 0);
    __syncthreads();

    for (int c = 0; c < chunks; ++c) {
        const int cur = c & 1, nxt = cur ^ 1;
        // 1. Unpack current chunk into warp-private SMEM (w_cur is dead right after!)
        w_cur.unpack_to_smem(my_sw, kStride, lane);
        __syncwarp();
        // 2. Immediately prefetch c+1 weights & activations BEFORE Tensor Core loop!
        load_x(nxt, c + 1);
        if (c + 1 < chunks) {
            w_cur.load(w_base, w_scales, first, part.rows, cols, c + 1, lane);
        }

        // 3. Tensor Core loop overlaps 100% with c+1 HBM2 loads!
        // Unroll 4x (one 64-K swizzle cycle) to cap LDS.64 hoisting and keep REG <= 128.
        const __half* sx = ((cur == 0) ? stage_x0 : stage_x1) + n_c * kStride;
        const __half* sw = my_sw + m_r * kStride;
#pragma unroll 4
        for (int k0 = 0; k0 < kChunk; k0 += 16) {
            const int k_swiz = (k0 ^ swiz) + 4 * q;
            const uint2 av = *reinterpret_cast<const uint2*>(sw + k_swiz);
#pragma unroll
            for (int g = 0; g < kGroups; ++g) {
                if (g * 8 >= n) { break; }
                const uint2 bv = *reinterpret_cast<const uint2*>(sx + g * 8 * kStride + k_swiz);
                tc_mma884(acc[g], av.x, av.y, bv.x, bv.y);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = acc[g][i];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            if ((lane & 12) == 0) {
                const int tok = g * 8 + (i & 4) + (lane & 2) + (i & 1);
                const int r   = first + (lane & 1) + (i & 2) + 4 * h;
                if (tok < n && r < part.rows) {
                    const std::int64_t at = std::int64_t(tok) * part.rows + r;
                    const float out_v = part.relu2 ? relu2(bf16_value(v)) : v;
                    if (part.fp32) {
                        static_cast<float*>(part.out)[at] = out_v;
                    } else {
                        static_cast<B*>(part.out)[at] = __float2bfloat16_rn(out_v);
                    }
                }
            }
        }
    }
}

template <int N, Form F>
__global__ void __launch_bounds__(128, N == 8 ? 4 : 3)
    project_tc_sm70_form_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    constexpr int kRows = 32;
    Projection part{};
    int tile = 0;
    select_part<kRows>(parts, int(blockIdx.x), part, tile);
    const int first = tile * kRows + (int(threadIdx.x) >> 5) * 8;
    project_rows_tc_sm70<N, F>(part, first, x, cols, n);
}

template <int N, bool Mxfp8>
void launch_tc_sm70(const Parts& parts, const B* x, int cols, int n, cudaStream_t stream) {
    constexpr std::size_t smem = (2 * N + 32) * kChunk * sizeof(__half);
    static std::atomic<std::uint64_t> carved_tc{0};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        const std::uint64_t bit = std::uint64_t(1) << dev;
        if ((carved_tc.load(std::memory_order_relaxed) & bit) == 0) {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &st) == cudaSuccess &&
                st == cudaStreamCaptureStatusNone) {
                const cudaError_t e1 = cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(project_tc_sm70_form_kernel<N, Form::Coded>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                const cudaError_t e2 = cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(project_tc_sm70_form_kernel<N, Form::Mxfp8>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                const cudaError_t e3 = cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(project_tc_sm70_form_kernel<N, Form::Words>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                if (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess) {
                    carved_tc.fetch_or(bit, std::memory_order_relaxed);
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
    }
    Parts p_coded{}, p_mxfp8{}, p_words{};
    int b_coded = 0, b_mxfp8 = 0, b_words = 0;
    for (int i = 0; i < parts.count; ++i) {
        const auto& pt = parts.at[i];
        const int b    = (pt.rows + 31) / 32;
        if (pt.weights.coded) {
            p_coded.at[p_coded.count++] = pt;
            b_coded += b;
        } else if (Mxfp8 && pt.weights.scales != nullptr) {
            p_mxfp8.at[p_mxfp8.count++] = pt;
            b_mxfp8 += b;
        } else {
            p_words.at[p_words.count++] = pt;
            b_words += b;
        }
    }
    if (p_coded.count > 0) {
        project_tc_sm70_form_kernel<N, Form::Coded><<<b_coded, 128, smem, stream>>>(p_coded, x, cols, n);
    }
    if (p_mxfp8.count > 0) {
        project_tc_sm70_form_kernel<N, Form::Mxfp8><<<b_mxfp8, 128, smem, stream>>>(p_mxfp8, x, cols, n);
    }
    if (p_words.count > 0) {
        project_tc_sm70_form_kernel<N, Form::Words><<<b_words, 128, smem, stream>>>(p_words, x, cols, n);
    }
}

template <int N, bool Mxfp8>
__global__ void __launch_bounds__(128)
    project_chunked_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    constexpr int kRows = 4 * kWarpRows;
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kRows - 1) / kRows) {
        tile -= (parts.at[which++].rows + kRows - 1) / kRows;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * kRows + (threadIdx.x >> 5) * kWarpRows;
    if (part.weights.coded) {
        project_rows_chunked<N, Form::Coded>(part, first, x, cols, n);
    } else if (Mxfp8 && part.weights.scales) {
        project_rows_chunked<N, Form::Mxfp8>(part, first, x, cols, n);
    } else {
        project_rows_chunked<N, Form::Words>(part, first, x, cols, n);
    }
}

// A block's warps: four with the inputs staged, eight without.
template <bool S>
constexpr int kWarps = S ? 4 : 8;

int blocks_of(const Parts& parts, int rows) {
    int blocks = 0;
    for (int i = 0; i < parts.count; ++i) { blocks += (parts.at[i].rows + rows - 1) / rows; }
    return blocks;
}

// Block b: kWarpRows kWarps<S> rows of one matrix. Only a call with an MXFP8 part takes the kernel
// with the MXFP8 reader, so that BF16 and 12-bit calls run the code they run without it. A block of
// rows of one part reads one form, so all its threads reach the staging's barrier (project_rows).
template <int N, bool Mxfp8, bool S>
__global__ void __launch_bounds__(32 * kWarps<S>)
    project_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    constexpr int kRows = kWarps<S> * kWarpRows;
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kRows - 1) / kRows) {
        tile -= (parts.at[which++].rows + kRows - 1) / kRows;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * kRows + (threadIdx.x >> 5) * kWarpRows;
    if (part.weights.coded) {
        project_rows<N, Form::Coded, S>(part, first, x, cols, n);
    } else if (Mxfp8 && part.weights.scales) {
        project_rows<N, Form::Mxfp8, S>(part, first, x, cols, n);
    } else {
        project_rows<N, Form::Words, S>(part, first, x, cols, n);
    }
}

// One to four tokens' inputs that fit in 48 KiB wait in shared memory, read by blocks of four warps
// (S): three such blocks share an SM where one block of eight warps with the inputs in registers
// fits, and the last wave of a grid is half as coarse.
template <bool Mxfp8, bool S>
void launch_projection(const Parts& parts, bool coded, const B* x, int cols, int n,
                       std::size_t staged, cudaStream_t stream) {
    const int blocks = blocks_of(parts, kWarps<S> * kWarpRows), threads = 32 * kWarps<S>;
    if (n == 1) {
        project_kernel<1, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if (n == 2 && !coded) { // on Blackwell the kernel for four reads 12-bit words faster
        project_kernel<2, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if (n <= 4) {
        project_kernel<4, Mxfp8, S><<<blocks, threads, staged, stream>>>(parts, x, cols, n);
    } else if constexpr (!S) {
        project_kernel<8, Mxfp8, false><<<blocks, threads, 0, stream>>>(parts, x, cols, n);
    }
}

template <bool Mxfp8>
void launch_projection(const Parts& parts, bool coded, const B* x, int cols, int n,
                       cudaStream_t stream) {
    const std::size_t staged = std::size_t(n) * cols * sizeof(B);
    if (n <= 4 && staged <= kStagedBytes) {
        launch_projection<Mxfp8, true>(parts, coded, x, cols, n, staged, stream);
    } else if (n <= 4) {
        launch_projection<Mxfp8, false>(parts, coded, x, cols, n, 0, stream);
    } else if ((cols % kChunk) == 0 && n <= 8) {
        launch_tc_sm70<8, Mxfp8>(parts, x, cols, n, stream);
    } else if ((cols % kChunk) == 0) {
        launch_tc_sm70<16, Mxfp8>(parts, x, cols, n, stream);
    } else if (n <= 8) {
        const int blocks = blocks_of(parts, 4 * kWarpRows);
        project_chunked_kernel<8, Mxfp8><<<blocks, 128, 2 * 8 * 32 * sizeof(uint4), stream>>>(
            parts, x, cols, n);
    } else {
        const int blocks = blocks_of(parts, 4 * kWarpRows);
        project_chunked_kernel<16, Mxfp8><<<blocks, 128, 2 * 16 * 32 * sizeof(uint4), stream>>>(
            parts, x, cols, n);
    }
}

// MXFP8 values as BF16 words, eight a thread (exact: the converter stores no value outside BF16's).
__global__ void __launch_bounds__(256)
    mxfp8_words(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
                std::int64_t eights, B* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= eights) { return; }
    const uint2 c  = reinterpret_cast<const uint2*>(codes)[i];
    const float s  = __uint_as_float((unsigned(scales[i / 4]) + 8u) << 23);
    unsigned w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x =
            __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8((j < 2 ? c.x : c.y) >> 16 * (j & 1)));
        w[j] = pack(x.x * s, x.y * s);
    }
    reinterpret_cast<uint4*>(out)[i] = {w[0], w[1], w[2], w[3]};
}

__global__ void __launch_bounds__(256)
    mxfp8_words_fp16(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
                     std::int64_t eights, B* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= eights) { return; }
    const uint2 c  = reinterpret_cast<const uint2*>(codes)[i];
    const float s  = __uint_as_float((unsigned(scales[i / 4]) + 8u) << 23);
    unsigned w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x =
            __half22float2(ops::kv_cache_fp8_code2_to_half2_x2m8((j < 2 ? c.x : c.y) >> 16 * (j & 1)));
        const float lo  = fminf(fmaxf(x.x * s, -65504.0f), 65504.0f);
        const float hi  = fminf(fmaxf(x.y * s, -65504.0f), 65504.0f);
        const __half2 h = __floats2half2_rn(lo, hi);
        w[j]            = *reinterpret_cast<const unsigned*>(&h);
    }
    reinterpret_cast<uint4*>(out)[i] = {w[0], w[1], w[2], w[3]};
}

} // namespace

void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream) {
    if (count < 1 || count > projection_parts || n < 1 || n > projection_tokens || cols % kChunk) {
        throw std::logic_error("Mistral 5 projections: invalid shape");
    }
    Parts parts;
    parts.count = count;
    bool coded  = false, mxfp8 = false;
    for (int i = 0; i < count; ++i) {
        parts.at[i] = list[i];
        coded |= list[i].weights.coded;
        mxfp8 |= list[i].weights.scales != nullptr;
    }
    if (mxfp8) {
        launch_projection<true>(parts, coded, x, cols, n, stream);
    } else {
        launch_projection<false>(parts, coded, x, cols, n, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void decode(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream) {
    const auto* codes =
        static_cast<const unsigned char*>(matrix.data) + matrix_bytes(matrix, first, cols);
    const std::int64_t values = std::int64_t(rows) * cols;
    if (matrix.coded) {
        ops::detail::launch_coded_decode(kChunk, codes, values, out, stream);
        return;
    }
    if (!matrix.scales || cols % 32) { throw std::logic_error("Mistral 5: no encoded matrix"); }
    const auto eights = values / 8;
    mxfp8_words<<<unsigned((eights + 255) / 256), 256, 0, stream>>>(
        codes, static_cast<const unsigned char*>(matrix.scales) + std::int64_t(first) * cols / 32,
        eights, out);
    CUDA_CHECK(cudaGetLastError());
}

void decode_fp16(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream) {
    const auto* codes =
        static_cast<const unsigned char*>(matrix.data) + matrix_bytes(matrix, first, cols);
    const std::int64_t values = std::int64_t(rows) * cols;
    if (matrix.coded) {
        ops::detail::launch_coded_decode_fp16(kChunk, codes, values, out, stream);
        return;
    }
    if (!matrix.scales || cols % 32) { throw std::logic_error("Mistral 5: cannot decode matrix"); }
    const auto* scales =
        static_cast<const unsigned char*>(matrix.scales) + std::int64_t(first) * (cols / 32);
    const std::int64_t eights = values / 8;
    mxfp8_words_fp16<<<unsigned((eights + 255) / 256), 256, 0, stream>>>(codes, scales, eights, out);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// ggml's Q8_0 rounding, a warp a 32-value block: the block's largest magnitude over 127 as the
// binary16 scale, each value times the FP32 scale's reciprocal rounded half away from zero.
__global__ void round_q8_0_kernel(const B* x, std::int64_t blocks, unsigned char* out) {
    const std::int64_t block = (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (block >= blocks) { return; }
    const int lane = int(threadIdx.x % 32);
    const float v  = __bfloat162float(x[block * 32 + lane]);
    float most     = fabsf(v);
    for (int o = 16; o; o /= 2) { most = fmaxf(most, __shfl_xor_sync(~0U, most, o)); }
    const float d   = most / 127.F;
    const float inv = d != 0.F ? 1.F / d : 0.F;
    unsigned char* q = out + block * 34;
    if (lane == 0) { *reinterpret_cast<__half*>(q) = __float2half_rn(d); }
    reinterpret_cast<signed char*>(q + 2)[lane] = static_cast<signed char>(roundf(v * inv));
}

} // namespace

void round_q8_0(const B* x, std::int64_t values, void* out, cudaStream_t stream) {
    const std::int64_t blocks = values / 32;
    if (values % 32 || blocks == 0) {
        throw std::logic_error("Mistral 5: Q8_0 rows need whole 32-value blocks");
    }
    round_q8_0_kernel<<<unsigned((blocks + 7) / 8), 256, 0, stream>>>(
        x, blocks, static_cast<unsigned char*>(out));
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void add_bf16_kernel(B* __restrict__ dst, const B* __restrict__ src,
                                std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void concat_halves_kernel(B* __restrict__ dst, const B* __restrict__ left,
                                     const B* __restrict__ right, int half_cols, int rows) {
    const std::int64_t total = std::int64_t(rows) * half_cols;
    const std::int64_t i     = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) { return; }
    const int row = int(i / half_cols);
    const int col = int(i % half_cols);
    const std::int64_t out_row = std::int64_t(row) * (2 * half_cols);
    dst[out_row + col]             = left[i];
    dst[out_row + half_cols + col] = right[i];
}

__global__ void quantize_mxfp8_kernel(const B* __restrict__ x, unsigned char* __restrict__ codes,
                                      unsigned char* __restrict__ scales, std::int64_t blocks) {
    const std::int64_t block = (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (block >= blocks) { return; }
    const int lane = int(threadIdx.x & 31);
    const float v  = __bfloat162float(x[block * 32 + lane]);
    float most     = fabsf(v);
    for (int o = 16; o; o /= 2) { most = fmaxf(most, __shfl_xor_sync(~0U, most, o)); }
    unsigned char sc = 0;
    float inv        = 0.0F;
    if (most > 0.0F) {
        const float raw    = most / 448.0F;
        const unsigned raw_u = __float_as_uint(raw);
        int exp            = int((raw_u >> 23) & 0xffU) - 127;
        if ((raw_u & 0x7fffffU) != 0) { ++exp; }
        int biased = exp + 127;
        if (biased < 1) { biased = 1; }
        if (biased > 246) { biased = 246; }
        sc  = static_cast<unsigned char>(biased);
        inv = __uint_as_float(static_cast<unsigned>(254 - biased) << 23);
    }
    if (lane == 0) { scales[block] = sc; }
    codes[block * 32 + lane] = ops::kv_cache_fp8_quant_code(v, inv);
}

} // namespace

void add_bf16(B* dst, const B* src, std::int64_t count, cudaStream_t stream) {
    if (count <= 0) { return; }
    add_bf16_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(dst, src, count);
    CUDA_CHECK(cudaGetLastError());
}

namespace {
__global__ void add_fp32_to_bf16_kernel(B* __restrict__ dst, const float* __restrict__ a,
                                        const float* __restrict__ b, std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    dst[i] = __float2bfloat16(a[i] + b[i]);
}
} // namespace

void add_fp32_to_bf16(B* dst, const float* a, const float* b, std::int64_t count,
                      cudaStream_t stream) {
    if (count <= 0) { return; }
    add_fp32_to_bf16_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(dst, a, b, count);
    CUDA_CHECK(cudaGetLastError());
}

void concat_halves(B* dst, const B* left, const B* right, int half_cols, int rows,
                   cudaStream_t stream) {
    const std::int64_t total = std::int64_t(rows) * half_cols;
    if (total <= 0) { return; }
    concat_halves_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(
        dst, left, right, half_cols, rows);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ __forceinline__ void spin_local_flag(unsigned* local_flag) {
    volatile unsigned* vf = local_flag;
    unsigned long long t0 = clock64();
    unsigned spins        = 0;
    while (*vf == 0U) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(128u);
#endif
        if ((++spins & 4095U) == 0U) {
            if (clock64() - t0 > 30000000000ULL) {
                printf("ninfer: mistral5 direct P2P wait timed out\n");
                __trap();
            }
        }
    }
    __threadfence_system();
    *vf = 0U;
}

__global__ void p2p_push_single_kernel(uint4* __restrict__ peer_dst,
                                       const uint4* __restrict__ local_src,
                                       std::size_t vecs, unsigned* peer_flag) {
    for (std::size_t i = threadIdx.x; i < vecs; i += blockDim.x) { peer_dst[i] = local_src[i]; }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile unsigned*>(peer_flag) = 1U;
    }
}

__global__ void p2p_push_multi_kernel(uint4* __restrict__ peer_dst,
                                      const uint4* __restrict__ local_src,
                                      std::size_t vecs, unsigned* local_done,
                                      unsigned* peer_flag) {
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vecs; i += stride) {
        peer_dst[i] = local_src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const unsigned prev = atomicAdd(local_done, 1U);
        if (prev + 1U == gridDim.x) {
            *local_done                                      = 0U;
            *reinterpret_cast<volatile unsigned*>(peer_flag) = 1U;
        }
    }
}

__global__ void p2p_wait_kernel(unsigned* local_flag) {
    if (threadIdx.x == 0) { spin_local_flag(local_flag); }
}

__global__ void p2p_wait_add_fp32_to_bf16_single_kernel(unsigned* local_flag, B* __restrict__ dst,
                                                        const float* __restrict__ a,
                                                        const float* __restrict__ b,
                                                        std::int64_t count) {
    if (threadIdx.x == 0) { spin_local_flag(local_flag); }
    __syncthreads();
    const std::int64_t quads = count / 4;
    const auto* a4           = reinterpret_cast<const float4*>(a);
    const auto* b4           = reinterpret_cast<const float4*>(b);
    auto* d2                 = reinterpret_cast<uint2*>(dst);
    for (std::int64_t i = threadIdx.x; i < quads; i += blockDim.x) {
        const float4 va = a4[i], vb = b4[i];
        d2[i] = {pack(va.x + vb.x, va.y + vb.y), pack(va.z + vb.z, va.w + vb.w)};
    }
}

__global__ void p2p_wait_add_bf16_single_kernel(unsigned* local_flag, B* __restrict__ dst,
                                                const B* __restrict__ src, std::int64_t count) {
    if (threadIdx.x == 0) { spin_local_flag(local_flag); }
    __syncthreads();
    for (std::int64_t i = threadIdx.x; i < count; i += blockDim.x) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

} // namespace

__global__ void p2p_push_fused_down_single_kernel(uint4* __restrict__ dst,
                                                  const uint4* __restrict__ x, std::size_t xv,
                                                  const uint4* __restrict__ down, std::size_t dv,
                                                  const uint4* __restrict__ ids, std::size_t iv,
                                                  const uint4* __restrict__ wt, std::size_t wv,
                                                  unsigned* peer_flag) {
    const std::size_t total = xv + dv + iv + wv;
    for (std::size_t i = threadIdx.x; i < total; i += blockDim.x) {
        if (i < xv) {
            dst[i] = x[i];
        } else if (i < xv + dv) {
            dst[i] = down[i - xv];
        } else if (i < xv + dv + iv) {
            dst[i] = ids[i - xv - dv];
        } else {
            dst[i] = wt[i - xv - dv - iv];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile unsigned*>(peer_flag) = 1U;
    }
}

__global__ void p2p_push_fused_down_multi_kernel(uint4* __restrict__ dst,
                                                 const uint4* __restrict__ x, std::size_t xv,
                                                 const uint4* __restrict__ down, std::size_t dv,
                                                 const uint4* __restrict__ ids, std::size_t iv,
                                                 const uint4* __restrict__ wt, std::size_t wv,
                                                 unsigned* local_done, unsigned* peer_flag) {
    const std::size_t total  = xv + dv + iv + wv;
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        if (i < xv) {
            dst[i] = x[i];
        } else if (i < xv + dv) {
            dst[i] = down[i - xv];
        } else if (i < xv + dv + iv) {
            dst[i] = ids[i - xv - dv];
        } else {
            dst[i] = wt[i - xv - dv - iv];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const unsigned prev = atomicAdd(local_done, 1U);
        if (prev + 1U == gridDim.x) {
            *local_done                                      = 0U;
            *reinterpret_cast<volatile unsigned*>(peer_flag) = 1U;
        }
    }
}

void p2p_push_fused_down(void* peer_dst, const void* x, std::size_t x_b, const void* down,
                         std::size_t down_b, const void* ids, std::size_t ids_b,
                         const void* weights, std::size_t wt_b, unsigned* local_done,
                         unsigned* peer_flag, cudaStream_t stream) {
    const std::size_t xv = x_b / sizeof(uint4), dv = down_b / sizeof(uint4),
                      iv = ids_b / sizeof(uint4), wv = wt_b / sizeof(uint4);
    const std::size_t total = xv + dv + iv + wv;
    if (total <= 4096) {
        p2p_push_fused_down_single_kernel<<<1, 256, 0, stream>>>(
            static_cast<uint4*>(peer_dst), static_cast<const uint4*>(x), xv,
            static_cast<const uint4*>(down), dv, static_cast<const uint4*>(ids), iv,
            static_cast<const uint4*>(weights), wv, peer_flag);
    } else {
        const unsigned blocks = unsigned(std::min<std::size_t>((total + 255) / 256, 80));
        p2p_push_fused_down_multi_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<uint4*>(peer_dst), static_cast<const uint4*>(x), xv,
            static_cast<const uint4*>(down), dv, static_cast<const uint4*>(ids), iv,
            static_cast<const uint4*>(weights), wv, local_done, peer_flag);
    }
    CUDA_CHECK(cudaGetLastError());
}

void p2p_push(void* peer_dst, const void* local_src, std::size_t bytes, unsigned* local_done,
              unsigned* peer_flag, cudaStream_t stream) {
    const std::size_t vecs = bytes / sizeof(uint4);
    if (vecs <= 4096) {
        p2p_push_single_kernel<<<1, 256, 0, stream>>>(
            static_cast<uint4*>(peer_dst), static_cast<const uint4*>(local_src), vecs, peer_flag);
    } else {
        const unsigned blocks = unsigned(std::min<std::size_t>((vecs + 255) / 256, 80));
        p2p_push_multi_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<uint4*>(peer_dst), static_cast<const uint4*>(local_src), vecs, local_done,
            peer_flag);
    }
    CUDA_CHECK(cudaGetLastError());
}

void p2p_wait(unsigned* local_flag, cudaStream_t stream) {
    p2p_wait_kernel<<<1, 1, 0, stream>>>(local_flag);
    CUDA_CHECK(cudaGetLastError());
}

void p2p_wait_add_fp32_to_bf16(unsigned* local_flag, B* dst, const float* a, const float* b,
                               std::int64_t count, cudaStream_t stream) {
    if (count <= 0) { return; }
    if (count <= 16384) {
        p2p_wait_add_fp32_to_bf16_single_kernel<<<1, 256, 0, stream>>>(local_flag, dst, a, b, count);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    p2p_wait(local_flag, stream);
    add_fp32_to_bf16(dst, a, b, count, stream);
}

void p2p_wait_add_bf16(unsigned* local_flag, B* dst, const B* src, std::int64_t count,
                       cudaStream_t stream) {
    if (count <= 0) { return; }
    if (count <= 16384) {
        p2p_wait_add_bf16_single_kernel<<<1, 256, 0, stream>>>(local_flag, dst, src, count);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    p2p_wait(local_flag, stream);
    add_bf16(dst, src, count, stream);
}

__global__ void p2p_ring_next_tag_kernel(unsigned* tag) {
    if (threadIdx.x == 0) { *tag += 1u; }
}

__device__ __forceinline__ unsigned short bf16_bits(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float bits_to_float(unsigned short b) {
    return __bfloat162float(__ushort_as_bfloat16(b));
}

__device__ __forceinline__ void p2p_spin_pause(unsigned ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(ns);
#else
    (void)ns;
#endif
}

__global__ void p2p_ring2_wait_one_kernel(const std::uint64_t* __restrict__ my_in,
                                          const unsigned* __restrict__ tag_ptr,
                                          unsigned call_id) {
    const unsigned tag15        = (((*tag_ptr) * 256u + call_id) & 0x7fffu) | 0x8000u;
    const std::uint64_t* my_buf = my_in + std::size_t(call_id & 3u) * kRingStride;
    const long long t0          = clock64();
    for (;;) {
        const std::uint64_t r = *reinterpret_cast<const volatile std::uint64_t*>(my_buf);
        if (unsigned(r >> 48) == tag15) { break; }
        if (clock64() - t0 > 4000000000LL) { break; }
        p2p_spin_pause(512u);
    }
}

__global__ void __launch_bounds__(256)
    p2p_ring2_allreduce_fp32_to_bf16_kernel(std::uint64_t* __restrict__ my_in,
                                            std::uint64_t* __restrict__ peer_in,
                                            const float* __restrict__ local_in,
                                            const B* __restrict__ extra_bf16,
                                            B* __restrict__ local_dst, int count,
                                            const unsigned* __restrict__ tag_ptr,
                                            unsigned call_id) {
    const unsigned tag15 = (((*tag_ptr) * 256u + call_id) & 0x7fffu) | 0x8000u;
    const std::size_t off = std::size_t(call_id & 3u) * kRingStride;
    std::uint64_t* my_buf   = my_in + off;
    std::uint64_t* peer_buf = peer_in + off;
    const int triples       = (count + 2) / 3;
    const int stride        = gridDim.x * blockDim.x;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < triples; e += stride) {
        const int j = e * 3;
        const float l0 = j < count ? (local_in[j] + (extra_bf16 ? __bfloat162float(extra_bf16[j]) : 0.f)) : 0.f;
        const float l1 = j + 1 < count ? (local_in[j + 1] + (extra_bf16 ? __bfloat162float(extra_bf16[j + 1]) : 0.f)) : 0.f;
        const float l2 = j + 2 < count ? (local_in[j + 2] + (extra_bf16 ? __bfloat162float(extra_bf16[j + 2]) : 0.f)) : 0.f;
        const unsigned short b0 = j < count ? bf16_bits(l0) : 0;
        const unsigned short b1 = j + 1 < count ? bf16_bits(l1) : 0;
        const unsigned short b2 = j + 2 < count ? bf16_bits(l2) : 0;
        const std::uint64_t w = std::uint64_t(b0) | (std::uint64_t(b1) << 16) |
                                (std::uint64_t(b2) << 32) | (std::uint64_t(tag15) << 48);
        *reinterpret_cast<volatile std::uint64_t*>(peer_buf + e) = w;
        const long long t0 = clock64();
        std::uint64_t r;
        for (;;) {
            r = *reinterpret_cast<const volatile std::uint64_t*>(my_buf + e);
            if (unsigned(r >> 48) == tag15) { break; }
            if (clock64() - t0 > 4000000000LL) { break; }
            p2p_spin_pause(128u);
        }
        *reinterpret_cast<volatile std::uint64_t*>(my_buf + e) = 0ULL;
        const float p0 = bits_to_float(std::uint16_t(r));
        const float p1 = bits_to_float(std::uint16_t(r >> 16));
        const float p2 = bits_to_float(std::uint16_t(r >> 32));
        if (j < count) { local_dst[j] = __float2bfloat16_rn(bits_to_float(b0) + p0); }
        if (j + 1 < count) { local_dst[j + 1] = __float2bfloat16_rn(bits_to_float(b1) + p1); }
        if (j + 2 < count) { local_dst[j + 2] = __float2bfloat16_rn(bits_to_float(b2) + p2); }
    }
}

__global__ void __launch_bounds__(256)
    p2p_ring2_bcast_send_bf16_kernel(std::uint64_t* __restrict__ peer_in,
                                     const B* __restrict__ local_src, int count,
                                     const unsigned* __restrict__ tag_ptr, unsigned call_id) {
    const unsigned tag15 = (((*tag_ptr) * 256u + call_id) & 0x7fffu) | 0x8000u;
    std::uint64_t* peer_buf = peer_in + std::size_t(call_id & 3u) * kRingStride;
    const int triples       = (count + 2) / 3;
    const int stride        = gridDim.x * blockDim.x;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < triples; e += stride) {
        const int j = e * 3;
        const unsigned short b0 = j < count ? __bfloat16_as_ushort(local_src[j]) : 0;
        const unsigned short b1 = j + 1 < count ? __bfloat16_as_ushort(local_src[j + 1]) : 0;
        const unsigned short b2 = j + 2 < count ? __bfloat16_as_ushort(local_src[j + 2]) : 0;
        const std::uint64_t w = std::uint64_t(b0) | (std::uint64_t(b1) << 16) |
                                (std::uint64_t(b2) << 32) | (std::uint64_t(tag15) << 48);
        *reinterpret_cast<volatile std::uint64_t*>(peer_buf + e) = w;
    }
}

__global__ void __launch_bounds__(256)
    p2p_ring2_bcast_recv_bf16_kernel(std::uint64_t* __restrict__ my_in, B* __restrict__ local_dst,
                                     int count, const unsigned* __restrict__ tag_ptr,
                                     unsigned call_id) {
    const unsigned tag15 = (((*tag_ptr) * 256u + call_id) & 0x7fffu) | 0x8000u;
    std::uint64_t* my_buf   = my_in + std::size_t(call_id & 3u) * kRingStride;
    const int triples       = (count + 2) / 3;
    const int stride        = gridDim.x * blockDim.x;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < triples; e += stride) {
        const int j        = e * 3;
        const long long t0 = clock64();
        std::uint64_t r;
        for (;;) {
            r = *reinterpret_cast<const volatile std::uint64_t*>(my_buf + e);
            if (unsigned(r >> 48) == tag15) { break; }
            if (clock64() - t0 > 4000000000LL) { break; }
            p2p_spin_pause(128u);
        }
        *reinterpret_cast<volatile std::uint64_t*>(my_buf + e) = 0ULL;
        if (j < count) { local_dst[j] = __ushort_as_bfloat16(std::uint16_t(r)); }
        if (j + 1 < count) { local_dst[j + 1] = __ushort_as_bfloat16(std::uint16_t(r >> 16)); }
        if (j + 2 < count) { local_dst[j + 2] = __ushort_as_bfloat16(std::uint16_t(r >> 32)); }
    }
}

void p2p_ring_next_tag(unsigned* tag, cudaStream_t stream) {
    p2p_ring_next_tag_kernel<<<1, 1, 0, stream>>>(tag);
    CUDA_CHECK(cudaGetLastError());
}

void p2p_ring2_allreduce_fp32_to_bf16(std::uint64_t* my_in, std::uint64_t* peer_in,
                                      const float* local_in, B* local_dst, int count,
                                      const unsigned* tag_ptr, unsigned call_id,
                                      cudaStream_t stream, const B* extra_bf16) {
    if (count <= 0) { return; }
    const int triples = (count + 2) / 3;
    const unsigned blocks = unsigned(std::min((triples + 255) / 256, 16));
    p2p_ring2_allreduce_fp32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(
        my_in, peer_in, local_in, extra_bf16, local_dst, count, tag_ptr, call_id);
    CUDA_CHECK(cudaGetLastError());
}

void p2p_ring2_bcast_send_bf16(std::uint64_t* peer_in, const B* local_src, int count,
                               const unsigned* tag_ptr, unsigned call_id, cudaStream_t stream) {
    if (count <= 0) { return; }
    const int triples = (count + 2) / 3;
    const unsigned blocks = unsigned(std::min((triples + 255) / 256, 16));
    p2p_ring2_bcast_send_bf16_kernel<<<blocks, 256, 0, stream>>>(
        peer_in, local_src, count, tag_ptr, call_id);
    CUDA_CHECK(cudaGetLastError());
}

void p2p_ring2_bcast_recv_bf16(std::uint64_t* my_in, B* local_dst, int count,
                               const unsigned* tag_ptr, unsigned call_id, cudaStream_t stream) {
    if (count <= 0) { return; }
    const int triples = (count + 2) / 3;
    const unsigned blocks = unsigned(std::min((triples + 255) / 256, 16));
    p2p_ring2_wait_one_kernel<<<1, 1, 0, stream>>>(my_in, tag_ptr, call_id);
    p2p_ring2_bcast_recv_bf16_kernel<<<blocks, 256, 0, stream>>>(
        my_in, local_dst, count, tag_ptr, call_id);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_mxfp8(const B* x, unsigned char* codes, unsigned char* scales, std::int64_t values,
                    cudaStream_t stream) {
    const std::int64_t blocks = values / 32;
    if (values % 32 || blocks == 0) {
        throw std::logic_error("Mistral 5: MXFP8 rows need whole 32-value blocks");
    }
    quantize_mxfp8_kernel<<<unsigned((blocks + 7) / 8), 256, 0, stream>>>(
        x, codes, scales, blocks);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ __forceinline__ bool half_argmax_better(float v, std::int32_t r, float best_v,
                                                   std::int32_t best_r) {
    return (v > best_v) || (v == best_v && r < best_r);
}

__device__ __forceinline__ void half_argmax_join(float& m, float& s, std::int32_t& r,
                                                 float om, float os, std::int32_t orow) {
    const float top = fmaxf(m, om);
    if (top > -3.402823466e+38F) {
        s = (m <= -3.402823466e+38F ? s : s * expf(m - top)) +
            (om <= -3.402823466e+38F ? os : os * expf(om - top));
    } else {
        s += os;
    }
    if (half_argmax_better(om, orow, m, r)) { r = orow; }
    m = top;
}

__global__ void __launch_bounds__(256)
    half_argmax_tile_kernel(const B* __restrict__ logits, HalfArgmax* __restrict__ partials,
                            int half_v) {
    const int col = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const B* row_base = logits + std::int64_t(col) * half_v;
    const int stride  = int(gridDim.x) * 256 * 4;
    float maximum     = -CUDART_INF_F;
    std::int32_t best = INT_MAX;
    for (int base = (int(blockIdx.x) * 256 + tid) * 4; base < half_v; base += stride) {
        const uint2 bits = *reinterpret_cast<const uint2*>(row_base + base);
        const float2 a   = pair_of(bits.x);
        const float2 b   = pair_of(bits.y);
        const float vals[4] = {a.x, a.y, b.x, b.y};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (half_argmax_better(vals[i], base + i, maximum, best)) {
                maximum = vals[i];
                best    = base + i;
            }
        }
    }
    __shared__ float sm_max[8], sm_sum[8];
    __shared__ std::int32_t sm_row[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om     = __shfl_down_sync(0xffffffffU, maximum, off);
        const std::int32_t orow = __shfl_down_sync(0xffffffffU, best, off);
        if (lane < off && half_argmax_better(om, orow, maximum, best)) {
            maximum = om;
            best    = orow;
        }
    }
    if (lane == 0) {
        sm_max[warp] = maximum;
        sm_row[warp] = best;
    }
    __syncthreads();
    maximum = sm_max[0];
    best    = sm_row[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (half_argmax_better(sm_max[w], sm_row[w], maximum, best)) {
            maximum = sm_max[w];
            best    = sm_row[w];
        }
    }
    float sum = 0.0F;
    for (int base = (int(blockIdx.x) * 256 + tid) * 4; base < half_v; base += stride) {
        const uint2 bits = *reinterpret_cast<const uint2*>(row_base + base);
        const float2 a   = pair_of(bits.x);
        const float2 b   = pair_of(bits.y);
        sum += expf(a.x - maximum) + expf(a.y - maximum) + expf(b.x - maximum) +
               expf(b.y - maximum);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { sum += __shfl_down_sync(0xffffffffU, sum, off); }
    if (lane == 0) { sm_sum[warp] = sum; }
    __syncthreads();
    if (tid == 0) {
        float tot = sm_sum[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) { tot += sm_sum[w]; }
        partials[std::int64_t(col) * int(gridDim.x) + int(blockIdx.x)] = {maximum, tot, best, 0};
    }
}

__global__ void __launch_bounds__(128)
    half_argmax_join_p2p_push_kernel(const HalfArgmax* __restrict__ partials, int tiles,
                                     int row_offset, HalfArgmax* __restrict__ peer_dst,
                                     unsigned* local_done, unsigned* peer_flag) {
    const int col  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const HalfArgmax* p = partials + std::int64_t(col) * tiles;
    float m = -CUDART_INF_F, s = 0.0F;
    std::int32_t r = INT_MAX;
    for (int i = tid; i < tiles; i += 128) {
        const HalfArgmax h = p[i];
        half_argmax_join(m, s, r, h.max_val, h.sum_exp, h.row);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om     = __shfl_down_sync(0xffffffffU, m, off);
        const float os     = __shfl_down_sync(0xffffffffU, s, off);
        const std::int32_t orow = __shfl_down_sync(0xffffffffU, r, off);
        if (lane < off) { half_argmax_join(m, s, r, om, os, orow); }
    }
    __shared__ float sm_m[4], sm_s[4];
    __shared__ std::int32_t sm_r[4];
    if (lane == 0) {
        sm_m[warp] = m;
        sm_s[warp] = s;
        sm_r[warp] = r;
    }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < 4; ++w) { half_argmax_join(m, s, r, sm_m[w], sm_s[w], sm_r[w]); }
        const std::int32_t gr = (r == INT_MAX) ? INT_MAX : (r + row_offset);
        peer_dst[col]         = {m, s, gr, 0};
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

__global__ void __launch_bounds__(128)
    half_argmax_join_merge_kernel(const HalfArgmax* __restrict__ local_partials, int tiles,
                                  const HalfArgmax* __restrict__ peer_partials,
                                  std::int32_t* __restrict__ out_ids,
                                  float* __restrict__ out_logprobs) {
    const int col  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const HalfArgmax* p = local_partials + std::int64_t(col) * tiles;
    float m = -CUDART_INF_F, s = 0.0F;
    std::int32_t r = INT_MAX;
    for (int i = tid; i < tiles; i += 128) {
        const HalfArgmax h = p[i];
        half_argmax_join(m, s, r, h.max_val, h.sum_exp, h.row);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om     = __shfl_down_sync(0xffffffffU, m, off);
        const float os     = __shfl_down_sync(0xffffffffU, s, off);
        const std::int32_t orow = __shfl_down_sync(0xffffffffU, r, off);
        if (lane < off) { half_argmax_join(m, s, r, om, os, orow); }
    }
    __shared__ float sm_m[4], sm_s[4];
    __shared__ std::int32_t sm_r[4];
    if (lane == 0) {
        sm_m[warp] = m;
        sm_s[warp] = s;
        sm_r[warp] = r;
    }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < 4; ++w) { half_argmax_join(m, s, r, sm_m[w], sm_s[w], sm_r[w]); }
        const HalfArgmax peer = peer_partials[col];
        half_argmax_join(m, s, r, peer.max_val, peer.sum_exp, peer.row);
        if (r == INT_MAX) {
            r = 0;
            s = CUDART_NAN_F;
        }
        out_ids[col]      = r;
        out_logprobs[col] = -logf(s);
    }
}

} // namespace

void half_argmax_push_p2p(const B* logits, int half_v, int n, int row_offset, void* tile_scratch,
                          void* peer_dst, unsigned* local_done, unsigned* peer_flag,
                          cudaStream_t stream) {
    auto* parts = static_cast<HalfArgmax*>(tile_scratch);
    half_argmax_tile_kernel<<<dim3(kHalfArgmaxTiles, unsigned(n)), 256, 0, stream>>>(
        logits, parts, half_v);
    half_argmax_join_p2p_push_kernel<<<unsigned(n), 128, 0, stream>>>(
        parts, kHalfArgmaxTiles, row_offset, static_cast<HalfArgmax*>(peer_dst), local_done,
        peer_flag);
    CUDA_CHECK(cudaGetLastError());
}

void half_argmax_wait_merge(const B* logits, int half_v, int n, void* tile_scratch,
                            const void* peer_src, unsigned* local_flag, std::int32_t* out_ids,
                            float* out_logprobs, cudaStream_t stream) {
    auto* parts = static_cast<HalfArgmax*>(tile_scratch);
    half_argmax_tile_kernel<<<dim3(kHalfArgmaxTiles, unsigned(n)), 256, 0, stream>>>(
        logits, parts, half_v);
    p2p_wait(local_flag, stream);
    half_argmax_join_merge_kernel<<<unsigned(n), 128, 0, stream>>>(
        parts, kHalfArgmaxTiles, static_cast<const HalfArgmax*>(peer_src), out_ids, out_logprobs);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
