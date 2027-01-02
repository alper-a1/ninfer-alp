// The routed MXFP4 experts of a prompt chunk, with the pairs grouped by expert.
//
// An expert's rows are 17-byte blocks of 32 columns: an E8M0 scale and 32 E2M1 codes, the low
// nibble of code byte j column j and its high nibble column j + 16. Every E2M1 value is exact in
// BF16, so a block enters BF16 m16n8k16 products as its codes. The products of one block start from
// zero, take the block's scale in FP32 and join the row's FP32 sum in column order: a sum depends
// only on its row and its pair, not on the pairs around it.
#include "models/mistral5/device_math.cuh"
#include "models/mistral5/experts_qpn_sm70.cuh"

#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "ops/common/device_tier.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kRows = 64, kPairs = 128, kCols = 32, kPitch = kCols + 8, kWarps = 8, kStages = 3;
constexpr int kBlock = 17;

__device__ __forceinline__ float block_scale(unsigned exponent) {
    return exponent ? __uint_as_float(exponent << 23) : 0x1p-127f;
}

// Four codes, one a byte of `codes` from bit `shift`, as BF16 pairs.
__device__ __forceinline__ void codes_bf16(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick          = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    // The low and the high bytes of 0, .5, 1, 1.5, 2, 3, 4 and 6.
    const unsigned low  = __byte_perm(0xC0800000u, 0xC0804000u, pick);
    const unsigned high = __byte_perm(0x3F3F3F00u, 0x40404040u, pick) | (codes & 0x08080808u) << 4;
    a                   = __byte_perm(low, high, 0x5140);
    b                   = __byte_perm(low, high, 0x7362);
}

// A lane's part of a step of 32 columns of a column tile (kDownTile rows; QuantLayout::ColumnTiles)
// in the grouped kernels: lane 16 h + c of warp g takes columns 2 c and 2 c + 1 of the four rows
// from 8 g + 4 h, one nibble of a word a column. The first kDownTile threads take the rows' scales.
struct TileLane {
    int column = 0, shift = 0, row = 0;

    __device__ __forceinline__ TileLane(int warp, int lane)
        : column(2 * (lane & 15)), shift(4 * (lane >> 4)), row(8 * warp + 4 * (lane >> 4)) {}

    __device__ __forceinline__ void fetch(const unsigned char* block, int tid, unsigned& low,
                                          unsigned& high, unsigned& scale) const {
        const auto* codes = block + kDownTile + column * (kDownTile / 2) + (row & ~7) / 2;
        low               = *reinterpret_cast<const unsigned*>(codes);
        high              = *reinterpret_cast<const unsigned*>(codes + kDownTile / 2);
        if (tid < kDownTile) { scale = block[tid]; }
    }

    // The two columns' values, 16 bits each, rows two to a word: `a` the first column's, `b` the
    // second's.
    template <class T, int Rows, int Pitch>
    __device__ __forceinline__ void put(T (&rows)[Rows][Pitch], uint2 a, uint2 b) const {
        static_assert(sizeof(T) == 2);
        const auto two = [&](int i, unsigned pair) {
            *reinterpret_cast<unsigned*>(&rows[row + i][column]) = pair;
        };
        two(0, __byte_perm(a.x, b.x, 0x5410));
        two(1, __byte_perm(a.x, b.x, 0x7632));
        two(2, __byte_perm(a.y, b.y, 0x5410));
        two(3, __byte_perm(a.y, b.y, 0x7632));
    }
};

// Block (row tile, active slot): Rows rows of one expert against its pairs, 128 at a time for 64
// rows and 64 at a time for 128. Thread (row, quarter) unpacks eight codes of its row a step, and
// of the row 64 below in a tile of 128, from two aligned words loaded two steps ahead. Staged, it
// also stores a quarter step of the inputs of a pair, or of two, loaded with them; otherwise the
// inputs arrive in three cp.async stages. Tiled, the rows are a column tile (TileLane).
template <int K, int N, bool Up, int Rows, bool Staged, bool Tiled = false>
__global__ void __launch_bounds__(kWarps * 32, 2)
    grouped_kernel(Weight base, const void* const* table, int count, const int* __restrict__ bounds,
                   const int* __restrict__ sorted, const int* __restrict__ active,
                   const int* __restrict__ active_count, const B* __restrict__ x,
                   B* __restrict__ y, int routes) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    // A tile's pairs, and the sets of 64 rows and of 64 pairs a thread loads.
    constexpr int kTile = kRows * kPairs / Rows, kRowSets = Rows / 64, kPairSets = kTile / 64;
    constexpr int kRowWarps = Rows / 32;
    static_assert(N % Rows == 0 && K % kCols == 0 && K / kCols % 2 == 0 &&
                  kRowWarps * kTile / 32 == kWarps);
    static_assert(!Tiled || (!Up && Rows == kDownTile));
    if (int(blockIdx.y) >= *active_count) { return; }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock;
    __shared__ __align__(16) B ws[2][Rows][kPitch];
    __shared__ float scales[2][Rows];
    __shared__ __align__(16) B xs[Staged ? 2 : kStages][kTile][kPitch];
    const int e = active[blockIdx.y], begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp % kRowWarps, wn = warp / kRowWarps, row0 = blockIdx.x * Rows;
    const int own = tid >> 2, quarter = tid & 3;
    const TileLane part_of(warp, lane); // Tiled
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += Tiled ? row0 * kStride : (row0 + own) * kStride + 1 + 4 * quarter;

    struct Codes {
        unsigned low[kRowSets], high[kRowSets], scale[kRowSets];
        uint4 in[kPairSets];
    };

    const B* from[kPairSets];
    const auto fetch = [&](Codes& c, int step) {
        if (step >= kSteps) { return; }
        if constexpr (Tiled) {
            part_of.fetch(w + step * (kDownTile * kBlock), tid, c.low[0], c.high[0], c.scale[0]);
        } else {
#    pragma unroll
            for (int r = 0; r < kRowSets; ++r) {
                const auto* row = w + 64 * r * kStride + step * kBlock;
                const auto at   = reinterpret_cast<std::uintptr_t>(row);
                c.low[r]        = *reinterpret_cast<const unsigned*>(at & ~std::uintptr_t(3));
                c.high[r]       = *reinterpret_cast<const unsigned*>((at + 3) & ~std::uintptr_t(3));
                if (quarter == 0) { c.scale[r] = row[-1]; }
            }
        }
#    pragma unroll
        for (int i = 0; i < kPairSets; ++i) {
            if (Staged && from[i]) {
                c.in[i] = *reinterpret_cast<const uint4*>(from[i] + step * kCols);
            }
        }
    };
    const auto unpack = [&](const Codes& c, int step) {
        if (step >= kSteps) { return; }
        if constexpr (Tiled) {
            uint2 a, b;
            codes_bf16(c.low[0], part_of.shift, a.x, a.y);
            codes_bf16(c.high[0], part_of.shift, b.x, b.y);
            part_of.put(ws[step & 1], a, b);
            if (tid < kDownTile) { scales[step & 1][tid] = block_scale(c.scale[0]); }
        } else {
#    pragma unroll
            for (int r = 0; r < kRowSets; ++r) {
                const auto* at = w + 64 * r * kStride + step * kBlock;
                const unsigned shift = 8 * (unsigned(reinterpret_cast<std::uintptr_t>(at)) & 3);
                const unsigned codes = __funnelshift_rc(c.low[r], c.high[r], shift);
                uint2 a, b;
                codes_bf16(codes, 0, a.x, a.y);
                codes_bf16(codes, 4, b.x, b.y);
                B* row                                            = ws[step & 1][64 * r + own];
                *reinterpret_cast<uint2*>(row + 4 * quarter)      = a;
                *reinterpret_cast<uint2*>(row + 16 + 4 * quarter) = b;
                if (quarter == 0) { scales[step & 1][64 * r + own] = block_scale(c.scale[r]); }
            }
        }
#    pragma unroll
        for (int i = 0; i < kPairSets; ++i) {
            if (Staged && from[i]) {
                *reinterpret_cast<uint4*>(&xs[step & 1][64 * i + own][8 * quarter]) = c.in[i];
            }
        }
    };
    for (int g = begin; g < end; g += kTile) {
        const int n = min(kTile, end - g);
#    pragma unroll
        for (int i = 0; i < kPairSets; ++i) {
            const int p = 64 * i + own;
            from[i] = p < n ? x + std::int64_t(Up ? sorted[g + p] / routes : sorted[g + p]) * K +
                                  8 * quarter
                            : nullptr;
        }
        const auto load = [&](int step) {
            if constexpr (!Staged) {
                if (step < kSteps) {
#    pragma unroll
                    for (int i = 0; i < kPairSets; ++i) {
                        if (from[i]) {
                            ops::cp_async<16, ops::Cache::cg>(
                                &xs[step % kStages][64 * i + own][8 * quarter],
                                from[i] + step * kCols);
                        }
                    }
                }
                ops::cp_commit();
            }
        };
        const bool computes = 32 * wn < n;
        float acc[2][4][4];
#    pragma unroll
        for (int i = 0; i < 32; ++i) { acc[i / 16][i / 4 % 4][i % 4] = 0.f; }
        const auto run = [&](int step) {
            if (!computes) { return; }
            const auto& a_rows = ws[step & 1];
            const auto& b_rows = xs[Staged ? step & 1 : step % kStages];
            float part[2][4][4];
#    pragma unroll
            for (int i = 0; i < 32; ++i) { part[i / 16][i / 4 % 4][i % 4] = 0.f; }
#    pragma unroll
            for (int k = 0; k < kCols; k += 16) {
                unsigned a[2][4], b[4][2];
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
                    ops::ldmatrix_x4(
                        a[m][0], a[m][1], a[m][2], a[m][3],
                        ops::smem_addr(
                            &a_rows[32 * wm + 16 * m + (lane & 15)][k + 8 * (lane >> 4)]));
                    ops::ldmatrix_x4(
                        b[2 * m][0], b[2 * m][1], b[2 * m + 1][0], b[2 * m + 1][1],
                        ops::smem_addr(&b_rows[32 * wn + 16 * m + (lane & 7) + 8 * (lane >> 4)]
                                              [k + 8 * ((lane >> 3) & 1)]));
                }
#    pragma unroll
                for (int i = 0; i < 8; ++i) {
                    auto& c       = part[i / 4][i % 4];
                    const auto& u = a[i / 4];
                    ops::mma_bf16(c[0], c[1], c[2], c[3], u[0], u[1], u[2], u[3], b[i % 4][0],
                                  b[i % 4][1]);
                }
            }
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float scale = scales[step & 1][32 * wm + 16 * (i / 2) + 8 * (i % 2) + gid];
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float& sum = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                    sum        = fmaf(part[i / 2][j / 2][2 * (i % 2) + j % 2], scale, sum);
                }
            }
        };
        Codes even{}, odd{};
        __syncthreads(); // the previous pairs' last reads are done
        fetch(even, 0);
        fetch(odd, 1);
        load(0);
        load(1);
        unpack(even, 0);
        fetch(even, 2);
        const auto advance = [&](Codes& next, int step) {
            if constexpr (!Staged) { ops::cp_wait<kStages - 2>(); }
            __syncthreads(); // this step's rows and pairs are in place, the last step's read
            unpack(next, step + 1);
            fetch(next, step + 3);
            load(step + 2);
            run(step);
        };
        for (int step = 0; step < kSteps; step += 2) {
            advance(odd, step);
            advance(even, step + 1);
        }
        if (!computes) { continue; }
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = 32 * wn + 8 * (j / 2) + 2 * tig + j % 2;
            if (p >= n) { continue; }
            B* out = y + std::int64_t(sorted[g + p]) * N + row0 + 32 * wm + gid;
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sum                 = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                out[16 * (i / 2) + 8 * (i % 2)] =
                    __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
            }
        }
    }
#endif
}

// Four codes, one a byte of `codes` from bit `shift`, as FP16 pairs: every E2M1 value is exact in
// FP16 with a zero low byte.
__device__ __forceinline__ void codes_f16(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick          = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    // The high bytes of 0, .5, 1, 1.5, 2, 3, 4 and 6.
    const unsigned high =
        __byte_perm(0x3E3C3800u, 0x46444240u, pick) | (codes & 0x08080808u) << 4;
    a = __byte_perm(high, 0, 0x1404);
    b = __byte_perm(high, 0, 0x3424);
}

// factors[r] for row r of `x` (K BF16 values): the exponent of the power of two that brings the
// row's largest magnitude into [2^14, 2^15), at most 127; 0 for a row of zeros. Times it, every
// value of the row above 2^-31 of the largest is exactly an FP16 value.
template <int K>
__global__ void __launch_bounds__(256) factor_rows_kernel(const B* x, int* factors) {
    static_assert(K % 256 == 0);
    __shared__ unsigned most[8];
    const int t     = threadIdx.x;
    const auto* row = reinterpret_cast<const unsigned short*>(x) + std::int64_t(blockIdx.x) * K;
    unsigned high   = 0;
#pragma unroll
    for (int i = 0; i < K / 256; ++i) { high = max(high, unsigned(row[t + 256 * i]) & 0x7fffu); }
#pragma unroll
    for (int o = 16; o; o >>= 1) { high = max(high, __shfl_xor_sync(0xffffffffu, high, o)); }
    if ((t & 31) == 0) { most[t >> 5] = high; }
    __syncthreads();
    if (t == 0) {
#pragma unroll
        for (int i = 1; i < 8; ++i) { high = max(high, most[i]); }
        factors[blockIdx.x] = high ? min(141 - int(high >> 7), 127) : 0;
    }
}

// Turing's tensor cores multiply FP16 operands only (sm75_mma.cuh), so there a prompt's routed
// experts run as grouped_kernel's blocks do on FP16 ones: the codes as FP16 values, and each input
// row (a token's for the up products, a pair's for the down ones) times the power of two of its
// factor_rows_kernel exponent, which the sums give back before the squared ReLU and the BF16
// rounding. Turing has no cp.async: a step's inputs pass through registers two steps ahead, as its
// codes do, into two stages. Tiled as grouped_kernel's.
template <int K, int N, bool Up, bool Tiled = false>
__global__ void __launch_bounds__(kWarps * 32, 2)
    turing_grouped_kernel(Weight base, const void* const* table, int count,
                          const int* __restrict__ bounds, const int* __restrict__ sorted,
                          const int* __restrict__ active, const int* __restrict__ active_count,
                          const B* __restrict__ x, const int* __restrict__ factors,
                          B* __restrict__ y, int routes) {
#if defined(NINFER_SM75_DEVICE)
    static_assert(N % kRows == 0 && K % kCols == 0 && K / kCols % 2 == 0);
    static_assert(!Tiled || (!Up && kRows == kDownTile));
    if (int(blockIdx.y) >= *active_count) { return; }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock;
    __shared__ __align__(16) __half ws[2][kRows][kPitch];
    __shared__ float scales[2][kRows];
    __shared__ __align__(16) __half xs[2][kPairs][kPitch];
    const int e = active[blockIdx.y], begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp & 1, wn = warp >> 1, row0 = blockIdx.x * kRows;
    const int own = tid >> 2, quarter = tid & 3;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += Tiled ? row0 * kStride : (row0 + own) * kStride + 1 + 4 * quarter;
    const TileLane part_of(warp, lane); // Tiled

    struct Step {
        unsigned low, high, scale;
        uint4 in[2];
    };

    const B* from[2];
    float factor[2]; // 2^f of the rows from[] reads
    const auto fetch = [&](Step& c, int step) {
        if (step >= kSteps) { return; }
        if constexpr (Tiled) {
            part_of.fetch(w + step * (kDownTile * kBlock), tid, c.low, c.high, c.scale);
        } else {
            const auto at = reinterpret_cast<std::uintptr_t>(w + step * kBlock);
            c.low         = *reinterpret_cast<const unsigned*>(at & ~std::uintptr_t(3));
            c.high        = *reinterpret_cast<const unsigned*>((at + 3) & ~std::uintptr_t(3));
            if (quarter == 0) { c.scale = w[step * kBlock - 1]; }
        }
#    pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (from[i]) { c.in[i] = *reinterpret_cast<const uint4*>(from[i] + step * kCols); }
        }
    };
    const auto stash = [&](const Step& c, int step) {
        if (step >= kSteps) { return; }
        uint2 a, b;
        if constexpr (Tiled) {
            codes_f16(c.low, part_of.shift, a.x, a.y);
            codes_f16(c.high, part_of.shift, b.x, b.y);
            part_of.put(ws[step & 1], a, b);
            if (tid < kDownTile) { scales[step & 1][tid] = block_scale(c.scale); }
        } else {
            const unsigned shift =
                8 * (unsigned(reinterpret_cast<std::uintptr_t>(w + step * kBlock)) & 3);
            const unsigned codes = __funnelshift_rc(c.low, c.high, shift);
            codes_f16(codes, 0, a.x, a.y);
            codes_f16(codes, 4, b.x, b.y);
            __half* row                                       = ws[step & 1][own];
            *reinterpret_cast<uint2*>(row + 4 * quarter)      = a;
            *reinterpret_cast<uint2*>(row + 16 + 4 * quarter) = b;
            if (quarter == 0) { scales[step & 1][own] = block_scale(c.scale); }
        }
#    pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (from[i]) {
                uint4 v      = c.in[i];
                unsigned* h  = &v.x;
#    pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 pair = __floats2half2_rn(__uint_as_float(h[j] << 16) * factor[i],
                                                           __uint_as_float(h[j] & 0xffff0000u) *
                                                               factor[i]);
                    h[j] = *reinterpret_cast<const unsigned*>(&pair);
                }
                *reinterpret_cast<uint4*>(&xs[step & 1][64 * i + own][8 * quarter]) = v;
            }
        }
    };
    for (int g = begin; g < end; g += kPairs) {
        const int n = min(kPairs, end - g);
#    pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = 64 * i + own, r = p < n ? sorted[g + p] / (Up ? routes : 1) : 0;
            from[i]     = p < n ? x + std::int64_t(r) * K + 8 * quarter : nullptr;
            factor[i]   = __uint_as_float(unsigned(factors[r] + 127) << 23);
        }
        const bool computes = 32 * wn < n;
        float acc[2][4][4];
#    pragma unroll
        for (int i = 0; i < 32; ++i) { acc[i / 16][i / 4 % 4][i % 4] = 0.f; }
        const auto run = [&](int step) {
            if (!computes) { return; }
            const auto& a_rows = ws[step & 1];
            const auto& b_rows = xs[step & 1];
            float part[2][4][4];
#    pragma unroll
            for (int i = 0; i < 32; ++i) { part[i / 16][i / 4 % 4][i % 4] = 0.f; }
#    pragma unroll
            for (int k = 0; k < kCols; k += 16) {
                unsigned a[2][4], b[4][2];
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
                    ops::ldmatrix_x4(
                        a[m][0], a[m][1], a[m][2], a[m][3],
                        ops::smem_addr(
                            &a_rows[32 * wm + 16 * m + (lane & 15)][k + 8 * (lane >> 4)]));
                    ops::ldmatrix_x4(
                        b[2 * m][0], b[2 * m][1], b[2 * m + 1][0], b[2 * m + 1][1],
                        ops::smem_addr(&b_rows[32 * wn + 16 * m + (lane & 7) + 8 * (lane >> 4)]
                                              [k + 8 * ((lane >> 3) & 1)]));
                }
#    pragma unroll
                for (int i = 0; i < 8; ++i) {
                    auto& c       = part[i / 4][i % 4];
                    const auto& u = a[i / 4];
                    ops::mma_f16(c[0], c[1], c[2], c[3], u[0], u[1], u[2], u[3], b[i % 4][0],
                                 b[i % 4][1]);
                }
            }
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float scale = scales[step & 1][32 * wm + 16 * (i / 2) + 8 * (i % 2) + gid];
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float& sum = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                    sum        = fmaf(part[i / 2][j / 2][2 * (i % 2) + j % 2], scale, sum);
                }
            }
        };
        const auto advance = [&](Step& next, int step) {
            __syncthreads(); // this step's rows and pairs are in place, the last step's read
            stash(next, step + 1);
            fetch(next, step + 3);
            run(step);
        };
        Step even{}, odd{};
        __syncthreads(); // the previous pairs' last reads are done
        fetch(even, 0);
        fetch(odd, 1);
        stash(even, 0);
        fetch(even, 2);
        for (int step = 0; step < kSteps; step += 2) {
            advance(odd, step);
            advance(even, step + 1);
        }
        if (!computes) { continue; }
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = 32 * wn + 8 * (j / 2) + 2 * tig + j % 2;
            if (p >= n) { continue; }
            const int r = sorted[g + p], f = factors[Up ? r / routes : r];
            B* out      = y + std::int64_t(r) * N + row0 + 32 * wm + gid;
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sum = ldexpf(acc[i / 2][j / 2][2 * (i % 2) + j % 2], -f);
                out[16 * (i / 2) + 8 * (i % 2)] =
                    __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
            }
        }
    }
#endif
}

// The same grouping without tensor cores, in FP32. Groups of kSimtPairs pairs of one expert, in
// expert order: (expert, first pair), from one block of 1024 threads.
constexpr int kSimtPairs = 32, kSimtRows = 256, kSimtHalf = 16, kSimtPitch = kSimtPairs + 4;

__global__ void __launch_bounds__(1024)
    simt_groups_kernel(const int* __restrict__ bounds, int count, int2* __restrict__ groups,
                       int* __restrict__ group_count) {
    __shared__ int scan[1024];
    const int t = threadIdx.x, per = (count + 1023) / 1024, first = t * per, last = min(count, first + per);
    int c = 0;
    for (int e = first; e < last; ++e) { c += (bounds[e + 1] - bounds[e] + kSimtPairs - 1) / kSimtPairs; }
    scan[t] = c;
    __syncthreads();
    for (int o = 1; o < 1024; o <<= 1) {
        const int v = t >= o ? scan[t - o] : 0;
        __syncthreads();
        scan[t] += v;
        __syncthreads();
    }
    int at = scan[t] - c;
    for (int e = first; e < last; ++e) {
        for (int g = bounds[e]; g < bounds[e + 1]; g += kSimtPairs) { groups[at++] = make_int2(e, g); }
    }
    if (t == 1023) { *group_count = scan[t]; }
}

// Block (256-row tile, group): 256 rows of one expert against up to 32 of its pairs. A half step of 16
// columns: thread t unpacks the low or the high nibbles of rows 2 t and 2 t + 1's block into shared
// FP32 weights (every E2M1 value times its scale is exact), and widens four inputs of one pair; lane l
// of warp w then sums rows 4 l ... 4 l + 3 and 128 + 4 l ... 128 + 4 l + 3 against pairs 8 w ... 8 w + 7,
// one FMA a column, in column order. The next half step's codes and inputs are in registers while a
// half step multiplies. A sum depends only on its row and its pair. Tiled, warp g unpacks column
// tile g of the 256 rows, lane 8 c + r of it columns c, c + 4, c + 8 and c + 12 of the half step's
// 16 for rows 8 r ... 8 r + 7.
template <int K, int N, bool Up, bool Tiled = false>
__global__ void __launch_bounds__(128)
    grouped_simt_kernel(Weight base, const void* const* table, int count, const int* __restrict__ bounds,
                        const int* __restrict__ sorted, const int2* __restrict__ groups,
                        const int* __restrict__ group_count, const B* __restrict__ x,
                        B* __restrict__ y, int routes) {
    if (int(blockIdx.y) >= *group_count) { return; }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock;
    // Five words hold a block from any of its four alignments; the last block of a row ends its
    // fifth word, so no row is read past its end.
    static_assert(N % kSimtRows == 0 && K % kCols == 0 && kStride % 4 == 0 && kSteps % 4 == 0);
    static_assert(!Tiled || (!Up && kSimtRows == 4 * kDownTile));
    __shared__ __align__(16) float ws[kSimtHalf][kSimtRows];
    __shared__ __align__(16) float xs[kSimtHalf][kSimtPitch];
    const int2 group = groups[blockIdx.y];
    const int e = group.x, g = group.y, n = min(kSimtPairs, bounds[e + 1] - g);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row0 = blockIdx.x * kSimtRows;
    const auto* expert = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                               : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    const auto* w = reinterpret_cast<const unsigned*>(expert + std::int64_t(row0 + 2 * tid) * kStride);
    const int own = tid % kSimtPairs, quad = tid / kSimtPairs;
    const uint2* from = nullptr;
    if (own < n) {
        const int at = sorted[g + own];
        from = reinterpret_cast<const uint2*>(x + std::int64_t(Up ? at / routes : at) * K) + quad;
    }
    // Tiled: the lane's eight rows and the first of its columns of a half step, every fourth one,
    // so that a warp loads 128 bytes in a row.
    const auto* tile = expert + std::int64_t(row0 + kDownTile * warp) * kStride;
    const int octet = lane & 7, column = lane >> 3;
    uint2 exponents;
    unsigned codes[2][4];
    unsigned words[2][5];
    const auto load = [&](int s) {
        if constexpr (Tiled) {
            const auto* block = tile + s * (kDownTile * kBlock);
            exponents         = __ldg(reinterpret_cast<const uint2*>(block) + octet);
            const auto* first = block + kDownTile + column * (kDownTile / 2) + 4 * octet;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                codes[i / 4][i % 4] = __ldg(reinterpret_cast<const unsigned*>(
                    first + (16 * (i / 4) + 4 * (i % 4)) * (kDownTile / 2)));
            }
            return;
        }
        const int first = kBlock * s / 4;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int i = 0; i < 5; ++i) { words[r][i] = __ldg(w + r * (kStride / 4) + first + i); }
        }
    };
    load(0);
    uint2 input = from ? __ldg(from) : make_uint2(0, 0);
    float acc[8][8] = {};
    const bool busy = 8 * warp < n;
    for (int s = 0; s < kSteps; ++s) {
        const int skip    = kBlock * s % 4;
        const unsigned sh = 8 * (skip + 1);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            __syncthreads();
            if constexpr (Tiled) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int n_half = i ^ (column & 1);
                    const unsigned e_word = n_half ? exponents.y : exponents.x;
                    const float s0 = block_scale(e_word & 0xffu),
                                s1 = block_scale(e_word >> 8 & 0xffu),
                                s2 = block_scale(e_word >> 16 & 0xffu),
                                s3 = block_scale(e_word >> 24);
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        unsigned a, b;
                        codes_bf16(codes[h][m], 4 * n_half, a, b);
                        const float2 p = pair_of(a), q = pair_of(b);
                        *reinterpret_cast<float4*>(
                            &ws[column + 4 * m][kDownTile * warp + 8 * octet + 4 * n_half]) =
                            make_float4(p.x * s0, p.y * s1, q.x * s2, q.y * s3);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 4 && !Tiled; ++m) {
                float2 v[2][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float scale = block_scale((words[r][0] >> 8 * skip) & 0xffu);
                    unsigned a, b;
                    codes_bf16(__funnelshift_rc(words[r][m], words[r][m + 1], sh), 4 * h, a, b);
                    const float2 p = pair_of(a), q = pair_of(b);
                    v[r][0] = make_float2(p.x * scale, p.y * scale);
                    v[r][1] = make_float2(q.x * scale, q.y * scale);
                }
                *reinterpret_cast<float2*>(&ws[4 * m][2 * tid])     = make_float2(v[0][0].x, v[1][0].x);
                *reinterpret_cast<float2*>(&ws[4 * m + 1][2 * tid]) = make_float2(v[0][0].y, v[1][0].y);
                *reinterpret_cast<float2*>(&ws[4 * m + 2][2 * tid]) = make_float2(v[0][1].x, v[1][1].x);
                *reinterpret_cast<float2*>(&ws[4 * m + 3][2 * tid]) = make_float2(v[0][1].y, v[1][1].y);
            }
            {
                const float2 p = pair_of(input.x), q = pair_of(input.y);
                xs[4 * quad][own] = p.x, xs[4 * quad + 1][own] = p.y;
                xs[4 * quad + 2][own] = q.x, xs[4 * quad + 3][own] = q.y;
            }
            __syncthreads();
            if (const int next = 2 * s + h + 1; next < 2 * kSteps && from) {
                input = __ldg(from + (next >> 1) * (kCols / 4) + (next & 1) * (kSimtHalf / 4));
            }
            if (h == 1 && s + 1 < kSteps) { load(s + 1); }
            if (busy) {
#pragma unroll 4
                for (int k = 0; k < kSimtHalf; ++k) {
                    const float4 w0 = *reinterpret_cast<const float4*>(&ws[k][4 * lane]);
                    const float4 w1 = *reinterpret_cast<const float4*>(&ws[k][128 + 4 * lane]);
                    const float4 a  = *reinterpret_cast<const float4*>(&xs[k][8 * warp]);
                    const float4 b  = *reinterpret_cast<const float4*>(&xs[k][8 * warp + 4]);
                    const float wr[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    const float xr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
#pragma unroll
                        for (int r = 0; r < 8; ++r) { acc[i][r] = fmaf(wr[r], xr[i], acc[i][r]); }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (8 * warp + i >= n) { break; }
        float z[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) { z[r] = Up ? expert_relu2(acc[i][r]) : acc[i][r]; }
        B* out = y + std::int64_t(sorted[g + 8 * warp + i]) * N + row0;
        *reinterpret_cast<uint2*>(out + 4 * lane)       = make_uint2(pack(z[0], z[1]), pack(z[2], z[3]));
        *reinterpret_cast<uint2*>(out + 128 + 4 * lane) = make_uint2(pack(z[4], z[5]), pack(z[6], z[7]));
    }
}

// A few pairs, those with an expert (an ID of -1: another stage's pair): block (row tile, pair), 32
// rows of one expert. Only the block of an expert's first pair in the call computes, for that pair
// and every later one routed to the same expert, two at a time: a tile of the expert's weights then
// leaves memory once a call rather than once a pair (the tokens of a verification route to many of
// the same experts). Thread (row, quarter) holds eight of the row's 32 columns modulo 32 as FP32
// sums of their own for each pair, which end in one fixed tree. A warp's eight rows arrive kAhead
// blocks at a time as consecutive eight-byte words in shared memory of its own, the next blocks
// already on their way: a load then spans two or three cache lines instead of eight rows' lines.
// 256 greedy tokens with two drafts and host experts spent 270 instead of 315 ms here on an RTX
// 3090 and 599 instead of 795 ms on a Quadro RTX 6000, the same answers; an up product's whole row
// and 16 blocks of a down product's at a time took 283 ms on the 3090. The CPU's rows (cpu_rows.h)
// are these bit for bit: every weight is exact, and each sum one fused operation a column.
template <int K, int N, bool Up>
__global__ void __launch_bounds__(128, 4)
    narrow_kernel(Weight base, const void* const* table, int count, const int* __restrict__ ids,
                  const B* __restrict__ x, B* __restrict__ y, int routes) {
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock, kAhead = 8, kTile = 32, kTogether = 2;
    // A row's kAhead blocks: kWords eight-byte words, at kRowPitch bytes a row in shared memory (36
    // words: the eight rows' four quarters read 32 different banks).
    constexpr int kWords = kAhead * kBlock / 8, kRowPitch = 144, kLoads = (8 * kWords + 31) / 32;
    static_assert(kSteps % kAhead == 0 && N % kTile == 0 && kAhead * kBlock % 8 == 0 &&
                  kStride % 8 == 0 && kWords * 8 <= kRowPitch);
    // Single-pair (now == 1, 75%+ of active experts) stages pre-widened FP32 inputs in the exact
    // same SMEM footprint as 2x BF16 (0 extra SMEM!), eliminating per-row BF16->FP32 unpacks.
    union XsBuf {
        float f1[K];
        B b2[kTogether][K];
    };
    __shared__ __align__(16) XsBuf xs;
    __shared__ __align__(16) unsigned char staged[4][8 * kRowPitch];
    __shared__ int list[grouped_pairs], members;
    const int tid = threadIdx.x, pair = blockIdx.y, pairs = int(gridDim.y), e = ids[pair];
    if (e < 0) { return; }
    bool seen = false;
    for (int q = tid; q < pair; q += 128) { seen |= ids[q] == e; }
    if (__syncthreads_or(seen)) { return; } // an earlier pair's block computes this one
    if (tid < 32) {
        int c = 0;
        for (int first = pair; first < pairs; first += 32) {
            const int q          = first + tid;
            const bool same      = q < pairs && ids[q] == e;
            const unsigned found = __ballot_sync(0xffffffffU, same);
            if (same) { list[c + __popc(found & ((1U << tid) - 1))] = q; }
            c += __popc(found);
        }
        if (!tid) { members = c; }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31, own = (tid >> 2) & 7;
    const int row = blockIdx.x * kTile + (tid >> 2), quarter = tid & 3;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += std::int64_t(row - own) * kStride; // the warp's first row
    int source[kLoads], target[kLoads];
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int t = 32 * j + lane, r = t / kWords, word = t % kWords;
        source[j]   = t < 8 * kWords ? r * kStride + 8 * word : -1;
        target[j]   = r * kRowPitch + 8 * word;
    }
    unsigned char* tile = staged[warp];
    uint2 next[kLoads];
    const auto fetch = [&](int first) {
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            if (source[j] >= 0) {
                next[j] = __ldcs(reinterpret_cast<const uint2*>(w + source[j] + first * kBlock));
            }
        }
    };
    const auto stash = [&] {
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            if (source[j] >= 0) { *reinterpret_cast<uint2*>(tile + target[j]) = next[j]; }
        }
    };
    fetch(0);
    for (int done = 0; done < members; done += kTogether) {
        const int now = min(kTogether, members - done);
        if (now == 1) {
            const int p      = list[done];
            const auto* from = reinterpret_cast<const uint4*>(x + std::int64_t(Up ? p / routes : p) * K);
            for (int i = tid; i < K / 8; i += 128) {
                const uint4 v   = from[i];
                const float2 a0 = pair_of(v.x), a1 = pair_of(v.y);
                const float2 a2 = pair_of(v.z), a3 = pair_of(v.w);
                reinterpret_cast<float4*>(xs.f1)[2 * i]     = make_float4(a0.x, a0.y, a1.x, a1.y);
                reinterpret_cast<float4*>(xs.f1)[2 * i + 1] = make_float4(a2.x, a2.y, a3.x, a3.y);
            }
            __syncthreads();
            float acc = 0.0f;
            for (int first = 0; first < kSteps; first += kAhead) {
                stash();
                __syncwarp();
                if (first + kAhead < kSteps) {
                    fetch(first + kAhead);
                } else if (done + kTogether < members) {
                    fetch(0);
                }
                const unsigned char* mine = tile + own * kRowPitch;
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    const int at         = i * kBlock + 1 + 4 * quarter;
                    const unsigned low   = *reinterpret_cast<const unsigned*>(mine + (at & ~3));
                    const unsigned high  = *reinterpret_cast<const unsigned*>(mine + ((at + 3) & ~3));
                    const unsigned codes = __funnelshift_rc(low, high, 8 * unsigned(at & 3));
                    const float s        = block_scale(mine[i * kBlock]);
                    float blk_sum        = 0.0f;
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        unsigned a, b;
                        codes_bf16(codes, 4 * half, a, b);
                        const float2 p = pair_of(a), q = pair_of(b);
                        const float4 c = *reinterpret_cast<const float4*>(
                            &xs.f1[(first + i) * kCols + 16 * half + 4 * quarter]);
                        float t = __fmaf_rn(p.x, c.x, blk_sum);
                        t       = __fmaf_rn(p.y, c.y, t);
                        t       = __fmaf_rn(q.x, c.z, t);
                        blk_sum = __fmaf_rn(q.y, c.w, t);
                    }
                    acc = __fmaf_rn(s, blk_sum, acc);
                }
                __syncwarp();
            }
            float sum = acc;
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            if (!quarter) {
                y[std::int64_t(list[done]) * N + row] =
                    __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
            }
        } else {
            for (int g = 0; g < kTogether; ++g) {
                const int p      = list[done + g];
                const auto* from = reinterpret_cast<const uint4*>(x + std::int64_t(Up ? p / routes : p) * K);
                for (int i = tid; i < K / 8; i += 128) { reinterpret_cast<uint4*>(xs.b2[g])[i] = from[i]; }
            }
            __syncthreads();
            float acc[kTogether] = {};
            for (int first = 0; first < kSteps; first += kAhead) {
                stash();
                __syncwarp();
                if (first + kAhead < kSteps) {
                    fetch(first + kAhead);
                } else if (done + kTogether < members) {
                    fetch(0);
                }
                const unsigned char* mine = tile + own * kRowPitch;
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    const int at         = i * kBlock + 1 + 4 * quarter;
                    const unsigned low   = *reinterpret_cast<const unsigned*>(mine + (at & ~3));
                    const unsigned high  = *reinterpret_cast<const unsigned*>(mine + ((at + 3) & ~3));
                    const unsigned codes = __funnelshift_rc(low, high, 8 * unsigned(at & 3));
                    const float s        = block_scale(mine[i * kBlock]);
                    float blk_sum[kTogether] = {};
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        unsigned a, b;
                        codes_bf16(codes, 4 * half, a, b);
                        const float2 p = pair_of(a), q = pair_of(b);
#pragma unroll
                        for (int g = 0; g < kTogether; ++g) {
                            const uint2 in = *reinterpret_cast<const uint2*>(
                                &xs.b2[g][(first + i) * kCols + 16 * half + 4 * quarter]);
                            const float2 c = pair_of(in.x), d = pair_of(in.y);
                            float t = __fmaf_rn(p.x, c.x, blk_sum[g]);
                            t       = __fmaf_rn(p.y, c.y, t);
                            t       = __fmaf_rn(q.x, d.x, t);
                            blk_sum[g] = __fmaf_rn(q.y, d.y, t);
                        }
                    }
#pragma unroll
                    for (int g = 0; g < kTogether; ++g) {
                        acc[g] = __fmaf_rn(s, blk_sum[g], acc[g]);
                    }
                }
                __syncwarp();
            }
#pragma unroll
            for (int g = 0; g < kTogether; ++g) {
                float sum = acc[g];
                sum += __shfl_xor_sync(0xffffffffU, sum, 1);
                sum += __shfl_xor_sync(0xffffffffU, sum, 2);
                if (!quarter) {
                    y[std::int64_t(list[done + g]) * N + row] =
                        __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
                }
            }
        }
        __syncthreads(); // the next pairs' inputs replace these
    }
}

__device__ __forceinline__ void mma884(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                       unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
          "+f"(c[6]), "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void)c;
    (void)a0;
    (void)a1;
    (void)b0;
    (void)b1;
#endif
}

constexpr std::size_t narrow_x_offset() {
    return (sizeof(NarrowPlan) + 255) / 256 * 256; // 4096 B (256-byte aligned)
}

template <int K>
constexpr std::size_t narrow_sc_offset() {
    return narrow_x_offset() + std::size_t(kMaxNarrowTokens) * K * sizeof(__half);
}

template <int K>
constexpr std::size_t narrow_workspace_bytes() {
    return (narrow_sc_offset<K>() + std::size_t(kMaxNarrowTokens) * sizeof(float) + 255) / 256 *
           256;
}

template <int K>
__device__ __forceinline__ void narrow_quantize_x_warp(const B* __restrict__ x,
                                                       __half* __restrict__ x_fp16,
                                                       float* __restrict__ x_sc, int tok,
                                                       int lane) {
    constexpr int kVecs  = K / 8;
    constexpr int kIters = kVecs / 32;
    const auto* src      = reinterpret_cast<const uint4*>(x + std::int64_t(tok) * K);
    uint4 vals[kIters];
    float m = 0.0f;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const uint4 v   = src[it * 32 + lane];
        vals[it]        = v;
        const float2 a0 = pair_of(v.x), a1 = pair_of(v.y);
        const float2 a2 = pair_of(v.z), a3 = pair_of(v.w);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))));
        m = fmaxf(m, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, off));
    }
    float sc = 0.0f, inv_sc = 0.0f;
    if (m > 0.0f) {
        const int exp_biased = int((__float_as_uint(m) >> 23) & 0xffu);
        const int sc_biased  = max(1, min(253, exp_biased - 14));
        sc                   = __uint_as_float(unsigned(sc_biased) << 23);
        inv_sc               = __uint_as_float(unsigned(254 - sc_biased) << 23);
    }
    if (lane == 0) { x_sc[tok] = sc; }
    auto* dst = reinterpret_cast<uint4*>(x_fp16 + std::int64_t(tok) * K);
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const uint4 v    = vals[it];
        const float2 a0  = pair_of(v.x), a1 = pair_of(v.y);
        const float2 a2  = pair_of(v.z), a3 = pair_of(v.w);
        const __half2 h0 = __floats2half2_rn(a0.x * inv_sc, a0.y * inv_sc);
        const __half2 h1 = __floats2half2_rn(a1.x * inv_sc, a1.y * inv_sc);
        const __half2 h2 = __floats2half2_rn(a2.x * inv_sc, a2.y * inv_sc);
        const __half2 h3 = __floats2half2_rn(a3.x * inv_sc, a3.y * inv_sc);
        dst[it * 32 + lane] = make_uint4(*reinterpret_cast<const unsigned*>(&h0),
                                         *reinterpret_cast<const unsigned*>(&h1),
                                         *reinterpret_cast<const unsigned*>(&h2),
                                         *reinterpret_cast<const unsigned*>(&h3));
    }
}

// Zero-barrier, zero-SMEM, zero-atomic narrow planner + concurrent BF16->FP16 x quantizer for
// pairs <= 64 (n=1..6 @ routes=10, n=1..8 @ routes=8).
// Warp-level __match_any_sync first-occurrence deduplication adapted from 1CatRT
// (1Cat-vLLM 2.3.0 moe_latent_router.cuh, LicenseRef-MITNC-1.0, Copyright (c) 2025-2026 1CatAI).
template <int K>
__global__ void __launch_bounds__(256)
    compact_narrow_warp_kernel(const int* __restrict__ ids, int pairs, int count,
                               const B* __restrict__ x, int n, NarrowPlan* __restrict__ plan,
                               __half* __restrict__ x_fp16, float* __restrict__ x_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(K % 256 == 0);
    const int tid       = int(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int num_warps = int(blockDim.x) >> 5;

    if (warp == 0) {
        const unsigned lt_mask = (1u << lane) - 1u;
        int e0                 = -1;
        if (lane < pairs) {
            const int raw = __ldg(ids + lane);
            if (raw >= 0 && raw < count) { e0 = raw; }
        }
        const unsigned valid0 = __ballot_sync(0xffffffffu, e0 >= 0);
        const unsigned m00    = __match_any_sync(0xffffffffu, e0) & valid0;

        if (pairs <= 32) {
            const int first0    = (e0 >= 0) ? (__ffs(m00) - 1) : 0;
            const bool is_head0 = (e0 >= 0) && (first0 == lane);
            const int cnt0      = is_head0 ? __popc(m00) : 0;
            const int rank0     = __popc(m00 & lt_mask);

            int c0_inc = cnt0;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int prev = __shfl_up_sync(0xffffffffu, c0_inc, off);
                if (lane >= off) { c0_inc += prev; }
            }
            const int c0_exc      = c0_inc - cnt0;
            const int total_pairs = __shfl_sync(0xffffffffu, c0_inc, 31);
            const unsigned heads0 = __ballot_sync(0xffffffffu, is_head0);
            const int num_active  = __popc(heads0);
            const int base0       = __shfl_sync(0xffffffffu, c0_exc, first0);

            if (e0 >= 0) {
                plan->sorted_pairs[base0 + rank0] = lane;
                if (is_head0) {
                    const int g          = __popc(heads0 & lt_mask);
                    plan->expert_id[g]   = e0;
                    plan->pair_offset[g] = base0;
                }
            }
            if (lane == 0) {
                plan->active_count            = num_active;
                plan->pair_offset[num_active] = total_pairs;
            }
        } else {
            const int s2 = pairs - 32;
            int e1       = -1;
            if (lane < s2) {
                const int raw = __ldg(ids + 32 + lane);
                if (raw >= 0 && raw < count) { e1 = raw; }
            }
            const unsigned valid1 = __ballot_sync(0xffffffffu, e1 >= 0);
            const unsigned m11    = __match_any_sync(0xffffffffu, e1) & valid1;

            unsigned m01 = 0u;
            unsigned m10 = 0u;
#pragma unroll 1
            for (int j = 0; j < s2; ++j) {
                const int ej        = __shfl_sync(0xffffffffu, e1, j);
                const bool hit      = (ej >= 0) && (e0 == ej);
                const unsigned hit0 = __ballot_sync(0xffffffffu, hit);
                if (hit) { m01 |= (1u << j); }
                if (lane == j) { m10 = hit0; }
            }

            const int first0    = (e0 >= 0) ? (__ffs(m00) - 1) : 0;
            const bool is_head0 = (e0 >= 0) && (first0 == lane);
            const int cnt0      = is_head0 ? (__popc(m00) + __popc(m01)) : 0;
            const int rank0     = __popc(m00 & lt_mask);

            const int first1_in_0 = (m10 != 0u) ? (__ffs(m10) - 1) : 0;
            const int first1_in_1 = (e1 >= 0) ? (__ffs(m11) - 1) : 0;
            const bool is_head1   = (e1 >= 0) && (m10 == 0u) && (first1_in_1 == lane);
            const int cnt1        = is_head1 ? __popc(m11) : 0;
            const int rank1       = __popc(m10) + __popc(m11 & lt_mask);

            int c0_inc = cnt0;
            int c1_inc = cnt1;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int n0 = __shfl_up_sync(0xffffffffu, c0_inc, off);
                const int n1 = __shfl_up_sync(0xffffffffu, c1_inc, off);
                if (lane >= off) {
                    c0_inc += n0;
                    c1_inc += n1;
                }
            }
            const int c0_exc      = c0_inc - cnt0;
            const int c1_exc      = c1_inc - cnt1;
            const int tot0        = __shfl_sync(0xffffffffu, c0_inc, 31);
            const int tot1        = __shfl_sync(0xffffffffu, c1_inc, 31);
            const int total_pairs = tot0 + tot1;

            const unsigned heads0 = __ballot_sync(0xffffffffu, is_head0);
            const unsigned heads1 = __ballot_sync(0xffffffffu, is_head1);
            const int ng0         = __popc(heads0);
            const int num_active  = ng0 + __popc(heads1);

            const int base0     = __shfl_sync(0xffffffffu, c0_exc, first0);
            const int b1_from_0 = __shfl_sync(0xffffffffu, c0_exc, first1_in_0);
            const int b1_from_1 = __shfl_sync(0xffffffffu, c1_exc, first1_in_1);
            const int base1     = (m10 != 0u) ? b1_from_0 : (tot0 + b1_from_1);

            if (e0 >= 0) {
                plan->sorted_pairs[base0 + rank0] = lane;
                if (is_head0) {
                    const int g          = __popc(heads0 & lt_mask);
                    plan->expert_id[g]   = e0;
                    plan->pair_offset[g] = base0;
                }
            }
            if (e1 >= 0) {
                plan->sorted_pairs[base1 + rank1] = 32 + lane;
                if (is_head1) {
                    const int g          = ng0 + __popc(heads1 & lt_mask);
                    plan->expert_id[g]   = e1;
                    plan->pair_offset[g] = base1;
                }
            }
            if (lane == 0) {
                plan->active_count            = num_active;
                plan->pair_offset[num_active] = total_pairs;
            }
        }
    } else {
        const int x_warps = num_warps - 1;
        for (int tok = warp - 1; tok < n; tok += x_warps) {
            narrow_quantize_x_warp<K>(x, x_fp16, x_sc, tok, lane);
        }
    }
#else
    (void)ids;
    (void)pairs;
    (void)count;
    (void)x;
    (void)n;
    (void)plan;
    (void)x_fp16;
    (void)x_sc;
#endif
}

// Warp-coalesced __match_any_sync histogram + 8-warp parallel prefix scan for 64 < pairs <= 320.
// Parallel 2-level scan adapted from 1CatRT (1Cat-vLLM 2.3.0 moe_latent_router.cuh,
// LicenseRef-MITNC-1.0, Copyright (c) 2025-2026 1CatAI).
template <int K>
__global__ void __launch_bounds__(256)
    compact_narrow_mid_kernel(const int* __restrict__ ids, int pairs, int count,
                              const B* __restrict__ x, int n, NarrowPlan* __restrict__ plan,
                              __half* __restrict__ x_fp16, float* __restrict__ x_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(experts <= 512);
    static_assert(kMaxNarrowPairs <= 512);
    static_assert(K % 256 == 0);
    __shared__ int s_count[512];
    __shared__ int s_start[512];
    __shared__ int s_pos[kMaxNarrowPairs];
    __shared__ int s_w_act[16];
    __shared__ int s_w_cnt[16];

    const int tid          = int(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const unsigned lt_mask = (1u << lane) - 1u;

    s_count[tid] = 0;
    if (count > 256) { s_count[tid + 256] = 0; }
    __syncthreads();

    auto hist_chunk = [&](int idx) -> int {
        int e = -1;
        if (idx < pairs) {
            const int raw = __ldg(ids + idx);
            if (raw >= 0 && raw < count) { e = raw; }
        }
        const unsigned valid = __ballot_sync(0xffffffffu, e >= 0);
        const unsigned m     = __match_any_sync(0xffffffffu, e) & valid;
        const int first_lane = (e >= 0) ? (__ffs(m) - 1) : 0;
        const bool is_whead  = (e >= 0) && (first_lane == lane);
        const int wcnt       = is_whead ? __popc(m) : 0;
        const int wrank      = __popc(m & lt_mask);
        const int wbase_own  = is_whead ? atomicAdd(&s_count[e], wcnt) : 0;
        const int wbase      = __shfl_sync(0xffffffffu, wbase_own, first_lane);
        if (e >= 0) { s_pos[idx] = wbase + wrank; }
        return e;
    };

    const int e0 = hist_chunk(tid);
    const int e1 = (pairs > 256) ? hist_chunk(tid + 256) : -1;
    __syncthreads();

    const int c0         = (tid < count) ? s_count[tid] : 0;
    const unsigned mask0 = __ballot_sync(0xffffffffu, c0 > 0);
    int off0             = c0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int prev = __shfl_up_sync(0xffffffffu, off0, d);
        if (lane >= d) { off0 += prev; }
    }
    if (lane == 31) {
        s_w_act[warp] = __popc(mask0);
        s_w_cnt[warp] = off0;
    }

    int c1         = 0;
    int off1       = 0;
    unsigned mask1 = 0u;
    if (count > 256) {
        const int idx1 = tid + 256;
        c1             = (idx1 < count) ? s_count[idx1] : 0;
        mask1          = __ballot_sync(0xffffffffu, c1 > 0);
        off1           = c1;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, off1, d);
            if (lane >= d) { off1 += prev; }
        }
        if (lane == 31) {
            s_w_act[warp + 8] = __popc(mask1);
            s_w_cnt[warp + 8] = off1;
        }
    }
    __syncthreads();

    const int nslots = (count > 256) ? 16 : 8;
    if (warp == 0) {
        const int wa = (lane < nslots) ? s_w_act[lane] : 0;
        const int wc = (lane < nslots) ? s_w_cnt[lane] : 0;
        int wa_inc   = wa;
        int wc_inc   = wc;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int na = __shfl_up_sync(0xffffffffu, wa_inc, d);
            const int nc = __shfl_up_sync(0xffffffffu, wc_inc, d);
            if (lane >= d) {
                wa_inc += na;
                wc_inc += nc;
            }
        }
        if (lane < nslots) {
            s_w_act[lane] = wa_inc - wa;
            s_w_cnt[lane] = wc_inc - wc;
        }
        if (lane == nslots - 1) {
            plan->active_count        = wa_inc;
            plan->pair_offset[wa_inc] = wc_inc;
        }
    }
    __syncthreads();

    if (c0 > 0) {
        const int g          = s_w_act[warp] + __popc(mask0 & lt_mask);
        const int start      = s_w_cnt[warp] + off0 - c0;
        plan->expert_id[g]   = tid;
        plan->pair_offset[g] = start;
        s_start[tid]         = start;
    }
    if (c1 > 0) {
        const int g          = s_w_act[warp + 8] + __popc(mask1 & lt_mask);
        const int start      = s_w_cnt[warp + 8] + off1 - c1;
        plan->expert_id[g]   = tid + 256;
        plan->pair_offset[g] = start;
        s_start[tid + 256]   = start;
    }
    __syncthreads();

    if (e0 >= 0) { plan->sorted_pairs[s_start[e0] + s_pos[tid]] = tid; }
    if (e1 >= 0) { plan->sorted_pairs[s_start[e1] + s_pos[tid + 256]] = tid + 256; }

    for (int tok = warp; tok < n; tok += 8) {
        narrow_quantize_x_warp<K>(x, x_fp16, x_sc, tok, lane);
    }
#else
    (void)ids;
    (void)pairs;
    (void)count;
    (void)x;
    (void)n;
    (void)plan;
    (void)x_fp16;
    (void)x_sc;
#endif
}

template <int K>
__global__ void __launch_bounds__(256)
    compact_narrow_kernel(const int* __restrict__ ids, int pairs, int count,
                          const B* __restrict__ x, int n, NarrowPlan* __restrict__ plan,
                          __half* __restrict__ x_fp16, float* __restrict__ x_sc) {
    static_assert(experts <= 512);
    static_assert(K % 256 == 0);
    __shared__ int s_count[512];
    __shared__ int s_start[512];
    __shared__ int s_pos[kMaxNarrowPairs];
    const int tid      = int(threadIdx.x);
    s_count[tid]       = 0;
    s_count[tid + 256] = 0;
    __syncthreads();
    int e = -1;
    if (tid < pairs) {
        e = ids[tid];
        if (e >= 0 && e < count) {
            s_pos[tid] = atomicAdd(&s_count[e], 1);
        } else {
            e = -1;
        }
    }
    int e2 = -1;
    if (tid + 256 < pairs) {
        e2 = ids[tid + 256];
        if (e2 >= 0 && e2 < count) {
            s_pos[tid + 256] = atomicAdd(&s_count[e2], 1);
        } else {
            e2 = -1;
        }
    }
    __syncthreads();
    if (tid < 32) {
        int num_active  = 0;
        int total_pairs = 0;
        for (int base = 0; base < count; base += 32) {
            const int idx       = base + tid;
            const int c         = (idx < count) ? s_count[idx] : 0;
            const unsigned mask = __ballot_sync(0xffffffffU, c > 0);
            if (mask) {
                const int active_rank = num_active + __popc(mask & ((1U << tid) - 1));
                int off               = c;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const int prev = __shfl_up_sync(0xffffffffU, off, d);
                    if (tid >= d) { off += prev; }
                }
                const int start = total_pairs + off - c;
                if (c > 0) {
                    plan->expert_id[active_rank]   = idx;
                    plan->pair_offset[active_rank] = start;
                    s_start[idx]                   = start;
                }
                num_active += __popc(mask);
                total_pairs += __shfl_sync(0xffffffffU, off, 31);
            }
        }
        if (tid == 0) {
            plan->active_count            = num_active;
            plan->pair_offset[num_active] = total_pairs;
        }
    }
    __syncthreads();
    if (e >= 0) { plan->sorted_pairs[s_start[e] + s_pos[tid]] = tid; }
    if (e2 >= 0) { plan->sorted_pairs[s_start[e2] + s_pos[tid + 256]] = tid + 256; }

    // 1-pass per-token BF16 -> FP16 + per-row power-of-2 scale for w1 (Up == true).
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int tok = warp; tok < n; tok += 8) {
        narrow_quantize_x_warp<K>(x, x_fp16, x_sc, tok, lane);
    }
}

// Compacted multi-token Volta sm_70 HMMA.884 MoE decode kernel:
// - Reads unique local experts from NarrowPlan (eliminating all -1 and duplicate CTAs).
// - Keeps chunked-K (256 cols) 8.6 KiB SMEM footprint for both w1 and w2 (8 CTAs/SM at 96 KiB).
// - now == 1: coalesced streaming scalar FP32 dot product.
// - now >= 2 (up to 8 tokens/pass): coalesced HBM2 weight staging + stream-decoded E2M1->FP16 +
//   pre-converted FP16 inputs (Up) or constant 128x-scaled intermediate in [0, 256] (Down) +
//   Volta mma.m8n8k4 direct FP32 accumulation (4 quad-pairs split 8 MXFP4 blocks, 2 warp shuffles).
template <int K, int N, bool Up>
__global__ void __launch_bounds__(128, 5)
    narrow_sm70_kernel(Weight base, const void* const* table, int count,
                       const NarrowPlan* __restrict__ plan, const B* __restrict__ x,
                       const __half* __restrict__ x_fp16, const float* __restrict__ x_sc,
                       B* __restrict__ y, int routes) {
    const int u = int(blockIdx.y);
    if (u >= plan->active_count) { return; }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock, kAhead = 8, kTile = 32;
    constexpr int kChunkCols = kAhead * kCols; // 256
    constexpr int kWords = kAhead * kBlock / 8, kRowPitch = 144, kLoads = (8 * kWords + 31) / 32;
    static_assert(kSteps % kAhead == 0 && N % kTile == 0 && kAhead * kBlock % 8 == 0 &&
                  kStride % 8 == 0 && kWords * 8 <= kRowPitch);
    union XsBuf {
        float f1[kChunkCols];
        __half h[8][kChunkCols + 8];
    };
    __shared__ __align__(16) XsBuf xs;
    __shared__ __align__(16) unsigned char staged[4][8 * kRowPitch];
    const int tid        = int(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int e          = plan->expert_id[u];
    const int first_pair = plan->pair_offset[u];
    const int members    = plan->pair_offset[u + 1] - first_pair;
    const int own        = (tid >> 2) & 7;
    const int row        = int(blockIdx.x) * kTile + (tid >> 2);
    const int quarter    = tid & 3;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += std::int64_t(int(blockIdx.x) * kTile + warp * 8) * kStride;
    int source[kLoads], target[kLoads];
#pragma unroll
    for (int j = 0; j < kLoads; ++j) {
        const int t = 32 * j + lane, r = t / kWords, word = t % kWords;
        source[j]   = t < 8 * kWords ? r * kStride + 8 * word : -1;
        target[j]   = r * kRowPitch + 8 * word;
    }
    unsigned char* tile = staged[warp];
    uint2 next[kLoads];
    const auto fetch = [&](int first) {
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            if (source[j] >= 0) {
                next[j] = __ldcs(reinterpret_cast<const uint2*>(w + source[j] + first * kBlock));
            }
        }
    };
    const auto stash = [&] {
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            if (source[j] >= 0) { *reinterpret_cast<uint2*>(tile + target[j]) = next[j]; }
        }
    };
    fetch(0);
    for (int done = 0; done < members; done += 8) {
        const int now = min(8, members - done);
        if (now == 1) {
            const int p         = plan->sorted_pairs[first_pair + done];
            const auto* from32  = reinterpret_cast<const unsigned*>(
                x + std::int64_t(Up ? p / routes : p) * K);
            float acc = 0.0f;
            for (int first = 0; first < kSteps; first += kAhead) {
                const float2 a      = pair_of(from32[first * (kCols / 2) + tid]);
                xs.f1[2 * tid]      = a.x;
                xs.f1[2 * tid + 1]  = a.y;
                stash();
                __syncthreads();
                if (first + kAhead < kSteps) {
                    fetch(first + kAhead);
                } else if (done + 8 < members) {
                    fetch(0);
                }
                const unsigned char* mine = tile + own * kRowPitch;
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    const int at         = i * kBlock + 1 + 4 * quarter;
                    const unsigned low   = *reinterpret_cast<const unsigned*>(mine + (at & ~3));
                    const unsigned high  = *reinterpret_cast<const unsigned*>(mine + ((at + 3) & ~3));
                    const unsigned codes = __funnelshift_rc(low, high, 8 * unsigned(at & 3));
                    const float s        = block_scale(mine[i * kBlock]);
                    float blk_sum        = 0.0f;
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        unsigned a0, b0;
                        codes_bf16(codes, 4 * half, a0, b0);
                        const float2 pv = pair_of(a0), qv = pair_of(b0);
                        const float4 cv = *reinterpret_cast<const float4*>(
                            &xs.f1[i * kCols + 16 * half + 4 * quarter]);
                        float t = __fmaf_rn(pv.x, cv.x, blk_sum);
                        t       = __fmaf_rn(pv.y, cv.y, t);
                        t       = __fmaf_rn(qv.x, cv.z, t);
                        blk_sum = __fmaf_rn(qv.y, cv.w, t);
                    }
                    acc = __fmaf_rn(s, blk_sum, acc);
                }
                __syncthreads();
            }
            float sum = acc;
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            if (!quarter) {
                y[std::int64_t(p) * N + row] = __float2bfloat16_rn(Up ? expert_relu2(sum) : sum);
            }
        } else {
            const int h       = lane >> 4;
            const int q       = (lane >> 2) & 3;
            const int l4      = lane & 3;
            const int own_row = l4 + 4 * h;
            const int r_lo    = (lane & 1) + 4 * h;
            const int r_hi    = r_lo + 2;
            const int c_lo    = lane & 2;
            float acc[8]      = {};
            for (int first = 0; first < kSteps; first += kAhead) {
#pragma unroll
                for (int g = warp; g < 8; g += 4) {
                    if (g < now) {
                        const int p = plan->sorted_pairs[first_pair + done + g];
                        if constexpr (Up) {
                            const auto* from = reinterpret_cast<const uint4*>(
                                x_fp16 + std::int64_t(p / routes) * K + first * kCols);
                            *reinterpret_cast<uint4*>(&xs.h[g][8 * lane]) = from[lane];
                        } else {
                            // intermediate comes from expert_relu2 in [0, 256]; *128 -> [0, 32768]
                            // fits FP16 with zero overflow and exact BF16 mantissa.
                            const auto* from = reinterpret_cast<const uint4*>(
                                x + std::int64_t(p) * K + first * kCols);
                            const uint4 v    = from[lane];
                            const float2 a0  = pair_of(v.x), a1 = pair_of(v.y);
                            const float2 a2  = pair_of(v.z), a3 = pair_of(v.w);
                            const __half2 h0 = __floats2half2_rn(a0.x * 128.0f, a0.y * 128.0f);
                            const __half2 h1 = __floats2half2_rn(a1.x * 128.0f, a1.y * 128.0f);
                            const __half2 h2 = __floats2half2_rn(a2.x * 128.0f, a2.y * 128.0f);
                            const __half2 h3 = __floats2half2_rn(a3.x * 128.0f, a3.y * 128.0f);
                            *reinterpret_cast<uint4*>(&xs.h[g][8 * lane]) = make_uint4(
                                *reinterpret_cast<const unsigned*>(&h0),
                                *reinterpret_cast<const unsigned*>(&h1),
                                *reinterpret_cast<const unsigned*>(&h2),
                                *reinterpret_cast<const unsigned*>(&h3));
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&xs.h[g][8 * lane]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                stash();
                __syncthreads();
                if (first + kAhead < kSteps) {
                    fetch(first + kAhead);
                } else if (done + 8 < members) {
                    fetch(0);
                }
#pragma unroll
                for (int b_iter = 0; b_iter < 2; ++b_iter) {
                    const int bi        = q + 4 * b_iter;
                    const int off       = own_row * kRowPitch + bi * kBlock + 1;
                    const auto* w32     = reinterpret_cast<const unsigned*>(tile + (off & ~3));
                    const unsigned skew = unsigned(off & 3) * 8;
                    unsigned word[5];
#pragma unroll
                    for (int i = 0; i < 5; ++i) { word[i] = w32[i]; }
                    unsigned cw[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        cw[j] = __funnelshift_r(word[j], word[j + 1], skew);
                    }
                    float blk_acc[8]    = {};
                    const __half* b_ptr = &xs.h[own_row][bi * 32];
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            unsigned a0, a1;
                            codes_f16(cw[j], 4 * half, a0, a1);
                            const uint2 bv =
                                *reinterpret_cast<const uint2*>(b_ptr + 4 * (4 * half + j));
                            mma884(blk_acc, a0, a1, bv.x, bv.y);
                        }
                    }
                    const float s_lo = block_scale(tile[r_lo * kRowPitch + bi * kBlock]);
                    const float s_hi = block_scale(tile[r_hi * kRowPitch + bi * kBlock]);
                    acc[0]           = __fmaf_rn(s_lo, blk_acc[0], acc[0]);
                    acc[1]           = __fmaf_rn(s_lo, blk_acc[1], acc[1]);
                    acc[2]           = __fmaf_rn(s_hi, blk_acc[2], acc[2]);
                    acc[3]           = __fmaf_rn(s_hi, blk_acc[3], acc[3]);
                    acc[4]           = __fmaf_rn(s_lo, blk_acc[4], acc[4]);
                    acc[5]           = __fmaf_rn(s_lo, blk_acc[5], acc[5]);
                    acc[6]           = __fmaf_rn(s_hi, blk_acc[6], acc[6]);
                    acc[7]           = __fmaf_rn(s_hi, blk_acc[7], acc[7]);
                }
                __syncthreads();
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] += __shfl_xor_sync(0xffffffffU, acc[i], 4);
                acc[i] += __shfl_xor_sync(0xffffffffU, acc[i], 8);
            }
            if (q == 0) {
                const int r_base = int(blockIdx.x) * kTile + warp * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int c = (i & 4) + c_lo + (i & 1);
                    if (c < now) {
                        const int r = r_base + (lane & 1) + (i & 2) + 4 * h;
                        const int p = plan->sorted_pairs[first_pair + done + c];
                        if constexpr (Up) {
                            const float v = acc[i] * x_sc[p / routes];
                            y[std::int64_t(p) * N + r] = __float2bfloat16_rn(expert_relu2(v));
                        } else {
                            y[std::int64_t(p) * N + r] = __float2bfloat16_rn(acc[i] * 0x1p-7f);
                        }
                    }
                }
            }
        }
    }
}

// Compacted Volta sm_70 narrow w2 kernel reading ColumnTiles (kDownTile = 64 rows):
// - Consumes NarrowPlan directly (zero -1 / duplicate CTAs).
// - Compact uint8_t scales[kSteps][kDownTile + 8] (9,216 B for Nano -> 25.5 KiB total SMEM,
//   3 CTAs/SM under capture-safe MaxShared 96 KiB; 44.6 KiB for Flash -> 2 CTAs/SM).
// - Active-column bitmask masks[kParts][32] skips exact-zero post-ReLU^2 columns in column order,
//   matching narrow_kernel / cpu_tiles_* bit for bit across members = 1..grouped_pairs (pairs of 2).
template <int K, int N>
__global__ void __launch_bounds__(kDownTile * 4, K <= 4096 ? 3 : 2)
    narrow_tiled_sm70_kernel(Weight base, const void* const* table, int count,
                             const NarrowPlan* __restrict__ plan, const B* __restrict__ x,
                             B* __restrict__ y) {
    const int active_idx = int(blockIdx.y);
    if (active_idx >= plan->active_count) { return; }
    constexpr int kSteps = K / kCols, kParts = kSteps / 32, kThreads = kDownTile * 4;
    constexpr int kTogether = 2, kAhead = 8, kTileBlock = kDownTile * kBlock;
    constexpr int kQuads = kDownTile / 16, kScalePitch = kDownTile + 8;
    static_assert(N % kDownTile == 0 && K % 1024 == 0 && kParts <= kThreads / 32);
    __shared__ __align__(16) B xs[kTogether][K];
    // Raw E8M0 scale bytes; +8 byte stride (72 B = 9 x 8 B, gcd(9,16) = 1) spreads uint2 reads.
    __shared__ __align__(16) unsigned char scales[kSteps][kScalePitch];
    __shared__ unsigned masks[kParts][32]; // [p][lane], bit b: read column 32 (32 p + b) + lane
    const int tid        = int(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int e          = plan->expert_id[active_idx];
    const int first_pair = plan->pair_offset[active_idx];
    const int members    = plan->pair_offset[active_idx + 1] - first_pair;
    const auto* w = table ? static_cast<const unsigned char*>(table[3 * count + e])
                          : static_cast<const unsigned char*>(base) +
                                std::int64_t(e) * N * kSteps * kBlock;
    w += std::int64_t(blockIdx.x) * kSteps * kTileBlock;
    for (int at = tid; at < kSteps * kQuads; at += kThreads) {
        const int st = at / kQuads, q = at % kQuads;
        const uint4 b = *reinterpret_cast<const uint4*>(w + std::int64_t(st) * kTileBlock + q * 16);
        auto* to      = reinterpret_cast<uint2*>(&scales[st][q * 16]);
        to[0]         = make_uint2(b.x, b.y);
        to[1]         = make_uint2(b.z, b.w);
    }
    __syncthreads();
    const unsigned char* codes = w + kDownTile + lane * (kDownTile / 2) + warp * 4;
    const auto pass            = [&]<int Now>(int done) {
#pragma unroll
        for (int g = 0; g < Now; ++g) {
            const int p      = plan->sorted_pairs[first_pair + done + g];
            const auto* from = reinterpret_cast<const uint4*>(x + std::int64_t(p) * K);
            for (int i = tid; i < K / 8; i += kThreads) {
                reinterpret_cast<uint4*>(xs[g])[i] = from[i];
            }
        }
        __syncthreads();
        if (warp < kParts) {
            unsigned bits = 0;
#pragma unroll 8
            for (int b = 0; b < 32; ++b) {
                bool any = false;
#pragma unroll
                for (int g = 0; g < Now; ++g) {
                    any |= (*reinterpret_cast<const unsigned short*>(
                                &xs[g][(32 * warp + b) * kCols + lane]) &
                            0x7fffu) != 0;
                }
                bits |= unsigned(any) << b;
            }
            masks[warp][lane] = bits;
        }
        __syncthreads();
        float sums[Now][8] = {};
        int part           = 0;
        unsigned left      = masks[0][lane];
        const auto step    = [&] { // the next block of 32 columns the lane reads, or -1
            while (!left) {
                if (part == kParts - 1) { return -1; }
                left = masks[++part][lane];
            }
            const int bit = __ffs(left) - 1;
            left &= left - 1;
            return 32 * part + bit;
        };
        while (true) {
            int at[kAhead];
            unsigned c[kAhead];
#pragma unroll
            for (int a = 0; a < kAhead; ++a) {
                at[a] = step();
                if (at[a] >= 0) {
                    c[a] = *reinterpret_cast<const unsigned*>(codes + at[a] * kTileBlock);
                }
            }
            if (at[0] < 0) { break; }
#pragma unroll
            for (int a = 0; a < kAhead; ++a) {
                if (at[a] < 0) { break; }
                float in[Now];
#pragma unroll
                for (int g = 0; g < Now; ++g) {
                    in[g] = __bfloat162float(xs[g][at[a] * kCols + lane]);
                }
                const uint2 s8 = *reinterpret_cast<const uint2*>(&scales[at[a]][8 * warp]);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const unsigned e4 = half == 0 ? s8.x : s8.y;
                    unsigned p, q;
                    codes_bf16(c[a], 4 * half, p, q);
                    const float2 uv0 = pair_of(p), uv1 = pair_of(q);
                    const float f[4] = {__fmul_rn(uv0.x, block_scale(e4 & 0xffu)),
                                        __fmul_rn(uv0.y, block_scale((e4 >> 8) & 0xffu)),
                                        __fmul_rn(uv1.x, block_scale((e4 >> 16) & 0xffu)),
                                        __fmul_rn(uv1.y, block_scale(e4 >> 24))};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#pragma unroll
                        for (int g = 0; g < Now; ++g) {
                            float& sum = sums[g][4 * half + i];
                            sum        = __fmaf_rn(f[i], in[g], sum);
                        }
                    }
                }
            }
        }
        // narrow_kernel's tree over the lanes: columns 16 apart, then 1, 2, 4 and 8.
#pragma unroll
        for (int g = 0; g < Now; ++g) {
            float* v    = sums[g];
            int row     = 0;
            bool writes = true;
#pragma unroll
            for (int s = 0; s < 5; ++s) {
                const int apart  = s == 0 ? 16 : 1 << (s - 1);
                const bool upper = lane & apart;
                if (s < 3) {
                    const int rows = 4 >> s;
#pragma unroll
                    for (int i = 0; i < rows; ++i) {
                        const float give = upper ? v[i] : v[i + rows];
                        const float keep = upper ? v[i + rows] : v[i];
                        v[i]             = keep + __shfl_xor_sync(0xffffffffU, give, apart);
                    }
                    row += upper ? rows : 0;
                } else {
                    v[0] += __shfl_xor_sync(0xffffffffU, v[0], apart);
                    writes = writes && !upper;
                }
            }
            if (writes) {
                const int p = plan->sorted_pairs[first_pair + done + g];
                y[std::int64_t(p) * N + int(blockIdx.x) * kDownTile + 8 * warp + row] =
                    __float2bfloat16_rn(v[0]);
            }
        }
        __syncthreads();
    };
    for (int done = 0; done < members; done += kTogether) {
        if (members - done > 1) {
            pass.template operator()<2>(done);
        } else {
            pass.template operator()<1>(done);
        }
    }
}

// Fallback narrow w2 ColumnTiles kernel for non-Volta GPUs or calls without NarrowPlan.
template <int K, int N>
__global__ void __launch_bounds__(kDownTile * 4)
    narrow_tiled_kernel(Weight base, const void* const* table, int count,
                        const int* __restrict__ ids, const B* __restrict__ x, B* __restrict__ y) {
    constexpr int kSteps = K / kCols, kParts = kSteps / 32, kThreads = kDownTile * 4;
    constexpr int kTogether = 2, kAhead = 8, kTileBlock = kDownTile * kBlock;
    constexpr int kQuads = kDownTile / 16, kScalePitch = kDownTile + 8;
    static_assert(N % kDownTile == 0 && K % 1024 == 0 && kParts <= kThreads / 32);
    __shared__ __align__(16) B xs[kTogether][K];
    __shared__ __align__(16) unsigned char scales[kSteps][kScalePitch];
    __shared__ unsigned masks[kParts][32];
    __shared__ int list[grouped_pairs], members;
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int pair = int(blockIdx.y), pairs = int(gridDim.y), e = ids[pair];
    if (e < 0) { return; }
    bool seen = false;
    for (int q = tid; q < pair; q += kThreads) { seen |= ids[q] == e; }
    if (__syncthreads_or(seen)) { return; }
    if (!warp) {
        int found = 0;
        for (int first = pair; first < pairs; first += 32) {
            const int q         = first + lane;
            const bool same     = q < pairs && ids[q] == e;
            const unsigned mask = __ballot_sync(0xffffffffU, same);
            if (same) { list[found + __popc(mask & ((1U << lane) - 1))] = q; }
            found += __popc(mask);
        }
        if (!lane) { members = found; }
    }
    const auto* w = table ? static_cast<const unsigned char*>(table[3 * count + e])
                          : static_cast<const unsigned char*>(base) +
                                std::int64_t(e) * N * kSteps * kBlock;
    w += std::int64_t(blockIdx.x) * kSteps * kTileBlock;
    for (int at = tid; at < kSteps * kQuads; at += kThreads) {
        const int st = at / kQuads, q = at % kQuads;
        const uint4 b = *reinterpret_cast<const uint4*>(w + std::int64_t(st) * kTileBlock + q * 16);
        auto* to      = reinterpret_cast<uint2*>(&scales[st][q * 16]);
        to[0]         = make_uint2(b.x, b.y);
        to[1]         = make_uint2(b.z, b.w);
    }
    __syncthreads();
    const unsigned char* codes = w + kDownTile + lane * (kDownTile / 2) + warp * 4;
    const auto pass            = [&]<int Now>(int done) {
#pragma unroll
        for (int g = 0; g < Now; ++g) {
            const auto* from = reinterpret_cast<const uint4*>(x + std::int64_t(list[done + g]) * K);
            for (int i = tid; i < K / 8; i += kThreads) {
                reinterpret_cast<uint4*>(xs[g])[i] = from[i];
            }
        }
        __syncthreads();
        if (warp < kParts) {
            unsigned bits = 0;
#pragma unroll 8
            for (int b = 0; b < 32; ++b) {
                bool any = false;
#pragma unroll
                for (int g = 0; g < Now; ++g) {
                    any |= (*reinterpret_cast<const unsigned short*>(
                                &xs[g][(32 * warp + b) * kCols + lane]) &
                            0x7fffu) != 0;
                }
                bits |= unsigned(any) << b;
            }
            masks[warp][lane] = bits;
        }
        __syncthreads();
        float sums[Now][8] = {};
        int part           = 0;
        unsigned left      = masks[0][lane];
        const auto step    = [&] {
            while (!left) {
                if (part == kParts - 1) { return -1; }
                left = masks[++part][lane];
            }
            const int bit = __ffs(left) - 1;
            left &= left - 1;
            return 32 * part + bit;
        };
        while (true) {
            int at[kAhead];
            unsigned c[kAhead];
#pragma unroll
            for (int a = 0; a < kAhead; ++a) {
                at[a] = step();
                if (at[a] >= 0) {
                    c[a] = *reinterpret_cast<const unsigned*>(codes + at[a] * kTileBlock);
                }
            }
            if (at[0] < 0) { break; }
#pragma unroll
            for (int a = 0; a < kAhead; ++a) {
                if (at[a] < 0) { break; }
                float in[Now];
#pragma unroll
                for (int g = 0; g < Now; ++g) {
                    in[g] = __bfloat162float(xs[g][at[a] * kCols + lane]);
                }
                const uint2 s8 = *reinterpret_cast<const uint2*>(&scales[at[a]][8 * warp]);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const unsigned e4 = half == 0 ? s8.x : s8.y;
                    unsigned p, q;
                    codes_bf16(c[a], 4 * half, p, q);
                    const float2 uv0 = pair_of(p), uv1 = pair_of(q);
                    const float f[4] = {__fmul_rn(uv0.x, block_scale(e4 & 0xffu)),
                                        __fmul_rn(uv0.y, block_scale((e4 >> 8) & 0xffu)),
                                        __fmul_rn(uv1.x, block_scale((e4 >> 16) & 0xffu)),
                                        __fmul_rn(uv1.y, block_scale(e4 >> 24))};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#pragma unroll
                        for (int g = 0; g < Now; ++g) {
                            float& sum = sums[g][4 * half + i];
                            sum        = __fmaf_rn(f[i], in[g], sum);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < Now; ++g) {
            float* v    = sums[g];
            int row     = 0;
            bool writes = true;
#pragma unroll
            for (int s = 0; s < 5; ++s) {
                const int apart  = s == 0 ? 16 : 1 << (s - 1);
                const bool upper = lane & apart;
                if (s < 3) {
                    const int rows = 4 >> s;
#pragma unroll
                    for (int i = 0; i < rows; ++i) {
                        const float give = upper ? v[i] : v[i + rows];
                        const float keep = upper ? v[i + rows] : v[i];
                        v[i]             = keep + __shfl_xor_sync(0xffffffffU, give, apart);
                    }
                    row += upper ? rows : 0;
                } else {
                    v[0] += __shfl_xor_sync(0xffffffffU, v[0], apart);
                    writes = writes && !upper;
                }
            }
            if (writes) {
                y[std::int64_t(list[done + g]) * N + int(blockIdx.x) * kDownTile + 8 * warp + row] =
                    __float2bfloat16_rn(v[0]);
            }
        }
        __syncthreads();
    };
    for (int done = 0; done < members; done += kTogether) {
        if (members - done > 1) {
            pass.template operator()<2>(done);
        } else {
            pass.template operator()<1>(done);
        }
    }
}

// Block p: the CPU's row of pair p, which neither stage of the call computed.
template <class G>
__global__ void take_kernel(const uint4* from, uint4* to, const int* cached, const int* missing,
                            const int* cpu) {
    const int p = blockIdx.x;
    if (!*cpu || cached[p] >= 0 || missing[p] >= 0) { return; }
    const int i = p * (G::latent / 8) + threadIdx.x;
    to[i]       = from[i];
}

// Block p: the row of pair p from another rank's products, where that rank holds its expert.
template <class G>
__global__ void gather_kernel(const uint4* from, uint4* to, const int* ids, int first, int last) {
    const int p = blockIdx.x, e = ids[p];
    if (e < first || e >= last) { return; }
    const int i = p * (G::latent / 8) + threadIdx.x;
    to[i]       = from[i];
}

// Volta's FP32 products of the pairs' rows to BF16, squared ReLU first for the up products.
template <bool Up>
__global__ void volta_round_kernel(const float4* from, uint2* to, std::int64_t quads) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < quads;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        float4 v = from[i];
        if (Up) {
            v = make_float4(expert_relu2(v.x), expert_relu2(v.y), expert_relu2(v.z),
                            expert_relu2(v.w));
        }
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
        to[i] = make_uint2(*reinterpret_cast<const unsigned*>(&a),
                           *reinterpret_cast<const unsigned*>(&b));
    }
}

// Direct bitwise E2M1 -> FP16 * 2^-14 high bytes for four rows of one column
// (adapted from 1Cat-vLLM 2.3.0 SM70 qpn_dequant8_tm, Copyright (c) 2025-2026 1CatAI):
// each nibble c = (sign << 3) | mag (mag in 0..7) maps to FP16 high byte (sign << 7) | (mag << 1),
// whose 16-bit word (hi << 8) is exact e2m1(c) * 2^-14 (0, 0.5, 1, 1.5, 2, 3, 4, 6 * 2^-14).
__device__ __forceinline__ unsigned e2m1_f16_x2m14_hi(unsigned codes, int n) {
    if (n == 0) {
        return ((codes << 4) & 0x80808080u) | ((codes << 1) & 0x0E0E0E0Eu);
    }
    return (codes & 0x80808080u) | ((codes >> 3) & 0x0E0E0E0Eu);
}

// Rare-path FP16 scaling for w2 ColumnTiles E8M0 exponents exp > 128 (unrebased scales where
// 2^(exp - 113) would overflow FP16). Exact for all |e2m1 * 2^(exp - 127)| <= 65504 and
// saturates cleanly to +/-65504 (0 Inf, 0 NaN) for extreme exponents exp in 141..254.
__device__ __forceinline__ void volta_scale_x2m14_high(__half2& x, __half2& y, unsigned exp) {
    const unsigned e1 = (exp <= 143u ? (exp - 113u) : 30u) << 10;
    const unsigned p1 = e1 | (e1 << 16);
    const __half2 sc1 = *reinterpret_cast<const __half2*>(&p1);
    const unsigned p2 = 0x78007800u; // 2^15 in half2
    const __half2 sc2 = *reinterpret_cast<const __half2*>(&p2);
    auto finish       = [&](__half2 v) {
        v = __hmul2(v, sc1);
        if (exp >= 144u) { v = __hadd2(v, v); }
        const unsigned u  = *reinterpret_cast<const unsigned*>(&v);
        const unsigned lo = (u & 0x8000u) | min(u & 0x7FFFu, 0x3FFFu);
        const unsigned hi = ((u >> 16) & 0x8000u) | min((u >> 16) & 0x7FFFu, 0x3FFFu);
        const unsigned c  = lo | (hi << 16);
        return __hmul2(*reinterpret_cast<const __half2*>(&c), sc2);
    };
    x = finish(x);
    y = finish(y);
}

// Volta's down products from column tiles (kDownTile rows) on the FP16 tensor cores: the pairs'
// FP16 plane, their factors and the routing's tiles of J pairs, the fragments and the order of the
// sums are the GGUF MoE matrix kernel's (ggml_bridge_sm70.cuh), so the products are its products of
// the rows bit for bit. Block (two tiles of rows, tile of pairs): warp w widens 32 rows of 32
// columns at a time into shared memory of its own, lane 4 c + r columns 4 c ... 4 c + 3 of the rows
// from 8 r on, and multiplies them.
template <int K, int N, int J>
__global__ void __launch_bounds__(128, 4)
    volta_tiled_kernel(Weight w2_base, const void* const* __restrict__ experts, int k_padded,
                       const __half* __restrict__ plane, const float* __restrict__ factors,
                       const int* __restrict__ sorted, const int* __restrict__ bounds,
                       const int* __restrict__ tiles, const int* __restrict__ tile_count,
                       B* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int kStep = 128, kStride = kStep + 8, kWarpRows = 32, kTileBlock = kDownTile * kBlock;
    static_assert(N % (4 * kWarpRows) == 0 && K % kStep == 0 && kDownTile == 2 * kWarpRows);
    __shared__ __align__(16) __half stage[J * kStride];
    __shared__ __align__(16) __half widened[4][kWarpRows][kCols + 4];
    __shared__ int pair_at[J];
    __shared__ float factor_at[J];
    if (int(blockIdx.y) >= *tile_count) { return; }
    const int tile = tiles[blockIdx.y], expert = tile & 0xFFFF;
    const int first   = bounds[expert] + (tile >> 16) * J;
    const int columns = min(J, bounds[expert + 1] - first);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    for (int c = tid; c < J; c += 128) {
        pair_at[c]   = c < columns ? sorted[first + c] : 0;
        factor_at[c] = c < columns ? factors[first + c] : 0.f;
    }
    const int rows0 = int(blockIdx.x) * 4 * kWarpRows + warp * kWarpRows;
    const auto* exp_ptr =
        experts ? static_cast<const unsigned char*>(experts[expert])
                : static_cast<const unsigned char*>(w2_base) +
                      std::size_t(expert) * N * (K / kCols) * kBlock;
    const auto* w = exp_ptr + std::int64_t(rows0 / kDownTile) * (K / kCols) * kTileBlock;
    // The eight rows and the four columns the lane widens.
    const int octet = lane & 3, quad = 4 * (lane >> 2);
    const int in_tile = rows0 % kDownTile + 8 * octet;
    // The rows and the column of each eight its fragments take.
    const int column = (lane & 3) + 4 * (lane >> 4);
    const int own    = ((lane >> 2) & 3) * 8 + column;
    const __half* plane_first = plane + std::int64_t(first) * k_padded;
    __half(&mine)[kWarpRows][kCols + 4] = widened[warp];
    float acc[J / 8][8] = {};
    for (int step = 0; step * kStep < K; ++step) {
        __syncthreads();
        for (int i = tid; i < J * (kStep / 8); i += 128) {
            const int c = i / (kStep / 8), q = i % (kStep / 8);
            uint4 v     = make_uint4(0u, 0u, 0u, 0u);
            if (c < columns) {
                v = *reinterpret_cast<const uint4*>(plane_first + std::int64_t(c) * k_padded +
                                                    step * kStep + q * 8);
            }
            *reinterpret_cast<uint4*>(stage + c * kStride + q * 8) = v;
        }
        __syncthreads();
        for (int s = step * (kStep / kCols); s < (step + 1) * (kStep / kCols); ++s) {
            const auto* block = w + std::int64_t(s) * kTileBlock;
            const uint2 e     = *reinterpret_cast<const uint2*>(block + in_tile);
            unsigned codes[4];
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                codes[i] = *reinterpret_cast<const unsigned*>(
                    block + kDownTile + (quad + i) * (kDownTile / 2) + in_tile / 2);
            }
#    pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned hi[4];
#    pragma unroll
                for (int i = 0; i < 4; ++i) { hi[i] = e2m1_f16_x2m14_hi(codes[i], n); }
                const unsigned p01_lo = __byte_perm(hi[0], hi[1], 0x5140u);
                const unsigned p01_hi = __byte_perm(hi[0], hi[1], 0x7362u);
                const unsigned p23_lo = __byte_perm(hi[2], hi[3], 0x5140u);
                const unsigned p23_hi = __byte_perm(hi[2], hi[3], 0x7362u);
                const unsigned exps   = n ? e.y : e.x;
#    pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const unsigned sel = (r & 1) ? 0x3424u : 0x1404u;
                    const unsigned x_u = __byte_perm(r < 2 ? p01_lo : p01_hi, 0u, sel);
                    const unsigned y_u = __byte_perm(r < 2 ? p23_lo : p23_hi, 0u, sel);
                    const unsigned exp = (exps >> (8 * r)) & 0xffu;
                    __half2 x          = *reinterpret_cast<const __half2*>(&x_u);
                    __half2 y          = *reinterpret_cast<const __half2*>(&y_u);
                    if (exp <= 128u) {
                        const unsigned sh = exp >= 100u ? ((exp - 98u) << 10) : 0u;
                        const unsigned sp = sh | (sh << 16);
                        const __half2 sc  = *reinterpret_cast<const __half2*>(&sp);
                        x                 = __hmul2(x, sc);
                        y                 = __hmul2(y, sc);
                    } else {
                        volta_scale_x2m14_high(x, y, exp);
                    }
                    *reinterpret_cast<uint2*>(&mine[8 * octet + 4 * n + r][quad]) =
                        make_uint2(*reinterpret_cast<const unsigned*>(&x),
                                   *reinterpret_cast<const unsigned*>(&y));
                }
            }
            __syncwarp();
            const __half* b = stage + column * kStride + (s - step * (kStep / kCols)) * kCols;
#    pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint2 a = *reinterpret_cast<const uint2*>(&mine[own][4 * i]);
#    pragma unroll
                for (int g = 0; g < J / 8; ++g) {
                    if (g * 8 >= columns) { break; }
                    const uint2 v = *reinterpret_cast<const uint2*>(b + g * 8 * kStride + 4 * i);
                    float(&c)[8]  = acc[g];
                    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]),
                          "+f"(c[6]), "+f"(c[7])
                        : "r"(a.x), "r"(a.y), "r"(v.x), "r"(v.y));
                }
            }
            __syncwarp(); // the next columns replace these
        }
    }
    const int ep_row0 = int(blockIdx.x) * 4 * kWarpRows + (tid >> 5) * kWarpRows +
                        ((lane >> 2) & 3) * 8 + (lane & 1) + 4 * (lane >> 4);
#    pragma unroll
    for (int g = 0; g < J / 8; ++g) {
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = g * 8 + (i & 4) + (lane & 2) + (i & 1);
            if (c < columns) {
                const int r = ep_row0 + (i & 2);
                out[std::int64_t(pair_at[c]) * N + r] =
                    __float2bfloat16_rn(acc[g][i] * factor_at[c]);
            }
        }
    }
#else
    (void)w2_base;
    (void)experts;
    (void)k_padded;
    (void)plane;
    (void)factors;
    (void)sorted;
    (void)bounds;
    (void)tiles;
    (void)tile_count;
    (void)out;
#endif
}

__global__ void __launch_bounds__(256)
    repack_w2_column_tiles_kernel(const unsigned char* __restrict__ src,
                                  unsigned char* __restrict__ dst, int latent, int width) {
    const int tile                = int(blockIdx.x);
    const int blk                 = int(blockIdx.y);
    const int e                   = int(blockIdx.z);
    const int blocks              = width / 32;
    const std::int64_t stride     = std::int64_t(blocks) * kBlock;
    const std::int64_t exp_bytes  = std::int64_t(latent) * stride;
    const std::int64_t tile_bytes = std::int64_t(kDownTile) * stride;
    const unsigned char* s_tile   = src + e * exp_bytes + tile * tile_bytes;
    unsigned char* d_blk =
        dst + e * exp_bytes + tile * tile_bytes + std::int64_t(blk) * (kDownTile * kBlock);
    const int tid = int(threadIdx.x);
    if (tid < kDownTile) {
        d_blk[tid] = s_tile[std::int64_t(tid) * stride + std::int64_t(blk) * kBlock];
    }
    const int off = tid & 31, g = off >> 2, i = off & 3, c0 = tid >> 5;
    const unsigned char* p0 =
        s_tile + std::int64_t(8 * g + i) * stride + std::int64_t(blk) * kBlock + 1;
    const unsigned char* p1 =
        s_tile + std::int64_t(8 * g + 4 + i) * stride + std::int64_t(blk) * kBlock + 1;
    unsigned char* d_codes = d_blk + kDownTile;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int j            = c0 + 8 * k;
        const unsigned char b0 = p0[j];
        const unsigned char b1 = p1[j];
        d_codes[j * (kDownTile / 2) + off] =
            static_cast<unsigned char>((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
        d_codes[(j + 16) * (kDownTile / 2) + off] =
            static_cast<unsigned char>((b0 >> 4) | (b1 & 0xF0u));
    }
}

std::size_t round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// Volta's part of the workspace after the routing: an FP16 plane of the pairs' inputs, then their
// FP32 products; the down product's plane takes the up products' place.
template <class G>
std::size_t volta_bytes(int pairs) {
    constexpr int latent = G::latent, width = G::width;
    return std::max(round256(ops::gguf::moe_matrix_activation_bytes(latent, pairs)),
                    round256(ops::gguf::moe_matrix_activation_bytes(width, pairs)));
}

// The SIMT kernels' part of the workspace after the routing: the groups, then their count.
int simt_groups(int pairs) { return pairs / kSimtPairs + std::min(pairs, experts); }

// The routed experts on Volta's FP16 tensor cores:
// - w1 in QPN layout (l.w1_qpn): prepare_w1_fp16_kernel + volta_qpn_pf_bm128_w1_kernel (BM=128
//   HMMA.884 directly consuming MoeRouting list 3, supporting both host cache tables and device
//   residency with table == nullptr).
// - w1 in GgufBlocks (opt-out): GGUF MoE matrix kernel (ggml_bridge_sm70.cuh).
// - w2 in ColumnTiles (l.tiled): volta_tiled_kernel (supporting both table != nullptr and device
//   residency with table == nullptr).
template <class G>
void volta_experts(const Layer& l, const void* const* table, int count,
                   const ops::gguf::MoeRouting& r, int slots, const B* input, B* intermediate,
                   B* products, std::byte* space, int n, int pairs, int routes,
                   cudaStream_t stream) {
    constexpr int latent = G::latent, width = G::width;
    const int expected = std::max(1, int(std::int64_t(pairs) * count / mistral5::experts));
    const auto product = [&]<bool Up>(const void* const* experts, int rows, int k, const B* x,
                                      B* out) {
        const auto plan = ops::gguf::moe_matrix_activation(ops::gguf::GgmlType::MXFP4, k, false);
        ops::gguf::quantize_moe_matrix_activation(plan, x, r, pairs, Up ? routes : 1, space,
                                                  stream);
        const ops::gguf::MoeTable bank{.experts   = experts,
                                       .row_bytes = std::int64_t(k / 32 * kBlock),
                                       .rows      = rows,
                                       .k         = k};
        ops::gguf::moe_matrix_product_mxfp4_bf16(bank, r, slots, pairs, space, out, Up, stream,
                                                 expected);
    };
    if (l.w1_qpn) {
        static std::atomic<std::uint64_t> carved_pf_bm128{0};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            const std::uint64_t bit = std::uint64_t(1) << dev;
            if ((carved_pf_bm128.load(std::memory_order_relaxed) & bit) == 0) {
                cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &st) == cudaSuccess &&
                    st == cudaStreamCaptureStatusNone) {
                    const cudaError_t e = cudaFuncSetAttribute(
                        reinterpret_cast<const void*>(volta_qpn_pf_bm128_w1_kernel<latent, width>),
                        cudaFuncAttributePreferredSharedMemoryCarveout, 60);
                    if (e == cudaSuccess) {
                        carved_pf_bm128.fetch_or(bit, std::memory_order_relaxed);
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
        }
        auto* x_fp16 = reinterpret_cast<__half*>(space);
        auto* x_sc =
            reinterpret_cast<float*>(space + round256(std::size_t(n) * latent * sizeof(__half)));
        prepare_w1_fp16_kernel<latent><<<n, 256, 0, stream>>>(input, x_fp16, x_sc);
        const int max_tiles128 = std::min(r.tile_capacity, (pairs + 127) / 128 + slots);
        const dim3 grid128(width / 128, max_tiles128);
        volta_qpn_pf_bm128_w1_kernel<latent, width><<<grid128, 256, 0, stream>>>(
            l.w1, table, l.w1_ep_scales, x_fp16, x_sc, r.sorted, r.bounds,
            r.tiles + std::int64_t(3) * r.tile_capacity, r.tile_count + 3, intermediate, routes);
        CUDA_CHECK(cudaGetLastError());
    } else {
        product.template operator()<true>(table, width, latent, input, intermediate);
    }
    if constexpr (G::down_tiles) {
        if (l.tiled) {
            static std::atomic<std::uint64_t> carved_volta_tiled{0};
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                const std::uint64_t bit = std::uint64_t(1) << dev;
                if ((carved_volta_tiled.load(std::memory_order_relaxed) & bit) == 0) {
                    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess &&
                        st == cudaStreamCaptureStatusNone) {
                        const cudaError_t e1 = cudaFuncSetAttribute(
                            reinterpret_cast<const void*>(volta_tiled_kernel<width, latent, 16>),
                            cudaFuncAttributePreferredSharedMemoryCarveout,
                            cudaSharedmemCarveoutMaxShared);
                        const cudaError_t e2 = cudaFuncSetAttribute(
                            reinterpret_cast<const void*>(volta_tiled_kernel<width, latent, 32>),
                            cudaFuncAttributePreferredSharedMemoryCarveout,
                            cudaSharedmemCarveoutMaxShared);
                        const cudaError_t e3 = cudaFuncSetAttribute(
                            reinterpret_cast<const void*>(volta_tiled_kernel<width, latent, 64>),
                            cudaFuncAttributePreferredSharedMemoryCarveout,
                            cudaSharedmemCarveoutMaxShared);
                        if (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess) {
                            carved_volta_tiled.fetch_or(bit, std::memory_order_relaxed);
                        } else {
                            (void)cudaGetLastError();
                        }
                    }
                }
            }
            const auto plan =
                ops::gguf::moe_matrix_activation(ops::gguf::GgmlType::MXFP4, width, false);
            ops::gguf::quantize_moe_matrix_activation(plan, intermediate, r, pairs, 1, space,
                                                      stream);
            const auto* plane = reinterpret_cast<const __half*>(space);
            // The routing's tiles of 16 << `list` pairs: 16 / 32 / 64 matching ggml_bridge_sm70.
            const auto down = [&]<int J>(int list) {
                const dim3 grid(latent / 128, (pairs + J - 1) / J + slots);
                volta_tiled_kernel<width, latent, J><<<grid, 128, 0, stream>>>(
                    l.w2, table ? (table + 3 * count) : nullptr, plan.k_padded, plane,
                    reinterpret_cast<const float*>(plane + std::size_t(pairs) * plan.k_padded),
                    r.sorted, r.bounds, r.tiles + std::int64_t(list) * r.tile_capacity,
                    r.tile_count + list, products);
            };
            const int average = (expected + slots - 1) / slots;
            if (average <= 16) {
                down.template operator()<16>(0);
            } else if (average <= 48) {
                down.template operator()<32>(1);
            } else {
                down.template operator()<64>(2);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (table) {
        product.template operator()<false>(table + 3 * count, latent, width, intermediate, products);
    } else {
        const int most = simt_groups(pairs);
        auto* groups   = reinterpret_cast<int2*>(space);
        auto* found    = reinterpret_cast<int*>(groups + most);
        simt_groups_kernel<<<1, 1024, 0, stream>>>(r.bounds, count, groups, found);
        grouped_simt_kernel<width, latent, false, false>
            <<<dim3(latent / kSimtRows, most), 128, 0, stream>>>(
                l.w2, nullptr, count, r.bounds, r.sorted, groups, found, intermediate, products,
                routes);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

template <class G>
void take_rows(const void* rows, B* products, const int* cached, const int* missing, const int* cpu,
               int n, int routes, cudaStream_t stream) {
    take_kernel<G><<<n * routes, G::latent / 8, 0, stream>>>(
        static_cast<const uint4*>(rows), reinterpret_cast<uint4*>(products), cached, missing, cpu);
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void gather_rows(const B* rows, B* products, const int* ids, int first, int last, int n,
                 int routes, cudaStream_t stream) {
    gather_kernel<G><<<n * routes, G::latent / 8, 0, stream>>>(
        reinterpret_cast<const uint4*>(rows), reinterpret_cast<uint4*>(products), ids, first, last);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void map_kernel(int* __restrict__ ids, const int* __restrict__ map, int count) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) { ids[i] = map[ids[i]]; }
}

} // namespace

void map_ids(int* ids, const int* map, int count, cudaStream_t stream) {
    map_kernel<<<(count + 255) / 256, 256, 0, stream>>>(ids, map, count);
    CUDA_CHECK(cudaGetLastError());
}

void repack_w2_column_tiles(void* data, int expert_count, int latent, int width,
                            cudaStream_t stream) {
    if (expert_count <= 0 || !data) { return; }
    const std::size_t exp_bytes =
        std::size_t(latent) * std::size_t(width / 32) * std::size_t(kBlock);
    const int batch = std::min(expert_count, 8);
    DeviceBuffer scratch(std::size_t(batch) * exp_bytes);
    auto* base = static_cast<unsigned char*>(data);
    auto* tmp  = static_cast<unsigned char*>(scratch.p);
    for (int done = 0; done < expert_count; done += batch) {
        const int now = std::min(batch, expert_count - done);
        const dim3 grid(latent / kDownTile, width / 32, now);
        repack_w2_column_tiles_kernel<<<grid, 256, 0, stream>>>(
            base + std::size_t(done) * exp_bytes, tmp, latent, width);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(base + std::size_t(done) * exp_bytes, tmp,
                                   std::size_t(now) * exp_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void repack_w1_qpn(void* data, float* ep_scales_dev, int expert_count, int width, int latent,
                   cudaStream_t stream) {
    if (expert_count <= 0 || !data || !ep_scales_dev) { return; }
    const std::size_t exp_bytes =
        std::size_t(width) * std::size_t(latent / 32) * std::size_t(kBlock);
    DeviceBuffer shifts_buf(std::size_t(expert_count) * sizeof(int));
    auto* base   = static_cast<unsigned char*>(data);
    auto* shifts = static_cast<int*>(shifts_buf.p);
    repack_w1_qpn_find_shift_kernel<<<expert_count, 256, 0, stream>>>(
        base, shifts, ep_scales_dev, expert_count, width, latent);
    CUDA_CHECK(cudaGetLastError());
    const int batch = std::min(expert_count, 8);
    DeviceBuffer scratch(std::size_t(batch) * exp_bytes);
    auto* tmp       = static_cast<unsigned char*>(scratch.p);
    const int units = (width / 32) * (latent / 32);
    for (int done = 0; done < expert_count; done += batch) {
        const int now = std::min(batch, expert_count - done);
        const dim3 grid((units + 3) / 4, now);
        repack_w1_qpn_pack_kernel<<<grid, 128, 0, stream>>>(
            base + std::size_t(done) * exp_bytes, tmp, shifts, done, now, width, latent);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(base + std::size_t(done) * exp_bytes, tmp,
                                   std::size_t(now) * exp_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

template <class G>
void narrow_experts(const Layer& l, const void* const* table, int count, const int* ids,
                    const B* input, B* intermediate, B* products, void* workspace, int n,
                    int routes, cudaStream_t stream) {
    constexpr int latent = G::latent, width = G::width;
    const int pairs = n * routes;
    if (n <= 0 || pairs <= 0 || count <= 0) { return; }
    const bool can_run_narrow_sm70 =
        workspace && pairs <= kMaxNarrowPairs && n <= kMaxNarrowTokens &&
        ops::current_device_volta();
    if (l.w1_qpn && !can_run_narrow_sm70) {
        grouped_experts<G>(l, table, count, ids, input, intermediate, products, workspace, n,
                           routes, stream, false);
        return;
    }
    if (can_run_narrow_sm70) {
        static std::atomic<std::uint64_t> carved_sm70{0};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            const std::uint64_t bit = std::uint64_t(1) << dev;
            if ((carved_sm70.load(std::memory_order_relaxed) & bit) == 0) {
                cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &st) == cudaSuccess &&
                    st == cudaStreamCaptureStatusNone) {
                    const cudaError_t e1 = cudaFuncSetAttribute(
                        reinterpret_cast<const void*>(narrow_sm70_kernel<latent, width, true>),
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        cudaSharedmemCarveoutMaxShared);
                    const cudaError_t e2 = cudaFuncSetAttribute(
                        reinterpret_cast<const void*>(narrow_sm70_kernel<width, latent, false>),
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        cudaSharedmemCarveoutMaxShared);
                    const cudaError_t e3 = cudaFuncSetAttribute(
                        reinterpret_cast<const void*>(narrow_tiled_sm70_kernel<width, latent>),
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        cudaSharedmemCarveoutMaxShared);
                    if (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess) {
                        carved_sm70.fetch_or(bit, std::memory_order_relaxed);
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
        }
        auto* base_ws = static_cast<std::byte*>(workspace);
        auto* plan    = reinterpret_cast<NarrowPlan*>(base_ws);
        auto* x_fp16  = reinterpret_cast<__half*>(base_ws + narrow_x_offset());
        auto* x_sc    = reinterpret_cast<float*>(base_ws + narrow_sc_offset<latent>());
        if (fast_router_enabled()) {
            if (pairs <= 64) {
                const int threads = std::min(1 + n, 8) * 32;
                compact_narrow_warp_kernel<latent><<<1, threads, 0, stream>>>(
                    ids, pairs, count, input, n, plan, x_fp16, x_sc);
            } else {
                compact_narrow_mid_kernel<latent><<<1, 256, 0, stream>>>(
                    ids, pairs, count, input, n, plan, x_fp16, x_sc);
            }
        } else {
            compact_narrow_kernel<latent><<<1, 256, 0, stream>>>(
                ids, pairs, count, input, n, plan, x_fp16, x_sc);
        }
        const int max_active = std::min(pairs, count);
        if (l.w1_qpn) {
            narrow_qpn_w1_sm70_kernel<latent, width>
                <<<dim3(width / 64, max_active), 128, 0, stream>>>(
                    l.w1, table, l.w1_ep_scales, plan, x_fp16, x_sc, intermediate, routes);
        } else {
            narrow_sm70_kernel<latent, width, true>
                <<<dim3(width / 32, max_active), 128, 0, stream>>>(
                    l.w1, table, count, plan, input, x_fp16, x_sc, intermediate, routes);
        }
        if constexpr (G::down_tiles) {
            if (l.tiled) {
                narrow_tiled_sm70_kernel<width, latent>
                    <<<dim3(latent / kDownTile, max_active), kDownTile * 4, 0, stream>>>(
                        l.w2, table, count, plan, intermediate, products);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        narrow_sm70_kernel<width, latent, false><<<dim3(latent / 32, max_active), 128, 0, stream>>>(
            l.w2, table, count, plan, intermediate, nullptr, nullptr, products, routes);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    static std::atomic<std::uint64_t> carved_fallback{0};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        const std::uint64_t bit = std::uint64_t(1) << dev;
        if ((carved_fallback.load(std::memory_order_relaxed) & bit) == 0) {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &st) == cudaSuccess &&
                st == cudaStreamCaptureStatusNone) {
                const cudaError_t e1 = cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(narrow_kernel<latent, width, true>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                const cudaError_t e2 = cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(narrow_kernel<width, latent, false>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                const cudaError_t e3 = cudaFuncSetAttribute(
                    reinterpret_cast<const void*>(narrow_tiled_kernel<width, latent>),
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                if (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess) {
                    carved_fallback.fetch_or(bit, std::memory_order_relaxed);
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
    }
    narrow_kernel<latent, width, true><<<dim3(width / 32, pairs), 128, 0, stream>>>(
        l.w1, table, count, ids, input, intermediate, routes);
    if constexpr (G::down_tiles) {
        if (l.tiled) {
            narrow_tiled_kernel<width, latent>
                <<<dim3(latent / kDownTile, pairs), kDownTile * 4, 0, stream>>>(
                    l.w2, table, count, ids, intermediate, products);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    narrow_kernel<width, latent, false><<<dim3(latent / 32, pairs), 128, 0, stream>>>(
        l.w2, table, count, ids, intermediate, products, routes);
    CUDA_CHECK(cudaGetLastError());
}

bool simt_tier() {
    const auto tier = ops::current_device_tier();
    return tier != ops::DeviceTier::Ampere && tier != ops::DeviceTier::Blackwell;
}

bool turing_tier() { return ops::current_device_tier() == ops::DeviceTier::Turing; }

// Turing's part of the workspace after the routing: the factors of the tokens' input rows, then
// those of the pairs' up products.
std::size_t turing_bytes(int n, int pairs) {
    return round256(std::size_t(n + pairs) * sizeof(int));
}

template <class G>
std::size_t expert_workspace_bytes(int n, int routes) {
    const int pairs = n * routes;
    const std::size_t simt = simt_tier() ? std::size_t(simt_groups(pairs)) * sizeof(int2) + sizeof(int) : 0;
    return std::max(narrow_workspace_bytes<G::latent>(),
                    round256(ops::gguf::moe_routing_bytes(experts, pairs)) +
                        std::max({ops::current_device_volta() ? volta_bytes<G>(pairs) : 0,
                                  turing_tier() ? turing_bytes(n, pairs) : 0, round256(simt)}));
}

template <class G>
void grouped_experts(const Layer& l, const void* const* table, int count, const int* ids,
                     const B* input, B* intermediate, B* products, void* workspace, int n,
                     int routes, cudaStream_t stream, bool fast) {
    constexpr int latent = G::latent, width = G::width;
    const int pairs = n * routes;
    if (n <= 0 || pairs <= 0 || count <= 0) { return; }
    const auto r    = ops::gguf::moe_sort_routes(ids, pairs, count, workspace, stream);
    const int slots = std::min(pairs, count);
    if (l.tiled || l.w1_qpn) { fast = false; } // e4m3/i8 fast-prefill paths read rows
    const auto down = [&](const auto& run) {
        if constexpr (G::down_tiles) {
            if (l.tiled) {
                run.template operator()<true>();
                return;
            }
        }
        run.template operator()<false>();
    };
    if (fast && ops::current_device_fp8_mma()) {
        e4m3_experts<G>(l, table, count, r.bounds, r.sorted, r.active, r.active_count, slots, input,
                        intermediate, products, n, routes, stream);
        return;
    }
    if (fast && ops::current_device_tier() == ops::DeviceTier::Ampere) {
        i8_experts<G>(l, table, count, r.bounds, r.sorted, r.active, r.active_count, slots, input,
                      intermediate, products, n, routes, stream);
        return;
    }
    if ((table || l.w1_qpn) && ops::current_device_volta()) {
        auto* space = static_cast<std::byte*>(workspace) +
                      round256(ops::gguf::moe_routing_bytes(experts, pairs));
        volta_experts<G>(l, table, count, r, slots, input, intermediate, products, space, n, pairs,
                         routes, stream);
        return;
    }
    if (turing_tier()) {
        auto* factors = reinterpret_cast<int*>(
            static_cast<std::byte*>(workspace) +
            round256(ops::gguf::moe_routing_bytes(experts, pairs)));
        factor_rows_kernel<latent><<<n, 256, 0, stream>>>(input, factors);
        turing_grouped_kernel<latent, width, true>
            <<<dim3(width / kRows, slots), kWarps * 32, 0, stream>>>(
                l.w1, table, count, r.bounds, r.sorted, r.active, r.active_count, input, factors,
                intermediate, routes);
        factor_rows_kernel<width><<<pairs, 256, 0, stream>>>(intermediate, factors + n);
        down([&]<bool Tiled>() {
            turing_grouped_kernel<width, latent, false, Tiled>
                <<<dim3(latent / kRows, slots), kWarps * 32, 0, stream>>>(
                    l.w2, table, count, r.bounds, r.sorted, r.active, r.active_count, intermediate,
                    factors + n, products, routes);
        });
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (!simt_tier()) {
        // Up products in tiles of 128 rows and 64 pairs, which read each pair's input half as
        // often, down products in tiles of 64 rows and 128 pairs; before Blackwell the inputs come
        // through registers, on Blackwell in cp.async stages. A 2048-token chunk's routes: up 3.31
        // to 3.41 ms against 4.25 to 4.34 in tiles of 64 rows on an RTX 3090 and 4.30 to 4.38
        // against 5.11 to 5.17 on an RTX 5070; down 4.16 to 4.25 against 4.38 to 4.61 in tiles of
        // 128 rows (RTX 3090), 5.02 to 5.07 against 5.09 to 5.20 (RTX 5070).
        const auto run = [&]<bool Staged>() {
            grouped_kernel<latent, width, true, 128, Staged>
                <<<dim3(width / 128, slots), kWarps * 32, 0, stream>>>(
                    l.w1, table, count, r.bounds, r.sorted, r.active, r.active_count, input,
                    intermediate, routes);
            down([&]<bool Tiled>() {
                grouped_kernel<width, latent, false, kRows, Staged, Tiled>
                    <<<dim3(latent / kRows, slots), kWarps * 32, 0, stream>>>(
                        l.w2, table, count, r.bounds, r.sorted, r.active, r.active_count,
                        intermediate, products, routes);
            });
        };
        if (ops::current_device_tier() == ops::DeviceTier::Blackwell) {
            run.template operator()<false>();
        } else {
            run.template operator()<true>();
        }
    } else {
        const int most = simt_groups(pairs);
        auto* groups   = reinterpret_cast<int2*>(static_cast<std::byte*>(workspace) +
                                               round256(ops::gguf::moe_routing_bytes(experts, pairs)));
        auto* found    = reinterpret_cast<int*>(groups + most);
        simt_groups_kernel<<<1, 1024, 0, stream>>>(r.bounds, count, groups, found);
        grouped_simt_kernel<latent, width, true><<<dim3(width / kSimtRows, most), 128, 0, stream>>>(
            l.w1, table, count, r.bounds, r.sorted, groups, found, input, intermediate, routes);
        down([&]<bool Tiled>() {
            grouped_simt_kernel<width, latent, false, Tiled>
                <<<dim3(latent / kSimtRows, most), 128, 0, stream>>>(
                    l.w2, table, count, r.bounds, r.sorted, groups, found, intermediate, products,
                    routes);
        });
    }
    CUDA_CHECK(cudaGetLastError());
}

#define NINFER_MISTRAL5_EXPERTS(G)                                                                \
    template void take_rows<G>(const void*, B*, const int*, const int*, const int*, int, int,     \
                               cudaStream_t);                                                     \
    template void gather_rows<G>(const B*, B*, const int*, int, int, int, int, cudaStream_t);     \
    template void narrow_experts<G>(const Layer&, const void* const*, int, const int*, const B*,  \
                                    B*, B*, void*, int, int, cudaStream_t);                       \
    template std::size_t expert_workspace_bytes<G>(int, int);                                     \
    template void grouped_experts<G>(const Layer&, const void* const*, int, const int*,           \
                                     const B*, B*, B*, void*, int, int, cudaStream_t, bool);
NINFER_MISTRAL5_EXPERTS(Nano)
NINFER_MISTRAL5_EXPERTS(Flash)
#undef NINFER_MISTRAL5_EXPERTS
} // namespace ninfer::models::mistral5::kernels
