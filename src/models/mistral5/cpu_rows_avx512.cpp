#include "models/mistral5/cpu_rows_x86.h"
#include "models/mistral5/weights.h"

#include <bit>
#include <vector>

namespace ninfer::models::mistral5 {
namespace {

template <int C>
void run(const CpuRowsCall& call) {
    const __m512 values = _mm512_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F, -0.F, -.5F, -1.F,
                                         -1.5F, -2.F, -3.F, -4.F, -6.F);
    rows<C>(call, [&](const std::uint8_t* w, float* sums) {
        __m512 acc[C][2];
        for (auto& lanes : acc) { lanes[0] = lanes[1] = _mm512_setzero_ps(); }
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m512 table = _mm512_mul_ps(values, _mm512_set1_ps(block_scale(w[0])));
            const __m512i codes =
                _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1)));
            // permutexvar reads the low four bits of each lane.
            const __m512 low  = _mm512_permutexvar_ps(codes, table);
            const __m512 high = _mm512_permutexvar_ps(_mm512_srli_epi32(codes, 4), table);
            for (int c = 0; c < C; ++c) {
                acc[c][0] = _mm512_fmadd_ps(low, _mm512_loadu_ps(call.x[c] + at), acc[c][0]);
                acc[c][1] = _mm512_fmadd_ps(high, _mm512_loadu_ps(call.x[c] + at + 16), acc[c][1]);
            }
        }
        for (int c = 0; c < C; ++c) {
            const __m512 t = _mm512_add_ps(acc[c][0], acc[c][1]);
            sums[c]        = tree(_mm512_castps512_ps256(t),
                                  _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(t), 1)));
        }
    });
}

// Single-blob Volta QPN w1 reader (pure AVX-512F + AVX2 + FMA; ZERO AVX512_VBMI).
template <int C>
void run_qpn_avx512(const CpuRowsCall& call) {
    const __m512 values = _mm512_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F, -0.F, -.5F, -1.F,
                                         -1.5F, -2.F, -3.F, -4.F, -6.F);
    const __m512i idx_even =
        _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i idx_odd =
        _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const __m512i v255         = _mm512_set1_epi32(255);
    const __m512i vnan         = _mm512_set1_epi32(0x7FC00000);
    const __m512 vgscale       = _mm512_set1_ps(call.ep_scale * 0x1p-14F);
    const int sg_count         = call.k / 32;
    const std::size_t codes_sz = std::size_t(call.n) * std::size_t(call.k) / 2;
    const auto* codes          = reinterpret_cast<const std::uint32_t*>(call.weights);
    const std::uint8_t* scales = call.weights + codes_sz;

    auto eval_word = [&](__m512i q, const float* const (&xp)[C], __m512 (&blk)[C]) {
        constexpr int kShifts[8] = {0, 16, 4, 20, 8, 24, 12, 28};
        for (int j = 0; j < 8; ++j) {
            const __m512i nib = kShifts[j] ? _mm512_srli_epi32(q, kShifts[j]) : q;
            const __m512 w    = _mm512_permutexvar_ps(nib, values);
            for (int c = 0; c < C; ++c) {
                blk[c] = _mm512_fmadd_ps(w, _mm512_set1_ps(xp[c][j]), blk[c]);
            }
        }
    };

    alignas(64) float tmp[16];
    for (int tile = call.begin / 32; tile < call.end / 32; ++tile) {
        for (int ht = 0; ht < 2; ++ht) {
            const int lane0 = ht * 16;
            __m512 acc[C];
            for (int c = 0; c < C; ++c) { acc[c] = _mm512_setzero_ps(); }
            for (int sg = 0; sg < sg_count; ++sg) {
                const std::size_t sg_idx =
                    std::size_t(tile) * std::size_t(sg_count) + std::size_t(sg);
                const __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(scales + sg_idx * 32 + lane0)));
                const __mmask16 nz     = _mm512_test_epi32_mask(e, e);
                const __mmask16 is_nan = _mm512_cmpeq_epi32_mask(e, v255);
                const __m512i sc_i     = _mm512_mask_mov_epi32(
                    _mm512_maskz_mov_epi32(nz, _mm512_slli_epi32(e, 23)), is_nan, vnan);
                const __m512 sc = _mm512_castsi512_ps(sc_i);

                __m512 blk[C];
                for (int c = 0; c < C; ++c) { blk[c] = _mm512_setzero_ps(); }
                for (int half = 0; half < 2; ++half) {
                    const std::uint32_t* cp =
                        codes + (sg_idx * 64 + std::size_t(half) * 32 + std::size_t(lane0)) * 2;
                    const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(cp));
                    const __m512i v1 =
                        _mm512_loadu_si512(reinterpret_cast<const __m512i*>(cp + 16));
                    const __m512i qx = _mm512_permutex2var_epi32(v0, idx_even, v1);
                    const __m512i qy = _mm512_permutex2var_epi32(v0, idx_odd, v1);
                    const float* xp0[C];
                    const float* xp1[C];
                    for (int c = 0; c < C; ++c) {
                        xp0[c] = call.x[c] + sg * 32 + half * 16;
                        xp1[c] = xp0[c] + 8;
                    }
                    eval_word(qx, xp0, blk);
                    eval_word(qy, xp1, blk);
                }
                for (int c = 0; c < C; ++c) { acc[c] = _mm512_fmadd_ps(sc, blk[c], acc[c]); }
            }
            const int row_off = ht * 4;
            for (int c = 0; c < C; ++c) {
                _mm512_store_ps(tmp, _mm512_mul_ps(acc[c], vgscale));
                float* dst = call.out[c] + tile * 32 + row_off;
                for (int qp = 0; qp < 4; ++qp) {
                    _mm_storeu_ps(dst + qp * 8, _mm_load_ps(tmp + qp * 4));
                }
            }
        }
        for (int c = 0; c < C; ++c) {
            float* dst = call.out[c] + tile * 32;
            for (int off = 0; off < 32; off += 8) {
                __m256 x = _mm256_loadu_ps(dst + off);
                if (call.activate) { x = expert_relu2(x); }
                _mm256_storeu_ps(dst + off, to_bf16(x));
            }
        }
    }
}

} // namespace

// cpu_tiles_avx2's sums, sixteen rows of a tile at a time (AVX-512F + AVX2 + FMA; zero VBMI).
void cpu_tiles_avx512(const CpuRowsCall& call) {
    const __m512 values = _mm512_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F, -0.F, -.5F, -1.F,
                                         -1.5F, -2.F, -3.F, -4.F, -6.F);
    const __m128i mask  = _mm_set1_epi8(15);
    // The blocks a tile's reads are prefetched ahead.
    constexpr int kSpans = kDownTile / 16, kReach = 6, kTileBlock = kDownTile * kMxfp4Block;
    const int blocks     = call.k / 32;
    std::vector<std::uint32_t> active(static_cast<std::size_t>(blocks));
    for (int c = 0; c < call.columns; ++c) {
        const float* x = call.x[c];
        for (int b = 0; b < blocks; ++b) {
            const auto bits = [&](int at) {
                return std::uint32_t(_mm512_cmp_ps_mask(_mm512_loadu_ps(x + at),
                                                        _mm512_setzero_ps(), _CMP_NEQ_UQ));
            };
            active[b] = bits(32 * b) | bits(32 * b + 16) << 16;
        }
        for (int first = call.begin; first < call.end; first += kDownTile) {
            const std::uint8_t* tile = call.weights + std::int64_t(first) * blocks * kMxfp4Block;
            __m512 acc[32][kSpans];
            for (auto& lane : acc) {
                for (__m512& sum : lane) { sum = _mm512_setzero_ps(); }
            }
            for (int b = 0; b < blocks; ++b) {
                if (b + kReach < blocks || first + kDownTile < call.end) { // the next tile follows
                    const auto* next = tile + std::int64_t(b + kReach) * kTileBlock;
                    _mm_prefetch(reinterpret_cast<const char*>(next), _MM_HINT_T0);
                    for (std::uint32_t m = active[(b + kReach) % blocks]; m; m &= m - 1) {
                        const auto* codes =
                            next + kDownTile + std::countr_zero(m) * (kDownTile / 2);
                        _mm_prefetch(reinterpret_cast<const char*>(codes), _MM_HINT_T0);
                    }
                }
                if (!active[b]) { continue; }
                const std::uint8_t* block = tile + std::int64_t(b) * kTileBlock;
                __m512 scale[kSpans];
                for (int s = 0; s < kSpans; ++s) {
                    const __m512i e = _mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 16 * s)));
                    // The power of two of an exponent byte; byte 0 is the subnormal 2^-127.
                    scale[s] = _mm512_castsi512_ps(_mm512_mask_mov_epi32(
                        _mm512_slli_epi32(e, 23), _mm512_testn_epi32_mask(e, e),
                        _mm512_set1_epi32(0x00400000)));
                }
                for (std::uint32_t m = active[b]; m; m &= m - 1) {
                    const int j         = std::countr_zero(m);
                    const __m512 in     = _mm512_set1_ps(x[32 * b + j]);
                    const auto* columns = block + kDownTile + j * (kDownTile / 2);
                    for (int half = 0; half < 2; ++half) {
                        const __m128i w =
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(columns + 16 * half));
                        const __m128i lo = _mm_and_si128(w, mask);
                        const __m128i hi = _mm_and_si128(_mm_srli_epi16(w, 4), mask);
                        const __m128i spans[2] = {_mm_unpacklo_epi32(lo, hi),
                                                  _mm_unpackhi_epi32(lo, hi)};
                        for (int i = 0; i < 2; ++i) {
                            const int s    = 2 * half + i;
                            const __m512 v = _mm512_mul_ps(
                                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(spans[i]), values),
                                scale[s]);
                            acc[j][s] = _mm512_fmadd_ps(v, in, acc[j][s]);
                        }
                    }
                }
            }
            for (int s = 0; s < kSpans; ++s) { // cpu_rows_scalar's tree, sixteen rows at a time
                __m512 lane[32];
                for (int j = 0; j < 32; ++j) { lane[j] = acc[j][s]; }
                for (int n = 16; n; n /= 2) {
                    for (int j = 0; j < n; ++j) {
                        lane[j] = n == 16 ? _mm512_add_ps(lane[j], lane[j + 16])
                                          : _mm512_add_ps(lane[2 * j], lane[2 * j + 1]);
                    }
                }
                float* out = call.out[c] + first + 16 * s;
                _mm256_storeu_ps(out, to_bf16(_mm512_castps512_ps256(lane[0])));
                _mm256_storeu_ps(out + 8, to_bf16(_mm256_castpd_ps(_mm512_extractf64x4_pd(
                                              _mm512_castps_pd(lane[0]), 1))));
            }
        }
    }
}

void cpu_rows_qpn_avx512(const CpuRowsCall& call) {
    switch (call.columns) {
    case 1:
        return run_qpn_avx512<1>(call);
    case 2:
        return run_qpn_avx512<2>(call);
    case 3:
        return run_qpn_avx512<3>(call);
    default:
        return run_qpn_avx512<4>(call);
    }
}

void cpu_rows_avx512(const CpuRowsCall& call) {
    switch (call.columns) {
    case 1:
        return run<1>(call);
    case 2:
        return run<2>(call);
    case 3:
        return run<3>(call);
    default:
        return run<4>(call);
    }
}

} // namespace ninfer::models::mistral5
