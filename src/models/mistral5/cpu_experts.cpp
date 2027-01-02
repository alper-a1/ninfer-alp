#include "models/mistral5/cpu_experts.h"

#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "models/mistral5/activation.h"
#include "models/mistral5/cpu_rows.h"
#include "models/mistral5/model.h"
#include "models/mistral5/weights.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace ninfer::models::mistral5 {
namespace {

// Rows per task are a multiple of 16: 64 bytes of FP32 outputs.
constexpr int kRowQuantum = 16;

template <class Job>
void run(CpuSpinPool* pool, std::size_t count, Job&& job) {
    if (pool) { return pool->run(count, job); }
    for (std::size_t i = 0; i < count; ++i) { job(i); }
}

void rows(const CpuRowsCall& call, ops::GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (backend == ops::GgufCpuBackend::Avx512Vnni) { return cpu_rows_avx512(call); }
    if (ops::gguf_cpu_backend_avx2(backend)) { return cpu_rows_avx2(call); }
#endif
    (void)backend;
    cpu_rows_scalar(call);
}

void tiles(const CpuRowsCall& call, ops::GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (backend == ops::GgufCpuBackend::Avx512Vnni) { return cpu_tiles_avx512(call); }
    if (ops::gguf_cpu_backend_avx2(backend)) { return cpu_tiles_avx2(call); }
#endif
    (void)backend;
    cpu_tiles_scalar(call);
}

void rows_qpn(const CpuRowsCall& call, ops::GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (backend == ops::GgufCpuBackend::Avx512Vnni) { return cpu_rows_qpn_avx512(call); }
    if (ops::gguf_cpu_backend_avx2(backend)) { return cpu_rows_qpn_avx2(call); }
#endif
    (void)backend;
    cpu_rows_qpn_scalar(call);
}

// The kernels here multiply FP32 values: where the processor has AVX-512, its sixteen lanes run
// before the AVX2 kernels that the GGUF products' AVX-VNNI choice would give.
ops::GgufCpuBackend chosen(ops::GgufCpuBackend backend) {
    if (backend == ops::GgufCpuBackend::Automatic &&
        ops::gguf_cpu_backend_available(ops::GgufCpuBackend::Avx512Vnni)) {
        return ops::GgufCpuBackend::Avx512Vnni;
    }
    return ops::gguf_cpu_backend_selected(backend);
}

constexpr float kValues[16] = {0.F,  .5F,  1.F,  1.5F,  2.F,  3.F,  4.F,  6.F,
                               -0.F, -.5F, -1.F, -1.5F, -2.F, -3.F, -4.F, -6.F};

// The power of two of a block's exponent byte; byte 0 is the subnormal 2^-127.
float block_scale(std::uint8_t exponent) {
    return exponent ? std::bit_cast<float>(std::uint32_t(exponent) << 23) : 0x1p-127F;
}

// Rebased QPN E8M0 scale byte matching GPU qpn_e8m0_to_half2: 0 -> 0.0f, 255 -> NaN, else 2^(sr-127).
float qpn_scale(std::uint8_t sr) {
    if (sr == 0U) { return 0.0F; }
    if (sr == 255U) { return std::bit_cast<float>(0x7FC00000U); }
    return std::bit_cast<float>(std::uint32_t(sr) << 23);
}

// The sum of a row's 32 lanes, activated and rounded to BF16: they fold on their halves first,
// then neighbour by neighbour.
float row_sum(float (&lane)[32], bool activate) {
    for (int n = 16; n; n /= 2) {
        for (int j = 0; j < n; ++j) {
            lane[j] = n == 16 ? lane[j] + lane[j + 16] : lane[2 * j] + lane[2 * j + 1];
        }
    }
    const float sum = activate ? expert_relu2(lane[0]) : lane[0];
    const auto bits = std::bit_cast<std::uint32_t>(sum);
    return std::bit_cast<float>((bits + 0x7FFFU + (bits >> 16 & 1U)) & 0xFFFF0000U);
}

} // namespace

void cpu_tiles_scalar(const CpuRowsCall& call) {
    // cpu_rows_scalar's sums by column: lane j takes column j of every block whose input is not
    // zero, for all the rows of a tile.
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    for (int c = 0; c < call.columns; ++c) {
        for (int first = call.begin; first < call.end; first += kDownTile) {
            const std::uint8_t* block = call.weights + first * stride;
            float sums[kDownTile][32] = {};
            for (int at = 0; at < call.k; ++at) {
                if (at != 0 && at % 32 == 0) { block += kDownTile * kMxfp4Block; }
                const float x = call.x[c][at];
                if (x == 0) { continue; }
                const std::uint8_t* codes = block + kDownTile + at % 32 * (kDownTile / 2);
                for (int r = 0; r < kDownTile; ++r) {
                    const unsigned byte = codes[r / 8 * 4 + r % 4];
                    const unsigned code = r & 4 ? byte >> 4 : byte & 15U;
                    float& sum          = sums[r][at % 32];
                    sum = std::fma(kValues[code] * block_scale(block[r]), x, sum);
                }
            }
            for (int r = 0; r < kDownTile; ++r) {
                call.out[c][first + r] = row_sum(sums[r], call.activate);
            }
        }
    }
}

void cpu_rows_scalar(const CpuRowsCall& call) {
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    for (int c = 0; c < call.columns; ++c) {
        for (int r = call.begin; r < call.end; ++r) {
            const std::uint8_t* w = call.weights + r * stride;
            float lane[32]        = {};
            for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
                const float scale = block_scale(w[0]);
                for (int j = 0; j < 32; ++j) {
                    const unsigned code = unsigned(w[1 + j % 16]) >> (j / 16 * 4) & 15U;
                    lane[j] = std::fma(kValues[code] * scale, call.x[c][at + j], lane[j]);
                }
            }
            call.out[c][r] = row_sum(lane, call.activate);
        }
    }
}

void cpu_rows_qpn_scalar(const CpuRowsCall& call) {
    const int sg_count           = call.k / 32;
    const std::size_t codes_sz   = std::size_t(call.n) * std::size_t(call.k) / 2;
    const auto* codes            = reinterpret_cast<const std::uint32_t*>(call.weights);
    const std::uint8_t* scales   = call.weights + codes_sz;
    const float gscale           = call.ep_scale * 0x1p-14F;
    for (int tile = call.begin / 32; tile < call.end / 32; ++tile) {
        for (int lane = 0; lane < 32; ++lane) {
            const int row =
                tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
            float acc[kCpuColumns] = {};
            for (int sg = 0; sg < sg_count; ++sg) {
                const float sc =
                    qpn_scale(scales[(std::size_t(tile) * std::size_t(sg_count) + std::size_t(sg)) *
                                         32 +
                                     std::size_t(lane)]);
                if (sc == 0.0F) { continue; }
                const std::size_t c_base =
                    ((std::size_t(tile) * std::size_t(sg_count) + std::size_t(sg)) * 64 +
                     std::size_t(lane)) *
                    2;
                const std::uint32_t q[4] = {codes[c_base + 0], codes[c_base + 1],
                                            codes[c_base + 64], codes[c_base + 65]};
                for (int c = 0; c < call.columns; ++c) {
                    const float* x = call.x[c] + sg * 32;
                    float blk      = 0.0F;
                    for (int p = 0; p < 4; ++p) {
                        const std::uint32_t w = q[p];
                        const float* xp       = x + p * 8;
                        for (int j = 0; j < 4; ++j) {
                            blk = std::fma(kValues[(w >> (4 * j)) & 15U], xp[2 * j], blk);
                            blk = std::fma(kValues[(w >> (16 + 4 * j)) & 15U], xp[2 * j + 1], blk);
                        }
                    }
                    acc[c] = std::fma(sc, blk, acc[c]);
                }
            }
            for (int c = 0; c < call.columns; ++c) {
                float v = acc[c] * gscale;
                if (call.activate) { v = expert_relu2(v); }
                call.out[c][row] = bf16_value(v);
            }
        }
    }
}

CpuExperts::CpuExperts(int latent, int width, int routes, bool tiled, ops::GgufCpuBackend backend,
                       bool w1_qpn, std::vector<std::vector<float>> w1_ep_scales)
    : latent_(latent), width_(width), routes_(routes), backend_(chosen(backend)), tiled_(tiled),
      w1_qpn_(w1_qpn), w1_ep_scales_(std::move(w1_ep_scales)) {}

std::size_t CpuExperts::input_bytes(int latent, int tokens) {
    return std::size_t(tokens) * latent * 2;
}

std::size_t CpuExperts::product_bytes(int latent, int tokens, int routes) {
    return std::size_t(routes) * input_bytes(latent, tokens);
}

ExpertCpuProducts::Done CpuExperts::compute(const Work& work) {
    using Clock        = std::chrono::steady_clock;
    const auto started = Clock::now();
    const int pairs    = int(work.ids.size());
    if (pairs == 0 || pairs % routes_ != 0) {
        throw std::invalid_argument("Mistral 5 CPU experts: a call of whole tokens");
    }
    const int latent = latent_, width = width_;
    const auto* values = reinterpret_cast<const std::uint16_t*>(work.inputs);
    inputs_.resize(std::size_t(pairs / routes_) * latent);
    for (std::size_t i = 0; i < inputs_.size(); ++i) {
        inputs_[i] = std::bit_cast<float>(std::uint32_t(values[i]) << 16);
    }
    groups_.clear();
    std::size_t columns = 0;
    for (std::size_t i = 0; i < work.experts.size(); ++i) {
        if (work.blobs[i].size() < 2) {
            throw std::invalid_argument("Mistral 5 CPU experts: an expert without its blobs");
        }
        float ep_scale = 0.0F;
        if (w1_qpn_) {
            if (work.layer >= w1_ep_scales_.size() ||
                std::size_t(work.experts[i]) >= w1_ep_scales_[work.layer].size()) {
                throw std::out_of_range("Mistral 5 CPU experts: QPN ep_scale index out of range");
            }
            ep_scale = w1_ep_scales_[work.layer][std::size_t(work.experts[i])];
        }
        bool open = false;
        for (int p = 0; p < pairs; ++p) {
            if (work.ids[std::size_t(p)] != work.experts[i]) { continue; }
            if (!open || groups_.back().size == kCpuColumns) {
                groups_.push_back({reinterpret_cast<const std::uint8_t*>(work.blobs[i][0]),
                                   reinterpret_cast<const std::uint8_t*>(work.blobs[i][1]),
                                   ep_scale,
                                   {},
                                   0,
                                   columns});
                open = true;
            }
            groups_.back().pairs[groups_.back().size++] = p;
            ++columns;
        }
    }
    middle_.resize(columns * width);
    rows_.resize(columns * latent);
    const std::uint32_t threads = work.pool ? work.pool->threads() : 1;
    const auto phase            = [&](bool up) {
        const int k         = up ? latent : width, n = up ? width : latent;
        const bool in_qpn   = up && w1_qpn_;
        const bool in_tiles = !up && tiled_;
        const int quantum   = in_tiles ? kDownTile : (in_qpn ? 32 : kRowQuantum);
        std::vector<RowPart> parts;
        for (const Group& g : groups_) { parts.push_back({n, ExpertSplit::cpu_work(1.0, g.size)}); }
        const auto tasks = row_tasks(parts, threads, quantum);
        run(work.pool, tasks.size(), [&](std::size_t index) {
            const RowTask& task = tasks[index];
            const Group& g      = groups_[task.part];
            CpuRowsCall call;
            call.weights  = up ? g.up : g.down;
            call.k        = k;
            call.n        = n;
            call.begin    = task.begin;
            call.end      = task.end;
            call.columns  = g.size;
            call.ep_scale = g.ep_scale;
            call.activate = up;
            for (int c = 0; c < g.size; ++c) {
                call.x[c]   = up ? inputs_.data() + std::size_t(g.pairs[c] / routes_) * latent
                                            : middle_.data() + (g.at + c) * width;
                call.out[c] = (up ? middle_.data() : rows_.data()) + (g.at + c) * n;
            }
            if (in_qpn) {
                rows_qpn(call, backend_);
            } else if (in_tiles) {
                tiles(call, backend_);
            } else {
                rows(call, backend_);
            }
            if (up) { return; }
            for (int c = 0; c < g.size; ++c) {
                auto* to = reinterpret_cast<std::uint16_t*>(work.products) +
                           std::size_t(g.pairs[c]) * latent;
                for (int r = task.begin; r < task.end; ++r) {
                    to[r] = std::uint16_t(std::bit_cast<std::uint32_t>(call.out[c][r]) >> 16);
                }
            }
        });
    };
    phase(true);
    phase(false);
    const auto done = work.pool ? work.pool->finished() : Clock::now();
    return {product_bytes(latent, pairs / routes_, routes_),
            std::chrono::duration<double, std::micro>(done - started).count()};
}

} // namespace ninfer::models::mistral5
