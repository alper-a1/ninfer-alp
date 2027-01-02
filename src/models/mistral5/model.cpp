#include "models/mistral5/model.h"
#include "models/mistral5/kernels.h"
#include <cstdlib>
#include <cstdio>
#include "artifact/views.h"
#include "core/tensor_split.h"
#include "core/weight_view.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "ops/common/device_tier.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5 {

bool is_mistral5(const artifact::Reader& reader) {
    const auto& parts = reader.directory().components;
    const auto text   = parts.find("text");
    return text != parts.end() && text->second.config.contains("architectures") &&
           text->second.config.at("architectures") ==
               nlohmann::json::array({"Mistral5ForCausalLM"});
}

namespace {

// Repack one MXFP4 w2 expert [latent][width] in-place from GgufBlocks into ColumnTiles
// (kDownTile = 64 rows per tile: 64 E8M0 scale bytes + 32 cols x 32 bytes of nibbles per block).
// Operates tile-by-tile through two L2-resident 64*stride scratch buffers (139 KiB for Nano).
void repack_w2_expert_column_tiles(std::uint8_t* expert, int latent, int width,
                                   std::uint8_t* src_tile, std::uint8_t* dst_tile) {
    const int blocks               = width / 32;
    const std::size_t stride       = std::size_t(blocks) * 17;
    const std::size_t tile_bytes   = std::size_t(kDownTile) * stride;
    constexpr std::size_t tile_blk = std::size_t(kDownTile) * 17;
    const int tiles                = latent / kDownTile;
    for (int t = 0; t < tiles; ++t) {
        std::uint8_t* tile_ptr = expert + std::size_t(t) * tile_bytes;
        std::memcpy(src_tile, tile_ptr, tile_bytes);
        for (int b = 0; b < blocks; ++b) {
            std::uint8_t* dst = dst_tile + std::size_t(b) * tile_blk;
            for (int r = 0; r < kDownTile; ++r) {
                dst[r] = src_tile[std::size_t(r) * stride + std::size_t(b) * 17];
            }
            std::uint8_t* dst_codes = dst + kDownTile;
            for (int g = 0; g < kDownTile / 8; ++g) {
                for (int i = 0; i < 4; ++i) {
                    const std::uint8_t* p0 =
                        src_tile + std::size_t(8 * g + i) * stride + std::size_t(b) * 17 + 1;
                    const std::uint8_t* p1 =
                        src_tile + std::size_t(8 * g + 4 + i) * stride + std::size_t(b) * 17 + 1;
                    const int off = 4 * g + i;
                    for (int j = 0; j < 16; ++j) {
                        const std::uint8_t b0 = p0[j];
                        const std::uint8_t b1 = p1[j];
                        dst_codes[j * (kDownTile / 2) + off] =
                            static_cast<std::uint8_t>((b0 & 0x0FU) | ((b1 & 0x0FU) << 4));
                        dst_codes[(j + 16) * (kDownTile / 2) + off] =
                            static_cast<std::uint8_t>((b0 >> 4) | (b1 & 0xF0U));
                    }
                }
            }
        }
        std::memcpy(tile_ptr, dst_tile, tile_bytes);
    }
}

inline std::uint32_t qpn_pack8_host(const std::uint8_t* b, int shift) {
    const std::uint32_t n0 = (std::uint32_t(b[0]) >> shift) & 0xFU;
    const std::uint32_t n1 = (std::uint32_t(b[2]) >> shift) & 0xFU;
    const std::uint32_t n2 = (std::uint32_t(b[4]) >> shift) & 0xFU;
    const std::uint32_t n3 = (std::uint32_t(b[6]) >> shift) & 0xFU;
    const std::uint32_t n4 = (std::uint32_t(b[1]) >> shift) & 0xFU;
    const std::uint32_t n5 = (std::uint32_t(b[3]) >> shift) & 0xFU;
    const std::uint32_t n6 = (std::uint32_t(b[5]) >> shift) & 0xFU;
    const std::uint32_t n7 = (std::uint32_t(b[7]) >> shift) & 0xFU;
    return n0 | (n1 << 4) | (n2 << 8) | (n3 << 12) | (n4 << 16) | (n5 << 20) | (n6 << 24) |
           (n7 << 28);
}

// Repack one MXFP4 w1 expert [width][latent] in-place from GgufBlocks into single-blob Volta QPN
// layout ([0..N*K/2) uint2 codes[N/32][K/16][32], [N*K/2..N*K/2+N*K/32) rebased E8M0 scales
// [N/32][K/32][32]) and return ep_scale = ldexpf(1.f, 14 - shift).
float repack_w1_expert_qpn(std::uint8_t* expert, int width, int latent, std::uint8_t* scratch) {
    const int sg_count           = latent / 32;
    const std::size_t row_stride = std::size_t(sg_count) * 17;
    const std::size_t codes_sz   = std::size_t(width) * std::size_t(latent) / 2;
    const std::size_t exp_bytes  = std::size_t(width) * row_stride;

    int ghi = 0;
    for (int r = 0; r < width; ++r) {
        const std::uint8_t* row = expert + std::size_t(r) * row_stride;
        for (int sg = 0; sg < sg_count; ++sg) {
            const int v = int(row[std::size_t(sg) * 17]);
            if (v > 0 && v < 255 && v > ghi) { ghi = v; }
        }
    }
    const int shift      = (ghi > 0) ? (142 - ghi) : 0;
    const float ep_scale = std::ldexp(1.0F, 14 - shift);

    auto* dst_codes          = reinterpret_cast<std::uint32_t*>(scratch);
    std::uint8_t* dst_scales = scratch + codes_sz;
    const int n_tiles        = width / 32;
    for (int tile = 0; tile < n_tiles; ++tile) {
        for (int lane = 0; lane < 32; ++lane) {
            const int r = tile * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
            const std::uint8_t* row_ptr = expert + std::size_t(r) * row_stride;
            for (int sg = 0; sg < sg_count; ++sg) {
                const std::uint8_t* blk  = row_ptr + std::size_t(sg) * 17;
                const std::size_t c_base =
                    ((std::size_t(tile) * std::size_t(sg_count) + std::size_t(sg)) * 64 +
                     std::size_t(lane)) *
                    2;
                dst_codes[c_base + 0]  = qpn_pack8_host(blk + 1, 0);
                dst_codes[c_base + 1]  = qpn_pack8_host(blk + 9, 0);
                dst_codes[c_base + 64] = qpn_pack8_host(blk + 1, 4);
                dst_codes[c_base + 65] = qpn_pack8_host(blk + 9, 4);

                const std::uint8_t s = blk[0];
                std::uint8_t sr      = 0U;
                if (s == 255U) {
                    sr = 255U;
                } else if (s > 0U) {
                    const int v = int(s) + shift;
                    if (v >= 103) { sr = static_cast<std::uint8_t>(v > 254 ? 254 : v); }
                }
                dst_scales[(std::size_t(tile) * std::size_t(sg_count) + std::size_t(sg)) * 32 +
                           std::size_t(lane)] = sr;
            }
        }
    }
    std::memcpy(expert, scratch, exp_bytes);
    return ep_scale;
}

template <class G>
std::unique_ptr<Model> load_as(const artifact::Reader& reader, const std::filesystem::path& path,
                               ExpertResidency placement, std::optional<std::uint64_t> host_bytes,
                               std::optional<std::uint64_t> locked_bytes, bool mtp,
                               bool draft_head, bool vision, bool stream_vision,
                               bool host_embedding, DeviceContext& device,
                               const StartupObserver* observer,
                               std::span<const double> expert_split,
                               const ExpertRouteCounts& expert_counts) {
    constexpr int hidden = G::hidden, latent = G::latent, width = G::width, heads = G::heads;
    constexpr const char* pattern = G::pattern;
    constexpr int count = int(sizeof(G::pattern)) - 1;
    // A GDP layer's query, key and value rows and its gated output's width; an attention layer's
    // query rows and its indexer's.
    constexpr int gdp_q = heads * key, gdp_k = 3 * gdp_q, gdp_v = 3 * heads * value,
                  gdp_out = heads * value, attention_width = G::query_heads * 256,
                  index_q = G::index_heads * 128;
    const auto& c     = reader.directory().component("text").config;
    const auto& g     = c.at("gdp");
    const auto& m     = c.at("moe");
    const auto& d     = c.at("dsa");
    const auto& floor = g.at("decay").at("lower_bound");
    if (!is_mistral5(reader) || c.at("hybrid_layer_pattern") != pattern ||
        c.at("n_layers") != count || c.at("dim") != hidden || c.at("vocab_size") != vocab ||
        c.at("hidden_dim") != G::mlp || c.at("n_heads") != G::query_heads ||
        c.at("head_dim") != 256 || c.at("n_kv_heads") != 1 || c.at("nope") != "nope" ||
        c.at("norm_eps") != 1e-5 || c.at("ffn_type") != "squared_relu" ||
        c.at("squared_relu_tanh_clamp_scale") != 16 || g.at("num_householder") != 3 ||
        g.at("n_qk_heads") != heads || g.at("n_v_heads") != heads || g.at("qk_head_dim") != key ||
        g.at("v_head_dim") != value || g.at("conv_kernel_size") != 4 ||
        g.at("output_gate") != "mamba2" || g.at("decay").at("activation") != "softplus" ||
        (G::decay_floor == 0.f ? !floor.is_null() : floor != G::decay_floor) ||
        d.at("topk") != index_top || d.at("head_dim") != 128 || d.at("n_heads") != G::index_heads ||
        d.at("rope_head_dim") != 0 ||
        m.at("expert_latent_dim") != latent || m.at("expert_hidden_dim") != width ||
        m.at("num_experts") != experts || m.at("num_experts_per_tok") != selected ||
        m.at("routed_scale") != 3.16 || m.at("num_shared_experts") != 1 ||
        m.at("router_bias_space") != (G::logit_bias ? "logit" : "score") ||
        m.at("renorm_strategy") != "NORMALIZED_SIGMOID" ||
        !m.at("expert_latent_rms_norm").get<bool>() || !m.at("shortcut_moe_pos1").get<bool>() ||
        c.at("residual").at("wide_residual").at("num_residuals") != 3 ||
        c.at("residual").at("wide_residual").at("retention").at("max_forget") != 0.1) {
        throw artifact::ArtifactError(std::string("Expected the ") + G::name +
                                      " GDP, DSA and shortcut MoE configuration");
    }
    auto model        = std::make_unique<Model>();
    auto& out         = *model;
    out.flash         = std::is_same_v<G, Flash>;
    out.placement     = placement;
    out.identity.name = reader.directory().metadata.value("name", std::string(G::name));
    out.identity.artifact_id = reader.artifact_id();
    artifact::Binder binder(reader);
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    auto& front                  = out.frontend;
    front.tokenizer_json         = resource("tokenizer.json");
    front.tokenizer_config_json  = resource("tokenizer_config.json");
    front.chat_template_jinja    = resource("chat_template.jinja");
    front.generation_config_json = resource("generation_config.json");
    front.tokenizer =
        std::make_shared<const qwen3_5::frontend::Tokenizer>(qwen3_5::frontend::TokenizerResources{
            front.tokenizer_json, front.tokenizer_config_json, front.generation_config_json});
    if (front.tokenizer->vocab_size() != vocab || !front.tokenizer->has_exact_token_domain(vocab)) {
        throw artifact::ArtifactError("Mistral 5 requires the full Tekken vocabulary");
    }
    front.public_token_count = vocab;
    const auto env_off = [](const char* name) {
        const char* v = std::getenv(name);
        return v && v[0] == '0' && v[1] == '\0';
    };
    const auto env_on = [](const char* name) {
        const char* v = std::getenv(name);
        return v && v[0] == '1' && v[1] == '\0';
    };
    out.dense_tp   = device.size() == 2 && !env_off("NINFER_MISTRAL5_DENSE_TP");
    out.delta_tp   = out.dense_tp && !env_off("NINFER_MISTRAL5_DELTA_TP");
    out.head_mxfp8 = env_on("NINFER_MISTRAL5_HEAD_MXFP8");

    std::vector<std::pair<Weight*, artifact::ObjectHandle>> pending, pinned;
    std::vector<std::pair<Matrix*, artifact::ObjectHandle>> mxfp8;
    std::string component = "text/";

    auto bind_tp = [&](Matrix& rank0, Matrix& rank1, const std::string& name, std::int64_t rows,
                       std::int64_t cols, bool split_cols) {
        const auto& bindings = reader.directory().bindings;
        const auto found     = bindings.find(component + name);
        if (found == bindings.end() || found->second.parts.size() != 1 ||
            found->second.parts[0].begin != 0) {
            throw artifact::ArtifactError(component + name + " must be one stored tensor");
        }
        const auto object   = found->second.parts[0].object;
        const auto& geom    = reader.geometry(object);
        const bool is_coded = geom.format == QType::BF16_C12_G256;
        const bool is_mxfp8 = geom.format == QType::MXFP8;
        if (!is_coded && !is_mxfp8 && geom.format != QType::BF16) {
            throw artifact::ArtifactError(name + " needs BF16, BF16_C12 or MXFP8");
        }
        const std::int64_t half_r = split_cols ? rows : rows / 2;
        const std::int64_t half_c = split_cols ? cols / 2 : cols;
        Matrix* targets[2]        = {&rank0, &rank1};
        for (std::size_t r = 0; r < 2; ++r) {
            artifact::ObjectSelection sel;
            if (split_cols) {
                sel.rows    = {{0, std::uint64_t(rows)}};
                sel.columns = {{std::uint64_t(r * half_c), std::uint64_t((r + 1) * half_c)}};
            } else {
                sel.rows    = {{std::uint64_t(r * half_r), std::uint64_t((r + 1) * half_r)}};
                sel.columns = {{0, std::uint64_t(cols)}};
            }
            const auto piece  = binder.select_device(object, std::move(sel), r);
            targets[r]->coded  = is_coded;
            targets[r]->values = half_r * half_c;
            pending.emplace_back(&targets[r]->data, piece);
            if (is_mxfp8) { mxfp8.emplace_back(targets[r], piece); }
        }
        const bool encoded = is_coded || is_mxfp8;
        out.coded |= encoded;
        if (encoded && name != "output/weight") {
            out.coded_values = std::max(out.coded_values, half_r * half_c);
        }
    };

    auto bind_weight_tp = [&](Weight& rank0, Weight& rank1, const std::string& name,
                              std::int64_t rows, std::int64_t cols) {
        const auto& bindings = reader.directory().bindings;
        const auto found     = bindings.find(component + name);
        if (found == bindings.end() || found->second.parts.size() != 1 ||
            found->second.parts[0].begin != 0) {
            throw artifact::ArtifactError(component + name + " must be one stored tensor");
        }
        const auto object = found->second.parts[0].object;
        Weight* targets[2] = {&rank0, &rank1};
        for (std::size_t r = 0; r < 2; ++r) {
            artifact::ObjectSelection sel;
            if (cols == 0) {
                // 1D vector of length `rows`
                const std::uint64_t h = std::uint64_t(rows / 2);
                sel.rows    = {{0, 1}};
                sel.columns = {{r * h, (r + 1) * h}};
            } else {
                // 2D tensor [rows, cols] split along rows
                const std::uint64_t h = std::uint64_t(rows / 2);
                sel.rows    = {{r * h, (r + 1) * h}};
                sel.columns = {{0, std::uint64_t(cols)}};
            }
            const auto piece = binder.select_device(object, std::move(sel), r);
            pending.emplace_back(targets[r], piece);
        }
    };
    // A Matrix takes BF16 words plain, in 12 bits each or as MXFP8 rows, a Weight the one format
    // `type`.
    auto bind = [&](auto& slot, const std::string& name, artifact::Shape shape,
                    QType type                = QType::BF16,
                    artifact::Residency where = artifact::Residency::Device) {
        constexpr bool matrix = std::is_same_v<std::remove_reference_t<decltype(slot)>, Matrix>;
        auto ref = binder.parameter(component + name, shape, where,
                                    matrix ? std::nullopt : std::optional(type));
        if (ref.binding.parts.size() != 1 || ref.binding.parts[0].begin != 0) {
            throw artifact::ArtifactError(name +
                                          " needs a contiguous weight at the start of its object");
        }
        const auto object = ref.binding.parts.front().object;
        Weight* data      = nullptr;
        if constexpr (matrix) {
            const auto& geometry = reader.geometry(object);
            slot.coded           = geometry.format == QType::BF16_C12_G256;
            slot.values          = std::int64_t(shape[0]) * shape[1];
            if (geometry.format == QType::MXFP8) {
                if (geometry.layout != QuantLayout::RowSplit || shape[1] % 256 ||
                    geometry.padded_columns != shape[1] || where != artifact::Residency::Device) {
                    throw artifact::ArtifactError(name + " needs MXFP8 rows of whole 256 columns");
                }
                mxfp8.emplace_back(&slot, object);
            } else if (!slot.coded && geometry.format != QType::BF16) {
                throw artifact::ArtifactError(
                    name + " needs BF16 words, plain, in 12 bits each or as MXFP8 rows");
            }
            const bool encoded = slot.coded || geometry.format == QType::MXFP8;
            out.coded |= encoded;
            if (encoded && name != "output/weight") {
                out.coded_values = std::max(out.coded_values, slot.values);
            }
            data = &slot.data;
        } else {
            data = &slot;
        }
        if (where == artifact::Residency::Device) { pending.emplace_back(data, object); }
        if (where == artifact::Residency::Pinned) { pinned.emplace_back(data, object); }
        return ref;
    };
    const auto table =
        bind(out.embedding, "tok_embeddings/weight", {vocab, hidden}, QType::BF16,
             host_embedding ? artifact::Residency::Mapped : artifact::Residency::Device);
    if (out.dense_tp) {
        bind_tp(out.head_tp[0], out.head_tp[1], "output/weight", vocab, hidden, false);
    } else {
        bind(out.head, "output/weight", {vocab, hidden});
    }
    bind(out.norm, "norm/weight", {hidden});
    bind(out.readout, "wide_residual_readout/read_logit", {3});
    std::vector<ExpertBankReferences> banks;
    out.layers.reserve(count + 1);
    // Expert parallelism over the devices' own experts: each rank's experts of each MoE layer, the
    // MTP layer's in plain ranges (no profile counts its routes).
    const std::size_t ranks = expert_split.size();
    std::vector<std::tuple<std::size_t, int, bool, artifact::ObjectHandle>> pieces;
    if (ranks) {
        if (placement != ExpertResidency::Device || ranks != device.size() || ranks < 2) {
            throw std::invalid_argument("Mistral 5 divides its device experts over two or more "
                                        "devices, a share each");
        }
        out.ends = split_shares(experts, unit_positions(experts, 1), expert_split);
        if (out.ends[1] == 0) {
            throw std::invalid_argument(
                "Mistral 5: the first device of --tensor-split needs a share of the experts");
        }
        out.owners = place_experts(experts, std::size_t(std::count(pattern, pattern + count, 'E')),
                                   out.ends, expert_counts);
        if (mtp) { out.owners.push_back(place_experts(experts, 1, out.ends, {}).front()); }
    }
    for (int i = 0; i < count + int(mtp); ++i) {
        const bool drafting = i == count;
        if (drafting) {
            const auto& config = reader.directory().component("mtp").config;
            const bool shortcut =
                config.contains("shortcut_moe") && config.at("shortcut_moe").is_boolean() &&
                config.at("shortcut_moe").get<bool>();
            if (config.at("n_layers") != 1 || config.at("depth") != 3 ||
                config.at("norm_strategy") != "megatron" || !config.at("is_moe").get<bool>() ||
                config.at("nope") != "nope" || config.at("dsa").at("topk") != index_top ||
                config.at("dsa").at("n_heads") != G::index_heads || shortcut != G::mtp_shortcut) {
                throw artifact::ArtifactError(std::string("Expected the ") + G::name +
                                              " MTP block");
            }
            component = "mtp/";
            auto& d   = out.mtp.emplace();
            bind(d.norm_e, "norm_e/weight", {hidden});
            bind(d.norm_h, "norm_h/weight", {hidden});
            bind(d.norm, "norm/weight", {hidden});
            bind(d.linear, "linear/weight", {hidden, hidden * 2});
        }
        if (pattern[i] == 'E') { continue; }
        auto& l               = drafting ? out.mtp->layer : out.layers.emplace_back();
        l.kind                = drafting ? '*' : pattern[i];
        const std::string p   = "layers/" + std::to_string(drafting ? 0 : i) + "/";
        const auto connection = [&](Connection& x, const std::string& name) {
            const auto base = p + name + "_connection/";
            if (!drafting) {
                bind(x.read, base + "reader/read_logit", {3});
                bind(x.write, base + "writer/write_logit", {3});
                bind(x.retention, base + "writer/discount/retention_logit", {3});
            }
            bind(x.norm, p + name + "_norm/weight", {hidden});
        };
        if (l.kind == '-') {
            connection(l.ffn, "ffn");
            if (out.dense_tp) {
                bind_tp(l.up, l.up_peer, p + "ffn/ffn/w1/weight", G::mlp, hidden, false);
                bind_tp(l.down, l.down_peer, p + "ffn/ffn/w2/weight", hidden, G::mlp, true);
            } else {
                bind(l.up, p + "ffn/ffn/w1/weight", {G::mlp, hidden});
                bind(l.down, p + "ffn/ffn/w2/weight", {hidden, G::mlp});
            }
            continue;
        }
        connection(l.mixer, "attention");
        const auto a = p + "attention/";
        if (l.kind == 'M') {
            l.state = out.recurrent++;
            if (out.delta_tp) {
                bind_tp(l.q, l.q_peer, a + "wq/weight", gdp_q, hidden, false);
                bind_tp(l.k, l.k_peer, a + "wk/weight", gdp_k, hidden, false);
                bind_tp(l.v, l.v_peer, a + "wv/weight", gdp_v, hidden, false);
                bind_weight_tp(l.q_conv, l.q_conv_peer, a + "q_conv1d/weight", gdp_q, 4);
                bind_weight_tp(l.k_conv, l.k_conv_peer, a + "k_conv1d/weight", gdp_k, 4);
                bind_weight_tp(l.v_conv, l.v_conv_peer, a + "v_conv1d/weight", gdp_v, 4);
                bind_tp(l.decay, l.decay_peer, a + "w_decay/weight", heads, hidden, false);
                bind_tp(l.beta, l.beta_peer, a + "w_beta/weight", 3 * heads, hidden, false);
                bind_tp(l.gate, l.gate_peer, a + "wo_gate/weight", gdp_out, hidden, false);
                bind_weight_tp(l.a_log, l.a_log_peer, a + "decay/A_log", heads, 0);
                bind_weight_tp(l.dt, l.dt_peer, a + "decay/dt_bias", heads, 0);
                bind_weight_tp(l.o_norm, l.o_norm_peer, a + "o_norm/weight", gdp_out, 0);
                bind_tp(l.out, l.out_peer, a + "wo/weight", hidden, gdp_out, true);
            } else {
                bind(l.q, a + "wq/weight", {gdp_q, hidden});
                bind(l.k, a + "wk/weight", {gdp_k, hidden});
                bind(l.v, a + "wv/weight", {gdp_v, hidden});
                bind(l.q_conv, a + "q_conv1d/weight", {gdp_q, 4});
                bind(l.k_conv, a + "k_conv1d/weight", {gdp_k, 4});
                bind(l.v_conv, a + "v_conv1d/weight", {gdp_v, 4});
                bind(l.decay, a + "w_decay/weight", {heads, hidden});
                bind(l.beta, a + "w_beta/weight", {3 * heads, hidden});
                bind(l.gate, a + "wo_gate/weight", {gdp_out, hidden});
                bind(l.a_log, a + "decay/A_log", {heads});
                bind(l.dt, a + "decay/dt_bias", {heads});
                bind(l.o_norm, a + "o_norm/weight", {gdp_out});
                bind(l.out, a + "wo/weight", {hidden, gdp_out});
            }
        } else {
            l.state = out.attention++;
            bind(l.q, a + "wq/weight", {attention_width, hidden});
            bind(l.k, a + "wk/weight", {256, hidden});
            bind(l.v, a + "wv/weight", {256, hidden});
            bind(l.out, a + "wo/weight", {hidden, attention_width});
            const auto j = a + "indexer/";
            bind(l.idx_q, j + "wq_b/weight", {index_q, hidden});
            bind(l.idx_k, j + "wk/weight", {128, hidden});
            bind(l.idx_w, j + "weights_proj/weight", {G::index_heads, hidden});
            bind(l.idx_norm, j + "q_input_norm/weight", {hidden});
            bind(l.idx_bias, j + "q_input_norm/bias", {hidden});
            bind(l.idx_k_norm, j + "k_norm/weight", {128});
            bind(l.idx_k_bias, j + "k_norm/bias", {128});
        }
        if (!drafting && pattern[i + 1] != 'E') { continue; }
        l.bank = out.routed++;
        connection(l.ffn, "ffn");
        if (!drafting) { bind(l.shortcut, p + "shortcut_moe_reader/read_logit", {3}); }
        if (!drafting || G::mtp_shortcut) {
            bind(l.pre_norm, p + "shortcut_moe_pre_norm/weight", {hidden});
        }
        bind(l.router, p + "gate/weight", {experts, hidden});
        bind(l.bias, p + "router_biases", {experts}, QType::FP32);
        bind(l.compress, p + "routed_expert_down_proj/weight", {latent, hidden});
        bind(l.latent_norm, p + "routed_expert_norm/weight", {latent});
        bind(l.expand, p + "routed_expert_up_proj/weight", {hidden, latent});
        if (out.dense_tp) {
            bind_tp(l.up, l.up_peer, p + "shared_experts/w1/weight", width, hidden, false);
            bind_tp(l.down, l.down_peer, p + "shared_experts/w2/weight", hidden, width, true);
        } else {
            bind(l.up, p + "shared_experts/w1/weight", {width, hidden});
            bind(l.down, p + "shared_experts/w2/weight", {hidden, width});
        }
        const auto where = placement == ExpertResidency::Device ? artifact::Residency::Device
                           : placement == ExpertResidency::Host ? artifact::Residency::PinnedOrFiles
                                                                : artifact::Residency::Values;
        if (!out.owners.empty()) {
            // Each rank's rows of the two banks, expert after expert, on its own device.
            for (const auto& [name, rows, columns, second] :
                 {std::tuple{p + "experts/w1", std::uint64_t(width), std::uint64_t(latent), false},
                  std::tuple{p + "experts/w2", std::uint64_t(latent), std::uint64_t(width), true}}) {
                const auto& bindings = reader.directory().bindings;
                const auto found     = bindings.find(component + name);
                if (found == bindings.end() || found->second.parts.size() != 1 ||
                    found->second.parts[0].begin != 0 ||
                    found->second.elements != std::uint64_t(experts) * rows * columns ||
                    reader.geometry(found->second.parts[0].object).format != QType::GGUF_MXFP4) {
                    throw artifact::ArtifactError(name + " needs one MXFP4 object of every expert");
                }
                for (std::size_t r = 0; r < ranks; ++r) {
                    artifact::ObjectSelection selection;
                    for (const std::uint32_t e : out.owners[std::size_t(l.bank)][r]) {
                        const std::uint64_t begin = std::uint64_t(e) * rows;
                        if (!selection.rows.empty() && selection.rows.back().second == begin) {
                            selection.rows.back().second += rows;
                        } else {
                            selection.rows.emplace_back(begin, begin + rows);
                        }
                    }
                    if (selection.rows.empty()) { continue; }
                    selection.columns = {{0, columns}};
                    pieces.emplace_back(r, l.bank, second,
                                        binder.select_device(found->second.parts[0].object,
                                                             std::move(selection), r));
                }
            }
        } else {
            auto w1 = bind(l.w1, p + "experts/w1", {experts * width, latent}, QType::GGUF_MXFP4,
                           where);
            auto w2 = bind(l.w2, p + "experts/w2", {experts * latent, width}, QType::GGUF_MXFP4,
                           where);
            if (where != artifact::Residency::Device) {
                banks.push_back({std::move(w1), std::move(w2)});
            }
        }
    }
    if (vision) {
        const auto& config = reader.directory().component("vision").config;
        if (config.at("num_hidden_layers") != 30 || config.at("num_attention_heads") != 16 ||
            config.at("patch_size") != 14 || config.at("spatial_merge_size") != 2 ||
            config.at("hidden_size") != 2048 || config.at("max_image_size") != 1540 ||
            config.at("image_token_id") != 10 || config.at("image_break_token_id") != 12 ||
            config.at("image_end_token_id") != 13 || config.at("rope_theta") != 10000 ||
            !config.at("projector_gelu_tanh_approximate").get<bool>()) {
            throw artifact::ArtifactError("Expected the Mistral 5 Pixtral encoder");
        }
        component = "vision/";
        auto& v    = out.vision.emplace();
        v.streamed = stream_vision;
        // Streamed, a block's matrices go to the device as the tower reaches them.
        const auto blocks = stream_vision ? artifact::Residency::Pinned : artifact::Residency::Device;
        bind(v.patch, "vision_encoder/patch_conv/weight", {2048, 588});
        bind(v.pre, "vision_encoder/ln_pre/weight", {2048});
        bind(v.norm, "pre_mm_projector_norm/weight", {2048});
        bind(v.merge, "patch_merger/merging_layer/weight", {2048, 8192});
        bind(v.input, "vision_language_adapter/w_in/weight", {hidden, 2048});
        bind(v.output, "vision_language_adapter/w_out/weight", {hidden, hidden});
        int i = 0;
        for (auto& b : v.blocks) {
            const auto prefix = "vision_encoder/transformer/layers/" + std::to_string(i++) + "/";
            bind(b.attention_norm, prefix + "attention_norm/weight", {2048});
            bind(b.ffn_norm, prefix + "ffn_norm/weight", {2048});
            bind(b.q, prefix + "attention/wq/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.k, prefix + "attention/wk/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.v, prefix + "attention/wv/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.out, prefix + "attention/wo/weight", {2048, 2048}, QType::BF16, blocks);
            bind(b.gate, prefix + "feed_forward/w1/weight", {6144, 2048}, QType::BF16, blocks);
            bind(b.up, prefix + "feed_forward/w3/weight", {6144, 2048}, QType::BF16, blocks);
            bind(b.down, prefix + "feed_forward/w2/weight", {2048, 6144}, QType::BF16, blocks);
        }
    }
    std::optional<artifact::ParameterReference> drafts;
    std::array<std::optional<artifact::ObjectHandle>, 2> drafts_tp;
    if (mtp && draft_head) {
        bool split_draft = false;
        if (out.dense_tp && vocab % 2 == 0) {
            const auto& bindings = reader.directory().bindings;
            const auto found     = bindings.find("proposal/head");
            if (found != bindings.end() && found->second.parts.size() == 1 &&
                found->second.parts[0].begin == 0) {
                const auto object = found->second.parts[0].object;
                const std::uint64_t half_v = std::uint64_t(vocab / 2);
                for (std::size_t r = 0; r < 2; ++r) {
                    artifact::ObjectSelection sel;
                    sel.rows    = {{r * half_v, (r + 1) * half_v}};
                    sel.columns = {{0, std::uint64_t(hidden)}};
                    drafts_tp[r] = binder.select_device(object, std::move(sel), r);
                }
                split_draft = true;
            }
        }
        if (!split_draft) {
            drafts = binder.parameter("proposal/head", {vocab, hidden}, artifact::Residency::Device);
        }
    }
    StoredExpertBanks stored(reader, banks,
                             {.experts    = experts,
                              .width      = width,
                              .input      = latent,
                              .gated      = false,
                              .down_tiles = G::down_tiles});
    out.backing = artifact::materialize(reader, std::move(binder).finish(), device, observer,
                                        nullptr,
                                        {.files_after_bytes  = host_bytes,
                                         .locked_after_bytes = locked_bytes});
    for (const auto& [slot, id] : pending) { *slot = out.backing.device_parent(id).data; }
    for (const auto& [matrix, id] : mxfp8) {
        const auto& parent = out.backing.device_parent(id);
        if (parent.geometry.format != QType::MXFP8 || parent.geometry.layout != QuantLayout::RowSplit) {
            throw artifact::ArtifactError("Mistral 5 MXFP8 rows changed their layout at load");
        }
        matrix->scales = parent.data + parent.geometry.scale_offset;
    }
    for (const auto& [slot, id] : pinned) { *slot = out.backing.pinned_parent(id).data; }
    if (!out.owners.empty()) {
        out.pieces.assign(ranks, std::vector<Model::Piece>(std::size_t(out.routed)));
        for (const auto& [rank, bank, second, id] : pieces) {
            auto& piece = out.pieces[rank][std::size_t(bank)];
            (second ? piece.w2 : piece.w1) = out.backing.device_parent(id).data;
        }
        const auto own = [&](Layer& l) {
            if (l.bank < 0) { return; }
            l.w1 = out.pieces[0][std::size_t(l.bank)].w1;
            l.w2 = out.pieces[0][std::size_t(l.bank)].w2;
        };
        for (auto& l : out.layers) { own(l); }
        if (out.mtp) { own(out.mtp->layer); }
    }
    if (host_embedding) {
        out.embedding = out.backing.mapped_parent(table.binding.parts.front().object).data;
    }
    if (out.dense_tp) { out.head = out.head_tp[0]; }
    {
        const auto fmt = [](const Matrix& m) {
            return m.scales ? "MXFP8" : (m.coded ? "BF16_C12" : "BF16");
        };
        const Layer* m_l = nullptr;
        const Layer* a_l = nullptr;
        const Layer* d_l = nullptr;
        const Layer* e_l = nullptr;
        for (const auto& l : out.layers) {
            if (!m_l && l.kind == 'M') { m_l = &l; }
            if (!a_l && l.kind == '*') { a_l = &l; }
            if (!d_l && l.kind == '-') { d_l = &l; }
            if (!e_l && l.bank >= 0) { e_l = &l; }
        }
        std::fprintf(stderr,
                     "[alp-sm70-opt] Mistral 5 formats: head=%s dense_up=%s dense_down=%s "
                     "shared_up=%s shared_down=%s M.q=%s M.out=%s A.q=%s A.out=%s (dense_tp=%d)\n",
                     fmt(out.head), d_l ? fmt(d_l->up) : "-", d_l ? fmt(d_l->down) : "-",
                     e_l ? fmt(e_l->up) : "-", e_l ? fmt(e_l->down) : "-",
                     m_l ? fmt(m_l->q) : "-", m_l ? fmt(m_l->out) : "-",
                     a_l ? fmt(a_l->q) : "-", a_l ? fmt(a_l->out) : "-", int(out.dense_tp));
    }
    if (out.head_mxfp8) {
        const auto quantize_head = [&](std::size_t rank, Matrix& mat, int rows) {
            if (mat.scales) { return; } // already MXFP8
            RankBinding bind_rank(device, rank);
            cudaStream_t st = device.rank(rank).stream;
            const std::int64_t values      = std::int64_t(rows) * hidden;
            const std::size_t code_bytes   = std::size_t(values);
            const std::size_t scale_offset = (code_bytes + 255) / 256 * 256;
            const std::size_t scale_bytes  = std::size_t(values / 32);
            out.head_mxfp8_bufs[rank]      = DeviceBuffer(scale_offset + scale_bytes);
            auto* dst_codes  = static_cast<unsigned char*>(out.head_mxfp8_bufs[rank].p);
            auto* dst_scales = dst_codes + scale_offset;
            if (mat.coded) {
                constexpr int kBand = 4096;
                DeviceBuffer tmp(std::size_t(kBand) * hidden * sizeof(kernels::B));
                for (int r0 = 0; r0 < rows; r0 += kBand) {
                    const int cnt = std::min(kBand, rows - r0);
                    kernels::decode(mat, r0, cnt, hidden, static_cast<kernels::B*>(tmp.p), st);
                    kernels::quantize_mxfp8(static_cast<const kernels::B*>(tmp.p),
                                            dst_codes + std::int64_t(r0) * hidden,
                                            dst_scales + std::int64_t(r0) * (hidden / 32),
                                            std::int64_t(cnt) * hidden, st);
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
            } else {
                kernels::quantize_mxfp8(static_cast<const kernels::B*>(mat.data), dst_codes,
                                        dst_scales, values, st);
                CUDA_CHECK(cudaStreamSynchronize(st));
            }
            mat.data   = dst_codes;
            mat.scales = dst_scales;
            mat.coded  = false;
            out.coded  = true;
        };
        if (out.dense_tp) {
            quantize_head(0, out.head_tp[0], vocab / 2);
            quantize_head(1, out.head_tp[1], vocab / 2);
            out.head = out.head_tp[0];
        } else {
            quantize_head(0, out.head, vocab);
        }
        std::fprintf(stderr, "[alp-sm70-opt] Mistral 5 lm_head quantized to MXFP8 (dense_tp=%d)\n",
                     int(out.dense_tp));
    }
    if (drafts_tp[0] && drafts_tp[1]) {
        const auto make_half = [&](artifact::ObjectHandle h) {
            const auto& parent = out.backing.device_parent(h);
            WeightView view;
            view.shape = {std::uint64_t(vocab / 2), std::uint64_t(hidden)};
            view.parts.push_back({&parent, 0, parent.geometry.elements});
            return native_weight(view);
        };
        out.mtp->head      = make_half(*drafts_tp[0]);
        out.mtp->head_peer = make_half(*drafts_tp[1]);
        std::fprintf(stderr, "[alp-sm70-opt] Mistral 5 proposal/head split TP=2 (%d rows/rank)\n",
                     vocab / 2);
    } else if (drafts) {
        out.mtp->head = native_weight(artifact::bind_view(*drafts, out.backing));
    }
    out.banks = std::move(stored).resolve(reader, out.backing);
    if (!banks.empty()) {
        for (const auto& file : reader.directory().files) {
            out.files.push_back(file.path ? path.parent_path() / *file.path : path);
        }
    }
    const bool tiled_w2_opt_out = env_off("NINFER_MISTRAL5_TILED_W2");
    const bool can_tile_w2 =
        G::down_tiles && (latent % kDownTile == 0) && (width % 32 == 0) && !tiled_w2_opt_out;
    const auto mark_layers_tiled = [&] {
        out.tiled = true;
        for (auto& l : out.layers) {
            if (l.bank >= 0) { l.tiled = true; }
        }
        if (out.mtp && out.mtp->layer.bank >= 0) { out.mtp->layer.tiled = true; }
    };
    if (!out.banks.empty()) {
        const bool already_tiled = out.banks.front().down_tiles;
        for (const auto& bank : out.banks) {
            if (bank.down_tiles != already_tiled) {
                throw artifact::ArtifactError("Mistral 5: mixed tiled and row-major w2 banks");
            }
        }
        if (already_tiled) {
            mark_layers_tiled();
        } else if (can_tile_w2) {
            const std::uint64_t expected_bytes =
                std::uint64_t(latent) * std::uint64_t(width / 32) * 17ULL;
            std::vector<std::pair<ExpertBlob*, std::uint8_t*>> targets;
            targets.reserve(out.banks.size() * std::size_t(experts));
            bool all_in_host_memory = true;
            for (auto& bank : out.banks) {
                if (bank.down_type != QType::GGUF_MXFP4) {
                    all_in_host_memory = false;
                    break;
                }
                for (auto& exp_blobs : bank.delivery.experts) {
                    if (exp_blobs.size() < 2) {
                        all_in_host_memory = false;
                        break;
                    }
                    ExpertBlob& w2_blob = exp_blobs[1];
                    if (w2_blob.bytes != expected_bytes) {
                        all_in_host_memory = false;
                        break;
                    }
                    std::uint8_t* ptr = nullptr;
                    if (w2_blob.pinned != nullptr) {
                        ptr = const_cast<std::uint8_t*>(
                            static_cast<const std::uint8_t*>(w2_blob.pinned));
                    } else if (w2_blob.extents.size() == 1 &&
                               w2_blob.extents[0].memory != nullptr &&
                               w2_blob.extents[0].bytes == expected_bytes) {
                        ptr = const_cast<std::uint8_t*>(
                            reinterpret_cast<const std::uint8_t*>(w2_blob.extents[0].memory));
                    } else {
                        all_in_host_memory = false;
                        break;
                    }
                    targets.emplace_back(&w2_blob, ptr);
                }
                if (!all_in_host_memory) { break; }
            }
            if (all_in_host_memory && !targets.empty()) {
                const auto t0 = std::chrono::steady_clock::now();
                const unsigned nthreads =
                    std::min<unsigned>(std::max(1u, std::thread::hardware_concurrency()), 12u);
                const std::size_t tile_bytes =
                    std::size_t(kDownTile) * std::size_t(width / 32) * 17ULL;
                std::atomic<std::size_t> next{0};
                std::vector<std::thread> workers;
                workers.reserve(nthreads);
                for (unsigned t = 0; t < nthreads; ++t) {
                    workers.emplace_back([&] {
                        std::vector<std::uint8_t> src_tile(tile_bytes);
                        std::vector<std::uint8_t> dst_tile(tile_bytes);
                        while (true) {
                            const std::size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= targets.size()) { break; }
                            repack_w2_expert_column_tiles(targets[idx].second, latent, width,
                                                          src_tile.data(), dst_tile.data());
                        }
                    });
                }
                for (auto& w : workers) { w.join(); }
                for (auto& [blob, _] : targets) { blob->zero_tail = 0; }
                for (auto& bank : out.banks) { bank.down_tiles = true; }
                mark_layers_tiled();
                const double secs =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr,
                             "[alp-sm70-opt] Mistral 5 w2 repacked in-place to ColumnTiles "
                             "(host, layers=%zu, experts=%zu, bytes/expert=%llu, zero_tail=0, "
                             "threads=%u, %.2f s)\n",
                             out.banks.size(), targets.size(),
                             static_cast<unsigned long long>(expected_bytes), nthreads, secs);
            } else {
                std::fprintf(stderr,
                             "[alp-sm70-opt] Mistral 5 w2 ColumnTiles skipped (not all experts "
                             "resident in writable host RAM; keeping GgufBlocks)\n");
            }
        } else if (tiled_w2_opt_out) {
            std::fprintf(stderr,
                         "[alp-sm70-opt] Mistral 5 w2 ColumnTiles disabled via "
                         "NINFER_MISTRAL5_TILED_W2=0 (keeping GgufBlocks, zero_tail=512)\n");
        }
    } else if (out.routed > 0) {
        if (can_tile_w2) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!out.owners.empty()) {
                for (std::size_t r = 0; r < out.pieces.size(); ++r) {
                    RankBinding bind_rank(device, r);
                    cudaStream_t st = device.rank(r).stream;
                    for (std::size_t b = 0; b < out.pieces[r].size(); ++b) {
                        const int cnt = int(out.owners[b][r].size());
                        if (cnt > 0 && out.pieces[r][b].w2 != nullptr) {
                            kernels::repack_w2_column_tiles(
                                const_cast<void*>(out.pieces[r][b].w2), cnt, latent, width, st);
                        }
                    }
                    CUDA_CHECK(cudaStreamSynchronize(st));
                }
            } else {
                RankBinding bind_rank(device, 0);
                cudaStream_t st = device.rank(0).stream;
                for (auto& l : out.layers) {
                    if (l.bank >= 0 && l.w2 != nullptr) {
                        kernels::repack_w2_column_tiles(const_cast<void*>(l.w2), experts, latent,
                                                        width, st);
                    }
                }
                if (out.mtp && out.mtp->layer.bank >= 0 && out.mtp->layer.w2 != nullptr) {
                    kernels::repack_w2_column_tiles(const_cast<void*>(out.mtp->layer.w2), experts,
                                                    latent, width, st);
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
            }
            mark_layers_tiled();
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                         "[alp-sm70-opt] Mistral 5 w2 repacked in-place to ColumnTiles "
                         "(device, routed_layers=%d, %.2f s)\n",
                         out.routed, secs);
        } else if (tiled_w2_opt_out) {
            std::fprintf(stderr,
                         "[alp-sm70-opt] Mistral 5 w2 ColumnTiles disabled via "
                         "NINFER_MISTRAL5_TILED_W2=0 (device, keeping GgufBlocks)\n");
        }
    }

    bool all_volta = device.size() > 0;
    for (std::size_t r = 0; r < device.size(); ++r) {
        if (ops::device_tier(device.rank(r).device) != ops::DeviceTier::Volta) {
            all_volta = false;
            break;
        }
    }
    const bool qpn_w1_opt_out = env_off("NINFER_MISTRAL5_QPN_W1");
    const bool can_qpn_w1 =
        all_volta && (width % 64 == 0) && (latent % 128 == 0) && !qpn_w1_opt_out;
    const auto mark_layers_qpn = [&] {
        out.w1_qpn = true;
        for (auto& l : out.layers) {
            if (l.bank >= 0) { l.w1_qpn = true; }
        }
        if (out.mtp && out.mtp->layer.bank >= 0) { out.mtp->layer.w1_qpn = true; }
    };
    if (!out.banks.empty()) {
        if (can_qpn_w1) {
            const std::uint64_t expected_w1_bytes =
                std::uint64_t(width) * std::uint64_t(latent / 32) * 17ULL;
            struct W1Target {
                ExpertBlob* blob;
                std::uint8_t* ptr;
                std::size_t bank;
                std::size_t expert;
            };
            std::vector<W1Target> targets;
            targets.reserve(out.banks.size() * std::size_t(experts));
            bool all_in_host_memory = true;
            for (std::size_t b = 0; b < out.banks.size(); ++b) {
                auto& bank = out.banks[b];
                if (bank.gate_up_type != QType::GGUF_MXFP4) {
                    all_in_host_memory = false;
                    break;
                }
                for (std::size_t e = 0; e < bank.delivery.experts.size(); ++e) {
                    auto& exp_blobs = bank.delivery.experts[e];
                    if (exp_blobs.empty()) {
                        all_in_host_memory = false;
                        break;
                    }
                    ExpertBlob& w1_blob = exp_blobs[0];
                    if (w1_blob.bytes != expected_w1_bytes) {
                        all_in_host_memory = false;
                        break;
                    }
                    std::uint8_t* ptr = nullptr;
                    if (w1_blob.pinned != nullptr) {
                        ptr = const_cast<std::uint8_t*>(
                            static_cast<const std::uint8_t*>(w1_blob.pinned));
                    } else if (w1_blob.extents.size() == 1 &&
                               w1_blob.extents[0].memory != nullptr &&
                               w1_blob.extents[0].bytes == expected_w1_bytes) {
                        ptr = const_cast<std::uint8_t*>(
                            reinterpret_cast<const std::uint8_t*>(w1_blob.extents[0].memory));
                    } else {
                        all_in_host_memory = false;
                        break;
                    }
                    targets.push_back({&w1_blob, ptr, b, e});
                }
                if (!all_in_host_memory) { break; }
            }
            if (all_in_host_memory && !targets.empty()) {
                const auto t0 = std::chrono::steady_clock::now();
                out.w1_ep_scales_host.assign(out.banks.size(), std::vector<float>(experts, 1.0F));
                const unsigned nthreads =
                    std::min<unsigned>(std::max(1u, std::thread::hardware_concurrency()), 12u);
                std::atomic<std::size_t> next{0};
                std::vector<std::thread> workers;
                workers.reserve(nthreads);
                for (unsigned t = 0; t < nthreads; ++t) {
                    workers.emplace_back([&] {
                        std::vector<std::uint8_t> scratch(expected_w1_bytes);
                        while (true) {
                            const std::size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= targets.size()) { break; }
                            const W1Target& tgt = targets[idx];
                            out.w1_ep_scales_host[tgt.bank][tgt.expert] =
                                repack_w1_expert_qpn(tgt.ptr, width, latent, scratch.data());
                        }
                    });
                }
                for (auto& w : workers) { w.join(); }
                for (const W1Target& tgt : targets) { tgt.blob->zero_tail = 0; }
                mark_layers_qpn();
                const double secs =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr,
                             "[alp-sm70-opt] Mistral 5 w1 repacked in-place to QPN "
                             "(host, layers=%zu, experts=%zu, bytes/expert=%llu, zero_tail=0, "
                             "threads=%u, %.2f s)\n",
                             out.banks.size(), targets.size(),
                             static_cast<unsigned long long>(expected_w1_bytes), nthreads, secs);
            } else {
                std::fprintf(stderr,
                             "[alp-sm70-opt] Mistral 5 w1 QPN skipped (not all experts "
                             "resident in writable host RAM; keeping GgufBlocks)\n");
            }
        } else if (qpn_w1_opt_out) {
            std::fprintf(stderr,
                         "[alp-sm70-opt] Mistral 5 w1 QPN disabled via "
                         "NINFER_MISTRAL5_QPN_W1=0 (host, keeping GgufBlocks)\n");
        }
    } else if (out.routed > 0) {
        if (can_qpn_w1) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!out.owners.empty()) {
                out.w1_ep_scales_dev.resize(out.pieces.size());
                for (std::size_t r = 0; r < out.pieces.size(); ++r) {
                    RankBinding bind_rank(device, r);
                    cudaStream_t st = device.rank(r).stream;
                    std::size_t total_e = 0;
                    for (std::size_t b = 0; b < out.pieces[r].size(); ++b) {
                        total_e += out.owners[b][r].size();
                    }
                    if (total_e == 0) { continue; }
                    out.w1_ep_scales_dev[r] = DeviceBuffer(total_e * sizeof(float));
                    auto* dst_base          = static_cast<float*>(out.w1_ep_scales_dev[r].p);
                    std::size_t off         = 0;
                    for (std::size_t b = 0; b < out.pieces[r].size(); ++b) {
                        const int cnt = int(out.owners[b][r].size());
                        if (cnt > 0 && out.pieces[r][b].w1 != nullptr) {
                            float* dst_sc = dst_base + off;
                            kernels::repack_w1_qpn(const_cast<void*>(out.pieces[r][b].w1), dst_sc,
                                                   cnt, width, latent, st);
                            out.pieces[r][b].w1_ep_scales = dst_sc;
                            off += std::size_t(cnt);
                        }
                    }
                    CUDA_CHECK(cudaStreamSynchronize(st));
                }
                for (auto& l : out.layers) {
                    if (l.bank >= 0) {
                        l.w1_ep_scales = out.pieces[0][std::size_t(l.bank)].w1_ep_scales;
                    }
                }
                if (out.mtp && out.mtp->layer.bank >= 0) {
                    out.mtp->layer.w1_ep_scales =
                        out.pieces[0][std::size_t(out.mtp->layer.bank)].w1_ep_scales;
                }
            } else {
                RankBinding bind_rank(device, 0);
                cudaStream_t st = device.rank(0).stream;
                out.w1_ep_scales_dev.resize(1);
                out.w1_ep_scales_dev[0] =
                    DeviceBuffer(std::size_t(out.routed) * std::size_t(experts) * sizeof(float));
                auto* dst_base = static_cast<float*>(out.w1_ep_scales_dev[0].p);
                for (auto& l : out.layers) {
                    if (l.bank >= 0 && l.w1 != nullptr) {
                        float* dst_sc = dst_base + std::size_t(l.bank) * std::size_t(experts);
                        kernels::repack_w1_qpn(const_cast<void*>(l.w1), dst_sc, experts, width,
                                               latent, st);
                        l.w1_ep_scales = dst_sc;
                    }
                }
                if (out.mtp && out.mtp->layer.bank >= 0 && out.mtp->layer.w1 != nullptr) {
                    float* dst_sc =
                        dst_base + std::size_t(out.mtp->layer.bank) * std::size_t(experts);
                    kernels::repack_w1_qpn(const_cast<void*>(out.mtp->layer.w1), dst_sc, experts,
                                           width, latent, st);
                    out.mtp->layer.w1_ep_scales = dst_sc;
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
            }
            mark_layers_qpn();
            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                         "[alp-sm70-opt] Mistral 5 w1 repacked in-place to QPN "
                         "(device, routed_layers=%d, %.2f s)\n",
                         out.routed, secs);
        } else if (qpn_w1_opt_out) {
            std::fprintf(stderr,
                         "[alp-sm70-opt] Mistral 5 w1 QPN disabled via "
                         "NINFER_MISTRAL5_QPN_W1=0 (device, keeping GgufBlocks)\n");
        }
    }
    return model;
}

} // namespace

std::unique_ptr<Model> load(const artifact::Reader& reader, const std::filesystem::path& path,
                            ExpertResidency placement, std::optional<std::uint64_t> host_bytes,
                            std::optional<std::uint64_t> locked_bytes, bool mtp, bool draft_head,
                            bool vision, bool stream_vision, bool host_embedding,
                            DeviceContext& device,
                            const StartupObserver* observer, std::span<const double> expert_split,
                            const ExpertRouteCounts& expert_counts) {
    const auto& c = reader.directory().component("text").config;
    const auto as = c.at("dim") == Flash::hidden ? &load_as<Flash> : &load_as<Nano>;
    return as(reader, path, placement, host_bytes, locked_bytes, mtp, draft_head, vision,
              stream_vision, host_embedding, device, observer, expert_split, expert_counts);
}

} // namespace ninfer::models::mistral5
