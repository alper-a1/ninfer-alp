#include "models/mistral5/executor.h"

#include "core/decode_graph.h"
#include "models/weight_read_ahead.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"
#include "core/growable_region.h"
#include "core/image_blocks.h"
#include "core/sealed_kv.h"
#include "core/pinned_memory.h"
#include "core/tensor_parallel.h"
#include "core/tensor_split.h"
#include "core/vmm.h"
#include "models/kv_page_pool.h"
#include "models/mistral5/cpu_experts.h"
#include "models/mistral5/kernels.h"

#include "ninfer/ops/argmax.h"
#include "ninfer/ops/kv_cache_seal.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/common/device_tier.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/softmax_attention/dense/sealed/sealed_attention.h"
#include "ops/sparse_attention/sealed.h"
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer::models::mistral5 {
namespace {

using kernels::B;
using Tokens  = std::span<const std::int32_t>;
using Indices = std::span<const std::uint32_t>;

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Mistral 5 projection failed, ") +
                                 cublasGetStatusString(status));
    }
}

struct Blas {
    cublasHandle_t handle{};

    Blas() { check_blas(cublasCreate(&handle)); }

    ~Blas() { cublasDestroy(handle); }

    Blas(const Blas&)            = delete;
    Blas& operator=(const Blas&) = delete;
};

// A sequence's attention caches, each layer's rows for every position of the context: owned whole,
// or, beside an elastic expert cache, a growable region whose rows are backed only as far as the
// sequence has reached (Core::back), so that the expert cache holds the rest of the device until
// then.
struct Caches {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;
    std::size_t bytes = 0;
    std::uint32_t backed = 0; // positions backed in every layer
};

struct Sequence {
    std::uint32_t position{};
    std::vector<std::int32_t> proposed;
    Caches kv;
    DeviceBuffer recurrence, checkpoint, image;
    // The recurrent state after each token of the last verification but its final one, or before
    // it.
    DeviceBuffer trail; // 1-row fallback checkpoint when round_replays is true
    std::size_t trail_offset = 0;
    bool round_replays       = false;
    // Banned words (Options::holds): the state after the first `held_at` tokens, where a hold
    // began; hold_wanted, the position whose state the round that commit() keeps is to leave there.
    DeviceBuffer held;
    std::optional<std::uint32_t> held_at, hold_wanted;
    // A sealed cache's edge store, Core::edge_slot a layer, the checkpoint's and, with holds, the
    // one where the hold began. Pages [1, sealed) of every target layer are sealed, and pages
    // [1, checkpoint_sealed) of the checkpoint's.
    DeviceBuffer edges, checkpoint_edges, held_edges;
    std::uint32_t sealed = 0, checkpoint_sealed = 0;
    std::vector<qwen3_5::VisionItem> items;
    std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads;
    std::size_t next_image = 0;
    bool encoded           = false;
    std::optional<CudaEventTimer> vision_timer;
    double prior_vision_ms = 0;
    bool timed             = false;
};

// A recurrent layer's state and convolution history in a sequence's recurrence buffer.
template <class G>
constexpr std::size_t stride_of =
    kernels::state_values<G> * sizeof(float) + kernels::history<G> * sizeof(B);

// One geometry's executor (weights.h): Nano's or Flash's widths, fixed at compile time.
template <class G>
struct Core {
    static constexpr int hidden = G::hidden, latent = G::latent, width = G::width, heads = G::heads;
    // A GDP layer's projections, an attention layer's query and output width, its indexer's
    // query rows.
    static constexpr int gdp_q = heads * key, gdp_k = 3 * gdp_q, gdp_v = 3 * heads * value,
                         gdp_beta = 3 * heads, gdp_out = heads * value,
                         attention_width = G::query_heads * 256, index_q = G::index_heads * 128;
    using HalfG = typename HalfGeometry<G>::type;
    static constexpr std::size_t state_stride      = stride_of<G>;
    static constexpr std::size_t half_state_stride = stride_of<HalfG>;
    bool tp_prefill_bf16                           = false;
    int project_max_n                              = kernels::projection_tokens;
    int head_max_n                                 = kernels::projection_tokens;
    const Model& model;
    DeviceContext& device;
    Options options;
    // Routed experts a token: the trained ten, or --experts-per-token's.
    const int routes = options.experts_per_token ? int(options.experts_per_token) : selected;
    cudaStream_t stream;
    bool tensor_cores;
    bool fp16; // wide calls on FP16 tensor cores (Volta, Turing)
    Memory memory;
    Blas blas;
    // Beside an automatic cache of host or disk experts the attention caches grow with their
    // sequences, and the expert cache is elastic (ExpertDeliveryOptions::elastic): it gives memory
    // back when a sequence needs more rows and takes it again when one is reset.
    bool growing = false;
    // Where the sequences' caches cannot all reach max_context, the device bytes they share
    // (Options::share_context); 0 otherwise.
    std::uint64_t shared = 0;
    static constexpr std::size_t kKvHeadroom = std::size_t(256) << 20;
    // What the device keeps free beside the planned memory, as the other own families do: room for
    // the CUDA graphs where this run captures them, else for the kernels CUDA loads at their first
    // launch (lazy module loading), which a prompt or reply reaches after startup.
    static constexpr std::size_t kGraphReserve  = std::size_t(320) << 20;
    static constexpr std::size_t kKernelReserve = std::size_t(256) << 20;
    [[nodiscard]] std::size_t launch_reserve() const {
        return options.cuda_graphs ? kGraphReserve : kKernelReserve;
    }
    std::uint64_t kv_fixed = 0; // the bytes that do not grow
    std::atomic<std::uint64_t> kv_backed{0};
    // The shared KV page pool (Options::kv_page_budget_bytes) behind the sequences' caches, which
    // give their granules back to it before it goes.
    std::unique_ptr<KvPagePool> pages;
    std::vector<Sequence> sequences;
    ImageFloors image_floors;
    DeviceBuffer products32; // linear_fp32()'s, on a card without tensor cores for BF16
    // The BF16 words of a coded matrix for a wide call's products: the whole matrix, or a band of
    // the head's rows; FP16 ones on a card whose wide calls take linear_fp16() (`fp16`). In a span
    // of several chunks the coded matrices of the layer that runs stay there after its first chunk
    // (`decoded`, their offsets), so each is decoded and converted once a span.
    DeviceBuffer words;
    std::vector<std::pair<Weight, std::int64_t>> decoded;
    std::int64_t decoded_end = 0;
    bool keeps_decoded       = false;
    // --fast-prefill: a prompt's wide products of the text layers' matrices with BF16 outputs (not
    // the router's FP32 ones) in integer arithmetic on the MMQ kernels, the weights rounded to
    // ggml Q8_0 rows (`rounded`, each matrix once a layer) and the inputs to Q8_1. The products of
    // a band of q8_band rows pass through an FP32 plane.
    DeviceBuffer q8_weights, q8_input, q8_plane, q8_fixup;
    std::vector<std::pair<Weight, std::int64_t>> rounded;
    std::int64_t rounded_end = 0;
    int q8_band              = 0;
    bool integer_layers      = false;
    // --fast-prefill: a prompt's grouped expert calls in E4M3 where the card has its tensor cores,
    // in int8 on the other cards of the Ampere tier.
    bool fast_experts = false;
    static constexpr std::size_t kPlaneBytes = std::size_t(64) << 20;
    static constexpr std::int64_t rounded_bytes(std::int64_t values) {
        return (values / 32 * 34 + 255) / 256 * 256;
    }
    // A wide call multiplies the head a band of rows at a time, either form, so that a 12-bit head
    // gives the products of the BF16 one.
    static constexpr int kHeadRows = 8192;
    DeviceBuffer handle_workspace, scratch, logits, tokens, position, streams, indices, scores, top;
    DeviceBuffer router, weights, branch, routing;
    int index_rows = 0;
    std::unique_ptr<CpuExperts> cpu_experts; // outlives `delivery`, whose service calls it
    std::unique_ptr<ExpertDelivery> delivery;
    DeviceBuffer w1_ep_scales_dev;
    std::vector<const float*> w1_ep_scales_ptr;
    // Expert parallelism: device r serves experts [ranges[r].first, ranges[r].second) of every MoE
    // layer, from a delivery and cache of its own or, with the experts on the devices, from its
    // piece of the banks (Model::pieces). Rank 0 routes a call, sends its latent inputs and routes
    // to the others (route()), which reply with the product rows of their pairs, and takes those
    // rows beside its own before combine(): every pair's row is the one a single device computes.
    // A hot placement (Model::owners) first numbers the routes in its order (`place`).
    struct PeerSeq {
        DeviceBuffer recurrence, checkpoint, trail, held;
    };
    struct Peer {
        cudaStream_t stream            = nullptr;
        cudaStream_t dense_stream      = nullptr;
        cudaStream_t p2p_dma_up_stream = nullptr;
        cudaStream_t moe_stream        = nullptr;
        cudaEvent_t dense_sync_ev      = nullptr;
        cudaEvent_t moe_sync_ev        = nullptr;
        cudaEvent_t moe_start_ev       = nullptr;
        cudaEvent_t p2p_y1_ready_ev    = nullptr;
        cudaEvent_t p2p_y1_dma_ev      = nullptr;
        cudaEvent_t p2p_z1_ready_ev    = nullptr;
        cudaEvent_t p2p_z1_dma_ev      = nullptr;
        std::unique_ptr<ExpertDelivery> delivery;
        DeviceBuffer w1_ep_scales_dev;
        std::vector<const float*> w1_ep_scales_ptr;
        DeviceBuffer local, intermediate, moe_products, workspace; // its pairs' IDs, up products, raw products, grouping
        DeviceBuffer dense_tmp, dense_words, dense_products32, branch;
        DeviceBuffer p2p_in, p2p_out, p2p_flag, p2p_done;
        DeviceBuffer ring_in, ring_tag;
        DeviceBuffer sym_streams, sym_x, sym_y, sym_routed, sym_tokens, sym_conn_buf, moe_z_out;
        DeviceBuffer shared_trail;
        std::vector<std::pair<Connection, Connection>> sym_conns;
        Weight sym_readout{}, sym_norm{};
        std::vector<PeerSeq> seqs;
        std::unique_ptr<Blas> dense_blas;
        std::unique_ptr<WorkspaceArena> head_space;
    };
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges;
    std::vector<std::vector<std::vector<std::uint32_t>>> host_owners;
    std::vector<Peer> peers; // by rank; rank 0's is unused
    std::unique_ptr<ExpertParallelExchange> exchange;
    std::unique_ptr<ExpertParallelExchange> dense_exchange;
    DeviceBuffer head_left; // rank 0 left-half scratch for TP=2 lm_head when kept > 1
    DeviceBuffer dense_partial_f32; // rank 0 FP32 partial sum for Megatron down
    DeviceBuffer p2p_r0_recv, p2p_r0_flag, p2p_r0_done;
    DeviceBuffer r0_ring_in, r0_ring_tag;
    bool dense_p2p            = false;
    bool sym_ring                 = false;
    cudaStream_t sym_moe_stream   = nullptr;
    cudaEvent_t sym_moe_fork_ev   = nullptr;
    cudaEvent_t sym_moe_join_ev   = nullptr;
    std::array<cudaStream_t, 4> attn_streams{};
    cudaEvent_t attn_fork_ev = nullptr;
    std::array<cudaEvent_t, 4> attn_join_ev{};
    cudaEvent_t rank0_sync_ev = nullptr;
    cudaStream_t p2p_dma_down_stream = nullptr; // copy-engine prefill DMA Rank 0 -> Rank 1
    cudaEvent_t p2p_dma_ev0          = nullptr; // eager prefill DMA Rank 0 -> Rank 1
    cudaEvent_t p2p_dma_ev1          = nullptr; // eager prefill DMA Rank 1 -> Rank 0
    cudaEvent_t p2p_x_ready_ev       = nullptr; // Rank 0 compute -> DMA down
    cudaEvent_t p2p_x_dma_ev         = nullptr; // DMA down x -> Rank 1 FFN
    cudaEvent_t p2p_rest_dma_ev      = nullptr; // DMA down down+ids+wt -> Rank 1 MoE
    DeviceBuffer pack, local; // rank 0's input of a call and its pairs' IDs
    DeviceBuffer place;       // a hot placement's position of every expert of every MoE layer
    std::size_t slot = 0;     // the exchange's, of the call that runs
    // The first sequence's decode step (index 0) and verifications of two to kGraphTokens tokens,
    // and each of its draft steps.
    static constexpr std::uint32_t kGraphTokens = 16;
    static constexpr std::size_t kMaxTogetherGraphs = 256;
    std::vector<DecodeGraphExecutable> graphs, draft_graphs;
    std::unordered_map<std::uint64_t, DecodeGraphExecutable> together_graphs, draft_batch_graphs;
    std::unordered_map<std::uint32_t, DecodeGraphExecutable> single_slot_graphs, draft_slot_graphs;
    std::uint64_t tg_hits        = 0;
    std::uint64_t tg_captures    = 0;
    std::uint64_t tg_cap_rejects = 0;
    std::uint64_t tg_row_splits  = 0;
    std::uint64_t tg_non_graph   = 0;
    bool graphs_resident = false;
    // Reads a narrow call's weights into the L2 cache beside the kernels before those that take
    // them. Null where the device's cache is too small (ops::weight_read_ahead_budget).
    std::unique_ptr<models::WeightReadAhead> ahead;
    bool reads_ahead = false; // the call that runs
    bool prompting   = false; // the call that runs is a prompt's (forward(), forward_pieces())

    // The side stream of fork_experts().
    struct Side {
        cudaStream_t stream = nullptr;

        ~Side() {
            if (stream) { (void)cudaStreamDestroy(stream); }
        }
    } side;

    struct Mark {
        cudaEvent_t event = nullptr;

        Mark() { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }

        ~Mark() { (void)cudaEventDestroy(event); }
    } forked, joined;

    ExpertDelivery::Call call; // of the MoE layer that runs
    DeviceBuffer draft_ids, draft_probs, draft_state, image_input;
    std::unique_ptr<PinnedHostBuffer> drafted; // the drafts and then their log-probabilities
    DeviceBuffer pixels;
    // A streamed tower's window (Model::Vision::streamed): block i's matrices go to slot i % 2 on
    // `copy` while block i - 1 computes from the other.
    struct Window {
        DeviceBuffer slot[2];
        std::size_t bytes = 0;
        cudaStream_t copy = nullptr;
        Mark copied[2], used[2];

        ~Window() {
            if (copy) { (void)cudaStreamDestroy(copy); }
        }
    };
    std::unique_ptr<Window> window;
    std::unique_ptr<WorkspaceArena> head_space;
    // A prompt step (prompt_step()): one chunk, or a span of up to kSpanChunks of them that run
    // layer by layer: with host or disk experts, so that a layer's missing experts cross the bus
    // once for the span, and with device experts beside 12-bit matrices, decoded once for it
    // (coded_span()). Every chunk computes the bits it would alone.
    static constexpr std::uint32_t kSpanChunks = 8;
    std::uint32_t span_tokens                  = 0;
    // Beside an elastic expert cache the workspace and residual rows of kept_tokens stay reserved,
    // enough for decoding and verification; a prompt call of more tokens borrows its residual rows
    // and, past kept_tokens, the workspace of its chunk from the cache (borrow(), give_back()), so
    // that the cache keeps that memory while the sequences decode. A fixed cache leaves all of them
    // in the workspace. `span_rows` and `prompt_scratch`: the borrowed memory of the call that runs.
    static constexpr std::uint32_t kKeptTokens = 2048;
    std::uint32_t kept_tokens                  = 0;
    bool borrows                               = false;
    float* span_rows                           = nullptr;
    B* prompt_scratch                          = nullptr;
    std::size_t prompt_scratch_bytes           = 0;
    // A verification keeps the state after each of its tokens, so that a round that rejects drafts
    // takes the one after its last kept token. With many sequences it keeps only the state before
    // the call (`replays`), and the kept tokens run again.
    DeviceBuffer shared_trail;
    std::size_t shared_trail_rows = 0;
    std::size_t trail_rows        = 0;
    bool replays                  = false;
    // A sealed cache (KvForm::Index, docs/maintainer/sealed-kv.md): a target layer's cache holds the
    // rows of its index keys, then the pages of its keys, then those of its values, context_rows
    // positions each; a sequence's edge store holds each layer's first page and its last three. A
    // call of more than kSealedKVStoreColumns tokens seals the pages it completes; the pages a
    // narrower one completes are sealed before a later call reads past them (back()).
    bool sealed_kv = false;
    std::uint32_t context_rows = 0;  // a plane's positions: max_context, to whole pages if sealed
    std::size_t key_row = 0, value_row = 0, edge_slot = 0; // a position's, a layer's edge store
    DeviceBuffer page_table, masks, counts, list_positions, key_window, value_window;
    DeviceBuffer branch_edges; // a sequence's edge store before its branches
    std::unique_ptr<WorkspaceArena> sealed_space;

    // One sequence's rows of a call: all of them, or beside other sequences' a few from `first` on.
    struct Part {
        Sequence* sequence;
        int first, n;
        kernels::Trail trail;
    };

    using Parts = std::span<const Part>;

    std::size_t active_stride() const { return model.delta_tp ? half_state_stride : state_stride; }

    std::size_t rank0_recurrent_bytes() const {
        return active_stride() * model.recurrent + (model.mtp ? hidden * sizeof(B) : 0);
    }

    std::size_t peer_recurrent_bytes() const {
        return model.delta_tp ? half_state_stride * model.recurrent : 0;
    }

    std::size_t recurrent_bytes() const { return rank0_recurrent_bytes() + peer_recurrent_bytes(); }

    // The target layers keep their caches in the rows of --kv-dtype (kv_rows.h); the MTP layer,
    // whose keys and values are not rounded, in BF16 rows after them.
    KvForm form(int state) const {
        return model.mtp && state == model.mtp->layer.state ? KvForm::Bf16 : options.kv_form;
    }
    std::size_t row_bytes(int state) const {
        return row_layout(form(state)).bytes +
               (form(state) == KvForm::Index ? key_row + value_row : 0);
    }
    // Calls fn(offset, bytes) for each plane of layer `state`'s cache: its offset in the layer's
    // and the bytes a position takes, of the rows and of a sealed layer's pages of keys and values.
    template <class Fn>
    void each_plane(int state, Fn&& fn) const {
        if (form(state) != KvForm::Index) {
            fn(std::size_t(0), row_bytes(state));
            return;
        }
        constexpr std::size_t index = row_layout(KvForm::Index).bytes;
        fn(std::size_t(0), index);
        fn(index * context_rows, key_row);
        fn((index + key_row) * context_rows, value_row);
    }
    // The bytes of a sequence's edge stores of the sealed layers.
    std::size_t edge_bytes() const {
        std::size_t bytes = 0;
        for (int i = 0; i < model.attention; ++i) {
            if (form(i) == KvForm::Index) { bytes += edge_slot; }
        }
        return bytes;
    }
    // The bytes of a position in the caches of the layers before `state`, of all of them by default.
    std::size_t position_bytes(int state = -1) const {
        std::size_t bytes = 0;
        for (int i = 0; i < (state < 0 ? model.attention : state); ++i) { bytes += row_bytes(i); }
        return bytes;
    }
    // The whole blocks of positions an image at `position` starts with.
    std::uint32_t image_blocks(std::uint32_t position) const {
        return options.image_blocks ? whole_image_blocks(position) : 0;
    }

    void* layer_cache(const Sequence& s, int state) const {
        return static_cast<std::byte*>(s.kv.p) + position_bytes(state) * context_rows;
    }

    // A sealed layer's pages and edge store of `s` for a call of n tokens.
    PagedKVLayerView sealed_view(const Sequence& s, int state, int n) const {
        auto* base             = static_cast<std::uint8_t*>(layer_cache(s, state));
        constexpr auto index   = std::size_t(row_layout(KvForm::Index).bytes);
        const int pages        = int(context_rows / kPagedKVPageSize);
        PagedKVLayerView view;
        view.k_pages      = Tensor(base + index * context_rows, DType::U8,
                                   {int(key_row), kPagedKVPageSize, 1, pages});
        view.v_pages      = Tensor(base + (index + key_row) * context_rows, DType::U8,
                                   {int(value_row), kPagedKVPageSize, 1, pages});
        view.block_table  = Tensor(page_table.p, DType::I32, {pages});
        view.head_dim     = 256;
        view.num_kv_heads = 1;
        view.storage      = options.sealed_kv;
        auto* edges       = static_cast<std::uint8_t*>(s.edges.p) + edge_slot * state;
        view.edges.keys       = edges;
        view.edges.values     = edges + edge_slot / 2;
        view.edges.slot_bytes = std::int64_t(edge_slot);
        if (n > kSealedKVStoreColumns) {
            view.edges.key_window   = static_cast<std::uint8_t*>(key_window.p);
            view.edges.value_window = static_cast<std::uint8_t*>(value_window.p);
        }
        return view;
    }

    // Seals pages [max(1, from), end / 64) of every sealed layer of `s` from `edges`, its edge
    // store or its checkpoint's.
    void seal(const Sequence& s, std::uint32_t from, std::uint32_t end, const DeviceBuffer& edges) {
        const std::uint32_t first = std::max(1U, from), last = end / kPagedKVPageSize;
        if (!sealed_kv || first >= last) { return; }
        constexpr auto index    = std::size_t(row_layout(KvForm::Index).bytes);
        const auto page_bytes   = std::size_t(sealed_kv_edge_page_bytes(256));
        std::vector<ops::SealedKVPage> pages;
        for (int i = 0; i < model.attention; ++i) {
            if (form(i) != KvForm::Index) { continue; }
            auto* base       = static_cast<std::uint8_t*>(layer_cache(s, i));
            const auto* edge = static_cast<const std::uint8_t*>(edges.p) + edge_slot * i;
            for (std::uint32_t page = first; page < last; ++page) {
                const std::size_t at = page_bytes * std::size_t(sealed_kv_edge_index(int(page)));
                const std::size_t row = std::size_t(page) * kPagedKVPageSize;
                pages.push_back({.key_edges   = edge + at,
                                 .value_edges = edge + edge_slot / 2 + at,
                                 .key_page    = base + index * context_rows + row * key_row,
                                 .value_page  = base + (index + key_row) * context_rows +
                                               row * value_row});
            }
        }
        ops::kv_cache_seal(pages, options.sealed_kv, 256, 1, stream,
                           ops::SealedKVReader::SelectedBlocks);
    }

    // Before a call of `s`: the pages its kept positions complete.
    void seal(Sequence& s) {
        seal(s, s.sealed, s.position, s.edges);
        s.sealed = std::max(s.sealed, s.position / kPagedKVPageSize);
    }

    // After a call of n positions of `s` from `first`: the pages its chunks of more than
    // kSealedKVStoreColumns tokens sealed, each the pages it completed.
    void sealed_by(Sequence& s, std::uint32_t first, std::uint32_t n) {
        if (!sealed_kv || !n) { return; }
        const std::uint32_t chunk = std::min(n, options.prefill_chunk);
        const std::uint32_t last  = (n - 1) / chunk * chunk;
        if (n - last > std::uint32_t(kSealedKVStoreColumns)) {
            s.sealed = (first + n) / kPagedKVPageSize;
        } else if (last) {
            s.sealed = std::max(s.sealed, (first + last) / kPagedKVPageSize);
        }
    }

    B* last_hidden(Sequence& s) const {
        return reinterpret_cast<B*>(static_cast<std::byte*>(s.recurrence.p) +
                                    model.recurrent * active_stride());
    }

    Core(const Model& m, DeviceContext& context, Options opt)
        : model(m), device(context), options(std::move(opt)), stream(context.entry().stream),
          tensor_cores(device.entry().compute_capability() >= 80),
          fp16(!tensor_cores && kernels::fp16_products()),
          growing(!m.banks.empty() && !options.expert_cache_bytes && !options.kv_page_budget_bytes &&
                  vmm::granularity(context.rank(0).device) != 0),
          sequences(options.sequences) {
        const char* pbf = std::getenv("NINFER_MISTRAL5_TP_PREFILL_BF16");
        tp_prefill_bf16 = pbf && pbf[0] == '1' && pbf[1] == 0;
        if (const char* pm = std::getenv("NINFER_MISTRAL5_PROJECT_MAX_N")) {
            const int v = std::atoi(pm);
            if (v >= 1 && v <= kernels::projection_tokens) { project_max_n = v; }
        }
        if (const char* hm = std::getenv("NINFER_MISTRAL5_HEAD_MAX_N")) {
            const int v = std::atoi(hm);
            if (v >= 1 && v <= kernels::projection_tokens) { head_max_n = v; }
        }
        sealed_kv       = options.kv_form == KvForm::Index;
        context_rows = options.max_context;
        if (sealed_kv) {
            if (std::max(options.lookup_tokens, options.mtp_tokens) >= kSealedKVStoreColumns ||
                options.prefill_chunk <= kSealedKVStoreColumns) {
                throw std::invalid_argument("Mistral 5: a sealed cache takes verifications of up "
                                            "to 64 tokens and prompt chunks of more");
            }
            const auto bits = [&](bool values) {
                switch (options.sealed_kv) {
                case KvCacheStorage::SealedK4V4: return 4;
                case KvCacheStorage::SealedK4V2: return values ? 2 : 4;
                case KvCacheStorage::SealedK2V2: return 2;
                default: throw std::invalid_argument("Mistral 5: not a sealed KV format");
                }
            };
            context_rows = (options.max_context + kPagedKVPageSize - 1) / kPagedKVPageSize *
                           kPagedKVPageSize;
            key_row   = std::size_t(sealed_kv_row_bytes(bits(false), 256));
            value_row = std::size_t(sealed_kv_row_bytes(bits(true), 256));
            edge_slot = 2 * std::size_t(sealed_kv_edge_role_bytes(256, 1));
            ops::sealed::load_selected(256, options.sealed_kv);
            ops::sealed::load_sparse(options.sealed_kv);
        }
        if (const std::size_t drafts = std::max(options.lookup_tokens, options.mtp_tokens)) {
            constexpr std::size_t kSharedBudget = std::size_t(800) << 20;
            const std::size_t per_gpu = std::max(rank0_recurrent_bytes(), peer_recurrent_bytes());
            const std::size_t fit     = per_gpu ? (kSharedBudget / per_gpu) : drafts;
            shared_trail_rows         = std::min<std::size_t>({drafts, fit, std::size_t(15)});
            if (shared_trail_rows) {
                shared_trail = DeviceBuffer(shared_trail_rows * rank0_recurrent_bytes());
            }
            trail_rows = 1; // 1-row fallback replay checkpoint per sequence
            replays    = shared_trail_rows < drafts;
        }
        image_floors.assign(options.sequences);
        if (options.kv_page_budget_bytes) {
            pages = std::make_unique<KvPagePool>(options.kv_page_budget_bytes,
                                                 device.rank(0).device, options.sequences, 256);
        }
        for (auto& s : sequences) {
            s.recurrence = DeviceBuffer(rank0_recurrent_bytes());
            s.kv.bytes   = position_bytes() * context_rows;
            if (pages) {
                // The pool's granules, as far as the sequence's grant reaches in every layer.
                s.kv.region     = GrowableRegion(s.kv.bytes, pages->region_options());
                s.kv.p          = s.kv.region.data();
                const auto slot = std::uint32_t(&s - sequences.data());
                for (int i = 0; i < model.attention; ++i) {
                    each_plane(i, [&](std::size_t plane, std::size_t row) {
                        pages->add(slot, s.kv.region, position_bytes(i) * context_rows + plane, 1,
                                   0, row, context_rows);
                    });
                }
            } else if (growing) {
                s.kv.region = GrowableRegion(s.kv.bytes, {.device = device.rank(0).device});
                s.kv.p      = s.kv.region.data();
            } else {
                s.kv.owned = DeviceBuffer(s.kv.bytes);
                s.kv.p     = s.kv.owned.p;
            }
            s.checkpoint = DeviceBuffer(s.recurrence.bytes);
            if (trail_rows) { s.trail = DeviceBuffer(trail_rows * s.recurrence.bytes); }
            if (options.holds) { s.held = DeviceBuffer(s.recurrence.bytes); }
            if (sealed_kv) {
                for (DeviceBuffer* edges : {&s.edges, &s.checkpoint_edges, &s.held_edges}) {
                    if (edges == &s.held_edges && !options.holds) { continue; }
                    *edges = DeviceBuffer(edge_slot * model.attention);
                    CUDA_CHECK(cudaMemsetAsync(edges->p, 0, edges->bytes, stream));
                }
            }
            const std::size_t fixed = s.recurrence.bytes + s.checkpoint.bytes + s.trail.bytes +
                                      s.held.bytes + s.edges.bytes + s.checkpoint_edges.bytes +
                                      s.held_edges.bytes;
            memory.kv_bytes += fixed + (pages ? 0 : s.kv.bytes);
            kv_fixed += fixed + (growing || pages ? 0 : s.kv.bytes);
        }
        if (pages) {
            pages->require_sequence("Mistral 5");
            const std::uint64_t pool = std::uint64_t(pages->pages()) * pages->page_bytes();
            memory.kv_bytes += pool;
            kv_fixed += pool;
            memory.kv_pages          = pages->pages();
            memory.kv_page_bytes     = pages->page_bytes();
            memory.kv_page_positions = pages->positions(0);
        }
        memory.kv_grows = growing;
        kv_backed       = kv_fixed;
        const std::size_t n    = options.prefill_chunk;
        auto reserve           = [&](DeviceBuffer& block, std::size_t bytes) {
            block = DeviceBuffer(bytes);
            memory.workspace_bytes += bytes;
        };
        reserve(handle_workspace, 8U << 20);
        check_blas(cublasSetStream(blas.handle, stream));
        check_blas(cublasSetWorkspace(blas.handle, handle_workspace.p, handle_workspace.bytes));
        if (!tensor_cores) { reserve(products32, kernels::product_space * sizeof(float)); }
        if (options.fast_prefill && integer_dense()) {
            std::int64_t most = 0;
            for (const Layer& l : model.layers) {
                std::int64_t sum = 0;
                for (const Matrix* w : {&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta, &l.gate,
                                        &l.idx_q, &l.idx_k, &l.idx_w, &l.up, &l.down, &l.compress,
                                        &l.expand}) {
                    sum += *w ? rounded_bytes(w->values) : 0;
                }
                most = std::max(most, sum);
            }
            constexpr int widest =
                std::max({hidden, gdp_out, attention_width, G::mlp, width, latent});
            q8_band = std::max(128, int(kPlaneBytes / (n * sizeof(float))) / 128 * 128);
            reserve(q8_weights, std::size_t(most));
            reserve(q8_input, ops::gguf::matrix_activation_bytes(widest, int(n)));
            reserve(q8_plane, std::size_t(q8_band) * n * sizeof(float));
            reserve(q8_fixup, ops::gguf::matrix_fixup_capacity_bytes());
        }
        reserve(branch, rank0_recurrent_bytes());
        reserve(logits, std::size_t(Executor::kMaxLogitRows) * vocab * sizeof(B));
        const std::size_t pos_slots = std::max(
            {std::size_t(kSpanChunks), std::size_t(kernels::projection_tokens),
             std::size_t(std::max(1U, options.mtp_tokens)) * kernels::projection_tokens});
        reserve(position, pos_slots * sizeof(int));
        reserve(router, n * experts * sizeof(float));
        reserve(indices, (std::size_t(n) * routes * sizeof(int) + 15) / 16 * 16);
        reserve(weights, (std::size_t(n) * routes * sizeof(float) + 15) / 16 * 16);
        if (options.max_context > index_top) {
            index_rows = kernels::index_rows(options.max_context, n);
            reserve(scores, index_rows * std::size_t(kernels::index_stride(options.max_context)) *
                                sizeof(unsigned));
            reserve(top, n * index_top * sizeof(int));
        }
        if (sealed_kv) {
            if (!top.p) { reserve(top, n * index_top * sizeof(int)); }
            reserve(masks, n * index_top);
            reserve(counts, n * sizeof(int));
            reserve(list_positions, n * sizeof(int));
            const auto window = std::size_t(sealed_kv_window_bytes(256, 1, int(n)));
            reserve(key_window, window);
            reserve(value_window, window);
            std::vector<std::int32_t> identity(context_rows / kPagedKVPageSize);
            std::iota(identity.begin(), identity.end(), 0);
            reserve(page_table, identity.size() * sizeof(std::int32_t));
            page_table.copy_from_host(identity.data(), page_table.bytes);
            reserve(branch_edges, edge_slot * model.attention);
            const std::size_t space = std::max<std::size_t>(
                256, ops::sealed::sparse_attention_workspace_bytes(G::query_heads, int(n)));
            sealed_space = std::make_unique<WorkspaceArena>(space);
            memory.workspace_bytes += space;
        }
        kept_tokens = growing ? std::min<std::uint32_t>(std::uint32_t(n), kKeptTokens)
                              : std::uint32_t(n);
        reserve(scratch, scratch_bytes(kept_tokens));
        reserve(routing, kernels::expert_workspace_bytes<G>(int(n), routes));
        if (m.vision) {
            const std::size_t cells = options.image_cells;
            // Patches, residual and projected activations share storage over disjoint lifetimes.
            // Beside an elastic expert cache, allocate pixels + streamed window slots on-demand
            // inside encode_tower() so text requests keep ~586 MiB free for res=3 KV headroom.
            if (!growing) {
                reserve(pixels, 4 * cells * 8 * 2048 * sizeof(B));
                memory.vision_encode_bytes = pixels.bytes;
            }
            if (m.mtp) { reserve(image_input, n * hidden * sizeof(B)); }
            for (auto& seq : sequences) {
                reserve(seq.image, cells * hidden * sizeof(B));
                seq.vision_timer.emplace(device, stream);
            }
            if (m.vision->streamed) {
                window = std::make_unique<Window>();
                for (const Matrix* w : block_matrices(m.vision->blocks[0])) {
                    window->bytes += slot_bytes(*w);
                }
                memory.vision_pinned_bytes = window->bytes * std::size(m.vision->blocks);
                if (!growing) {
                    for (auto& slot : window->slot) { reserve(slot, window->bytes); }
                }
                memory.vision_window_bytes = 2 * window->bytes;
                CUDA_CHECK(cudaStreamCreateWithFlags(&window->copy, cudaStreamNonBlocking));
            }
        }
        if (m.mtp) {
            constexpr std::size_t kMaxDraftB = kernels::projection_tokens;
            draft_ids   = DeviceBuffer((1 + options.mtp_tokens) * kMaxDraftB * sizeof(int));
            draft_probs = DeviceBuffer(options.mtp_tokens * kMaxDraftB * sizeof(float));
            draft_state = DeviceBuffer(kMaxDraftB * hidden * sizeof(B));
            auto bytes  = ops::argmax_logprobs_workspace_bytes(vocab, int(kMaxDraftB));
            if (const auto& head = m.mtp->head) {
                const int head_rows = m.mtp->head_peer ? vocab / 2 : vocab;
                bytes = std::max(
                    bytes, ops::linear_workspace_capacity_bytes(head->qtype, head_rows, hidden,
                                                                ops::LinearPolicy::AllowA8,
                                                                1, int(kMaxDraftB)));
            }
            head_space = std::make_unique<WorkspaceArena>(bytes);
            drafted    = std::make_unique<PinnedHostBuffer>(options.mtp_tokens * kMaxDraftB * 2 *
                                                            sizeof(float));
            memory.drafter_bytes = draft_ids.bytes + draft_probs.bytes + draft_state.bytes + bytes;
        }
        if (tensor_cores) { ahead = std::make_unique<models::WeightReadAhead>(); }
        if (ahead && !ahead->active()) { ahead.reset(); }
        if (m.banks.empty() && n >= 64) { // fork_experts() needs room in `scratch`
            CUDA_CHECK(cudaStreamCreateWithFlags(&side.stream, cudaStreamNonBlocking));
        }
        if (options.expert_parallel) { plan_ranges(); }
        span_tokens = plan_span();
        borrows     = growing && (span_tokens > n || kept_tokens < n);
        if (m.coded) {
            const std::int64_t band = m.head.coded ? std::int64_t(kHeadRows) * hidden : 0;
            const std::int64_t span = span_tokens > n ? layer_values() : 0;
            reserve(words, std::max({m.coded_values, band, span}) * sizeof(B));
        }
        reserve(tokens, span_tokens * sizeof(int));
        reserve(streams, std::size_t(borrows ? kept_tokens : span_tokens) * span_row);
        if (!ranges.empty()) {
            reserve(pack, fused_down_bytes(int(n)));
            reserve(local, n * routes * sizeof(int));
            exchange = std::make_unique<ExpertParallelExchange>(device, input_bytes(int(n)),
                                                                n * routes * latent * sizeof(B));
            peers.resize(device.size());
            std::size_t dense_in_sz = 0, dense_part_sz = 0;
            if (m.dense_tp && peers.size() == 2) {
                dense_in_sz =
                    std::max({fused_down_bytes(int(n)),
                              std::size_t(kernels::projection_tokens) * hidden * sizeof(B)});
                dense_part_sz =
                    std::max({std::size_t(n) * (hidden + latent) * sizeof(float),
                              std::size_t(kernels::projection_tokens) * (vocab / 2) * sizeof(B),
                              std::size_t(n) * routes * latent * sizeof(B)});
                int can01 = 0, can10 = 0;
                const int d0 = device.rank(0).device, d1 = device.rank(1).device;
                if (d0 != d1) {
                    (void)cudaDeviceCanAccessPeer(&can01, d0, d1);
                    (void)cudaDeviceCanAccessPeer(&can10, d1, d0);
                }
                const char* force_staged = std::getenv("NINFER_MISTRAL5_DENSE_STAGED");
                dense_p2p = (can01 && can10) && !(force_staged && force_staged[0] == '1');
                if (dense_p2p) {
                    reserve(p2p_r0_recv, dense_part_sz);
                    reserve(p2p_r0_flag, 256);
                    reserve(p2p_r0_done, 256);
                    CUDA_CHECK(cudaMemsetAsync(p2p_r0_flag.p, 0, 256, stream));
                    CUDA_CHECK(cudaMemsetAsync(p2p_r0_done.p, 0, 256, stream));
                    const char* no_sym = std::getenv("NINFER_MISTRAL5_NO_SYM_RING");
                    sym_ring = m.delta_tp && !(no_sym && no_sym[0] == '1');
                    if (sym_ring) {
                        const std::size_t ring_bytes = 4 * kernels::kRingStride * sizeof(std::uint64_t);
                        reserve(r0_ring_in, ring_bytes);
                        reserve(r0_ring_tag, 256);
                        CUDA_CHECK(cudaMemsetAsync(r0_ring_in.p, 0, ring_bytes, stream));
                        CUDA_CHECK(cudaMemsetAsync(r0_ring_tag.p, 0, 256, stream));
                        CUDA_CHECK(cudaStreamCreateWithFlags(&sym_moe_stream, cudaStreamNonBlocking));
                        CUDA_CHECK(cudaEventCreateWithFlags(&sym_moe_fork_ev, cudaEventDisableTiming));
                        CUDA_CHECK(cudaEventCreateWithFlags(&sym_moe_join_ev, cudaEventDisableTiming));
                    }
                } else {
                    dense_exchange =
                        std::make_unique<ExpertParallelExchange>(device, dense_in_sz, dense_part_sz);
                }
                reserve(head_left, std::size_t(kernels::projection_tokens) * (vocab / 2) * sizeof(B));
                reserve(dense_partial_f32, std::size_t(n) * hidden * sizeof(float));
                if (dense_p2p || m.delta_tp) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&rank0_sync_ev, cudaEventDisableTiming));
                        for (int ai = 0; ai < 4; ++ai) {
                            CUDA_CHECK(cudaStreamCreateWithFlags(&attn_streams[ai], cudaStreamNonBlocking));
                            CUDA_CHECK(cudaEventCreateWithFlags(&attn_join_ev[ai], cudaEventDisableTiming));
                        }
                        CUDA_CHECK(cudaEventCreateWithFlags(&attn_fork_ev, cudaEventDisableTiming));
                }
                if (dense_p2p) {
                    CUDA_CHECK(cudaStreamCreateWithFlags(&p2p_dma_down_stream, cudaStreamNonBlocking));
                    CUDA_CHECK(cudaEventCreateWithFlags(&p2p_dma_ev0, cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventCreateWithFlags(&p2p_x_ready_ev, cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventCreateWithFlags(&p2p_x_dma_ev, cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventCreateWithFlags(&p2p_rest_dma_ev, cudaEventDisableTiming));
                }
            }
            for (std::size_t r = 1; r < peers.size(); ++r) {
                RankBinding bind(device, r);
                Peer& peer = peers[r];
                CUDA_CHECK(cudaStreamCreateWithFlags(&peer.stream, cudaStreamNonBlocking));
                peer.local        = DeviceBuffer(n * routes * sizeof(int));
                peer.intermediate = DeviceBuffer(n * routes * width * sizeof(B));
                if (dense_p2p && r == 1) {
                    peer.moe_products = DeviceBuffer(std::size_t(n) * routes * latent * sizeof(B));
                }
                peer.workspace    = DeviceBuffer(kernels::expert_workspace_bytes<G>(int(n), routes));
                if ((dense_p2p || dense_exchange) && r == 1) {
                    if (dense_p2p) {
                        peer.p2p_in   = DeviceBuffer(dense_in_sz);
                        peer.p2p_out  = DeviceBuffer(dense_part_sz);
                        peer.p2p_flag = DeviceBuffer(256);
                        peer.p2p_done = DeviceBuffer(256);
                        CUDA_CHECK(cudaMemsetAsync(peer.p2p_flag.p, 0, 256, peer.stream));
                        CUDA_CHECK(cudaMemsetAsync(peer.p2p_done.p, 0, 256, peer.stream));
                        CUDA_CHECK(cudaStreamCreateWithFlags(&peer.p2p_dma_up_stream, cudaStreamNonBlocking));
                        CUDA_CHECK(cudaEventCreateWithFlags(&p2p_dma_ev1, cudaEventDisableTiming));
                        CUDA_CHECK(cudaEventCreateWithFlags(&peer.p2p_y1_ready_ev, cudaEventDisableTiming));
                        CUDA_CHECK(cudaEventCreateWithFlags(&peer.p2p_y1_dma_ev, cudaEventDisableTiming));
                        CUDA_CHECK(cudaEventCreateWithFlags(&peer.p2p_z1_ready_ev, cudaEventDisableTiming));
                        CUDA_CHECK(cudaEventCreateWithFlags(&peer.p2p_z1_dma_ev, cudaEventDisableTiming));
                        peer.dense_stream = peer.stream;
                        if (sym_ring) {
                            const std::size_t ring_bytes = 4 * kernels::kRingStride * sizeof(std::uint64_t);
                            peer.ring_in  = DeviceBuffer(ring_bytes);
                            peer.ring_tag = DeviceBuffer(256);
                            CUDA_CHECK(cudaMemsetAsync(peer.ring_in.p, 0, ring_bytes, peer.stream));
                            CUDA_CHECK(cudaMemsetAsync(peer.ring_tag.p, 0, 256, peer.stream));
                            const std::size_t max_t = kernels::projection_tokens;
                            peer.sym_streams = DeviceBuffer(max_t * 3 * hidden * sizeof(float));
                            peer.sym_x       = DeviceBuffer(max_t * hidden * sizeof(B));
                            peer.sym_y       = DeviceBuffer(max_t * hidden * sizeof(B));
                            peer.sym_routed  = DeviceBuffer(max_t * hidden * sizeof(B));
                            peer.sym_tokens  = DeviceBuffer(max_t * sizeof(int));
                            peer.moe_z_out   = DeviceBuffer(max_t * latent * sizeof(float));
                            CUDA_CHECK(cudaStreamCreateWithFlags(&peer.moe_stream, cudaStreamNonBlocking));
                            CUDA_CHECK(cudaEventCreateWithFlags(&peer.moe_sync_ev, cudaEventDisableTiming));
                            CUDA_CHECK(cudaEventCreateWithFlags(&peer.moe_start_ev, cudaEventDisableTiming));
                            // Mirror tiny Connection vectors (~500 KiB total) to Rank 1
                            const std::size_t vec3_b = 16; // 3 BF16 rounded to 16 B
                            const std::size_t norm_b = std::size_t(hidden) * sizeof(B);
                            const std::size_t conn_b = 3 * vec3_b + norm_b;
                            const std::size_t total_conn_b = (2 * m.layers.size() + 1) * conn_b;
                            peer.sym_conn_buf = DeviceBuffer(total_conn_b);
                            auto* dst_base = static_cast<std::byte*>(peer.sym_conn_buf.p);
                            std::size_t off = 0;
                            const int d0 = device.rank(0).device, d1 = device.rank(1).device;
                            auto copy_w = [&](Weight src, std::size_t bytes) -> Weight {
                                if (!src) { return nullptr; }
                                void* dst = dst_base + off;
                                off += (bytes + 15) / 16 * 16;
                                CUDA_CHECK(cudaMemcpyPeerAsync(dst, d1, src, d0, bytes, peer.stream));
                                return dst;
                            };
                            auto copy_conn = [&](const Connection& c) -> Connection {
                                Connection out;
                                out.read      = copy_w(c.read, 3 * sizeof(B));
                                out.write     = copy_w(c.write, 3 * sizeof(B));
                                out.retention = copy_w(c.retention, 3 * sizeof(B));
                                out.norm      = copy_w(c.norm, norm_b);
                                return out;
                            };
                            peer.sym_conns.reserve(m.layers.size());
                            for (const auto& ly : m.layers) {
                                peer.sym_conns.emplace_back(copy_conn(ly.mixer), copy_conn(ly.ffn));
                            }
                            peer.sym_readout = copy_w(m.readout, 3 * sizeof(B));
                            peer.sym_norm    = copy_w(m.norm, norm_b);
                        }
                    } else {
                        CUDA_CHECK(
                            cudaStreamCreateWithFlags(&peer.dense_stream, cudaStreamNonBlocking));
                    }
                    const std::size_t ffn_tmp =
                        std::size_t(n) * (std::max(G::mlp, width) / 2) * sizeof(B);
                    const std::size_t delta_tmp =
                        m.delta_tp
                            ? (std::size_t(n) *
                                   ((gdp_q + gdp_k + gdp_v + gdp_beta + heads + 2 * gdp_out) / 2 +
                                    128) *
                                   sizeof(B) +
                               kernels::span_workspace_bytes<HalfG>(int(n)))
                            : 0;
                    peer.dense_tmp = DeviceBuffer(std::max(ffn_tmp, delta_tmp));
                    if (fp16 || !tensor_cores) {
                        peer.dense_products32 =
                            DeviceBuffer(kernels::product_space * sizeof(float));
                    }
                    if (!fp16) { peer.dense_blas = std::make_unique<Blas>(); }
                    if (m.coded) {
                        const std::int64_t mv =
                            std::max(m.coded_values, std::int64_t(kHeadRows) * hidden);
                        peer.dense_words = DeviceBuffer(mv * sizeof(B));
                    }
                    if (dense_p2p || m.delta_tp) {
                        CUDA_CHECK(cudaEventCreateWithFlags(&peer.dense_sync_ev,
                                                            cudaEventDisableTiming));
                    }
                    if (m.mtp && m.mtp->head_peer) {
                        const auto pbytes = std::max(
                            ops::linear_workspace_capacity_bytes(
                                m.mtp->head_peer->qtype, vocab / 2, hidden,
                                ops::LinearPolicy::AllowA8, 1, kernels::projection_tokens),
                            std::size_t(kernels::kHalfArgmaxTiles) * kernels::projection_tokens *
                                sizeof(kernels::HalfArgmax));
                        peer.head_space = std::make_unique<WorkspaceArena>(pbytes);
                    }
                    if (m.delta_tp) {
                        const std::size_t prb = peer_recurrent_bytes();
                        peer.seqs.resize(options.sequences);
                        for (auto& ps : peer.seqs) {
                            ps.recurrence = DeviceBuffer(prb);
                            ps.checkpoint = DeviceBuffer(prb);
                            if (trail_rows) { ps.trail = DeviceBuffer(trail_rows * prb); }
                            if (options.holds) { ps.held = DeviceBuffer(prb); }
                            CUDA_CHECK(cudaMemsetAsync(ps.recurrence.p, 0, prb, peer.dense_stream));
                        }
                        peer.branch = DeviceBuffer(prb);
                        if (shared_trail_rows) {
                            peer.shared_trail = DeviceBuffer(shared_trail_rows * prb);
                        }
                    }
                }
            }
            plan_place();
        }
        {
            // The rows that grow later need their memory too (the elastic cache gives it back,
            // but what else the device holds must leave room for all of them), and the device
            // keeps launch_reserve() free beside the workspace, with every expert on it too.
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            const std::uint64_t keep = launch_reserve() + (growing ? kKvHeadroom : 0);
            // The widest prompt call borrows its memory from a cache that can give back every slot
            // but the delivery's two transfer banks.
            const std::uint64_t held = ranges.empty() ? experts : ranges[0].second;
            const auto borrowing     = [&]() -> std::uint64_t {
                return borrows ? borrowed_bytes(span_tokens) + 2 * expert_slot() * held : 0;
            };
            while (growing && span_tokens > n && growable() + keep + borrowing() > free) {
                span_tokens = std::max(std::uint32_t(n), span_tokens / 2);
                borrows     = span_tokens > n || kept_tokens < n;
            }
            const std::uint64_t lent = borrowing();
            // Where the sequences' caches cannot all reach max_context, they share the room there
            // is, when it holds one sequence's whole context: the Engine core admits a request
            // when the rows of its prompt and output fit beside the running requests'.
            if (growing && options.share_context && options.sequences > 1 &&
                unbacked() + keep + lent > free && free > keep + lent &&
                context_bytes(options.max_context) <= free - keep - lent) {
                shared          = free - keep - lent;
                memory.kv_bytes = kv_fixed + shared;
            } else if (unbacked() + keep > free) {
                throw DeviceMemoryExhausted(
                    "Mistral 5: " + std::to_string(unbacked() >> 20) +
                    " MiB of growing attention caches and " + std::to_string(keep >> 20) +
                    " MiB kept free for CUDA graphs and kernel loading need more than the " +
                    std::to_string(free >> 20) +
                    " MiB free beside the workspace; lower --max-concurrency or --max-context");
            }
            if (!shared && unbacked() + keep + lent > free) {
                throw DeviceMemoryExhausted("Mistral 5: a prompt span of " +
                                            std::to_string(span_tokens) +
                                            " tokens needs more memory than the device keeps "
                                            "beside the workspace; lower --prefill-chunk");
            }
        }
        if (!m.banks.empty()) {
            const std::uint32_t held = ranges.empty() ? experts : ranges[0].second;
            std::vector<ExpertDeliveryLayer> sources = delivery_sources(0, 0, held);
            auto r0_ep_scales                        = local_w1_ep_scales(0, 0, held);
            upload_w1_ep_scales(r0_ep_scales, w1_ep_scales_dev, w1_ep_scales_ptr);
            ExpertDeliveryOptions transport;
            transport.pair_capacity = options.prefill_chunk * routes;
            transport.top_k         = routes;
            // Nano's cache halves its counts every four decode passes where the other families keep
            // 95% of them, so a reply's routes displace a long prompt's sooner. RTX 3090, host
            // experts, two drafts a round: 91.5 -> 100.2 tok/s over 256 new tokens after 64,000
            // prompt tokens, 101.9 -> 105.6 over 512 after 4,096; the same answers and rounds, 14%
            // fewer admissions, 2-3% fewer bytes copied. Flash keeps 95%: not measured.
            if constexpr (std::is_same_v<G, Nano>) { transport.tier.decay = 0.5F; }
            transport.cache_bytes   = options.expert_cache_bytes;
            // A growing cache's next positions come from the headroom before the expert cache has
            // to give memory back.
            transport.keep_free_bytes = launch_reserve() + (growing ? kKvHeadroom : 0);
            transport.residents =
                expert_residents(m.storage_stats().device_bytes(0), kv_fixed, memory.workspace_bytes);
            transport.elastic = growing;
            transport.disk          = options.disk;
            transport.device_waits  = options.cuda_graphs;
            const float dma_share   = options.expert_dma_share.value_or(0.F);
            if (!(dma_share >= 0 && dma_share <= 1) || options.expert_cpu_threads > 256) {
                throw std::invalid_argument(
                    "Mistral 5: the DMA share must be 0..1 and CPU threads 0..256");
            }
            // Under expert parallelism Rank 0 still uses CPU experts for its misses (peer.cpu = {}).
            if (dma_share < 1) {
                const int most = kernels::grouped_pairs / routes;
                cpu_experts    = std::make_unique<CpuExperts>(
                    latent, width, routes, m.tiled, ops::GgufCpuBackend::Automatic, m.w1_qpn,
                    std::move(r0_ep_scales));
                transport.cpu.products      = cpu_experts.get();
                transport.cpu.input_bytes   = CpuExperts::input_bytes(latent, most);
                transport.cpu.product_bytes = CpuExperts::product_bytes(latent, most, routes);
                transport.cpu.share         = 1.0 - double(dma_share);
                transport.cpu.balance       = !options.expert_dma_share;
                transport.cpu.threads       = options.expert_cpu_threads;
            }
            delivery = std::make_unique<ExpertDelivery>(device.entry(), m.files, std::move(sources),
                                                        transport);
            for (std::size_t r = 1; r < peers.size(); ++r) {
                RankBinding bind(device, r);
                ExpertDeliveryOptions peer = transport;
                peer.cpu                   = {};
                peer.elastic               = false; // the caches live on the first device
                peer.residents             = expert_residents(m.storage_stats().device_bytes(r));
                // The delivery serves the calls on the rank's own stream.
                RankContext rank   = device.rank(r);
                rank.stream        = peers[r].stream;
                peers[r].delivery  = std::make_unique<ExpertDelivery>(
                    rank, m.files, delivery_sources(r, ranges[r].first, ranges[r].second), peer);
                upload_w1_ep_scales(local_w1_ep_scales(r, ranges[r].first, ranges[r].second),
                                    peers[r].w1_ep_scales_dev, peers[r].w1_ep_scales_ptr);
            }
        }
    }

    ~Core() {
        if (growing) { (void)ninfer::wait_for_stream(stream); }
        for (std::size_t r = 1; r < peers.size(); ++r) {
            Peer& peer = peers[r];
            if (!peer.stream) { continue; }
            RankBinding bind(device, r);
            (void)ninfer::wait_for_stream(peer.stream);
            if (peer.dense_stream) {
                (void)ninfer::wait_for_stream(peer.dense_stream);
                peer.seqs.clear();
                peer.branch           = {};
                peer.p2p_in           = {};
                peer.p2p_out          = {};
                peer.p2p_flag         = {};
                peer.p2p_done         = {};
                peer.ring_in          = {};
                peer.ring_tag         = {};
                peer.sym_streams      = {};
                peer.sym_x            = {};
                peer.sym_y            = {};
                peer.sym_routed       = {};
                peer.sym_tokens       = {};
                peer.sym_conn_buf     = {};
                peer.moe_z_out        = {};
                peer.shared_trail     = {};
                if (peer.moe_stream) {
                    (void)ninfer::wait_for_stream(peer.moe_stream);
                    (void)cudaStreamDestroy(peer.moe_stream);
                }
                if (peer.moe_sync_ev) { (void)cudaEventDestroy(peer.moe_sync_ev); }
                if (peer.moe_start_ev) { (void)cudaEventDestroy(peer.moe_start_ev); }
                peer.dense_tmp        = {};
                peer.dense_words      = {};
                peer.dense_products32 = {};
                peer.dense_blas.reset();
                if (peer.dense_sync_ev) { (void)cudaEventDestroy(peer.dense_sync_ev); }
                if (peer.p2p_dma_up_stream) {
                    (void)ninfer::wait_for_stream(peer.p2p_dma_up_stream);
                    (void)cudaStreamDestroy(peer.p2p_dma_up_stream);
                }
                if (peer.p2p_y1_ready_ev) { (void)cudaEventDestroy(peer.p2p_y1_ready_ev); }
                if (peer.p2p_y1_dma_ev) { (void)cudaEventDestroy(peer.p2p_y1_dma_ev); }
                if (peer.p2p_z1_ready_ev) { (void)cudaEventDestroy(peer.p2p_z1_ready_ev); }
                if (peer.p2p_z1_dma_ev) { (void)cudaEventDestroy(peer.p2p_z1_dma_ev); }
                if (p2p_dma_ev1 && r == 1) { (void)cudaEventDestroy(p2p_dma_ev1); p2p_dma_ev1 = nullptr; }
                if (peer.dense_stream != peer.stream) { (void)cudaStreamDestroy(peer.dense_stream); }
            }
            peer.delivery.reset();
            peer.w1_ep_scales_dev = {};
            peer.w1_ep_scales_ptr.clear();
            peer.local        = {};
            peer.intermediate = {};
            peer.moe_products = {};
            peer.workspace    = {};
            (void)cudaStreamDestroy(peer.stream);
        }
        if (rank0_sync_ev) { (void)cudaEventDestroy(rank0_sync_ev); }
        if (p2p_dma_down_stream) {
            (void)ninfer::wait_for_stream(p2p_dma_down_stream);
            (void)cudaStreamDestroy(p2p_dma_down_stream);
        }
        if (p2p_x_ready_ev) { (void)cudaEventDestroy(p2p_x_ready_ev); }
        if (p2p_x_dma_ev) { (void)cudaEventDestroy(p2p_x_dma_ev); }
        if (p2p_rest_dma_ev) { (void)cudaEventDestroy(p2p_rest_dma_ev); }
        for (int ai = 0; ai < 4; ++ai) {
            if (attn_streams[ai]) { (void)cudaStreamDestroy(attn_streams[ai]); }
            if (attn_join_ev[ai]) { (void)cudaEventDestroy(attn_join_ev[ai]); }
        }
        if (attn_fork_ev) { (void)cudaEventDestroy(attn_fork_ev); }
        if (sym_moe_stream) {
            (void)ninfer::wait_for_stream(sym_moe_stream);
            (void)cudaStreamDestroy(sym_moe_stream);
        }
        if (sym_moe_fork_ev) { (void)cudaEventDestroy(sym_moe_fork_ev); }
        if (sym_moe_join_ev) { (void)cudaEventDestroy(sym_moe_join_ev); }
        if (p2p_dma_ev0) { (void)cudaEventDestroy(p2p_dma_ev0); }
        dense_exchange.reset();
        exchange.reset();
    }

    Core(const Core&)            = delete;
    Core& operator=(const Core&) = delete;

    // One device's delivery sources: either bandwidth-balanced `host_owners[bank][rank]` or the
    // contiguous expert slice [first, last) of every layer.
    std::vector<ExpertDeliveryLayer> delivery_sources(std::size_t rank, std::uint32_t first,
                                                      std::uint32_t last) const {
        std::vector<ExpertDeliveryLayer> sources;
        sources.reserve(model.banks.size());
        for (std::size_t b = 0; b < model.banks.size(); ++b) {
            const auto& bank = model.banks[b];
            ExpertDeliveryLayer layer;
            layer.aliases = bank.delivery.aliases;
            if (!host_owners.empty()) {
                const auto& held = host_owners[b][rank];
                layer.experts.reserve(held.size());
                for (const std::uint32_t e : held) {
                    layer.experts.push_back(bank.delivery.experts[e]);
                }
            } else {
                layer.experts.assign(bank.delivery.experts.begin() + first,
                                     bank.delivery.experts.begin() + last);
            }
            sources.push_back(std::move(layer));
        }
        return sources;
    }

    // One device's per-layer local QPN w1 ep_scales matching delivery_sources(rank, first, last).
    std::vector<std::vector<float>> local_w1_ep_scales(std::size_t rank, std::uint32_t first,
                                                       std::uint32_t last) const {
        std::vector<std::vector<float>> out;
        if (!model.w1_qpn || model.w1_ep_scales_host.empty()) { return out; }
        out.reserve(model.banks.size());
        for (std::size_t b = 0; b < model.banks.size(); ++b) {
            const auto& src = model.w1_ep_scales_host[b];
            std::vector<float> row;
            if (!host_owners.empty()) {
                const auto& held = host_owners[b][rank];
                row.reserve(held.size());
                for (const std::uint32_t e : held) { row.push_back(src[e]); }
            } else {
                row.assign(src.begin() + first, src.begin() + last);
            }
            out.push_back(std::move(row));
        }
        return out;
    }

    static void upload_w1_ep_scales(const std::vector<std::vector<float>>& host_scales,
                                    DeviceBuffer& dev_buf, std::vector<const float*>& ptrs) {
        ptrs.clear();
        if (host_scales.empty()) { return; }
        std::size_t total = 0;
        for (const auto& row : host_scales) { total += row.size(); }
        if (total == 0) { return; }
        std::vector<float> flat;
        flat.reserve(total);
        std::vector<std::size_t> offsets;
        offsets.reserve(host_scales.size());
        for (const auto& row : host_scales) {
            offsets.push_back(flat.size());
            flat.insert(flat.end(), row.begin(), row.end());
        }
        dev_buf = DeviceBuffer(flat.size() * sizeof(float));
        dev_buf.copy_from_host(flat.data(), flat.size() * sizeof(float));
        const auto* base = static_cast<const float*>(dev_buf.p);
        ptrs.resize(host_scales.size());
        for (std::size_t b = 0; b < host_scales.size(); ++b) { ptrs[b] = base + offsets[b]; }
    }

    const float* rank_w1_ep_scales(std::size_t rank, int bank) const {
        const auto& ptrs = rank == 0 ? w1_ep_scales_ptr : peers[rank].w1_ep_scales_ptr;
        return (bank >= 0 && std::size_t(bank) < ptrs.size()) ? ptrs[std::size_t(bank)] : nullptr;
    }

    // ---- Growing caches -----------------------------------------------------------------------

    // Calls fn(offset, bytes) for each plane of layer i's rows of positions [0, positions) in a
    // sequence's caches.
    template <class Fn>
    void layer_rows(int i, std::uint32_t positions, Fn&& fn) const {
        each_plane(i, [&](std::size_t plane, std::size_t row) {
            fn(position_bytes(i) * context_rows + plane, std::size_t(positions) * row);
        });
    }

    // Device bytes the growing caches may still take.
    std::size_t unbacked() const {
        if (pages) { return 0; } // the pool's granules exist already
        std::size_t bytes = 0;
        for (const Sequence& s : sequences) {
            if (s.kv.region) { bytes += s.kv.region.bytes() - s.kv.region.mapped_bytes(); }
        }
        return bytes;
    }

    // The device bytes of a sequence's caches backed to `positions`, to the 256-position tile that
    // holds them as back() maps them: the granules each layer's planes touch.
    std::uint64_t context_bytes(std::uint32_t positions) const {
        if (!growing || positions == 0) { return 0; }
        const auto tile =
            std::min<std::uint32_t>(options.max_context, (positions + 255) / 256 * 256);
        const std::size_t granule = sequences.front().kv.region.granule();
        std::uint64_t bytes       = 0;
        for (int i = 0; i < model.attention; ++i) {
            layer_rows(i, tile, [&](std::size_t at, std::size_t n) {
                if (n) { bytes += ((at + n + granule - 1) / granule - at / granule) * granule; }
            });
        }
        return bytes;
    }

    std::uint64_t growable() const {
        if (!options.share_context || options.sequences < 2) { return unbacked(); }
        return std::min<std::uint64_t>(unbacked(), context_bytes(options.max_context));
    }

    void count_backed() {
        std::uint64_t bytes = kv_fixed;
        if (pages) {
            kv_backed.store(bytes, std::memory_order_relaxed);
            return;
        }
        for (const Sequence& s : sequences) { bytes += s.kv.region.mapped_bytes(); }
        kv_backed.store(bytes, std::memory_order_relaxed);
    }

    // Before a call that writes or reads positions of `s` below `end`: every layer's rows are
    // backed up to the 256-position tile that holds `end`, the expert cache giving memory back when
    // the device keeps less than its headroom beside them. Outside capture.
    void back(Sequence& s, std::uint32_t end) {
        if (sealed_kv) { seal(s); }
        if (pages) {
            const auto slot = std::uint32_t(&s - sequences.data());
            if (!pages->reserve(slot, end, stream)) {
                throw DeviceMemoryExhausted("Mistral 5: the KV page pool has no pages left for " +
                                            std::to_string(end) + " positions of sequence " +
                                            std::to_string(slot) + "; raise --kv-page-budget");
            }
            return;
        }
        if (!growing) { return; }
        const auto positions =
            std::min<std::uint32_t>(options.max_context, (end + 255) / 256 * 256);
        if (positions <= s.kv.backed) { return; }
        std::size_t need = 0;
        for (int i = 0; i < model.attention; ++i) {
            layer_rows(i, positions, [&](std::size_t at, std::size_t bytes) {
                need += s.kv.region.unmapped_bytes(at, bytes);
            });
        }
        const auto apply = [&] {
            bool mapped = true;
            for (int i = 0; i < model.attention && mapped; ++i) {
                layer_rows(i, positions, [&](std::size_t at, std::size_t bytes) {
                    mapped = mapped && s.kv.region.map(at, bytes, stream);
                });
            }
            return mapped;
        };
        if (need) {
            const std::uint64_t keep = launch_reserve();
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            if (free < need + keep) { delivery->shrink_cache(need + keep - free); }
            while (!apply()) {
                if (delivery->shrink_cache(std::max(need, std::size_t(64) << 20)) == 0) {
                    count_backed();
                    throw DeviceMemoryExhausted(
                        "Mistral 5: no device memory left to grow the attention caches to " +
                        std::to_string(positions) + " positions");
                }
            }
        }
        s.kv.backed = positions;
        count_backed();
    }

    // A reset sequence's rows go back to the device, and the expert cache takes what is free beyond
    // its headroom.
    void release(Sequence& s) {
        if (pages) {
            trim_pages(std::uint32_t(&s - sequences.data()), 0);
            return;
        }
        if (!growing || !s.kv.backed) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        s.kv.region.unmap(0, s.kv.bytes);
        s.kv.backed = 0;
        count_backed();
        delivery->grow_cache();
    }

    // The pages of sequence `slot` past `tokens` (never past its position) go back to the pool once
    // the stream has finished with them.
    void trim_pages(std::uint32_t slot, std::uint32_t tokens) {
        if (!pages) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        pages->trim(slot, std::max(tokens, sequences.at(slot).position));
    }

    // An expert's bytes in a device slot.
    std::uint64_t expert_slot() const {
        std::uint64_t slot = 0;
        for (const auto& blob : model.banks.front().delivery.experts.front()) {
            slot += (blob.bytes + blob.zero_tail + 255) / 256 * 256;
        }
        return slot;
    }

    // A call's input to the other devices: its latent rows, then its routes.
    std::size_t input_bytes(int n) const {
        return std::size_t(n) * (latent * sizeof(B) + routes * sizeof(int));
    }

    // Fused FFN+MoE down payload (all 16-byte aligned): x, down, ids, weights.
    std::size_t fused_down_bytes(int n) const {
        const std::size_t x_b    = std::size_t(n) * hidden * sizeof(B);
        const std::size_t down_b = std::size_t(n) * latent * sizeof(B);
        const std::size_t ids_b  = (std::size_t(n) * routes * sizeof(int) + 15) / 16 * 16;
        const std::size_t wt_b   = (std::size_t(n) * routes * sizeof(float) + 15) / 16 * 16;
        return x_b + down_b + ids_b + wt_b;
    }

    // Each device's experts: in proportion to --tensor-split, or so that every device's misses
    // take the same time, its cache holding what its room beside its own buffers allows and its
    // bus copying the rest (delivery_shares).
    void plan_ranges() {
        if (!model.pieces.empty()) {
            for (std::size_t r = 0; r + 1 < model.ends.size(); ++r) {
                ranges.emplace_back(std::uint32_t(model.ends[r]), std::uint32_t(model.ends[r + 1]));
            }
            return;
        }
        if (model.banks.empty() || device.size() < 2) {
            throw std::invalid_argument("Mistral 5 divides host or disk experts over two or "
                                        "more devices");
        }
        std::vector<double> weights = options.expert_split;
        if (weights.empty()) {
            const std::size_t n = options.prefill_chunk;
            const std::uint64_t dense_peer =
                model.dense_tp && device.size() == 2
                    ? (std::size_t(n) *
                           ((gdp_q + gdp_k + gdp_v + gdp_beta + heads + 2 * gdp_out) / 2 +
                            3 * hidden) *
                           sizeof(B) +
                       kernels::span_workspace_bytes<HalfG>(int(n)) +
                       kernels::product_space * sizeof(float) +
                       (model.delta_tp ? peer_recurrent_bytes() * (options.sequences * (trail_rows + 3) + shared_trail_rows + 1) : 0) +
                       std::size_t(std::max(model.coded_values, std::int64_t(kHeadRows) * hidden)) *
                           sizeof(B))
                    : 0;
            const std::uint64_t peer =
                n * routes * (width + latent) * sizeof(B) + input_bytes(int(n)) +
                kernels::expert_workspace_bytes<G>(int(n), routes) + dense_peer +
                ExpertDeliveryOptions{}.keep_free_bytes;
            const auto free = rank_free_bytes(device);
            std::vector<double> room(device.size());
            for (std::size_t r = 0; r < device.size(); ++r) {
                // Rank 0 keeps an eighth of its memory for the prompt's spans and workspace.
                const std::uint64_t keep = r ? peer : peer + free[0] / 8;
                room[r] = options.expert_cache_bytes ? double(*options.expert_cache_bytes)
                          : free[r] > keep           ? double(free[r] - keep)
                                                     : 0.0;
            }
            const double all = double(expert_slot()) * experts * double(model.banks.size());
            weights = delivery_shares(room, rank_host_copy_bandwidth(device), all,
                                      rank_copy_bandwidth(device));
        }
        if (weights.size() != device.size()) {
            throw std::invalid_argument("--tensor-split needs a weight for every device");
        }
        const auto ends = split_experts(experts, weights);
        for (std::size_t r = 0; r + 1 < ends.size(); ++r) {
            ranges.emplace_back(std::uint32_t(ends[r]), std::uint32_t(ends[r + 1]));
        }
        if (ranges[0].second == 0) {
            throw std::invalid_argument(
                "Mistral 5: the first device of --tensor-split needs a share of the experts");
        }
    }

    // A placement whose ranks hold other than consecutive experts: every expert's position in the
    // order of each rank's experts in turn, which route() numbers the routes by.
    void plan_place() {
        if (!model.owners.empty()) {
            std::vector<int> order(model.owners.size() * experts);
            bool plain = true;
            for (std::size_t bank = 0; bank < model.owners.size(); ++bank) {
                for (std::size_t r = 0; r < model.owners[bank].size(); ++r) {
                    const auto& held = model.owners[bank][r];
                    for (std::size_t j = 0; j < held.size(); ++j) {
                        const auto at = model.ends[r] + j;
                        order[bank * experts + held[j]] = int(at);
                        plain &= held[j] == at;
                    }
                }
            }
            if (plain) { return; }
            place = DeviceBuffer(order.size() * sizeof(int));
            CUDA_CHECK(cudaMemcpy(place.p, order.data(), place.bytes, cudaMemcpyHostToDevice));
            return;
        }
        const char* no_hb = std::getenv("NINFER_MISTRAL5_NO_HEAT_BALANCE");
        if (no_hb && no_hb[0] == '1') { return; }
        if (model.banks.empty() || ranges.size() != 2 || !options.profile ||
            options.profile->size() != model.banks.size() || options.expert_route_bias != 0.0F) {
            return;
        }
        auto bw = rank_copy_bandwidth(device);
        if (bw.size() < 2 || bw[0] <= 0.0 || bw[1] <= 0.0) { bw = {1.0, 1.0}; }
        const std::uint32_t n0 = ranges[0].second - ranges[0].first;
        const std::uint32_t n1 = ranges[1].second - ranges[1].first;
        if (n0 + n1 != std::uint32_t(experts) || n0 == 0 || n1 == 0) { return; }
        host_owners.assign(model.banks.size(), std::vector<std::vector<std::uint32_t>>(2));
        std::vector<int> order(model.banks.size() * experts);
        double sum_heat0 = 0.0, sum_heat1 = 0.0;
        for (std::size_t bank = 0; bank < model.banks.size(); ++bank) {
            const auto& counts = (*options.profile)[bank];
            double total       = 0.0;
            if (counts.size() == std::size_t(experts)) {
                for (const std::uint64_t c : counts) { total += double(c); }
            }
            auto& r0 = host_owners[bank][0];
            auto& r1 = host_owners[bank][1];
            if (total <= 0.0) {
                r0.resize(n0);
                r1.resize(n1);
                std::iota(r0.begin(), r0.end(), 0U);
                std::iota(r1.begin(), r1.end(), n0);
            } else {
                std::vector<double> act(experts);
                std::vector<std::uint32_t> idx(experts);
                std::iota(idx.begin(), idx.end(), 0U);
                for (int e = 0; e < experts; ++e) {
                    const double p = std::min(1.0, double(routes) * double(counts[e]) / total);
                    act[e]         = 1.0 - std::pow(1.0 - p, 8.0);
                }
                std::stable_sort(idx.begin(), idx.end(),
                                 [&](std::uint32_t a, std::uint32_t b) { return act[a] > act[b]; });
                r0.reserve(n0);
                r1.reserve(n1);
                double w0 = 0.0, w1 = 0.0;
                for (const std::uint32_t e : idx) {
                    if (r0.size() == n0) {
                        r1.push_back(e);
                        w1 += act[e];
                    } else if (r1.size() == n1) {
                        r0.push_back(e);
                        w0 += act[e];
                    } else if (w0 / bw[0] <= w1 / bw[1]) {
                        r0.push_back(e);
                        w0 += act[e];
                    } else {
                        r1.push_back(e);
                        w1 += act[e];
                    }
                }
                std::sort(r0.begin(), r0.end());
                std::sort(r1.begin(), r1.end());
                for (const std::uint32_t e : r0) { sum_heat0 += double(counts[e]) / total; }
                for (const std::uint32_t e : r1) { sum_heat1 += double(counts[e]) / total; }
            }
            for (std::size_t j = 0; j < r0.size(); ++j) {
                order[bank * experts + r0[j]] = int(ranges[0].first + j);
            }
            for (std::size_t j = 0; j < r1.size(); ++j) {
                order[bank * experts + r1[j]] = int(ranges[1].first + j);
            }
        }
        place = DeviceBuffer(order.size() * sizeof(int));
        CUDA_CHECK(cudaMemcpy(place.p, order.data(), place.bytes, cudaMemcpyHostToDevice));
        const double denom = sum_heat0 + sum_heat1;
        if (denom > 0.0) {
            std::fprintf(stderr,
                         "[alp-sm70-opt] Mistral 5 bandwidth-balanced host expert placement: "
                         "rank0=%u (%.1f%% heat, bw=%.0f), rank1=%u (%.1f%% heat, bw=%.0f)\n",
                         n0, 100.0 * sum_heat0 / denom, bw[0], n1, 100.0 * sum_heat1 / denom,
                         bw[1]);
        }
    }

    struct Rows {
        const Matrix& weights;
        int rows, cols = hidden;
    };

    void read_ahead(std::initializer_list<Rows> matrices) {
        if (!reads_ahead) { return; }
        models::WeightSpans spans;
        for (const Rows& m : matrices) {
            spans.add(m.weights.data, kernels::matrix_bytes(m.weights, m.rows, m.cols));
            if (m.weights.scales) { spans.add(m.weights.scales, std::int64_t(m.rows) * m.cols / 32); }
        }
        ahead->launch(spans, stream);
    }

    static constexpr std::size_t span_row = 3 * hidden * sizeof(float); // a token's residual

    // The most chunks (kSpanChunks, 4 or 2, within the context) whose residual rows fit beside two
    // whole-layer banks: beside an automatic expert cache in an eighth of its memory, which the
    // span's other chunks must save in copies, beside a fixed one in half the memory left.
    std::uint32_t plan_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (chunk < 64) { return chunk; }
        if (model.banks.empty()) { return coded_span(); }
        const std::uint64_t held = ranges.empty() ? experts : ranges[0].second;
        const std::uint64_t bank = expert_slot() * held, all = bank * model.banks.size();
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t fixed = launch_reserve() + (growing ? kKvHeadroom : 0) +
                                    chunk * span_row + 2 * bank +
                                    options.expert_cache_bytes.value_or(0);
        if (free <= fixed) { return chunk; }
        const std::uint64_t room = free - fixed, cache = options.expert_cache_bytes.value_or(room);
        if (cache >= all) { return chunk; }
        for (std::uint32_t chunks = kSpanChunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            const std::uint64_t extra  = std::uint64_t(tokens - chunk) * span_row;
            const std::uint64_t others = (tokens + chunk - 1) / chunk - 1;
            if (options.expert_cache_bytes ? 2 * extra <= room
                                           : 8 * extra <= room && others * (all - cache) > extra) {
                return tokens;
            }
        }
        return chunk;
    }

    // Three independent hidden-width slots, a latent vector and the larger of the mixer, dense and
    // routed MLP workspaces of a call of `tokens`. Reuse starts at a stream boundary. The mixer
    // rounds its projections' tokens up to whole spans.
    std::size_t scratch_bytes(std::size_t tokens) const {
        return tokens * (3 * hidden + latent + routes * (width + latent)) * sizeof(B) +
               kernels::span_workspace_bytes<G>(1);
    }

    // What a prompt call of `n` tokens borrows: its residual rows and, for a chunk wider than
    // kept_tokens, the chunk's workspace after them.
    std::size_t borrowed_bytes(std::uint32_t n) const {
        const std::uint32_t chunk = std::min(n, options.prefill_chunk);
        return std::size_t(n) * span_row + (chunk > kept_tokens ? scratch_bytes(chunk) : 0);
    }

    // Before a prompt call of `n` tokens, beside an elastic expert cache: its borrowed_bytes(), the
    // cache giving memory back when the device keeps less than them and launch_reserve(), as Gemma
    // 4's and DeepSeek-V4.1's spans borrow their rows. Empty, the cache whole again, when the cache
    // has no more to give. Outside capture.
    DeviceBuffer borrow(std::uint32_t n) {
        const std::size_t bytes = borrowed_bytes(n), need = bytes + launch_reserve();
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        while (free < need &&
               delivery->shrink_cache(std::max(need - free, std::size_t(64) << 20)) != 0) {
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
        }
        if (free >= need) {
            try {
                return DeviceBuffer(bytes);
            } catch (const DeviceMemoryExhausted&) {
                (void)cudaGetLastError(); // the failed allocation's error
            }
        }
        delivery->grow_cache();
        return {};
    }

    // After the call: its memory back to the expert cache, once the call's work is done.
    void give_back(DeviceBuffer& borrowed) {
        if (!borrowed.p) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        borrowed = DeviceBuffer();
        delivery->grow_cache();
    }

    // The most values of one layer's coded matrices.
    std::int64_t layer_values() const {
        std::int64_t most = 0;
        for (const Layer& l : model.layers) {
            std::int64_t sum = 0;
            for (const Matrix* w : {&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta, &l.gate, &l.idx_q,
                                    &l.idx_k, &l.idx_w, &l.up, &l.down, &l.router, &l.compress,
                                    &l.expand}) {
                sum += w->encoded() ? w->values : 0;
            }
            most = std::max(most, sum);
        }
        return most;
    }

    // With device experts, coded matrices take spans of up to kSpanChunks chunks layer by layer,
    // so that a long prompt decodes each matrix once a span and not once a chunk; the span's
    // residual rows and a layer's words take at most half the free memory.
    std::uint32_t coded_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (!model.coded) { return chunk; }
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t words = std::uint64_t(layer_values()) * sizeof(B);
        for (std::uint32_t chunks = kSpanChunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            const std::uint64_t extra = std::uint64_t(tokens - chunk) * span_row + words;
            if (2 * (extra + launch_reserve()) <= free) { return tokens; }
        }
        return chunk;
    }

    // The words of encoded rows first .. first + rows - 1 of `w` for a wide call: BF16, or FP16
    // where wide calls take linear_fp16() (`fp16`, which leaves --fast-prefill's rounding off).
    const B* words_of(const Matrix& w, int first, int rows, int cols) {
        auto* base                = static_cast<B*>(words.p);
        const std::int64_t values = std::int64_t(rows) * cols;
        const auto decode         = [&](B* to) {
            if (fp16) {
                kernels::decode_fp16(w, first, rows, cols, to, stream);
            } else {
                kernels::decode(w, first, rows, cols, to, stream);
            }
        };
        if (!keeps_decoded) {
            decode(base);
            return base;
        }
        for (const auto& [data, at] : decoded) {
            if (data == w.data) { return base + at; }
        }
        if ((decoded_end + values) * std::int64_t(sizeof(B)) > std::int64_t(words.bytes)) {
            decoded.clear();
            decoded_end = 0;
        }
        decode(base + decoded_end);
        decoded.emplace_back(w.data, decoded_end);
        decoded_end += values;
        return base + decoded.back().second;
    }

    // Whether the device runs --fast-prefill's dense products. Volta and Turing keep their FP16
    // tensor cores, and the A100 class (sm_80) its BF16 ones, which accumulate in FP32 at the full
    // tensor rate: the integer kernels were slower on each.
    bool integer_dense() const {
        return !fp16 && device.entry().compute_capability() != 80 &&
               ops::gguf::has_matrix_kernel(ops::gguf::GgmlType::Q8_0);
    }

    // The Q8_0 rows of matrix `w`, rounded at its first wide call of the layer.
    const void* rounded_of(const Matrix& w, int rows, int cols) {
        auto* base = static_cast<std::byte*>(q8_weights.p);
        for (const auto& [data, at] : rounded) {
            if (data == w.data) { return base + at; }
        }
        const std::int64_t values = std::int64_t(rows) * cols, bytes = rounded_bytes(values);
        if (rounded_end + bytes > std::int64_t(q8_weights.bytes)) {
            rounded.clear();
            rounded_end = 0;
        }
        const B* words = w.encoded() ? words_of(w, 0, rows, cols) : static_cast<const B*>(w.data);
        kernels::round_q8_0(words, values, base + rounded_end, stream);
        rounded.emplace_back(w.data, rounded_end);
        rounded_end += bytes;
        return base + rounded.back().second;
    }

    // --fast-prefill's product of a text layer's matrix: Q8_0 weights and Q8_1 inputs, chunk by
    // chunk of tokens and band by band of rows.
    void integer_linear(const Matrix& w, const B* x, B* out, int rows, int cols, int n) {
        using ops::gguf::GgmlType;
        const auto* weights          = static_cast<const std::byte*>(rounded_of(w, rows, cols));
        const std::int64_t row_bytes = cols / 32 * 34;
        const int columns            = int(options.prefill_chunk);
        for (int first = 0; first < n; first += columns) {
            const int m = std::min(columns, n - first);
            ops::gguf::quantize_matrix_activation(GgmlType::Q8_0, x + std::int64_t(first) * cols,
                                                  cols, m, nullptr, q8_input.p, stream);
            for (int row = 0; row < rows; row += q8_band) {
                ops::gguf::matrix_product_bf16(
                    GgmlType::Q8_0, weights + row * row_bytes, row_bytes,
                    std::min(q8_band, rows - row), cols, q8_input.p, m,
                    out + std::int64_t(first) * rows + row, rows,
                    static_cast<float*>(q8_plane.p), q8_fixup.p, stream);
            }
        }
    }

    void linear(const Matrix& w, const B* x, void* out, int rows, int cols, int n,
                bool fp32 = false, bool relu2 = false, bool x_preconverted = false) {
        const bool is_head = (&w == &model.head || &w == &model.head_tp[0] || &w == &model.head_tp[1]);
        const int max_n    = is_head ? head_max_n : project_max_n;
        if (n <= max_n && cols % 256 == 0) {
            const kernels::Projection one{w, out, rows, fp32, relu2};
            kernels::project(&one, 1, x, cols, n, stream);
            return;
        }
        if (integer_layers && !model.dense_tp && !fp32 && rows % 128 == 0 && cols % 512 == 0) {
            integer_linear(w, x, static_cast<B*>(out), rows, cols, n);
            if (relu2) { kernels::activate(static_cast<B*>(out), n * rows, stream); }
            return;
        }
        const int band       = is_head ? kHeadRows : rows;
        const bool fuse_relu = fp16 && relu2 && !fp32;
        for (int first = 0; first < rows; first += band) {
            const int count = std::min(band, rows - first);
            Weight weights  = static_cast<const B*>(w.data) + std::int64_t(first) * cols;
            if (w.encoded()) { weights = words_of(w, first, count, cols); }
            wide_linear(weights, w.encoded(), x,
                        static_cast<std::byte*>(out) + first * (fp32 ? sizeof(float) : sizeof(B)),
                        rows, count, cols, n, fp32, fuse_relu, x_preconverted);
        }
        if (relu2 && !fp32 && !fuse_relu) { kernels::activate(static_cast<B*>(out), n * rows, stream); }
    }

    // Token t's `rows` products start at value t * stride of `out`. `decoded_words`: w comes from
    // words_of(), in FP16 where fp16 holds.
    void wide_linear(Weight w, bool decoded_words, const B* x, void* out, int stride, int rows,
                     int cols, int n, bool fp32, bool relu2 = false, bool x_preconverted = false) {
        if (fp16) {
            kernels::linear_fp16(w, decoded_words, x, out, stride, rows, cols, n, fp32,
                                 products32.p, stream, relu2, x_preconverted);
            return;
        }
        if (!tensor_cores) {
            kernels::linear_fp32(w, x, out, stride, rows, cols, n, fp32,
                                 static_cast<float*>(products32.p), blas.handle, stream);
            return;
        }
        const float alpha = 1.f, beta = 0.f;
        check_blas(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, cols, &alpha, w,
                                CUDA_R_16BF, cols, x, CUDA_R_16BF, cols, &beta, out,
                                fp32 ? CUDA_R_32F : CUDA_R_16BF, stride, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
    }

    // Several matrices over one input: in one launch for a few tokens; on Volta/Turing wide calls,
    // convert x -> FP16 once and share across every matrix in `parts`.
    void linears(std::span<const kernels::Projection> parts, const B* x, int cols, int n) {
        if (n <= project_max_n) {
            kernels::project(parts.data(), int(parts.size()), x, cols, n, stream);
            return;
        }
        bool share_x16 = fp16 && parts.size() > 1 && !integer_layers;
        if (share_x16) {
            for (const auto& p : parts) {
                if (!kernels::linear_fp16_fits_single(p.rows, cols, n, p.weights.encoded())) {
                    share_x16 = false;
                    break;
                }
            }
        }
        if (share_x16) { kernels::convert_activation_fp16(x, cols, n, products32.p, stream); }
        for (const auto& p : parts) {
            linear(p.weights, x, p.out, p.rows, cols, n, p.fp32, p.relu2, share_x16);
        }
    }

    // Linear projection executed on peer rank 1's dense_stream (caller binds rank 1).
    void peer_linear(Peer& peer, const Matrix& w, const B* x, void* out, int rows, int cols, int n,
                     bool fp32 = false, bool relu2 = false, bool x_preconverted = false) {
        const bool is_head = (&w == &model.head || &w == &model.head_tp[0] || &w == &model.head_tp[1]);
        const int max_n    = is_head ? head_max_n : project_max_n;
        if (n <= max_n && cols % 256 == 0) {
            const kernels::Projection one{w, out, rows, fp32, relu2};
            kernels::project(&one, 1, x, cols, n, peer.dense_stream);
            return;
        }
        const int band       = is_head ? kHeadRows : rows;
        const bool fuse_relu = fp16 && relu2 && !fp32;
        for (int first = 0; first < rows; first += band) {
            const int count = std::min(band, rows - first);
            Weight weights  = static_cast<const B*>(w.data) + std::int64_t(first) * cols;
            if (w.encoded()) {
                auto* dst = static_cast<B*>(peer.dense_words.p);
                if (fp16) {
                    kernels::decode_fp16(w, first, count, cols, dst, peer.dense_stream);
                } else {
                    kernels::decode(w, first, count, cols, dst, peer.dense_stream);
                }
                weights = dst;
            }
            void* dst_out =
                static_cast<std::byte*>(out) + first * (fp32 ? sizeof(float) : sizeof(B));
            if (fp16) {
                kernels::linear_fp16(weights, w.encoded(), x, dst_out, rows, count, cols, n, fp32,
                                     peer.dense_products32.p, peer.dense_stream, fuse_relu,
                                     x_preconverted);
            } else if (!tensor_cores) {
                kernels::linear_fp32(weights, x, dst_out, rows, count, cols, n, fp32,
                                     static_cast<float*>(peer.dense_products32.p),
                                     peer.dense_blas->handle, peer.dense_stream);
            } else {
                const float alpha = 1.f, beta = 0.f;
                check_blas(cublasGemmEx(peer.dense_blas->handle, CUBLAS_OP_T, CUBLAS_OP_N, count, n,
                                        cols, &alpha, weights, CUDA_R_16BF, cols, x, CUDA_R_16BF,
                                        cols, &beta, dst_out, fp32 ? CUDA_R_32F : CUDA_R_16BF, rows,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
        }
        if (relu2 && !fp32 && !fuse_relu) {
            kernels::activate(static_cast<B*>(out), n * rows, peer.dense_stream);
        }
    }

    void peer_linears(Peer& peer, std::span<const kernels::Projection> parts, const B* x, int cols,
                      int n) {
        if (n <= project_max_n) {
            kernels::project(parts.data(), int(parts.size()), x, cols, n, peer.dense_stream);
            return;
        }
        bool share_x16 = fp16 && parts.size() > 1;
        if (share_x16) {
            for (const auto& pt : parts) {
                if (!kernels::linear_fp16_fits_single(pt.rows, cols, n, pt.weights.encoded())) {
                    share_x16 = false;
                    break;
                }
            }
        }
        if (share_x16) {
            kernels::convert_activation_fp16(x, cols, n, peer.dense_products32.p,
                                             peer.dense_stream);
        }
        for (const auto& pt : parts) {
            peer_linear(peer, pt.weights, x, pt.out, pt.rows, cols, n, pt.fp32, pt.relu2,
                        share_x16);
        }
    }

    void peer_reset(std::uint32_t slot) {
        if (!model.delta_tp || (!dense_p2p && !dense_exchange)) { return; }
        RankBinding bind(device, 1);
        auto& ps = peers[1].seqs.at(slot);
        CUDA_CHECK(cudaMemsetAsync(ps.recurrence.p, 0, ps.recurrence.bytes, peers[1].dense_stream));
    }

    void peer_copy(const DeviceBuffer& src, DeviceBuffer& dst, std::size_t bytes,
                   std::size_t from = 0) {
        if (!model.delta_tp || (!dense_p2p && !dense_exchange)) { return; }
        RankBinding bind(device, 1);
        CUDA_CHECK(cudaMemcpyAsync(dst.p, static_cast<const std::byte*>(src.p) + from, bytes,
                                   cudaMemcpyDeviceToDevice, peers[1].dense_stream));
    }

    void fork_dense_p2p() {
        if (!dense_p2p) { return; }
        CUDA_CHECK(cudaEventRecord(rank0_sync_ev, stream));
        RankBinding bind(device, 1);
        CUDA_CHECK(cudaStreamWaitEvent(peers[1].dense_stream, rank0_sync_ev, 0));
        if (peers[1].moe_stream) {
            CUDA_CHECK(cudaStreamWaitEvent(peers[1].moe_stream, rank0_sync_ev, 0));
        }
    }

    void join_dense_p2p() {
        if (!dense_p2p) { return; }
        {
            RankBinding bind(device, 1);
            CUDA_CHECK(cudaEventRecord(peers[1].dense_sync_ev, peers[1].dense_stream));
            if (peers[1].moe_stream && peers[1].moe_sync_ev) {
                CUDA_CHECK(cudaEventRecord(peers[1].moe_sync_ev, peers[1].moe_stream));
            }
        }
        CUDA_CHECK(cudaStreamWaitEvent(stream, peers[1].dense_sync_ev, 0));
        if (peers[1].moe_stream && peers[1].moe_sync_ev) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, peers[1].moe_sync_ev, 0));
        }
    }

    void p2p_send_down(const void* src, std::size_t bytes, bool eager_dma) {
        if (eager_dma) {
            CUDA_CHECK(cudaEventRecord(p2p_x_ready_ev, stream));
            CUDA_CHECK(cudaStreamWaitEvent(p2p_dma_down_stream, p2p_x_ready_ev, 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(peers[1].p2p_in.p, device.rank(1).device, src,
                                           device.rank(0).device, bytes, p2p_dma_down_stream));
            CUDA_CHECK(cudaEventRecord(p2p_dma_ev0, p2p_dma_down_stream));
            return;
        }
        kernels::p2p_push(peers[1].p2p_in.p, src, bytes, static_cast<unsigned*>(p2p_r0_done.p),
                          static_cast<unsigned*>(peers[1].p2p_flag.p), stream);
    }

    // Caller binds rank 1.
    void p2p_wait_down(Peer& peer, bool eager_dma) {
        if (eager_dma) {
            CUDA_CHECK(cudaStreamWaitEvent(peer.dense_stream, p2p_dma_ev0, 0));
            return;
        }
        kernels::p2p_wait(static_cast<unsigned*>(peer.p2p_flag.p), peer.dense_stream);
    }

    // Caller binds rank 1.
    void p2p_send_up(Peer& peer, std::size_t bytes, bool eager_dma) {
        if (eager_dma) {
            CUDA_CHECK(cudaMemcpyPeerAsync(p2p_r0_recv.p, device.rank(0).device, peer.p2p_out.p,
                                           device.rank(1).device, bytes, peer.dense_stream));
            CUDA_CHECK(cudaEventRecord(p2p_dma_ev1, peer.dense_stream));
            return;
        }
        kernels::p2p_push(p2p_r0_recv.p, peer.p2p_out.p, bytes,
                          static_cast<unsigned*>(peer.p2p_done.p),
                          static_cast<unsigned*>(p2p_r0_flag.p), peer.dense_stream);
    }

    void p2p_wait_up(bool eager_dma) {
        if (eager_dma) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, p2p_dma_ev1, 0));
            return;
        }
        kernels::p2p_wait(static_cast<unsigned*>(p2p_r0_flag.p), stream);
    }

    // Output-row TP=2 lm_head (verify + MTP draft + perplexity score).
    void head_linear(const B* x, B* out, int kept, const B* peer_x = nullptr,
                     bool peer_prelaunched = false) {
        if (!dense_p2p && !dense_exchange) {
            linear(model.head, x, out, vocab, hidden, kept);
            return;
        }
        constexpr int half_v = vocab / 2;
        for (int off = 0; off < kept; off += kernels::projection_tokens) {
            const int m              = std::min(kernels::projection_tokens, kept - off);
            const std::size_t in_b   = std::size_t(m) * hidden * sizeof(B);
            const std::size_t part_b = std::size_t(m) * half_v * sizeof(B);
            const B* xin             = x + std::int64_t(off) * hidden;
            B* yout                  = out + std::int64_t(off) * vocab;
            B* left                  = m == 1 ? yout : static_cast<B*>(head_left.p);
            if (dense_p2p) {
                Peer& peer = peers[1];
                if (!peer_prelaunched) {
                    if (!peer_x) {
                        kernels::p2p_push(peer.p2p_in.p, xin, in_b,
                                          static_cast<unsigned*>(p2p_r0_done.p),
                                          static_cast<unsigned*>(peer.p2p_flag.p), stream);
                    }
                    {
                        RankBinding bind(device, 1);
                        const B* px = peer_x ? (peer_x + std::int64_t(off) * hidden)
                                             : static_cast<const B*>(peer.p2p_in.p);
                        if (!peer_x) {
                            kernels::p2p_wait(static_cast<unsigned*>(peer.p2p_flag.p),
                                              peer.dense_stream);
                        }
                        peer_linear(peer, model.head_tp[1], px, peer.p2p_out.p, half_v, hidden, m);
                        kernels::p2p_push(p2p_r0_recv.p, peer.p2p_out.p, part_b,
                                          static_cast<unsigned*>(peer.p2p_done.p),
                                          static_cast<unsigned*>(p2p_r0_flag.p), peer.dense_stream);
                    }
                }
                linear(model.head_tp[0], xin, left, half_v, hidden, m);
                kernels::p2p_wait(static_cast<unsigned*>(p2p_r0_flag.p), stream);
                if (m == 1) {
                    CUDA_CHECK(cudaMemcpyAsync(yout + half_v, p2p_r0_recv.p, part_b,
                                               cudaMemcpyDeviceToDevice, stream));
                } else {
                    kernels::concat_halves(yout, left, static_cast<const B*>(p2p_r0_recv.p), half_v,
                                           m, stream);
                }
                continue;
            }
            const std::size_t ds = dense_exchange->send(xin, in_b, stream);
            {
                RankBinding bind(device, 1);
                Peer& peer = peers[1];
                const auto* px =
                    static_cast<const B*>(dense_exchange->receive(1, in_b, ds, peer.dense_stream));
                peer_linear(peer, model.head_tp[1], px, dense_exchange->part(1), half_v, hidden, m);
                dense_exchange->reply(1, part_b, ds, peer.dense_stream);
            }
            linear(model.head_tp[0], xin, left, half_v, hidden, m);
            const auto parts = dense_exchange->collect(part_b, ds, stream);
            if (m == 1) {
                CUDA_CHECK(cudaMemcpyAsync(yout + half_v, parts[0], part_b,
                                           cudaMemcpyDeviceToDevice, stream));
            } else {
                kernels::concat_halves(yout, left, static_cast<const B*>(parts[0]), half_v, m,
                                       stream);
            }
        }
    }

    // The tower's attention: every patch of the image attends all n patches in 16 heads of 128,
    // in the dense flash Op, without a score matrix.
    void vision_attention(B* q, B* k, B* v, B* out, int n) {
        constexpr int d = 128, heads = 16;
        const auto heads_of = [&](B* p) { return Tensor(p, DType::BF16, {d, heads, n}); };
        const Tensor tq = heads_of(q), tk = heads_of(k), tv = heads_of(v);
        Tensor attended = heads_of(out);
        ops::packed_softmax_attention(tq, tk, tv, {d, heads, heads}, 1.f / std::sqrt(float(d)), n,
                                      attended, stream);
    }

    using Block = Model::Vision::Block;

    // A tower block's matrices, in their order in a window slot.
    static std::array<const Matrix*, 7> block_matrices(const Block& b) {
        return {&b.q, &b.k, &b.v, &b.out, &b.gate, &b.up, &b.down};
    }
    static std::array<Matrix*, 7> block_matrices(Block& b) {
        return {&b.q, &b.k, &b.v, &b.out, &b.gate, &b.up, &b.down};
    }

    // A block matrix's bytes in a window slot: 2048 x 2048, or 6144 x 2048 and 2048 x 6144 for the
    // MLP, rounded up to 256.
    static std::size_t slot_bytes(const Matrix& w) {
        return (std::size_t(w.values) / 2048 * (w.coded ? 400 * 8 : 2048 * sizeof(B)) + 255) / 256 *
               256;
    }

    // Block i's matrices in window slot `s`.
    Block staged(int i, int s) const {
        Block block  = model.vision->blocks[i];
        auto* cursor = static_cast<std::byte*>(window->slot[s].p);
        for (Matrix* w : block_matrices(block)) {
            w->data = cursor;
            cursor += slot_bytes(*w);
        }
        return block;
    }

    // Copies block i to slot `s` once the slot's last block has run; the slot's next user waits
    // for `copied`.
    void upload(int i, int s) {
        CUDA_CHECK(cudaStreamWaitEvent(window->copy, window->used[s].event, 0));
        auto* cursor = static_cast<std::byte*>(window->slot[s].p);
        for (const Matrix* w : block_matrices(model.vision->blocks[i])) {
            CUDA_CHECK(cudaMemcpyAsync(
                cursor, w->data, std::size_t(kernels::matrix_bytes(*w, w->values / 2048, 2048)),
                cudaMemcpyHostToDevice, window->copy));
            cursor += slot_bytes(*w);
        }
        CUDA_CHECK(cudaEventRecord(window->copied[s].event, window->copy));
    }

    // The image's embeddings in seq.image: from the cache of encoded images when it holds them,
    // else encoded, and then kept there.
    void encode_image(Sequence& seq, const qwen3_5::VisionItem& item) {
        const int n          = item.grid.height * item.grid.width;
        const auto& payload  = *seq.payloads.at(seq.next_image);
        const auto& cache    = options.embeddings;
        const auto key       = cache.key(item, payload, 0, std::uint64_t(n / 4), hidden);
        const auto elements  = std::size_t(n / 4) * hidden;
        const bool keyed     = cache.cache && key.elements() == elements;
        if (keyed) {
            if (const auto hit = cache.cache->lookup(key); hit && hit.elements == elements) {
                CUDA_CHECK(cudaMemcpyAsync(seq.image.p, hit.span().data(), hit.span().size_bytes(),
                                           cudaMemcpyHostToDevice, stream));
                // The lease keeps the cached rows until the copy has read them.
                CUDA_CHECK(ninfer::wait_for_stream(stream));
                return;
            }
        }
        encode_tower(seq, item);
        if (keyed) {
            (void)cache.cache->capture(key, [&](std::span<std::uint16_t> output) {
                CUDA_CHECK(cudaMemcpyAsync(output.data(), seq.image.p, output.size_bytes(),
                                           cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(ninfer::wait_for_stream(stream));
            });
        }
    }

    void encode_tower(Sequence& seq, const qwen3_5::VisionItem& item) {
        constexpr int h = 2048;
        int n           = item.grid.height * item.grid.width;
        const auto data = seq.payloads.at(seq.next_image)->span();
        if (!model.vision || !n || item.grid.height % 2 || item.grid.width % 2 ||
            data.size() != std::size_t(n) * 588 || std::size_t(n) > 4 * options.image_cells) {
            throw std::invalid_argument("Invalid Mistral 5 image grid");
        }
        auto& tower    = *model.vision;
        const bool lazy_pix = !pixels.p;
        const bool lazy_win = window != nullptr && !window->slot[0].p;
        DeviceBuffer tmp_pixels;
        struct VisionScratchGuard {
            Core* self;
            bool release_win;
            ~VisionScratchGuard() {
                if (!self) { return; }
                (void)ninfer::wait_for_stream(self->stream);
                if (self->window && self->window->copy) {
                    (void)ninfer::wait_for_stream(self->window->copy);
                }
                if (release_win && self->window) {
                    for (auto& slot : self->window->slot) { slot = {}; }
                }
            }
        } guard{lazy_pix || lazy_win ? this : nullptr, lazy_win};
        if (lazy_pix || lazy_win) {
            const std::size_t pix_bytes = std::size_t(n) * 8 * h * sizeof(B);
            const std::size_t win_bytes = lazy_win ? 2 * window->bytes : 0;
            const std::size_t need = pix_bytes + win_bytes + launch_reserve();
            if (delivery && growing) {
                std::size_t free = 0, total = 0;
                CUDA_CHECK(cudaMemGetInfo(&free, &total));
                while (free < need &&
                       delivery->shrink_cache(std::max(need - free, std::size_t(64) << 20)) != 0) {
                    CUDA_CHECK(cudaMemGetInfo(&free, &total));
                }
            }
            if (lazy_pix) { tmp_pixels = DeviceBuffer(pix_bytes); }
            if (lazy_win) {
                for (auto& slot : window->slot) { slot = DeviceBuffer(window->bytes); }
            }
        }
        auto* residual = static_cast<B*>(lazy_pix ? tmp_pixels.p : pixels.p);
        B* x           = residual + n * h;
        B* a           = x + n * h;
        B* b           = a + 3 * n * h;
        CUDA_CHECK(
            cudaMemcpyAsync(x, data.data(), data.size_bytes(), cudaMemcpyHostToDevice, stream));
        linear(tower.patch, x, residual, h, 588, n);
        kernels::vision_norm(residual, nullptr, tower.pre, residual, n, stream);
        B* update           = nullptr;
        const int count     = int(std::size(tower.blocks));
        const bool streamed = window != nullptr;
        if (streamed) { upload(0, 0); }
        for (int i = 0; i < count; ++i) {
            if (streamed) {
                // The next block goes to the other slot while this one computes.
                if (i + 1 < count) { upload(i + 1, 1 - i % 2); }
                CUDA_CHECK(cudaStreamWaitEvent(stream, window->copied[i % 2].event, 0));
            }
            const Block block = streamed ? staged(i, i % 2) : tower.blocks[i];
            kernels::vision_norm(residual, update, block.attention_norm, x, n, stream);
            B* q = a;
            B* k = a + n * h;
            B* v = k + n * h;
            linear(block.q, x, q, h, h, n);
            linear(block.k, x, k, h, h, n);
            linear(block.v, x, v, h, h, n);
            kernels::vision_rope(q, k, n, item.grid.width, stream);
            vision_attention(q, k, v, b, n);
            linear(block.out, b, a, h, h, n);
            kernels::vision_norm(residual, a, block.ffn_norm, x, n, stream);
            linear(block.gate, x, a, 3 * h, h, n);
            linear(block.up, x, b, 3 * h, h, n);
            kernels::vision_activation(a, b, 3 * n * h, stream);
            linear(block.down, a, x, h, 3 * h, n);
            update = x;
            if (streamed) { CUDA_CHECK(cudaEventRecord(window->used[i % 2].event, stream)); }
        }
        kernels::vision_norm(residual, update, tower.norm, b, n, stream);
        kernels::vision_merge(b, x, n, item.grid.width, stream);
        linear(tower.merge, x, a, h, 4 * h, n / 4);
        linear(tower.input, a, b, hidden, h, n / 4);
        kernels::vision_activation(b, nullptr, hidden * (n / 4), stream);
        linear(tower.output, b, static_cast<B*>(seq.image.p), hidden, hidden, n / 4);
        if (lazy_pix || lazy_win) {
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            if (window && window->copy) { CUDA_CHECK(ninfer::wait_for_stream(window->copy)); }
            tmp_pixels = {};
            if (lazy_win && window) {
                for (auto& slot : window->slot) { slot = {}; }
            }
            guard.self = nullptr;
            if (delivery && growing) { delivery->grow_cache(); }
        }
    }

    // Only the cells occupy image embeddings. Row separators and the image end
    // use their normal token vectors, even when a chunk ends in an image.
    bool inject(Sequence& seq, int n, float* residual) {
        const auto from = std::size_t(seq.position), until = from + n;
        bool injected = false;
        bool started  = false;
        while (seq.next_image < seq.items.size()) {
            const auto& item = seq.items[seq.next_image];
            if (item.token_spans.front().begin >= until) { break; }
            // An image wholly before the position the sequence resumes at is in its state.
            if (const auto last = item.token_spans.back();
                !seq.encoded && last.begin + last.count <= from) {
                seq.payloads[seq.next_image++].reset();
                continue;
            }
            if (!seq.encoded) {
                // One event pair per sequence. Read it at the prompt fence, or before
                // another chunk with a new image needs to use the same pair.
                if (!started) {
                    if (seq.timed) {
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                        seq.prior_vision_ms += seq.vision_timer->elapsed_ms();
                    }
                    seq.vision_timer->start();
                    started = true;
                }
                encode_image(seq, item);
                seq.encoded = true;
            }
            std::size_t offset = 0;
            for (auto span : item.token_spans) {
                auto start = std::max(from, span.begin),
                     end   = std::min(until, span.begin + span.count);
                if (start < end) {
                    auto* embeddings =
                        static_cast<B*>(seq.image.p) + (offset + start - span.begin) * hidden;
                    kernels::overlay<G>(residual + (start - from) * 3 * hidden, embeddings,
                                     int(end - start), stream);
                    injected = true;
                }
                offset += span.count;
            }
            const auto last = item.token_spans.back();
            if (last.begin + last.count > until) { break; }
            seq.payloads[seq.next_image++].reset();
            seq.encoded = false;
        }
        if (started) {
            seq.vision_timer->record_stop();
            seq.timed = true;
        }
        return injected;
    }

    struct SymFuse {
        float* streams = nullptr;
        const Connection* conn = nullptr;
        std::array<kernels::Read, 2> reads{};
        int read_count = 0;
    };

    // `at`: the device cell with the rows' first position, one a part; `limit`: the longest context
    // after them.
    void mixer(const Layer& l, Parts parts, const B* x, B* y, B* tmp, int n, const int* at,
               int limit, unsigned* sym_call = nullptr, const SymFuse* r0_fuse = nullptr,
               const SymFuse* r1_fuse = nullptr) {
        // Each sequence's rows advance its own state. One sequence's are the call's n, which may be
        // a chunk of its part.
        const auto each = [&](auto&& advance) {
            if (parts.size() == 1) { return advance(parts.front(), 0, n, at); }
            for (std::size_t i = 0; i < parts.size(); ++i) {
                advance(parts[i], parts[i].first, parts[i].n, at + i);
            }
        };
        std::array<kernels::Projection, kernels::projection_parts> matrices;
        int count    = 0;
        auto project = [&](const Matrix& w, int dim) {
            B* out = tmp;
            tmp += (dim * n + 15) / 16 * 16; // the kernels load 16 bytes at once
            matrices[count++] = {w, out, dim, false};
            return out;
        };
        const auto run_projections = [&] {
            linears(std::span(std::as_const(matrices)).first(count), x, hidden, n);
        };
        if (l.kind == 'M') {
            if (model.delta_tp && (dense_p2p || dense_exchange)) {
                constexpr int h_heads = HalfG::heads, h_q = h_heads * key, h_k = 3 * h_q,
                              h_v = 3 * h_heads * value, h_beta = 3 * h_heads,
                              h_out = h_heads * value;
                const bool use_fp32     = (n <= kernels::projection_tokens) || !tp_prefill_bf16;
                const std::size_t in_b  = std::size_t(n) * hidden * sizeof(B);
                const std::size_t out_b =
                    std::size_t(n) * hidden * (use_fp32 ? sizeof(float) : sizeof(B));
                const bool eager_dma = n > kernels::projection_tokens;
                const bool use_sym   = sym_call != nullptr;
                std::size_t ds       = 0;
                if (dense_p2p) {
                    if (!use_sym) { p2p_send_down(x, in_b, eager_dma); }
                } else {
                    ds = dense_exchange->send(x, in_b, stream);
                }
                {
                    RankBinding bind(device, 1);
                    Peer& peer  = peers[1];
                    const B* px = nullptr;
                    if (dense_p2p) {
                        if (use_sym) {
                            px = static_cast<const B*>(peer.sym_x.p);
                        } else {
                            p2p_wait_down(peer, eager_dma);
                            px = static_cast<const B*>(peer.p2p_in.p);
                        }
                    } else {
                        px = static_cast<const B*>(
                            dense_exchange->receive(1, in_b, ds, peer.dense_stream));
                    }
                    B* ptmp = static_cast<B*>(peer.dense_tmp.p);
                    std::array<kernels::Projection, kernels::projection_parts> pmat;
                    int pcnt = 0;
                    auto pproj = [&](const Matrix& w, int dim) {
                        B* out = ptmp;
                        ptmp += (dim * n + 15) / 16 * 16;
                        pmat[pcnt++] = {w, out, dim, false};
                        return out;
                    };
                    kernels::Delta pd{pproj(l.q_peer, h_q),     pproj(l.k_peer, h_k),
                                      pproj(l.v_peer, h_v),     pproj(l.beta_peer, h_beta),
                                      pproj(l.decay_peer, h_heads), pproj(l.gate_peer, h_out),
                                      ptmp};
                    peer_linears(peer, std::span(std::as_const(pmat)).first(pcnt), px, hidden, n);
                    Layer pl{};
                    pl.q_conv = l.q_conv_peer;
                    pl.k_conv = l.k_conv_peer;
                    pl.v_conv = l.v_conv_peer;
                    pl.a_log  = l.a_log_peer;
                    pl.dt     = l.dt_peer;
                    pl.o_norm = l.o_norm_peer;
                    void* pws = pd.out + std::size_t(n) * h_heads * value;
                    const auto* ptmp_end =
                        static_cast<const std::byte*>(peer.dense_tmp.p) + peer.dense_tmp.bytes;
                    const std::size_t pws_bytes =
                        reinterpret_cast<const std::byte*>(pws) < ptmp_end
                            ? std::size_t(ptmp_end - reinterpret_cast<const std::byte*>(pws))
                            : 0;
                    const bool p_single_wy =
                        parts.size() == 1 && !parts[0].trail.p && n >= 64;
                    if (!p_single_wy && n < kernels::span_tokens &&
                        int(parts.size()) <= kernels::projection_tokens) {
                        kernels::DeltaBatch pb{};
                        each([&](const Part& part, int row, int m, const int*) {
                            const int idx            = pb.count++;
                            const std::uint32_t sidx = std::uint32_t(part.sequence - sequences.data());
                            auto& ps                 = peer.seqs[sidx];
                            auto* pstate             = reinterpret_cast<float*>(
                                static_cast<std::byte*>(ps.recurrence.p) + l.state * half_state_stride);
                            pb.first[idx] = row;
                            pb.n[idx]     = m;
                            pb.state[idx] = pstate;
                            pb.conv[idx]  = reinterpret_cast<B*>(pstate + kernels::state_values<HalfG>);
                            if (part.trail.p) {
                                pb.trail[idx] = {static_cast<std::byte*>(peer.shared_trail.p) +
                                                     part.sequence->trail_offset * ps.recurrence.bytes +
                                                     l.state * half_state_stride,
                                                 ps.recurrence.bytes};
                            }
                        });
                        kernels::delta_batch<HalfG>(pl, pd, pb, n, peer.dense_stream, pws,
                                                    pws_bytes);
                    } else {
                        each([&](const Part& part, int row, int m, const int*) {
                            const std::uint32_t sidx = std::uint32_t(part.sequence - sequences.data());
                            auto& ps                 = peer.seqs[sidx];
                            auto* pstate             = reinterpret_cast<float*>(
                                static_cast<std::byte*>(ps.recurrence.p) + l.state * half_state_stride);
                            auto* pconv = reinterpret_cast<B*>(pstate + kernels::state_values<HalfG>);
                            kernels::Trail pkept;
                            if (part.trail.p) {
                                pkept = {static_cast<std::byte*>(peer.shared_trail.p) +
                                             part.sequence->trail_offset * ps.recurrence.bytes +
                                             l.state * half_state_stride,
                                         ps.recurrence.bytes};
                            }
                            const kernels::Delta prows{
                                pd.q + row * h_q,         pd.k + row * h_k,       pd.v + row * h_v,
                                pd.beta + row * h_beta,   pd.decay + row * h_heads,
                                pd.gate + row * h_out,    pd.out + row * h_out};
                            kernels::delta<HalfG>(pl, prows, pconv, pstate, pws, m, pkept,
                                                  peer.dense_stream, pws_bytes);
                        });
                    }
                    void* pout = dense_p2p ? peer.p2p_out.p : dense_exchange->part(1);
                    peer_linear(peer, l.out_peer, pd.out, pout, hidden, h_out, n, use_fp32);
                    if (dense_p2p) {
                        if (use_sym) {
                            if (r1_fuse) {
                                kernels::p2p_ring2_allreduce_connect<G>(
                                    static_cast<std::uint64_t*>(peer.ring_in.p),
                                    static_cast<std::uint64_t*>(r0_ring_in.p),
                                    static_cast<const float*>(pout), nullptr, r1_fuse->streams,
                                    *r1_fuse->conn, r1_fuse->reads.data(), r1_fuse->read_count, n,
                                    static_cast<const unsigned*>(peer.ring_tag.p), *sym_call,
                                    peer.dense_stream);
                            } else {
                                kernels::p2p_ring2_allreduce_fp32_to_bf16(
                                    static_cast<std::uint64_t*>(peer.ring_in.p),
                                    static_cast<std::uint64_t*>(r0_ring_in.p),
                                    static_cast<const float*>(pout),
                                    static_cast<B*>(peer.sym_y.p), n * hidden,
                                    static_cast<const unsigned*>(peer.ring_tag.p), *sym_call,
                                    peer.dense_stream);
                            }
                        } else {
                            p2p_send_up(peer, out_b, eager_dma);
                        }
                    } else {
                        dense_exchange->reply(1, out_b, ds, peer.dense_stream);
                    }
                }
                kernels::Delta d{project(l.q, h_q),      project(l.k, h_k),
                                 project(l.v, h_v),      project(l.beta, h_beta),
                                 project(l.decay, h_heads), project(l.gate, h_out),
                                 tmp};
                run_projections();
                read_ahead({{l.out, hidden, h_out},
                            {l.up, model.dense_tp ? width / 2 : width},
                            {l.down, hidden, model.dense_tp ? width / 2 : width}});
                void* r0_ws          = d.out + std::size_t(n) * h_heads * value;
                const auto* r0_base  = prompt_scratch ? reinterpret_cast<const std::byte*>(prompt_scratch)
                                                      : static_cast<const std::byte*>(scratch.p);
                const std::size_t r0_total = prompt_scratch ? prompt_scratch_bytes : scratch.bytes;
                const std::size_t r0_tail_guard =
                    (n <= kernels::projection_tokens)
                        ? std::size_t(n) * (routes * (width + latent) + 2 * latent) * sizeof(B)
                        : 0;
                const auto* r0_end = r0_base + (r0_total > r0_tail_guard ? r0_total - r0_tail_guard : 0);
                const std::size_t r0_ws_bytes =
                    reinterpret_cast<const std::byte*>(r0_ws) < r0_end
                        ? std::size_t(r0_end - reinterpret_cast<const std::byte*>(r0_ws))
                        : 0;
                const bool r0_single_wy = parts.size() == 1 && !parts[0].trail.p && n >= 64;
                if (!r0_single_wy && n < kernels::span_tokens &&
                    int(parts.size()) <= kernels::projection_tokens) {
                    kernels::DeltaBatch db{};
                    each([&](const Part& part, int row, int m, const int*) {
                        const int idx = db.count++;
                        auto* state   = reinterpret_cast<float*>(
                            static_cast<std::byte*>(part.sequence->recurrence.p) +
                            l.state * half_state_stride);
                        db.first[idx] = row;
                        db.n[idx]     = m;
                        db.state[idx] = state;
                        db.conv[idx]  = reinterpret_cast<B*>(state + kernels::state_values<HalfG>);
                        if (part.trail.p) {
                            db.trail[idx] = {part.trail.p + l.state * half_state_stride,
                                             part.trail.stride};
                        }
                    });
                    kernels::delta_batch<HalfG>(l, d, db, n, stream, r0_ws, r0_ws_bytes);
                } else {
                    each([&](const Part& part, int row, int m, const int*) {
                        auto* state = reinterpret_cast<float*>(
                            static_cast<std::byte*>(part.sequence->recurrence.p) +
                            l.state * half_state_stride);
                        auto* conv = reinterpret_cast<B*>(state + kernels::state_values<HalfG>);
                        kernels::Trail kept;
                        if (part.trail.p) {
                            kept = {part.trail.p + l.state * half_state_stride, part.trail.stride};
                        }
                        const kernels::Delta rows{
                            d.q + row * h_q,        d.k + row * h_k,        d.v + row * h_v,
                            d.beta + row * h_beta,  d.decay + row * h_heads, d.gate + row * h_out,
                            d.out + row * h_out};
                        kernels::delta<HalfG>(l, rows, conv, state, r0_ws, m, kept, stream,
                                              r0_ws_bytes);
                    });
                }
                if (use_fp32) {
                    auto* y0 = static_cast<float*>(dense_partial_f32.p);
                    linear(l.out, d.out, y0, hidden, h_out, n, true);
                    if (dense_p2p) {
                        if (use_sym) {
                            if (r0_fuse) {
                                kernels::p2p_ring2_allreduce_connect<G>(
                                    static_cast<std::uint64_t*>(r0_ring_in.p),
                                    static_cast<std::uint64_t*>(peers[1].ring_in.p), y0, nullptr,
                                    r0_fuse->streams, *r0_fuse->conn, r0_fuse->reads.data(),
                                    r0_fuse->read_count, n,
                                    static_cast<const unsigned*>(r0_ring_tag.p), (*sym_call)++,
                                    stream);
                            } else {
                                kernels::p2p_ring2_allreduce_fp32_to_bf16(
                                    static_cast<std::uint64_t*>(r0_ring_in.p),
                                    static_cast<std::uint64_t*>(peers[1].ring_in.p), y0, y,
                                    n * hidden, static_cast<const unsigned*>(r0_ring_tag.p),
                                    (*sym_call)++, stream);
                            }
                        } else if (eager_dma) {
                            p2p_wait_up(true);
                            kernels::add_fp32_to_bf16(y, y0,
                                                      static_cast<const float*>(p2p_r0_recv.p),
                                                      std::int64_t(n) * hidden, stream);
                        } else {
                            kernels::p2p_wait_add_fp32_to_bf16(
                                static_cast<unsigned*>(p2p_r0_flag.p), y, y0,
                                static_cast<const float*>(p2p_r0_recv.p), std::int64_t(n) * hidden,
                                stream);
                        }
                    } else {
                        const auto parts = dense_exchange->collect(out_b, ds, stream);
                        kernels::add_fp32_to_bf16(y, y0, static_cast<const float*>(parts[0]),
                                                  std::int64_t(n) * hidden, stream);
                    }
                } else {
                    linear(l.out, d.out, y, hidden, h_out, n, false);
                    if (dense_p2p) {
                        if (eager_dma) {
                            p2p_wait_up(true);
                            kernels::add_bf16(y, static_cast<const B*>(p2p_r0_recv.p),
                                              std::int64_t(n) * hidden, stream);
                        } else {
                            kernels::p2p_wait_add_bf16(static_cast<unsigned*>(p2p_r0_flag.p), y,
                                                       static_cast<const B*>(p2p_r0_recv.p),
                                                       std::int64_t(n) * hidden, stream);
                        }
                    } else {
                        const auto parts = dense_exchange->collect(out_b, ds, stream);
                        kernels::add_bf16(y, static_cast<const B*>(parts[0]),
                                          std::int64_t(n) * hidden, stream);
                    }
                }
                return;
            }
            kernels::Delta d{project(l.q, gdp_q),
                             project(l.k, gdp_k),
                             project(l.v, gdp_v),
                             project(l.beta, gdp_beta),
                             project(l.decay, heads),
                             project(l.gate, gdp_out),
                             tmp};
            run_projections();
            read_ahead({{l.out, hidden, gdp_out}, {l.up, model.dense_tp ? width / 2 : width}, {l.down, hidden, model.dense_tp ? width / 2 : width}});
            void* r0_ws         = d.out + std::size_t(n) * heads * value;
            const auto* r0_base = prompt_scratch ? reinterpret_cast<const std::byte*>(prompt_scratch)
                                                 : static_cast<const std::byte*>(scratch.p);
            const std::size_t r0_total = prompt_scratch ? prompt_scratch_bytes : scratch.bytes;
            const std::size_t r0_tail_guard =
                (n <= kernels::projection_tokens)
                    ? std::size_t(n) * (routes * (width + latent) + 2 * latent) * sizeof(B)
                    : 0;
            const auto* r0_end = r0_base + (r0_total > r0_tail_guard ? r0_total - r0_tail_guard : 0);
            const std::size_t r0_ws_bytes =
                reinterpret_cast<const std::byte*>(r0_ws) < r0_end
                    ? std::size_t(r0_end - reinterpret_cast<const std::byte*>(r0_ws))
                    : 0;
            const bool r0_single_wy = parts.size() == 1 && !parts[0].trail.p && n >= 64;
            if (!r0_single_wy && n < kernels::span_tokens &&
                int(parts.size()) <= kernels::projection_tokens) {
                kernels::DeltaBatch db{};
                each([&](const Part& part, int row, int m, const int*) {
                    const int idx = db.count++;
                    auto* state   = reinterpret_cast<float*>(
                        static_cast<std::byte*>(part.sequence->recurrence.p) +
                        l.state * state_stride);
                    db.first[idx] = row;
                    db.n[idx]     = m;
                    db.state[idx] = state;
                    db.conv[idx]  = reinterpret_cast<B*>(state + kernels::state_values<G>);
                    if (part.trail.p) {
                        db.trail[idx] = {part.trail.p + l.state * state_stride, part.trail.stride};
                    }
                });
                kernels::delta_batch<G>(l, d, db, n, stream, r0_ws, r0_ws_bytes);
            } else {
                each([&](const Part& part, int row, int m, const int*) {
                    auto* state = reinterpret_cast<float*>(
                        static_cast<std::byte*>(part.sequence->recurrence.p) + l.state * state_stride);
                    auto* conv = reinterpret_cast<B*>(state + kernels::state_values<G>);
                    kernels::Trail kept;
                    if (part.trail.p) {
                        kept = {part.trail.p + l.state * state_stride, part.trail.stride};
                    }
                    const kernels::Delta rows{
                        d.q + row * gdp_q,     d.k + row * gdp_k,       d.v + row * gdp_v,
                        d.beta + row * gdp_beta, d.decay + row * heads, d.gate + row * gdp_out,
                        d.out + row * gdp_out};
                    kernels::delta<G>(l, rows, conv, state, r0_ws, m, kept, stream, r0_ws_bytes);
                });
            }
            linear(l.out, d.out, y, hidden, gdp_out, n);
            return;
        }
        kernels::Attention a{};
        a.form             = form(l.state);
        a.round_kv         = !model.mtp || &l != &model.mtp->layer;
        const bool indexed = options.max_context > index_top,
                   selects = indexed && limit > index_top;
        a.q                = project(l.q, attention_width);
        a.k                = project(l.k, 256);
        a.v                = project(l.v, 256);
        if (indexed) { a.idx_k = project(l.idx_k, 128); }
        if (selects) { a.idx_weight = project(l.idx_w, G::index_heads); }
        run_projections();
        read_ahead({{l.out, hidden, attention_width}, {l.up, model.dense_tp ? width / 2 : width}, {l.down, hidden, model.dense_tp ? width / 2 : width}});
        if (indexed) {
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        }
        if (selects) {
            kernels::norm(x, l.idx_norm, l.idx_bias, y, hidden, n, stream);
            a.idx_q = tmp;
            tmp += index_q * n;
            linear(l.idx_q, y, a.idx_q, index_q, hidden, n);
        }
        a.out    = tmp;
        a.scores = static_cast<unsigned*>(scores.p);
        a.top    = static_cast<int*>(top.p);
        tmp += attention_width * n;
        // The partial results of a few tokens; a wide call leaves none.
        auto* results =
            reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(tmp) + 15) / 16 * 16);
        const std::size_t res_used = std::size_t(reinterpret_cast<std::byte*>(results) -
                                                 static_cast<std::byte*>(scratch.p));
        const std::size_t res_need =
            std::size_t(n) * kernels::attention_parts<G> * sizeof(float);
        const bool par_attn = a.form != KvForm::Index && attn_fork_ev != nullptr &&
                              parts.size() >= 2 && parts.size() <= 4 &&
                              n <= kernels::projection_tokens &&
                              (!selects || n <= index_rows) &&
                              (res_used + res_need <= scratch.bytes);
        if (par_attn) {
            CUDA_CHECK(cudaEventRecord(attn_fork_ev, stream));
            const std::size_t sc_stride =
                selects ? std::size_t(kernels::index_stride(limit)) : 0;
            for (std::size_t i = 0; i < parts.size(); ++i) {
                const Part& part = parts[i];
                const int row    = part.first;
                const int m      = part.n;
                cudaStream_t as  = attn_streams[i];
                CUDA_CHECK(cudaStreamWaitEvent(as, attn_fork_ev, 0));
                kernels::Attention rows = a;
                rows.q += row * attention_width, rows.k += row * 256, rows.v += row * 256,
                rows.out += row * attention_width;
                if (indexed) { rows.idx_k += row * 128; }
                if (selects) {
                    rows.idx_weight += row * G::index_heads;
                    rows.idx_q += row * index_q;
                    rows.scores += std::size_t(row) * sc_stride;
                    rows.top += std::size_t(row) * index_top;
                }
                float* my_res = results + std::size_t(row) * kernels::attention_parts<G>;
                kernels::attend<G>(rows, layer_cache(*part.sequence, l.state), at + i, limit,
                                   m, my_res, m, as);
                CUDA_CHECK(cudaEventRecord(attn_join_ev[i], as));
            }
            for (std::size_t i = 0; i < parts.size(); ++i) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, attn_join_ev[i], 0));
            }
        } else {
            each([&](const Part& part, int row, int m, const int* at) {
                kernels::Attention rows = a;
                rows.q += row * attention_width, rows.k += row * 256, rows.v += row * 256,
                rows.out += row * attention_width;
                if (indexed) { rows.idx_k += row * 128; }
                if (selects) { rows.idx_weight += row * G::index_heads, rows.idx_q += row * index_q; }
                if (a.form == KvForm::Index) {
                    const kernels::SealedLists lists{
                        static_cast<int*>(top.p), static_cast<unsigned char*>(masks.p),
                        static_cast<int*>(counts.p), static_cast<int*>(list_positions.p)};
                    kernels::attend_sealed<G>(rows, layer_cache(*part.sequence, l.state),
                                              sealed_view(*part.sequence, l.state, m), at, limit,
                                              index_rows, lists, *sealed_space, m, stream);
                } else {
                    kernels::attend<G>(rows, layer_cache(*part.sequence, l.state), at, limit,
                                       index_rows, results, m, stream);
                }
            });
        }
        linear(l.out, a.out, y, hidden, attention_width, n);
    }

    // A call whose pairs run one by one, in two stages around the transfer of missing experts.
    bool narrow(int n) const { return n * routes <= kernels::grouped_pairs; }

    void route(const Layer& l, const B* in, B* down, int n) {
        auto* ids  = static_cast<int*>(indices.p);
        auto* gate = static_cast<float*>(router.p);
        linears(std::array<kernels::Projection, 2>{{{l.router, gate, experts, true},
                                                    {l.compress, down, latent, false}}},
                in, hidden, n);
        const bool biased = delivery && options.expert_route_bias != 0.0F &&
                            (!prompting || options.expert_route_bias_prompts);
        const bool fuse_local = !ranges.empty();
        const int* id_map     = place.p ? static_cast<const int*>(place.p) +
                                              std::size_t(l.bank) * experts
                                        : nullptr;
        kernels::route<G>(gate, l.bias, ids, static_cast<float*>(weights.p), n, routes, stream,
                          biased ? delivery->route_bias(std::size_t(l.bank), options.expert_route_bias)
                                 : ExpertRouteBias{},
                          fuse_local ? static_cast<int*>(local.p) : nullptr, 0,
                          fuse_local ? int(ranges[0].second) : 0, id_map);
        const int* held = ids;
        if (!ranges.empty()) {
            if (!dense_p2p) { send_experts(l, down, ids, n); }
            held = static_cast<int*>(local.p);
        }
        if (delivery && !delivery->fully_resident()) {
            const ExpertDelivery::Input input{down, CpuExperts::input_bytes(latent, n)};
            call = delivery->begin(l.bank, held, n * routes, stream,
                                   cpu_experts && narrow(n)
                                       ? std::span(&input, 1)
                                       : std::span<const ExpertDelivery::Input>());
        } else {
            call = {};
        }
    }

    // The product rows of a call's pairs whose experts `from` holds (`count` of them, which `ids`
    // number): a narrow call's in two stages around the transfer of the missing experts.
    void held_products(const Layer& l, ExpertDelivery& from, const ExpertDelivery::Call& c,
                       std::size_t rank, int count, const int* ids, const B* x, B* intermediate,
                       B* products, void* workspace, int n, cudaStream_t on) {
        Layer copy = l;
        if (copy.w1_qpn) { copy.w1_ep_scales = rank_w1_ep_scales(rank, copy.bank); }
        const auto table = from.tables(copy.bank);
        if (from.fully_resident()) {
            if (narrow(n)) {
                kernels::narrow_experts<G>(copy, table, count, ids, x, intermediate, products,
                                           workspace, n, routes, on);
            } else {
                kernels::expert_products<G>(copy, table, count, ids, x, intermediate, products,
                                            workspace, n, routes, on, fast_experts);
            }
            return;
        }
        if (narrow(n)) {
            kernels::narrow_experts<G>(copy, table, count, c.cached_ids, x, intermediate, products,
                                       workspace, n, routes, on);
            from.await(on);
            kernels::narrow_experts<G>(copy, table, count, c.missing_ids, x, intermediate, products,
                                       workspace, n, routes, on);
        } else {
            from.await(on);
            kernels::expert_products<G>(copy, table, count, ids, x, intermediate, products,
                                        workspace, n, routes, on, fast_experts);
        }
    }

    // Rank 0's half of a call's exchange (routed_experts() collects it): the call's latent rows
    // and routes go to every other device, which computes the rows of its experts' pairs on its
    // own stream and replies with them.
    void send_experts(const Layer& l, const B* down, const int* ids, int n) {
        const std::size_t pairs = std::size_t(n) * routes, rows = n * latent * sizeof(B);
        auto* in                = static_cast<std::byte*>(pack.p);
        CUDA_CHECK(cudaMemcpyAsync(in, down, rows, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(in + rows, ids, pairs * sizeof(int), cudaMemcpyDeviceToDevice,
                                   stream));
        const std::size_t bytes = input_bytes(n);
        slot                    = exchange->send(pack.p, bytes, stream);
        for (std::size_t r = 1; r < peers.size(); ++r) {
            RankBinding bind(device, r);
            Peer& peer  = peers[r];
            auto* input = static_cast<std::byte*>(exchange->receive(r, bytes, slot, peer.stream));
            auto* mine  = static_cast<int*>(peer.local.p);
            const auto [first, last] = ranges[r];
            ops::gguf::moe_local_experts(reinterpret_cast<const int*>(input + rows), int(pairs),
                                         int(first), int(last), mine, peer.stream);
            if (!peer.delivery) {
                // Its piece of the banks on its own device.
                Layer piece        = l;
                piece.w1           = model.pieces[r][std::size_t(l.bank)].w1;
                piece.w2           = model.pieces[r][std::size_t(l.bank)].w2;
                piece.w1_ep_scales = model.pieces[r][std::size_t(l.bank)].w1_ep_scales;
                kernels::expert_products<G>(piece, nullptr, int(last - first), mine,
                                         reinterpret_cast<const B*>(input),
                                         static_cast<B*>(peer.intermediate.p),
                                         static_cast<B*>(exchange->part(r)), peer.workspace.p, n,
                                         routes, peer.stream, fast_experts);
                exchange->reply(r, pairs * latent * sizeof(B), slot, peer.stream);
                continue;
            }
            const auto c = peer.delivery->begin(l.bank, mine, std::uint32_t(pairs), peer.stream);
            held_products(l, *peer.delivery, c, r, int(last - first), mine,
                          reinterpret_cast<const B*>(input), static_cast<B*>(peer.intermediate.p),
                          static_cast<B*>(exchange->part(r)), peer.workspace.p, n, peer.stream);
            exchange->reply(r, pairs * latent * sizeof(B), slot, peer.stream);
        }
    }

    void feed_forward(const Layer& l, const B* x, B* y, B* tmp, int n,
                      unsigned* sym_call = nullptr, const B* extra_r0 = nullptr,
                      cudaEvent_t extra_wait_ev = nullptr, const SymFuse* r0_fuse = nullptr,
                      const SymFuse* r1_fuse = nullptr) {
        const int dim = l.kind == '-' ? G::mlp : width;
        if (!dense_p2p && !dense_exchange) {
            linear(l.up, x, tmp, dim, hidden, n, false, true);
            linear(l.down, tmp, y, hidden, dim, n);
            return;
        }
        const int half             = dim / 2;
        const bool use_fp32        = (n <= kernels::projection_tokens) || !tp_prefill_bf16;
        const std::size_t in_bytes = std::size_t(n) * hidden * sizeof(B);
        const std::size_t out_b =
            std::size_t(n) * hidden * (use_fp32 ? sizeof(float) : sizeof(B));
        const bool eager_dma = n > kernels::projection_tokens;
        const bool use_sym   = sym_call != nullptr;
        std::size_t ds       = 0;
        if (dense_p2p) {
            if (!use_sym) { p2p_send_down(x, in_bytes, eager_dma); }
        } else {
            ds = dense_exchange->send(x, in_bytes, stream);
        }
        {
            RankBinding bind(device, 1);
            Peer& peer  = peers[1];
            const B* px = nullptr;
            if (dense_p2p) {
                if (use_sym) {
                    px = static_cast<const B*>(peer.sym_x.p);
                } else {
                    p2p_wait_down(peer, eager_dma);
                    px = static_cast<const B*>(peer.p2p_in.p);
                }
            } else {
                px = static_cast<const B*>(
                    dense_exchange->receive(1, in_bytes, ds, peer.dense_stream));
            }
            auto* ptmp = static_cast<B*>(peer.dense_tmp.p);
            peer_linear(peer, l.up_peer, px, ptmp, half, hidden, n, false, true);
            void* pout = dense_p2p ? peer.p2p_out.p : dense_exchange->part(1);
            peer_linear(peer, l.down_peer, ptmp, pout, hidden, half, n, use_fp32);
            if (dense_p2p) {
                if (use_sym) {
                    if (r1_fuse) {
                        kernels::p2p_ring2_allreduce_connect<G>(
                            static_cast<std::uint64_t*>(peer.ring_in.p),
                            static_cast<std::uint64_t*>(r0_ring_in.p),
                            static_cast<const float*>(pout), nullptr, r1_fuse->streams,
                            *r1_fuse->conn, r1_fuse->reads.data(), r1_fuse->read_count, n,
                            static_cast<const unsigned*>(peer.ring_tag.p), *sym_call,
                            peer.dense_stream);
                    } else {
                        kernels::p2p_ring2_allreduce_fp32_to_bf16(
                            static_cast<std::uint64_t*>(peer.ring_in.p),
                            static_cast<std::uint64_t*>(r0_ring_in.p),
                            static_cast<const float*>(pout), static_cast<B*>(peer.sym_y.p),
                            n * hidden, static_cast<const unsigned*>(peer.ring_tag.p), *sym_call,
                            peer.dense_stream);
                    }
                } else {
                    p2p_send_up(peer, out_b, eager_dma);
                }
            } else {
                dense_exchange->reply(1, out_b, ds, peer.dense_stream);
            }
        }
        linear(l.up, x, tmp, half, hidden, n, false, true);
        if (use_fp32) {
            auto* y0 = static_cast<float*>(dense_partial_f32.p);
            linear(l.down, tmp, y0, hidden, half, n, true);
            if (dense_p2p) {
                if (use_sym) {
                    if (extra_wait_ev) {
                        CUDA_CHECK(cudaStreamWaitEvent(stream, extra_wait_ev, 0));
                    }
                    if (r0_fuse) {
                        kernels::p2p_ring2_allreduce_connect<G>(
                            static_cast<std::uint64_t*>(r0_ring_in.p),
                            static_cast<std::uint64_t*>(peers[1].ring_in.p), y0, extra_r0,
                            r0_fuse->streams, *r0_fuse->conn, r0_fuse->reads.data(),
                            r0_fuse->read_count, n, static_cast<const unsigned*>(r0_ring_tag.p),
                            (*sym_call)++, stream);
                    } else {
                        kernels::p2p_ring2_allreduce_fp32_to_bf16(
                            static_cast<std::uint64_t*>(r0_ring_in.p),
                            static_cast<std::uint64_t*>(peers[1].ring_in.p), y0, y, n * hidden,
                            static_cast<const unsigned*>(r0_ring_tag.p), (*sym_call)++, stream,
                            extra_r0);
                    }
                } else if (eager_dma) {
                    p2p_wait_up(true);
                    kernels::add_fp32_to_bf16(y, y0, static_cast<const float*>(p2p_r0_recv.p),
                                              std::int64_t(n) * hidden, stream);
                } else {
                    kernels::p2p_wait_add_fp32_to_bf16(static_cast<unsigned*>(p2p_r0_flag.p), y, y0,
                                                       static_cast<const float*>(p2p_r0_recv.p),
                                                       std::int64_t(n) * hidden, stream);
                }
            } else {
                const auto parts = dense_exchange->collect(out_b, ds, stream);
                kernels::add_fp32_to_bf16(y, y0, static_cast<const float*>(parts[0]),
                                          std::int64_t(n) * hidden, stream);
            }
        } else {
            linear(l.down, tmp, y, hidden, half, n, false);
            if (dense_p2p) {
                if (eager_dma) {
                    p2p_wait_up(true);
                    kernels::add_bf16(y, static_cast<const B*>(p2p_r0_recv.p),
                                      std::int64_t(n) * hidden, stream);
                } else {
                    kernels::p2p_wait_add_bf16(static_cast<unsigned*>(p2p_r0_flag.p), y,
                                               static_cast<const B*>(p2p_r0_recv.p),
                                               std::int64_t(n) * hidden, stream);
                }
            } else {
                const auto parts = dense_exchange->collect(out_b, ds, stream);
                kernels::add_bf16(y, static_cast<const B*>(parts[0]), std::int64_t(n) * hidden,
                                  stream);
            }
        }
    }

    // Fused TP=2 shared FFN + local-combine routed MoE in a single P2P round-trip:
    // Cuts MoE return bytes 5-10x (n*768 instead of n*10*768) and eliminates 2 P2P barriers/layer.
    void ffn_and_routed_p2p(const Layer& l, B* x, B* y, const B* down, B* routed, B* tmp, int n) {
        const int half             = width / 2;
        const bool use_fp32        = (n <= kernels::projection_tokens) || !tp_prefill_bf16;
        const bool eager_dma       = n > kernels::projection_tokens;
        const std::size_t pairs    = std::size_t(n) * routes;
        const std::size_t x_b      = std::size_t(n) * hidden * sizeof(B);
        const std::size_t down_b   = std::size_t(n) * latent * sizeof(B);
        const std::size_t ids_raw  = pairs * sizeof(int);
        const std::size_t wt_raw   = pairs * sizeof(float);
        const std::size_t ids_b    = (ids_raw + 15) / 16 * 16;
        const std::size_t wt_b     = (wt_raw + 15) / 16 * 16;
        const std::size_t in_b     = x_b + down_b + ids_b + wt_b;
        const std::size_t y_b      = std::size_t(n) * hidden * (use_fp32 ? sizeof(float) : sizeof(B));
        const std::size_t z_b      = std::size_t(n) * latent * (use_fp32 ? sizeof(float) : sizeof(B));
        const std::size_t out_b    = y_b + z_b;
        const auto* share          = static_cast<const float*>(weights.p);
        const auto* ids            = static_cast<const int*>(indices.p);

        if (eager_dma) {
            auto* pin = static_cast<std::byte*>(peers[1].p2p_in.p);
            const int d0 = device.rank(0).device, d1 = device.rank(1).device;
            CUDA_CHECK(cudaEventRecord(p2p_x_ready_ev, stream));
            CUDA_CHECK(cudaStreamWaitEvent(p2p_dma_down_stream, p2p_x_ready_ev, 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(pin, d1, x, d0, x_b, p2p_dma_down_stream));
            CUDA_CHECK(cudaEventRecord(p2p_x_dma_ev, p2p_dma_down_stream));
            CUDA_CHECK(cudaMemcpyPeerAsync(pin + x_b, d1, down, d0, down_b, p2p_dma_down_stream));
            CUDA_CHECK(cudaMemcpyPeerAsync(pin + x_b + down_b, d1, ids, d0, ids_raw, p2p_dma_down_stream));
            CUDA_CHECK(cudaMemcpyPeerAsync(pin + x_b + down_b + ids_b, d1, share, d0, wt_raw, p2p_dma_down_stream));
            CUDA_CHECK(cudaEventRecord(p2p_rest_dma_ev, p2p_dma_down_stream));
        } else {
            Peer& peer = peers[1];
            kernels::p2p_push_fused_down(peer.p2p_in.p, x, x_b, down, down_b, ids, ids_b, share,
                                         wt_b, static_cast<unsigned*>(p2p_r0_done.p),
                                         static_cast<unsigned*>(peer.p2p_flag.p), stream);
        }

        {
            RankBinding bind(device, 1);
            Peer& peer = peers[1];
            auto* pin        = static_cast<std::byte*>(peer.p2p_in.p);
            auto* pout       = static_cast<std::byte*>(peer.p2p_out.p);
            const B* px      = reinterpret_cast<const B*>(pin);
            const B* pd      = reinterpret_cast<const B*>(pin + x_b);
            const int* pids  = reinterpret_cast<const int*>(pin + x_b + down_b);
            const float* pwt = reinterpret_cast<const float*>(pin + x_b + down_b + ids_b);
            auto* mine               = static_cast<int*>(peer.local.p);
            const auto [first, last] = ranges[1];
            if (eager_dma) {
                CUDA_CHECK(cudaStreamWaitEvent(peer.dense_stream, p2p_x_dma_ev, 0));
            } else {
                p2p_wait_down(peer, false);
            }
            B* ptmp = static_cast<B*>(peer.dense_tmp.p);
            peer_linear(peer, l.up_peer, px, ptmp, half, hidden, n, false, true);
            peer_linear(peer, l.down_peer, ptmp, pout, hidden, half, n, use_fp32);
            if (eager_dma) {
                // Overlap Rank 1 y1 (24 MiB) copy-engine DMA up with Rank 1 MoE compute
                CUDA_CHECK(cudaEventRecord(peer.p2p_y1_ready_ev, peer.dense_stream));
                CUDA_CHECK(cudaStreamWaitEvent(peer.p2p_dma_up_stream, peer.p2p_y1_ready_ev, 0));
                CUDA_CHECK(cudaMemcpyPeerAsync(p2p_r0_recv.p, device.rank(0).device, pout,
                                               device.rank(1).device, y_b, peer.p2p_dma_up_stream));
                CUDA_CHECK(cudaEventRecord(peer.p2p_y1_dma_ev, peer.p2p_dma_up_stream));
                CUDA_CHECK(cudaStreamWaitEvent(peer.stream, p2p_rest_dma_ev, 0));
            }
            ops::gguf::moe_local_experts(pids, int(pairs), int(first), int(last), mine,
                                         peer.stream);
            ExpertDelivery::Call pc{};
            if (peer.delivery && !peer.delivery->fully_resident()) {
                pc = peer.delivery->begin(l.bank, mine, std::uint32_t(pairs), peer.stream);
            }
            auto* raw_prod = static_cast<B*>(peer.moe_products.p);
            if (!peer.delivery) {
                Layer piece        = l;
                piece.w1           = model.pieces[1][std::size_t(l.bank)].w1;
                piece.w2           = model.pieces[1][std::size_t(l.bank)].w2;
                piece.w1_ep_scales = model.pieces[1][std::size_t(l.bank)].w1_ep_scales;
                kernels::expert_products<G>(piece, nullptr, int(last - first), mine, pd,
                                            static_cast<B*>(peer.intermediate.p), raw_prod,
                                            peer.workspace.p, n, routes, peer.stream, fast_experts);
            } else {
                held_products(l, *peer.delivery, pc, 1, int(last - first), mine, pd,
                              static_cast<B*>(peer.intermediate.p), raw_prod, peer.workspace.p, n,
                              peer.stream);
            }
            kernels::combine_local<G>(raw_prod, pwt, mine, pout + y_b, use_fp32, n, routes,
                                      peer.stream);
            if (eager_dma) {
                CUDA_CHECK(cudaEventRecord(peer.p2p_z1_ready_ev, peer.stream));
                CUDA_CHECK(cudaStreamWaitEvent(peer.p2p_dma_up_stream, peer.p2p_z1_ready_ev, 0));
                CUDA_CHECK(cudaMemcpyPeerAsync(static_cast<std::byte*>(p2p_r0_recv.p) + y_b,
                                               device.rank(0).device, pout + y_b,
                                               device.rank(1).device, z_b, peer.p2p_dma_up_stream));
                CUDA_CHECK(cudaEventRecord(peer.p2p_z1_dma_ev, peer.p2p_dma_up_stream));
            } else {
                p2p_send_up(peer, out_b, false);
            }
        }

        // Rank 0 FFN + Rank 0 local routed experts in parallel with Rank 1
        auto* y0 = static_cast<float*>(dense_partial_f32.p);
        linear(l.up, x, tmp, half, hidden, n, false, true);
        linear(l.down, tmp, use_fp32 ? static_cast<void*>(y0) : static_cast<void*>(y), hidden, half,
               n, use_fp32);

        B* products0 = tmp + n * routes * width;
        if (!delivery) {
            kernels::expert_products<G>(l, nullptr, int(ranges[0].second),
                                        static_cast<const int*>(local.p), down, tmp, products0,
                                        routing.p, n, routes, stream, fast_experts);
        } else {
            held_products(l, *delivery, call, 0, int(ranges[0].second),
                          static_cast<const int*>(local.p), down, tmp, products0, routing.p, n,
                          stream);
        }

        if (use_fp32) {
            if (eager_dma) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, peers[1].p2p_y1_dma_ev, 0));
                kernels::add_fp32_to_bf16(y, y0, static_cast<const float*>(p2p_r0_recv.p),
                                          std::int64_t(n) * hidden, stream);
            } else {
                kernels::p2p_wait_add_fp32_to_bf16(static_cast<unsigned*>(p2p_r0_flag.p), y, y0,
                                                   static_cast<const float*>(p2p_r0_recv.p),
                                                   std::int64_t(n) * hidden, stream);
            }
        } else {
            if (eager_dma) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, peers[1].p2p_y1_dma_ev, 0));
                kernels::add_bf16(y, static_cast<const B*>(p2p_r0_recv.p),
                                  std::int64_t(n) * hidden, stream);
            } else {
                kernels::p2p_wait_add_bf16(static_cast<unsigned*>(p2p_r0_flag.p), y,
                                           static_cast<const B*>(p2p_r0_recv.p),
                                           std::int64_t(n) * hidden, stream);
            }
        }
        if (eager_dma) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, peers[1].p2p_z1_dma_ev, 0));
        }
        const void* z1 = static_cast<const std::byte*>(p2p_r0_recv.p) + y_b;
        kernels::combine_add_norm<G>(l, products0, share, static_cast<const int*>(local.p), z1,
                                     use_fp32, x, n, routes, stream);
        linear(l.expand, x, routed, hidden, latent, n);
    }

    // Local-combine P2P routed experts for decode (10x smaller return, zero pack D2D, zero gather_rows).
    void routed_experts_sym_p2p(const Layer& l, const B* down, B* routed, B* tmp, int n) {
        const auto* share       = static_cast<const float*>(weights.p);
        const auto* ids         = static_cast<const int*>(indices.p);
        const std::size_t pairs = std::size_t(n) * routes;
        const std::size_t down_b = std::size_t(n) * latent * sizeof(B);
        const std::size_t ids_b  = (pairs * sizeof(int) + 15) / 16 * 16;
        const std::size_t wt_b   = (pairs * sizeof(float) + 15) / 16 * 16;
        const std::size_t z_b    = std::size_t(n) * latent * sizeof(float);
        Peer& peer0              = peers[1];
        kernels::p2p_push_fused_down(peer0.p2p_in.p, nullptr, 0, down, down_b, ids, ids_b, share,
                                     wt_b, static_cast<unsigned*>(p2p_r0_done.p),
                                     static_cast<unsigned*>(peer0.p2p_flag.p), stream);
        {
            RankBinding bind(device, 1);
            Peer& peer = peers[1];
            p2p_wait_down(peer, false);
            auto* pin        = static_cast<std::byte*>(peer.p2p_in.p);
            const B* pd      = reinterpret_cast<const B*>(pin);
            const int* pids  = reinterpret_cast<const int*>(pin + down_b);
            const float* pwt = reinterpret_cast<const float*>(pin + down_b + ids_b);
            auto* mine       = static_cast<int*>(peer.local.p);
            const auto [first, last] = ranges[1];
            ops::gguf::moe_local_experts(pids, int(pairs), int(first), int(last), mine, peer.stream);
            auto* raw_prod = static_cast<B*>(peer.moe_products.p);
            if (!peer.delivery) {
                Layer piece        = l;
                piece.w1           = model.pieces[1][std::size_t(l.bank)].w1;
                piece.w2           = model.pieces[1][std::size_t(l.bank)].w2;
                piece.w1_ep_scales = model.pieces[1][std::size_t(l.bank)].w1_ep_scales;
                kernels::expert_products<G>(piece, nullptr, int(last - first), mine, pd,
                                            static_cast<B*>(peer.intermediate.p), raw_prod,
                                            peer.workspace.p, n, routes, peer.stream, fast_experts);
            } else {
                const ExpertDelivery::Call pc =
                    peer.delivery->fully_resident()
                        ? ExpertDelivery::Call{}
                        : peer.delivery->begin(l.bank, mine, std::uint32_t(pairs), peer.stream);
                held_products(l, *peer.delivery, pc, 1, int(last - first), mine, pd,
                              static_cast<B*>(peer.intermediate.p), raw_prod, peer.workspace.p, n,
                              peer.stream);
            }
            kernels::combine_local_p2p_push<G>(raw_prod, pwt, mine, p2p_r0_recv.p,
                                               static_cast<unsigned*>(peer.p2p_done.p),
                                               static_cast<unsigned*>(p2p_r0_flag.p), n, routes,
                                               peer.stream);
        }
        B* products0 = tmp + n * routes * width;
        if (!delivery) {
            kernels::expert_products<G>(l, nullptr, int(ranges[0].second),
                                        static_cast<const int*>(local.p), down, tmp, products0,
                                        routing.p, n, routes, stream, fast_experts);
        } else {
            held_products(l, *delivery, call, 0, int(ranges[0].second),
                          static_cast<const int*>(local.p), down, tmp, products0, routing.p, n,
                          stream);
        }
        if (call.cpu && delivery) {
            kernels::take_rows<G>(call.products, products0, call.cached_ids, call.missing_ids,
                                  call.cpu, n, routes, stream);
        }
        p2p_wait_up(false);
        // Safe to write normalized latent sum into tmp (disjoint from products0) so x stays intact
        kernels::combine_add_norm<G>(l, products0, share, static_cast<const int*>(local.p),
                                     p2p_r0_recv.p, true, tmp, n, routes, stream);
        linear(l.expand, tmp, routed, hidden, latent, n);
    }

    // Async parallel routed MoE overlapped with mixer() on Rank 0 sym_moe_stream & Rank 1 moe_stream.
    void launch_routed_async(const Layer& l, const B* down, B* routed, int n) {
        const auto* share        = static_cast<const float*>(weights.p);
        const auto* ids          = static_cast<const int*>(indices.p);
        const std::size_t pairs  = std::size_t(n) * routes;
        const std::size_t down_b = std::size_t(n) * latent * sizeof(B);
        const std::size_t ids_b  = (pairs * sizeof(int) + 15) / 16 * 16;
        const std::size_t wt_b   = (pairs * sizeof(float) + 15) / 16 * 16;
        B* end                   = static_cast<B*>(scratch.p) + scratch.bytes / sizeof(B) / 16 * 16;
        B* moe_tmp               = end - std::size_t(n) * routes * (width + latent);
        B* products0             = moe_tmp + std::size_t(n) * routes * width;
        CUDA_CHECK(cudaEventRecord(sym_moe_fork_ev, stream));
        CUDA_CHECK(cudaStreamWaitEvent(sym_moe_stream, sym_moe_fork_ev, 0));
        Peer& peer0 = peers[1];
        kernels::p2p_push_fused_down(peer0.p2p_in.p, nullptr, 0, down, down_b, ids, ids_b, share,
                                     wt_b, static_cast<unsigned*>(p2p_r0_done.p),
                                     static_cast<unsigned*>(peer0.p2p_flag.p), sym_moe_stream);
        {
            RankBinding bind(device, 1);
            Peer& peer = peers[1];
            if (peer.moe_start_ev) {
                CUDA_CHECK(cudaEventRecord(peer.moe_start_ev, peer.dense_stream));
                CUDA_CHECK(cudaStreamWaitEvent(peer.moe_stream, peer.moe_start_ev, 0));
            }
            const auto [first, last] = ranges[1];
            auto* mine               = static_cast<int*>(peer.local.p);
            kernels::p2p_wait(static_cast<unsigned*>(peer.p2p_flag.p), peer.moe_stream);
            auto* pin        = static_cast<std::byte*>(peer.p2p_in.p);
            const B* pd      = reinterpret_cast<const B*>(pin);
            const int* pids  = reinterpret_cast<const int*>(pin + down_b);
            const float* pwt = reinterpret_cast<const float*>(pin + down_b + ids_b);
            ops::gguf::moe_local_experts(pids, int(pairs), int(first), int(last), mine,
                                         peer.moe_stream);
            auto* raw_prod = static_cast<B*>(peer.moe_products.p);
            if (!peer.delivery) {
                Layer piece        = l;
                piece.w1           = model.pieces[1][std::size_t(l.bank)].w1;
                piece.w2           = model.pieces[1][std::size_t(l.bank)].w2;
                piece.w1_ep_scales = model.pieces[1][std::size_t(l.bank)].w1_ep_scales;
                kernels::expert_products<G>(piece, nullptr, int(last - first), mine, pd,
                                            static_cast<B*>(peer.intermediate.p), raw_prod,
                                            peer.workspace.p, n, routes, peer.moe_stream,
                                            fast_experts);
            } else {
                held_products(l, *peer.delivery, ExpertDelivery::Call{}, 1, int(last - first), mine,
                              pd, static_cast<B*>(peer.intermediate.p), raw_prod, peer.workspace.p,
                              n, peer.moe_stream);
            }
            kernels::combine_local_p2p_push<G>(raw_prod, pwt, mine, p2p_r0_recv.p,
                                               static_cast<unsigned*>(peer.p2p_done.p),
                                               static_cast<unsigned*>(p2p_r0_flag.p), n, routes,
                                               peer.moe_stream);
        }
        if (!delivery) {
            kernels::expert_products<G>(l, nullptr, int(ranges[0].second),
                                        static_cast<const int*>(local.p), down, moe_tmp, products0,
                                        routing.p, n, routes, sym_moe_stream, fast_experts);
        } else {
            held_products(l, *delivery, call, 0, int(ranges[0].second),
                          static_cast<const int*>(local.p), down, moe_tmp, products0, routing.p, n,
                          sym_moe_stream);
        }
        if (call.cpu && delivery) {
            kernels::take_rows<G>(call.products, products0, call.cached_ids, call.missing_ids,
                                  call.cpu, n, routes, sym_moe_stream);
        }
        kernels::p2p_wait(static_cast<unsigned*>(p2p_r0_flag.p), sym_moe_stream);
        kernels::combine_add_norm<G>(l, products0, share, static_cast<const int*>(local.p),
                                     p2p_r0_recv.p, true, moe_tmp, n, routes, sym_moe_stream);
        const kernels::Projection exp_proj{l.expand, routed, hidden, false};
        kernels::project(&exp_proj, 1, moe_tmp, latent, n, sym_moe_stream);
        CUDA_CHECK(cudaEventRecord(sym_moe_join_ev, sym_moe_stream));
    }

    // The routed experts after route(): `sum` takes their latent sum.
    void routed_experts(const Layer& l, const B* down, B* sum, B* routed, B* tmp, int n) {
        const auto* share = static_cast<const float*>(weights.p);
        const auto* ids   = static_cast<const int*>(indices.p);
        B* products       = tmp + n * routes * width;
        if (!delivery && ranges.empty()) {
            kernels::moe<G>(l, nullptr, ids, share, down, tmp, products, sum, routing.p, n, routes,
                            stream, fast_experts);
        } else {
            const bool p2p_exp   = dense_p2p && !ranges.empty() && peers.size() == 2;
            const bool eager_dma = n > kernels::projection_tokens;
            if (p2p_exp) {
                const std::size_t pairs = std::size_t(n) * routes;
                const std::size_t rows  = std::size_t(n) * latent * sizeof(B);
                const std::size_t in_b  = (input_bytes(n) + 15) / 16 * 16;
                const std::size_t out_b = pairs * latent * sizeof(B);
                auto* in                = static_cast<std::byte*>(pack.p);
                CUDA_CHECK(cudaMemcpyAsync(in, down, rows, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(in + rows, ids, pairs * sizeof(int),
                                           cudaMemcpyDeviceToDevice, stream));
                p2p_send_down(pack.p, in_b, eager_dma);
                {
                    RankBinding bind(device, 1);
                    Peer& peer = peers[1];
                    p2p_wait_down(peer, eager_dma);
                    auto* input              = static_cast<std::byte*>(peer.p2p_in.p);
                    auto* mine               = static_cast<int*>(peer.local.p);
                    const auto [first, last] = ranges[1];
                    ops::gguf::moe_local_experts(reinterpret_cast<const int*>(input + rows),
                                                 int(pairs), int(first), int(last), mine,
                                                 peer.stream);
                    if (!peer.delivery) {
                        Layer piece        = l;
                        piece.w1           = model.pieces[1][std::size_t(l.bank)].w1;
                        piece.w2           = model.pieces[1][std::size_t(l.bank)].w2;
                        piece.w1_ep_scales = model.pieces[1][std::size_t(l.bank)].w1_ep_scales;
                        kernels::expert_products<G>(
                            piece, nullptr, int(last - first), mine,
                            reinterpret_cast<const B*>(input),
                            static_cast<B*>(peer.intermediate.p), static_cast<B*>(peer.p2p_out.p),
                            peer.workspace.p, n, routes, peer.stream, fast_experts);
                    } else {
                        const ExpertDelivery::Call c =
                            peer.delivery->fully_resident()
                                ? ExpertDelivery::Call{}
                                : peer.delivery->begin(l.bank, mine, std::uint32_t(pairs),
                                                       peer.stream);
                        held_products(l, *peer.delivery, c, 1, int(last - first), mine,
                                      reinterpret_cast<const B*>(input),
                                      static_cast<B*>(peer.intermediate.p),
                                      static_cast<B*>(peer.p2p_out.p), peer.workspace.p, n,
                                      peer.stream);
                    }
                    p2p_send_up(peer, out_b, eager_dma);
                }
            }
            if (!delivery) {
                // Rank 0's piece of the banks (the layer's own w1 and w2).
                kernels::expert_products<G>(l, nullptr, int(ranges[0].second),
                                         static_cast<const int*>(local.p), down, tmp, products,
                                         routing.p, n, routes, stream, fast_experts);
            } else {
                // A narrow call's experts at hand run while the others arrive or the CPU computes
                // them.
                held_products(l, *delivery, call, 0,
                              ranges.empty() ? experts : int(ranges[0].second),
                              ranges.empty() ? ids : static_cast<const int*>(local.p), down, tmp,
                              products, routing.p, n, stream);
            }
            if (call.cpu && delivery) {
                kernels::take_rows<G>(call.products, products, call.cached_ids, call.missing_ids,
                                      call.cpu, n, routes, stream);
            }
            if (p2p_exp) {
                p2p_wait_up(eager_dma);
                kernels::gather_rows<G>(static_cast<const B*>(p2p_r0_recv.p), products, ids,
                                        int(ranges[1].first), int(ranges[1].second), n, routes,
                                        stream);
            } else if (!ranges.empty()) {
                const auto parts =
                    exchange->collect(std::size_t(n) * routes * latent * sizeof(B), slot, stream);
                for (std::size_t r = 1; r < peers.size(); ++r) {
                    kernels::gather_rows<G>(static_cast<const B*>(parts[r - 1]), products, ids,
                                            int(ranges[r].first), int(ranges[r].second), n, routes,
                                            stream);
                }
            }
            kernels::combine<G>(l, products, share, sum, n, routes, stream);
        }
        linear(l.expand, sum, routed, hidden, latent, n);
    }

    // The routed branch of a narrow call, from its input `routed`: on the side stream, beside the
    // layer's mixer and shared MLP, until join(). Both read the layer's input and neither reads the
    // other. Its buffers lie at the end of `scratch`, past what the others take of a narrow call.
    void fork_experts(const Layer& l, B* routed, int n) {
        B* end  = static_cast<B*>(scratch.p) + scratch.bytes / sizeof(B) / 16 * 16;
        B* tmp  = end - n * routes * (width + latent);
        B* sum  = tmp - n * latent;
        B* down = sum - n * latent;
        CUDA_CHECK(cudaEventRecord(forked.event, stream));
        CUDA_CHECK(cudaStreamWaitEvent(side.stream, forked.event, 0));
        std::swap(stream, side.stream);
        route(l, routed, down, n);
        routed_experts(l, down, sum, routed, tmp, n);
        std::swap(stream, side.stream);
    }

    void join_experts() {
        CUDA_CHECK(cudaEventRecord(joined.event, side.stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, joined.event, 0));
    }

    // Their projections must not take cuBLAS, whose handle runs on one stream.
    bool forks(int n) const { return side.stream && n <= kernels::projection_tokens; }

    // Only the MTP block's keys, values and index keys survive a target pass.
    // The target token at p pairs with the previous hidden state in cell p-1.
    void advance_draft(Sequence& seq, const int* ids, const int* at, B* current, B* tmp, int n,
                       bool image) {
        auto& d     = *model.mtp;
        auto& l     = d.layer;
        auto* prior = last_hidden(seq);
        kernels::draft_input<G>(image ? nullptr : ids, image ? image_input.p : model.embedding, prior,
                             current, d.norm_e, d.norm_h, tmp, n, stream);
        CUDA_CHECK(cudaMemcpyAsync(prior, current + (n - 1) * hidden, hidden * sizeof(B),
                                   cudaMemcpyDeviceToDevice, stream));
        B* projected = tmp + 2 * n * hidden;
        linear(d.linear, tmp, projected, hidden, 2 * hidden, n);
        kernels::residual_norm<G>(projected, nullptr, nullptr, l.mixer.norm, nullptr, tmp, n, stream);
        kernels::Attention a{};
        a.form     = KvForm::Bf16;
        a.round_kv = false;
        a.k        = projected;
        a.v      = a.k + n * 256;
        linear(l.k, tmp, a.k, 256, hidden, n);
        linear(l.v, tmp, a.v, 256, hidden, n);
        if (options.max_context > index_top) {
            a.idx_k = a.v + n * 256;
            linear(l.idx_k, tmp, a.idx_k, 128, hidden, n);
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        }
        kernels::draft_cache<G>(a, layer_cache(seq, l.state), at, n, stream);
    }

    // Batched advance_draft across all active sequences in a decode/verify batch: runs ONE
    // batched d.linear (37.7 MB read once instead of c times) and ONE fused linears({k,v,idx_k}).
    void advance_draft_batch(Parts parts, const int* ids, const int* at, B* current, B* tmp, int m,
                             bool image) {
        const auto& d = *model.mtp;
        const auto& l = d.layer;
        B* tmp_in     = tmp;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            const Part& part = parts[i];
            const int from   = part.first;
            const int count  = parts.size() == 1 ? m : part.n;
            auto* prior      = last_hidden(*part.sequence);
            kernels::draft_input<G>(image ? nullptr : (ids + from),
                                    image ? image_input.p : model.embedding, prior,
                                    current + std::int64_t(from) * hidden, d.norm_e, d.norm_h,
                                    tmp_in + std::int64_t(from) * (2 * hidden), count, stream);
            CUDA_CHECK(cudaMemcpyAsync(prior, current + std::int64_t(from + count - 1) * hidden,
                                       hidden * sizeof(B), cudaMemcpyDeviceToDevice, stream));
        }
        B* projected = tmp_in + std::int64_t(m) * (2 * hidden);
        B* normed    = projected + std::int64_t(m) * hidden;
        linear(d.linear, tmp_in, projected, hidden, 2 * hidden, m);
        kernels::residual_norm<G>(projected, nullptr, nullptr, l.mixer.norm, nullptr, normed, m,
                                  stream);
        B* k_all           = projected;
        B* v_all           = k_all + ((std::int64_t(m) * 256 + 15) / 16 * 16);
        B* idxk_all        = v_all + ((std::int64_t(m) * 256 + 15) / 16 * 16);
        const bool indexed = options.max_context > index_top;
        if (indexed) {
            const std::array<kernels::Projection, 3> projs{{{l.k, k_all, 256, false},
                                                            {l.v, v_all, 256, false},
                                                            {l.idx_k, idxk_all, 128, false}}};
            linears(projs, normed, hidden, m);
            kernels::norm(idxk_all, l.idx_k_norm, l.idx_k_bias, idxk_all, 128, m, stream);
        } else {
            const std::array<kernels::Projection, 2> projs{
                {{l.k, k_all, 256, false}, {l.v, v_all, 256, false}}};
            linears(projs, normed, hidden, m);
        }
        for (std::size_t i = 0; i < parts.size(); ++i) {
            const Part& part = parts[i];
            const int from   = part.first;
            const int count  = parts.size() == 1 ? m : part.n;
            kernels::Attention a{};
            a.form     = KvForm::Bf16;
            a.round_kv = false;
            a.k        = k_all + std::int64_t(from) * 256;
            a.v        = v_all + std::int64_t(from) * 256;
            if (indexed) { a.idx_k = idxk_all + std::int64_t(from) * 128; }
            kernels::draft_cache<G>(a, layer_cache(*part.sequence, l.state), at + i, count, stream);
        }
    }

    // Draft step j of `seq`, whose position is in cell j; `limit` is the context after it.
    void draft_step(Sequence& seq, int j, int limit) {
        const auto& d   = *model.mtp;
        const auto& l   = d.layer;
        B* x            = static_cast<B*>(scratch.p);
        B* y            = x + hidden;
        B* routed       = y + hidden;
        B* sum          = routed + hidden;
        B* down         = sum + hidden;
        B* tmp          = down + latent;
        const int* at   = static_cast<int*>(position.p) + j;
        auto* ids       = static_cast<int*>(draft_ids.p);
        auto* state     = static_cast<B*>(draft_state.p);
        fork_dense_p2p();
        const Part part = {&seq, 0, 1, {}};
        kernels::draft_input<G>(ids + j, model.embedding, j ? state : last_hidden(seq), nullptr,
                             d.norm_e, d.norm_h, tmp, 1, stream);
        linear(d.linear, tmp, sum, hidden, 2 * hidden, 1);
        const bool forked = forks(1);
        const auto routes = [&] {
            if (forked) {
                fork_experts(l, routed, 1);
            } else {
                route(l, routed, down, 1);
            }
        };
        // Nano's routed experts take the block's normed input (its shortcut), Flash's the FFN's.
        const bool draft_async_moe =
            G::mtp_shortcut && !forked && dense_p2p && !ranges.empty() && peers.size() == 2 &&
            sym_moe_stream && peers[1].moe_stream &&
            (!peers[1].delivery || peers[1].delivery->fully_resident());
        if constexpr (G::mtp_shortcut) {
            kernels::residual_norm<G>(sum, nullptr, nullptr, l.pre_norm, nullptr, routed, 1, stream);
            routes();
            if (draft_async_moe) { launch_routed_async(l, down, routed, 1); }
        }
        kernels::residual_norm<G>(sum, nullptr, nullptr, l.mixer.norm, nullptr, x, 1, stream);
        mixer(l, Parts(&part, 1), x, y, tmp, 1, at, limit);
        if (draft_async_moe) {
            {
                RankBinding bind(device, 1);
                CUDA_CHECK(cudaEventRecord(peers[1].moe_sync_ev, peers[1].moe_stream));
                CUDA_CHECK(cudaStreamWaitEvent(peers[1].dense_stream, peers[1].moe_sync_ev, 0));
            }
            CUDA_CHECK(cudaStreamWaitEvent(stream, sym_moe_join_ev, 0));
        }
        kernels::residual_norm<G>(sum, y, nullptr, l.ffn.norm, sum, x, 1, stream);
        if constexpr (!G::mtp_shortcut) {
            CUDA_CHECK(cudaMemcpyAsync(routed, x, hidden * sizeof(B), cudaMemcpyDeviceToDevice,
                                       stream));
            routes();
        }
        feed_forward(l, x, y, tmp, 1);
        if (draft_async_moe) {
            // already completed in parallel with mixer()
        } else if (forked) {
            join_experts();
        } else if (dense_p2p && !ranges.empty() && peers.size() == 2) {
            routed_experts_sym_p2p(l, down, routed, tmp, 1);
        } else {
            routed_experts(l, down, x, routed, tmp, 1);
        }
        kernels::residual_norm<G>(sum, y, routed, d.norm, nullptr, state, 1, stream);
        draft_head_argmax(state, ids + j + 1, static_cast<float*>(draft_probs.p) + j, 1);
        join_dense_p2p();
    }

    // Distributed exact two-half argmax + logprob for TP=2 proposal/head (16 B/token over P2P).
    void draft_head_argmax(const B* state, std::int32_t* out_ids, float* out_logprobs, int n) {
        const auto& d = *model.mtp;
        if (!d.head || !d.head_peer || !dense_p2p) {
            draft_head_linear(state, static_cast<B*>(logits.p), n);
            Tensor head(logits.p, DType::BF16, {vocab, n});
            Tensor token(out_ids, DType::I32, {n}), logprob(out_logprobs, DType::FP32, {n});
            auto scope = head_space->scope();
            ops::argmax_logprobs(head, nullptr, vocab, token, logprob, *head_space, stream);
            return;
        }
        constexpr int half_v    = vocab / 2;
        const std::size_t in_b  = std::size_t(n) * hidden * sizeof(B);
        const std::size_t tile_b =
            std::size_t(kernels::kHalfArgmaxTiles) * std::size_t(n) * sizeof(kernels::HalfArgmax);
        Peer& peer = peers[1];
        kernels::p2p_push(peer.p2p_in.p, state, in_b, static_cast<unsigned*>(p2p_r0_done.p),
                          static_cast<unsigned*>(peer.p2p_flag.p), stream);
        {
            RankBinding bind(device, 1);
            kernels::p2p_wait(static_cast<unsigned*>(peer.p2p_flag.p), peer.dense_stream);
            {
                auto pscope = peer.head_space->scope();
                Tensor pdst(peer.p2p_out.p, DType::BF16, {half_v, n});
                ops::linear(Tensor(peer.p2p_in.p, DType::BF16, {hidden, n}), *d.head_peer, pdst,
                            ops::LinearPolicy::AllowA8, *peer.head_space, peer.dense_stream);
            }
            {
                auto pscope = peer.head_space->scope();
                void* ptiles = peer.head_space->alloc_bytes(tile_b, 256).data;
                kernels::half_argmax_push_p2p(
                    static_cast<const B*>(peer.p2p_out.p), half_v, n, half_v, ptiles,
                    p2p_r0_recv.p, static_cast<unsigned*>(peer.p2p_done.p),
                    static_cast<unsigned*>(p2p_r0_flag.p), peer.dense_stream);
            }
        }
        {
            auto scope = head_space->scope();
            Tensor ldst(logits.p, DType::BF16, {half_v, n});
            ops::linear(Tensor(const_cast<B*>(state), DType::BF16, {hidden, n}), *d.head, ldst,
                        ops::LinearPolicy::AllowA8, *head_space, stream);
        }
        {
            auto scope = head_space->scope();
            void* ltiles = head_space->alloc_bytes(tile_b, 256).data;
            kernels::half_argmax_wait_merge(
                static_cast<const B*>(logits.p), half_v, n, ltiles, p2p_r0_recv.p,
                static_cast<unsigned*>(p2p_r0_flag.p), out_ids, out_logprobs, stream);
        }
    }

    void draft_head_linear(const B* state, B* out, int n) {
        const auto& d = *model.mtp;
        if (!d.head) {
            head_linear(state, out, n);
            return;
        }
        if (!d.head_peer || !dense_p2p) {
            auto scope = head_space->scope();
            Tensor dst(out, DType::BF16, {vocab, n});
            ops::linear(Tensor(const_cast<B*>(state), DType::BF16, {hidden, n}), *d.head, dst,
                        ops::LinearPolicy::AllowA8, *head_space, stream);
            return;
        }
        constexpr int half_v     = vocab / 2;
        const std::size_t in_b   = std::size_t(n) * hidden * sizeof(B);
        const std::size_t part_b = std::size_t(n) * half_v * sizeof(B);
        B* left                  = n == 1 ? out : static_cast<B*>(head_left.p);
        Peer& peer               = peers[1];
        kernels::p2p_push(peer.p2p_in.p, state, in_b, static_cast<unsigned*>(p2p_r0_done.p),
                          static_cast<unsigned*>(peer.p2p_flag.p), stream);
        {
            RankBinding bind(device, 1);
            kernels::p2p_wait(static_cast<unsigned*>(peer.p2p_flag.p), peer.dense_stream);
            auto pscope = peer.head_space->scope();
            Tensor pdst(peer.p2p_out.p, DType::BF16, {half_v, n});
            ops::linear(Tensor(peer.p2p_in.p, DType::BF16, {hidden, n}), *d.head_peer, pdst,
                        ops::LinearPolicy::AllowA8, *peer.head_space, peer.dense_stream);
            kernels::p2p_push(p2p_r0_recv.p, peer.p2p_out.p, part_b,
                              static_cast<unsigned*>(peer.p2p_done.p),
                              static_cast<unsigned*>(p2p_r0_flag.p), peer.dense_stream);
        }
        {
            auto scope = head_space->scope();
            Tensor ldst(left, DType::BF16, {half_v, n});
            ops::linear(Tensor(const_cast<B*>(state), DType::BF16, {hidden, n}), *d.head, ldst,
                        ops::LinearPolicy::AllowA8, *head_space, stream);
        }
        kernels::p2p_wait(static_cast<unsigned*>(p2p_r0_flag.p), stream);
        if (n == 1) {
            CUDA_CHECK(cudaMemcpyAsync(out + half_v, p2p_r0_recv.p, part_b,
                                       cudaMemcpyDeviceToDevice, stream));
        } else {
            kernels::concat_halves(out, left, static_cast<const B*>(p2p_r0_recv.p), half_v, n,
                                   stream);
        }
    }

    // Batched draft step j across `n` concurrent sequences (2 <= n <= projection_tokens).
    void draft_step_batch(Parts parts, int n, int j, int limit) {
        const auto& d = *model.mtp;
        const auto& l = d.layer;
        B* x          = static_cast<B*>(scratch.p);
        B* y          = x + n * hidden;
        B* routed     = y + n * hidden;
        B* sum        = routed + n * hidden;
        B* down       = sum + n * hidden;
        B* tmp        = down + n * latent;
        const int* at = static_cast<int*>(position.p) + j * n;
        auto* ids     = static_cast<int*>(draft_ids.p);
        auto* state   = static_cast<B*>(draft_state.p);
        fork_dense_p2p();
        kernels::draft_input<G>(ids + j * n, model.embedding, nullptr, state, d.norm_e, d.norm_h,
                                tmp, n, stream);
        linear(d.linear, tmp, sum, hidden, 2 * hidden, n);
        const bool forked = forks(n);
        const auto routes = [&] {
            if (forked) {
                fork_experts(l, routed, n);
            } else {
                route(l, routed, down, n);
            }
        };
        const bool draft_async_moe =
            G::mtp_shortcut && !forked && dense_p2p && !ranges.empty() && peers.size() == 2 &&
            sym_moe_stream && peers[1].moe_stream &&
            (!peers[1].delivery || peers[1].delivery->fully_resident());
        if constexpr (G::mtp_shortcut) {
            kernels::residual_norm<G>(sum, nullptr, nullptr, l.pre_norm, nullptr, routed, n, stream);
            routes();
            if (draft_async_moe) { launch_routed_async(l, down, routed, n); }
        }
        kernels::residual_norm<G>(sum, nullptr, nullptr, l.mixer.norm, nullptr, x, n, stream);
        mixer(l, parts, x, y, tmp, n, at, limit);
        if (draft_async_moe) {
            {
                RankBinding bind(device, 1);
                CUDA_CHECK(cudaEventRecord(peers[1].moe_sync_ev, peers[1].moe_stream));
                CUDA_CHECK(cudaStreamWaitEvent(peers[1].dense_stream, peers[1].moe_sync_ev, 0));
            }
            CUDA_CHECK(cudaStreamWaitEvent(stream, sym_moe_join_ev, 0));
        }
        kernels::residual_norm<G>(sum, y, nullptr, l.ffn.norm, sum, x, n, stream);
        if constexpr (!G::mtp_shortcut) {
            CUDA_CHECK(cudaMemcpyAsync(routed, x, std::size_t(n) * hidden * sizeof(B),
                                       cudaMemcpyDeviceToDevice, stream));
            routes();
        }
        feed_forward(l, x, y, tmp, n);
        if (draft_async_moe) {
            // already completed in parallel with mixer()
        } else if (forked) {
            join_experts();
        } else if (dense_p2p && !ranges.empty() && peers.size() == 2) {
            routed_experts_sym_p2p(l, down, routed, tmp, n);
        } else {
            routed_experts(l, down, x, routed, tmp, n);
        }
        kernels::residual_norm<G>(sum, y, routed, d.norm, nullptr, state, n, stream);
        draft_head_argmax(state, ids + (j + 1) * n, static_cast<float*>(draft_probs.p) + j * n, n);
        join_dense_p2p();
    }

    void propose_batch(Indices slots, Tokens anchors, int steps, int* result, float* confidence,
                       float floor) {
        const int b = int(slots.size());
        std::array<Part, kernels::projection_tokens> parts{};
        for (int i = 0; i < b; ++i) {
            auto& seq = sequences.at(slots[i]);
            back(seq, seq.position + std::uint32_t(steps));
            parts[i] = {&seq, i, 1, {}};
            CUDA_CHECK(cudaMemcpyAsync(static_cast<B*>(draft_state.p) + std::size_t(i) * hidden,
                                       last_hidden(seq), hidden * sizeof(B),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        std::vector<int> at(std::size_t(steps) * b);
        for (int j = 0; j < steps; ++j) {
            for (int i = 0; i < b; ++i) {
                at[std::size_t(j) * b + i] = int(sequences.at(slots[i]).position) - 1 + j;
            }
        }
        auto* ids = static_cast<int*>(draft_ids.p);
        CUDA_CHECK(
            cudaMemcpyAsync(ids, anchors.data(), sizeof(int) * b, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(position.p, at.data(), sizeof(int) * at.size(),
                                   cudaMemcpyHostToDevice, stream));
        const bool can_graph = options.cuda_graphs && b >= 2 && b <= 4;
        std::uint64_t base_key = (std::uint64_t(b) << 24) | (residency_bits() << 32);
        if (can_graph) {
            for (int i = 0; i < b; ++i) {
                base_key |= std::uint64_t(slots[i] & 0xFu) << (i * 4);
            }
        }
        constexpr std::size_t kMaxDraftB = kernels::projection_tokens;
        auto* token                      = static_cast<int*>(drafted->data());
        auto* log = static_cast<float*>(drafted->data()) + options.mtp_tokens * kMaxDraftB;
        std::fill_n(result, std::size_t(steps) * b, 0);
        std::fill_n(confidence, std::size_t(steps) * b, 0.0F);
        std::vector<bool> open(std::size_t(b), true);
        int read = 0;
        for (int j = 0; j < steps; ++j) {
            bool launched_graph = false;
            if (can_graph) {
                const std::uint64_t gkey = base_key | (std::uint64_t(j & 0xFFu) << 16);
                auto it = draft_batch_graphs.find(gkey);
                if (it == draft_batch_graphs.end() && draft_batch_graphs.size() < 64 && ensure_graph_room()) {
                    CUDA_CHECK(ninfer::wait_for_stream(stream));
                    DecodeGraphDefinition def;
                    def.capture(stream, [&] {
                        draft_step_batch(Parts(parts).first(b), b, j, int(options.max_context));
                    });
                    DecodeGraphExecutable exec;
                    exec.instantiate(def);
                    exec.upload(stream);
                    it = draft_batch_graphs.emplace(gkey, std::move(exec)).first;
                }
                if (it != draft_batch_graphs.end()) {
                    it->second.launch(stream);
                    launched_graph = true;
                }
            }
            if (!launched_graph) {
                int limit = 0;
                for (int i = 0; i < b; ++i) { limit = std::max(limit, at[std::size_t(j) * b + i] + 1); }
                draft_step_batch(Parts(parts).first(b), b, j, limit);
            }
            if (floor <= 0.0F && j + 1 < steps) { continue; }
            const std::size_t first = std::size_t(read) * b, count = std::size_t(j + 1 - read) * b;
            CUDA_CHECK(cudaMemcpyAsync(token + first, ids + b + first, sizeof(int) * count,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(log + first, static_cast<float*>(draft_probs.p) + first,
                                       sizeof(float) * count, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            for (; read <= j; ++read) {
                for (int i = 0; i < b; ++i) {
                    const float p             = std::exp(log[read * b + i]);
                    result[i * steps + read]     = token[read * b + i];
                    confidence[i * steps + read] = p;
                    open[i]                      = open[i] && p > floor;
                }
            }
            if (floor > 0.0F && std::ranges::find(open, true) == open.end()) { break; }
        }
    }

    void propose(std::uint32_t slot, int anchor, int steps, int* result, float* confidence,
                 float floor) {
        auto& seq = sequences.at(slot);
        back(seq, seq.position + std::uint32_t(steps));
        std::array<int, kSpanChunks> at{};
        for (int j = 0; j < steps; ++j) { at[j] = int(seq.position) - 1 + j; }
        auto* ids = static_cast<int*>(draft_ids.p);
        CUDA_CHECK(cudaMemcpyAsync(ids, &anchor, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(position.p, at.data(), sizeof(at), cudaMemcpyHostToDevice, stream));
        auto* token = static_cast<int*>(drafted->data());
        auto* log   = static_cast<float*>(drafted->data()) + options.mtp_tokens;
        std::fill_n(result, steps, 0);
        std::fill_n(confidence, steps, 0.0F);
        int read = 0;
        for (int j = 0; j < steps; ++j) {
            if (slot == 0 && graphs_valid() && std::size_t(j) < draft_graphs.size()) {
                draft_graphs[j].launch(stream);
            } else if (options.cuda_graphs && std::size_t(j) < options.mtp_tokens) {
                const std::uint32_t dkey =
                    (static_cast<std::uint32_t>(residency_bits()) << 12) |
                    ((slot & 0xFU) << 8) | static_cast<std::uint32_t>(j & 0xFF);
                auto it = draft_slot_graphs.find(dkey);
                if (it == draft_slot_graphs.end() && draft_slot_graphs.size() < 32U && ensure_graph_room()) {
                    CUDA_CHECK(ninfer::wait_for_stream(stream));
                    DecodeGraphDefinition def;
                    def.capture(stream, [&] {
                        draft_step(seq, j, int(options.max_context));
                    });
                    DecodeGraphExecutable exec;
                    exec.instantiate(def);
                    exec.upload(stream);
                    it = draft_slot_graphs.emplace(dkey, std::move(exec)).first;
                }
                if (it != draft_slot_graphs.end()) {
                    it->second.launch(stream);
                } else {
                    draft_step(seq, j, at[j] + 1);
                }
            } else {
                draft_step(seq, j, at[j] + 1);
            }
            if (floor <= 0.0F && j + 1 < steps) { continue; }
            const int count = j + 1 - read;
            CUDA_CHECK(cudaMemcpyAsync(token + read, ids + 1 + read, sizeof(int) * count,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(log + read, static_cast<float*>(draft_probs.p) + read,
                                       sizeof(float) * count, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            bool stop = false;
            for (; read <= j; ++read) {
                const float p    = std::exp(log[read]);
                result[read]     = token[read];
                confidence[read] = p;
                if (floor > 0.0F && p <= floor) { stop = true; }
            }
            if (stop) { break; }
        }
    }

    // `n` tokens that end at position `limit`; the last `rows` of them leave logits from `first`.
    // Images arrive one chunk at a time (inject()).
    void run(Parts parts, int n, int limit, int rows, int first) {
        const int chunk = std::min(n, int(options.prefill_chunk));
        auto* residual  = span_rows ? span_rows : static_cast<float*>(streams.p);
        auto* ids       = static_cast<int*>(tokens.p);
        auto* at        = static_cast<int*>(position.p);
        auto* x         = prompt_scratch ? prompt_scratch : static_cast<B*>(scratch.p);
        B* y            = x + chunk * hidden;
        B* routed       = y + chunk * hidden;
        B* down         = routed + chunk * hidden;
        B* tmp          = down + chunk * latent;
        fork_dense_p2p();
        kernels::embed<G>(ids, model.embedding, residual, n, stream);
        const bool image = model.vision && parts.size() == 1 && n == chunk &&
                           inject(*parts.front().sequence, n, residual);
        if (image && model.mtp) {
            kernels::save_embeddings<G>(residual, static_cast<B*>(image_input.p), n, stream);
        }
        const bool forked = forks(n);
        // Beside the forked experts a verification's kernels leave the memory nothing to read ahead
        // with: two drafts on an RTX PRO 6000 ran 202 tok/s with it and 206 without.
        reads_ahead      = ahead && n <= (forked ? 1 : ahead->columns());
        // A layer's last write waits for the next layer's reads and runs in their kernel, when the
        // call takes the layers in one chunk; a chunked call writes at each layer's end.
        const bool sym_active = sym_ring && n <= kernels::projection_tokens && !image && !prompting;
        unsigned sym_call     = 0;
        kernels::Write peer_pending = {};
        if (sym_active) {
            kernels::p2p_ring_next_tag(static_cast<unsigned*>(r0_ring_tag.p), stream);
            RankBinding bind(device, 1);
            Peer& peer = peers[1];
            kernels::p2p_ring_next_tag(static_cast<unsigned*>(peer.ring_tag.p), peer.dense_stream);
            kernels::embed<G>(static_cast<const int*>(peer.sym_tokens.p), model.embedding,
                              static_cast<float*>(peer.sym_streams.p), n, peer.dense_stream);
        }
        const bool carries     = n == chunk;
        kernels::Write pending = {};
        const auto connect     = [&](float* residual, std::initializer_list<kernels::Read> reads,
                                 int n) {
            kernels::connect<G>(residual, pending, reads, n, stream);
            pending = {};
        };
        const auto peer_connect = [&](std::initializer_list<kernels::Read> reads, int m) {
            RankBinding bind(device, 1);
            Peer& peer = peers[1];
            kernels::connect<G>(static_cast<float*>(peer.sym_streams.p), peer_pending, reads, m,
                                peer.dense_stream);
            peer_pending = {};
        };
        bool sym_preconnected = false;
        const auto layer = [&](std::size_t li, const Layer& l, float* residual, const int* at,
                               int n, int limit) {
            if (l.kind == 'M') {
                const int div = model.delta_tp ? 2 : 1;
                read_ahead({{l.q, gdp_q / div}, {l.k, gdp_k / div}, {l.v, gdp_v / div},
                            {l.gate, gdp_out / div}});
            } else if (l.kind != '-') {
                read_ahead({{l.q, attention_width}, {l.k, 256}, {l.v, 256}});
            }
            const kernels::Read mixer_input{l.mixer.read, l.mixer.norm, x},
                ffn_input{l.ffn.read, l.ffn.norm, x};
            if (sym_active) {
                Peer& peer = peers[1];
                const auto& pc = peer.sym_conns[li];
                B* px = static_cast<B*>(peer.sym_x.p);
                B* py = static_cast<B*>(peer.sym_y.p);
                B* pr = static_cast<B*>(peer.sym_routed.p);
                auto* pstreams = static_cast<float*>(peer.sym_streams.p);
                const kernels::Read pmix{pc.first.read, pc.first.norm, px},
                    pffn{pc.second.read, pc.second.norm, px};
                const auto make_next_fuses = [&](std::size_t nli, const Connection* r0_conn,
                                                 const Connection* r1_conn, SymFuse& r0f,
                                                 SymFuse& r1f) {
                    const Layer& nl  = model.layers[nli];
                    const auto& npc  = peer.sym_conns[nli];
                    const kernels::Read n_in =
                        nl.kind != '-' ? kernels::Read{nl.mixer.read, nl.mixer.norm, x}
                                       : kernels::Read{nl.ffn.read, nl.ffn.norm, x};
                    r0f.streams = residual;
                    r0f.conn    = r0_conn;
                    if (nl.bank >= 0) {
                        r0f.reads      = {{{nl.shortcut, nl.pre_norm, routed}, n_in}};
                        r0f.read_count = 2;
                    } else {
                        r0f.reads      = {{n_in, {}}};
                        r0f.read_count = 1;
                    }
                    r1f.streams = pstreams;
                    r1f.conn    = r1_conn;
                    if (nl.kind == 'M') {
                        r1f.reads      = {{{npc.first.read, npc.first.norm, px}, {}}};
                        r1f.read_count = 1;
                    } else if (nl.kind == '-') {
                        r1f.reads      = {{{npc.second.read, npc.second.norm, px}, {}}};
                        r1f.read_count = 1;
                    } else {
                        r1f.read_count = 0;
                    }
                };
                const bool async_moe =
                    l.bank >= 0 && l.kind != '-' && !forked && !ranges.empty() && sym_moe_stream &&
                    peer.moe_stream && (!peer.delivery || peer.delivery->fully_resident());
                bool async_moe_launched = false;
                if (!sym_preconnected) {
                    if (l.kind == 'M') {
                        peer_connect({pmix}, n);
                    } else if (l.kind == '-') {
                        peer_connect({pffn}, n);
                    } else {
                        if (peer_pending.connection) { peer_connect({}, n); }
                    }
                    if (l.bank >= 0) {
                        connect(residual,
                                {{l.shortcut, l.pre_norm, routed},
                                 l.kind != '-' ? mixer_input : ffn_input},
                                n);
                    } else {
                        connect(residual, {l.kind != '-' ? mixer_input : ffn_input}, n);
                    }
                } else {
                    sym_preconnected = false;
                }
                if (l.bank >= 0) {
                    if (forked) {
                        fork_experts(l, routed, n);
                    } else {
                        route(l, routed, down, n);
                        if (async_moe) {
                            launch_routed_async(l, down, routed, n);
                            async_moe_launched = true;
                        }
                    }
                }
                constexpr bool can_fuse = (G::hidden % 3 == 0);
                if (l.kind == 'M') {
                    if (can_fuse && l.bank >= 0) {
                        SymFuse r0f{residual, &l.mixer, {{ffn_input, {}}}, 1};
                        SymFuse r1f{pstreams, &pc.first, {{pffn, {}}}, 1};
                        mixer(l, parts, x, y, tmp, n, at, limit, &sym_call, &r0f, &r1f);
                        pending      = {};
                        peer_pending = {};
                    } else if (can_fuse && l.bank < 0 && li + 1 < model.layers.size()) {
                        SymFuse r0f{}, r1f{};
                        make_next_fuses(li + 1, &l.mixer, &pc.first, r0f, r1f);
                        mixer(l, parts, x, y, tmp, n, at, limit, &sym_call, &r0f, &r1f);
                        pending          = {};
                        peer_pending     = {};
                        sym_preconnected = true;
                    } else {
                        mixer(l, parts, x, y, tmp, n, at, limit, &sym_call);
                        pending      = {&l.mixer, y, nullptr};
                        peer_pending = {&pc.first, py, nullptr};
                        if (l.bank >= 0) {
                            connect(residual, {ffn_input}, n);
                            peer_connect({pffn}, n);
                        }
                    }
                } else if (l.kind != '-') {
                    mixer(l, parts, x, y, tmp, n, at, limit);
                    const unsigned cid = sym_call++;
                    kernels::p2p_ring2_bcast_send_bf16(
                        static_cast<std::uint64_t*>(peer.ring_in.p), y, n * hidden,
                        static_cast<const unsigned*>(r0_ring_tag.p), cid, stream);
                    {
                        RankBinding bind(device, 1);
                        kernels::p2p_ring2_bcast_recv_bf16(
                            static_cast<std::uint64_t*>(peer.ring_in.p), py, n * hidden,
                            static_cast<const unsigned*>(peer.ring_tag.p), cid, peer.dense_stream);
                    }
                    pending      = {&l.mixer, y, nullptr};
                    peer_pending = {&pc.first, py, nullptr};
                    if (l.bank >= 0) {
                        connect(residual, {ffn_input}, n);
                        peer_connect({pffn}, n);
                    }
                }
                if (l.kind == '-' || l.bank >= 0) {
                    const B* extra_r0         = nullptr;
                    cudaEvent_t extra_wait_ev = nullptr;
                    if (async_moe_launched) {
                        extra_r0      = routed;
                        extra_wait_ev = sym_moe_join_ev;
                    } else if (l.bank >= 0 && !forked && !ranges.empty()) {
                        routed_experts_sym_p2p(l, down, routed, tmp, n);
                        extra_r0 = routed;
                    }
                    const bool fuse_ffn = can_fuse && (l.kind == '-' || extra_r0 != nullptr) &&
                                          li + 1 < model.layers.size();
                    if (fuse_ffn) {
                        SymFuse r0f{}, r1f{};
                        make_next_fuses(li + 1, &l.ffn, &pc.second, r0f, r1f);
                        feed_forward(l, x, y, tmp, n, &sym_call, extra_r0, extra_wait_ev, &r0f,
                                     &r1f);
                        pending          = {};
                        peer_pending     = {};
                        sym_preconnected = true;
                    } else {
                        feed_forward(l, x, y, tmp, n, &sym_call, extra_r0, extra_wait_ev);
                        if (l.bank >= 0 && !extra_r0) {
                            if (forked) {
                                join_experts();
                            } else {
                                routed_experts(l, down, x, routed, tmp, n);
                            }
                            const unsigned cid = sym_call++;
                            kernels::p2p_ring2_bcast_send_bf16(
                                static_cast<std::uint64_t*>(peer.ring_in.p), routed, n * hidden,
                                static_cast<const unsigned*>(r0_ring_tag.p), cid, stream);
                            {
                                RankBinding bind(device, 1);
                                kernels::p2p_ring2_bcast_recv_bf16(
                                    static_cast<std::uint64_t*>(peer.ring_in.p), pr, n * hidden,
                                    static_cast<const unsigned*>(peer.ring_tag.p), cid,
                                    peer.dense_stream);
                            }
                            pending      = {&l.ffn, y, routed};
                            peer_pending = {&pc.second, py, pr};
                        } else {
                            pending      = {&l.ffn, y, nullptr};
                            peer_pending = {&pc.second, py, nullptr};
                        }
                    }
                }
                return;
            }
            if (l.bank >= 0) {
                // The experts' and the next block's readers see the same residual; neither the
                // routing nor the forked experts touch x. Overlap the expert transfer with the
                // mixer and the shared MLP.
                connect(residual, {{l.shortcut, l.pre_norm, routed}, l.kind != '-' ? mixer_input : ffn_input},
                        n);
                if (forked) {
                    fork_experts(l, routed, n);
                } else {
                    route(l, routed, down, n);
                }
            } else {
                connect(residual, {l.kind != '-' ? mixer_input : ffn_input}, n);
            }
            if (l.kind != '-') {
                mixer(l, parts, x, y, tmp, n, at, limit);
                pending = {&l.mixer, y, nullptr};
                if (l.bank >= 0) { connect(residual, {ffn_input}, n); }
            }
            if (l.kind == '-' || l.bank >= 0) {
                if (l.bank >= 0 && n > kernels::projection_tokens && !forked && dense_p2p &&
                    !ranges.empty() && peers.size() == 2 && !call.cpu) {
                    ffn_and_routed_p2p(l, x, y, down, routed, tmp, n);
                } else {
                    feed_forward(l, x, y, tmp, n);
                    if (l.bank >= 0) {
                        if (forked) {
                            join_experts();
                        } else {
                            routed_experts(l, down, x, routed, tmp, n);
                        }
                    }
                }
                pending = {&l.ffn, y, l.bank >= 0 ? routed : nullptr};
            }
            if (!carries) { connect(residual, {}, n); }
        };
        keeps_decoded  = model.coded && n > chunk;
        integer_layers = options.fast_prefill && prompting && q8_weights.p;
        fast_experts   = options.fast_prefill && prompting;
        for (std::size_t li = 0; li < model.layers.size(); ++li) {
            const Layer& l = model.layers[li];
            decoded.clear();
            decoded_end = 0;
            rounded.clear();
            rounded_end = 0;
            for (int row = 0; row < n; row += chunk) {
                const int m = std::min(chunk, n - row);
                layer(li, l, residual + std::int64_t(row) * 3 * hidden, at + row / chunk, m,
                      limit - n + row + m);
            }
        }
        keeps_decoded  = false;
        integer_layers = false;
        fast_experts   = false;
        for (int row = 0; row < n; row += chunk) {
            const int m = std::min(chunk, n - row), kept = row + m == n ? rows : 0;
            const int outputs = model.mtp ? m : kept;
            if (!outputs) { continue; }
            const kernels::Read readout{model.readout, model.norm, x};
            if (pending.connection && outputs < n) { connect(residual, {}, n); }
            connect(residual + std::int64_t(row + m - outputs) * 3 * hidden, {readout}, outputs);
            const B* peer_head_x    = nullptr;
            bool peer_head_launched = false;
            if (sym_active && kept) {
                Peer& peer = peers[1];
                const kernels::Read preadout{peer.sym_readout, peer.sym_norm,
                                             static_cast<B*>(peer.sym_x.p)};
                if (peer_pending.connection && outputs < n) { peer_connect({}, n); }
                peer_connect({preadout}, outputs);
                peer_head_x = static_cast<const B*>(peer.sym_x.p) + (outputs - kept) * hidden;
                if (dense_p2p && kept <= kernels::projection_tokens) {
                    RankBinding bind(device, 1);
                    constexpr int half_v     = vocab / 2;
                    const std::size_t part_b = std::size_t(kept) * half_v * sizeof(B);
                    peer_linear(peer, model.head_tp[1], peer_head_x, peer.p2p_out.p, half_v,
                                hidden, kept);
                    kernels::p2p_push(p2p_r0_recv.p, peer.p2p_out.p, part_b,
                                      static_cast<unsigned*>(peer.p2p_done.p),
                                      static_cast<unsigned*>(p2p_r0_flag.p), peer.dense_stream);
                    peer_head_launched = true;
                }
            }
            if (model.mtp) {
                for (std::size_t i = 0; i < parts.size(); ++i) {
                    const Part& part = parts[i];
                    const int from = part.first, count = parts.size() == 1 ? m : part.n;
                    if (part.trail.p && count > 1) {
                        CUDA_CHECK(cudaMemcpy2DAsync(part.trail.p + model.recurrent * active_stride(),
                                                     part.trail.stride, x + from * hidden,
                                                     hidden * sizeof(B), hidden * sizeof(B),
                                                     count - 1, cudaMemcpyDeviceToDevice, stream));
                    }
                }
                advance_draft_batch(parts, ids + row, at + row / chunk, x, tmp, m, image);
            }
            if (kept) {
                head_linear(x + (outputs - kept) * hidden,
                            static_cast<B*>(logits.p) + first * vocab, kept, peer_head_x,
                            peer_head_launched);
            }
        }
        if (pending.connection) { connect(residual, {}, n); }
        if (reads_ahead) { ahead->join(stream); }
        reads_ahead = false;
        join_dense_p2p();
    }

    // A first prompt would load the prompt's kernels, cuBLAS's among them, as it reaches them:
    // about 0.15 s. With host or disk experts only the products run here, not the experts'
    // transfer.
    void load_prompt_kernels() {
        const int n = int(std::min(options.prefill_chunk, options.max_context - 1));
        if (!delivery) {
            const int from = std::min(int(options.max_context) - n, 2 * index_top);
            // Warmup starts past position zero, before any request has been granted KV pages.
            if (pages) { back(sequences.front(), std::uint32_t(from + n)); }
            CUDA_CHECK(cudaMemsetAsync(tokens.p, 0, n * sizeof(int), stream));
            CUDA_CHECK(
                cudaMemcpyAsync(position.p, &from, sizeof(int), cudaMemcpyHostToDevice, stream));
            run(std::array{Part{&sequences.front(), 0, n, {}}}, n, from + n, 1, 0);
        } else {
            CUDA_CHECK(cudaMemsetAsync(scratch.p, 0, n * hidden * sizeof(B), stream));
            auto* x = static_cast<B*>(scratch.p);
            linear(model.layers.front().up ? model.layers.front().up : model.head, x,
                   x + n * hidden, latent, hidden, n);
        }
    }

    bool graphs_valid() const noexcept {
        if (!graphs_resident) { return true; }
        if (delivery && !delivery->fully_resident()) { return false; }
        if (peers.size() > 1 && peers[1].delivery && !peers[1].delivery->fully_resident()) {
            return false;
        }
        return true;
    }

    std::uint64_t residency_bits() const noexcept {
        const std::uint64_t r0 = (!delivery || delivery->fully_resident()) ? 1ULL : 0ULL;
        const std::uint64_t r1 =
            (peers.size() <= 1 || !peers[1].delivery || peers[1].delivery->fully_resident()) ? 1ULL
                                                                                              : 0ULL;
        return r0 | (r1 << 1);
    }

    // Keep >= 256 MiB free on Rank 0 before capturing/uploading dynamic CUDA graphs so elastic
    // res=2 graph captures can never exhaust launch_reserve() under high KV occupancy.
    bool ensure_graph_room(std::size_t floor_bytes = std::size_t(256) << 20) {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        if (free < floor_bytes && delivery && growing) {
            delivery->shrink_cache(std::max(floor_bytes - free, std::size_t(128) << 20));
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
        }
        return free >= (std::size_t(128) << 20);
    }

    // The trail slice a verification of `slot` writes inside shared_trail.
    kernels::Trail trail(std::uint32_t slot, std::uint32_t width) {
        auto& s = sequences.at(slot);
        if (s.round_replays || width <= 1 || !shared_trail.p ||
            s.trail_offset + (width - 1) > shared_trail_rows) {
            return {};
        }
        return {static_cast<std::byte*>(shared_trail.p) + s.trail_offset * s.recurrence.bytes,
                s.recurrence.bytes};
    }

    void step(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t first = 0,
              bool verifies = false) {
        auto& seq = sequences.at(slot);
        if (input.size() > options.prefill_chunk && input.size() <= span_tokens &&
            seq.next_image < seq.items.size()) {
            for (; input.size() > options.prefill_chunk;
                 input = input.subspan(options.prefill_chunk)) {
                step(slot, input.first(options.prefill_chunk), 0);
            }
        }
        if (input.empty() || input.size() > span_tokens ||
            rows > (input.size() - 1) % options.prefill_chunk + 1 || first + rows > Executor::kMaxLogitRows ||
            input.size() > options.max_context - seq.position ||
            std::any_of(input.begin(), input.end(), [](int id) { return id < 0 || id >= vocab; })) {
            throw std::invalid_argument("Invalid Mistral 5 token, context or logit range");
        }
        back(seq, seq.position + std::uint32_t(input.size()));
        DeviceBuffer borrowed;
        if (borrows && input.size() > kept_tokens) {
            borrowed = borrow(std::uint32_t(input.size()));
            if (!borrowed.p && kept_tokens < options.prefill_chunk) {
                throw DeviceMemoryExhausted("Mistral 5: no device memory left for the workspace "
                                            "of a prompt chunk; lower --prefill-chunk");
            }
            // The cache cannot lend a span's rows now: its chunks one after another, which
            // compute the same bits.
            for (; !borrowed.p && input.size() > options.prefill_chunk;
                 input = input.subspan(options.prefill_chunk)) {
                step(slot, input.first(options.prefill_chunk), 0);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(tokens.p, input.data(), input.size_bytes(),
                                   cudaMemcpyHostToDevice, stream));
        if (sym_ring && input.size() <= kernels::projection_tokens) {
            CUDA_CHECK(cudaMemcpyAsync(peers[1].sym_tokens.p, input.data(), input.size_bytes(),
                                       cudaMemcpyHostToDevice, stream));
        }
        std::array<int, kSpanChunks> at{};
        for (std::uint32_t i = 0; i < kSpanChunks; ++i) {
            at[i] = int(seq.position + i * options.prefill_chunk);
        }
        CUDA_CHECK(
            cudaMemcpyAsync(position.p, at.data(), sizeof(at), cudaMemcpyHostToDevice, stream));
        const int n = int(input.size());
        const bool single_graph_ok =
            options.cuda_graphs && !first && rows == input.size() &&
            input.size() <= kGraphTokens &&
            (n == 1 || (verifies && !seq.round_replays && seq.trail_offset == 0)) &&
            seq.next_image == seq.items.size();
        if (single_graph_ok && slot == 0 && graphs_valid() && input.size() <= graphs.size()) {
            graphs[n - 1].launch(stream);
        } else if (single_graph_ok) {
            const std::uint32_t skey =
                (static_cast<std::uint32_t>(residency_bits()) << 12) |
                ((slot & 0xFU) << 8) | static_cast<std::uint32_t>(n & 0xFF);
            auto it = single_slot_graphs.find(skey);
            if (it == single_slot_graphs.end() && single_slot_graphs.size() < 64U && ensure_graph_room()) {
                CUDA_CHECK(ninfer::wait_for_stream(stream));
                DecodeGraphDefinition def;
                def.capture(stream, [&] {
                    run(std::array{Part{&seq, 0, n,
                                        verifies ? trail(slot, std::uint32_t(n)) : kernels::Trail{}}},
                        n, int(options.max_context), int(rows), int(first));
                });
                DecodeGraphExecutable exec;
                exec.instantiate(def);
                exec.upload(stream);
                it = single_slot_graphs.emplace(skey, std::move(exec)).first;
            }
            if (it != single_slot_graphs.end()) {
                it->second.launch(stream);
            } else {
                span_rows = static_cast<float*>(borrowed.p);
                if (borrowed.p && std::min(n, int(options.prefill_chunk)) > int(kept_tokens)) {
                    prompt_scratch = reinterpret_cast<B*>(static_cast<std::byte*>(borrowed.p) +
                                                          std::size_t(n) * span_row);
                    prompt_scratch_bytes = borrowed.bytes - std::size_t(n) * span_row;
                }
                run(std::array{Part{&seq, 0, n, verifies ? trail(slot, std::uint32_t(n)) : kernels::Trail{}}}, n,
                    int(seq.position) + n, int(rows), int(first));
                span_rows            = nullptr;
                prompt_scratch       = nullptr;
                prompt_scratch_bytes = 0;
            }
        } else {
            span_rows = static_cast<float*>(borrowed.p);
            if (borrowed.p && std::min(n, int(options.prefill_chunk)) > int(kept_tokens)) {
                prompt_scratch = reinterpret_cast<B*>(static_cast<std::byte*>(borrowed.p) +
                                                      std::size_t(n) * span_row);
                prompt_scratch_bytes = borrowed.bytes - std::size_t(n) * span_row;
            }
            run(std::array{Part{&seq, 0, n, verifies ? trail(slot, std::uint32_t(n)) : kernels::Trail{}}}, n,
                int(seq.position) + n, int(rows), int(first));
            span_rows            = nullptr;
            prompt_scratch       = nullptr;
            prompt_scratch_bytes = 0;
        }
        give_back(borrowed);
        sealed_by(seq, seq.position, std::uint32_t(n));
        seq.position += std::uint32_t(input.size());
    }

    // A few tokens of each of several sequences, all with their logits, in calls of up to
    // projection_tokens: the calls read the fixed weights once for their sequences.
    void together(Indices slots, Tokens input, Indices widths, bool verifies) {
        std::array<Part, kernels::projection_tokens> parts;
        std::array<int, kernels::projection_tokens> at{};
        for (std::size_t i = 0, row = 0; i < slots.size();) {
            int n = 0, count = 0, limit = 0;
            const std::size_t first = i;
            for (; i < slots.size() && n + int(widths[i]) <= kernels::projection_tokens; ++i) {
                auto& s = sequences.at(slots[i]);
                if (s.next_image != s.items.size() ||
                    widths[i] > options.max_context - s.position) {
                    break;
                }
                at[count]      = int(s.position);
                parts[count++] = {&s, n, int(widths[i]),
                                  verifies ? trail(slots[i], widths[i]) : kernels::Trail{}};
                n += int(widths[i]);
                limit = std::max(limit, int(s.position + widths[i]));
            }
            if (count < 2) { // the sequence alone, with its checks and graphs
                i = first + 1;
                step(slots[first], input.subspan(row, widths[first]), widths[first],
                     std::uint32_t(row), verifies);
                row += widths[first];
                continue;
            }
            for (int j = 0; j < count; ++j) {
                back(*parts[j].sequence, parts[j].sequence->position + std::uint32_t(parts[j].n));
            }
            const Tokens ids = input.subspan(row, n);
            if (row + n > Executor::kMaxLogitRows ||
                std::any_of(ids.begin(), ids.end(), [](int id) { return id < 0 || id >= vocab; })) {
                throw std::invalid_argument("Invalid Mistral 5 token or logit range");
            }
            CUDA_CHECK(cudaMemcpyAsync(tokens.p, ids.data(), ids.size_bytes(),
                                       cudaMemcpyHostToDevice, stream));
            if (sym_ring && ids.size() <= kernels::projection_tokens) {
                CUDA_CHECK(cudaMemcpyAsync(peers[1].sym_tokens.p, ids.data(), ids.size_bytes(),
                                           cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(position.p, at.data(), count * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            bool any_replay = false;
            for (int j = 0; j < count; ++j) {
                if (parts[j].sequence->round_replays) { any_replay = true; }
            }
            const bool can_graph = options.cuda_graphs && row == 0 &&
                                   count >= 2 && count <= 4 && n <= kernels::projection_tokens &&
                                   !any_replay;
            if (can_graph) {
                std::uint64_t gkey = (std::uint64_t(count) << 56) |
                                     (std::uint64_t(verifies ? 1 : 0) << 55) |
                                     (residency_bits() << 52);
                for (int j = 0; j < count; ++j) {
                    const std::uint64_t sidx =
                        std::uint64_t(parts[j].sequence - sequences.data()) & 0x7ULL;
                    const std::uint64_t w    = std::uint64_t(parts[j].n) & 0x1FULL;
                    const std::uint64_t toff = std::uint64_t(parts[j].sequence->trail_offset) & 0x1FULL;
                    gkey |= ((sidx << 10) | (w << 5) | toff) << (j * 13);
                }
                auto it = together_graphs.find(gkey);
                if (it != together_graphs.end()) {
                    ++tg_hits;
                } else if (together_graphs.size() < kMaxTogetherGraphs && ensure_graph_room()) {
                    CUDA_CHECK(ninfer::wait_for_stream(stream));
                    DecodeGraphDefinition def;
                    def.capture(stream, [&] {
                        run(Parts(parts).first(count), n, int(options.max_context), n, 0);
                    });
                    DecodeGraphExecutable exec;
                    exec.instantiate(def);
                    exec.upload(stream);
                    it = together_graphs.emplace(gkey, std::move(exec)).first;
                    ++tg_captures;
                } else {
                    ++tg_cap_rejects;
                }
                if (it != together_graphs.end()) {
                    it->second.launch(stream);
                } else {
                    run(Parts(parts).first(count), n, limit, n, int(row));
                }
            } else {
                if (row > 0) {
                    ++tg_row_splits;
                } else {
                    ++tg_non_graph;
                }
                run(Parts(parts).first(count), n, limit, n, int(row));
            }
            const std::uint64_t tg_total =
                tg_hits + tg_captures + tg_cap_rejects + tg_row_splits + tg_non_graph;
            if (tg_total > 0 && (tg_total % 1000ULL) == 0ULL) {
                const double hit_pct = 100.0 * static_cast<double>(tg_hits) / static_cast<double>(tg_total);
                std::fprintf(stderr,
                             "[mistral5 together_graphs] entries=%zu/%zu total=%llu hits=%llu (%.1f%%) "
                             "captures=%llu cap_rejects=%llu row_splits=%llu non_graph=%llu\n",
                             together_graphs.size(), kMaxTogetherGraphs,
                             static_cast<unsigned long long>(tg_total),
                             static_cast<unsigned long long>(tg_hits), hit_pct,
                             static_cast<unsigned long long>(tg_captures),
                             static_cast<unsigned long long>(tg_cap_rejects),
                             static_cast<unsigned long long>(tg_row_splits),
                             static_cast<unsigned long long>(tg_non_graph));
            }
            for (int j = 0; j < count; ++j) {
                parts[j].sequence->position += std::uint32_t(parts[j].n);
            }
            row += std::size_t(n);
        }
    }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst) { copy(src, dst, src.bytes); }

    // Banned words: the sequence's state now is where its hold began, with a sealed cache's edge
    // store, which holds the rows of the hold's page before it.
    void keep(Sequence& s) {
        copy(s.recurrence, s.held);
        if (model.delta_tp && (dense_p2p || dense_exchange)) {
            auto& ps = peers[1].seqs[std::uint32_t(&s - sequences.data())];
            peer_copy(ps.recurrence, ps.held, ps.recurrence.bytes);
        }
        if (sealed_kv) { copy(s.edges, s.held_edges); }
        s.held_at = s.position;
    }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst, std::size_t bytes, std::size_t from = 0) {
        CUDA_CHECK(cudaMemcpyAsync(dst.p, static_cast<const std::byte*>(src.p) + from, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }

    // Copies a sequence's image between the device and the host pages from page `first_page` on.
    void image(Sequence& seq, std::uint32_t at, bool saved, std::span<std::byte* const> pages,
               std::size_t page_bytes, bool load, std::size_t first_page = 0) {
        std::size_t off = 0;
        auto transfer   = [&](void* p, std::size_t bytes) {
            auto* data = static_cast<std::byte*>(p);
            while (bytes) {
                if (!page_bytes || off / page_bytes >= pages.size()) {
                    throw std::invalid_argument("Truncated Mistral 5 context image");
                }
                std::byte* host = pages[off / page_bytes] + off % page_bytes;
                const auto n    = std::min(bytes, page_bytes - off % page_bytes);
                if (off / page_bytes < first_page) {
                    // held already
                } else if (load) {
                    CUDA_CHECK(cudaMemcpyAsync(data, host, n, cudaMemcpyHostToDevice, stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(host, data, n, cudaMemcpyDeviceToHost, stream));
                }
                off += n;
                data += n;
                bytes -= n;
            }
        };
        // The caches' whole blocks, block after block, then their rows past them, a sealed
        // cache's edge stores and the recurrent state: an image's leading bytes are those of every
        // later image of the same state. A sealed layer's rows are those of each of its planes.
        const std::size_t whole = std::size_t(image_blocks(at)) * kImageBlockTokens;
        const auto rows         = [&](std::size_t begin, std::size_t count) {
            for (int i = 0; i < model.attention; ++i) {
                auto* base = static_cast<std::byte*>(layer_cache(seq, i));
                each_plane(i, [&](std::size_t plane, std::size_t row) {
                    transfer(base + plane + begin * row, count * row);
                });
            }
        };
        for (std::size_t begin = 0; begin < whole; begin += kImageBlockTokens) {
            rows(begin, kImageBlockTokens);
        }
        rows(whole, at - whole);
        if (sealed_kv) {
            auto* edges = static_cast<std::byte*>((saved ? seq.checkpoint_edges : seq.edges).p);
            for (int i = 0; i < model.attention; ++i) {
                if (form(i) == KvForm::Index) { transfer(edges + edge_slot * i, edge_slot); }
            }
        }
        transfer(saved ? seq.checkpoint.p : seq.recurrence.p, seq.recurrence.bytes);
        if (model.delta_tp && (dense_p2p || dense_exchange)) {
            const std::uint32_t sidx = std::uint32_t(&seq - sequences.data());
            auto& ps                 = peers[1].seqs[sidx];
            auto* pdata = static_cast<std::byte*>(saved ? ps.checkpoint.p : ps.recurrence.p);
            std::size_t pbytes = ps.recurrence.bytes;
            CUDA_CHECK(cudaEventRecord(rank0_sync_ev, stream));
            {
                RankBinding bind(device, 1);
                CUDA_CHECK(cudaStreamWaitEvent(peers[1].dense_stream, rank0_sync_ev, 0));
                while (pbytes) {
                    if (!page_bytes || off / page_bytes >= pages.size()) {
                        throw std::invalid_argument("Truncated Mistral 5 context image");
                    }
                    std::byte* host = pages[off / page_bytes] + off % page_bytes;
                    const auto n    = std::min(pbytes, page_bytes - off % page_bytes);
                    if (off / page_bytes < first_page) {
                        // held already
                    } else if (load) {
                        CUDA_CHECK(cudaMemcpyAsync(pdata, host, n, cudaMemcpyHostToDevice,
                                                   peers[1].dense_stream));
                    } else {
                        CUDA_CHECK(cudaMemcpyAsync(host, pdata, n, cudaMemcpyDeviceToHost,
                                                   peers[1].dense_stream));
                    }
                    off += n;
                    pdata += n;
                    pbytes -= n;
                }
                CUDA_CHECK(cudaEventRecord(peers[1].dense_sync_ev, peers[1].dense_stream));
            }
            CUDA_CHECK(cudaStreamWaitEvent(stream, peers[1].dense_sync_ev, 0));
        }
    }
};

} // namespace

// The executor of the artifact's geometry.
struct Executor::Impl {
    std::variant<std::unique_ptr<Core<Nano>>, std::unique_ptr<Core<Flash>>> core;

    // Calls `f` with the geometry's executor.
    template <class F>
    decltype(auto) operator()(F&& f) const {
        return std::visit([&](const auto& p) -> decltype(auto) { return f(*p); }, core);
    }
};

Executor::Executor(const Model& m, DeviceContext& device, Options options)
    : impl_(std::make_unique<Impl>()) {
    if (m.flash) {
        impl_->core = std::make_unique<Core<Flash>>(m, device, std::move(options));
    } else {
        impl_->core = std::make_unique<Core<Nano>>(m, device, std::move(options));
    }
}

Executor::~Executor() = default;

const Options& Executor::options() const {
    return (*impl_)([](auto& p) -> const Options& { return p.options; });
}

std::uint32_t Executor::prompt_step() const {
    return (*impl_)([](auto& p) { return p.span_tokens; });
}

std::uint64_t Executor::shared_bytes() const {
    return (*impl_)([](auto& p) { return p.shared; });
}

std::uint32_t Executor::shared_positions() const {
    return (*impl_)([](auto& p) {
        const std::uint64_t whole = std::uint64_t(p.options.max_context) * p.options.sequences;
        const std::uint64_t held  = p.shared / p.position_bytes() / 256 * 256;
        return static_cast<std::uint32_t>(std::min(whole, held));
    });
}

std::uint64_t Executor::context_bytes(std::uint32_t positions) const {
    return (*impl_)([&](auto& p) { return p.context_bytes(positions); });
}

std::uint32_t Executor::backed_positions(std::uint32_t sequence) const {
    return (*impl_)([&](auto& p) { return p.sequences.at(sequence).kv.backed; });
}

Memory Executor::rank_memory(std::size_t rank) const {
    return (*impl_)([rank](auto& p) {
        Memory out;
        if (rank == 0) {
            out = p.memory;
            out.kv_backed_bytes = p.kv_backed.load(std::memory_order_relaxed);
            if (p.delivery) { out.experts = p.delivery->memory(); }
        } else {
            const auto& peer = p.peers.at(rank);
            out.workspace_bytes = peer.local.bytes + peer.intermediate.bytes + peer.workspace.bytes;
            if (peer.delivery) { out.experts = peer.delivery->memory(); }
        }
        if (p.exchange) { out.workspace_bytes += p.exchange->device_bytes(rank); }
        return out;
    });
}

Memory Executor::memory() const {
    return (*impl_)([this](auto& p) {
        auto out = rank_memory(0);
        for (std::size_t r = 1; r < p.peers.size(); ++r) {
            const auto peer = rank_memory(r);
            out.workspace_bytes += peer.workspace_bytes;
            const auto& m = peer.experts;
            out.experts.cache_bytes += m.cache_bytes;
            out.experts.bank_bytes += m.bank_bytes;
            out.experts.metadata_bytes += m.metadata_bytes;
            out.experts.pinned_bytes += m.pinned_bytes;
            out.experts.cache_slots += m.cache_slots;
            out.experts.banks += m.banks;
            out.experts.lent_slots += m.lent_slots;
        }
        return out;
    });
}

cudaStream_t Executor::head_stream() const {
    return (*impl_)([](auto& p) { return p.stream; });
}

void Executor::check_experts() const {
    (*impl_)([](auto& p) {
        if (p.delivery) { p.delivery->check(); }
        for (std::size_t r = 1; r < p.peers.size(); ++r) {
            if (p.peers[r].delivery) { p.peers[r].delivery->check(); }
        }
    });
}

void Executor::recover() {
    (*impl_)([](auto& p) {
        p.device.synchronize();
        if (p.delivery) { p.delivery->recover(); }
        for (std::size_t r = 1; r < p.peers.size(); ++r) {
            if (!p.peers[r].delivery) { continue; }
            RankBinding bind(p.device, r);
            p.peers[r].delivery->recover();
        }
    });
}

ExpertDeliveryStats Executor::expert_stats() const {
    return (*impl_)([](auto& p) {
        auto out = p.delivery ? p.delivery->stats() : ExpertDeliveryStats{};
        for (std::size_t r = 1; r < p.peers.size(); ++r) {
            if (p.peers[r].delivery) { out = out + p.peers[r].delivery->stats(); }
        }
        return out;
    });
}

ExpertRouteCounts Executor::expert_totals() const {
    return (*impl_)([](auto& p) {
        if (!p.delivery) { return ExpertRouteCounts{}; }
        auto out = p.delivery->totals();
        // Under expert parallelism every device's counts at its experts' places.
        for (std::size_t r = 1; r < p.peers.size(); ++r) {
            const auto first  = p.ranges[r].first;
            const auto counts = p.peers[r].delivery->totals();
            for (std::size_t layer = 0; layer < counts.size(); ++layer) {
                out[layer].resize(
                    std::max<std::size_t>(out[layer].size(), first + counts[layer].size()));
                for (std::size_t e = 0; e < counts[layer].size(); ++e) {
                    out[layer][first + e] += counts[layer][e];
                }
            }
        }
        return out;
    });
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> Executor::expert_ranges() const {
    return (*impl_)([](auto& p) { return p.ranges; });
}

std::string Executor::expert_cpu_description() const {
    return (*impl_)(
        [](auto& p) { return p.delivery ? p.delivery->cpu_description() : std::string{}; });
}

void Executor::warm_up() {
    (*impl_)([&](auto& p) {
        using Run = std::remove_reference_t<decltype(p)>;
        p.load_prompt_kernels();
        for (std::uint32_t i = 0; i < options().sequences; ++i) { reset(i); }
        if (p.delivery) {
            std::vector<ExpertDelivery*> targets;
            targets.push_back(p.delivery.get());
            for (std::size_t r = 1; r < p.peers.size(); ++r) {
                targets.push_back(p.peers[r].delivery.get());
            }
            ExpertDelivery::preload_ranks(targets);
        }
        if (options().cuda_graphs) {
            CUDA_CHECK(ninfer::wait_for_stream(p.stream));
            p.graphs_resident =
                (p.delivery && p.delivery->fully_resident()) ||
                (p.peers.size() > 1 && p.peers[1].delivery && p.peers[1].delivery->fully_resident());
            const auto record = [&](auto&& body) {
                DecodeGraphDefinition definition;
                definition.capture(p.stream, body);
                DecodeGraphExecutable out;
                out.instantiate(definition);
                out.upload(p.stream);
                return out;
            };
            auto& seq                = p.sequences.front();
            seq.trail_offset         = 0;
            seq.round_replays        = false;
            const int limit          = int(options().max_context);
            const auto drafts        = std::max(options().lookup_tokens, options().mtp_tokens);
            const std::uint32_t most = std::min(drafts + 1, Run::kGraphTokens);
            for (std::uint32_t n = 1; n <= most; ++n) {
                const typename Run::Part part{&seq, 0, int(n),
                                              n == 1 ? kernels::Trail{} : p.trail(0, n)};
                p.graphs.push_back(record(
                    [&] { p.run(typename Run::Parts(&part, 1), int(n), limit, int(n), 0); }));
            }
            for (std::uint32_t j = 0; j < options().mtp_tokens; ++j) {
                p.draft_graphs.push_back(record([&] { p.draft_step(seq, int(j), limit); }));
            }
            // Pre-capture canonical c=2..4 together_graphs & draft_batch_graphs to avoid
            // first-request graph-capture latency spikes that trip BatchSpeculationGate.
            const std::uint32_t max_b = std::min<std::uint32_t>(options().sequences, 4U);
            if (max_b >= 2U) {
                for (std::uint32_t i = 0; i < max_b; ++i) {
                    p.back(p.sequences[i], std::uint32_t(kernels::projection_tokens));
                }
                for (std::uint32_t b = 2U; b <= max_b; ++b) {
                    std::array<typename Run::Part, kernels::projection_tokens> parts{};
                    std::uint64_t draft_base = (std::uint64_t(b) << 24) | (p.residency_bits() << 32);
                    for (std::uint32_t i = 0; i < b; ++i) {
                        parts[i] = {&p.sequences[i], int(i), 1, {}};
                        draft_base |= std::uint64_t(i & 0xFU) << (i * 4U);
                    }
                    for (std::uint32_t j = 0; j < options().mtp_tokens; ++j) {
                        const std::uint64_t gkey = draft_base | (std::uint64_t(j & 0xFFU) << 16);
                        if (p.draft_batch_graphs.size() < 64U && !p.draft_batch_graphs.contains(gkey)) {
                            p.draft_batch_graphs.emplace(gkey, record([&] {
                                p.draft_step_batch(typename Run::Parts(parts).first(b), int(b), int(j), limit);
                            }));
                        }
                    }
                    // Non-verifying w=1 together graph
                    {
                        std::uint64_t gkey = (std::uint64_t(b) << 56) | (p.residency_bits() << 52);
                        for (std::uint32_t i = 0; i < b; ++i) {
                            p.sequences[i].trail_offset  = 0;
                            p.sequences[i].round_replays = false;
                            parts[i] = {&p.sequences[i], int(i), 1, {}};
                            gkey |= ((std::uint64_t(i) << 10) | (1ULL << 5)) << (i * 13U);
                        }
                        if (p.together_graphs.size() < Run::kMaxTogetherGraphs && !p.together_graphs.contains(gkey)) {
                            p.together_graphs.emplace(gkey, record([&] {
                                p.run(typename Run::Parts(parts).first(b), int(b), limit, int(b), 0);
                            }));
                        }
                    }
                    // Equal-width verifying w=2..min(mtp_tokens+1, projection_tokens/b) together graphs
                    const std::uint32_t max_w = std::min<std::uint32_t>(
                        options().mtp_tokens + 1U, std::uint32_t(kernels::projection_tokens) / b);
                    for (std::uint32_t w = 2U; w <= max_w; ++w) {
                        const std::size_t need = std::size_t(w - 1U);
                        if (need * b > p.shared_trail_rows) { break; }
                        std::uint64_t gkey = (std::uint64_t(b) << 56) | (1ULL << 55) | (p.residency_bits() << 52);
                        std::size_t cursor = 0;
                        int row = 0;
                        for (std::uint32_t i = 0; i < b; ++i) {
                            p.sequences[i].trail_offset  = cursor;
                            p.sequences[i].round_replays = false;
                            parts[i] = {&p.sequences[i], row, int(w), p.trail(i, w)};
                            gkey |= ((std::uint64_t(i) << 10) | (std::uint64_t(w) << 5) |
                                     (std::uint64_t(cursor) & 0x1FULL)) << (i * 13U);
                            cursor += need;
                            row += int(w);
                        }
                        if (p.together_graphs.size() < Run::kMaxTogetherGraphs && !p.together_graphs.contains(gkey)) {
                            p.together_graphs.emplace(gkey, record([&] {
                                p.run(typename Run::Parts(parts).first(b), row, limit, row, 0);
                            }));
                        }
                    }
                }
                for (std::uint32_t i = 0; i < max_b; ++i) {
                    p.sequences[i].trail_offset  = 0;
                    p.sequences[i].round_replays = false;
                }
            }
            CUDA_CHECK(ninfer::wait_for_stream(p.stream));
        }
        if (!p.delivery) { return; }
        const auto& profile = options().profile;
        if (p.ranges.empty()) {
            p.delivery->prime(profile ? &*profile : nullptr);
            return;
        }
        // Each device's slice of the routing profile.
        for (std::size_t r = 0; r < p.ranges.size(); ++r) {
            std::optional<ExpertRouteCounts> slice;
            if (profile) {
                slice.emplace();
                for (std::size_t b = 0; b < profile->size(); ++b) {
                    const auto& layer = (*profile)[b];
                    if (!p.host_owners.empty() && b < p.host_owners.size()) {
                        std::vector<std::uint64_t> row;
                        row.reserve(p.host_owners[b][r].size());
                        for (const std::uint32_t e : p.host_owners[b][r]) {
                            row.push_back(layer[e]);
                        }
                        slice->push_back(std::move(row));
                    } else {
                        slice->emplace_back(layer.begin() + p.ranges[r].first,
                                            layer.begin() + p.ranges[r].second);
                    }
                }
            }
            RankBinding bind(p.device, r);
            (r ? *p.peers[r].delivery : *p.delivery).prime(slice ? &*slice : nullptr);
        }
    });
}

bool Executor::paged_kv() const noexcept {
    return (*impl_)([](auto& p) { return p.pages != nullptr; });
}

std::uint32_t Executor::kv_pool_pages() const noexcept {
    return (*impl_)([](auto& p) { return p.pages ? p.pages->pages() : 0U; });
}

std::uint32_t Executor::pages_for(std::uint32_t slot, std::uint32_t tokens) const {
    return (*impl_)([&](auto& p) { return p.pages->pages_for(slot, tokens); });
}

std::uint32_t Executor::held_pages(std::uint32_t slot) const {
    return (*impl_)([&](auto& p) { return p.pages ? p.pages->held(slot) : 0U; });
}

bool Executor::reserve_pages(std::uint32_t slot, std::uint32_t tokens) {
    return (*impl_)([&](auto& p) { return p.pages->reserve(slot, tokens, p.stream); });
}

void Executor::trim_pages(std::uint32_t slot, std::uint32_t tokens) {
    (*impl_)([&](auto& p) { p.trim_pages(slot, tokens); });
}

void Executor::set_media(std::uint32_t slot, const qwen3_5::PreparedPromptData& prompt) {
    (*impl_)([&](auto& p) {
        auto& seq           = p.sequences.at(slot);
        seq.items           = prompt.vision_items;
        seq.payloads        = prompt.media_payloads;
        seq.next_image      = 0;
        seq.encoded         = false;
        seq.timed           = false;
        seq.prior_vision_ms = 0;
    });
}

double Executor::vision_seconds(std::uint32_t slot) const {
    return (*impl_)([&](auto& p) {
        const auto& seq = p.sequences.at(slot);
        return seq.timed ? (seq.prior_vision_ms + seq.vision_timer->elapsed_ms()) / 1000.0 : 0.0;
    });
}

void Executor::reset(std::uint32_t slot, bool keep_pages) {
    (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        if (!keep_pages) { p.release(s); }
        s.position = 0;
        s.sealed   = 0;
        s.items.clear();
        s.payloads.clear();
        s.next_image = 0;
        p.image_floors.lower(slot, 0);
        s.held_at.reset();
        s.hold_wanted.reset();
        CUDA_CHECK(cudaMemsetAsync(s.recurrence.p, 0, s.recurrence.bytes, p.stream));
        p.peer_reset(slot);
    });
}

Executor::TelemetrySnapshot Executor::telemetry_snapshot() const {
    return (*impl_)([&](const auto& p) {
        TelemetrySnapshot s{};
        const std::uint32_t r0 = (!p.delivery || p.delivery->fully_resident()) ? 1U : 0U;
        const std::uint32_t r1 =
            (p.peers.size() <= 1 || !p.peers[1].delivery || p.peers[1].delivery->fully_resident())
                ? 1U
                : 0U;
        s.residency_mask = r0 | (r1 << 1);
        for (const auto& seq : p.sequences) { s.kv_tokens += seq.position; }
        s.kv_capacity   = std::uint64_t(p.options.sequences) * p.options.max_context;
        s.tg_hits       = p.tg_hits;
        s.tg_captures   = p.tg_captures;
        s.tg_non_graph  = p.tg_non_graph;
        s.tg_row_splits = p.tg_row_splits;
        auto add_delivery = [&](const ExpertDelivery* d, std::uint64_t& c, std::uint64_t& t) {
            if (!d) { return; }
            const auto [backed, total] = d->cache_slots();
            c = backed;
            t = total;
            const auto st = d->stats();
            s.exp_hits += st.hits;
            s.exp_misses += st.misses;
            s.exp_cpu_experts += st.cpu_experts;
            s.exp_bank_reuses += st.bank_reuses;
            s.exp_lent_admissions += st.lent_admissions;
            s.exp_lent_evictions += st.lent_evictions;
            s.exp_read_bytes += st.read_bytes;
            s.exp_copied_bytes += st.copied_bytes;
            s.exp_promoted_bytes += st.promoted_bytes;
            s.exp_service_seconds += st.service_seconds;
        };
        add_delivery(p.delivery.get(), s.r0_cached_slots, s.r0_total_slots);
        if (p.peers.size() > 1) {
            add_delivery(p.peers[1].delivery.get(), s.r1_cached_slots, s.r1_total_slots);
        }
        return s;
    });
}

std::uint32_t Executor::position(std::uint32_t slot) const {
    return (*impl_)([&](auto& p) { return p.sequences.at(slot).position; });
}

void Executor::forward(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t) {
    (*impl_)([&](auto& p) {
        p.prompting = true;
        p.step(slot, input, rows);
        p.prompting = false;
    });
}

void Executor::score(std::uint32_t slot, Tokens input, std::size_t first, const LogitRows& take) {
    score_chunks(input, std::min(kMaxLogitRows, options().prefill_chunk), {&take, first},
                 [&](Tokens part, std::uint32_t rows) {
                     forward(slot, part, rows);
                     return rows ? logits(rows) : Tensor{};
                 });
}

void Executor::forward_branches(std::uint32_t slot, Tokens input, Indices lengths) {
    (*impl_)([&](auto& p) {
        auto& s       = p.sequences.at(slot);
        const auto at = s.position;
        p.copy(s.recurrence, p.branch);
        if (p.model.delta_tp && (p.dense_p2p || p.dense_exchange)) {
            auto& ps = p.peers[1].seqs[slot];
            p.peer_copy(ps.recurrence, p.peers[1].branch, ps.recurrence.bytes);
        }
        // A sealed cache's kept pages, and its edge store, which each branch finds as it was.
        if (p.sealed_kv) {
            p.seal(s);
            p.copy(s.edges, p.branch_edges, s.edges.bytes);
        }
        const auto sealed = s.sealed;
        std::uint32_t row = 0;
        for (auto n : lengths) {
            p.step(slot, input.first(n), 1, row++);
            p.copy(p.branch, s.recurrence);
            if (p.model.delta_tp && (p.dense_p2p || p.dense_exchange)) {
                auto& ps = p.peers[1].seqs[slot];
                p.peer_copy(p.peers[1].branch, ps.recurrence, ps.recurrence.bytes);
            }
            if (p.sealed_kv) { p.copy(p.branch_edges, s.edges, s.edges.bytes); }
            s.position = at;
            s.sealed   = sealed;
            input      = input.subspan(n);
        }
    });
}

void Executor::forward_prompt_branches(std::uint32_t slot, Tokens prompt, Tokens input,
                                       Indices lengths) {
    forward(slot, prompt, 0);
    forward_branches(slot, input, lengths);
}

void Executor::forward_pieces(std::span<const Piece> pieces) {
    (*impl_)([&](auto& p) {
        std::uint32_t row = 0;
        p.prompting       = true;
        for (const auto& piece : pieces) {
            p.step(piece.sequence, piece.tokens, piece.logits ? 1 : 0, row);
            row += piece.logits;
        }
        p.prompting = false;
    });
}

void Executor::decode(Indices slots, Tokens input) {
    (*impl_)([&](auto& p) {
        p.together(slots, input, std::vector<std::uint32_t>(slots.size(), 1), false);
    });
}

Tensor Executor::logits(std::uint32_t rows) const {
    if (!rows || rows > kMaxLogitRows) {
        throw std::invalid_argument("Invalid Mistral 5 logit rows");
    }
    return (*impl_)(
        [&](auto& p) { return Tensor(p.logits.p, DType::BF16, {vocab, int(rows)}); });
}

void Executor::draft(Indices slots, Tokens anchors, std::uint32_t steps, std::span<int> drafts,
                     std::span<float> confidence, float floor) {
    (*impl_)([&](auto& p) {
        if (slots.size() == 1) {
            p.propose(slots[0], anchors[0], int(steps), drafts.data(), confidence.data(), floor);
            return;
        }
        for (std::size_t off = 0; off < slots.size();) {
            const std::size_t chunk =
                std::min<std::size_t>(slots.size() - off, kernels::projection_tokens);
            if (chunk == 1) {
                p.propose(slots[off], anchors[off], int(steps), drafts.data() + off * steps,
                          confidence.data() + off * steps, floor);
            } else {
                p.propose_batch(slots.subspan(off, chunk), anchors.subspan(off, chunk), int(steps),
                                drafts.data() + off * steps, confidence.data() + off * steps, floor);
            }
            off += chunk;
        }
    });
}

void Executor::verify(Indices slots, Tokens input, Indices widths) {
    (*impl_)([&](auto& p) {
        std::uint32_t first      = 0;
        std::size_t trail_cursor = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            auto& s         = p.sequences.at(slots[i]);
            const auto part = input.subspan(first, widths[i]);
            s.proposed.assign(part.begin(), part.end());
            const std::size_t need = widths[i] > 1 ? std::size_t(widths[i] - 1) : 0;
            if (need && trail_cursor + need <= p.shared_trail_rows) {
                s.trail_offset  = trail_cursor;
                trail_cursor   += need;
                s.round_replays = false;
            } else if (need) {
                s.trail_offset  = 0;
                s.round_replays = true;
                p.copy(s.recurrence, s.trail, s.recurrence.bytes);
                if (p.model.delta_tp && (p.dense_p2p || p.dense_exchange)) {
                    auto& ps = p.peers[1].seqs[slots[i]];
                    p.peer_copy(ps.recurrence, ps.trail, ps.recurrence.bytes);
                }
            } else {
                s.trail_offset  = 0;
                s.round_replays = false;
            }
            first += widths[i];
        }
        p.together(slots, input, widths, true);
    });
}

void Executor::commit(Indices slots, Indices kept) {
    (*impl_)([&](auto& p) {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            auto& s                  = p.sequences.at(slots[i]);
            const auto width         = std::uint32_t(s.proposed.size());
            const std::uint32_t base = s.position - width, end = base + kept[i];
            // A banned word's hold that begins inside the kept tokens: the state after its first
            // `*at - base` of them.
            const auto at       = std::exchange(s.hold_wanted, std::nullopt);
            const bool inside   = at && *at > base && *at <= end;
            const bool midround = inside && *at < end;
            if (s.round_replays && (kept[i] < width || midround)) {
                // The trail keeps the state before the round: the kept tokens run again, in two
                // parts around a hold among them.
                s.position = base;
                p.copy(s.trail, s.recurrence, s.recurrence.bytes);
                if (p.model.delta_tp && (p.dense_p2p || p.dense_exchange)) {
                    auto& ps = p.peers[1].seqs[slots[i]];
                    p.peer_copy(ps.trail, ps.recurrence, ps.recurrence.bytes);
                }
                std::uint32_t done = 0;
                if (midround) {
                    done = *at - base;
                    p.step(slots[i], Tokens(s.proposed).first(done), 0);
                    p.keep(s);
                }
                if (kept[i] > done) {
                    p.step(slots[i], Tokens(s.proposed).subspan(done, kept[i] - done), 0);
                }
            } else {
                if (midround) {
                    p.copy(p.shared_trail, s.held, s.held.bytes,
                           (s.trail_offset + (*at - base - 1)) * s.recurrence.bytes);
                    if (p.model.delta_tp && (p.dense_p2p || p.dense_exchange)) {
                        auto& ps = p.peers[1].seqs[slots[i]];
                        p.peer_copy(p.peers[1].shared_trail, ps.held, ps.held.bytes,
                                    (s.trail_offset + (*at - base - 1)) * ps.recurrence.bytes);
                    }
                    // The edge store's rows before the hold are those it has now.
                    if (p.sealed_kv) { p.copy(s.edges, s.held_edges); }
                    s.held_at = *at;
                }
                if (kept[i] < width) {
                    if (!kept[i]) { throw std::logic_error("A Mistral 5 round keeps its first token"); }
                    s.position = end;
                    p.copy(p.shared_trail, s.recurrence, s.recurrence.bytes,
                           (s.trail_offset + (kept[i] - 1)) * s.recurrence.bytes);
                    if (p.model.delta_tp && (p.dense_p2p || p.dense_exchange)) {
                        auto& ps = p.peers[1].seqs[slots[i]];
                        p.peer_copy(p.peers[1].shared_trail, ps.recurrence, ps.recurrence.bytes,
                                    (s.trail_offset + (kept[i] - 1)) * ps.recurrence.bytes);
                    }
                }
            }
            if (inside && !midround) { p.keep(s); }
            s.proposed.clear();
        }
    });
}

void Executor::hold(std::uint32_t slot, std::uint32_t at) {
    (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        s.held_at.reset();
        s.hold_wanted.reset();
        if (!s.held.p) { return; }
        if (s.proposed.empty()) {
            if (at == s.position) { p.keep(s); }
        } else if (at > s.position - s.proposed.size() && at <= s.position) {
            s.hold_wanted = at;
        }
    });
}

bool Executor::rewind(std::uint32_t slot, std::uint32_t n) {
    if (n == 0) { return true; }
    return (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        if (!s.held_at || n > s.position || s.position - n != *s.held_at) { return false; }
        p.copy(s.held, s.recurrence);
        if (p.model.delta_tp && (p.dense_p2p || p.dense_exchange)) {
            auto& ps = p.peers[1].seqs[slot];
            p.peer_copy(ps.held, ps.recurrence, ps.recurrence.bytes);
        }
        if (p.sealed_kv) {
            // Pages below the hold's hold only rows before it; the hold's page is in the edge
            // store it began with.
            p.copy(s.held_edges, s.edges);
            s.sealed = std::min(s.sealed, *s.held_at / std::uint32_t(kPagedKVPageSize));
        }
        s.position = *s.held_at;
        s.proposed.clear();
        return true;
    });
}

std::uint32_t Executor::rewind_reach(std::uint32_t slot, std::uint32_t position) const {
    return (*impl_)([&](auto& p) -> std::uint32_t {
        const auto& s = p.sequences.at(slot);
        // hold() keeps the state wherever the sequence stands when a hold begins, so a hold may
        // begin at its position or later; an earlier one only where hold() kept it.
        const bool keeps = s.held.p != nullptr && (position >= s.position || s.held_at == position ||
                                                   s.hold_wanted == position);
        return keeps ? p.options.max_context : 0;
    });
}


void Executor::snapshot(std::uint32_t slot, Snapshot& at) {
    (*impl_)([&](auto& p) {
        auto& s     = p.sequences.at(slot);
        at.position = s.position;
        p.copy(s.recurrence, s.checkpoint);
        if (p.model.delta_tp && (p.dense_p2p || p.dense_exchange)) {
            auto& ps = p.peers[1].seqs[slot];
            p.peer_copy(ps.recurrence, ps.checkpoint, ps.recurrence.bytes);
        }
        if (p.sealed_kv) {
            p.copy(s.edges, s.checkpoint_edges);
            s.checkpoint_sealed = s.sealed;
        }
    });
}

void Executor::restore(std::uint32_t slot, const Snapshot& at) {
    (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        p.copy(s.checkpoint, s.recurrence);
        if (p.model.delta_tp && (p.dense_p2p || p.dense_exchange)) {
            auto& ps = p.peers[1].seqs[slot];
            p.peer_copy(ps.checkpoint, ps.recurrence, ps.recurrence.bytes);
        }
        if (p.sealed_kv) {
            // Pages below the checkpoint's position hold its rows: those it had sealed, and those
            // the sequence sealed since.
            p.copy(s.checkpoint_edges, s.edges);
            s.sealed = std::max(s.checkpoint_sealed,
                                std::min(s.sealed, at.position / std::uint32_t(kPagedKVPageSize)));
        }
        s.position = at.position;
        p.image_floors.lower(slot, at.position);
    });
}

std::uint64_t Executor::image_bytes(std::uint32_t at) const {
    return (*impl_)([&](auto& p) -> std::uint64_t {
        return p.recurrent_bytes() + p.position_bytes() * at + p.edge_bytes();
    });
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    return (*impl_)([&](auto& p) -> std::uint64_t {
        return p.position_bytes() * p.image_blocks(position) * kImageBlockTokens;
    });
}

std::uint32_t Executor::take_image_floor(std::uint32_t slot) {
    return (*impl_)([&](auto& p) { return p.image_floors.take(slot); });
}

Snapshot Executor::save_image(std::uint32_t slot, const Snapshot* at,
                              std::span<std::byte* const> pages, std::size_t page_bytes,
                              std::size_t first) {
    return (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        auto n  = at ? at->position : s.position;
        // An image holds a sealed cache's pages below its position sealed.
        if (!at) {
            p.seal(s);
        } else if (p.sealed_kv) {
            p.seal(s, std::max(s.sealed, s.checkpoint_sealed), n, s.checkpoint_edges);
            s.checkpoint_sealed = std::max(s.checkpoint_sealed, n / std::uint32_t(kPagedKVPageSize));
        }
        p.image(s, n, at != nullptr, pages, page_bytes, false, first);
        return Snapshot{n};
    });
}

void Executor::load_image(std::uint32_t slot, const Snapshot& at, std::span<std::byte* const> pages,
                          std::size_t page_bytes) {
    (*impl_)([&](auto& p) {
        auto& s = p.sequences.at(slot);
        p.back(s, at.position);
        p.image(s, at.position, false, pages, page_bytes, true);
        s.position = at.position;
        s.sealed   = at.position / std::uint32_t(kPagedKVPageSize);
        p.image_floors.loaded(slot);
        s.held_at.reset();
        s.hold_wanted.reset();
    });
}

} // namespace ninfer::models::mistral5
