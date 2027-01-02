#include "runtime/engine/mistral5_core.h"
#include "runtime/engine/kv_page_pool.h"
#include "runtime/engine/shared_context.h"
#include "runtime/engine/alpsim_policy.h"
#include "runtime/engine/prefill_policy.h"
#include "runtime/engine/trace_writer.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/file_read_error.h"
#include "core/pinned_memory.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "models/expert_profile.h"
#include "models/kv_storage_name.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/processor.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/logprob_topk.h"
#include "ninfer/ops/readout_logprobs.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "runtime/contract/mtp_adaptive.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/draft_sampling.h"
#include "runtime/contract/grammar_masks.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/contract/rope_scaling.h"
#include "runtime/engine/bad_words_rewind.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/prompt_scores.h"
#include "runtime/engine/session_slots.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/worker_fault.h"
#include "runtime/engine/worker_recovery.h"
#include "runtime/engine/effective_thinking_budget.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/engine/host_memory.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/score_window.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/weight_values.h"
#include "text/structured_output.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <variant>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t elapsed_ns(Clock::time_point from, Clock::time_point to) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
}

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

// An image's token span in a prompt, named by the image's content digest and grid: a prefix with
// images is reused only where the same images fill the same spans.
using MediaMark = ContextMediaMark;

std::uint64_t image_key(const models::qwen3_5::VisionItem& item) {
    std::uint64_t key = 1469598103934665603ULL; // FNV-1a over the digest and grid
    const auto mix    = [&](std::uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            key ^= (value >> (8 * i)) & 0xFFu;
            key *= 1099511628211ULL;
        }
    };
    for (const std::uint8_t byte : item.content_digest) { mix(byte); }
    mix(std::uint64_t(item.grid.height));
    mix(std::uint64_t(item.grid.width));
    return key;
}

struct PrefixCheckpoints {
    static constexpr std::array<std::uint32_t, 6> kCheckpoints{
        256U, 1024U, 4096U, 16384U, 65536U, 262144U};
    std::array<std::uint64_t, 6> hashes{};
    std::uint8_t count = 0;
};

[[nodiscard]] PrefixCheckpoints compute_prefix_checkpoints(std::span<const TokenId> tokens) noexcept {
    PrefixCheckpoints out;
    if (tokens.empty()) { return out; }
    std::uint64_t h   = 14695981039346656037ULL;
    std::size_t idx   = 0;
    const std::size_t n = tokens.size();
    for (std::size_t ci = 0; ci < PrefixCheckpoints::kCheckpoints.size(); ++ci) {
        const std::size_t cp     = PrefixCheckpoints::kCheckpoints[ci];
        const std::size_t target = cp < n ? cp : n;
        for (; idx < target; ++idx) {
            const auto t = static_cast<std::uint32_t>(tokens[idx]);
            h ^= (t & 0xFFU);
            h *= 1099511628211ULL;
            h ^= ((t >> 8) & 0xFFU);
            h *= 1099511628211ULL;
            h ^= ((t >> 16) & 0xFFU);
            h *= 1099511628211ULL;
            h ^= ((t >> 24) & 0xFFU);
            h *= 1099511628211ULL;
        }
        out.hashes[out.count++] = h;
        if (cp >= n) { break; }
    }
    return out;
}

[[nodiscard]] std::uint32_t common_prefix_tokens(const PrefixCheckpoints& a,
                                                 const PrefixCheckpoints& b) noexcept {
    const std::uint8_t limit = std::min(a.count, b.count);
    std::uint8_t matched     = 0;
    while (matched < limit && a.hashes[matched] == b.hashes[matched]) { ++matched; }
    return matched > 0 ? PrefixCheckpoints::kCheckpoints[matched - 1U] : 0U;
}

bool request_error(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const RequestError&) { return true; } catch (const std::invalid_argument&) {
        return true;
    } catch (const text::GrammarViolation&) {
        // Raised by the output policy before anything of the round is committed.
        return true;
    } catch (...) {}
    return false;
}

} // namespace

template<class Instance>
struct SequenceCore<Instance>::Request {
    std::uint64_t id = 0;
    models::qwen3_5::PreparedPrompt prompt;
    std::vector<TokenId> prompt_tokens;
    models::qwen3_5::OutputSession output;
    PromptSummary prompt_summary;
    double prepare_seconds = 0.0;
    double vision_seconds  = 0.0;
    // Per-request telemetry fields (written to NINFER_TRACE_JSONL on finish).
    double restore_ms            = 0.0;
    double prefill_gpu_ms        = 0.0;
    std::uint32_t prefill_chunks = 0;
    std::uint32_t paced_chunks   = 0;
    std::uint32_t min_chunk_tok  = UINT32_MAX;
    std::uint32_t max_chunk_tok  = 0;
    std::uint32_t decode_rounds  = 0;
    std::uint32_t active_dec_start = 0;
    std::uint32_t active_pf_start  = 0;
    std::uint32_t peak_concurrent  = 0;
    std::uint32_t res_start        = 0;
    std::uint64_t kv_tok_start     = 0;
    std::uint64_t tg_hits_start    = 0;
    std::uint64_t tg_ng_start      = 0;
    std::uint64_t r0_cached_start  = 0;
    std::uint64_t exp_m_start      = 0;
    std::uint64_t exp_rb_start     = 0;
    std::uint64_t exp_cpu_start    = 0;
    std::uint64_t exp_br_start     = 0;
    const char* src_cache          = "cold";
    std::string pfx_hashes;
    PrefixCheckpoints pfx_cp;
    Clock::time_point last_tok_ts{};
    std::vector<float> tok_gaps_ms;
    ResolvedRequestOptions options;
    OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point deadline;
    Clock::time_point submitted;
    std::atomic<bool> cancelled{false};

    std::mutex mutex;
    std::condition_variable cv;
    std::optional<GenerationStart> stream_start;
    std::optional<PromptProgress> stream_progress;
    std::vector<std::variant<OutputDelta, GenerationTimingObservation>> events;
    bool response_done = false;
    std::exception_ptr error;
    GenerationResult result;
    std::string content, reasoning;
    std::vector<TokenLogprob> content_logprobs;
    // ExecutionOptions::prompt_logprobs: the prompt tokens' records, filled step by step as the
    // prompt runs (score_prompt).
    bool scores_prompt = false;
    std::vector<TokenLogprob> prompt_logprobs;

    std::uint32_t anchor_at = 0;
    bool reusable           = true;
    // The prompt's image spans, ascending.
    std::vector<MediaMark> media;
    // CacheRetentionHint::Disposable: no request continues where this one ends (a decision read),
    // so the store keeps no image of its end.
    bool disposable = false;
    bool saw_tool_call = false;
    // Engine::submit_branches: the prompt is the branches' shared prefix, and once it is in, each
    // branch runs from the snapshot at its end and its first token is read. branch_fed counts the
    // current branch's tokens fed, branch_results the branches read; the first branch's token and
    // record are what the content publishes.
    std::shared_ptr<const std::vector<runtime::ReadBranch>> branches;
    std::uint32_t branch_fed = 0;
    std::vector<BranchResult> branch_results;
    TokenId branch_token = 0;
    runtime::RawTokenLogprob branch_record;
    // With a grammar (structured output): the mask of the token it samples next, started once a
    // token is accepted when the request decodes plainly, else by the plain step that needs it. A
    // decode step runs without waiting for it: when the mask is late, the row's logits are kept
    // (saved_logits) and the token is sampled once the mask is ready. A speculative round fills
    // its own masks, one per column after its drafts.
    bool constrained = false;
    std::shared_ptr<runtime::GrammarMaskJob> mask;
    runtime::GrammarMaskCost mask_cost;
    bool awaiting_sample           = false;
    std::int32_t awaiting_purpose  = 0;
    // The last prompt chunk or accepted token, which the progress watchdog measures from.
    Clock::time_point progress;
    // Prefixes other prompts are expected to share (the end of the leading system messages, of
    // tool declarations, of a declared cache boundary) and the checkpoint of the prompt's last
    // messages, ascending and below anchor_at: a prompt chunk ends at each, and the state there
    // goes to the store for them.
    std::vector<std::uint32_t> shared_at;
    // Last image publication considered before the first prompt step.
    std::uint64_t seen_publication = 0;
    // The checkpoint among them (MessageCheckpoint), 0 for none.
    std::uint32_t checkpoint_at = 0;
    // Where the prompt departs from what a sequence or the store held when it was admitted (0:
    // nowhere past what it reuses), and the state kept at the prompt step's end before it, among
    // shared_at (place_departure; 0: none).
    std::uint32_t departs = 0, departure_at = 0;
    // The checkpoint as MessageCheckpoint::at places it in the last message, before
    // place_checkpoint() moves it to a prompt step's end (0: none), and where the template closes
    // that message.
    std::uint32_t message_checkpoint = 0, closed_at = 0;

    std::uint32_t slot         = 0;
    std::uint32_t reused       = 0;
    PrefixReusePath reuse_path = PrefixReusePath::Root;
    std::uint32_t prefilled    = 0;
    runtime::LookupIndex lookup_index;
    bool decoding              = false;
    bool penalties             = false;
    bool post_thinking         = false;
    std::uint32_t position     = 0;
    std::vector<TokenId> feed;
    // The tokens its sequence had read before the token that begins a stop string's match, and
    // whether the turn ended at that stop string inside a speculative round that still commits:
    // the sequence goes back to that many tokens after it.
    std::optional<std::size_t> hold_fed;
    bool stop_rewind = false;
    // A speculative round ended the request (its output policy, or a cancellation): it finishes
    // once the round has committed what its sequence keeps, so the session it reports is its
    // slot's.
    std::optional<FinishReason> finish_after_commit;
    // Banned words (bad_words) with rewinds: the tokens its sequence had read before the generated
    // token where a banned word's hold begins, and the purpose of the draw that took that token,
    // whose logits the slot's hold_logits keep. words_rewind: a rewind to that generated token
    // which a speculative round completes once it commits; redrawing: the deferred draw is the
    // rewind's.
    std::optional<std::size_t> words_fed;
    std::int32_t words_purpose = 0;
    std::optional<std::uint32_t> words_rewind;
    bool redrawing = false;
    std::vector<TokenId> generated;
    std::optional<GenerationBudget> budget;
    Clock::time_point admitted, prefill_start, prefill_end, first_token, last_token;
    // The prompt tokens and the prompt time the stats hold so far (count_prefill).
    std::uint32_t prefill_counted = 0;
    Clock::time_point prefill_counted_at;
    SpeculativeStats speculative;
    runtime::MtpAdaptiveSignal mtp_signal; // how far its drafts survive, with --adaptive-mtp
};

template<class Instance>
struct SequenceCore<Instance>::Impl {
    struct Slot {
        std::shared_ptr<Request> request;
        std::vector<TokenId> fed;
        std::vector<TokenId> anchor;
        // The image spans among `fed` and `anchor`.
        std::vector<MediaMark> media, anchor_media;
        // runtime::lookup_draft's copy source, as its distance from the end of `fed`.
        runtime::LookupCursor lookup_cursor;
        typename Instance::Snapshot snapshot;
        // What `anchor` is: the prompt's turn closure, or its end where a next turn keeps it
        // (the rewrite checkpoint's response replay).
        PrefixReusePath anchor_path = PrefixReusePath::PrivateTurnClosure;
        std::uint64_t last_used     = 0;
        Clock::time_point idle_since{};
        bool disposable             = false; // its last request's
    };

    struct SampleRow {
        const ResolvedSamplingParameters* params = nullptr;
        std::uint32_t position                   = 0;
        std::uint32_t slot                       = 0;
        bool counts                              = false;
        bool exempt_penalties                    = false;
        bool logprobs                            = false;
        const std::uint32_t* mask                = nullptr; // a grammar's next-token mask
        // The typed readout's token ids, on a request's first generated token only.
        const std::vector<TokenId>* readout = nullptr;
        // A token the row cannot take (<think> once an early close was applied).
        std::optional<TokenId> ban_token;
    };

    Instance& instance;
    DeviceContext& device;
    const std::uint32_t max_context;
    const KvCacheStorage kv_cache;
    const std::size_t max_outstanding;
    const std::chrono::milliseconds pending_timeout;
    const std::uint32_t domain;
    const bool structured_output;
    const bool reuse_prefixes;
    // The most drafts a round verifies per row, the drafter's or a context lookup's; 0 without
    // speculation.
    const std::uint32_t drafts;
    const std::uint32_t lookup_ngram; // --lookup-ngram: tokens a context lookup matches; 0 is off
    // A context lookup's drafts a round (--lookup-draft-tokens) and the model drafter's
    // (--draft-tokens).
    const std::uint32_t lookup_drafts, model_drafts;
    const SpeculativeBackend backend;
    // --draft-min-p: a draft round verifies through its first draft at or below this probability.
    const float draft_floor;
    const DiagnosticObserver diagnostics;

    mutable std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::deque<std::shared_ptr<Request>> pending;
    std::size_t outstanding = 0;
    bool stopping           = false;
    bool failed             = false;
    std::uint64_t next_id   = 1;

    // Whether a step of that many requests, all drafting, runs a round or a plain step.
    runtime::BatchSpeculationGate batch_gate;
    // With --adaptive-mtp, the drafter's drafts a round proposes, 1..model_drafts. Each request
    // verifies every draft its floor and budget leave: a plan that verified fewer of the drafts
    // already made (MtpPackedPlanner) cut a lone request to none on prose, where it stopped learning
    // its first draft's survival, and lost 1-3% on other prompts.
    std::optional<runtime::MtpAdaptiveBatchController> mtp_controller;
    mutable std::mutex stats_mutex;
    RuntimeStats stats;

    std::vector<Slot> slots;
    std::uint64_t use_clock                 = 0;

    // The context cache past the sequences (context_image_store.h): images of the prefixes they
    // give up (the state a turn closed at, and where a sequence ended), of shared prefixes and of
    // the checkpoint of a prompt's last messages. A prompt resumes from the longest stored prefix
    // when no free sequence serves more of it. The host pages are pinned at startup: pinning and
    // unpinning each image would stall every sequence, and the executor's stream orders a page's
    // reuse after the copies before it.
    using Store = ContextImageStore<typename Instance::Image>;
    Store store;
    // Each sequence\'s host pages that its state still holds (--host-cache-sharing).
    std::vector<typename Store::Lineage> lineages;
    // The host images' budget bytes that could not be pinned at startup (pin_reserve).
    std::uint64_t host_refused = 0;
    // Session slots (session_slots.h).
    SessionSlots session;
    // --prefix-cache-file: the store written at a clean stop and read at startup.
    std::filesystem::path cache_file;
    std::string cache_identity;
    PrefixCacheSaveControl cache_save;
    // An image holds the sliding rings whatever its length (53 MiB in F16), which copy back in a
    // few milliseconds against about 0.2 ms of prefill per token: the bound is the budget. A
    // conversation's prefixes are many and keep 1024 tokens or more; a shared prefix, which many
    // requests reuse, once its image pays (image_pays).
    static constexpr std::size_t kMinStoredTokens = 1024;
    // Host copies of an image each way, about PCIe 4.0 x16's; and the prefill time per token.
    static constexpr double kImageCopyBytesPerSecond = 12e9;
    static constexpr double kPrefillSecondsPerToken  = 2e-4;
    // The fewest tokens of a prompt step cut to the room a shared prompt pass has left.
    static constexpr std::uint32_t kMinSharedPiece = 64;
    static constexpr std::size_t kFastLaneMaxPromptTokens = 2048;
    static constexpr std::uint32_t kMaxFastLaneSkips      = 2;
    std::uint32_t fast_lane_skips           = 0;
    std::uint32_t decode_run                = 0;
    // Rounds that failed in a row and were recovered from (recover_from_failed_round): as many as
    // the Qwen3.5 core allows.
    RecoveryStreak recoveries{8, std::chrono::seconds(30)};
    std::uint32_t decode_rounds_per_prefill = 1;
    // Dynamic prefill pacing (--prefill-stall-budget-ms): zero-decoder fast path runs full
    // prefill_chunk untouched; active-decoder path caps steps to <=2048 (skipping borrow/give_back)
    // using zero-sync CUDA event GPU timing.
    std::uint32_t prefill_stall_budget_ms = 0;
    double prefill_ns_per_tok             = 330000.0; // ~3,000 tok/s prior, refined by live GPU events
    double last_prefill_step_ns           = 0.0;
    bool prefill_ev_warm                  = false;
    bool prefill_ev_pending               = false;
    std::uint32_t prefill_ev_tokens       = 0;
    cudaEvent_t prefill_ev_start          = nullptr;
    cudaEvent_t prefill_ev_end            = nullptr;
    // Wall-clock decode-vs-prefill duty-cycle tracker (Stage B3) and alpsim_policy.h preset
    // (Preset #2 Balanced by default; set NINFER_POLICY_LEGACY=1 for exact 9b72069d0 baseline).
    bool policy_legacy                    = false;
    policy::PolicyConfig policy_cfg       = policy::balanced_config();
    double decode_duty_share              = 0.30;
    double idle_spill_seconds             = 8.0;
    double decode_round_ns                = 20000000.0;
    double decode_burst_ns                = 0.0;
    double last_decode_burst_ms           = 0.0;
    double mtp_global_accept_ewma         = 0.70;
    mutable bool step_snap_valid          = false;
    std::uint32_t step_dec_active         = 0;
    mutable typename Instance::Executor::TelemetrySnapshot step_snap_cache{};
    std::shared_ptr<Request> prefill_ev_req;
    std::uint32_t prefill_ev_slot        = 0;
    std::uint32_t prefill_ev_pos         = 0;
    std::uint32_t prefill_ev_planned     = 0;
    std::uint32_t prefill_ev_dec_active  = 0;
    std::uint32_t prefill_ev_pf_wait     = 0;
    bool prefill_ev_paced                = false;
    double prefill_ev_wall_ms            = 0.0;
    double prefill_ev_dec_burst_ms       = 0.0;
    Clock::time_point prefill_ev_start_ts{};
    typename Instance::Executor::TelemetrySnapshot prefill_ev_snap_before{};
    Clock::time_point engine_start_ts    = Clock::now();
    // Always-on async bounded JSONL traces (req + high-res step events).
    runtime::AsyncJsonlWriter trace_writer;
    runtime::AsyncJsonlWriter step_trace_writer;

    DeviceBuffer sample_config, sample_position, sample_out, token_counts, score_targets, score_out;
    // A row's logits kept while its grammar mask is late (one per sequence), and those of the rows
    // sampled together afterwards, side by side.
    DeviceBuffer saved_logits, deferred_logits;
    // The logits that drew the token where a banned word's hold begins, one row per sequence.
    DeviceBuffer hold_logits;
    std::size_t vocab_rows = 0; // logits per row
    DeviceBuffer token_mask;
    DeviceBuffer logprob_ids, logprob_values, logprob_lse, logprob_flag;
    DeviceBuffer bf16_neg_mask; // BF16 -8192 (0xC600), the logit of a banned token (ban)
    DeviceBuffer readout_ids, readout_values;
    std::unique_ptr<PinnedHostBuffer> host_readout;
    std::unique_ptr<PinnedHostBuffer> host_mask, host_sample, host_logprobs;
    // EngineOptions::prompt_logprobs: a scored prompt's steps, a column per token.
    std::optional<runtime::PromptScores> prompt_scores;
    std::unique_ptr<WorkspaceArena> sample_workspace;
    // A speculative round's acceptance, a row per verified sequence: its drafts, the verification's
    // greedy targets, the live draft count and the tokens fed before the round, and the licensed
    // run (tokens, count, accepted drafts, last token); and every slot's token counts before the
    // round, which a round that keeps fewer tokens than it licensed restores.
    DeviceBuffer spec_drafts, spec_targets, spec_extents, spec_lengths, spec_licensed, spec_counts,
        spec_accepted, spec_anchors, spec_columns, counts_backup;
    std::unique_ptr<PinnedHostBuffer> host_spec;

    std::thread worker;

    Impl(Instance& i, DeviceContext& d, const EngineOptions& options)
        : instance(i), device(d), max_context(options.max_context), kv_cache(options.kv_cache),
          max_outstanding(std::size_t(options.max_concurrency) + options.max_pending_requests),
          pending_timeout(options.pending_timeout_ms),
          domain(i.model->resources().public_token_count),
          structured_output(options.structured_output),
          reuse_prefixes(i.executor->options().checkpoints), drafts(i.executor->verify_tokens()),
          lookup_ngram(options.speculative.lookup_ngram),
          lookup_drafts(i.executor->options().lookup_tokens),
          model_drafts(i.executor->draft_tokens()),
          backend(options.speculative.backend),
          draft_floor(options.speculative.draft_min_p.value_or(0.0F)),
          diagnostics(options.diagnostic_observer),
          slots(i.executor->options().sequences),
          decode_rounds_per_prefill(
              options.decode_rounds_per_prefill != 0
                  ? options.decode_rounds_per_prefill
                  : std::max<std::uint32_t>(1, i.executor->options().prefill_chunk / 64)) {
        if (model_drafts > 0 && options.speculative.mtp_policy == MtpDraftPolicy::Adaptive) {
            // Each draft is a step of the drafter's own, so the narrowest width is one.
            mtp_controller.emplace();
            mtp_controller->reset(model_drafts, 1);
        }
        if (reuse_prefixes) {
            // The host tier's budget, sized here once the weights are loaded when it is
            // automatic, and pinned now in whole pages.
            const ContextCacheOptions& cache = options.context_cache;
            const ContextCacheOptions sized  = resolve_auto_host_cache_now(cache, 0U, device);
            const std::uint64_t budget =
                sized.host_cache_budget_bytes.value_or(cache.host_kv_capacity_bytes);
            auto* executor            = i.executor.get();
            const std::string profile = context_image_profile(
                Instance::family, i.model->info().artifact_id, kv_cache, executor->image_bytes(0),
                executor->image_bytes(1),
                i.draft_identity(),
                cache.host_cache_sharing.value());
            store.configure(
                context_image_store_options(cache, budget, budget, profile, device,
                                            [executor](std::uint32_t position) {
                                                return executor->image_stable_bytes(position);
                                            }),
                profile,
                [executor](std::uint32_t position) { return executor->image_bytes(position); },
                [executor] { CUDA_CHECK(ninfer::wait_for_stream(executor->head_stream())); });
            lineages.resize(slots.size());
            host_refused   = store.pin_reserve();
            cache_file     = cache.hybrid.persistent_file;
            cache_identity = cache.hybrid.persistent_identity;
            cache_save     = cache.hybrid.persistent_save;
            restore_prefix_cache(store, cache_file, cache_identity, diagnostics);
            stats.host_kv_occupied_bytes = store.host_used();
        }
        const std::size_t rows = slots.size();
        // A sampling call's columns per row: one, or a verification's drafts and bonus.
        const std::size_t width = std::size_t(drafts) + 1;
        if (structured_output) {
            token_mask = DeviceBuffer(rows * width * mask_words() * sizeof(std::uint32_t));
            host_mask  = std::make_unique<PinnedHostBuffer>(rows * width * mask_words() *
                                                            sizeof(std::uint32_t));
        }
        // A prompt pass holds one logits column per request that ends its prompt there, and
        // finish_prompt() finds a request's column by this, with structured output or without.
        vocab_rows = static_cast<std::size_t>(instance.executor->logits(1).ne[0]);
        if (structured_output) {
            saved_logits    = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
            deferred_logits = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
            hold_logits     = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
        }
        sample_config   = DeviceBuffer(rows * sizeof(ops::SamplingConfig));
        sample_position = DeviceBuffer(rows * sizeof(std::int32_t));
        sample_out      = DeviceBuffer(rows * sizeof(std::int32_t));
        host_sample     = std::make_unique<PinnedHostBuffer>(
            rows * (sizeof(ops::SamplingConfig) + 2 * sizeof(std::int32_t)));
        token_counts  = DeviceBuffer(rows * domain * sizeof(std::int32_t));
        score_targets = DeviceBuffer(Instance::Executor::kMaxLogitRows * sizeof(std::int32_t));
        score_out     = DeviceBuffer(Instance::Executor::kMaxLogitRows * sizeof(float));
        const std::size_t top = rows * width * kMaximumTokenLogprobs;
        logprob_ids    = DeviceBuffer(top * sizeof(std::int32_t));
        logprob_values = DeviceBuffer(top * sizeof(float));
        logprob_lse    = DeviceBuffer(rows * width * sizeof(float));
        logprob_flag   = DeviceBuffer(sizeof(std::int32_t));
        readout_ids           = DeviceBuffer(rows * kMaximumReadoutTokens * sizeof(std::int32_t));
        readout_values        = DeviceBuffer(rows * kMaximumReadoutTokens * sizeof(float));
        host_readout = std::make_unique<PinnedHostBuffer>(rows * kMaximumReadoutTokens *
                                                          (sizeof(std::int32_t) + sizeof(float)));
        host_logprobs =
            std::make_unique<PinnedHostBuffer>(top * (sizeof(std::int32_t) + sizeof(float)));
        const std::int32_t enabled = 1;
        CUDA_CHECK(ninfer::copy_and_wait(logprob_flag.p, &enabled, sizeof(enabled),
                                         cudaMemcpyHostToDevice));
        if (options.prompt_logprobs) {
            prompt_scores.emplace(std::min(Instance::Executor::kMaxLogitRows,
                                           i.executor->options().prefill_chunk),
                                  static_cast<std::int32_t>(domain));
        }
        bf16_neg_mask = DeviceBuffer(sizeof(std::uint16_t));
        const std::uint16_t kBf16NegLarge = 0xC600U;
        CUDA_CHECK(ninfer::copy_and_wait(bf16_neg_mask.p, &kBf16NegLarge, sizeof(kBf16NegLarge),
                                         cudaMemcpyHostToDevice));
        std::size_t workspace = std::max<std::size_t>(
            {ops::sampling_workspace_capacity_bytes(static_cast<std::int32_t>(domain), 1,
                                                    static_cast<std::int32_t>(rows)),
             ops::logprob_topk_workspace_capacity_bytes(static_cast<std::int32_t>(domain),
                                                        static_cast<std::int32_t>(rows * width)),
             std::size_t{256}});
        if (drafts > 0) {
            workspace =
                std::max(workspace, ops::speculative_accept_coupled_drafts_workspace_capacity_bytes(
                                        static_cast<std::int32_t>(domain), 1,
                                        static_cast<std::int32_t>(drafts), 1,
                                        static_cast<std::int32_t>(rows)));
            const auto plane = [&](std::size_t count) {
                return DeviceBuffer(rows * count * sizeof(std::int32_t));
            };
            spec_drafts   = plane(drafts);
            spec_targets  = plane(width);
            spec_licensed = plane(width);
            spec_extents  = plane(1);
            spec_lengths  = plane(1);
            spec_counts   = plane(1);
            spec_accepted = plane(1);
            spec_anchors  = plane(1);
            spec_columns  = plane(1);
            counts_backup = DeviceBuffer(rows * domain * sizeof(std::int32_t));
            host_spec     = std::make_unique<PinnedHostBuffer>(rows * (drafts + width + 5) *
                                                               sizeof(std::int32_t));
        }
        sample_workspace = std::make_unique<WorkspaceArena>(workspace);
        if (const char* env_legacy = std::getenv("NINFER_POLICY_LEGACY")) {
            policy_legacy = (env_legacy[0] == '1' || env_legacy[0] == 't' ||
                             env_legacy[0] == 'T' || env_legacy[0] == 'y' ||
                             env_legacy[0] == 'Y');
        }
        prefill_stall_budget_ms              = options.prefill_stall_budget_ms;
        policy_cfg                           = policy_legacy ? policy::legacy_config()
                                                             : policy::balanced_config();
        policy_cfg.prefill_chunk             = i.executor->options().prefill_chunk;
        policy_cfg.decode_rounds_per_prefill = decode_rounds_per_prefill;
        if (policy_legacy) {
            policy_cfg.prefill_stall_budget_ms = static_cast<double>(prefill_stall_budget_ms);
            decode_duty_share                  = 0.35;
            idle_spill_seconds                 = 5.0;
        } else {
            if (prefill_stall_budget_ms > 0) {
                policy_cfg.prefill_stall_budget_ms = static_cast<double>(prefill_stall_budget_ms);
            }
            decode_duty_share  = policy_cfg.decode_duty_share;
            idle_spill_seconds = policy_cfg.idle_kv_spill_s;
        }
        if (const char* env_spill = std::getenv("NINFER_IDLE_KV_SPILL_S")) {
            char* end = nullptr;
            const double v = std::strtod(env_spill, &end);
            if (end != env_spill && v >= 0.0 && v <= 3600.0) {
                idle_spill_seconds         = v;
                policy_cfg.idle_kv_spill_s = v;
            }
        }
        if (const char* env_share = std::getenv("NINFER_DECODE_DUTY_SHARE")) {
            char* end = nullptr;
            const double parsed = std::strtod(env_share, &end);
            if (end != env_share && parsed >= 0.20 && parsed <= 0.85) {
                decode_duty_share            = parsed;
                policy_cfg.decode_duty_share = parsed;
            }
        }
        publish_diagnostic(
            diagnostics, DiagnosticLevel::Info,
            "scheduler policy: %s (stall_budget_ms=%.0f, duty_share=%.2f, idle_spill_s=%.1f, "
            "min_chunk=%u, max_chunk=%u)",
            policy_legacy ? "legacy" : "balanced", policy_cfg.prefill_stall_budget_ms,
            decode_duty_share, idle_spill_seconds, policy_cfg.min_paced_chunk,
            policy_cfg.max_paced_chunk);
        CUDA_CHECK(cudaEventCreate(&prefill_ev_start));
        CUDA_CHECK(cudaEventCreate(&prefill_ev_end));
        if (const char* env_trace = std::getenv("NINFER_TRACE_JSONL")) {
            if (env_trace[0] != '\0') {
                std::uint64_t max_mib = 50ULL;
                if (const char* e = std::getenv("NINFER_TRACE_MAX_MIB")) {
                    const long v = std::strtol(e, nullptr, 10);
                    if (v >= 1 && v <= 4096) { max_mib = static_cast<std::uint64_t>(v); }
                }
                trace_writer.open(env_trace, max_mib * 1024ULL * 1024ULL, 4, 4096);
            }
        }
        if (const char* env_steps = std::getenv("NINFER_TRACE_STEPS_JSONL")) {
            if (env_steps[0] != '\0') {
                std::uint64_t max_mib = 512ULL;
                int max_files         = 8;
                if (const char* e = std::getenv("NINFER_TRACE_STEPS_MAX_MIB")) {
                    const long v = std::strtol(e, nullptr, 10);
                    if (v >= 1 && v <= 4096) { max_mib = static_cast<std::uint64_t>(v); }
                }
                if (const char* e = std::getenv("NINFER_TRACE_STEPS_FILES")) {
                    const long v = std::strtol(e, nullptr, 10);
                    if (v >= 1 && v <= 32) { max_files = static_cast<int>(v); }
                }
                step_trace_writer.open(env_steps, max_mib * 1024ULL * 1024ULL, max_files, 16384);
            }
        }
        load_sampling_kernels();
        worker = std::thread([this] {
            const DeviceWaitWatch watched(device, "sequence worker");
            device.bind_to_current_thread();
            loop();
        });
    }

    ~Impl() {
        {
            std::lock_guard lock(queue_mutex);
            stopping = true;
        }
        queue_cv.notify_all();
        if (worker.joinable()) { worker.join(); }
        if (prefill_ev_start) { cudaEventDestroy(prefill_ev_start); }
        if (prefill_ev_end) { cudaEventDestroy(prefill_ev_end); }
        trace_writer.close();
        step_trace_writer.close();
    }

    [[nodiscard]] std::size_t mask_words() const noexcept { return (std::size_t(domain) + 31) / 32; }

    // Launches every sampling kernel a step or a speculative round may launch once now, on scratch
    // inputs. CUDA loads a kernel at its first launch, and a load while a decode or verification
    // graph waits on the device for the host experts' service waits for that graph, whose service
    // needs the driver lock the load holds: the first round after startup would never finish.
    void load_sampling_kernels() {
        const cudaStream_t stream = instance.executor->head_stream();
        const ops::SamplingConfig greedy{};
        CUDA_CHECK(ninfer::copy_and_wait(sample_config.p, &greedy, sizeof(greedy),
                                         cudaMemcpyHostToDevice));
        CUDA_CHECK(ninfer::fill_and_wait(sample_position.p, 0, sizeof(std::int32_t)));
        CUDA_CHECK(ninfer::fill_and_wait(token_counts.p, 0, token_counts.bytes));
        const Tensor scratch = instance.executor->logits(drafts + 1);
        CUDA_CHECK(ninfer::fill_and_wait(scratch.data, 0,
                                         std::size_t(scratch.ne[0]) * std::size_t(scratch.ne[1]) *
                                             dtype_size(scratch.dtype)));
        const auto* config  = static_cast<const ops::SamplingConfig*>(sample_config.p);
        const auto vocab    = static_cast<std::int32_t>(domain);
        const Tensor flag(logprob_flag.p, DType::I32, {1});
        const auto gather = [&](const Tensor& logits, std::int32_t columns, const Tensor* drafted) {
            Tensor ids(logprob_ids.p, DType::I32, {ops::kLogprobTopK, columns, 1});
            Tensor values(logprob_values.p, DType::FP32, {ops::kLogprobTopK, columns, 1});
            Tensor lse(logprob_lse.p, DType::FP32, {columns, 1});
            ops::logprob_topk(logits.view({logits.ne[0], columns, 1}), config, drafted, vocab, ids,
                              values, lse, flag, *sample_workspace, stream);
        };
        {
            const Tensor logits = instance.executor->logits(1);
            Tensor sampled(sample_out.p, DType::I32, {1});
            const Tensor logical(sample_position.p, DType::I32, {1});
            gather(logits, 1, nullptr);
            auto scope = sample_workspace->scope();
            ops::sample(logits, sampled, vocab, config, logical, ops::kSamplePurposeDecode,
                        *sample_workspace, stream);
            // The sampled id may be the non-finite marker; the zeroed position is a valid id.
            Tensor counts(token_counts.p, DType::I32, {vocab});
            ops::increment_token_counts(logical, counts, stream);
        }
        if (drafts > 0) {
            for (DeviceBuffer* plane : {&spec_drafts, &spec_extents, &spec_lengths, &spec_anchors}) {
                CUDA_CHECK(ninfer::fill_and_wait(plane->p, 0, plane->bytes));
            }
            // A round's width is its drafts and the bonus column, one draft to all of them.
            for (std::uint32_t k = 1; k <= drafts; ++k) {
                const auto columns  = static_cast<std::int32_t>(k + 1);
                const Tensor logits = instance.executor->logits(k + 1);
                const Tensor drafted(spec_drafts.p, DType::I32, {static_cast<std::int32_t>(k), 1});
                gather(logits, columns, &drafted);
                Tensor targets(spec_targets.p, DType::I32, {columns});
                ops::argmax(logits, targets, vocab, stream);
                Tensor extents(spec_extents.p, DType::I32, {1});
                Tensor lengths(spec_lengths.p, DType::I32, {1});
                Tensor anchors(spec_anchors.p, DType::I32, {1});
                Tensor licensed(spec_licensed.p, DType::I32, {columns, 1});
                Tensor counts(spec_counts.p, DType::I32, {1});
                Tensor accepted(spec_accepted.p, DType::I32, {1});
                auto scope = sample_workspace->scope();
                ops::speculative_accept_coupled_drafts(
                    targets.view({columns, 1}), logits.view({logits.ne[0], columns, 1}), drafted,
                    extents, lengths, anchors, licensed, counts, accepted, vocab, config,
                    *sample_workspace, stream);
            }
        }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        // Each request clears its own row of the counts; the scratch increment leaves no trace.
        CUDA_CHECK(ninfer::fill_and_wait(token_counts.p, 0, token_counts.bytes));
    }

    // A decoding request that accepts no token for this long fails with an explicit error rather
    // than holding its sequence, so a stall surfaces as errors. A prompt waiting for its chunks is
    // not measured: up to 64 prompts take their steps one at a time between decode rounds.
    static constexpr auto kProgressTimeout = std::chrono::seconds(120);
    Clock::time_point progress_checked{};

    // Starts the mask of a structured-output request's next token, from its grammar's state now.
    void schedule_mask(Request& r) {
        const auto grammar = r.output.grammar_state();
        if (grammar) { allow_rewinds(r); }
        r.mask = grammar ? runtime::GrammarMaskJob::start(*grammar, mask_words()) : nullptr;
    }

    // Banned words: whether the request may take its output back to where a banned word began
    // once its next round has read its positions (OutputSession::allow_bad_words_rewind). Before
    // the prompt, the first token's hold is the prompt's end, which the sequence can return to.
    void allow_rewinds(Request& r) {
        if (r.branches || !r.decoding) {
            r.output.allow_bad_words_rewind(!r.branches);
            return;
        }
        const auto& executor = *instance.executor;
        const std::uint32_t at    = executor.position(r.slot);
        const std::uint32_t ahead = std::max<std::uint32_t>(
            drafts + 1, static_cast<std::uint32_t>(r.feed.size()));
        const auto from =
            r.words_fed ? static_cast<std::uint32_t>(*r.words_fed) : at;
        r.output.allow_bad_words_rewind(from <= at &&
                                        at + ahead - from <= executor.rewind_reach(r.slot, from));
    }

    // After a structured request's accepted tokens: one that decodes plainly starts its next mask
    // now, a step ahead; one that speculates fills its round's columns during the verification.
    // A request whose token waits for a rewind's draw needs that token's mask.
    void next_mask(const std::shared_ptr<Request>& request) {
        Request& r = *request;
        if (r.constrained && active(request) &&
            (r.awaiting_sample || !(drafts > 0 && r.mask_cost.speculates()))) {
            schedule_mask(r);
        } else {
            r.mask.reset();
        }
    }

    [[nodiscard]] static bool mask_ready(const Request& r) { return !r.mask || r.mask->ready(); }

    // After its mask is ready: false (the request failed) when the grammar had no admissible token
    // or took over the budget.
    bool mask_usable(const std::shared_ptr<Request>& request) {
        const auto& job = request->mask;
        if (!job) { return true; }
        request->mask_cost.observe(job->seconds());
        const std::string problem = runtime::grammar_mask_problem(*job);
        if (problem.empty()) { return true; }
        fail(request, std::make_exception_ptr(RequestError(
                          RequestErrorKind::Unavailable, "structured output: " + problem)));
        return false;
    }

    // Fails each decoding request that has made no progress for kProgressTimeout.
    void check_progress() {
        const auto now = Clock::now();
        if (now - progress_checked < std::chrono::seconds(1)) { return; }
        progress_checked = now;
        for (const Slot& slot : slots) {
            const auto request = slot.request;
            if (!request || !request->decoding || now - request->progress < kProgressTimeout) {
                continue;
            }
            fail(request, std::make_exception_ptr(RequestError(
                              RequestErrorKind::Unavailable,
                              "inference request made no progress for " +
                                  std::to_string(kProgressTimeout.count()) + " s")));
        }
    }

    void complete(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->error         = std::move(error);
                request->response_done = true;
            }
        }
        request->cv.notify_all();
        std::lock_guard lock(queue_mutex);
        --outstanding;
    }

    void complete(const std::shared_ptr<Request>& request, GenerationResult result) {
        {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->result        = std::move(result);
                request->response_done = true;
            }
        }
        request->cv.notify_all();
        std::lock_guard lock(queue_mutex);
        --outstanding;
    }

    [[nodiscard]] bool any_active() const {
        return std::any_of(slots.begin(), slots.end(),
                           [](const Slot& slot) { return slot.request != nullptr; });
    }

    // Not a request's own error: the Engine stops serving, and the cause is logged here, where it
    // is the operator's only lead.
    void fail_engine(std::exception_ptr error) {
        const auto running = std::count_if(
            slots.begin(), slots.end(), [](const Slot& slot) { return slot.request != nullptr; });
        publish_diagnostic(diagnostics, DiagnosticLevel::Error,
                           "worker failure: %s - failing %td running request(s), the Engine "
                           "stops serving",
                           exception_text(error).c_str(), running);
        {
            std::lock_guard lock(queue_mutex);
            failed   = true;
            stopping = true;
        }
        for (auto& slot : slots) {
            if (slot.request) { complete(std::exchange(slot.request, {}), error); }
        }
        queue_cv.notify_all();
    }

    // A round that could not finish though the device is sound: a read of the model's files failed
    // (experts or n-gram rows), or the driver refused a copy of a sequence's kept state. Every
    // running request fails with it, their sequences keep nothing, and the Engine serves the queue
    // on: the next round reads again what it needs.
    void recover_from_failed_round(const std::exception_ptr& error) {
        if (!recoveries.record_failure(Clock::now())) { std::rethrow_exception(error); }
        auto& executor = *instance.executor;
        if constexpr (requires { executor.recover(); }) {
            executor.recover();
        } else {
            device.synchronize();
        }
        const std::string what = exception_text(error);
        const auto unavailable =
            std::make_exception_ptr(RequestError(RequestErrorKind::Unavailable, what));
        std::uint32_t failed_requests = 0;
        for (std::uint32_t s = 0; s < slots.size(); ++s) {
            if (!slots[s].request) { continue; }
            clear_session(s);
            complete(std::exchange(slots[s].request, {}), unavailable);
            ++failed_requests;
        }
        publish_diagnostic(diagnostics, DiagnosticLevel::Warning,
                           "%s; failed %u running request(s), serving on", what.c_str(),
                           failed_requests);
        std::lock_guard lock(stats_mutex);
        ++stats.engine_recoveries;
    }

    void recover_or_fail(const std::exception_ptr& error) {
        try {
            recover_from_failed_round(error);
        } catch (...) { fail_engine(std::current_exception()); }
    }

    void loop() {
        for (;;) {
            {
                std::unique_lock lock(queue_mutex);
                if (has_spillable_idle_kv()) {
                    queue_cv.wait_for(lock, std::chrono::seconds(1), [&] {
                        return stopping || !pending.empty() || any_active() || session.tasks.pending();
                    });
                } else {
                    queue_cv.wait(lock, [&] {
                        return stopping || !pending.empty() || any_active() || session.tasks.pending();
                    });
                }
                if (stopping) {
                    session.tasks.close(lock);
                    auto waiting = std::move(pending);
                    pending.clear();
                    lock.unlock();
                    const auto unavailable = std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is stopping"));
                    for (auto& item : waiting) { complete(item, unavailable); }
                    for (auto& slot : slots) {
                        if (slot.request) { complete(std::exchange(slot.request, {}), unavailable); }
                    }
                    persist();
                    publish_stats();
                    return;
                }
                session.tasks.run_queued(lock);
            }
            bool worked = true;
            try {
                // An admitted prompt shows as running while its first step computes, which
                // can take as long as the whole prompt.
                if (admit()) { publish_stats(); }
                worked = step();
                if (reclaim_idle_kv()) { worked = true; }
                check_progress();
                if (worked) { recoveries.record_success(); }
            } catch (const FileReadError&) {
                recover_or_fail(std::current_exception());
            } catch (...) {
                // The device may be in an unknown state, so the Engine fails with every request.
                fail_engine(std::current_exception());
            }
            publish_stats();
            if (!worked) {
                // Every active request waits for its grammar mask.
                std::unique_lock lock(queue_mutex);
                queue_cv.wait_for(lock, std::chrono::milliseconds(1),
                                  [&] { return stopping || !pending.empty(); });
            }
        }
    }

    void publish_queue() {
        std::lock_guard lock(queue_mutex);
        std::lock_guard stats_lock(stats_mutex);
        stats.waiting_requests = static_cast<std::uint32_t>(pending.size());
    }

    void publish_stats() {
        publish_slot_states(*this);
        std::uint32_t running = 0, prefilling = 0, decoding = 0;
        for (const Slot& slot : slots) {
            if (!slot.request) { continue; }
            ++running;
            ++(slot.request->decoding ? decoding : prefilling);
        }
        const std::uint64_t kv_tokens = device_kv_tokens(*this);
        std::lock_guard lock(queue_mutex);
        std::lock_guard stats_lock(stats_mutex);
        stats.waiting_requests      = static_cast<std::uint32_t>(pending.size());
        stats.running_requests      = running;
        stats.prefilling_requests   = prefilling;
        stats.decode_ready_requests = decoding;
        stats.device_kv_occupied_tokens = kv_tokens;
    }

    // Drops every stored image of a prefix of the request's prompt.
    void drop_stored_prefixes(const Request& r) {
        store.drop_if([&](const typename Store::Image& image) {
            return image.tokens.size() <= r.prompt_tokens.size() &&
                   std::equal(image.tokens.begin(), image.tokens.end(), r.prompt_tokens.begin());
        });
        std::lock_guard lock(stats_mutex);
        stats.host_kv_occupied_bytes = store.host_used();
    }

    // A clean stop: what the sequences hold goes to the store, the store to the prefix cache file,
    // and what only host pages hold to the disk tier. A failed Engine writes nothing.
    void persist() noexcept {
        if (failed || !store.enabled() || (cache_file.empty() && !store.has_disk_tier())) {
            return;
        }
        try {
            for (std::uint32_t s = 0; s < slots.size(); ++s) { retire(s); }
            if (!cache_file.empty()) {
                save_prefix_cache(store, cache_file, cache_identity, cache_save, diagnostics);
            }
            spill_to_disk_tier(store, diagnostics);
        } catch (...) {}
    }

    // Ends one request whose logits came out non-finite, or whose sampled or licensed token lies
    // outside the vocabulary: thrown where the request's own handler (fail) ends it alone, so the
    // other requests and the Engine go on. Before its first token the request may have computed
    // its prompt wrong or resumed from a wrong prefix, and no later logits have vouched for the
    // images it stored on the way: every stored prefix of its prompt goes, so the same prompt
    // computes again. Later the prompt's logits were finite, and its images stay.
    [[noreturn]] void throw_numerical_failure(const Request& r) {
        const std::string where =
            r.generated.empty() ? std::string("at the end of the prompt")
                                : "after " + std::to_string(r.generated.size()) + " generated tokens";
        if (r.generated.empty()) { drop_stored_prefixes(r); }
        publish_diagnostic(diagnostics, DiagnosticLevel::Error,
                           "request %llu: non-finite logits or a token outside the vocabulary %s - "
                           "ending the request",
                           static_cast<unsigned long long>(r.id), where.c_str());
        throw RequestError(RequestErrorKind::NumericalFailure,
                           "the model produced non-finite logits " + where);
    }

    void fail(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        if (!request_error(error)) { std::rethrow_exception(error); }
        Slot& slot = slots.at(request->slot);
        if (slot.request == request) {
            slot.request = nullptr;
            if (instance.executor->paged_kv()) { instance.executor->reset(request->slot); }
            forget(slot);
        }
        complete(request, std::move(error));
    }

    // The tokens `held` the prompt starts with, when its images among them are exactly
    // `held_media`.
    static std::uint32_t prefix_reuse(const std::vector<TokenId>& held,
                                      const std::vector<MediaMark>& held_media,
                                      const Request& prompt) {
        // A prompt's last token is fed, since its first sample needs the logits there; a
        // branched read's branches bring their own, so it can resume at its prompt's end.
        const auto& tokens     = prompt.prompt_tokens;
        const std::size_t most = prompt.branches ? tokens.size() : tokens.size() - 1;
        if (held.empty() || tokens.empty() || held.size() > most ||
            !std::equal(held.begin(), held.end(), tokens.begin())) {
            return 0;
        }
        std::size_t marks = 0;
        while (marks < prompt.media.size() && prompt.media[marks].begin < held.size()) { ++marks; }
        if (marks != held_media.size() ||
            !std::equal(held_media.begin(), held_media.end(), prompt.media.begin())) {
            return 0;
        }
        return static_cast<std::uint32_t>(held.size());
    }

    // Where the prompt departs from what a sequence read (`held`, with `held_media`): their
    // common prefix, at most what prefix_reuse() allows, cut back to the start of an image it
    // would split; 0 when the images before it differ.
    static std::uint32_t departure(const std::vector<TokenId>& held,
                                   const std::vector<MediaMark>& held_media,
                                   const Request& prompt) {
        const auto& tokens = prompt.prompt_tokens;
        if (held.empty() || tokens.empty()) { return 0; }
        const std::size_t most =
            std::min(held.size(), prompt.branches ? tokens.size() : tokens.size() - 1);
        std::size_t at = std::size_t(
            std::mismatch(held.begin(), held.begin() + std::ptrdiff_t(most), tokens.begin()).first -
            held.begin());
        for (const MediaMark& mark : held_media) {
            if (mark.begin < at && at < mark.begin + mark.count) { at = mark.begin; }
        }
        std::size_t a = 0, b = 0;
        while (a < held_media.size() && held_media[a].begin < at) { ++a; }
        while (b < prompt.media.size() && prompt.media[b].begin < at) { ++b; }
        if (a != b || !std::equal(held_media.begin(), held_media.begin() + std::ptrdiff_t(a),
                                  prompt.media.begin())) {
            return 0;
        }
        return static_cast<std::uint32_t>(at);
    }

    // A sequence that goes back to its first `n` tokens keeps the image spans that begin there.
    static void shorten(Slot& slot, std::size_t n) {
        slot.fed.resize(n);
        std::erase_if(slot.media, [n](const MediaMark& mark) { return mark.begin >= n; });
    }

    // The stored image that serves the most of the prompt, and how much.
    [[nodiscard]] std::pair<std::size_t, std::uint32_t> find_stored(const Request& prompt) const {
        return store.best([&](const typename Store::Image& image) {
            return prefix_reuse(image.tokens, image.media, prompt);
        });
    }

    // The message checkpoint at a prompt step's end when the steps copy or read the experts
    // (MessageCheckpoint::on_steps); where they stay on the GPU, as placed.
    [[nodiscard]] std::uint32_t checkpoint_on_steps(std::uint32_t at,
                                                    std::span<const std::uint32_t> frontiers,
                                                    std::span<const ContextMediaMark> media,
                                                    std::uint32_t from) const {
        if (instance.model->expert_residency() == ExpertResidency::Device) { return at; }
        return MessageCheckpoint::on_steps(at, frontiers, media, instance.executor->prompt_step(),
                                           from);
    }

    // Where the prompt departs furthest into what any sequence or stored image read (departure).
    [[nodiscard]] std::uint32_t furthest_departure(const Request& r) const {
        std::uint32_t most = 0;
        for (const Slot& held : slots) {
            if (held.request && !held.request->reusable) { continue; }
            most = std::max(most, departure(held.fed, held.media, r));
        }
        for (const auto& image : store.images()) {
            most = std::max(most, departure(image.tokens, image.media, r));
        }
        return most;
    }

    // The state before r.departs (on MessageCheckpoint's grain), kept for the next request of the
    // conversation, which likely keeps the prefix up to there and departs after it, where no
    // rewind or checkpoint would serve it (#547): placed where the prompt resumes before that
    // departure. A prompt step ends there, so with the experts off the GPU the prompt passes them
    // once more.
    void place_departure(Request& r, std::uint32_t from) const {
        if (r.departure_at != 0) {
            r.shared_at.erase(std::find(r.shared_at.begin(), r.shared_at.end(), r.departure_at));
            r.departure_at = 0;
        }
        const std::uint32_t at = r.departs / MessageCheckpoint::kGrain * MessageCheckpoint::kGrain;
        if (at <= from || at < kMinStoredTokens || at >= r.anchor_at || !image_pays(at)) {
            return;
        }
        for (const std::uint32_t other : kept_states(r)) {
            if (other + MessageCheckpoint::kSeparation > at &&
                at + MessageCheckpoint::kSeparation > other) {
                return;
            }
        }
        r.departure_at = at;
        r.shared_at.insert(std::upper_bound(r.shared_at.begin(), r.shared_at.end(), at), at);
    }

    // Two prompts that wait at the same time and part inside a message, where neither has a
    // boundary to share: both get one at the last end of a prompt chunk before their fork, so the
    // first saves its state there and the other goes on from it (waiting_for) instead of computing
    // the same tokens again. A chunk ends there in both prompts anyway, so each computes in the
    // same chunks, and to the same values, as it would alone.
    void share_fork(Request& r) {
        if (!reuse_prefixes || !r.reusable || r.branches || !r.media.empty() || !store.enabled()) {
            return;
        }
        const std::uint32_t chunk = instance.executor->options().prefill_chunk;
        for (Slot& slot : slots) {
            if (!slot.request || slot.request.get() == &r) { continue; }
            Request& peer = *slot.request;
            if (peer.decoding || !peer.reusable || peer.branches || !peer.media.empty() ||
                false) {
                continue;
            }
            const std::uint32_t fork = departure(peer.prompt_tokens, peer.media, r);
            const auto last_end      = [&](const Request& q) {
                return MessageCheckpoint::on_steps(fork, q.shared_at, q.media, chunk, q.prefilled);
            };
            const std::uint32_t at = last_end(r);
            if (at < kMinStoredTokens || at != last_end(peer) || at >= r.anchor_at ||
                at >= peer.anchor_at || !image_pays(at)) {
                continue;
            }
            // A boundary of both past this one serves them better.
            const bool served = std::ranges::any_of(r.shared_at, [&](std::uint32_t cut) {
                return at < cut && cut <= fork &&
                       std::binary_search(peer.shared_at.begin(), peer.shared_at.end(), cut);
            });
            if (served) { continue; }
            for (Request* q : {&r, &peer}) {
                const auto where = std::upper_bound(q->shared_at.begin(), q->shared_at.end(), at);
                q->shared_at.insert(where, at);
            }
        }
    }

    // Whether `peer`, whose prompt is running, will store a state that `r` can go on from: the one
    // at r's next boundary, which `peer` has not reached yet.
    [[nodiscard]] bool waiting_for(const Request& r, const Request& peer) const {
        if (!reuse_prefixes || !r.reusable || !peer.reusable) {
            return false;
        }
        const std::uint32_t cut = store.next_frontier(r.shared_at, r.prefilled, r.reused);
        return cut != 0 && peer.prefilled < cut &&
               std::binary_search(peer.shared_at.begin(), peer.shared_at.end(), cut) &&
               std::equal(r.prompt_tokens.begin(), r.prompt_tokens.begin() + cut,
                          peer.prompt_tokens.begin());
    }

    // The states a request keeps besides its checkpoint: the shared prefixes, and the anchor when
    // it moved inside the last message's closure.
    [[nodiscard]] static std::vector<std::uint32_t> kept_states(const Request& r) {
        std::vector<std::uint32_t> kept = r.shared_at;
        if (r.checkpoint_at != 0) {
            kept.erase(std::find(kept.begin(), kept.end(), r.checkpoint_at));
        }
        if (r.anchor_at < r.closed_at) {
            kept.insert(std::upper_bound(kept.begin(), kept.end(), r.anchor_at), r.anchor_at);
        }
        return kept;
    }

    // The message checkpoint on the prompt steps that run from `from`: placed when the request is
    // made (from 0) and again where its prompt resumes, whose steps would otherwise end on both
    // sides of a checkpoint placed for steps from 0 and add one.
    void place_checkpoint(Request& r, std::uint32_t from) const {
        const std::vector<std::uint32_t> kept = kept_states(r);
        if (r.checkpoint_at != 0) {
            r.shared_at.erase(std::find(r.shared_at.begin(), r.shared_at.end(), r.checkpoint_at));
            r.checkpoint_at = 0;
        }
        if (r.message_checkpoint == 0) { return; }
        if (const std::uint32_t at = checkpoint_on_steps(r.message_checkpoint, kept, r.media, from);
            at > from && at >= kMinStoredTokens && at < r.anchor_at && image_pays(at) &&
            !std::binary_search(r.shared_at.begin(), r.shared_at.end(), at)) {
            r.checkpoint_at = at;
            r.shared_at.insert(std::upper_bound(r.shared_at.begin(), r.shared_at.end(), at), at);
        }
    }

    // Whether a shared prefix or a checkpoint of `tokens` is worth an image: saving it and copying
    // it back take less time than computing its tokens again. The prompt's chunks end where such
    // images lie, so the answer depends on the prefix alone, never on what ran before or beside it:
    // a prompt computes in the same chunks, and to the same values, under any load.
    [[nodiscard]] bool image_pays(std::uint32_t tokens) const {
        const double copy =
            2.0 * double(instance.executor->image_bytes(tokens)) / kImageCopyBytesPerSecond;
        return double(tokens) * kPrefillSecondsPerToken > copy;
    }

    // Keeps the state of sequence `s` up to `tokens` (its live state, or its checkpoint `at`) in
    // the store, unless the store already holds that prefix or it is too short to be worth it.
    void store_image(std::uint32_t s, const std::vector<TokenId>& tokens,
                     const std::vector<MediaMark>& media, const typename Instance::Snapshot* at,
                     PrefixReusePath path) {
        if (!store.enabled()) { return; }
        const bool frontier = path == PrefixReusePath::SharedStablePrefix ||
                              path == PrefixReusePath::PrivateLongAnchor;
        if (frontier ? !image_pays(static_cast<std::uint32_t>(tokens.size()))
                     : tokens.size() < kMinStoredTokens) {
            return;
        }
        auto& executor      = *instance.executor;
        const auto position = at != nullptr ? at->position : executor.position(s);
        if (position != tokens.size()) { return; } // the state holds other tokens
        store.trim(lineages[s], executor.take_image_floor(s));
        const auto t0 = Clock::now();
        const auto sb = step_trace_writer.enabled() ? executor.telemetry_snapshot()
                                                    : typename Instance::Executor::TelemetrySnapshot{};
        const auto bytes = store.put(
            tokens, media, path, position, lineages[s],
            [&](std::span<std::byte* const> pages, std::size_t page_bytes, std::size_t first) {
                return executor.save_image(s, at, pages, page_bytes, first);
            });
        if (!bytes) { return; }
        if (step_trace_writer.enabled()) {
            const auto t1 = Clock::now();
            const auto sa = executor.telemetry_snapshot();
            std::uint32_t dec_n = 0, pf_n = 0;
            for (const Slot& sl : slots) {
                if (!sl.request) { continue; }
                if (sl.request->decoding) { ++dec_n; } else { ++pf_n; }
            }
            char buf[512];
            const int n = std::snprintf(
                buf, sizeof(buf),
                "{\"ev\":\"d2h\",\"t_ns\":%lld,\"slot\":%u,\"kv_tok\":%u,\"bytes\":%zu,"
                "\"wall_ms\":%.2f,\"res_b\":%u,\"res_a\":%u,\"r0_cb\":%llu,\"r0_ca\":%llu,"
                "\"kv_after\":%llu,\"dec_a\":%u,\"pf_a\":%u}\n",
                static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - engine_start_ts).count()),
                s, position, *bytes, seconds(t0, t1) * 1e3,
                sb.residency_mask, sa.residency_mask,
                static_cast<unsigned long long>(sb.r0_cached_slots),
                static_cast<unsigned long long>(sa.r0_cached_slots),
                static_cast<unsigned long long>(sa.kv_tokens), dec_n, pf_n);
            if (n > 0 && static_cast<std::size_t>(n) < sizeof(buf)) {
                step_trace_writer.write(buf, static_cast<std::size_t>(n));
            }
        }
        std::lock_guard lock(stats_mutex);
        stats.state_d2h_count += 1;
        stats.state_d2h_bytes += *bytes;
        stats.host_kv_occupied_bytes = store.host_used();
    }

    // Keeps what sequence `s` holds before its state goes: the prefix its last prompt's turn
    // closed at, and where it ended.
    void retire(std::uint32_t s) {
        Slot& slot          = slots[s];
        const bool anchored = !slot.anchor.empty() && slot.anchor.size() <= slot.fed.size() &&
                              std::equal(slot.anchor.begin(), slot.anchor.end(), slot.fed.begin());
        if (anchored) {
            store_image(s, slot.anchor, slot.anchor_media, &slot.snapshot, slot.anchor_path);
        }
        if (slot.fed != slot.anchor && !slot.disposable) {
            store_image(s, slot.fed, slot.media, nullptr, PrefixReusePath::PrivateEndpoint);
        }
    }

    // Loads the stored image of `tokens` and `media` into sequence `s`; false when the store no
    // longer holds it.
    bool restore_stored(std::uint32_t s, const std::vector<TokenId>& tokens,
                        const std::vector<MediaMark>& media, double* elapsed_ms = nullptr) {
        auto& executor   = *instance.executor;
        const auto t0 = Clock::now();
        const auto sb = step_trace_writer.enabled() ? executor.telemetry_snapshot()
                                                    : typename Instance::Executor::TelemetrySnapshot{};
        const auto bytes = store.load(
            tokens, media, lineages[s],
            [&](const typename Instance::Image& header, std::span<std::byte* const> pages,
                std::size_t page_bytes) { executor.load_image(s, header, pages, page_bytes); });
        if (!bytes) { return false; }
        const auto t1 = Clock::now();
        const double restore_wall_ms = seconds(t0, t1) * 1e3;
        if (elapsed_ms != nullptr) { *elapsed_ms += restore_wall_ms; }
        if (step_trace_writer.enabled()) {
            const auto sa = executor.telemetry_snapshot();
            std::uint32_t dec_n = 0, pf_n = 0;
            for (const Slot& sl : slots) {
                if (!sl.request) { continue; }
                if (sl.request->decoding) { ++dec_n; } else { ++pf_n; }
            }
            char buf[512];
            const int n = std::snprintf(
                buf, sizeof(buf),
                "{\"ev\":\"restore\",\"t_ns\":%lld,\"slot\":%u,\"kv_tok\":%zu,\"bytes\":%zu,"
                "\"wall_ms\":%.2f,\"res_b\":%u,\"res_a\":%u,\"r0_cb\":%llu,\"r0_ca\":%llu,"
                "\"kv_after\":%llu,\"dec_a\":%u,\"pf_a\":%u}\n",
                static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - engine_start_ts).count()),
                s, tokens.size(), *bytes, restore_wall_ms,
                sb.residency_mask, sa.residency_mask,
                static_cast<unsigned long long>(sb.r0_cached_slots),
                static_cast<unsigned long long>(sa.r0_cached_slots),
                static_cast<unsigned long long>(sa.kv_tokens), dec_n, pf_n);
            if (n > 0 && static_cast<std::size_t>(n) < sizeof(buf)) {
                step_trace_writer.write(buf, static_cast<std::size_t>(n));
            }
        }
        std::lock_guard lock(stats_mutex);
        stats.state_h2d_count += 1;
        stats.state_h2d_bytes += *bytes;
        stats.host_kv_occupied_bytes = store.host_used();
        return true;
    }

    // Sequence `s` resumes from the stored image of `tokens` and `media`, as a request would;
    // false when the store no longer holds it.
    bool resume_stored(std::uint32_t s, const std::vector<TokenId>& tokens,
                       const std::vector<MediaMark>& media) {
        auto& executor = *instance.executor;
        hold_context(s, static_cast<std::uint32_t>(tokens.size()));
        if (!restore_stored(s, tokens, media)) { return false; }
        if (executor.paged_kv()) {
            executor.trim_pages(s, static_cast<std::uint32_t>(tokens.size()));
        }
        Slot& slot  = slots[s];
        slot.fed    = tokens;
        slot.media  = media;
        slot.anchor.clear();
        slot.anchor_media.clear();
        slot.disposable = false;
        return true;
    }

    // Sequence `s` holds nothing.
    void clear_session(std::uint32_t s) {
        instance.executor->reset(s);
        forget(slots[s]);
    }

    // Idle sequence `s` gives its KV pages back, what it holds going to the store first.
    void release(std::uint32_t s) {
        if (reuse_prefixes) { retire(s); }
        clear_session(s);
    }

    [[nodiscard]] bool has_spillable_idle_kv() const {
        if (!store.enabled() || !reuse_prefixes || idle_spill_seconds <= 0.0) { return false; }
        if (instance.executor->telemetry_snapshot().residency_mask == 3U) { return false; }
        for (const Slot& slot : slots) {
            if (!slot.request && slot.fed.size() >= kMinStoredTokens &&
                slot.idle_since != Clock::time_point{}) {
                return true;
            }
        }
        return false;
    }

    // Proactively clones idle slots to L2 host cache and unmaps their GPU KV when experts are
    // evicted (residency_mask < 3), letting delivery->grow_cache() pull experts back into HBM2.
    bool reclaim_idle_kv() {
        if (!store.enabled() || !reuse_prefixes || idle_spill_seconds <= 0.0) { return false; }
        const auto snap = instance.executor->telemetry_snapshot();
        if (snap.residency_mask == 3U) { return false; }
        const auto now = Clock::now();
        std::optional<std::uint32_t> victim;
        std::size_t victim_tokens = 0;
        for (std::uint32_t i = 0; i < slots.size(); ++i) {
            const Slot& slot = slots[i];
            if (slot.request || slot.fed.size() < kMinStoredTokens ||
                slot.idle_since == Clock::time_point{}) {
                continue;
            }
            if (seconds(slot.idle_since, now) < idle_spill_seconds) { continue; }
            if (!victim || slot.fed.size() > victim_tokens) {
                victim        = i;
                victim_tokens = slot.fed.size();
            }
        }
        if (!victim) { return false; }
        const auto spill_t0 = Clock::now();
        release(*victim);
        slots[*victim].idle_since = Clock::time_point{};
        const auto spill_t1 = Clock::now();
        const auto after = instance.executor->telemetry_snapshot();
        if (step_trace_writer.enabled()) {
            std::uint32_t dec_n = 0, pf_n = 0;
            for (const Slot& sl : slots) {
                if (!sl.request) { continue; }
                if (sl.request->decoding) { ++dec_n; } else { ++pf_n; }
            }
            char buf[512];
            const int n = std::snprintf(
                buf, sizeof(buf),
                "{\"ev\":\"spill\",\"t_ns\":%lld,\"slot\":%u,\"kv_tok\":%zu,"
                "\"wall_ms\":%.2f,\"res_b\":%u,\"res_a\":%u,\"r0_cb\":%llu,\"r0_ca\":%llu,"
                "\"kv_after\":%llu,\"dec_a\":%u,\"pf_a\":%u}\n",
                static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(spill_t1 - engine_start_ts).count()),
                *victim, victim_tokens, seconds(spill_t0, spill_t1) * 1e3,
                snap.residency_mask, after.residency_mask,
                static_cast<unsigned long long>(snap.r0_cached_slots),
                static_cast<unsigned long long>(after.r0_cached_slots),
                static_cast<unsigned long long>(after.kv_tokens), dec_n, pf_n);
            if (n > 0 && static_cast<std::size_t>(n) < sizeof(buf)) {
                step_trace_writer.write(buf, static_cast<std::size_t>(n));
            }
        }
        publish_diagnostic(diagnostics, DiagnosticLevel::Info,
                           "idle_kv_spill: slot %u (%zu tok) -> L2 host cache (res %u -> %u, kv %llu)",
                           *victim, victim_tokens, snap.residency_mask, after.residency_mask,
                           static_cast<unsigned long long>(after.kv_tokens));
        return true;
    }

    static void forget(Slot& slot) {
        slot.fed.clear();
        slot.anchor.clear();
        slot.media.clear();
        slot.anchor_media.clear();
    }

    // The sequences may share their attention caches' room: the pages of a KV page pool
    // (--kv-page-budget, runtime/engine/kv_page_pool.h), or Flint's and Mistral 5's growing caches
    // beside an elastic expert cache (Executor::shared_bytes, runtime/engine/shared_context.h), as
    // Qwen3.8-Flash-Next's share their sparse-attention KV. A request holds the rows of its prompt
    // and output while it runs, and an idle sequence keeps its rows until a request needs them.
    static constexpr bool kSharesContext = requires(const Instance& i) {
        i.executor->shared_bytes();
        i.executor->context_bytes(0U);
        i.executor->backed_positions(0U);
    };

    // The positions request `r` holds while it runs: its prompt, its output and a speculative
    // round past them (a read's branches, up to max_context).
    [[nodiscard]] std::uint32_t context_grant(const Request& r) const {
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        if (r.branches || prompt_n >= max_context) { return max_context; }
        const std::uint64_t output = effective_output_capacity(
            r.options.execution.requested_output_tokens, max_context, prompt_n);
        return static_cast<std::uint32_t>(
            std::min<std::uint64_t>(max_context, std::uint64_t(prompt_n) + output + drafts + 2));
    }

    // Whether sequence `s` can hold request `r`'s rows beside those of the running requests, the
    // idle sequences giving theirs back (hold_context). Always true where nothing is shared.
    [[nodiscard]] bool context_fits(const Request& r, std::uint32_t s) const {
        if (instance.executor->paged_kv()) {
            return runtime::kv_pages_fit(*instance.executor, slots, s, context_grant(r));
        }
        if constexpr (kSharesContext) {
            return runtime::shared_context_fits(*instance.executor, slots, s, context_grant(r),
                                                [&](const Request& q) { return context_grant(q); });
        } else {
            return true;
        }
    }

    // Gives sequence `s` room for its first `positions` positions, taking it from the idle
    // sequences, the least recently used first: what each holds goes to the prefix store before
    // its rows do.
    void hold_context(std::uint32_t s, std::uint32_t positions) {
        if (auto& executor = *instance.executor; executor.paged_kv()) {
            if (!runtime::kv_pages_fit(executor, slots, s, positions)) {
                throw RequestError(RequestErrorKind::Overloaded,
                                   "the KV page pool has no room left beside the running requests");
            }
            runtime::grant_kv_pages(executor, slots, s, positions,
                                    [&](std::uint32_t i) { release(i); });
            return;
        }
        if constexpr (kSharesContext) {
            runtime::hold_shared_context(
                *instance.executor, slots, s, positions,
                [&](const Request& q) { return context_grant(q); },
                [&](std::uint32_t i) { release(i); });
        }
    }

    // The reuse path of an anchor at the request's anchor_at: its turn closure before the prompt's
    // end, else the end, which the template keeps for a next turn.
    static PrefixReusePath anchor_path(const Request& r) {
        return r.anchor_at < r.prompt_tokens.size() ? PrefixReusePath::PrivateTurnClosure
                                                   : PrefixReusePath::PrivateResponseReplay;
    }

    [[nodiscard]] std::uint32_t reuse(const Slot& slot, const Request& prompt) const {
        if (!reuse_prefixes || !prompt.reusable) { return 0; }
        return std::max(prefix_reuse(slot.fed, slot.media, prompt),
                        prefix_reuse(slot.anchor, slot.anchor_media, prompt));
    }

    // Cost of evicting an idle slot with no prefix reuse: keep large warm sessions resident on
    // device instead of dumping them to host RAM for a tiny auxiliary request.
    [[nodiscard]] static std::size_t eviction_cost(const Slot& slot) noexcept {
        if (slot.fed.empty() && slot.anchor.empty()) { return 0; }
        if (slot.disposable) { return 1; }
        return std::max(slot.fed.size(), slot.anchor.size());
    }

    // Best idle sequence for prompt: highest prefix reuse first, then lowest eviction cost
    // (preserving large warm sessions over tiny/empty slots), with LRU tie-breaking.
    [[nodiscard]] std::optional<std::uint32_t> best_idle_slot(const Request& prompt) const {
        std::optional<std::uint32_t> best;
        for (std::uint32_t s = 0; s < slots.size(); ++s) {
            if (slots[s].request) { continue; }
            if (!best) {
                best = s;
                continue;
            }
            const auto candidate = reuse(slots[s], prompt);
            const auto current   = reuse(slots[*best], prompt);
            if (candidate != current) {
                if (candidate > current) { best = s; }
                continue;
            }
            const auto cand_cost = eviction_cost(slots[s]);
            const auto curr_cost = eviction_cost(slots[*best]);
            // Group small slots (<=4K) together so normal LRU rotation still applies among them,
            // while strictly protecting large sessions from eviction by cold/aux requests.
            const auto cand_tier = cand_cost <= 1 ? cand_cost : (cand_cost <= 4096 ? 2 : cand_cost);
            const auto curr_tier = curr_cost <= 1 ? curr_cost : (curr_cost <= 4096 ? 2 : curr_cost);
            if (cand_tier < curr_tier ||
                (cand_tier == curr_tier && slots[s].last_used < slots[*best].last_used)) {
                best = s;
            }
        }
        return best;
    }

    // Moves queued requests into free sequences; returns whether a request left the queue.
    bool admit() {
        bool moved = false;
        for (;;) {
            std::optional<std::uint32_t> best;
            std::shared_ptr<Request> request;
            {
                std::lock_guard lock(queue_mutex);
                if (pending.empty()) { return moved; }
                const auto now = Clock::now();
                std::uint32_t active_slots = 0;
                for (const Slot& sl : slots) {
                    if (sl.request) { ++active_slots; }
                }
                if (active_slots >= slots.size()) { return moved; }

                // Estimate cached prompt tokens (accounting for both on-slot prefix reuse and
                // host-cached prefix images) so 99%-cached long agentic turns qualify for fast-lane.
                const auto reused_tokens = [&](const Request& req, std::uint32_t s) -> std::uint32_t {
                    std::uint32_t reused_n = reuse(slots[s], req);
                    if (reuse_prefixes && req.reusable) {
                        reused_n = std::max(reused_n, find_stored(req).second);
                    }
                    return reused_n;
                };

                std::size_t chosen = 0;
                if (policy_legacy) {
                    const Request& head   = *pending.front();
                    auto head_slot        = best_idle_slot(head);
                    if (!head_slot) { return moved; }
                    const bool head_expired = now > head.deadline;
                    const bool head_fits    = head_expired || context_fits(head, *head_slot);
                    bool took_fast_lane     = false;
                    const auto uncached_tokens = [&](const Request& req, std::uint32_t s) -> std::size_t {
                        const std::size_t reused_n = reused_tokens(req, s);
                        return req.prompt_tokens.size() > reused_n
                                   ? (req.prompt_tokens.size() - reused_n)
                                   : 0U;
                    };
                    const std::size_t head_uncached = uncached_tokens(head, *head_slot);

                    // Fast-lane admission & backfill for short or heavily-cached turns
                    // (<= 2K uncached prompt tokens): jump ahead of a larger cold queued request
                    // (bounded to prevent starvation), or backfill past a head blocked on shared KV room.
                    if (!head_expired && pending.size() > 1 &&
                        (!head_fits || (head_uncached > kFastLaneMaxPromptTokens &&
                                        fast_lane_skips < kMaxFastLaneSkips))) {
                        for (std::size_t idx = 1; idx < pending.size(); ++idx) {
                            const Request& cand = *pending[idx];
                            auto slot           = best_idle_slot(cand);
                            if (!slot) { continue; }
                            if (uncached_tokens(cand, *slot) > kFastLaneMaxPromptTokens) { continue; }
                            if (context_fits(cand, *slot)) {
                                chosen         = idx;
                                best           = slot;
                                took_fast_lane = true;
                                break;
                            }
                        }
                    }
                    if (!took_fast_lane) {
                        if (!head_fits) { return moved; }
                        best            = head_slot;
                        fast_lane_skips = 0;
                    } else if (head_fits) {
                        ++fast_lane_skips;
                    }
                } else {
                    // Preset #2 Balanced: policy::should_admit() (ThreeLaneLpm + starvation guard).
                    std::vector<policy::AdmissionCandidate> cands;
                    std::vector<std::optional<std::uint32_t>> cand_slots;
                    cands.reserve(pending.size());
                    cand_slots.reserve(pending.size());
                    for (std::size_t i = 0; i < pending.size(); ++i) {
                        const Request& req = *pending[i];
                        auto sl            = best_idle_slot(req);
                        cand_slots.push_back(sl);
                        policy::AdmissionCandidate c;
                        c.id            = req.id;
                        c.prefix_hash   = req.pfx_cp.count > 0 ? req.pfx_cp.hashes[0] : 0ULL;
                        c.prompt_tokens = static_cast<std::uint32_t>(req.prompt_tokens.size());
                        c.cached_tokens = sl ? std::min(reused_tokens(req, *sl), c.prompt_tokens)
                                             : 0U;
                        std::uint32_t max_shared = 0;
                        for (std::size_t j = 0; j < pending.size(); ++j) {
                            if (j != i) {
                                max_shared = std::max(
                                    max_shared, common_prefix_tokens(req.pfx_cp, pending[j]->pfx_cp));
                            }
                        }
                        c.shared_prefix_tokens = max_shared;
                        c.queue_age_s          = std::max(0.0, seconds(req.submitted, now));
                        c.expired              = now > req.deadline;
                        c.fits_context = sl.has_value() && (c.expired || context_fits(req, *sl));
                        cands.push_back(c);
                    }
                    policy::AdmissionState st;
                    st.active_slots        = active_slots;
                    st.max_slots           = static_cast<std::uint32_t>(slots.size());
                    st.fast_lane_skips     = fast_lane_skips;
                    st.max_fast_lane_skips = kMaxFastLaneSkips;
                    const auto dec         = policy::should_admit(policy_cfg, cands, st);
                    fast_lane_skips        = dec.next_fast_lane_skips;
                    if (!dec.admit || dec.index >= pending.size() || !cand_slots[dec.index]) {
                        return moved;
                    }
                    chosen = dec.index;
                    best   = cand_slots[dec.index];
                }
                request = std::move(pending[chosen]);
                pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(chosen));
                moved = true;
            }
            if (Clock::now() > request->deadline) {
                complete(request, std::make_exception_ptr(
                                      RequestError(RequestErrorKind::QueueTimeout,
                                                   "inference request expired in the queue")));
                continue;
            }
            try {
                begin(request, *best);
            } catch (...) {
                const std::exception_ptr error = std::current_exception();
                // The requests that hold a slot end with the round; this one may not hold one yet.
                if (!request_error(error) && slots[*best].request != request) {
                    complete(request, error);
                }
                fail(request, error);
            }
        }
    }

    void begin(const std::shared_ptr<Request>& request, std::uint32_t s) {
        Request& r          = *request;
        Slot& slot          = slots[s];
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        r.slot              = s;
        if (prompt_n == 0) { throw std::invalid_argument("prepared prompt is empty"); }
        if (prompt_n > max_context) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "prepared prompt exceeds Engine max_context");
        }
        r.admitted           = Clock::now();
        hold_context(s, context_grant(r));
        // Resume from the sequence's live state when the prompt continues it, else from its
        // checkpoint at the end of its last prompt when the prompt continues that, else from the
        // longest prefix the store keeps; what the sequence held goes to the store first.
        std::uint32_t reused = 0;
        r.departs            = reuse_prefixes && r.reusable ? furthest_departure(r) : 0;
        if (reuse_prefixes && r.reusable) {
            const std::uint32_t live       = prefix_reuse(slot.fed, slot.media, r);
            const std::uint32_t anchored   = prefix_reuse(slot.anchor, slot.anchor_media, r);
            const auto [image, from_store] = find_stored(r);
            // A prompt that departs from what the sequence read after its last prompt (a reply the
            // template renders otherwise, a regenerated one) resumes where it departs, the
            // sequence taken back there, when its rings still hold that position's window: the
            // closure of the last prompt, which the anchor at the default boundary would compute
            // again, and the reply's tokens the prompt keeps.
            const std::uint32_t departs = live == 0 ? departure(slot.fed, slot.media, r) : 0;
            if (departs > std::max(anchored, from_store) &&
                executor.rewind(s, static_cast<std::uint32_t>(slot.fed.size()) - departs)) {
                shorten(slot, departs);
                reused       = departs;
                r.reuse_path = PrefixReusePath::PrivateEndpoint;
                r.src_cache  = "hot";
            } else if (from_store > std::max(live, anchored)) {
                std::vector<TokenId> tokens  = store.images()[image].tokens;
                std::vector<MediaMark> media = store.images()[image].media;
                const PrefixReusePath path   = store.images()[image].path;
                retire(s);
                // Retiring may have dropped or moved the image: restore_stored finds it again.
                if (restore_stored(s, tokens, media, &r.restore_ms)) {
                    forget(slot);
                    slot.fed   = std::move(tokens);
                    slot.media = std::move(media);
                    reused       = from_store;
                    r.reuse_path = path;
                    r.src_cache  = "l2";
                }
            } else if (anchored > live) {
                if (slot.fed != slot.anchor && !slot.disposable &&
                    slot.anchor_path != PrefixReusePath::PrivateResponseReplay) {
                    store_image(s, slot.fed, slot.media, nullptr, PrefixReusePath::PrivateEndpoint);
                }
                executor.restore(s, slot.snapshot);
                slot.fed     = slot.anchor;
                slot.media   = slot.anchor_media;
                reused       = anchored;
                r.reuse_path = slot.anchor_path;
                r.src_cache  = "hot";
            } else if (live > 0) {
                reused       = live;
                r.reuse_path = PrefixReusePath::PrivateEndpoint;
                r.src_cache  = "hot";
            }
        }
        if (reused == 0) {
            if (reuse_prefixes) { retire(s); }
            executor.reset(s, /*keep_pages=*/executor.paged_kv());
            forget(slot);
        }
        // retire() and restore_stored() have read the former prefix: what the grant does not
        // cover goes back.
        if (executor.paged_kv()) { executor.trim_pages(s, context_grant(r)); }
        if constexpr (requires { executor.set_media(s, models::qwen3_5::PreparedPromptAccess::view(r.prompt)); }) {
            executor.set_media(s, models::qwen3_5::PreparedPromptAccess::view(r.prompt));
        }
        slot.request    = request;
        slot.last_used  = ++use_clock;
        slot.disposable = r.disposable;
        r.reused = r.prefilled = reused;
        r.seen_publication = store.publication();
        place_departure(r, reused);
        if (reused > 0 || r.departure_at != 0) { place_checkpoint(r, reused); }
        share_fork(r);
        if (drafts > 0) {
            r.speculative.enabled      = true;
            r.speculative.backend      = backend;
            r.speculative.draft_window = drafts;
            r.speculative.accepted_per_position.assign(drafts, 0);
            r.mtp_signal.reset();
            if (mtp_controller) {
                r.speculative.adaptive = true;
                r.speculative.rounds_per_window.assign(drafts, 0);
            }
        }
        r.prefill_start        = Clock::now();
        {
            std::uint32_t dec_n = 0, pf_n = 0;
            for (const Slot& s : slots) {
                if (!s.request) { continue; }
                if (s.request->decoding) { ++dec_n; } else { ++pf_n; }
            }
            r.active_dec_start = dec_n;
            r.active_pf_start  = pf_n;
            r.peak_concurrent  = dec_n + pf_n;
            const auto snap    = instance.executor->telemetry_snapshot();
            r.res_start        = snap.residency_mask;
            r.kv_tok_start     = snap.kv_tokens;
            r.tg_hits_start    = snap.tg_hits;
            r.tg_ng_start      = snap.tg_non_graph;
            r.r0_cached_start  = snap.r0_cached_slots;
            r.exp_m_start      = snap.exp_misses;
            r.exp_rb_start     = snap.exp_read_bytes;
            r.exp_cpu_start    = snap.exp_cpu_experts;
            r.exp_br_start     = snap.exp_bank_reuses;
            if (r.pfx_hashes.empty() && (trace_writer.enabled() || step_trace_writer.enabled())) {
                r.pfx_hashes = runtime::format_prefix_hashes(r.prompt_tokens);
            }
            if (step_trace_writer.enabled()) {
                const std::size_t pt = r.prompt_tokens.size();
                const std::size_t uc = pt > reused ? (pt - reused) : 0U;
                char buf[768];
                const int n = std::snprintf(
                    buf, sizeof(buf),
                    "{\"ev\":\"admit\",\"t_ns\":%lld,\"id\":%llu,\"slot\":%u,\"src\":\"%s\","
                    "\"prompt\":%zu,\"cached\":%zu,\"uncached\":%zu,\"q_ms\":%.1f,"
                    "\"kv_tok\":%llu,\"res\":%u,\"r0_c\":%llu,\"r0_t\":%llu,"
                    "\"dec_a\":%u,\"pf_a\":%u,\"pfx\":%s}\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(r.prefill_start - engine_start_ts).count()),
                    static_cast<unsigned long long>(r.id), r.slot, r.src_cache,
                    pt, std::size_t(reused), uc, seconds(r.submitted, r.admitted) * 1e3,
                    static_cast<unsigned long long>(snap.kv_tokens), snap.residency_mask,
                    static_cast<unsigned long long>(snap.r0_cached_slots),
                    static_cast<unsigned long long>(snap.r0_total_slots),
                    dec_n, pf_n, r.pfx_hashes.empty() ? "[]" : r.pfx_hashes.c_str());
                if (n > 0 && static_cast<std::size_t>(n) < sizeof(buf)) {
                    step_trace_writer.write(buf, static_cast<std::size_t>(n));
                }
            }
        }
        r.progress             = r.prefill_start;
        r.constrained          = r.output.grammar_state() != nullptr;
        if (r.constrained) { schedule_mask(r); } // the first token's, while the prompt prefills
        {
            std::lock_guard lock(stats_mutex);
            stats.reused_prompt_tokens += reused;
        }
        if (r.consumer_mode == OutputConsumerMode::Streaming) {
            {
                std::lock_guard lock(r.mutex);
                r.stream_start =
                    GenerationStart{.prompt = r.prompt_summary, .reused_prompt_tokens = reused};
            }
            r.cv.notify_all();
        }
    }

    // The shortest remaining prompt first, so a short or cached request is not held behind a
    // long one; ties go to the earlier request.
    static bool prefills_before(const Request& a, const Request& b) {
        const auto rem = [](const Request& r) -> std::size_t {
            return r.prompt_tokens.size() > r.prefilled ? (r.prompt_tokens.size() - r.prefilled) : 0U;
        };
        const bool a_tiny = rem(a) <= kFastLaneMaxPromptTokens;
        const bool b_tiny = rem(b) <= kFastLaneMaxPromptTokens;
        if (a_tiny != b_tiny) { return a_tiny; }
        const auto now     = Clock::now();
        const bool a_aging = !a_tiny && seconds(a.progress, now) >= 10.0;
        const bool b_aging = !b_tiny && seconds(b.progress, now) >= 10.0;
        if (a_aging || b_aging) {
            if (a_aging != b_aging) { return a_aging; }
            if (a.progress != b.progress) { return a.progress < b.progress; }
        }
        const auto priority = [](const Request& r) {
            return PrefillPriority::prompt(r.prompt_tokens.size(), r.prefilled, r.id);
        };
        return priority(a) < priority(b);
    }

    // One prompt chunk or one decode round; false when there was nothing to run (every active
    // request waits for its grammar mask).
    void poll_prefill_timing() noexcept {
        if (!prefill_ev_pending || !prefill_ev_end) { return; }
        if (cudaEventQuery(prefill_ev_end) != cudaSuccess) { return; }
        float ms = 0.0F;
        if (cudaEventElapsedTime(&ms, prefill_ev_start, prefill_ev_end) == cudaSuccess &&
            ms > 0.0F) {
            const double elapsed_ns = static_cast<double>(ms) * 1e6;
            last_prefill_step_ns    = elapsed_ns;
            const std::uint64_t ev_req_id = prefill_ev_req ? prefill_ev_req->id : 0ULL;
            if (prefill_ev_req) { prefill_ev_req->prefill_gpu_ms += static_cast<double>(ms); }
            prefill_ev_req.reset();
            if (step_trace_writer.enabled()) {
                const auto now_t = Clock::now();
                const auto sa    = instance.executor->telemetry_snapshot();
                const auto& sb   = prefill_ev_snap_before;
                char buf[768];
                const int n = std::snprintf(
                    buf, sizeof(buf),
                    "{\"ev\":\"pf\",\"t_ns\":%lld,\"id\":%llu,\"slot\":%u,\"pos\":%u,"
                    "\"n_tok\":%u,\"planned\":%u,\"paced\":%u,\"dec_a\":%u,\"pf_w\":%u,"
                    "\"gpu_ms\":%.2f,\"wall_ms\":%.2f,\"pacer_ns\":%.0f,\"dec_b_ms\":%.1f,"
                    "\"kv_tok\":%llu,\"res\":%u,\"r0_c\":%llu,\"r0_t\":%llu,"
                    "\"exp_m\":%llu,\"exp_rb\":%llu,\"exp_br\":%llu,\"exp_cpu\":%llu,"
                    "\"exp_la\":%llu,\"exp_le\":%llu,\"exp_svc_ms\":%.2f}\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(now_t - engine_start_ts).count()),
                    static_cast<unsigned long long>(ev_req_id), prefill_ev_slot, prefill_ev_pos,
                    prefill_ev_tokens, prefill_ev_planned, prefill_ev_paced ? 1U : 0U,
                    prefill_ev_dec_active, prefill_ev_pf_wait,
                    static_cast<double>(ms), prefill_ev_wall_ms, prefill_ns_per_tok, prefill_ev_dec_burst_ms,
                    static_cast<unsigned long long>(sa.kv_tokens), sa.residency_mask,
                    static_cast<unsigned long long>(sa.r0_cached_slots),
                    static_cast<unsigned long long>(sa.r0_total_slots),
                    static_cast<unsigned long long>(sa.exp_misses - sb.exp_misses),
                    static_cast<unsigned long long>(sa.exp_read_bytes - sb.exp_read_bytes),
                    static_cast<unsigned long long>(sa.exp_bank_reuses - sb.exp_bank_reuses),
                    static_cast<unsigned long long>(sa.exp_cpu_experts - sb.exp_cpu_experts),
                    static_cast<unsigned long long>(sa.exp_lent_admissions - sb.exp_lent_admissions),
                    static_cast<unsigned long long>(sa.exp_lent_evictions - sb.exp_lent_evictions),
                    (sa.exp_service_seconds - sb.exp_service_seconds) * 1e3);
                if (n > 0 && static_cast<std::size_t>(n) < sizeof(buf)) {
                    step_trace_writer.write(buf, static_cast<std::size_t>(n));
                }
            }
            if (prefill_ev_tokens >= 128U) {
                const double sample =
                    std::clamp(elapsed_ns / static_cast<double>(prefill_ev_tokens), 50000.0,
                               10000000.0);
                prefill_ns_per_tok =
                    prefill_ev_warm ? (0.75 * prefill_ns_per_tok + 0.25 * sample) : sample;
                prefill_ev_warm = true;
            }
        }
        prefill_ev_pending = false;
    }

    [[nodiscard]] const typename Instance::Executor::TelemetrySnapshot&
    cached_step_snap() const {
        if (!step_snap_valid) {
            step_snap_cache = instance.executor->telemetry_snapshot();
            step_snap_valid = true;
        }
        return step_snap_cache;
    }

    [[nodiscard]] static double compute_f_evict(
        const typename Instance::Executor::TelemetrySnapshot& snap) noexcept {
        if (snap.r0_total_slots == 0ULL || snap.r0_cached_slots >= snap.r0_total_slots) {
            return 0.0;
        }
        return std::clamp(1.0 - static_cast<double>(snap.r0_cached_slots) /
                                    static_cast<double>(snap.r0_total_slots),
                          0.0, 1.0);
    }

    // Active-decoder paced step size: when decoding == false or stall budget == 0, returns planned
    // untouched (zero regression on isolated cold prefill). When decoding == true, Balanced mode
    // uses the V3 calibrated R4 eviction-adaptive model from alpsim_policy.h; Legacy mode reproduces
    // the exact 9b72069d0 linear pacer.
    [[nodiscard]] std::uint32_t paced_prefill_tokens(const Request& r, std::uint32_t planned,
                                                     bool decoding) const {
        if (!decoding || !plain_prompt(r)) { return planned; }
        if (policy_legacy) {
            if (prefill_stall_budget_ms == 0) { return planned; }
            const std::uint32_t max_cap =
                std::min<std::uint32_t>(2048U, instance.executor->options().prefill_chunk);
            const std::uint32_t min_cap = std::min<std::uint32_t>(1024U, max_cap);
            const double budget_ns      = static_cast<double>(prefill_stall_budget_ms) * 1e6;
            const double raw            = std::floor(budget_ns / prefill_ns_per_tok);
            std::uint32_t cap           = static_cast<std::uint32_t>(
                std::clamp(raw, static_cast<double>(min_cap), static_cast<double>(max_cap)));
            cap = std::max<std::uint32_t>(min_cap, (cap / 128U) * 128U);
            return std::min(planned, cap);
        }
        if (policy_cfg.prefill_stall_budget_ms <= 0.0) { return planned; }
        const auto& snap = cached_step_snap();
        policy::PacingInputs in;
        in.res2 = (snap.residency_mask & 1U) == 0U ||
                  (snap.r0_total_slots > 0ULL && snap.r0_cached_slots < snap.r0_total_slots);
        in.f_evict           = compute_f_evict(snap);
        in.dec_active        = step_dec_active;
        in.kv_tok            = snap.kv_tokens;
        in.r0_c              = snap.r0_cached_slots;
        in.r0_t              = snap.r0_total_slots;
        in.pos               = r.prefilled;
        in.use_full_r4_model = true;
        return policy::paced_prefill_tokens(policy_cfg, planned, decoding, prefill_ns_per_tok, in);
    }

    bool step() {
        poll_prefill_timing();
        step_snap_valid = false;
        step_dec_active = 0;
        std::shared_ptr<Request> prefilling;
        std::vector<std::shared_ptr<Request>> pf_reqs;
        bool decoding = false;
        for (const Slot& slot : slots) {
            if (!slot.request) { continue; }
            if (slot.request->decoding) {
                ++step_dec_active;
                // A request runs a decode step unless its kept logits still wait for their mask.
                decoding = decoding || !slot.request->awaiting_sample || mask_ready(*slot.request);
            } else if (policy_legacy) {
                if (!prefilling || prefills_before(*slot.request, *prefilling)) {
                    prefilling = slot.request;
                }
            } else {
                pf_reqs.push_back(slot.request);
            }
        }
        if (!policy_legacy && !pf_reqs.empty()) {
            const auto now = Clock::now();
            std::vector<policy::PrefillCandidate> pf_cands;
            pf_cands.reserve(pf_reqs.size());
            for (std::size_t i = 0; i < pf_reqs.size(); ++i) {
                const Request& r = *pf_reqs[i];
                policy::PrefillCandidate c;
                c.id            = r.id;
                c.lpm_key       = r.pfx_cp.count > 0 ? r.pfx_cp.hashes[0] : 0ULL;
                c.prompt_tokens = static_cast<std::uint32_t>(r.prompt_tokens.size());
                c.prefilled     = r.prefilled;
                std::uint32_t shared = r.reused;
                for (std::size_t j = 0; j < pf_reqs.size(); ++j) {
                    if (j != i) {
                        shared = std::max(shared,
                                          common_prefix_tokens(r.pfx_cp, pf_reqs[j]->pfx_cp));
                    }
                }
                c.shared_prefix_tokens = shared;
                c.progress_age_s       = std::max(0.0, seconds(r.progress, now));
                pf_cands.push_back(c);
            }
            if (const auto idx = policy::select_next_prefill(policy_cfg, pf_cands);
                idx && *idx < pf_reqs.size()) {
                prefilling = pf_reqs[*idx];
            }
        }
        // The next prompt may wait for a state that another is still on its way to: the step is
        // the other's, which computes the shared tokens for both.
        if (prefilling && prefilling->prefilled == prefilling->reused &&
            prefilling->media.empty()) {
            for (const Slot& slot : slots) {
                const auto& peer = slot.request;
                if (peer && !peer->decoding && peer->media.empty() &&
                    peer->prefilled > peer->reused && waiting_for(*prefilling, *peer)) {
                    prefilling = peer;
                    break;
                }
            }
        }
        const auto prefill_ready = [&]() -> bool {
            if (!decoding) { return true; }
            if (policy_legacy) {
                if (prefill_stall_budget_ms == 0) {
                    return decode_run >= decode_rounds_before(*prefilling, decoding);
                }
                if (decode_run == 0) { return false; }
                const std::uint32_t next_toks = planned_prefill_tokens(*prefilling, decoding);
                const double pred_prefill_ns  = static_cast<double>(next_toks) * prefill_ns_per_tok;
                const double ratio            = decode_duty_share / (1.0 - decode_duty_share);
                const double target_decode_ns = std::min(pred_prefill_ns * ratio, 1500000000.0);
                return decode_burst_ns >= target_decode_ns;
            }
            const std::uint32_t next_toks = planned_prefill_tokens(*prefilling, decoding);
            const auto& snap              = cached_step_snap();
            const double fe               = compute_f_evict(snap);
            double oldest_wait_s          = 0.0;
            if (policy_cfg.ttft_guard_s > 0.0) {
                std::lock_guard lock(queue_mutex);
                if (!pending.empty()) {
                    oldest_wait_s = std::max(0.0, seconds(pending.front()->submitted, Clock::now()));
                }
            }
            return policy::prefill_duty_ready(policy_cfg, decoding, decode_run, next_toks,
                                              prefill_ns_per_tok, decode_burst_ns,
                                              decode_rounds_per_prefill, policy_cfg.prefill_chunk,
                                              oldest_wait_s, step_dec_active, fe);
        };
        if (prefilling && prefill_ready()) {
            const double burst_ms_before_reset = decode_burst_ns * 1e-6;
            last_decode_burst_ms               = burst_ms_before_reset;
            decode_run                         = 0;
            decode_burst_ns                    = 0.0;
            try {
                shared_prefill_step(prefilling, decoding);
            } catch (...) { fail(prefilling, std::current_exception()); }
            return true;
        }
        if (!decoding) { return false; }
        decode_run += decode_run != UINT32_MAX;
        decode_step();
        return true;
    }

    // The prompt tokens the request's next prefill step computes: with host or disk experts the
    // device cache lacks, a span of several chunks (Executor::prompt_step).
    [[nodiscard]] std::uint32_t prefill_step_tokens(const Request& r) const {
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        if (r.branches && r.prefilled == prompt_n) {
            const std::size_t left =
                (*r.branches)[r.branch_results.size()].tokens.size() - r.branch_fed;
            return static_cast<std::uint32_t>(
                std::min<std::size_t>(left, instance.executor->options().prefill_chunk));
        }
        // A scored prompt keeps no state on the way, and each of its steps' columns is a record.
        if (r.scores_prompt) { return std::min(prompt_scores->columns(), prompt_n - r.prefilled); }
        std::uint32_t until = prefill_state_at(r);
        return std::min(instance.executor->prompt_step(), until - r.prefilled);
    }

    // The next position whose state is kept (anchor, shared prefix checkpoint, or prompt end).
    [[nodiscard]] static std::uint32_t prefill_state_at(const Request& r) {
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        std::uint32_t until = r.prefilled < r.anchor_at ? r.anchor_at : prompt_n;
        for (const std::uint32_t frontier : r.shared_at) {
            if (frontier > r.prefilled) {
                until = std::min(until, frontier);
                break;
            }
        }
        return until;
    }

    template <typename T>
    [[nodiscard]] static constexpr bool instance_batches_shared_prefill() {
        if constexpr (requires { T::batches_shared_prefill; }) {
            return T::batches_shared_prefill;
        } else {
            return true;
        }
    }

    // Total prompt tokens the next prefill turn for `lead` will process, including any co-packed
    // plain prompts when the executor truly batches forward_pieces().
    [[nodiscard]] std::uint32_t planned_prefill_tokens(const Request& lead,
                                                       bool decoding = false) const {
        const std::uint32_t lead_n =
            paced_prefill_tokens(lead, prefill_step_tokens(lead), decoding);
        if (!instance_batches_shared_prefill<Instance>() || !plain_prompt(lead)) {
            return lead_n;
        }
        const std::uint32_t chunk = instance.executor->options().prefill_chunk;
        if (lead_n >= chunk) { return lead_n; }
        std::uint32_t total = lead_n;
        for (const Slot& slot : slots) {
            if (!slot.request || slot.request.get() == &lead || slot.request->decoding ||
                !plain_prompt(*slot.request)) {
                continue;
            }
            if (chunk - total < kMinSharedPiece) { break; }
            const std::uint32_t n = prefill_step_tokens(*slot.request);
            const auto left       = static_cast<std::uint32_t>(slot.request->prompt_tokens.size()) -
                              slot.request->prefilled;
            if (n > chunk - total) {
                if (n == left) { continue; }
                total = chunk;
                break;
            }
            total += n;
        }
        return total;
    }

    // Decode rounds that run before a prefill step while other requests generate: the configured
    // rounds per full chunk, proportionally fewer (at least one) before a shorter step, accounting
    // for total packed tokens when shared_prefill_step() packs multiple sequences.
    [[nodiscard]] std::uint32_t decode_rounds_before(const Request& r,
                                                     bool decoding = false) const {
        return prefill_delay(decode_rounds_per_prefill, instance.executor->options().prefill_chunk,
                             planned_prefill_tokens(r, decoding));
    }

    void push_events(Request& r, models::qwen3_5::PublishedOutput published,
                     std::optional<GenerationTimingObservation> timing) {
        const bool streaming               = r.consumer_mode == OutputConsumerMode::Streaming;
        std::vector<TokenLogprob> logprobs = r.output.take_content_logprobs();
        if (published.empty() && !timing && logprobs.empty()) { return; }
        if (streaming && !logprobs.empty()) {
            OutputDelta* content = nullptr;
            for (OutputDelta& delta : published) {
                if (delta.channel == OutputChannel::Content) { content = &delta; }
            }
            if (content == nullptr) {
                published.push_back(OutputDelta{.channel = OutputChannel::Content});
                content = &published.back();
            }
            content->logprobs = logprobs;
        }
        {
            std::lock_guard lock(r.mutex);
            if (streaming && timing) { r.events.emplace_back(*timing); }
            for (OutputDelta& delta : published) {
                (delta.channel == OutputChannel::Reasoning ? r.reasoning : r.content) += delta.text;
                if (streaming) { r.events.emplace_back(std::move(delta)); }
            }
            r.content_logprobs.insert(r.content_logprobs.end(),
                                      std::make_move_iterator(logprobs.begin()),
                                      std::make_move_iterator(logprobs.end()));
        }
        if (streaming) { r.cv.notify_all(); }
    }


    // Gives `token` the logit -8192 in `count` columns from `column`: the row cannot draw it.
    void ban(const Tensor& logits, std::size_t column, std::size_t count,
             std::optional<TokenId> token, cudaStream_t stream) const {
        if (!token || *token < 0 || static_cast<std::uint32_t>(*token) >= domain) { return; }
        for (std::size_t c = column; c < column + count; ++c) {
            auto* at = static_cast<std::uint16_t*>(logits.data) +
                       c * static_cast<std::size_t>(logits.ne[0]) + static_cast<std::size_t>(*token);
            CUDA_CHECK(cudaMemcpyAsync(at, bf16_neg_mask.p, sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }
    void sample(std::span<const SampleRow> rows, std::int32_t purpose, std::span<TokenId> out,
                std::span<runtime::RawTokenLogprob> logprobs, const Tensor* source = nullptr) {
        const cudaStream_t stream = instance.executor->head_stream();
        const std::size_t n       = rows.size();
        auto* configs             = static_cast<ops::SamplingConfig*>(host_sample->data());
        auto* positions           = reinterpret_cast<std::int32_t*>(configs + slots.size());
        auto* tokens              = positions + slots.size();
        bool masked               = false;
        for (std::size_t b = 0; b < n; ++b) {
            const SampleRow& row = rows[b];
            ops::SamplingConfig config;
            config.temperature       = row.params->temperature;
            config.top_k             = row.params->top_k;
            config.top_p             = row.params->top_p;
            config.min_p             = row.params->min_p;
            config.presence_penalty =
                row.exempt_penalties ? 0.0F : row.params->presence_penalty;
            config.frequency_penalty =
                row.exempt_penalties ? 0.0F : row.params->frequency_penalty;
            config.seed              = row.params->seed;
            config.draw              = row.params->gumbel ? ops::kSampleDrawGumbel
                                                          : ops::kSampleDrawInverseCdf;
            config.token_counts      = row.counts ? static_cast<std::int32_t*>(token_counts.p) +
                                                        std::size_t(row.slot) * domain
                                                  : nullptr;
            if (row.mask != nullptr) {
                auto* words = static_cast<std::uint32_t*>(host_mask->data()) + b * mask_words();
                std::copy_n(row.mask, mask_words(), words);
                config.token_mask =
                    static_cast<const std::uint32_t*>(token_mask.p) + b * mask_words();
                config.token_mask_stride = static_cast<std::int32_t>(mask_words());
                masked                   = true;
            }
            configs[b]   = config;
            positions[b] = static_cast<std::int32_t>(row.position);
        }
        if (masked) {
            CUDA_CHECK(cudaMemcpyAsync(token_mask.p, host_mask->data(),
                                       n * mask_words() * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(sample_config.p, configs, n * sizeof(ops::SamplingConfig),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sample_position.p, positions, n * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        const auto width = static_cast<std::int32_t>(n);
        Tensor sampled(sample_out.p, DType::I32, {width});
        const Tensor logical(sample_position.p, DType::I32, {width});
        const Tensor logits =
            source != nullptr ? *source : instance.executor->logits(static_cast<std::uint32_t>(n));
        for (std::size_t b = 0; b < n; ++b) { ban(logits, b, 1, rows[b].ban_token, stream); }
        const auto* device_configs = static_cast<const ops::SamplingConfig*>(sample_config.p);
        const bool gather = std::any_of(rows.begin(), rows.end(),
                                        [](const SampleRow& row) { return row.logprobs; });
        const std::size_t top = n * kMaximumTokenLogprobs;
        auto* host_ids        = static_cast<std::int32_t*>(host_logprobs->data());
        auto* host_values =
            reinterpret_cast<float*>(host_ids + slots.size() * kMaximumTokenLogprobs);
        if (gather) {
            Tensor ids(logprob_ids.p, DType::I32, {ops::kLogprobTopK, 1, width});
            Tensor values(logprob_values.p, DType::FP32, {ops::kLogprobTopK, 1, width});
            Tensor lse(logprob_lse.p, DType::FP32, {1, width});
            const Tensor flag(logprob_flag.p, DType::I32, {1});
            ops::logprob_topk(logits.view({logits.ne[0], 1, width}), device_configs, nullptr,
                              static_cast<std::int32_t>(domain), ids, values, lse, flag,
                              *sample_workspace, stream);
            CUDA_CHECK(cudaMemcpyAsync(host_ids, logprob_ids.p, top * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(host_values, logprob_values.p, top * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        auto* readout_host_ids = static_cast<std::int32_t*>(host_readout->data());
        auto* readout_host_values =
            reinterpret_cast<float*>(readout_host_ids + slots.size() * kMaximumReadoutTokens);
        const bool read = std::any_of(rows.begin(), rows.end(),
                                      [](const SampleRow& row) { return row.readout != nullptr; });
        if (read) {
            for (std::size_t b = 0; b < n; ++b) {
                if (rows[b].readout == nullptr) { continue; }
                std::copy(rows[b].readout->begin(), rows[b].readout->end(),
                          readout_host_ids + b * kMaximumReadoutTokens);
            }
            CUDA_CHECK(cudaMemcpyAsync(readout_ids.p, readout_host_ids,
                                       n * kMaximumReadoutTokens * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream));
            for (std::size_t b = 0; b < n; ++b) {
                if (rows[b].readout == nullptr) { continue; }
                const auto offset = b * kMaximumReadoutTokens;
                const Tensor ids(static_cast<std::int32_t*>(readout_ids.p) + offset, DType::I32,
                                 {static_cast<std::int32_t>(kMaximumReadoutTokens)});
                Tensor values(static_cast<float*>(readout_values.p) + offset, DType::FP32,
                              {static_cast<std::int32_t>(kMaximumReadoutTokens)});
                ops::readout_logprobs(logits.slice(1, static_cast<std::int32_t>(b), 1), ids,
                                      static_cast<std::int32_t>(rows[b].readout->size()),
                                      static_cast<std::int32_t>(domain), values, stream);
            }
            CUDA_CHECK(cudaMemcpyAsync(readout_host_values, readout_values.p,
                                       n * kMaximumReadoutTokens * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        {
            auto scope = sample_workspace->scope();
            ops::sample(logits, sampled, static_cast<std::int32_t>(domain), device_configs,
                        logical, purpose, *sample_workspace, stream);
        }
        CUDA_CHECK(cudaMemcpyAsync(tokens, sample_out.p, n * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        instance.executor->check_experts();
        for (std::size_t b = 0; b < n; ++b) {
            std::int32_t token = tokens[b];
            if (b == 0 && runtime::consume_armed_numerical_fault(
                              purpose == ops::kSamplePurposePrefill
                                  ? runtime::armed_prefill_numerical_faults
                                  : runtime::armed_decode_numerical_faults)) {
                token = ops::kSamplerNonFiniteToken; // the verification seam of worker_fault.h
            }
            if (token < 0 || std::uint32_t(token) >= domain) {
                // Non-finite logits (the sampler's marker) or an id outside the vocabulary: the
                // row's request ends where it takes the token (throw_numerical_failure).
                out[b] = ops::kSamplerNonFiniteToken;
                continue;
            }
            out[b] = token;
            if (!rows[b].logprobs) { continue; }
            runtime::RawTokenLogprob& record = logprobs[b];
            record = runtime::RawTokenLogprob{.id = token, .logprob = kLogprobSentinel};
            for (std::size_t k = 0; k < kMaximumTokenLogprobs; ++k) {
                const std::size_t slot = b * kMaximumTokenLogprobs + k;
                record.top_ids[k]      = host_ids[slot];
                record.top_values[k]   = host_values[slot];
                if (host_ids[slot] == token) { record.logprob = host_values[slot]; }
            }
            if (rows[b].readout != nullptr) {
                record.readout_count = static_cast<std::uint32_t>(rows[b].readout->size());
                std::copy_n(readout_host_values + b * kMaximumReadoutTokens, record.readout_count,
                            record.readout_values.begin());
            }
        }
    }

    [[nodiscard]] SampleRow sample_row(Request& r) {
        const auto& exec = r.options.execution;
        if (!r.post_thinking && exec.post_thinking_sampling && r.output.reasoning_closed()) {
            r.post_thinking = true;
        }
        return SampleRow{.params = r.post_thinking ? &*exec.post_thinking_sampling : &exec.sampling,
                         .position         = r.position,
                         .slot             = r.slot,
                         .counts           = r.penalties,
                         .exempt_penalties = r.output.in_tool_call(),
                         .logprobs         = exec.logprobs,
                         .mask     = r.mask ? r.mask->masks() : nullptr,
                         .readout  = exec.logprobs && !exec.readout_tokens.empty() &&
                                             r.first_token == Clock::time_point{}
                                         ? &exec.readout_tokens
                                         : nullptr,
                         .ban_token = r.output.banned_token()};
    }

    // --expert-profile-out: every route since warm-up, rewritten at each request boundary.
    void save_expert_profile() {
        if (instance.record_profile.empty()) { return; }
        models::write_expert_profile(instance.record_profile, instance.model->info().artifact_id,
                                     instance.executor->expert_totals());
    }

    void write_trace_line(Request& r, const GenerationResult& res, Clock::time_point now) noexcept {
        if (!trace_writer.enabled()) { return; }
        try {
            poll_prefill_timing();
            const auto snap = instance.executor->telemetry_snapshot();
            const double queue_ms        = seconds(r.submitted, r.admitted) * 1e3;
            const double prefill_wall_ms = seconds(r.prefill_start, r.prefill_end) * 1e3;
            const double decode_wall_ms  = seconds(r.prefill_end, r.last_token) * 1e3;
            const double ttft_ms         = (r.prepare_seconds + seconds(r.submitted, r.first_token)) * 1e3;
            const double total_ms        = (r.prepare_seconds + seconds(r.submitted, now)) * 1e3;
            const std::size_t prompt_tok = r.prompt_tokens.size();
            const std::size_t cached_tok = r.reused;
            const std::size_t uncached   = prompt_tok > cached_tok ? (prompt_tok - cached_tok) : 0U;
            const std::size_t out_tok    = res.generated_token_ids.size();
            const double tg_tok_s        = decode_wall_ms > 1.0 ? (double(out_tok) * 1e3 / decode_wall_ms) : 0.0;
            const double pp_eff          = ttft_ms > 1.0 ? (double(uncached) * 1e3 / ttft_ms) : 0.0;
            float gp50 = 0.0F, gp95 = 0.0F, gp99 = 0.0F, gmax = 0.0F;
            if (!r.tok_gaps_ms.empty()) {
                std::sort(r.tok_gaps_ms.begin(), r.tok_gaps_ms.end());
                const auto at_p = [&](double p) {
                    const std::size_t idx = std::min<std::size_t>(
                        r.tok_gaps_ms.size() - 1,
                        static_cast<std::size_t>(p * static_cast<double>(r.tok_gaps_ms.size() - 1)));
                    return r.tok_gaps_ms[idx];
                };
                gp50 = at_p(0.50);
                gp95 = at_p(0.95);
                gp99 = at_p(0.99);
                gmax = r.tok_gaps_ms.back();
            }
            const std::uint64_t d_acc = res.speculative.accepted_tokens;
            const std::uint64_t d_tot = res.speculative.drafted_tokens;
            const double acc_pct      = d_tot > 0 ? (100.0 * double(d_acc) / double(d_tot)) : 0.0;
            const char* reason_str    = "other";
            switch (res.finish_reason) {
                case FinishReason::StopToken: reason_str = "stop"; break;
                case FinishReason::StopString: reason_str = "stop_str"; break;
                case FinishReason::OutputLimit: reason_str = "length"; break;
                case FinishReason::Cancelled: reason_str = "cancelled"; break;
                case FinishReason::ContextCapacity: reason_str = "context_capacity"; break;
                default: break;
            }
            const auto wall_now = std::chrono::system_clock::now();
            const std::time_t tt = std::chrono::system_clock::to_time_t(wall_now);
            std::tm tm_utc{};
            gmtime_r(&tt, &tm_utc);
            char ts_buf[32];
            std::strftime(ts_buf, sizeof(ts_buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
            const std::uint32_t min_ch = r.min_chunk_tok == UINT32_MAX ? 0U : r.min_chunk_tok;
            const auto to_ns = [&](Clock::time_point tp) -> long long {
                return tp == Clock::time_point{} ? 0LL
                    : static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(tp - engine_start_ts).count());
            };
            char line[2048];
            const int len = std::snprintf(
                line, sizeof(line),
                "{\"ts\":\"%s\",\"id\":%llu,\"reason\":\"%s\",\"prompt\":%zu,\"cached\":%zu,\"uncached\":%zu,"
                "\"out\":%zu,\"tools\":%zu,\"queue_ms\":%.1f,\"restore_ms\":%.1f,\"pf_wall_ms\":%.1f,"
                "\"pf_gpu_ms\":%.1f,\"dec_wall_ms\":%.1f,\"ttft_ms\":%.1f,\"total_ms\":%.1f,"
                "\"tg\":%.1f,\"pp_eff\":%.1f,\"pf_chunks\":%u,\"paced_chunks\":%u,\"min_ch\":%u,\"max_ch\":%u,"
                "\"dec_rounds\":%u,\"acc_pct\":%.1f,\"d_acc\":%llu,\"d_tot\":%llu,"
                "\"gap_p50\":%.1f,\"gap_p95\":%.1f,\"gap_p99\":%.1f,\"gap_max\":%.1f,"
                "\"dec_start\":%u,\"pf_start\":%u,\"peak_conc\":%u,"
                "\"kv_start\":%llu,\"kv_end\":%llu,\"kv_cap\":%llu,"
                "\"res_start\":%u,\"res_end\":%u,\"tg_hits\":%llu,\"tg_ng\":%llu,"
                "\"arr_ns\":%lld,\"adm_ns\":%lld,\"ft_ns\":%lld,\"done_ns\":%lld,"
                "\"slot\":%u,\"src\":\"%s\",\"media\":%u,\"media_ms\":%.1f,"
                "\"r0_c0\":%llu,\"r0_c1\":%llu,\"r0_t\":%llu,"
                "\"exp_m\":%llu,\"exp_rb\":%llu,\"exp_cpu\":%llu,\"exp_br\":%llu,"
                "\"ng_acc\":%llu,\"ng_tot\":%llu,\"ng_rnd\":%llu,\"fb_steps\":%llu,\"pfx\":%s}\n",
                ts_buf, static_cast<unsigned long long>(r.id), reason_str, prompt_tok, cached_tok, uncached,
                out_tok, res.tool_calls.size(), queue_ms, r.restore_ms, prefill_wall_ms,
                r.prefill_gpu_ms, decode_wall_ms, ttft_ms, total_ms,
                tg_tok_s, pp_eff, r.prefill_chunks, r.paced_chunks, min_ch, r.max_chunk_tok,
                r.decode_rounds, acc_pct, static_cast<unsigned long long>(d_acc), static_cast<unsigned long long>(d_tot),
                gp50, gp95, gp99, gmax,
                r.active_dec_start, r.active_pf_start, r.peak_concurrent,
                static_cast<unsigned long long>(r.kv_tok_start), static_cast<unsigned long long>(snap.kv_tokens),
                static_cast<unsigned long long>(snap.kv_capacity),
                r.res_start, snap.residency_mask,
                static_cast<unsigned long long>(snap.tg_hits - r.tg_hits_start),
                static_cast<unsigned long long>(snap.tg_non_graph - r.tg_ng_start),
                to_ns(r.submitted), to_ns(r.admitted), to_ns(r.first_token), to_ns(now),
                r.slot, r.src_cache, r.media.empty() ? 0U : 1U, r.vision_seconds * 1e3,
                static_cast<unsigned long long>(r.r0_cached_start),
                static_cast<unsigned long long>(snap.r0_cached_slots),
                static_cast<unsigned long long>(snap.r0_total_slots),
                static_cast<unsigned long long>(snap.exp_misses - r.exp_m_start),
                static_cast<unsigned long long>(snap.exp_read_bytes - r.exp_rb_start),
                static_cast<unsigned long long>(snap.exp_cpu_experts - r.exp_cpu_start),
                static_cast<unsigned long long>(snap.exp_bank_reuses - r.exp_br_start),
                static_cast<unsigned long long>(res.speculative.ngram_accepted_tokens),
                static_cast<unsigned long long>(res.speculative.ngram_drafted_tokens),
                static_cast<unsigned long long>(res.speculative.ngram_rounds),
                static_cast<unsigned long long>(res.speculative.fallback_steps),
                r.pfx_hashes.empty() ? "[]" : r.pfx_hashes.c_str());
            if (len > 0 && static_cast<std::size_t>(len) < sizeof(line)) {
                trace_writer.write(line, static_cast<std::size_t>(len));
            }
        } catch (...) {}
    }

    void finish(const std::shared_ptr<Request>& request, FinishReason reason) {
        save_expert_profile();
        Request& r = *request;
        GenerationResult result;
        result.prompt              = r.prompt_summary;
        result.generated_token_ids = std::move(r.generated);
        {
            std::lock_guard lock(r.mutex);
            result.content          = std::move(r.content);
            result.reasoning        = std::move(r.reasoning);
            result.content_logprobs = std::move(r.content_logprobs);
        }
        result.prompt_logprobs = std::move(r.prompt_logprobs);
        const auto now = Clock::now();
        if (r.first_token == Clock::time_point{}) { r.first_token = r.last_token = now; }
        if (r.prefill_end == Clock::time_point{}) { r.prefill_end = now; }
        result.tool_calls                      = r.output.take_tool_calls();
        result.tool_call_parse                 = r.output.tool_call_parse_diagnostics();
        result.reasoning_tokens                = r.output.reasoning_tokens();
        result.finish_reason                   = reason;
        result.matched_stop_string             = r.output.matched_stop_string();
        result.thinking                        = r.output.thinking_stats();
        result.bad_words                       = r.output.bad_words_stats();
        result.thinking.post_thinking_sampling = r.post_thinking;
        result.reused_prompt_tokens            = r.reused;
        result.prefix_reuse_path               = r.reuse_path;
        result.branches                        = std::move(r.branch_results);
        if (drafts > 0) { result.speculative = r.speculative; }
        result.timings.prepare_seconds         = r.prepare_seconds;
        result.timings.vision_seconds          = r.vision_seconds;
        result.timings.prefill_seconds = seconds(r.prefill_start, r.prefill_end) - r.vision_seconds;
        result.timings.decode_seconds          = seconds(r.prefill_end, r.last_token);
        result.timings.first_token_seconds = r.prepare_seconds + seconds(r.submitted, r.first_token);
        if (r.observation.phase_timings) {
            result.timings.prompt_wall_seconds     = seconds(r.admitted, r.first_token);
            result.timings.generation_wall_seconds = seconds(r.first_token, r.last_token);
        }
        result.timings.total_seconds = r.prepare_seconds + seconds(r.submitted, now);
        Slot& held = slots.at(r.slot);
        if (reuse_prefixes && !r.reusable) { forget(held); }
        if (instance.executor->paged_kv()) {
            instance.executor->trim_pages(
                r.slot, static_cast<std::uint32_t>(std::max(held.fed.size(), held.anchor.size())));
        }
        held.request    = nullptr;
        held.idle_since = now;
        // The session the sequence keeps, which /slots lists under this slot.
        if (!held.fed.empty()) {
            result.slot           = static_cast<std::int32_t>(r.slot);
            result.session_digest = session_digest(held.fed);
        }
        write_trace_line(r, result, now);
        complete(request, std::move(result));
    }

    void finish_now(const std::shared_ptr<Request>& request, FinishReason reason) {
        (void)request->output.preview_terminal(reason);
        push_events(*request, request->output.commit_preview(), std::nullopt);
        finish(request, reason);
    }

    // Finishes the request once its sequence holds what its tokens leave: at once when it does
    // (`committed`), else after the speculative round's commit (finish_after_commit).
    void finish_committed(const std::shared_ptr<Request>& request, FinishReason reason,
                          bool committed) {
        if (committed) {
            finish(request, reason);
        } else {
            request->finish_after_commit = reason;
        }
    }

    // Before the first step, take a longer match a peer published since admission.
    // Return no step if the request has ended or has run its branch step.
    std::optional<std::uint32_t> begin_prefill(const std::shared_ptr<Request>& request) {
        Request& r          = *request;
        Slot& slot          = slots[r.slot];
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        if (r.cancelled.load(std::memory_order_acquire)) {
            finish_now(request, FinishReason::Cancelled);
            return std::nullopt;
        }
        if (reuse_prefixes && r.reusable && r.prefilled == r.reused &&
            r.seen_publication != store.publication()) {
            r.seen_publication = store.publication();
            const auto [image, from_store] = find_stored(r);
            if (from_store > r.reused) {
                const auto additional = from_store - r.reused;
                auto tokens     = store.images()[image].tokens;
                auto media      = store.images()[image].media;
                const auto path = store.images()[image].path;
                if (restore_stored(r.slot, tokens, media, &r.restore_ms)) {
                    forget(slot);
                    slot.fed     = std::move(tokens);
                    slot.media   = std::move(media);
                    r.reuse_path = path;
                    r.src_cache  = "l2";
                    r.reused = r.prefilled = from_store;
                    place_departure(r, from_store);
                    place_checkpoint(r, from_store);
                    std::lock_guard lock(stats_mutex);
                    stats.reused_prompt_tokens += additional;
                }
            }
        }
        if (r.branches && r.prefilled == prompt_n) {
            branch_step(request);
            return std::nullopt;
        }
        const std::uint32_t n = prefill_step_tokens(r);
        if (n == 0) { throw std::logic_error("An empty prefill step"); }
        return n;
    }

    void prefill_step(const std::shared_ptr<Request>& request, bool decoding = false) {
        const std::optional<std::uint32_t> planned = begin_prefill(request);
        if (!planned) { return; }
        const std::uint32_t n = paced_prefill_tokens(*request, *planned, decoding);
        request->prefill_chunks += 1;
        request->min_chunk_tok   = std::min(request->min_chunk_tok, n);
        request->max_chunk_tok   = std::max(request->max_chunk_tok, n);
        if (n < *planned) {
            request->paced_chunks += 1;
            std::lock_guard lock(stats_mutex);
            stats.paced_prefill_steps += 1;
            stats.paced_prefill_deferred_tokens += (*planned - n);
        }
        feed_prompt(request, n, *planned, n < *planned);
    }

    // Runs the request's next `n` prompt tokens alone, then ends the step.
    void feed_prompt(const std::shared_ptr<Request>& request, std::uint32_t n,
                     std::uint32_t planned_tok = 0, bool was_paced = false) {
        Request& r          = *request;
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const auto chunk    = std::span<const TokenId>(r.prompt_tokens).subspan(r.prefilled, n);
        // A branched read's last chunk takes the first branches into its pass when the first fits
        // beside it: the sequence keeps the chunk's rows and the branches run from its end.
        std::vector<TokenId> branch_tokens;
        std::vector<std::uint32_t> lengths;
        if (r.branches && r.prefilled + n == prompt_n && n < executor.options().prefill_chunk) {
            next_branches(r, executor.options().prefill_chunk - n, branch_tokens, lengths);
        }
        if (r.scores_prompt) {
            // Every token of a scored prompt's step leaves its logits; the last one's at the
            // prompt's end draw the first token as an ordinary prompt's single column does.
            executor.forward(r.slot, chunk, n, 0);
            NINFER_CUDA_STAGE("prefill");
            score_prompt(r, n);
            end_prefill(request, n, n - 1, n);
            return;
        }
        if (lengths.empty()) {
            // A chunk before the prompt's end leaves no logits: its last block only writes its
            // keys and values.
            poll_prefill_timing();
            const bool time_this = !prefill_ev_pending && prefill_ev_start && prefill_ev_end;
            if (time_this) {
                prefill_ev_start_ts = Clock::now();
                if (step_trace_writer.enabled()) {
                    prefill_ev_snap_before  = executor.telemetry_snapshot();
                    prefill_ev_slot         = r.slot;
                    prefill_ev_pos          = r.prefilled;
                    prefill_ev_planned      = planned_tok > 0 ? planned_tok : n;
                    prefill_ev_paced        = was_paced;
                    prefill_ev_dec_burst_ms = last_decode_burst_ms;
                    std::uint32_t dn = 0, pw = 0;
                    for (const Slot& sl : slots) {
                        if (!sl.request) { continue; }
                        if (sl.request->decoding) { ++dn; } else { ++pw; }
                    }
                    prefill_ev_dec_active = dn;
                    prefill_ev_pf_wait    = pw;
                }
                CUDA_CHECK(cudaEventRecord(prefill_ev_start, executor.head_stream()));
                prefill_ev_tokens  = n;
                prefill_ev_req     = request;
                prefill_ev_pending = true;
            }
            executor.forward(r.slot, chunk, r.prefilled + n < prompt_n ? 0U : 1U,
                             prefill_state_at(r));
            if (time_this) {
                CUDA_CHECK(cudaEventRecord(prefill_ev_end, executor.head_stream()));
                prefill_ev_wall_ms = seconds(prefill_ev_start_ts, Clock::now()) * 1e3;
            }
            NINFER_CUDA_STAGE("prefill");
        } else {
            executor.forward_prompt_branches(r.slot, chunk, branch_tokens, lengths);
        }
        end_prefill(request, n, 0, 1, lengths);
    }

    // The records of the prompt tokens that the `n` logits columns of a scored prompt's step
    // predict, before end_prefill() counts the step: column j predicts token r.prefilled + j + 1
    // (PromptScores). The last column of the prompt's last step predicts the first generated
    // token, which finish_prompt() draws.
    void score_prompt(Request& r, std::uint32_t n) {
        auto& executor             = *instance.executor;
        const std::size_t prompt_n = r.prompt_tokens.size();
        std::vector<runtime::RawTokenLogprob> raw;
        if (r.prefilled == 0) {
            r.prompt_logprobs.reserve(prompt_n);
            raw.push_back(runtime::PromptScores::first(r.prompt_tokens.front()));
        }
        if (const std::size_t scored = std::min<std::size_t>(n, prompt_n - r.prefilled - 1)) {
            prompt_scores->read(executor.logits(n),
                                std::span<const TokenId>(r.prompt_tokens)
                                    .subspan(r.prefilled + 1, scored),
                                executor.head_stream(), raw);
            executor.check_experts();
        }
        for (const runtime::RawTokenLogprob& record : raw) {
            r.prompt_logprobs.push_back(instance.frontend.token_logprob(record));
        }
    }

    // A prompt without branches, whose step may share a pass with other prompts'. A scored prompt
    // runs alone: its steps keep a column per token.
    [[nodiscard]] static bool plain_prompt(const Request& r) {
        return !r.branches && !r.scores_prompt;
    }

    // A prompt step of `lead` that also takes the steps of other plain prompts that are prefilling,
    // in prefills_before order, while they fit one prompt chunk (Executor::forward_pieces): their
    // rows go through every layer's products, routers and experts in one call, so a burst of short
    // prompts reads the weights (and copies the missing experts) once instead of once a prompt, and
    // each first token comes after one pass instead of one pass and its decode rounds a prompt. A
    // step that does not end its prompt may take the room left, at least kMinSharedPiece tokens. A
    // prompt that could start from the prefix a packed prompt is about to store waits for it.
    void shared_prefill_step(const std::shared_ptr<Request>& lead, bool decoding = false) {
        auto& executor = *instance.executor;
        if (!instance_batches_shared_prefill<Instance>() || !plain_prompt(*lead)) {
            prefill_step(lead, decoding);
            return;
        }
        const std::optional<std::uint32_t> lead_n = begin_prefill(lead);
        if (!lead_n) { return; }
        const std::uint32_t chunk = executor.options().prefill_chunk;
        // A span of several chunks runs alone.
        if (*lead_n > chunk) {
            feed_prompt(lead, *lead_n);
            return;
        }
        struct Packed {
            std::shared_ptr<Request> request;
            std::uint32_t tokens = 0;
        };
        std::vector<Packed> packed{{lead, *lead_n}};
        std::uint32_t total = *lead_n;
        std::vector<std::shared_ptr<Request>> candidates;
        for (const Slot& slot : slots) {
            if (slot.request && slot.request != lead && !slot.request->decoding &&
                plain_prompt(*slot.request)) {
                candidates.push_back(slot.request);
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) { return prefills_before(*a, *b); });
        const auto shares_store = [&](const Request& r) {
            return std::any_of(packed.begin(), packed.end(),
                               [&](const Packed& p) { return waiting_for(r, *p.request); });
        };
        for (const auto& request : candidates) {
            if (chunk - total < kMinSharedPiece) { break; }
            if (shares_store(*request)) { continue; }
            std::optional<std::uint32_t> n;
            try {
                n = begin_prefill(request);
            } catch (...) {
                fail(request, std::current_exception());
                continue;
            }
            if (!n) { continue; }
            const auto left = static_cast<std::uint32_t>(request->prompt_tokens.size()) -
                              request->prefilled;
            if (*n > chunk - total) {
                // Only a step that does not end its prompt is cut to the room left.
                if (*n == left) { continue; }
                n = chunk - total;
            }
            packed.push_back({request, *n});
            total += *n;
        }
        if (packed.size() == 1) {
            feed_prompt(lead, *lead_n);
            return;
        }
        std::vector<typename Instance::Piece> pieces;
        std::vector<std::uint32_t> columns;
        std::uint32_t rows = 0;
        for (const Packed& p : packed) {
            const Request& r = *p.request;
            const bool ends  = r.prefilled + p.tokens == r.prompt_tokens.size();
            pieces.push_back(
                {.sequence = r.slot,
                 .tokens   = std::span<const TokenId>(r.prompt_tokens).subspan(r.prefilled, p.tokens),
                 .logits   = ends});
            columns.push_back(ends ? rows++ : 0);
        }
        try {
            executor.forward_pieces(pieces);
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            for (std::size_t i = 1; i < packed.size(); ++i) { fail(packed[i].request, error); }
            throw;
        }
        {
            std::lock_guard lock(stats_mutex);
            ++stats.shared_prefill_passes;
            stats.shared_prefill_requests += packed.size();
        }
        for (std::size_t i = 0; i < packed.size(); ++i) {
            try {
                end_prefill(packed[i].request, packed[i].tokens, columns[i], std::max(rows, 1U));
            } catch (...) { fail(packed[i].request, std::current_exception()); }
        }
    }

    // After the request's next `n` prompt tokens ran (their logits, when they end the prompt, in
    // column `column` of `rows`; a branched read's first branches `lengths` beside them): its
    // bookkeeping, a stored prefix or anchor where the step ends at one, and at the prompt's end
    // its first token.
    void end_prefill(const std::shared_ptr<Request>& request, std::uint32_t n,
                     std::uint32_t column, std::uint32_t rows,
                     std::span<const std::uint32_t> lengths = {}) {
        Request& r          = *request;
        Slot& slot          = slots[r.slot];
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const auto chunk    = std::span<const TokenId>(r.prompt_tokens).subspan(r.prefilled, n);
        slot.fed.insert(slot.fed.end(), chunk.begin(), chunk.end());
        for (const MediaMark& mark : r.media) {
            if (mark.begin >= r.prefilled && mark.begin < r.prefilled + n) {
                slot.media.push_back(mark);
            }
        }
        r.prefilled += n;
        r.progress = Clock::now();
        count_prefill(r, r.prefilled - r.reused, r.progress);
        if (reuse_prefixes && r.reusable &&
            std::binary_search(r.shared_at.begin(), r.shared_at.end(), r.prefilled)) {
            store_image(r.slot, slot.fed, slot.media, nullptr,
                        r.prefilled == r.checkpoint_at || r.prefilled == r.departure_at
                            ? PrefixReusePath::PrivateLongAnchor
                            : PrefixReusePath::SharedStablePrefix);
        }
        if (reuse_prefixes && r.reusable && r.prefilled == r.anchor_at) {
            executor.snapshot(r.slot, slot.snapshot);
            slot.anchor_path  = anchor_path(r);
            slot.anchor       = slot.fed;
            slot.anchor_media = slot.media;
        }
        if (r.observation.prompt_progress) {
            CUDA_CHECK(ninfer::wait_for_stream(executor.head_stream()));
            executor.check_experts();
            {
                std::lock_guard lock(r.mutex);
                r.stream_progress =
                    PromptProgress{.total_prompt_tokens     = prompt_n,
                                   .reused_prompt_tokens    = r.reused,
                                   .processed_prompt_tokens = r.prefilled,
                                   .elapsed_ns = elapsed_ns(r.admitted, Clock::now())};
            }
            r.cv.notify_all();
        }
        if (r.prefilled < prompt_n) { return; }
        if (!lengths.empty()) {
            read_branches(request, lengths);
            return;
        }
        if (r.branches) { return; } // the next steps run the branches
        finish_prompt(request, column, rows);
    }

    // One step of a branched read: the current branch's next tokens, from the snapshot at the
    // prompt's end when the branch begins, and once they are in, its first token read. When the
    // last branch is read, the request publishes the first branch's token and finishes.
    void branch_step(const std::shared_ptr<Request>& request) {
        Request& r                        = *request;
        Slot& slot                        = slots[r.slot];
        auto& executor                    = *instance.executor;
        const auto prompt_n               = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const runtime::ReadBranch& branch = (*r.branches)[r.branch_results.size()];
        // Branches that fit a prompt chunk run in shared passes, which leave the sequence at the
        // prompt's end (branch_pass); a longer one runs alone, chunk by chunk, from the snapshot
        // it leaves at the prompt's end.
        const std::size_t room = std::min<std::size_t>(executor.options().prefill_chunk,
                                                       executor.options().max_context - prompt_n);
        if (r.branch_fed == 0 && branch.tokens.size() <= room) {
            if (slot.fed != r.prompt_tokens) {
                if (slot.anchor != r.prompt_tokens) {
                    throw std::logic_error("a branched read lost the state at its prompt's end");
                }
                executor.restore(r.slot, slot.snapshot);
                slot.fed   = slot.anchor;
                slot.media = slot.anchor_media;
            }
            branch_pass(request);
            return;
        }
        // A branch starts from the state at the prompt's end: the sequence's own at the first
        // branch, kept in its snapshot (the anchor) for the others.
        if (r.branch_fed == 0) {
            if (slot.fed == r.prompt_tokens) {
                if (slot.anchor != slot.fed) {
                    executor.snapshot(r.slot, slot.snapshot);
                    slot.anchor_path  = PrefixReusePath::PrivateResponseReplay;
                    slot.anchor       = slot.fed;
                    slot.anchor_media = slot.media;
                }
            } else {
                if (slot.anchor != r.prompt_tokens) {
                    throw std::logic_error("a branched read lost the state at its prompt's end");
                }
                executor.restore(r.slot, slot.snapshot);
                slot.fed   = slot.anchor;
                slot.media = slot.anchor_media;
            }
        }
        const std::uint32_t n = prefill_step_tokens(r);
        const auto chunk      = std::span<const TokenId>(branch.tokens).subspan(r.branch_fed, n);
        executor.forward(r.slot, chunk, r.branch_fed + n < branch.tokens.size() ? 0U : 1U);
        NINFER_CUDA_STAGE("prefill");
        slot.fed.insert(slot.fed.end(), chunk.begin(), chunk.end());
        r.branch_fed += n;
        r.progress = Clock::now();
        if (r.branch_fed < branch.tokens.size()) { return; }
        SampleRow row = sample_row(r);
        row.readout   = branch.readout_tokens.empty() ? nullptr : &branch.readout_tokens;
        TokenId token = 0;
        runtime::RawTokenLogprob record;
        sample(std::span(&row, 1), ops::kSamplePurposePrefill, std::span(&token, 1),
               std::span(&record, 1));
        if (r.branch_results.empty()) {
            r.branch_token  = token;
            r.branch_record = record;
        }
        r.branch_results.push_back(BranchResult{
            .prompt_tokens = prompt_n + static_cast<std::uint32_t>(branch.tokens.size()),
            .first         = instance.frontend.token_logprob(record)});
        r.branch_fed = 0;
        if (r.branch_results.size() < r.branches->size()) { return; }
        finish_prompt(request);
    }

    // The read's next branches that fit `room` tokens of a pass together; the branches take cache
    // slots one after another past the prompt.
    void next_branches(const Request& r, std::size_t room, std::vector<TokenId>& tokens,
                       std::vector<std::uint32_t>& lengths) const {
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const std::vector<runtime::ReadBranch>& branches = *r.branches;
        room = std::min<std::size_t>(room, instance.executor->options().max_context - prompt_n);
        for (std::size_t b = r.branch_results.size();
             b < branches.size() && lengths.size() < Instance::Executor::kMaxLogitRows &&
             tokens.size() + branches[b].tokens.size() <= room;
             ++b) {
            tokens.insert(tokens.end(), branches[b].tokens.begin(), branches[b].tokens.end());
            lengths.push_back(static_cast<std::uint32_t>(branches[b].tokens.size()));
        }
    }

    // The next branches of a branched read that fit one prompt chunk together, in one pass from
    // the sequence at the prompt's end (Executor::forward_branches), which leaves it there.
    void branch_pass(const std::shared_ptr<Request>& request) {
        Request& r     = *request;
        auto& executor = *instance.executor;
        std::vector<TokenId> tokens;
        std::vector<std::uint32_t> lengths;
        next_branches(r, executor.options().prefill_chunk, tokens, lengths);
        executor.forward_branches(r.slot, tokens, lengths);
        r.progress = Clock::now();
        read_branches(request, lengths);
    }

    // The first tokens of the branches a pass just ran (`lengths`, the read's next ones), a lane's
    // worth of rows at a time; the request finishes after its last branch.
    void read_branches(const std::shared_ptr<Request>& request,
                       std::span<const std::uint32_t> lengths) {
        Request& r          = *request;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        const std::vector<runtime::ReadBranch>& branches = *r.branches;
        const std::size_t first                          = r.branch_results.size();
        const Tensor logits =
            instance.executor->logits(static_cast<std::uint32_t>(lengths.size()));
        const std::size_t width = slots.size();
        for (std::size_t at = 0; at < lengths.size(); at += width) {
            const std::size_t n = std::min(width, lengths.size() - at);
            std::vector<SampleRow> rows(n, sample_row(r));
            for (std::size_t k = 0; k < n; ++k) {
                const runtime::ReadBranch& branch = branches[first + at + k];
                rows[k].readout = branch.readout_tokens.empty() ? nullptr : &branch.readout_tokens;
            }
            std::vector<TokenId> sampled(n);
            std::vector<runtime::RawTokenLogprob> records(n);
            const Tensor source =
                logits.slice(1, static_cast<std::int32_t>(at), static_cast<std::int32_t>(n));
            sample(rows, ops::kSamplePurposePrefill, sampled, records, &source);
            for (std::size_t k = 0; k < n; ++k) {
                if (sampled[k] < 0) { throw_numerical_failure(r); }
                if (r.branch_results.empty()) {
                    r.branch_token  = sampled[k];
                    r.branch_record = records[k];
                }
                const auto own = static_cast<std::uint32_t>(branches[first + at + k].tokens.size());
                r.branch_results.push_back(
                    BranchResult{.prompt_tokens = prompt_n + own,
                                 .first         = instance.frontend.token_logprob(records[k])});
            }
        }
        if (r.branch_results.size() < branches.size()) { return; }
        finish_prompt(request);
    }

    // Adds the prompt tokens the request computed since its last count (`computed` in all) and
    // the time since to the stats, so the throughput line shows a long prompt while it runs.
    void count_prefill(Request& r, std::uint32_t computed, Clock::time_point now) {
        const Clock::time_point from = std::max(r.prefill_start, r.prefill_counted_at);
        std::lock_guard lock(stats_mutex);
        if (computed > r.prefill_counted) {
            stats.computed_prefill_tokens += computed - r.prefill_counted;
            r.prefill_counted = computed;
        }
        if (now > from) { stats.prefill_seconds_total += seconds(from, now); }
        r.prefill_counted_at = now;
    }

    // The prompt is in (and a branched read's branches): the request takes its first token and
    // decodes from there.
    void finish_prompt(const std::shared_ptr<Request>& request, std::uint32_t column = 0,
                       std::uint32_t rows = 1) {
        Request& r          = *request;
        auto& executor      = *instance.executor;
        const auto prompt_n = static_cast<std::uint32_t>(r.prompt_tokens.size());
        CUDA_CHECK(ninfer::wait_for_stream(executor.head_stream()));
        executor.check_experts();
        r.prefill_end = Clock::now();
        if constexpr (requires { executor.vision_seconds(r.slot); }) {
            r.vision_seconds = executor.vision_seconds(r.slot);
        }
        count_prefill(r, prompt_n - r.reused, r.prefill_end);
        const auto& exec = r.options.execution;
        if (exec.requested_output_tokens == 0) {
            // A scored prompt asked for nothing more (ExecutionOptions::prompt_logprobs).
            finish(request, FinishReason::OutputLimit);
            return;
        }
        const std::uint32_t capacity =
            effective_output_capacity(exec.requested_output_tokens, max_context, prompt_n);
        r.budget.emplace(capacity, exec.requested_output_tokens <= capacity
                                       ? FinishReason::OutputLimit
                                       : FinishReason::ContextCapacity);
        r.penalties = exec.sampling.presence_penalty != 0.0F ||
                      exec.sampling.frequency_penalty != 0.0F ||
                      (exec.post_thinking_sampling &&
                       (exec.post_thinking_sampling->presence_penalty != 0.0F ||
                        exec.post_thinking_sampling->frequency_penalty != 0.0F));
        if (r.penalties) {
            CUDA_CHECK(cudaMemsetAsync(static_cast<std::int32_t*>(token_counts.p) +
                                           std::size_t(r.slot) * domain,
                                       0, std::size_t(domain) * sizeof(std::int32_t),
                                       executor.head_stream()));
        }
        r.position = prompt_n;
        r.decoding = true;
        // The first token's mask began with the request; when it is not done yet, the prompt's
        // last logits wait for it instead of the engine thread.
        if (r.branches) {
            accept(request, r.branch_token, &r.branch_record, Draws{});
            return;
        }
        const Tensor logits = executor.logits(rows);
        if (!mask_ready(r)) {
            defer_sample(r, logits, column, ops::kSamplePurposePrefill);
            return;
        }
        if (!mask_usable(request)) { return; }
        const SampleRow row = sample_row(r);
        TokenId token       = 0;
        runtime::RawTokenLogprob logprob;
        const Tensor source(static_cast<std::uint8_t*>(logits.data) +
                                std::size_t(column) * vocab_rows * sizeof(__nv_bfloat16),
                            DType::BF16, {logits.ne[0], 1});
        sample(std::span(&row, 1), ops::kSamplePurposePrefill, std::span(&token, 1),
               std::span(&logprob, 1), &source);
        accept(request, token, row.logprobs ? &logprob : nullptr,
               Draws{.logits = &source, .purpose = ops::kSamplePurposePrefill});
        next_mask(request);
    }

    [[nodiscard]] bool active(const std::shared_ptr<Request>& request) const {
        return slots.at(request->slot).request == request;
    }

    // Where the logits that drew a round's tokens are: token i's in column `column + i` of
    // `logits`, drawn for `purpose`. A banned word's hold keeps its token's.
    struct Draws {
        const Tensor* logits = nullptr;
        std::size_t column   = 0;
        std::int32_t purpose = ops::kSamplePurposeDecode;
    };

    // Applies the output policy to a sampled token: publishes what it accepts, then either
    // finishes the request or queues what its next decode step feeds.
    void accept(const std::shared_ptr<Request>& request, TokenId token,
                const runtime::RawTokenLogprob* logprob, const Draws& draws) {
        if (token < 0) { throw_numerical_failure(*request); }
        (void)accept(request, std::span<const TokenId>(&token, 1),
                     logprob != nullptr ? std::span<const runtime::RawTokenLogprob>(logprob, 1)
                                        : std::span<const runtime::RawTokenLogprob>{},
                     true, draws);
        check_capacity(request);
    }

    // Banned words: the round's token `index` begins a hold. The request keeps the logits that
    // drew it and how many tokens its sequence had read before it.
    void keep_words_hold(Request& r, std::uint32_t index, bool committed, const Draws& draws) {
        if (draws.logits == nullptr) {
            throw std::logic_error("a banned word's hold began without the logits of its token");
        }
        const std::size_t bytes  = vocab_rows * sizeof(__nv_bfloat16);
        const std::size_t stride = static_cast<std::size_t>(draws.logits->ne[0]) *
                                   sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::uint8_t*>(hold_logits.p) + std::size_t(r.slot) * bytes,
            static_cast<const std::uint8_t*>(draws.logits->data) + (draws.column + index) * stride,
            bytes, cudaMemcpyDeviceToDevice, instance.executor->head_stream()));
        r.words_fed     = slots[r.slot].fed.size() + (committed ? 0 : 1) + index;
        r.words_purpose = draws.purpose;
        // An executor that keeps no rings keeps the state where the hold begins (or will, when
        // the round commits).
        if constexpr (requires { instance.executor->hold(r.slot, 0u); }) {
            instance.executor->hold(r.slot, static_cast<std::uint32_t>(*r.words_fed));
        }
    }

    // Banned words: takes the request back to the state before generated token `words_rewind`,
    // the hold's, and draws that position again from the hold's logits once the grammar's mask,
    // which bans the dropped token there, is ready (next_mask). A speculative round calls it once
    // it has committed the tokens before the hold.
    void complete_words_rewind(Request& r) {
        const std::uint32_t to = *r.words_rewind;
        r.lookup_index.reset();
        r.words_rewind.reset();
        auto& executor = *instance.executor;
        Slot& slot     = slots[r.slot];
        if (!r.words_fed || to > r.generated.size() || slot.fed.size() < *r.words_fed) {
            throw std::logic_error("banned-word rewind without the hold it returns to");
        }
        const std::size_t back_to = *r.words_fed;
        const std::span<const TokenId> dropped(r.generated.data() + to, r.generated.size() - to);
        if (r.penalties) {
            runtime::uncount_tokens(static_cast<std::int32_t*>(token_counts.p) +
                                        std::size_t(r.slot) * domain,
                                    dropped, executor.head_stream());
        }
        r.budget->release(static_cast<std::uint32_t>(dropped.size()));
        r.generated.resize(to);
        if (r.hold_fed && *r.hold_fed > back_to) { r.hold_fed.reset(); }
        if (slot.fed.size() > back_to) {
            const auto tokens = static_cast<std::uint32_t>(slot.fed.size() - back_to);
            if (!executor.rewind(r.slot, tokens)) {
                throw std::logic_error("The executor could not return to a banned word's hold");
            }
            shorten(slot, back_to);
            r.position -= tokens;
        }
        r.feed.clear();
        const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::uint8_t*>(saved_logits.p) + std::size_t(r.slot) * bytes,
            static_cast<const std::uint8_t*>(hold_logits.p) + std::size_t(r.slot) * bytes, bytes,
            cudaMemcpyDeviceToDevice, executor.head_stream()));
        r.awaiting_sample  = true;
        r.awaiting_purpose = r.words_purpose;
        r.redrawing        = true;
        r.mask.reset();
    }

    // A turn that ended at a stop string: the sequence goes back to what it had read before the
    // token that begins the match, the state the visible text continues, when its rings still
    // hold that position's window. Otherwise it keeps its live state, which no later prompt
    // continues.
    void rewind_to_hold(Request& r) {
        r.lookup_index.reset();
        r.stop_rewind = false;
        Slot& slot    = slots[r.slot];
        if (!r.hold_fed || *r.hold_fed >= slot.fed.size()) { return; }
        const auto tokens = static_cast<std::uint32_t>(slot.fed.size() - *r.hold_fed);
        if (instance.executor->rewind(r.slot, tokens)) { shorten(slot, *r.hold_fed); }
    }

    // A request whose next feed would pass the context finishes.
    void check_capacity(const std::shared_ptr<Request>& request) {
        if (active(request) && request->position + request->feed.size() > max_context) {
            finish_now(request, FinishReason::ContextCapacity);
        }
    }

    // A Mistral 5 sequence cannot rewind its recurrent matrices to an arbitrary token
    // as Flint and Muse can rewind their rings. Keep the first committed boundary at a
    // tool call so a client that serializes its arguments differently can still reuse
    // the reasoning. The live endpoint and the prompt checkpoint stay in place.
    void checkpoint_tool_call(Request& r) {
        if constexpr (std::is_same_v<Instance, Mistral5Instance>) {
            if (r.saw_tool_call || !reuse_prefixes || !r.reusable || r.disposable || r.branches ||
                !store.enabled() || !r.output.in_tool_call()) {
                return;
            }
            r.saw_tool_call = true;
            const Slot& slot = slots[r.slot];
            const auto at = static_cast<std::uint32_t>(slot.fed.size());
            if (at < r.prompt_tokens.size() + kMinStoredTokens) { return; }
            // Only the generated part saves work over the existing prompt anchor.
            const auto bytes = instance.executor->image_bytes(at);
            if (bytes > store.host_budget() ||
                double(at - r.prompt_tokens.size()) * kPrefillSecondsPerToken <=
                    2.0 * double(bytes) / kImageCopyBytesPerSecond) {
                return;
            }
            store_image(r.slot, slot.fed, slot.media, nullptr, PrefixReusePath::PrivateResponseReplay);
        }
    }

    // The same for a run of sampled tokens (a speculative round's licensed tokens), without the
    // capacity check, which the caller makes once the round's position is known: returns how many
    // of them the policy accepted. The next step feeds the last accepted one (the first when none
    // was, as a single sampled token is fed whatever the policy decides).
    // `committed`: the sequence has read what the tokens follow; a speculative round, which has
    // yet to read its anchor, commits after the policy has decided, and a request the policy
    // ends there finishes after that commit.
    std::uint32_t accept(const std::shared_ptr<Request>& request, std::span<const TokenId> tokens,
                         std::span<const runtime::RawTokenLogprob> logprobs, bool committed,
                         const Draws& draws) {
        Request& r                    = *request;
        const OutputDecision decision = r.output.preview_model(tokens, r.budget->remaining(),
                                                               r.budget->limit_reason(), logprobs);
        const auto now = Clock::now();
        if (r.first_token == Clock::time_point{}) { r.first_token = now; }
        r.last_token = now;
        r.progress   = now;
        if (decision.accepted_tokens > tokens.size()) {
            throw std::logic_error("output policy accepted more than the sampled tokens");
        }
        const std::uint32_t accepted = decision.accepted_tokens;
        if (accepted > 0) {
            r.generated.insert(r.generated.end(), tokens.begin(), tokens.begin() + accepted);
            r.budget->commit(accepted);
        }
        std::optional<GenerationTimingObservation> timing;
        if (r.observation.live_timings) {
            timing = GenerationTimingObservation{
                .generated_tokens      = static_cast<std::uint32_t>(r.generated.size()),
                .prompt_elapsed_ns     = elapsed_ns(r.admitted, r.first_token),
                .generation_elapsed_ns = elapsed_ns(r.first_token, now)};
        }
        push_events(r, r.output.commit_preview(), timing);
        {
            std::lock_guard lock(stats_mutex);
            stats.committed_decode_tokens += accepted;
        }
        // The match of a stop string began at accepted token `stop_hold_after`: the sequence had
        // read, or will have once the round commits, this many tokens before it.
        if (accepted > 0 && decision.stop_hold_after && *decision.stop_hold_after < accepted) {
            r.hold_fed = slots[r.slot].fed.size() + (committed ? 0 : 1) + *decision.stop_hold_after;
        }
        if (!decision.bad_words_hold_alive) { r.words_fed.reset(); }
        if (decision.bad_words_hold_after) {
            keep_words_hold(r, *decision.bad_words_hold_after, committed, draws);
        }
        if (decision.bad_words_rewind) {
            // A banned word was completed: the output stands at its hold again.
            r.words_rewind = *decision.bad_words_rewind;
            if (committed) {
                // The draw counted the round's token, which the output did not take.
                if (r.penalties) {
                    runtime::uncount_tokens(static_cast<std::int32_t*>(token_counts.p) +
                                                std::size_t(r.slot) * domain,
                                            tokens.subspan(accepted),
                                            instance.executor->head_stream());
                }
                complete_words_rewind(r);
            }
            return accepted;
        }
        if (decision.finished()) {
            if (decision.stop_cut) {
                if (committed) {
                    rewind_to_hold(r);
                } else {
                    r.stop_rewind = true;
                }
            }
            finish_committed(request, decision.finish_reason, committed);
            return accepted;
        }
        if (committed) { checkpoint_tool_call(r); }
        r.feed.assign(1, tokens[accepted > 0 ? accepted - 1 : 0]);
        if (decision.continuation == ContinuationAction::ApplyTargetControl) {
            // A reached thinking budget or the loop guard's conclusion closes the reasoning the
            // model opened: append the control span (<guidance></think>) to the next step's feed.
            const auto pending_control = r.output.pending_control_tokens();
            const std::vector<TokenId> control(pending_control.begin(), pending_control.end());
            const OutputDecision forced = r.output.preview_control(control, r.budget->remaining());
            if (forced.accepted_tokens != control.size() || forced.finished()) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "thinking control preview returned an invalid decision");
            }
            r.generated.insert(r.generated.end(), control.begin(), control.end());
            r.budget->commit(static_cast<std::uint32_t>(control.size()));
            push_events(r, r.output.commit_preview(), std::nullopt);
            r.feed.insert(r.feed.end(), control.begin(), control.end());
        }
        if (r.cancelled.load(std::memory_order_acquire)) {
            (void)r.output.preview_terminal(FinishReason::Cancelled);
            push_events(r, r.output.commit_preview(), std::nullopt);
            finish_committed(request, FinishReason::Cancelled, committed);
        }
        return accepted;
    }

    // Whether the request's next step can be a speculative round: an Engine with drafts, room for
    // a draft in the context and the output (each proposer keeps to the room it has), and no switch
    // of sampling parameters pending (a reasoning block that has not closed yet when the request
    // samples its answer differently).
    [[nodiscard]] bool speculates(const Request& r) const {
        // A structured row speculates while its masks are cheap enough for the round to fill its
        // columns during the verification; otherwise it decodes plainly, a mask ahead.
        return drafts > 0 && (!r.constrained || r.mask_cost.speculates()) && r.feed.size() == 1 &&
               r.position + 2 <= max_context &&
               r.output.model_token_budget_remaining(r.budget->remaining()) > 1 &&
               !(r.options.execution.post_thinking_sampling && !r.post_thinking);
    }

    // The drafts a round takes, of a proposer that drafts up to `widest`, while `decoding` requests
    // decode at once. Each verified row routes to its own experts, so the rows a round adds cost
    // more as requests join; Gemma 4's measurement of this on an RTX 3090 (two requests gain with
    // one draft each and lose with three, four lose with one) sets the same bounds here.
    [[nodiscard]] static std::uint32_t round_drafts(std::size_t decoding,
                                                    std::uint32_t widest) noexcept {
        if (decoding <= 1U) { return widest; }
        if (decoding <= 4U) {
            const std::uint32_t cap = std::max(1U, 16U / static_cast<std::uint32_t>(decoding) - 1U);
            return std::min(widest, cap);
        }
        return decoding <= 8U ? std::min(widest, 1U) : 0U;
    }

    // Context lookup (--lookup-ngram N): when the request's last N tokens, its anchor last, appeared
    // earlier in its sequence, up to `steps` tokens that followed then; verification keeps the
    // output exact. The count proposed, 0 without a match.
    std::uint32_t lookup(Request& r, std::uint32_t steps, TokenId* out) {
        std::vector<TokenId>& ledger = slots[r.slot].fed;
        ledger.push_back(r.feed.front());
        const std::uint32_t found = runtime::lookup_draft(
            ledger, lookup_ngram, steps, out, slots[r.slot].lookup_cursor, &r.lookup_index);
        ledger.pop_back();
        return found;
    }

    // Model proposals of `steps` drafts for each request of `rows` at once, each cut after its
    // first draft at or below the floor.
    std::vector<std::vector<TokenId>> drafter_proposals(
        const std::vector<std::shared_ptr<Request>>& rows, std::uint32_t steps) {
        std::vector<std::uint32_t> sequences;
        std::vector<std::int32_t> anchors;
        for (const auto& request : rows) {
            sequences.push_back(request->slot);
            anchors.push_back(request->feed.front());
        }
        std::vector<std::int32_t> drafted(rows.size() * steps);
        std::vector<float> confidence(rows.size() * steps);
        if constexpr (requires(std::span<const ops::SamplingConfig> s) {
                          instance.executor->draft(sequences, anchors, steps, drafted, confidence, s);
                      }) {
            // A Gumbel row (--gumbel-sampling above temperature 0) proposes the drafter's own
            // draws under the target's noise (runtime/contract/draft_sampling.h); without one
            // every row drafts greedily.
            std::vector<ops::SamplingConfig> samplers;
            for (const auto& request : rows) {
                samplers.push_back(runtime::draft_sampling(*sample_row(*request).params));
            }
            if (std::none_of(samplers.begin(), samplers.end(), [](const ops::SamplingConfig& c) {
                    return c.draw == ops::kSampleDrawGumbel;
                })) {
                samplers.clear();
            }
            instance.executor->draft(sequences, anchors, steps, drafted, confidence, samplers);
            NINFER_CUDA_STAGE("draft");
        } else if constexpr (requires {
                                 instance.executor->draft(sequences, anchors, steps, drafted,
                                                          confidence, draft_floor);
                             }) {
            instance.executor->draft(sequences, anchors, steps, drafted, confidence, draft_floor);
            NINFER_CUDA_STAGE("draft");
        } else if constexpr (requires { instance.executor->draft(sequences, anchors, steps, drafted, confidence); }) {
            instance.executor->draft(sequences, anchors, steps, drafted, confidence);
            NINFER_CUDA_STAGE("draft");
        } else {
            throw std::logic_error("The executor has no external drafter");
        }
        std::vector<std::vector<TokenId>> out(rows.size());
        for (std::size_t j = 0; j < rows.size(); ++j) {
            std::uint32_t length = steps;
            for (std::uint32_t i = 0; i < steps; ++i) {
                const float p = confidence[j * steps + i];
                if (!std::isfinite(p)) {
                    throw std::runtime_error("Non-finite draft confidence");
                }
                if (draft_floor > 0 && length == steps && p <= draft_floor) { length = i + 1; }
            }
            out[j].assign(drafted.begin() + std::ptrdiff_t(j * steps),
                          drafted.begin() + std::ptrdiff_t(j * steps + length));
        }
        return out;
    }

    // One step of every decoding request. Those whose context or drafter proposes a continuation
    // run one speculative round together, the rest one batched decode step.
    void decode_step() {
        std::vector<std::shared_ptr<Request>> alone, batch, speculative, drafting;
        std::vector<std::uint32_t> drafting_caps;
        std::vector<std::vector<TokenId>> proposals;
        // Which of the round's proposals came from a context lookup.
        std::vector<char> looked_up;
        std::size_t decoding = 0;
        bool any_logprobs    = false;
        for (const Slot& slot : slots) {
            if (slot.request && slot.request->decoding) {
                ++decoding;
                any_logprobs = any_logprobs || slot.request->options.execution.logprobs;
            }
        }
        const bool use_dynamic_borrow =
            !policy_legacy &&
            policy_cfg.draft_budget_mode == policy::DraftBudgetMode::DynamicBorrow &&
            !any_logprobs && decoding > 0 && decoding <= policy::kDraftRowPool &&
            (model_drafts > 0 || lookup_drafts > 0);

        struct SpecCand {
            std::shared_ptr<Request> req;
            bool lookup_match            = false;
            std::uint32_t max_draft_room = 0;
            std::vector<TokenId> lookup_proposal;
        };
        std::vector<SpecCand> spec_cands;

        // The drafter's drafts a round, and a context lookup's (legacy static-equal path).
        const std::uint32_t steps        = round_drafts(decoding, model_drafts);
        const std::uint32_t lookup_steps = round_drafts(decoding, lookup_drafts);
        std::vector<std::shared_ptr<Request>> deferred;
        for (const Slot& slot : slots) {
            // A copy: finishing or failing the request clears its slot.
            const std::shared_ptr<Request> request = slot.request;
            if (!request || !request->decoding) { continue; }
            if (request->awaiting_sample) {
                // Its logits wait for its grammar mask; a cancellation need not.
                if (mask_ready(*request)) {
                    if (mask_usable(request)) { deferred.push_back(request); }
                } else if (request->cancelled.load(std::memory_order_acquire)) {
                    finish_now(request, FinishReason::Cancelled);
                }
                continue;
            }
            if (request->feed.size() > 1) {
                alone.push_back(request);
                continue;
            }
            if (use_dynamic_borrow) {
                if (speculates(*request)) {
                    const auto budget_rem = request->output.model_token_budget_remaining(
                        request->budget->remaining());
                    const std::uint32_t max_draft_room = std::min<std::uint32_t>(
                        max_context - request->position - 1U,
                        budget_rem > 1U
                            ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                  budget_rem - 1U, std::numeric_limits<std::uint32_t>::max()))
                            : 0U);
                    const std::uint32_t probe_room =
                        std::min<std::uint32_t>({lookup_drafts, 15U, max_draft_room});
                    std::vector<TokenId> proposal(probe_room);
                    const std::uint32_t found =
                        probe_room != 0U ? lookup(*request, probe_room, proposal.data()) : 0U;
                    if (found != 0U) {
                        proposal.resize(found);
                        spec_cands.push_back(SpecCand{.req             = request,
                                                      .lookup_match    = true,
                                                      .max_draft_room  = max_draft_room,
                                                      .lookup_proposal = std::move(proposal)});
                        continue;
                    }
                    if (model_drafts > 0U && max_draft_room > 0U) {
                        spec_cands.push_back(SpecCand{.req            = request,
                                                      .lookup_match   = false,
                                                      .max_draft_room = max_draft_room});
                        continue;
                    }
                }
                batch.push_back(request);
                continue;
            }
            if ((steps > 0 || lookup_steps > 0) && speculates(*request)) {
                const std::uint32_t room =
                    std::min<std::uint32_t>(lookup_steps, max_context - request->position - 1);
                std::vector<TokenId> proposal(room);
                const std::uint32_t found = room != 0 ? lookup(*request, room, proposal.data()) : 0;
                if (found != 0) {
                    proposal.resize(found);
                    proposals.push_back(std::move(proposal));
                    speculative.push_back(request);
                    looked_up.push_back(1);
                    continue;
                }
                if (steps > 0 && request->position + steps + 1 <= max_context) {
                    drafting.push_back(request);
                    continue;
                }
            }
            batch.push_back(request);
        }
        if (alone.empty() && batch.empty() && speculative.empty() && drafting.empty() &&
            spec_cands.empty() && deferred.empty()) {
            return;
        }
        // The decoding requests alone, every one drafting: a step the batch gate times, plain while
        // plain steps of that many requests commit tokens faster than rounds.
        const std::size_t spec_total =
            use_dynamic_borrow ? spec_cands.size() : (speculative.size() + drafting.size());
        const bool batch_gated =
            deferred.empty() && alone.empty() && batch.empty() && spec_total == decoding;
        if (batch_gated && decoding == 1) {
            const auto& lone_req = use_dynamic_borrow
                                       ? spec_cands.front().req
                                       : (speculative.empty() ? drafting : speculative).front();
            batch_gate.lone(lone_req->id);
        }
        if (batch_gated && !batch_gate.speculates(decoding)) {
            if (use_dynamic_borrow) {
                for (auto& sc : spec_cands) { batch.push_back(std::move(sc.req)); }
                spec_cands.clear();
            } else {
                batch.insert(batch.end(), speculative.begin(), speculative.end());
                batch.insert(batch.end(), drafting.begin(), drafting.end());
                drafting.clear();
                speculative.clear();
                proposals.clear();
                looked_up.clear();
            }
        }
        std::vector<std::pair<std::shared_ptr<Request>, std::size_t>> gated_from;
        if (batch_gated) {
            for (const auto* group : {&batch, &speculative, &drafting}) {
                for (const auto& request : *group) {
                    gated_from.emplace_back(request, request->generated.size());
                }
            }
            for (const auto& sc : spec_cands) {
                gated_from.emplace_back(sc.req, sc.req->generated.size());
            }
        }
        const auto start = Clock::now();
        const auto dec_snap_before = step_trace_writer.enabled()
            ? instance.executor->telemetry_snapshot()
            : typename Instance::Executor::TelemetrySnapshot{};
        struct DecPre { std::shared_ptr<Request> req; std::size_t gen_before; std::uint32_t pos_before; };
        std::vector<DecPre> dec_pre;
        if (step_trace_writer.enabled()) {
            dec_pre.reserve(alone.size() + batch.size() + speculative.size() + drafting.size() +
                            spec_cands.size());
            for (const auto* g : {&alone, &batch, &speculative, &drafting}) {
                for (const auto& rq : *g) {
                    dec_pre.push_back({rq, rq->generated.size(), rq->position});
                }
            }
            for (const auto& sc : spec_cands) {
                dec_pre.push_back({sc.req, sc.req->generated.size(), sc.req->position});
            }
        }
        // With --adaptive-mtp the drafter proposes the width the controller expects to commit the
        // most tokens a unit of round time.
        std::uint32_t window = steps;
        if (use_dynamic_borrow && !spec_cands.empty()) {
            const std::uint32_t pool_drafts =
                policy::kDraftRowPool > spec_cands.size()
                    ? static_cast<std::uint32_t>(policy::kDraftRowPool - spec_cands.size())
                    : 0U;
            const std::uint32_t max_mtp_cap = std::min(model_drafts, pool_drafts);
            window = max_mtp_cap;
            if (mtp_controller && max_mtp_cap > 0U) {
                std::vector<const runtime::MtpAdaptiveSignal*> signals;
                std::vector<std::uint32_t> available, room;
                std::uint64_t cohort = 1469598103934665603ULL;
                for (const auto& sc : spec_cands) {
                    if (sc.lookup_match) { continue; }
                    signals.push_back(&sc.req->mtp_signal);
                    const auto budget = sc.req->output.model_token_budget_remaining(
                        sc.req->budget->remaining());
                    room.push_back(static_cast<std::uint32_t>(std::min<std::uint64_t>(
                        {static_cast<std::uint64_t>(budget),
                         static_cast<std::uint64_t>(max_context - sc.req->position), 1U << 20})));
                    available.push_back(
                        std::min(max_mtp_cap, room.back() > 0 ? room.back() - 1U : 0U));
                    cohort = (cohort ^ (static_cast<std::uint64_t>(sc.req->slot) << 32U |
                                        static_cast<std::uint32_t>(
                                            sc.req->admitted.time_since_epoch().count()))) *
                             1099511628211ULL;
                }
                if (!signals.empty()) {
                    window = std::clamp<std::uint32_t>(
                        mtp_controller->select(signals, available, room, cohort), 1U, max_mtp_cap);
                }
            }
            std::vector<policy::DraftSlotInput> draft_inputs;
            draft_inputs.reserve(spec_cands.size());
            for (const auto& sc : spec_cands) {
                policy::DraftSlotInput in;
                if (sc.lookup_match) {
                    in.lookup_match = true;
                    in.accept_rate  = policy_cfg.lookup_marginal[0];
                    in.widest       = static_cast<std::uint32_t>(sc.lookup_proposal.size());
                } else {
                    in.lookup_match = false;
                    in.widest       = std::min(window, sc.max_draft_room);
                    const auto& sp  = sc.req->speculative;
                    const std::uint64_t mtp_d =
                        sp.drafted_tokens > sp.ngram_drafted_tokens
                            ? (sp.drafted_tokens - sp.ngram_drafted_tokens)
                            : 0ULL;
                    const std::uint64_t mtp_a =
                        sp.accepted_tokens > sp.ngram_accepted_tokens
                            ? (sp.accepted_tokens - sp.ngram_accepted_tokens)
                            : 0ULL;
                    double rate =
                        mtp_d >= 4ULL
                            ? std::clamp(static_cast<double>(mtp_a) / static_cast<double>(mtp_d),
                                         0.0, 1.0)
                            : mtp_global_accept_ewma;
                    if (in.widest > 0U && sc.req->mtp_signal.needs_probe()) {
                        rate = std::max(rate, 0.05);
                    }
                    in.accept_rate = rate;
                    if (sc.req->mtp_signal.warmed()) {
                        in.has_mtp_marginal = true;
                        for (std::uint32_t d = 0; d < 4U; ++d) {
                            in.mtp_marginal[d] =
                                static_cast<double>(sc.req->mtp_signal.marginal_survival(d));
                        }
                        if (in.widest > 0U && sc.req->mtp_signal.needs_probe()) {
                            in.mtp_marginal[0] = std::max(in.mtp_marginal[0], 0.05);
                        }
                    }
                }
                draft_inputs.push_back(in);
            }
            // Guaranteed: b <= sum(alloc_rows) <= 16 (fits kernels::projection_tokens & together_graphs).
            const std::vector<policy::u32> alloc_rows =
                policy::allocate_draft_rows(policy_cfg, draft_inputs);
            std::vector<std::shared_ptr<Request>> zero_draft_spec;
            std::uint32_t max_draft_cap = 0;
            for (std::size_t i = 0; i < spec_cands.size(); ++i) {
                const std::uint32_t take = alloc_rows[i] > 1U ? (alloc_rows[i] - 1U) : 0U;
                auto& sc                 = spec_cands[i];
                if (sc.lookup_match) {
                    const std::uint32_t keep =
                        std::min<std::uint32_t>(take, static_cast<std::uint32_t>(sc.lookup_proposal.size()));
                    if (keep > 0U) {
                        sc.lookup_proposal.resize(keep);
                        proposals.push_back(std::move(sc.lookup_proposal));
                        speculative.push_back(std::move(sc.req));
                        looked_up.push_back(1);
                    } else {
                        zero_draft_spec.push_back(std::move(sc.req));
                    }
                } else if (take > 0U) {
                    drafting.push_back(std::move(sc.req));
                    drafting_caps.push_back(take);
                    max_draft_cap = std::max(max_draft_cap, take);
                } else {
                    zero_draft_spec.push_back(std::move(sc.req));
                }
            }
            if (!drafting.empty()) {
                auto drafted = drafter_proposals(drafting, max_draft_cap);
                for (std::size_t j = 0; j < drafting.size(); ++j) {
                    if (drafted[j].size() > drafting_caps[j]) {
                        drafted[j].resize(drafting_caps[j]);
                    }
                    proposals.push_back(std::move(drafted[j]));
                    speculative.push_back(drafting[j]);
                    looked_up.push_back(0);
                }
            }
            if (speculative.empty()) {
                for (auto& rq : zero_draft_spec) { batch.push_back(std::move(rq)); }
            } else {
                for (auto& rq : zero_draft_spec) {
                    proposals.emplace_back();
                    speculative.push_back(std::move(rq));
                    looked_up.push_back(0);
                }
            }
        } else {
            if (mtp_controller && !drafting.empty()) {
                std::vector<const runtime::MtpAdaptiveSignal*> signals;
                std::vector<std::uint32_t> available, room;
                std::uint64_t cohort = 1469598103934665603ULL;
                for (const auto& request : drafting) {
                    signals.push_back(&request->mtp_signal);
                    const auto budget = request->output.model_token_budget_remaining(
                        request->budget->remaining());
                    room.push_back(static_cast<std::uint32_t>(std::min<std::uint64_t>(
                        {static_cast<std::uint64_t>(budget),
                         static_cast<std::uint64_t>(max_context - request->position), 1U << 20})));
                    available.push_back(std::min(steps, room.back() > 0 ? room.back() - 1U : 0U));
                    cohort = (cohort ^ (static_cast<std::uint64_t>(request->slot) << 32U |
                                        static_cast<std::uint32_t>(
                                            request->admitted.time_since_epoch().count()))) *
                             1099511628211ULL;
                }
                window = std::clamp<std::uint32_t>(
                    mtp_controller->select(signals, available, room, cohort), 1, steps);
            }
            if (!drafting.empty()) {
                drafting_caps.assign(drafting.size(), window);
                auto drafted = drafter_proposals(drafting, window);
                for (std::size_t j = 0; j < drafting.size(); ++j) {
                    proposals.push_back(std::move(drafted[j]));
                    speculative.push_back(drafting[j]);
                    looked_up.push_back(0);
                }
            }
        }
        if (!deferred.empty()) { sample_deferred(deferred); }
        for (const auto& request : alone) {
            // The control span that closes the reasoning, after the token before it: one forward
            // of all of them, then the token after.
            Request& r = *request;
            if (r.constrained && !r.mask) { schedule_mask(r); }
            instance.executor->forward(r.slot, r.feed, 1);
            NINFER_CUDA_STAGE("decode");
            Slot& slot = slots[r.slot];
            slot.fed.insert(slot.fed.end(), r.feed.begin(), r.feed.end());
            r.position += static_cast<std::uint32_t>(r.feed.size());
            if (!mask_ready(r)) {
                defer_sample(r, instance.executor->logits(1), 0, ops::kSamplePurposeDecode);
                continue;
            }
            const SampleRow row = sample_row(r);
            TokenId token       = 0;
            runtime::RawTokenLogprob logprob;
            sample(std::span(&row, 1), ops::kSamplePurposeDecode, std::span(&token, 1),
                   std::span(&logprob, 1));
            try {
                if (!mask_usable(request)) { continue; }
                const Tensor logits = instance.executor->logits(1);
                accept(request, token, row.logprobs ? &logprob : nullptr, Draws{.logits = &logits});
                next_mask(request);
            } catch (...) { fail(request, std::current_exception()); }
        }
        if (!batch.empty()) { plain_step(batch); }
        if (!speculative.empty()) { speculative_round(speculative, proposals, looked_up, window); }
        const double step_seconds = seconds(start, Clock::now());
        // The controller times rounds of uniform drafter proposals alone: a step that ran nothing
        // else, looked nothing up, and proposed `window` drafts for every verified row.
        const bool uniform_mtp_round =
            !drafting.empty() && drafting.size() == speculative.size() && window >= 1U &&
            alone.empty() && batch.empty() && deferred.empty() &&
            std::none_of(looked_up.begin(), looked_up.end(), [](char l) { return l != 0; }) &&
            std::all_of(drafting_caps.begin(), drafting_caps.end(),
                        [&](std::uint32_t c) { return c == window; });
        if (mtp_controller && uniform_mtp_round) {
            mtp_controller->observe_execution(static_cast<std::uint32_t>(speculative.size()), window,
                                              step_seconds);
        }
        if (batch_gated) {
            std::size_t tokens = 0;
            for (const auto& [request, before] : gated_from) {
                tokens += request->generated.size() > before ? request->generated.size() - before : 0;
            }
            batch_gate.observe(decoding, static_cast<std::uint32_t>(tokens), step_seconds);
        }
        const double round_ns = step_seconds * 1e9;
        if (round_ns > 0.0) {
            if (decode_run >= 2) {
                // Only rounds after the first post-prefill sync reflect pure decode time.
                decode_round_ns =
                    0.75 * decode_round_ns + 0.25 * std::clamp(round_ns, 1000000.0, 500000000.0);
                decode_burst_ns += round_ns;
            } else {
                // Round 1's wall time includes the async prefill chunk finishing on the stream.
                decode_burst_ns += decode_round_ns;
            }
        }
        {
            const auto tok_now = Clock::now();
            std::uint32_t active_n = 0;
            for (const Slot& s : slots) {
                if (s.request) { ++active_n; }
            }
            for (const Slot& s : slots) {
                if (!s.request) { continue; }
                s.request->peak_concurrent = std::max(s.request->peak_concurrent, active_n);
                if (s.request->decoding) {
                    s.request->decode_rounds += 1;
                    if (s.request->last_tok_ts != Clock::time_point{}) {
                        const float gap_ms = static_cast<float>(seconds(s.request->last_tok_ts, tok_now) * 1e3);
                        s.request->tok_gaps_ms.push_back(gap_ms);
                    }
                    s.request->last_tok_ts = tok_now;
                }
            }
        }
        if (step_trace_writer.enabled() && !dec_pre.empty()) {
            const auto sa = instance.executor->telemetry_snapshot();
            const auto& sb = dec_snap_before;
            std::uint32_t tot_rows = static_cast<std::uint32_t>(alone.size() + batch.size());
            for (const auto& pr : proposals) { tot_rows += static_cast<std::uint32_t>(pr.size()) + 1U; }
            std::uint32_t tok_out = 0;
            std::string sl_json;
            sl_json.reserve(128);
            sl_json.push_back('[');
            for (std::size_t i = 0; i < dec_pre.size(); ++i) {
                const auto& dp = dec_pre[i];
                const std::uint32_t delta = dp.req->generated.size() > dp.gen_before
                    ? static_cast<std::uint32_t>(dp.req->generated.size() - dp.gen_before) : 0U;
                tok_out += delta;
                char sb_item[64];
                const int k = std::snprintf(sb_item, sizeof(sb_item), "%s[%llu,%u,%u]",
                    i == 0 ? "" : ",", static_cast<unsigned long long>(dp.req->id), dp.pos_before, delta);
                if (k > 0) { sl_json.append(sb_item, static_cast<std::size_t>(k)); }
            }
            sl_json.push_back(']');
            char buf[768];
            const int n = std::snprintf(
                buf, sizeof(buf),
                "{\"ev\":\"dec\",\"t_ns\":%lld,\"b\":%zu,\"rows\":%u,\"out\":%u,"
                "\"wall_ms\":%.2f,\"post_pf\":%u,\"kv_tok\":%llu,\"res\":%u,"
                "\"r0_c\":%llu,\"r0_t\":%llu,\"tg_h\":%llu,\"tg_ng\":%llu,"
                "\"exp_m\":%llu,\"exp_rb\":%llu,\"exp_cpu\":%llu,\"exp_svc_ms\":%.2f,\"sl\":%s}\n",
                static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - engine_start_ts).count()),
                dec_pre.size(), tot_rows, tok_out, step_seconds * 1e3, decode_run == 1 ? 1U : 0U,
                static_cast<unsigned long long>(sa.kv_tokens), sa.residency_mask,
                static_cast<unsigned long long>(sa.r0_cached_slots),
                static_cast<unsigned long long>(sa.r0_total_slots),
                static_cast<unsigned long long>(sa.tg_hits - sb.tg_hits),
                static_cast<unsigned long long>(sa.tg_non_graph - sb.tg_non_graph),
                static_cast<unsigned long long>(sa.exp_misses - sb.exp_misses),
                static_cast<unsigned long long>(sa.exp_read_bytes - sb.exp_read_bytes),
                static_cast<unsigned long long>(sa.exp_cpu_experts - sb.exp_cpu_experts),
                (sa.exp_service_seconds - sb.exp_service_seconds) * 1e3,
                sl_json.c_str());
            if (n > 0 && static_cast<std::size_t>(n) < sizeof(buf)) {
                step_trace_writer.write(buf, static_cast<std::size_t>(n));
            }
        }
        std::lock_guard lock(stats_mutex);
        stats.decode_rounds += 1;
        stats.decode_row_rounds += alone.size() + batch.size() + speculative.size();
        stats.decode_seconds_total += step_seconds;
    }

    // Keeps logits row `row` of `source` for the request until its grammar mask is ready.
    void defer_sample(Request& r, const Tensor& source, std::size_t row, std::int32_t purpose) {
        const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(saved_logits.p) + std::size_t(r.slot) * bytes,
                                   static_cast<const std::uint8_t*>(source.data) + row * bytes, bytes,
                                   cudaMemcpyDeviceToDevice, instance.executor->head_stream()));
        // The row came from a replayed graph that may wait on the device for the experts' host
        // service. A kernel that loads at its first launch behind such a graph, in another
        // request's prompt for example, never returns.
        if (instance.model->expert_residency() != ExpertResidency::Device) {
            CUDA_CHECK(ninfer::wait_for_stream(instance.executor->head_stream()));
            // A failed read ends the round here: the request may leave before its mask is ready,
            // and its sequence would stay for another prompt to go on from.
            instance.executor->check_experts();
        }
        r.awaiting_sample  = true;
        r.awaiting_purpose = purpose;
    }

    // Samples requests whose kept logits now have their masks.
    void sample_deferred(const std::vector<std::shared_ptr<Request>>& ready) {
        const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
        for (const std::int32_t purpose : {ops::kSamplePurposePrefill, ops::kSamplePurposeDecode}) {
            std::vector<std::shared_ptr<Request>> group;
            for (const auto& request : ready) {
                if (request->awaiting_purpose == purpose) { group.push_back(request); }
            }
            if (group.empty()) { continue; }
            std::vector<SampleRow> rows;
            for (std::size_t j = 0; j < group.size(); ++j) {
                CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<std::uint8_t*>(deferred_logits.p) + j * bytes,
                    static_cast<const std::uint8_t*>(saved_logits.p) + std::size_t(group[j]->slot) * bytes,
                    bytes, cudaMemcpyDeviceToDevice, instance.executor->head_stream()));
                rows.push_back(sample_row(*group[j]));
            }
            const Tensor source(deferred_logits.p, DType::BF16,
                                {static_cast<std::int32_t>(vocab_rows), static_cast<std::int32_t>(group.size())});
            std::vector<TokenId> sampled(group.size());
            std::vector<runtime::RawTokenLogprob> logprobs(group.size());
            sample(rows, purpose, sampled, logprobs, &source);
            for (std::size_t j = 0; j < group.size(); ++j) {
                group[j]->awaiting_sample = false;
                if (purpose == ops::kSamplePurposeDecode && drafts > 0 && !group[j]->redrawing) {
                    ++group[j]->speculative.fallback_steps;
                }
                group[j]->redrawing = false;
                try {
                    accept(group[j], sampled[j], rows[j].logprobs ? &logprobs[j] : nullptr,
                           Draws{.logits = &source, .column = j, .purpose = purpose});
                    next_mask(group[j]);
                } catch (...) { fail(group[j], std::current_exception()); }
            }
        }
    }

    void plain_step(const std::vector<std::shared_ptr<Request>>& batch) {
        auto& executor = *instance.executor;
        std::vector<std::uint32_t> sequences;
        std::vector<TokenId> tokens;
        for (const auto& request : batch) {
            sequences.push_back(request->slot);
            tokens.push_back(request->feed.front());
            // A structured row without its mask yet starts it now, to fill while the step runs.
            if (request->constrained && !request->mask) { schedule_mask(*request); }
        }
        executor.decode(sequences, tokens);
        NINFER_CUDA_STAGE("decode");
        // A grammar row whose mask is still being computed keeps its logits for later; the decode
        // step itself did not wait for the mask.
        const Tensor logits = executor.logits(static_cast<std::uint32_t>(batch.size()));
        std::vector<std::shared_ptr<Request>> now;
        std::vector<std::size_t> columns;
        for (std::size_t b = 0; b < batch.size(); ++b) {
            const auto& request = batch[b];
            slots[request->slot].fed.push_back(request->feed.front());
            request->position += 1;
            if (mask_ready(*request)) {
                now.push_back(request);
                columns.push_back(b);
            } else {
                defer_sample(*request, logits, b, ops::kSamplePurposeDecode);
            }
        }
        std::vector<SampleRow> rows;
        for (const auto& request : now) { rows.push_back(sample_row(*request)); }
        std::optional<Tensor> source;
        if (now.size() != batch.size() && !now.empty()) {
            const std::size_t bytes = vocab_rows * sizeof(__nv_bfloat16);
            for (std::size_t j = 0; j < now.size(); ++j) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(deferred_logits.p) + j * bytes,
                                           static_cast<const std::uint8_t*>(logits.data) + columns[j] * bytes,
                                           bytes, cudaMemcpyDeviceToDevice, executor.head_stream()));
            }
            source.emplace(Tensor(deferred_logits.p, DType::BF16,
                                  {static_cast<std::int32_t>(vocab_rows), static_cast<std::int32_t>(now.size())}));
        }
        std::vector<TokenId> sampled(now.size());
        std::vector<runtime::RawTokenLogprob> logprobs(now.size());
        if (!now.empty()) {
            sample(rows, ops::kSamplePurposeDecode, sampled, logprobs, source ? &*source : nullptr);
        }
        for (std::size_t b = 0; b < now.size(); ++b) {
            if (drafts > 0) { ++now[b]->speculative.fallback_steps; }
            try {
                if (!mask_usable(now[b])) { continue; }
                accept(now[b], sampled[b], rows[b].logprobs ? &logprobs[b] : nullptr,
                       Draws{.logits = source ? &*source : &logits,
                             .column = source ? b : columns[b]});
                next_mask(now[b]);
            } catch (...) { fail(now[b], std::current_exception()); }
        }
    }

    // One round of each request: the target verifies the anchor and its context's proposal at once,
    // the acceptance licenses a run of tokens on the device (the accepted drafts and a correction or
    // bonus, each the target's own keyed draw, so the output is what plain decoding samples), the
    // output policy takes what it accepts of the run, and the executor commits the tokens fed up to
    // the last of them. `window`: the drafts the drafter proposed this round.
    void speculative_round(const std::vector<std::shared_ptr<Request>>& batch,
                           const std::vector<std::vector<TokenId>>& proposals,
                           const std::vector<char>& looked_up, std::uint32_t window) {
        auto& executor      = *instance.executor;
        const std::size_t b = batch.size();
        std::vector<std::uint32_t> sequences;
        std::vector<TokenId> anchors;
        for (const auto& request : batch) {
            sequences.push_back(request->slot);
            anchors.push_back(request->feed.front());
        }
        std::vector<TokenId> all_drafts(b * drafts);
        std::vector<std::uint32_t> draft_extents(b);
        for (std::size_t j = 0; j < b; ++j) {
            draft_extents[j] = static_cast<std::uint32_t>(proposals[j].size());
            std::copy(proposals[j].begin(), proposals[j].end(),
                      all_drafts.begin() + std::ptrdiff_t(j * drafts));
        }
        // Each row verifies the drafts its output budget leaves room for (the correction takes one
        // more token).
        for (std::size_t j = 0; j < b; ++j) {
            const auto remaining = batch[j]->output.model_token_budget_remaining(
                batch[j]->budget->remaining());
            draft_extents[j] =
                static_cast<std::uint32_t>(std::min<std::size_t>(draft_extents[j], remaining - 1));
        }
        const std::size_t k = std::max<std::size_t>(
            1, *std::max_element(draft_extents.begin(), draft_extents.end()));
        const std::size_t w = k + 1;
        const auto columns  = static_cast<std::int32_t>(w);
        std::vector<TokenId> proposed;
        proposed.reserve(b * k);
        for (std::size_t j = 0; j < b; ++j) {
            proposed.insert(proposed.end(), all_drafts.begin() + std::ptrdiff_t(j * drafts),
                            all_drafts.begin() + std::ptrdiff_t(j * drafts + k));
        }
        // The rows are packed at their own widths, no row verifying columns it cannot take; a row
        // that gathers logprobs keeps every row at the round's width, the layout their gather reads.
        const bool packed = std::none_of(batch.begin(), batch.end(), [](const auto& request) {
            return request->options.execution.logprobs;
        });
        std::vector<std::uint32_t> widths(b);
        std::vector<std::int32_t> starts(b);
        std::vector<TokenId> tokens;
        for (std::size_t j = 0; j < b; ++j) {
            const std::size_t own = packed ? draft_extents[j] : k;
            starts[j]             = static_cast<std::int32_t>(tokens.size());
            widths[j]             = static_cast<std::uint32_t>(own + 1);
            tokens.push_back(anchors[j]);
            tokens.insert(tokens.end(), proposed.begin() + std::ptrdiff_t(j * k),
                          proposed.begin() + std::ptrdiff_t(j * k + own));
        }
        const auto verified_columns = static_cast<std::int32_t>(tokens.size());
        // A structured row's masks, one per column after its own drafts, fill in parallel while
        // the verification runs.
        std::vector<std::shared_ptr<runtime::GrammarMaskJob>> column_masks(b);
        for (std::size_t j = 0; j < b; ++j) {
            if (!batch[j]->constrained) { continue; }
            const std::size_t own = std::min<std::size_t>(draft_extents[j], k);
            allow_rewinds(*batch[j]);
            column_masks[j] = runtime::GrammarMaskJob::start(
                *batch[j]->output.grammar_state(), mask_words(),
                std::vector<TokenId>(proposed.begin() + std::ptrdiff_t(j * k),
                                     proposed.begin() + std::ptrdiff_t(j * k + own)));
        }
        executor.verify(sequences, tokens, widths);

        const cudaStream_t stream = executor.head_stream();
        NINFER_CUDA_STAGE("verify.target");
        std::vector<SampleRow> rows;
        for (const auto& request : batch) { rows.push_back(sample_row(*request)); }
        // The rows' sampling, each column of a structured row masked as its drafts before it leave
        // the grammar. A row whose grammar cannot serve samples unmasked and fails after the round.
        auto* configs = static_cast<ops::SamplingConfig*>(host_sample->data());
        std::vector<std::string> mask_failures(b);
        bool masked = false;
        for (std::size_t j = 0; j < b; ++j) {
            const SampleRow& row = rows[j];
            ops::SamplingConfig config;
            config.temperature       = row.params->temperature;
            config.top_k             = row.params->top_k;
            config.top_p             = row.params->top_p;
            config.min_p             = row.params->min_p;
            config.presence_penalty =
                row.exempt_penalties ? 0.0F : row.params->presence_penalty;
            config.frequency_penalty =
                row.exempt_penalties ? 0.0F : row.params->frequency_penalty;
            config.seed              = row.params->seed;
            config.draw              = row.params->gumbel ? ops::kSampleDrawGumbel
                                                          : ops::kSampleDrawInverseCdf;
            config.token_counts      = row.counts ? static_cast<std::int32_t*>(token_counts.p) +
                                                        std::size_t(row.slot) * domain
                                                  : nullptr;
            if (const auto& job = column_masks[j]) {
                job->wait();
                batch[j]->mask_cost.observe(job->seconds());
                mask_failures[j] = runtime::grammar_mask_problem(*job);
                if (mask_failures[j].empty()) {
                    // Columns past the row's own drafts are never taken; they stay unrestricted.
                    auto* words = static_cast<std::uint32_t*>(host_mask->data()) + j * w * mask_words();
                    std::copy_n(job->masks(), job->columns() * mask_words(), words);
                    std::fill(words + job->columns() * mask_words(), words + w * mask_words(),
                              ~std::uint32_t{0});
                    config.token_mask =
                        static_cast<const std::uint32_t*>(token_mask.p) + j * w * mask_words();
                    config.token_mask_stride = static_cast<std::int32_t>(mask_words());
                    masked                   = true;
                }
            }
            configs[j] = config;
        }
        if (masked) {
            CUDA_CHECK(cudaMemcpyAsync(token_mask.p, host_mask->data(),
                                       b * w * mask_words() * sizeof(std::uint32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(sample_config.p, configs, b * sizeof(ops::SamplingConfig),
                                   cudaMemcpyHostToDevice, stream));
        // Drafts, live draft counts and the tokens each request fed before the round.
        auto* staged = static_cast<std::int32_t*>(host_spec->data());
        std::copy(proposed.begin(), proposed.end(), staged);
        for (std::size_t j = 0; j < b; ++j) {
            staged[b * k + j]     = static_cast<std::int32_t>(draft_extents[j]);
            staged[b * k + b + j] = static_cast<std::int32_t>(batch[j]->position);
        }
        // Past the licensed run (b * (k + 2) + b * w + 2 * b): the rows' first columns.
        auto* staged_starts = staged + b * (k + 4) + b * w;
        std::copy(starts.begin(), starts.end(), staged_starts);
        CUDA_CHECK(
            cudaMemcpyAsync(spec_drafts.p, staged, b * k * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(spec_extents.p, staged + b * k, b * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(spec_lengths.p, staged + b * k + b, b * 4,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(spec_columns.p, staged_starts, b * 4, cudaMemcpyHostToDevice,
                                   stream));
        const auto rows_n         = static_cast<std::int32_t>(b);
        const Tensor logits       = executor.logits(static_cast<std::uint32_t>(verified_columns));
        for (std::size_t j = 0; j < b; ++j) {
            ban(logits, std::size_t(starts[j]), widths[j], rows[j].ban_token, stream);
        }
        const auto* device_config = static_cast<const ops::SamplingConfig*>(sample_config.p);
        const Tensor drafted(spec_drafts.p, DType::I32, {static_cast<std::int32_t>(k), rows_n});
        // The tokens' logprob records, from the distributions their columns are drawn from,
        // before the acceptance adds the round's tokens to the penalty counts.
        const bool gather     = std::any_of(rows.begin(), rows.end(),
                                            [](const SampleRow& row) { return row.logprobs; });
        const std::size_t top = b * w * kMaximumTokenLogprobs;
        auto* host_ids        = static_cast<std::int32_t*>(host_logprobs->data());
        auto* host_values     = reinterpret_cast<float*>(
            host_ids + slots.size() * (std::size_t(drafts) + 1) * kMaximumTokenLogprobs);
        if (gather) {
            Tensor ids(logprob_ids.p, DType::I32, {ops::kLogprobTopK, columns, rows_n});
            Tensor values(logprob_values.p, DType::FP32, {ops::kLogprobTopK, columns, rows_n});
            Tensor lse(logprob_lse.p, DType::FP32, {columns, rows_n});
            const Tensor flag(logprob_flag.p, DType::I32, {1});
            ops::logprob_topk(logits.view({logits.ne[0], columns, rows_n}), device_config, &drafted,
                              static_cast<std::int32_t>(domain), ids, values, lse, flag,
                              *sample_workspace, stream);
            CUDA_CHECK(cudaMemcpyAsync(host_ids, logprob_ids.p, top * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(host_values, logprob_values.p, top * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
        }
        for (std::size_t j = 0; j < b; ++j) {
            if (!rows[j].counts) { continue; }
            const std::size_t at = std::size_t(rows[j].slot) * domain * sizeof(std::int32_t);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(counts_backup.p) + at,
                                       static_cast<const std::byte*>(token_counts.p) + at,
                                       std::size_t(domain) * sizeof(std::int32_t),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        Tensor targets(spec_targets.p, DType::I32, {verified_columns});
        ops::argmax(logits, targets, static_cast<std::int32_t>(domain), stream);
        Tensor extents(spec_extents.p, DType::I32, {rows_n});
        Tensor lengths(spec_lengths.p, DType::I32, {rows_n});
        Tensor round_anchors(spec_anchors.p, DType::I32, {rows_n});
        Tensor licensed(spec_licensed.p, DType::I32, {columns, rows_n});
        Tensor counts(spec_counts.p, DType::I32, {rows_n});
        Tensor accepted(spec_accepted.p, DType::I32, {rows_n});
        {
            auto scope = sample_workspace->scope();
            const Tensor column_starts(spec_columns.p, DType::I32, {rows_n});
            ops::speculative_accept_coupled_drafts(
                targets, logits, drafted, extents, lengths, round_anchors, licensed, counts,
                accepted, static_cast<std::int32_t>(domain), device_config, *sample_workspace,
                stream, &column_starts);
        }
        auto* host = staged + b * (k + 2);
        CUDA_CHECK(
            cudaMemcpyAsync(host, spec_licensed.p, b * w * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(host + b * w, spec_counts.p, b * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(host + b * w + b, spec_accepted.p, b * 4, cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        instance.executor->check_experts();

        // The output policy takes its part of each licensed run; the executor then keeps the tokens
        // fed up to the last one taken.
        std::vector<std::uint32_t> kept(b, 1);
        std::vector<char> failed(b, 0);
        for (std::size_t j = 0; j < b; ++j) {
            const auto& request           = batch[j];
            Request& r                    = *request;
            const std::int32_t licensed_n = host[b * w + j];
            const std::int32_t drafts_n   = host[b * w + b + j];
            const std::int32_t* run       = host + j * w;
            if (licensed_n < 1 || licensed_n > columns) {
                throw std::runtime_error("Draft verification returned an invalid licensed run");
            }
            // Non-finite logits (the sampler's marker) or an id outside the vocabulary in the run:
            // this request ends, the round's other rows commit.
            if (std::any_of(run, run + licensed_n, [&](std::int32_t token) {
                    return token < 0 || std::uint32_t(token) >= domain;
                })) {
                try {
                    throw_numerical_failure(r);
                } catch (...) { fail(request, std::current_exception()); }
                failed[j] = 1;
                continue;
            }
            std::vector<runtime::RawTokenLogprob> records;
            if (rows[j].logprobs) {
                for (std::int32_t i = 0; i < licensed_n; ++i) {
                    runtime::RawTokenLogprob record{.id = run[i], .logprob = kLogprobSentinel};
                    for (std::size_t t = 0; t < kMaximumTokenLogprobs; ++t) {
                        const std::size_t at = (j * w + std::size_t(i)) * kMaximumTokenLogprobs + t;
                        record.top_ids[t]    = host_ids[at];
                        record.top_values[t] = host_values[at];
                        if (host_ids[at] == run[i]) { record.logprob = host_values[at]; }
                    }
                    records.push_back(record);
                }
            }
            r.speculative.rounds += 1;
            r.speculative.drafted_tokens += draft_extents[j];
            r.speculative.accepted_tokens += std::uint32_t(drafts_n);
            if (looked_up[j] != 0) {
                // Reported with the n-gram proposals as well: the context, not a model, proposed
                // them.
                ++r.speculative.ngram_rounds;
                r.speculative.ngram_drafted_tokens += draft_extents[j];
                r.speculative.ngram_accepted_tokens += std::uint32_t(drafts_n);
            } else if (draft_extents[j] > 0) {
                r.mtp_signal.observe(draft_extents[j], std::uint32_t(drafts_n));
                const double rate =
                    static_cast<double>(drafts_n) / static_cast<double>(draft_extents[j]);
                mtp_global_accept_ewma = 0.90 * mtp_global_accept_ewma + 0.10 * rate;
                if (mtp_controller && window >= 1U &&
                    window <= r.speculative.rounds_per_window.size()) {
                    ++r.speculative.rounds_per_window[window - 1];
                    if (mtp_controller->transitioned()) { ++r.speculative.window_transitions; }
                }
            }
            for (std::int32_t i = 0; i < drafts_n; ++i) {
                ++r.speculative.accepted_per_position[i];
            }
            const std::span<const TokenId> run_tokens(run, std::size_t(licensed_n));
            std::uint32_t taken = 0;
            if (!mask_failures[j].empty()) {
                fail(request, std::make_exception_ptr(RequestError(
                                  RequestErrorKind::Unavailable, "structured output: " + mask_failures[j])));
                failed[j] = 1;
            } else {
                try {
                    taken = accept(request, run_tokens, records, false,
                                   Draws{.logits = &logits, .column = std::size_t(starts[j])});
                } catch (...) {
                    fail(request, std::current_exception());
                    failed[j] = 1;
                }
            }
            // The tokens counted as sampled: those taken, or the first when none was. A rewind to
            // a banned word's hold feeds the tokens taken before it and counts only those.
            const bool rewound = r.words_rewind.has_value();
            kept[j] = rewound ? taken + 1 : std::max<std::uint32_t>(taken, 1);
            const std::uint32_t counted = rewound ? taken : kept[j];
            if (counted < std::uint32_t(licensed_n) && active(request) && rows[j].counts) {
                // The acceptance counted the whole run; the request keeps only its prefix.
                const std::size_t at = std::size_t(r.slot) * domain * sizeof(std::int32_t);
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(token_counts.p) + at,
                                           static_cast<const std::byte*>(counts_backup.p) + at,
                                           std::size_t(domain) * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToDevice, stream));
                if (counted > 0) {
                    const Tensor ids(static_cast<std::int32_t*>(spec_licensed.p) + j * w,
                                     DType::I32, {static_cast<std::int32_t>(counted)});
                    Tensor row_counts(static_cast<std::int32_t*>(token_counts.p) +
                                          std::size_t(r.slot) * domain,
                                      DType::I32, {static_cast<std::int32_t>(domain)});
                    ops::increment_token_counts(ids, row_counts, stream);
                }
            }
        }
        executor.commit(sequences, kept);
        NINFER_CUDA_STAGE("commit");
        for (std::size_t j = 0; j < b; ++j) {
            Request& r = *batch[j];
            if (failed[j]) { continue; }
            Slot& slot = slots[r.slot];
            // The verification fed the anchor and the drafts; the sequence keeps the first ones.
            slot.fed.insert(slot.fed.end(), tokens.begin() + starts[j],
                            tokens.begin() + starts[j] + std::ptrdiff_t(kept[j]));
            r.position += kept[j];
            if (r.stop_rewind) { rewind_to_hold(r); }
            try {
                // A request the round ended finishes on the session its slot keeps now.
                if (const auto reason = std::exchange(r.finish_after_commit, std::nullopt)) {
                    finish(batch[j], *reason);
                }
                if (r.words_rewind) {
                    complete_words_rewind(r);
                } else if (active(batch[j])) {
                    checkpoint_tool_call(r);
                }
                check_capacity(batch[j]);
            } catch (...) {
                fail(batch[j], std::current_exception());
                continue;
            }
            if (r.constrained) { next_mask(batch[j]); }
        }
    }

    std::vector<float> score(const std::vector<TokenId>& window, std::uint32_t window_target) {
        auto& executor = *instance.executor;
        if (window.size() < 2 || window_target == 0 || window_target >= window.size() ||
            window.size() > max_context) {
            throw std::invalid_argument("score: invalid token window");
        }
        // Score the supplied sequence without adding prefix tokens.
        const std::vector<TokenId>& tokens = window;
        const std::uint32_t first_target   = window_target;
        executor.reset(0);
        forget(slots[0]);
        hold_context(0, static_cast<std::uint32_t>(tokens.size()));
        std::vector<float> out = score_window(executor, tokens, first_target,
                                              static_cast<std::int32_t>(domain), score_targets,
                                              score_out);
        save_expert_profile();
        return out;
    }
};

template<class Instance>
SequenceCore<Instance>::Submission::Submission(SequenceCore<Instance>& owner, std::shared_ptr<Request> request,
                                   std::optional<std::uint32_t> budget) noexcept
    : owner_(&owner), request_(std::move(request)), effective_thinking_budget_(budget) {}

template<class Instance>
SequenceCore<Instance>::Submission::~Submission() {
    if (request_ != nullptr) { request_->cancelled.store(true, std::memory_order_release); }
}

template<class Instance>
SequenceCore<Instance>::Submission::Submission(Submission&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)),
      effective_thinking_budget_(other.effective_thinking_budget_) {}

template<class Instance>
SequenceCore<Instance>::Submission& SequenceCore<Instance>::Submission::operator=(Submission&& other) noexcept {
    if (this != &other) {
        if (request_ != nullptr) { request_->cancelled.store(true, std::memory_order_release); }
        owner_                     = std::exchange(other.owner_, nullptr);
        request_                   = std::move(other.request_);
        effective_thinking_budget_ = other.effective_thinking_budget_;
    }
    return *this;
}

template<class Instance>
GenerationResult SequenceCore<Instance>::Submission::wait(OutputSink* sink,
                                              const CancellationView& cancellation) {
    if (request_ == nullptr) { throw std::logic_error("submission is empty"); }
    const std::shared_ptr<Request> request = std::move(request_);
    const bool streaming = request->consumer_mode == OutputConsumerMode::Streaming;
    if (streaming != (sink != nullptr)) {
        request->cancelled.store(true, std::memory_order_release);
        throw std::invalid_argument(
            "GenerationHandle wait sink does not match its submitted consumer mode");
    }
    std::exception_ptr caller_error;
    for (;;) {
        std::optional<GenerationStart> start;
        std::optional<PromptProgress> progress;
        std::vector<std::variant<OutputDelta, GenerationTimingObservation>> events;
        bool done = false;
        {
            std::unique_lock lock(request->mutex);
            request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                return request->response_done || request->stream_start.has_value() ||
                       request->stream_progress.has_value() || !request->events.empty();
            });
            start    = std::exchange(request->stream_start, std::nullopt);
            progress = std::exchange(request->stream_progress, std::nullopt);
            events.swap(request->events);
            done = request->response_done;
        }
        if (caller_error == nullptr && sink != nullptr) {
            try {
                if (start) { sink->start(std::move(*start)); }
                if (progress) { sink->progress(std::move(*progress)); }
                for (auto& event : events) {
                    if (auto* timing = std::get_if<GenerationTimingObservation>(&event)) {
                        sink->timing(*timing);
                    } else {
                        sink->publish(std::move(std::get<OutputDelta>(event)));
                    }
                }
            } catch (...) {
                caller_error = std::current_exception();
                request->cancelled.store(true, std::memory_order_release);
            }
        }
        if (caller_error == nullptr) {
            try {
                if (cancellation.requested()) {
                    request->cancelled.store(true, std::memory_order_release);
                }
            } catch (...) {
                caller_error = std::current_exception();
                request->cancelled.store(true, std::memory_order_release);
            }
        }
        if (!done) { continue; }
        if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
        std::lock_guard lock(request->mutex);
        if (request->error != nullptr) { std::rethrow_exception(request->error); }
        return std::move(request->result);
    }
}

template<class Instance>
SequenceCore<Instance>::SequenceCore(Instance& instance, DeviceContext& device,
                       const EngineOptions& options)
    : impl_(std::make_unique<Impl>(instance, device, options)) {
    if (options.max_concurrency == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine core bounds are invalid");
    }
}

template<class Instance>
SequenceCore<Instance>::~SequenceCore() = default;

template<class Instance>
void SequenceCore<Instance>::stop() noexcept {
    {
        std::lock_guard lock(impl_->queue_mutex);
        impl_->stopping = true;
    }
    impl_->queue_cv.notify_all();
}

template<class Instance>
SessionSlotRecord SequenceCore<Instance>::save_slot(std::uint32_t slot, const std::string& expected_digest) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return save_slot_record(*impl_, slot, expected_digest);
    });
}

template<class Instance>
std::pair<std::uint32_t, std::string> SequenceCore<Instance>::restore_slot(std::uint32_t slot,
                                                         std::span<const std::uint8_t> record) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return restore_slot_record(*impl_, slot, record);
    });
}

template<class Instance>
std::uint32_t SequenceCore<Instance>::erase_slot(std::uint32_t slot, const std::string& expected_digest) {
    return impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv, [&] {
        return erase_slot_session(*impl_, slot, expected_digest);
    });
}

template<class Instance>
void SequenceCore<Instance>::clear_context_cache() {
    impl_->session.tasks.run(impl_->queue_mutex, impl_->queue_cv,
                             [&] { runtime::clear_context_cache(*impl_); });
}

template<class Instance>
std::vector<SlotState> SequenceCore<Instance>::slot_states() const {
    std::lock_guard lock(impl_->stats_mutex);
    std::vector<SlotState> states = impl_->session.published;
    states.resize(impl_->slots.size());
    return states;
}

template<class Instance>
std::shared_ptr<typename SequenceCore<Instance>::Request>
SequenceCore<Instance>::make_request(GroupMember& member, std::optional<std::uint32_t>& budget_out) {
    models::qwen3_5::PreparedPrompt& prompt         = member.prompt;
    const PromptSummary& prompt_summary             = member.prompt_summary;
    const double prepare_seconds                    = member.prepare_seconds;
    ResolvedRequestOptions& options                 = member.options;
    const OutputConsumerMode consumer_mode          = member.consumer_mode;
    const GenerationObservationOptions& observation = member.observation;
    Clock::time_point& pending_deadline             = member.pending_deadline;
    const auto submitted                            = Clock::now();
    for (const TokenId id : options.execution.readout_tokens) {
        if (id < 0 || static_cast<std::uint32_t>(id) >= impl_->domain) {
            throw std::invalid_argument("readout token is outside the public token domain");
        }
    }
    if (const auto& branches = options.execution.branches) {
        if (branches->empty() || options.execution.grammar ||
            prompt.token_ids().size() + 1 > impl_->max_context) {
            throw std::invalid_argument("a branched read needs branches and a text prompt");
        }
        for (const runtime::ReadBranch& branch : *branches) {
            if (branch.tokens.empty() ||
                prompt.token_ids().size() + branch.tokens.size() > impl_->max_context) {
                throw std::invalid_argument("a branch needs tokens within the context");
            }
            for (const TokenId id : branch.readout_tokens) {
                if (id < 0 || static_cast<std::uint32_t>(id) >= impl_->domain) {
                    throw std::invalid_argument("readout token is outside the public token domain");
                }
            }
        }
    }
    if (options.execution.structured_output.kind != StructuredOutputKind::None &&
        !impl_->structured_output) {
        throw std::invalid_argument(
            "structured output requires an Engine started with structured_output");
    }
    if (!options.execution.bad_words.empty() && !impl_->structured_output) {
        throw std::invalid_argument("bad_words require an Engine started with structured_output");
    }
    if (!options.execution.banned_scripts.empty() && !impl_->structured_output) {
        throw std::invalid_argument(
            "banned_scripts require an Engine started with structured_output");
    }
    if (pending_deadline == Clock::time_point{}) {
        pending_deadline = submitted + impl_->pending_timeout;
    }
    auto request = std::make_shared<Request>();
    request->prompt_tokens =
        std::vector<TokenId>(prompt.token_ids().begin(), prompt.token_ids().end());
    request->pfx_cp = compute_prefix_checkpoints(request->prompt_tokens);
    {
        const auto& data     = models::qwen3_5::PreparedPromptAccess::view(prompt);
        const auto& identity = data.identity;
        if constexpr (!requires { impl_->instance.executor->set_media(0, data); }) {
            if (data.has_media()) { throw std::invalid_argument("This model reads text prompts only"); }
        }
        const auto prompt_n  = static_cast<std::uint32_t>(request->prompt_tokens.size());
        // A token-only match cannot tell the pixels behind two image grids apart: a prefix with
        // images matches where the same images (MediaMark::key) fill the same spans.
        for (const auto& item : data.vision_items) {
            for (const auto& span : item.token_spans) {
                request->media.push_back(MediaMark{.begin = std::uint32_t(span.begin),
                                                   .count = std::uint32_t(span.count),
                                                   .key   = image_key(item)});
            }
        }
        std::sort(request->media.begin(), request->media.end(),
                  [](const MediaMark& a, const MediaMark& b) { return a.begin < b.begin; });
        request->scores_prompt = options.execution.prompt_logprobs;
        if (request->scores_prompt && (data.has_media() || options.execution.branches)) {
            throw std::invalid_argument("prompt_logprobs scores text prompts without branches");
        }
        // A scored prompt computes every position and leaves nothing in the context cache.
        request->reusable   = options.execution.allow_prefix_reuse && identity.reusable &&
                              !request->scores_prompt;
        request->disposable = data.tap_hints.disposable;
        request->anchor_at  = prompt_n;
        if (identity.rewrite_checkpoint &&
            identity.rewrite_checkpoint->kind ==
                models::qwen3_5::RewriteCheckpointKind::TurnClosure &&
            identity.rewrite_checkpoint->frontier > 0 &&
            identity.rewrite_checkpoint->frontier < prompt_n) {
            request->anchor_at = identity.rewrite_checkpoint->frontier;
        }
        // Where the template closes the prompt's last message: the turn closure, or the end.
        const std::uint32_t closed_at = request->anchor_at;
        // The protocol's default boundary (DefaultAutomatic: OpenAI and Anthropic put it where the
        // prompt's last message ends) is where a repeat of the prompt resumes, and the next turn
        // when the template rewrites what follows it. The sequence's anchor moves there: a device
        // snapshot, copied to the host as an image only when another request takes the sequence.
        if (!options.execution.branches) {
            for (const auto& opportunity : data.context_cache.opportunities) {
                const bool only_default =
                    has_shared_candidate_evidence(opportunity.evidence,
                                                  SharedCandidateEvidence::DefaultAutomatic) &&
                    !has_shared_candidate_evidence(
                        opportunity.evidence, SharedCandidateEvidence::ExplicitBoundary |
                                                  SharedCandidateEvidence::RequestedAutomatic |
                                                  SharedCandidateEvidence::EngineStructural);
                if (opportunity.kind == PromptCacheMarkerKind::SharedStablePrefix && only_default &&
                    opportunity.frontier > 0 && opportunity.frontier < request->anchor_at) {
                    request->anchor_at = opportunity.frontier;
                }
            }
        }
        // Shared prefixes worth an image of their own: a declared or structural boundary. The
        // default one at the prompt's end moved the anchor above instead; an image there copied
        // the whole state to the host on every turn.
        for (const auto& opportunity : data.context_cache.opportunities) {
            const auto evidence   = opportunity.evidence;
            const bool structural = has_shared_candidate_evidence(
                evidence, SharedCandidateEvidence::ExplicitBoundary |
                              SharedCandidateEvidence::RequestedAutomatic |
                              SharedCandidateEvidence::EngineStructural);
            const std::uint32_t frontier = opportunity.frontier;
            if (opportunity.kind == PromptCacheMarkerKind::SharedStablePrefix && structural &&
                frontier > 0 && frontier < request->anchor_at && impl_->image_pays(frontier)) {
                request->shared_at.push_back(frontier);
            }
        }
        std::sort(request->shared_at.begin(), request->shared_at.end());
        request->shared_at.erase(std::unique(request->shared_at.begin(), request->shared_at.end()),
                                 request->shared_at.end());
        // The checkpoint lies in the last message as the template closes it: with the anchor
        // moved inside that closure, the message before it would count as the last one (in a
        // long system message, a checkpoint and a prompt step more). The moved anchor is a kept
        // state like the shared ones.
        request->closed_at          = closed_at;
        request->message_checkpoint = MessageCheckpoint::at(
            data.tap_hints.hints, closed_at, Impl::kept_states(*request), {});
        impl_->place_checkpoint(*request, 0);
    }
    request->prompt_summary  = prompt_summary;
    request->prepare_seconds = prepare_seconds;
    request->consumer_mode   = consumer_mode;
    request->observation     = observation;
    request->deadline        = pending_deadline;
    request->submitted       = submitted;
    apply_effective_thinking_budget(
        options.execution.thinking,
        effective_output_capacity(options.execution.requested_output_tokens, impl_->max_context,
                                  prompt_summary.prompt_tokens),
        impl_->instance.frontend.thinking_control_token_count());
    request->output = impl_->instance.frontend.make_output_session(
        prompt, options.stop, options.output, options.execution.thinking,
        options.execution.structured_output, options.execution.bad_words,
        options.execution.banned_scripts);
    // Strict tool arguments bring a grammar without a structured final format.
    if (request->output.grammar_state() && !impl_->structured_output) {
        throw std::invalid_argument(
            "strict tool arguments require an Engine started with structured_output");
    }
    const std::optional<std::uint32_t> budget = request->output.thinking_stats().effective_budget;
    request->prompt                           = std::move(prompt);
    request->options                          = std::move(options);
    request->branches                         = request->options.execution.branches;
    budget_out                                = budget;
    return request;
}

template<class Instance>
SequenceCore<Instance>::Submission SequenceCore<Instance>::submit(models::qwen3_5::PreparedPrompt prompt,
                                          PromptSummary prompt_summary, double prepare_seconds,
                                          ResolvedRequestOptions options,
                                          OutputConsumerMode consumer_mode,
                                          GenerationObservationOptions observation,
                                          Clock::time_point pending_deadline) {
    std::vector<GroupMember> one;
    one.push_back(GroupMember{.prompt           = std::move(prompt),
                              .prompt_summary   = prompt_summary,
                              .prepare_seconds  = prepare_seconds,
                              .options          = std::move(options),
                              .consumer_mode    = consumer_mode,
                              .observation      = observation,
                              .pending_deadline = pending_deadline});
    return std::move(submit_group(std::move(one)).front());
}

template<class Instance>
std::vector<typename SequenceCore<Instance>::Submission> SequenceCore<Instance>::submit_group(std::vector<GroupMember> group) {
    std::vector<std::shared_ptr<Request>> requests;
    std::vector<std::optional<std::uint32_t>> budgets(group.size());
    requests.reserve(group.size());
    for (std::size_t k = 0; k < group.size(); ++k) {
        requests.push_back(make_request(group[k], budgets[k]));
    }
    if (requests.empty()) { return {}; }
    {
        std::lock_guard lock(impl_->queue_mutex);
        if (impl_->stopping || impl_->failed) {
            throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
        }
        if (impl_->outstanding + requests.size() > impl_->max_outstanding) {
            throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
        }
        impl_->outstanding += requests.size();
        for (const auto& request : requests) {
            request->id = impl_->next_id++;
            if (impl_->step_trace_writer.enabled() || impl_->trace_writer.enabled()) {
                request->pfx_hashes = runtime::format_prefix_hashes(request->prompt_tokens);
            }
            if (impl_->step_trace_writer.enabled()) {
                char buf[512];
                const int n = std::snprintf(
                    buf, sizeof(buf),
                    "{\"ev\":\"arrive\",\"t_ns\":%lld,\"id\":%llu,\"prompt\":%zu,\"q_len\":%zu,\"pfx\":%s}\n",
                    static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(request->submitted - impl_->engine_start_ts).count()),
                    static_cast<unsigned long long>(request->id),
                    request->prompt_tokens.size(), impl_->pending.size() + 1U,
                    request->pfx_hashes.empty() ? "[]" : request->pfx_hashes.c_str());
                if (n > 0 && static_cast<std::size_t>(n) < sizeof(buf)) {
                    impl_->step_trace_writer.write(buf, static_cast<std::size_t>(n));
                }
            }
            impl_->pending.push_back(request);
        }
    }
    impl_->queue_cv.notify_one();
    impl_->publish_queue();
    std::vector<Submission> submissions;
    submissions.reserve(requests.size());
    for (std::size_t k = 0; k < requests.size(); ++k) {
        submissions.push_back(Submission(*this, std::move(requests[k]), budgets[k]));
    }
    return submissions;
}

template<class Instance>
std::vector<float> SequenceCore<Instance>::score(models::qwen3_5::PreparedPrompt prompt,
                                     std::uint32_t first_target) {
    if (models::qwen3_5::PreparedPromptAccess::view(prompt).has_media()) {
        throw std::invalid_argument("This model scores text prompts only");
    }
    const std::vector<TokenId> tokens(prompt.token_ids().begin(), prompt.token_ids().end());
    {
        std::lock_guard lock(impl_->queue_mutex);
        if (impl_->stopping || impl_->failed) {
            throw RequestError(RequestErrorKind::Unavailable, "inference engine is unavailable");
        }
        if (impl_->outstanding != 0) {
            throw std::logic_error("score requires an idle Engine");
        }
        ++impl_->outstanding;
    }
    struct Release {
        Impl& impl;
        ~Release() {
            std::lock_guard lock(impl.queue_mutex);
            --impl.outstanding;
        }
    } release{*impl_};

    const DeviceWaitWatch watched(impl_->device, "scoring caller");
    impl_->device.bind_to_current_thread();
    return impl_->score(tokens, first_target);
}

template<class Instance>
MemorySummary SequenceCore<Instance>::memory_summary() const {
    const auto& stats = impl_->instance.model->storage_stats();
    const auto memory = impl_->instance.executor->memory();
    const auto arena  = [](std::uint64_t bytes) { return ArenaMemorySummary{bytes, bytes, bytes}; };
    MemorySummary out;
    out.device      = impl_->device.rank(0).device;
    out.max_context = impl_->max_context;
    out.kv_capacity = device_kv_capacity(*impl_);
    if (memory.kv_pages != 0) {
        out.kv_capacity = std::min(out.kv_capacity, memory.kv_page_positions);
        out.kv_capacity_page_groups     = memory.kv_pages;
        out.kv_capacity_max_page_groups = memory.kv_pages;
    }
    out.kv_cache = impl_->kv_cache;
    if constexpr (false) {
        // Both unquantized options select binary16 on these families.
        if (out.kv_cache == KvCacheStorage::BFloat16) { out.kv_cache = KvCacheStorage::Float16; }
    }
    out.host_kv_capacity_bytes = impl_->store.host_budget();
    out.host_cache_refused_bytes = impl_->host_refused;
    {
        std::lock_guard lock(impl_->stats_mutex);
        out.host_kv_occupied_bytes = impl_->stats.host_kv_occupied_bytes;
    }
    // A DSpine drafter's weights load beside the model's on its first device.
    const std::uint64_t drafter_weights = impl_->instance.draft_bytes();
    const auto device_memory = [&](std::size_t rank, const auto& local) {
        const auto weights = stats.device_bytes(rank) + (rank == 0 ? drafter_weights : 0);
        return DeviceMemorySummary{
            .device = impl_->device.rank(rank).device,
            .weights = arena(weights),
            .sequence = {local.kv_bytes, local.kv_backed_bytes, local.kv_backed_bytes},
            .workspace = arena(local.workspace_bytes + local.experts.bank_bytes +
                               local.experts.metadata_bytes + local.drafter_bytes),
            .expert_cache_bytes = local.experts.cache_bytes};
    };
    if (impl_->device.size() > 1) {
        for (std::size_t r = 0; r < impl_->device.size(); ++r) {
            out.devices.push_back(device_memory(r, impl_->instance.executor->rank_memory(r)));
        }
    }
    const auto primary = out.devices.empty() ? device_memory(0, memory) : out.devices.front();
    out.weights   = primary.weights;
    out.sequence  = primary.sequence;
    out.workspace = primary.workspace;
    out.kv_payload_bytes              = memory.kv_bytes;
    out.expert_cache_bytes = memory.experts.cache_bytes;
    out.runtime_reservation_bytes = memory.kv_bytes + memory.workspace_bytes +
        memory.experts.cache_bytes + memory.experts.bank_bytes + memory.experts.metadata_bytes +
        memory.drafter_bytes;
    out.available_after_weights_bytes = impl_->instance.free_after_weights;
    out.available_after_startup_bytes = impl_->instance.free_after_startup;
    if constexpr (requires { memory.vision_encode_bytes; }) {
        if (memory.vision_encode_bytes) {
            VisionWorkspaceMemorySummary vision{
                .aggregate_prompt_tokens = impl_->max_context,
                .max_item_tokens         = impl_->instance.executor->options().image_cells,
                .encode_peak_bytes       = memory.vision_encode_bytes,
                .residency               = memory.vision_window_bytes ? VisionResidency::Overlay
                                                                      : VisionResidency::Resident};
            vision.window_capacity_bytes = memory.vision_window_bytes;
            vision.pinned_weight_bytes   = memory.vision_pinned_bytes;
            out.vision_workspace         = vision;
        }
    }
    return out;
}

template<class Instance>
RuntimeStats SequenceCore<Instance>::runtime_stats() const {
    std::lock_guard lock(impl_->stats_mutex);
    auto stats = impl_->stats;
    const auto experts = impl_->instance.executor->expert_stats();
    stats.experts.routes = experts.pairs;
    stats.experts.hits = experts.pair_hits;
    stats.experts.cpu_routes = experts.cpu_pairs;
    stats.experts.admitted = experts.admissions + experts.lent_admissions;
    const auto memory = impl_->instance.executor->memory().experts;
    stats.experts.slots = memory.cache_slots + memory.lent_slots;
    stats.experts.transferred_bytes = experts.copied_bytes;
    return stats;
}

template<class Instance>
bool SequenceCore<Instance>::is_available() const {
    std::lock_guard lock(impl_->queue_mutex);
    return !impl_->stopping && !impl_->failed;
}

template<class Instance>
bool SequenceCore<Instance>::has_failed() const {
    std::lock_guard lock(impl_->queue_mutex);
    return impl_->failed;
}

template class SequenceCore<Mistral5Instance>;

} // namespace ninfer::runtime
