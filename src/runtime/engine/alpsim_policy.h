#pragma once
// ninfer::runtime::policy — pure deterministic C++20 header-only pacing/scheduling
// policy adapted from tools/alpsim/include/alpsim/policy.h (zero CUDA dependencies).
// Default config is Preset #2 Balanced (verified Pareto winner across L0/L1/L2 in
// alpsim); legacy_config() reproduces 9b72069d0 baseline behavior for paired ABBA.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::runtime::policy {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

inline constexpr u32 kAlignment               = 128U;
inline constexpr u32 kFastLaneMaxPromptTokens = 2048U;
inline constexpr u32 kMaxFastLaneSkips        = 2U;
inline constexpr u32 kShortWarmMax            = 2048U;
inline constexpr u32 kWarmSuffixMax           = 15360U;
inline constexpr u32 kDraftRowPool            = 16U;
inline constexpr double kDefaultDecodeDutyCapMs = 1500.0;
inline constexpr double kDefaultNsPerTok        = 330000.0;

inline constexpr std::array<double, 16> kDefaultLookupMarginal{
    0.9512, 0.7574, 0.6173, 0.5128, 0.4327, 0.3701, 0.3201, 0.2796,
    0.2463, 0.2187, 0.1954, 0.1757, 0.1588, 0.1443, 0.1316, 0.0};

enum class PacingMode : std::uint8_t { BaselineLinear, AffineRes2, EvictionAdaptive };
enum class AdmissionMode : std::uint8_t { Fifo, PrefillFirstFillB4, ThreeLaneLpm };
enum class DraftBudgetMode : std::uint8_t { StaticEqual, DynamicBorrow };

struct PolicyConfig {
    u32 prefill_chunk             = 4096U;
    u32 min_paced_chunk           = 768U;
    u32 max_paced_chunk           = 2048U;
    u32 res2_min_chunk            = 1536U;
    u32 max_lookup_rows           = 16U;
    u32 interleave_layer_slice    = 8U;
    u32 decode_rounds_per_prefill = 16U;

    double prefill_stall_budget_ms = 700.0;
    double decode_duty_share       = 0.35;
    double decode_duty_cap_ms      = 1500.0;
    double idle_kv_spill_s         = 8.0;
    double starvation_age_s        = 10.0;
    double ttft_guard_s            = 0.0;
    double min_decode_duty_share   = 0.28;
    double interleave_vram_slots   = 0.0;
    double interleave_miss_factor  = 0.0;
    double interleave_sync_ms      = 0.5;

    PacingMode pacing_mode           = PacingMode::EvictionAdaptive;
    AdmissionMode admission_mode     = AdmissionMode::ThreeLaneLpm;
    DraftBudgetMode draft_budget_mode = DraftBudgetMode::DynamicBorrow;

    // Per-extra-draft marginal expected accepted tokens E[acc(d+1)] - E[acc(d)]
    // for lookup-matching slots, d = 0..15 (all zero = disabled/legacy).
    std::array<double, 16> lookup_marginal = kDefaultLookupMarginal;

    bool interleave_layers       = false;
    bool batched_shared_prefill  = false;
    bool fix_bank_lending_thrash = false;
    bool marginal_gated_borrow   = true;
};

[[nodiscard]] inline PolicyConfig balanced_config() noexcept {
    return PolicyConfig{};
}

[[nodiscard]] inline PolicyConfig legacy_config() noexcept {
    PolicyConfig cfg;
    cfg.min_paced_chunk         = 1024U;
    cfg.max_paced_chunk         = 2048U;
    cfg.prefill_stall_budget_ms = 650.0;
    cfg.decode_duty_share       = 0.35;
    cfg.idle_kv_spill_s         = 5.0;
    cfg.starvation_age_s        = 10.0;
    cfg.ttft_guard_s            = 0.0;
    cfg.min_decode_duty_share   = 0.28;
    cfg.pacing_mode             = PacingMode::BaselineLinear;
    cfg.admission_mode          = AdmissionMode::Fifo;
    cfg.draft_budget_mode       = DraftBudgetMode::StaticEqual;
    cfg.lookup_marginal         = {};
    cfg.marginal_gated_borrow   = false;
    return cfg;
}

namespace detail {
[[nodiscard]] inline double finite_or(double v, double fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}
} // namespace detail

struct PrefillPacer {
    double ns_per_tok      = kDefaultNsPerTok;
    bool warm              = false;
    double decode_round_ns = 20000000.0;
    double decode_burst_ns = 0.0;
    u32 decode_run         = 0;
};

// Exact EWMA: only steps >=128 tokens train; sample clamped to [50 us, 10 ms]/tok;
// first sample initializes.
inline bool update_pacer_ewma(PrefillPacer& pacer, u32 tokens, double elapsed_ns) noexcept {
    if (tokens < 128U || !std::isfinite(elapsed_ns) || elapsed_ns <= 0.0) { return false; }
    const double sample =
        std::clamp(elapsed_ns / static_cast<double>(tokens), 50000.0, 10000000.0);
    if (!std::isfinite(sample)) { return false; }
    pacer.ns_per_tok = (pacer.warm && std::isfinite(pacer.ns_per_tok) && pacer.ns_per_tok > 0.0)
                           ? 0.75 * pacer.ns_per_tok + 0.25 * sample
                           : sample;
    pacer.warm       = true;
    return true;
}

inline bool update_pacer_ewma(double& ns_per_tok, bool& warm, u32 tokens,
                              double elapsed_ns) noexcept {
    PrefillPacer pacer{ns_per_tok, warm};
    const bool ok = update_pacer_ewma(pacer, tokens, elapsed_ns);
    if (ok) {
        ns_per_tok = pacer.ns_per_tok;
        warm       = pacer.warm;
    }
    return ok;
}

inline void observe_decode_round(PrefillPacer& pacer, double round_ns,
                                 bool increment_run = true) noexcept {
    if (!std::isfinite(round_ns) || round_ns <= 0.0) { return; }
    if (increment_run && pacer.decode_run < std::numeric_limits<u32>::max()) {
        ++pacer.decode_run;
    }
    if (pacer.decode_run >= 2U) {
        pacer.decode_round_ns = 0.75 * pacer.decode_round_ns +
                                0.25 * std::clamp(round_ns, 1000000.0, 500000000.0);
        pacer.decode_burst_ns += round_ns;
    } else {
        pacer.decode_burst_ns += pacer.decode_round_ns;
    }
}

[[nodiscard]] inline u32 decode_rounds_before(u32 rounds_per_chunk, u32 prefill_chunk,
                                              u32 planned_tokens) noexcept {
    const u64 chunk  = std::max<u64>(1ULL, prefill_chunk);
    const u64 rounds = rounds_per_chunk;
    const u64 tokens = planned_tokens;
    if (rounds != 0ULL && tokens > (std::numeric_limits<u64>::max() - (chunk - 1ULL)) / rounds) {
        return std::numeric_limits<u32>::max();
    }
    return static_cast<u32>(std::max<u64>(1ULL, (rounds * tokens + chunk - 1ULL) / chunk));
}

// Bounded queue-age / decode-floor share >= cfg.min_decode_duty_share.
[[nodiscard]] inline double effective_decode_duty_share(const PolicyConfig& cfg,
                                                        double oldest_wait_s, u32 dec_active,
                                                        double f_evict) noexcept {
    const double min_share =
        std::clamp(detail::finite_or(cfg.min_decode_duty_share, 0.28), 0.0, 0.90);
    double share = std::clamp(detail::finite_or(cfg.decode_duty_share, 0.35), min_share, 0.90);
    const double fe = std::clamp(detail::finite_or(f_evict, 0.0), 0.0, 1.0);
    if (cfg.pacing_mode == PacingMode::EvictionAdaptive) {
        share = std::clamp(share + 0.04 * fe -
                               0.01 * static_cast<double>(std::min<u32>(dec_active, 8U)),
                           min_share, 0.90);
    }
    const double guard = detail::finite_or(cfg.ttft_guard_s, 0.0);
    const double wait  = detail::finite_or(oldest_wait_s, 0.0);
    if (guard > 0.0 && wait > guard) {
        const double excess = std::clamp((wait - guard) / std::max(guard, 1e-3), 0.0, 1.0);
        share               = std::max(min_share, share - 0.15 * excess);
    }
    if (!std::isfinite(share)) { share = min_share; }
    return std::clamp(share, min_share, 0.90);
}

struct PacingInputs {
    bool res2                = false;
    double f_evict           = 0.0;
    double pf_res2_fixed_ms  = 143.0;
    double pf_res2_per_tok_ms = 0.185;
    double pf_res2_per_kkv_ms = 0.0;
    double max_stall_ms      = 0.0; // >0 overrides cfg.prefill_stall_budget_ms
    u32 dec_active           = 0;
    u64 kv_tok               = 0;
    u64 r0_c                 = 0;
    u64 r0_t                 = 0;

    // Full V3 calibrated R4 res=2 prefill model:
    // c0 + c_n*n + c_npos*n*(pos/1e6) + c_fev*f_evict + c_cc*cc_em(n, f_evict)
    double pf_r2_c0    = 55.880;
    double pf_r2_cn    = 0.2537;
    double pf_r2_cnpos = 0.1961;
    double pf_r2_cfev  = 451.259;
    double pf_r2_ccc   = 0.0579;
    double cc_scale    = 0.5098;
    double cc_rate     = 0.002429;
    double cc_pow      = 1.4569;
    u64 pos            = 0; // current prefill position in tokens
    bool use_full_r4_model = false;
};

namespace detail {

// Coupon-collector expert-miss basis.
[[nodiscard]] inline double r4_cc_em(double n, double f_evict, u64 r0_t, double scale, double rate,
                                     double power) noexcept {
    if (!(n > 0.0) || !(f_evict > 0.0) || r0_t == 0ULL) { return 0.0; }
    const double sc = finite_or(scale, 0.0);
    const double rt = finite_or(rate, 0.0);
    const double pw = finite_or(power, 0.0);
    if (!(sc > 0.0) || !(rt > 0.0) || !(pw > 0.0)) { return 0.0; }
    const double x = std::pow(std::max(0.0, rt * n), pw);
    const double y = sc * (f_evict * static_cast<double>(r0_t)) * (1.0 - std::exp(-x));
    return std::isfinite(y) ? y : 0.0;
}

// Calibrated R4 res=2 prefill chunk cost (ms).
[[nodiscard]] inline double r4_prefill_cost_ms(const PacingInputs& in, u32 n_tokens) noexcept {
    const double n     = static_cast<double>(n_tokens);
    const double fe    = std::clamp(finite_or(in.f_evict, 0.0), 0.0, 1.0);
    const double c0    = finite_or(in.pf_r2_c0, 0.0);
    const double cn    = finite_or(in.pf_r2_cn, 0.0);
    const double cnpos = finite_or(in.pf_r2_cnpos, 0.0);
    const double cfev  = finite_or(in.pf_r2_cfev, 0.0);
    const double ccc   = finite_or(in.pf_r2_ccc, 0.0);
    const double pos_m = static_cast<double>(in.pos) / 1e6;
    const double cc    = r4_cc_em(n, fe, in.r0_t, in.cc_scale, in.cc_rate, in.cc_pow);
    const double y     = c0 + cn * n + cnpos * n * pos_m + cfev * fe + ccc * cc;
    return std::isfinite(y) ? y : std::numeric_limits<double>::infinity();
}

} // namespace detail

[[nodiscard]] inline u32 paced_prefill_tokens(const PolicyConfig& cfg, u32 planned, bool decoding,
                                              double prefill_ns_per_tok,
                                              const PacingInputs& in = {}) noexcept {
    if (planned == 0U) { return 0U; }
    if (cfg.prefill_chunk == 0U) { return planned; }
    const double cfg_budget = detail::finite_or(cfg.prefill_stall_budget_ms, 0.0);
    const double budget_ms  = (std::isfinite(in.max_stall_ms) && in.max_stall_ms > 0.0)
                                  ? in.max_stall_ms
                                  : cfg_budget;
    if (!decoding || budget_ms <= 0.0) { return planned; }
    const u32 max_cap = std::min(cfg.max_paced_chunk, cfg.prefill_chunk);
    if (max_cap == 0U) { return planned; }
    const u32 min_cap = std::max<u32>(1U, std::min(cfg.min_paced_chunk, max_cap));
    if (cfg.pacing_mode == PacingMode::BaselineLinear) {
        const double ns = (std::isfinite(prefill_ns_per_tok) && prefill_ns_per_tok > 0.0)
                              ? prefill_ns_per_tok
                              : kDefaultNsPerTok;
        double raw = std::floor(budget_ms * 1e6 / ns);
        if (!std::isfinite(raw)) { raw = static_cast<double>(max_cap); }
        raw = std::clamp(raw, static_cast<double>(min_cap), static_cast<double>(max_cap));
        const u32 cap = std::max(min_cap, (static_cast<u32>(raw) / kAlignment) * kAlignment);
        return std::min(planned, cap);
    }
    const double fe    = std::clamp(detail::finite_or(in.f_evict, 0.0), 0.0, 1.0);
    const bool evicted = in.res2 || (in.r0_t > 0ULL && in.r0_c < in.r0_t);
    u32 cap            = min_cap;
    if (in.use_full_r4_model) {
        const u32 aligned_max = (max_cap / kAlignment) * kAlignment;
        const u64 aligned_min64 =
            ((static_cast<u64>(min_cap) + kAlignment - 1ULL) / kAlignment) * kAlignment;
        if (aligned_max >= kAlignment && aligned_min64 <= static_cast<u64>(aligned_max)) {
            const u32 aligned_min = static_cast<u32>(aligned_min64);
            u32 chosen            = aligned_min;
            for (u32 cand = aligned_max;; cand -= kAlignment) {
                if (detail::r4_prefill_cost_ms(in, cand) <= budget_ms) {
                    chosen = cand;
                    break;
                }
                if (cand <= aligned_min) { break; }
            }
            cap = chosen;
        } else {
            cap = (detail::r4_prefill_cost_ms(in, max_cap) <= budget_ms) ? max_cap : min_cap;
        }
    } else {
        const double base_fixed = (std::isfinite(in.pf_res2_fixed_ms) && in.pf_res2_fixed_ms > 0.0)
                                      ? in.pf_res2_fixed_ms
                                      : 0.0;
        const double fixed_ms   = evicted ? base_fixed * fe : 0.0;
        double per_tok = (std::isfinite(in.pf_res2_per_tok_ms) && in.pf_res2_per_tok_ms > 0.0)
                             ? in.pf_res2_per_tok_ms
                             : ((std::isfinite(prefill_ns_per_tok) && prefill_ns_per_tok > 0.0)
                                    ? prefill_ns_per_tok * 1e-6
                                    : 0.185);
        const double per_kkv =
            (std::isfinite(in.pf_res2_per_kkv_ms) && in.pf_res2_per_kkv_ms > 0.0)
                ? in.pf_res2_per_kkv_ms
                : 0.0;
        double slope = per_tok + per_kkv * (static_cast<double>(in.kv_tok) / 1000.0);
        if (!std::isfinite(slope) || !(slope > 0.0)) { slope = 0.185; }
        if (cfg.pacing_mode == PacingMode::EvictionAdaptive) {
            const double da = static_cast<double>(std::min<u32>(in.dec_active, 8U));
            slope *= 1.0 + 0.05 * std::max(0.0, da - 1.0) + 0.15 * fe;
            if (!std::isfinite(slope) || !(slope > 0.0)) { slope = 0.185; }
        }
        const double avail = budget_ms - fixed_ms;
        double raw         = (avail > 0.0) ? std::floor(avail / slope) : 0.0;
        if (!std::isfinite(raw)) { raw = static_cast<double>(max_cap); }
        raw = std::clamp(raw, static_cast<double>(min_cap), static_cast<double>(max_cap));
        cap = std::max(min_cap, (static_cast<u32>(raw) / kAlignment) * kAlignment);
    }
    if (cfg.pacing_mode == PacingMode::AffineRes2 && evicted && cfg.res2_min_chunk > 0U &&
        planned >= cfg.res2_min_chunk) {
        const u32 floor_cap = std::min(cfg.res2_min_chunk, cfg.prefill_chunk);
        cap                 = std::max(cap, floor_cap);
    }
    return std::min(planned, cap);
}

[[nodiscard]] inline bool prefill_duty_ready(const PolicyConfig& cfg, bool decoding, u32 decode_run,
                                             u32 next_toks, double prefill_ns_per_tok,
                                             double decode_burst_ns,
                                             u32 decode_rounds_per_prefill = 1U,
                                             u32 prefill_chunk = 4096U, double oldest_wait_s = 0.0,
                                             u32 dec_active = 0U, double f_evict = 0.0) noexcept {
    if (!decoding) { return true; }
    if (detail::finite_or(cfg.prefill_stall_budget_ms, 0.0) <= 0.0) {
        return decode_run >=
               decode_rounds_before(decode_rounds_per_prefill, prefill_chunk, next_toks);
    }
    if (decode_run == 0U) { return false; }
    const double ns = (std::isfinite(prefill_ns_per_tok) && prefill_ns_per_tok > 0.0)
                          ? prefill_ns_per_tok
                          : kDefaultNsPerTok;
    const double share = effective_decode_duty_share(cfg, oldest_wait_s, dec_active, f_evict);
    const double denom = 1.0 - share;
    const double ratio = denom > 1e-9 ? share / denom : 1e9;
    const double pred_ns = static_cast<double>(next_toks) * ns;
    const double cap_ms = (std::isfinite(cfg.decode_duty_cap_ms) && cfg.decode_duty_cap_ms >= 0.0)
                              ? cfg.decode_duty_cap_ms
                              : kDefaultDecodeDutyCapMs;
    double target = std::min(pred_ns * ratio, cap_ms * 1e6);
    if (!std::isfinite(target)) {
        target = std::isfinite(cap_ms * 1e6) ? cap_ms * 1e6 : 0.0;
    }
    const double burst = std::isfinite(decode_burst_ns)
                             ? std::max(0.0, decode_burst_ns)
                             : (decode_burst_ns > 0.0 ? std::numeric_limits<double>::max() : 0.0);
    return burst >= target;
}

struct PrefillCandidate {
    u64 id                   = 0;
    u64 lpm_key              = 0;
    u32 prompt_tokens        = 0;
    u32 prefilled            = 0;
    u32 shared_prefix_tokens = 0;
    double progress_age_s    = 0.0; // seconds since last progress
};

[[nodiscard]] inline u32 remaining_tokens(const PrefillCandidate& c) noexcept {
    return c.prompt_tokens > c.prefilled ? c.prompt_tokens - c.prefilled : 0U;
}

[[nodiscard]] inline bool prefills_before_baseline(const PolicyConfig& cfg,
                                                   const PrefillCandidate& a,
                                                   const PrefillCandidate& b) noexcept {
    const u32 ra      = remaining_tokens(a);
    const u32 rb      = remaining_tokens(b);
    const bool a_tiny = ra <= kFastLaneMaxPromptTokens;
    const bool b_tiny = rb <= kFastLaneMaxPromptTokens;
    if (a_tiny != b_tiny) { return a_tiny; }
    const double thresh =
        (std::isfinite(cfg.starvation_age_s) && cfg.starvation_age_s > 0.0)
            ? cfg.starvation_age_s
            : 10.0;
    const double aa    = std::max(0.0, detail::finite_or(a.progress_age_s, 0.0));
    const double ab    = std::max(0.0, detail::finite_or(b.progress_age_s, 0.0));
    const bool a_aging = !a_tiny && aa >= thresh;
    const bool b_aging = !b_tiny && ab >= thresh;
    if (a_aging || b_aging) {
        if (a_aging != b_aging) { return a_aging; }
        if (aa != ab) { return aa > ab; }
    }
    if (ra != rb) { return ra < rb; }
    return a.id < b.id;
}

[[nodiscard]] inline std::optional<std::size_t> select_next_prefill(
    const PolicyConfig& cfg, std::span<const PrefillCandidate> candidates) noexcept {
    if (candidates.empty()) { return std::nullopt; }
    if (cfg.admission_mode != AdmissionMode::ThreeLaneLpm) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < candidates.size(); ++i) {
            if (prefills_before_baseline(cfg, candidates[i], candidates[best])) { best = i; }
        }
        return best;
    }
    const double thresh =
        (std::isfinite(cfg.starvation_age_s) && cfg.starvation_age_s > 0.0)
            ? cfg.starvation_age_s
            : 10.0;
    const auto age_of = [&](std::size_t i) {
        return std::max(0.0, detail::finite_or(candidates[i].progress_age_s, 0.0));
    };
    std::optional<std::size_t> aged_best;
    double aged_age = -1.0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const double age = age_of(i);
        if (age >= thresh && (!aged_best || age > aged_age)) {
            aged_best = i;
            aged_age  = age;
        }
    }
    if (aged_best) { return aged_best; }
    const auto lane_of = [](u32 rem) -> int {
        return rem <= kShortWarmMax ? 0 : (rem <= kWarmSuffixMax ? 1 : 2);
    };
    const auto cluster_of = [&](std::size_t i) -> u32 {
        if (candidates[i].lpm_key == 0ULL) { return 1U; }
        u32 count = 0;
        for (const auto& c : candidates) {
            if (c.lpm_key == candidates[i].lpm_key) { ++count; }
        }
        return count;
    };
    const auto better = [&](std::size_t i, std::size_t j) -> bool {
        const int li = lane_of(remaining_tokens(candidates[i]));
        const int lj = lane_of(remaining_tokens(candidates[j]));
        if (li != lj) { return li < lj; }
        const u32 ci = cluster_of(i);
        const u32 cj = cluster_of(j);
        if (ci != cj) { return ci > cj; }
        if (candidates[i].shared_prefix_tokens != candidates[j].shared_prefix_tokens) {
            return candidates[i].shared_prefix_tokens > candidates[j].shared_prefix_tokens;
        }
        const u32 ri = remaining_tokens(candidates[i]);
        const u32 rj = remaining_tokens(candidates[j]);
        if (ri != rj) { return ri < rj; }
        const double ai = age_of(i);
        const double aj = age_of(j);
        if (ai != aj) { return ai > aj; }
        return candidates[i].id < candidates[j].id;
    };
    std::size_t best = 0;
    for (std::size_t i = 1; i < candidates.size(); ++i) {
        if (better(i, best)) { best = i; }
    }
    return best;
}

struct AdmissionCandidate {
    u64 id                   = 0;
    u64 prefix_hash          = 0;
    u32 prompt_tokens        = 0;
    u32 cached_tokens        = 0;
    u32 shared_prefix_tokens = 0;
    double queue_age_s       = 0.0;
    bool fits_context        = true;
    bool expired             = false;
};

struct AdmissionState {
    u32 active_slots        = 0;
    u32 max_slots           = 4;
    u32 fast_lane_skips     = 0;
    u32 max_fast_lane_skips = kMaxFastLaneSkips;
};

struct AdmissionDecision {
    bool admit              = false;
    bool took_fast_lane     = false;
    std::size_t index       = 0;
    u32 next_fast_lane_skips = 0;
    explicit operator bool() const noexcept { return admit; }
};

[[nodiscard]] inline u32 uncached_tokens(const AdmissionCandidate& c) noexcept {
    return c.prompt_tokens > c.cached_tokens ? c.prompt_tokens - c.cached_tokens : 0U;
}

[[nodiscard]] inline AdmissionDecision should_admit(const PolicyConfig& cfg,
                                                    std::span<const AdmissionCandidate> queue,
                                                    const AdmissionState& state) noexcept {
    AdmissionDecision decision;
    decision.next_fast_lane_skips = state.fast_lane_skips;
    if (queue.empty() || state.max_slots == 0U || state.active_slots >= state.max_slots) {
        return decision;
    }
    if (cfg.admission_mode == AdmissionMode::Fifo) {
        const AdmissionCandidate& head = queue.front();
        const bool head_expired        = head.expired;
        const bool head_fits           = head_expired || head.fits_context;
        std::optional<std::size_t> chosen;
        if (!head_expired && queue.size() > 1U &&
            (!head_fits || (uncached_tokens(head) > kFastLaneMaxPromptTokens &&
                            state.fast_lane_skips < state.max_fast_lane_skips))) {
            for (std::size_t idx = 1; idx < queue.size(); ++idx) {
                if (!queue[idx].fits_context ||
                    uncached_tokens(queue[idx]) > kFastLaneMaxPromptTokens) {
                    continue;
                }
                chosen = idx;
                break;
            }
        }
        if (!chosen) {
            if (!head_fits) { return decision; }
            decision.admit                = true;
            decision.next_fast_lane_skips = 0U;
            return decision;
        }
        decision.admit          = true;
        decision.index          = *chosen;
        decision.took_fast_lane = true;
        if (head_fits && state.fast_lane_skips < std::numeric_limits<u32>::max()) {
            decision.next_fast_lane_skips = state.fast_lane_skips + 1U;
        }
        return decision;
    }
    const auto age_of = [&](const AdmissionCandidate& c) {
        return std::max(0.0, detail::finite_or(c.queue_age_s, 0.0));
    };
    const double thresh =
        (std::isfinite(cfg.starvation_age_s) && cfg.starvation_age_s > 0.0)
            ? cfg.starvation_age_s
            : 10.0;
    std::optional<std::size_t> aged_best;
    double aged_age = -1.0;
    for (std::size_t i = 0; i < queue.size(); ++i) {
        if (!queue[i].fits_context && !queue[i].expired) { continue; }
        const double age = age_of(queue[i]);
        if (age >= thresh && (!aged_best || age > aged_age)) {
            aged_best = i;
            aged_age  = age;
        }
    }
    if (aged_best) {
        decision.admit                = true;
        decision.index                = *aged_best;
        decision.next_fast_lane_skips = 0U;
        return decision;
    }
    if (cfg.admission_mode == AdmissionMode::ThreeLaneLpm) {
        const auto lane_of = [&](u32 u) -> int {
            return u <= kShortWarmMax ? 0 : (u <= kWarmSuffixMax ? 1 : 2);
        };
        const auto cluster_of = [&](std::size_t i) -> u32 {
            if (queue[i].prefix_hash == 0ULL) { return 1U; }
            u32 count = 0;
            for (const auto& c : queue) {
                if (c.prefix_hash == queue[i].prefix_hash) { ++count; }
            }
            return count;
        };
        const auto better = [&](std::size_t i, std::size_t j) -> bool {
            const int li = lane_of(uncached_tokens(queue[i]));
            const int lj = lane_of(uncached_tokens(queue[j]));
            if (li != lj) { return li < lj; }
            const u32 ci = cluster_of(i);
            const u32 cj = cluster_of(j);
            if (ci != cj) { return ci > cj; }
            if (queue[i].shared_prefix_tokens != queue[j].shared_prefix_tokens) {
                return queue[i].shared_prefix_tokens > queue[j].shared_prefix_tokens;
            }
            const double ai = age_of(queue[i]);
            const double aj = age_of(queue[j]);
            if (ai != aj) { return ai > aj; }
            return i < j;
        };
        std::optional<std::size_t> best;
        for (std::size_t i = 0; i < queue.size(); ++i) {
            if (!queue[i].fits_context && !queue[i].expired) { continue; }
            if (!best || better(i, *best)) { best = i; }
        }
        if (best) {
            decision.admit                = true;
            decision.index                = *best;
            decision.next_fast_lane_skips = 0U;
        }
        return decision;
    }
    // PrefillFirstFillB4: shortest uncached prompt to fill all slots quickly.
    std::optional<std::size_t> best;
    for (std::size_t i = 0; i < queue.size(); ++i) {
        if (!queue[i].fits_context && !queue[i].expired) { continue; }
        if (!best) {
            best = i;
            continue;
        }
        const u32 ui = uncached_tokens(queue[i]);
        const u32 ub = uncached_tokens(queue[*best]);
        if (ui != ub ? ui < ub : age_of(queue[i]) > age_of(queue[*best])) { best = i; }
    }
    if (best) {
        decision.admit                = true;
        decision.index                = *best;
        decision.next_fast_lane_skips = 0U;
    }
    return decision;
}

struct DraftSlotInput {
    bool lookup_match                  = false;
    double accept_rate                 = 0.0;
    u32 widest                         = 0U; // max draft tokens (excluding anchor row)
    std::array<double, 4> mtp_marginal{};
    bool has_mtp_marginal              = false;
};

[[nodiscard]] inline u32 static_equal_draft_cap(std::size_t decoding, u32 widest) noexcept {
    if (decoding == 0U) { return 0U; }
    if (decoding <= 1U) { return widest; }
    if (decoding <= 4U) {
        const u32 cap = std::max<u32>(1U, 16U / static_cast<u32>(decoding) - 1U);
        return std::min(widest, cap);
    }
    return decoding <= 8U ? std::min(widest, 1U) : 0U;
}

// Rows per active slot including anchor: size == slots.size(), each >=1 for active <=16,
// b <= sum(rows) <= 16 for b <= 16.
// With marginal_gated_borrow=true (and non-zero lookup_marginal), remaining rows are greedily
// assigned one at a time to the largest marginal expected accepted-token gain:
//   - lookup slots: cfg.lookup_marginal[drafts[i]]
//   - MTP slots:    slots[i].mtp_marginal[drafts[i]] when has_mtp_marginal == true,
//                   else geometric fallback p^(d+1) where p = clamp(accept_rate, 0, 1).
[[nodiscard]] inline std::vector<u32> allocate_draft_rows(
    const PolicyConfig& cfg, std::span<const DraftSlotInput> slots) {
    const std::size_t n = slots.size();
    std::vector<u32> rows(n, 1U);
    if (n == 0U) { return rows; }
    const std::size_t active = std::min<std::size_t>(n, kDraftRowPool);
    for (std::size_t i = active; i < n; ++i) { rows[i] = 0U; }
    u32 remaining = static_cast<u32>(kDraftRowPool - active);
    if (cfg.draft_budget_mode == DraftBudgetMode::StaticEqual) {
        for (std::size_t i = 0; i < active; ++i) {
            const u32 take = std::min(static_equal_draft_cap(active, slots[i].widest), remaining);
            rows[i] += take;
            remaining -= take;
        }
        return rows;
    }
    const auto accept_of = [&](std::size_t i) {
        return std::clamp(detail::finite_or(slots[i].accept_rate, 0.0), 0.0, 1.0);
    };
    const u32 lookup_row_cap = cfg.max_lookup_rows;
    const auto draft_cap_of  = [&](std::size_t i) -> u32 {
        if (slots[i].lookup_match) {
            return std::min(slots[i].widest, lookup_row_cap > 0U ? lookup_row_cap - 1U : 0U);
        }
        return slots[i].widest;
    };
    std::vector<u32> drafts(active, 0U);
    bool marginal_gated = cfg.marginal_gated_borrow;
    if (marginal_gated) {
        bool any_positive = false;
        for (double m : cfg.lookup_marginal) {
            if (detail::finite_or(m, 0.0) > 0.0) {
                any_positive = true;
                break;
            }
        }
        marginal_gated = any_positive;
    }
    if (marginal_gated) {
        while (remaining > 0U) {
            std::optional<std::size_t> best;
            double best_gain = 0.0;
            for (std::size_t i = 0; i < active; ++i) {
                if (drafts[i] >= draft_cap_of(i)) { continue; }
                const std::size_t d = static_cast<std::size_t>(drafts[i]);
                double gain         = 0.0;
                if (slots[i].lookup_match) {
                    if (d < cfg.lookup_marginal.size()) {
                        gain = detail::finite_or(cfg.lookup_marginal[d], 0.0);
                    }
                } else if (slots[i].has_mtp_marginal) {
                    if (d < slots[i].mtp_marginal.size()) {
                        gain = std::clamp(detail::finite_or(slots[i].mtp_marginal[d], 0.0), 0.0,
                                          1.0);
                    } else {
                        const double tail =
                            std::clamp(detail::finite_or(slots[i].mtp_marginal.back(), 0.0), 0.0,
                                       1.0);
                        const double p = accept_of(i);
                        gain = p > 0.0
                                   ? tail * std::pow(p, static_cast<double>(
                                                            d - (slots[i].mtp_marginal.size() - 1U)))
                                   : 0.0;
                    }
                } else {
                    const double p = accept_of(i);
                    gain           = p > 0.0 ? std::pow(p, static_cast<double>(d + 1U)) : 0.0;
                }
                if (!(gain > 0.0)) { continue; }
                const bool better =
                    !best || gain > best_gain ||
                    (gain == best_gain &&
                     (slots[i].widest > slots[*best].widest ||
                      (slots[i].widest == slots[*best].widest && i < *best)));
                if (better) {
                    best      = i;
                    best_gain = gain;
                }
            }
            if (!best) { break; }
            ++drafts[*best];
            --remaining;
        }
    } else {
        std::vector<std::size_t> lookup_order, other_order;
        for (std::size_t i = 0; i < active; ++i) {
            (slots[i].lookup_match ? lookup_order : other_order).push_back(i);
        }
        const auto by_priority = [&](std::size_t a, std::size_t b) {
            const double aa = accept_of(a);
            const double ab = accept_of(b);
            if (aa != ab) { return aa > ab; }
            if (slots[a].widest != slots[b].widest) { return slots[a].widest > slots[b].widest; }
            return a < b;
        };
        std::sort(lookup_order.begin(), lookup_order.end(), by_priority);
        std::sort(other_order.begin(), other_order.end(), by_priority);
        const auto fill = [&](const std::vector<std::size_t>& order) {
            bool progress = true;
            while (remaining > 0U && progress) {
                progress = false;
                for (std::size_t i : order) {
                    if (remaining == 0U) { break; }
                    if (drafts[i] < draft_cap_of(i)) {
                        ++drafts[i];
                        --remaining;
                        progress = true;
                    }
                }
            }
        };
        fill(lookup_order);
        fill(other_order);
    }
    for (std::size_t i = 0; i < active; ++i) { rows[i] += drafts[i]; }
    return rows;
}

} // namespace ninfer::runtime::policy
