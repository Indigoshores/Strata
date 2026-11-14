// include/strata/spec/window_rule.hpp - which rule picks a round's verify window, by the round's ACTIVE draft source.
//
// `use_mtp` means "the MTP layer is loaded"; with DFlash2 it stays true because the MTP is the fallback.  The decisions below
// read what the MTP chain just produced (the cost-aware rule's `chain_rows`, the draft probabilities), so they apply only when
// the MTP chain is the source of this round's candidates.  With DFlash2 as the source, `chain_rows` is never written (the chain
// callback does not run) and would pin the window at one row.  Header only, no device types: the CLI loop and the serve loop of
// every backend call it.
#pragma once

#include <cmath>
#include <cstdlib>
#include <algorithm>

namespace strata::spec {

struct WindowRuleIn {
    bool use_mtp = false;        ///< the MTP layer is loaded (a fallback beside DFlash2 counts)
    bool draft_on = false;       ///< some drafter proposes (the MTP, or DFlash2 alone with no MTP loaded)
    bool df2_active = false;     ///< DFlash2 drew this round's candidates (CLI: use_df2; serve: this request's drafter)
    bool spec_cost = false;      ///< STRATA_SPEC_COST=1: the cost-aware MTP window
    bool first_window = false;   ///< the prompt's last token alone: the caller sets its own width afterwards
    int chain_rows = 1;          ///< the window the cost rule kept in the MTP chain just drafted (MTP only)
    int cap = 1;                 ///< S_mtp: the widest window of this source
    int start = 1;               ///< the width before any rule (CLI: cap; serve: cap with the MTP, 1 without)
    double spec_min_p = 0.0;     ///< --spec-min-p: stop at the first draft whose probability is below it (0: off)
    double draft_conf = 0.0;     ///< --draft-conf: DFlash2's window ends where the product of the probabilities falls below it (0: off)
    const float* dprob = nullptr;   ///< the drafts' probabilities, dprob[j] for draft j (the row j + 1 of the window)
};

/// The cost-aware MTP window applies only to the MTP chain's own candidates.
inline bool cost_window_applies(bool use_mtp, bool spec_cost, bool df2_active, bool first_window) {
    return use_mtp && spec_cost && !df2_active && !first_window;
}

/// The MTP's q lists (STRATA_SPEC_PROB) are the proposal law only for candidates the MTP drew.
inline bool mtp_q_applies(bool use_mtp, bool df2_active, bool mtp_prob, bool from_lookup, bool first_window, int mtp_rows) {
    return use_mtp && !df2_active && mtp_prob && !from_lookup && !first_window && mtp_rows > 1;
}

/// DFlash2 with a LONG suffix match: the lookup window is taken without a DFlash2 draft round.  The choice "lookup or DFlash2" needs the draft only to
/// test that its first token agrees; when the match is long the lookup is the likelier winner and the draft (2.4 ms on Metal, 1.2 ms on the RTX PRO
/// 5000) would be thrown away.  The round's draft is then DEFERRED to the start of the next iteration, where the policy decides (lookup: the committed
/// rows only update the drafter's ring; otherwise the draft is made then, from the same taps).  min_match 0 = off.
inline bool skip_draft_for_lookup(bool df2_active, int min_match, int lookup_k, int match) {
    return df2_active && min_match > 0 && lookup_k > 0 && match >= min_match;
}

/// STRATA_DF2_LOOKUP_SKIP=N (match length in tokens; 0 = off).  `build_default`: what a build without the variable uses (Metal 8, others 0 until measured).
inline int df2_lookup_skip_min(int build_default) {
    static const int v = [build_default] {
        const char* e = std::getenv("STRATA_DF2_LOOKUP_SKIP");
        return e != nullptr && e[0] != '\0' ? std::atoi(e) : build_default;
    }();
    return v;
}

inline int choose_window(const WindowRuleIn& in) {
    int T = in.start;
    if (cost_window_applies(in.use_mtp, in.spec_cost, in.df2_active, in.first_window)) {
        T = std::clamp(in.chain_rows, 1, in.cap);
    } else if (in.draft_on && in.spec_min_p > 0.0 && in.dprob != nullptr) {
        T = 1;
        while (T < in.cap && in.dprob[T - 1] >= (float) in.spec_min_p) ++T;
    }
    if (in.df2_active && in.draft_conf > 0.0 && in.dprob != nullptr) {   // DFlash2's own confidence: every draft so far holds
        T = 1;
        double chain = 1.0;
        while (T < in.cap && (chain *= (double) in.dprob[T - 1]) >= in.draft_conf) ++T;
    }
    return T;
}

// (An opt-in calibrated DFlash2 window gate, STRATA_DF2_GATE / STRATA_DF2_ROW_MS, was removed in 0.2.13: it measured 2.7-4.9% slower.)

/// Opt-in adaptive DFlash2 window selection (STRATA_DF2_ADAPTIVE=1|2|3; 0 = off).
/// mode 1: Rolling acceptance EMA adjusts draft_conf (+0.08 on low-accept prose, -0.10 on high-accept spans).
/// mode 2: Tail-floor + anti-T1-collapse (requires marginal dprob[T-1] >= 0.35, prevents T=1 when dprob[0] >= 0.48).
/// mode 3: Combined EMA + tail-floor + anti-T1-collapse.
inline int df2_adaptive_mode() {
    static const int m = [] {
        const char* e = std::getenv("STRATA_DF2_ADAPTIVE");
        return e != nullptr && e[0] != '\0' ? std::clamp(std::atoi(e), 0, 3) : 0;
    }();
    return m;
}

inline int choose_df2_adaptive_window(int cap, double base_conf, double ema_acc, const float* dprob, int mode) {
    if (dprob == nullptr || cap <= 1 || base_conf <= 0.0) return cap;
    double eff_conf = base_conf;
    if (mode == 1 || mode == 3) {
        if (ema_acc >= 0.85) eff_conf = std::max(0.45, base_conf - 0.10);
        else if (ema_acc < 0.72) eff_conf = std::min(0.75, base_conf + 0.08);
    }
    const float marginal_floor = (mode == 2 || mode == 3) ? 0.35f : 0.0f;
    int T = 1;
    double chain = 1.0;
    while (T < cap) {
        const float p = dprob[T - 1];
        if (marginal_floor > 0.0f && p < marginal_floor) break;
        chain *= (double) p;
        if (chain < eff_conf) {
            if ((mode == 2 || mode == 3) && T == 1 && p >= 0.48f) {
                T = 2;
                continue;
            }
            break;
        }
        ++T;
    }
    return T;
}

/// Opt-in marginal expected-tok/ms DFlash2 window selection (STRATA_DF2_MARGINAL=1; 0 = off).
/// Replaces rigid multiplicative chain >= conf truncation with exact E(t)/C(t) marginal efficiency:
///   E(t) = 1 + sum_{i=0}^{t-2} prod_{j<=i} dprob[j], dE(t) = prod_{j<t-1} dprob[j]
/// Extends T while dE / dC >= E(t-1) / C(t-1), plus an anti-T=1 guard (T >= 2 when dprob[0] >= 0.25).
inline bool df2_marginal_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_MARGINAL");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

inline float df2_marginal_floor() {
    static const float v = [] {
        const char* e = std::getenv("STRATA_DF2_MARGINAL_FLOOR");
        return e != nullptr && e[0] != '\0' ? std::clamp((float) std::atof(e), 0.0f, 1.0f) : 0.0f;
    }();
    return v;
}

inline double df2_marginal_base_ms() {
    static const double v = [] {
        const char* e = std::getenv("STRATA_DF2_MARGINAL_BASE_MS");
        return e != nullptr && e[0] != '\0' ? std::max(1.0, std::atof(e)) : 35.0;
    }();
    return v;
}

inline double df2_marginal_slope_ms() {
    static const double v = [] {
        const char* e = std::getenv("STRATA_DF2_MARGINAL_SLOPE_MS");
        return e != nullptr && e[0] != '\0' ? std::max(0.1, std::atof(e)) : 2.5;
    }();
    return v;
}

inline int choose_df2_marginal_window(int cap, const float* dprob, double base_conf = 0.0,
                                      const double* cost_tbl = nullptr,
                                      double base_ms = 35.0, double slope_ms = 2.5,
                                      float floor_p = 0.0f) {
    if (cap <= 1) return std::max(1, cap);
    if (dprob == nullptr) return cap;
    const bool use_tbl = cost_tbl != nullptr && cost_tbl[1] > 5.0;
    const double c1 = use_tbl ? cost_tbl[1] : (base_ms > 0.0 ? base_ms : 35.0);
    const double slope = slope_ms > 0.0 ? slope_ms : 2.5;
    const double min_dc = std::max(0.25, 0.03 * c1);
    const double max_dc = std::max(min_dc, 0.20 * c1);

    int T = 1;
    double best_e = 1.0;
    double best_c = c1;
    double prod = 1.0;

    for (int t = 2; t <= cap; ++t) {
        const float p = std::clamp(dprob[t - 2], 0.0f, 1.0f);
        const bool anti_t1 = (t == 2 && p >= 0.25f);
        if (floor_p > 0.0f && p < floor_p && !anti_t1) break;
        prod *= (double) p;
        const double dE = prod;
        double dC = slope;
        if (use_tbl && cost_tbl[t] > 0.0 && cost_tbl[t - 1] > 0.0) {
            dC = std::clamp(cost_tbl[t] - cost_tbl[t - 1], min_dc, max_dc);
        }
        const double cur_tps = best_e / best_c;
        const double marg_tps = dE / dC;
        if (marg_tps >= cur_tps || anti_t1) {
            best_e += dE;
            best_c += dC;
            T = t;
        } else {
            break;
        }
    }
    (void) base_conf;
    return T;
}

}  // namespace strata::spec
