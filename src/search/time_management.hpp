#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace pencil {
inline int transition_budget(int original, int free, double remaining) {
    int available = int(std::max(0., remaining * 1000.));
    int budget = original;
    if (free >= 45)
        budget = std::min(original, 2000);
    else if (free == 42)
        budget = std::max(original, std::min(300000, available));
    else if (free >= 35)
        budget = std::min(90000, 3 * original);
    return std::max(1, std::min(budget, std::max(1, available)));
}
inline int early_commit_budget(int original, int free, double remaining, bool enabled, bool &used) {
    int available = int(std::max(0., remaining * 1000.));
    int budget = original;
    if (enabled && !used && free >= 41 && free <= 52 && remaining >= 240.) {
        used = true;
        int cap = free >= 49 ? 120000 : free >= 45 ? 240000 : 600000;
        budget = std::max(original, std::min(cap, int(remaining * .70 * 1000.)));
    }
    return std::max(1, std::min(budget, std::max(1, available)));
}
inline int early_move_window_budget(int original, int played, int free, double remaining, bool enabled,
                                    bool &used) {
    int available = int(std::max(0., remaining * 1000.));
    int budget = original;
    // Strong opponents spend a large first budget around moves 17-20. Keep this
    // as a one-shot candidate so it can be compared independently with the edge
    // based transition policy.
    if (enabled && !used && played >= 16 && played <= 20 && remaining >= 300.) {
        used = true;
        int cap = played <= 17 ? 180000 : 240000;
        budget = std::max(original, std::min(cap, int(remaining * .55 * 1000.)));
    }
    return std::max(1, std::min(budget, std::max(1, available)));
}
inline int complexity_window_budget(int original, int played, int free, int safe, double remaining,
                                    bool enabled, bool &used) {
    int available = int(std::max(0., remaining * 1000.));
    int budget = original;
    // Combine phase, tactical scarcity and a viable residual tree. A low safe
    // count alone is too noisy; require a midgame window and enough residual
    // edges for a proof to repay the extra time.
    if (enabled && !used && played >= 12 && played <= 24 && free >= 22 && free <= 48 && safe >= 0 &&
        safe <= 6 && remaining >= 360.) {
        used = true;
        int cap = 30000;
        budget = std::max(original, std::min(cap, int(remaining * .35 * 1000.)));
    }
    return std::max(1, std::min(budget, std::max(1, available)));
}
} // namespace pencil

namespace pencil {
// remaining excludes the emergency reserve. Only actual action opportunities count.
inline int tournament_attack_budget(int original, int played, int safe, double remaining, bool enabled,
                                    bool &used) {
    if (!enabled)
        return original;
    int available = int(std::max(0., remaining * 1000.));
    int budget = original;
    if (played < 16) {
        budget = std::min(original, played >= 12 ? 6000 : 2000);
        // Earlier proof is exploratory and cannot consume the main 16/17 window.
        if (played >= 14 && safe <= 4 && remaining >= 700.)
            budget = 20000;
    } else if (!used && played <= 21) {
        used = true;
        // Around 850s remain normally: invest roughly 460s, keep a second attempt.
        budget = std::min(600000, std::max(300000, int(remaining * .55 * 1000.)));
    } else if (played < 26) {
        budget = std::min(300000, int(remaining * .70 * 1000.));
    } else
        budget = std::min(180000, int(remaining * .80 * 1000.));
    return std::max(1, std::min(budget, available));
}
struct ProtocolBudget {
    int milliseconds;
    double reserve, remaining;
};
inline int early_proof_budget(int policy, int drawn, int degree2, double remaining, double used_ms) {
    if (!std::isfinite(used_ms) || used_ms < 0)
        throw std::invalid_argument("invalid early proof expenditure");
    if (policy != 0 && policy != 12 && policy != 14 && policy != 15 && policy != 18)
        throw std::invalid_argument("invalid early proof policy");
    const bool adaptive_trigger = policy == 18 && drawn == 17 && degree2 >= 10;
    const bool fixed_trigger = policy != 18 && policy != 0 && drawn >= policy && drawn < 16;
    if ((!adaptive_trigger && !fixed_trigger) || remaining < 600 || used_ms >= 90000)
        return 0;
    return std::min(policy == 12 ? 5000 : policy == 14 ? 20000 : 60000, int(90000 - used_ms));
}
inline int concentrated_proof_budget(int ms) {
    // Keep 15% for MCTS even at the 300-second concentration floor.
    return std::max(1, int(ms * .85));
}
// Separate edge-15 proof budget. It does not spend the first-window flag.
inline int window15_budget(double clock, int drawn, double remaining, bool enabled) {
    constexpr double min_remaining = 780.;
    constexpr int window_ms = 300000;
    return enabled && clock >= 900. && drawn == 15 && remaining >= min_remaining ? window_ms : 0;
}
// Clock policy is independent of worker count and proof-table resources.
inline ProtocolBudget protocol_budget(double clock, double spent, int first_ms, bool handshake,
                                      int drawn, int safe, bool &used) {
    if (!std::isfinite(clock) || !std::isfinite(spent) || clock <= 0 || spent < 0 || first_ms < 1 ||
        drawn < 0 || drawn > 60 || safe < 0 || safe > 60 - drawn)
        throw std::invalid_argument("invalid clock planning input");
    const bool tournament = clock >= 900;
    const double reserve = std::min(tournament ? 12. : 60., clock / 15);
    const double remaining = std::max(0., clock - reserve - spent);
    const int free = 60 - drawn;
    const double critical = safe < 5 ? 1.6 : 1.;
    int ms = handshake ? int(std::min(30000., critical * remaining * 1000 / std::max(4, free / 2)))
                       : std::min(first_ms, int(remaining * 1000));
    ms = transition_budget(ms, free, remaining);
    ms = tournament_attack_budget(ms, drawn, safe, remaining, tournament, used);
#ifdef PENCIL_OPENING_SEARCH_MS
    // An opt-in early MCTS experiment; the main proof window and emergency
    // reserve still use the remaining cumulative clock after these moves.
    if (tournament && drawn >= 8 && drawn < 16 && remaining >= 200.)
        ms = std::max(ms, std::min(PENCIL_OPENING_SEARCH_MS, int(remaining * .05 * 1000.)));
#endif
    return {std::max(1, ms), reserve, remaining};
}
} // namespace pencil
