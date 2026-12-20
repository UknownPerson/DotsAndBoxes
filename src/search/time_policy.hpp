#pragma once
#include "time_policy_data.hpp"
#include <algorithm>

namespace pencil {

// Integer milliseconds from the start of the request. Applying the same absolute
// deadline to every phase prevents a worker join or a fast proof from starting a
// fresh budget. The terminal reserve covers cumulative transport and setup
// overhead that the engine cannot observe in the stock protocol.
struct TimePlan {
    int search_ms = 0;
    int root_proof_permil = 0;
    int margin_ms = 0;
    int win_margin_ms = 0;
    int reserve_ms = 0;
};

inline TimePlan plan_time(int drawn, int remaining_ms, bool already_decided, bool cached_win,
                          bool cached_loss, int speed_permil, bool previous_win = false) {
    drawn = std::clamp(drawn, 0, 59);
    TimePlan plan;
    const int future_requests = std::max(0, 59 - drawn);
    plan.reserve_ms =
        time_data::terminal_clock_ms +
        future_requests * (time_data::future_search_reserve_ms + time_data::request_guard_ms);
    const int surplus = std::max(0, remaining_ms - plan.reserve_ms - time_data::request_guard_ms);
    plan.margin_ms = surplus;
    plan.win_margin_ms =
        future_requests > 0 ? std::max(0, surplus - time_data::win_reproof_buffer_ms) : surplus;
    if (already_decided || surplus == 0)
        return plan;
    if (cached_win || previous_win || cached_loss) {
        plan.search_ms = cached_win || previous_win ? surplus : std::min(surplus, time_data::reproof_ms);
        plan.root_proof_permil = 1000;
        return plan;
    }
    if (drawn >= time_data::edge_count) {
        plan.search_ms = std::min(surplus, time_data::late_proof_ms);
        plan.root_proof_permil = 850;
        return plan;
    }
    const int scaled_surplus = int(1LL * surplus * speed_permil / 1000);
    const int i = std::min(time_data::bucket_count - 1, scaled_surplus / time_data::bucket_ms);
    if (i == 0) {
        // A large completed margin search may leave only the next request's
        // released reproof allowance. Preserve the ability to certify a move.
        plan.search_ms = std::min(surplus, time_data::reproof_ms);
        plan.root_proof_permil = 850;
        return plan;
    }
    const auto action = time_data::actions[drawn][i];
    plan.search_ms = std::min(surplus, int(1000LL * action.ms / speed_permil));
    plan.root_proof_permil = action.proof_permil;
    return plan;
}

} // namespace pencil
