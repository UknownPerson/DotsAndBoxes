#pragma once
#include "exact.hpp"

namespace pencil {
struct MarginChoice {
    int move = -1;
    int future_margin = 0;
    int initial_guarantee = 0;
    bool settled = false, failed = false, certified = false;
    unsigned probes = 0, improvements = 0;
    uint64_t nodes = 0;
    double ms = 0;
};

// All times are relative to receipt of the request, including worker joins and
// any previous search on this move. Allow ten seconds for each future edge,
// an upper bound on the number of future own requests requiring search.
inline Clock::time_point refinement_deadline(Clock::time_point start, double remaining,
                                             double protocol_reserve, int free_edges) {
    const double seconds = remaining - protocol_reserve - 10. * std::max(0, free_edges - 1) - .25;
    if (!std::isfinite(seconds) || seconds <= 0)
        return start;
    return start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
}

inline Bounds move_margin_bounds(const Geometry &g, ExactSolver &solver, State s, int edge) {
    const int gain = g.gain(s.mask, edge);
    auto b = solver.bounds(s.mask | (Mask(1) << edge));
    return gain ? Bounds{gain + b.lower, gain + b.upper} : Bounds{-b.upper, -b.lower};
}

// Retain a concrete action and its certified floor throughout refinement.
// All action values have parity equal to the number of unclaimed boxes.
inline MarginChoice improve_full_margin(const Geometry &g, ExactSolver &solver, State state,
                                        int fallback, Clock::time_point hard_deadline, bool proven_win,
                                        double proof_ms, bool anytime = false) {
    MarginChoice out;
    const auto start = Clock::now();
    if (start >= hard_deadline)
        return out;
    const auto saved_nodes = solver.nodes;
    const int free_boxes = g.boxes - state.own - state.other;
    const int minimum = proven_win ? 1 - (state.own - state.other) : -free_boxes;
    auto down = [&](int value) { return value - ((value + free_boxes) & 1); };
    auto up = [&](int value) { return value + ((value + free_boxes) & 1); };
    struct Action {
        int edge, gain, lower, upper;
        uint64_t quota = 4096;
    };
    std::array<Action, 60> actions{};
    int count = 0, selected = -1;
    auto immediate = [&](const Action &action) {
        return state.own < 13 && state.own + action.gain >= 13;
    };
    try {
        const auto root_bounds = solver.bounds(state.mask);
        for (Mask legal = g.full & ~state.mask; legal; legal &= legal - 1) {
            const int edge = bit(legal);
            const auto b = move_margin_bounds(g, solver, state, edge);
            const int floor = edge == fallback ? std::max(up(b.lower), up(minimum)) : up(b.lower);
            actions[count] = {edge, g.gain(state.mask, edge), floor,
                              down(std::min(b.upper, root_bounds.upper))};
            if (floor > actions[count].upper)
                throw std::logic_error("invalid margin bounds");
            if (edge == fallback)
                selected = count;
            ++count;
        }
        if (selected < 0)
            throw std::logic_error("illegal margin fallback");
        out.initial_guarantee = actions[selected].lower;
        auto choose = [&](int i) {
            const auto &a = actions[i];
            const auto &b = actions[selected];
            if (a.lower > b.lower || (a.lower == b.lower && immediate(a) && !immediate(b))) {
                out.improvements += a.lower > b.lower;
                selected = i;
            }
        };
        for (int i = 0; i < count; i++)
            choose(i);
        // Start with a fraction of the effort already justified by the root proof
        // and a small per-action allowance for roots solved from the table. Renew
        // the allowance only when the certified guarantee improves. Actual probe
        // costs may raise it, bounded by the root's observed proof cost.
        const double evidence_ms = std::max(0., proof_ms) + 2. * count;
        double typical_ms = 0.;
        auto last_gain = start;
        std::array<int, 60> order{};
        std::iota(order.begin(), order.begin() + count, 0);
        for (;;) {
            const int guarantee = actions[selected].lower;
            auto threshold = [&](int i) {
                return guarantee + (immediate(actions[i]) && !immediate(actions[selected]) ? 0 : 2);
            };
            auto can_improve = [&](int i) {
                return i != selected ? actions[i].upper >= threshold(i)
                                     : actions[i].upper >= guarantee + 2;
            };
            std::sort(order.begin(), order.begin() + count, [&](int i, int j) {
                const Action &a = actions[i], &b = actions[j];
                if (a.quota != b.quota)
                    return a.quota < b.quota;
                if (a.lower != b.lower)
                    return a.lower > b.lower;
                if (immediate(a) != immediate(b))
                    return immediate(a);
                if (a.upper != b.upper)
                    return a.upper > b.upper;
                return a.edge < b.edge;
            });
            int target = -1;
            for (int k = 0; k < count; k++)
                if (can_improve(order[k])) {
                    target = order[k];
                    break;
                }
            if (target < 0) {
                out.settled = true;
                break;
            }
            const double patience = std::max(.60 * evidence_ms, std::min(4. * typical_ms, evidence_ms));
            const auto soft_deadline =
                last_gain + std::chrono::duration_cast<Clock::duration>(
                                std::chrono::duration<double, std::milli>(patience));
            const auto until = anytime ? hard_deadline : std::min(soft_deadline, hard_deadline);
            const auto began = Clock::now();
            if (began >= until)
                break;
            auto &a = actions[target];
            const int want = threshold(target);
            const auto cached = move_margin_bounds(g, solver, state, a.edge);
            a.lower = std::max(a.lower, up(cached.lower));
            a.upper = std::min(a.upper, down(cached.upper));
            if (a.lower < want && a.upper >= want) {
                const Mask next = state.mask | (Mask(1) << a.edge);
                solver.budget(until, a.quota);
                try {
                    const int value =
                        a.gain ? a.gain + solver.search(next, want - 1 - a.gain, want - a.gain)
                               : -solver.search(next, -want, 1 - want);
                    if (value >= want)
                        a.lower = std::max(a.lower, up(value));
                    else
                        a.upper = std::min(a.upper, down(value));
                } catch (SearchAbort &) {
                }
                out.nodes += solver.nodes;
                ++out.probes;
                const double cost =
                    std::chrono::duration<double, std::milli>(Clock::now() - began).count();
                typical_ms = out.probes == 1 ? cost : .75 * typical_ms + .25 * cost;
            }
            if (a.lower > a.upper)
                throw std::logic_error("contradictory margin proof");
            a.quota = std::min<uint64_t>(a.quota * 4, uint64_t(1) << 32);
            choose(target);
            if (actions[selected].lower > guarantee)
                last_gain = Clock::now();
        }
        out.move = actions[selected].edge;
        out.future_margin = actions[selected].lower;
        out.certified = out.settled || out.move != fallback || out.future_margin > out.initial_guarantee;
    } catch (...) {
        out = MarginChoice{};
        out.failed = true;
    }
    solver.budget(Clock::time_point::max());
    solver.nodes = saved_nodes;
    out.ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return out;
}

} // namespace pencil
