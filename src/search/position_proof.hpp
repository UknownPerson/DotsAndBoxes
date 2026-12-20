#pragma once
#include "exact.hpp"
namespace pencil {
struct PositionProof {
    int status = 0, move = -1;
    uint64_t nodes = 0;
    double ms = 0;
};
template <class Solver>
inline PositionProof prove_position_first(const Geometry &g, Solver &solver, State s,
                                          const std::vector<int> &order, Clock::time_point until,
                                          std::atomic<bool> *stop) {
    PositionProof result;
    auto start = Clock::now();
    int d = s.own - s.other;
    solver.budget(until, 0, stop);
    try {
        int v = solver.search(s.mask, -d, 1 - d);
        result.status = d + v > 0 ? 1 : -1;
        if (result.status > 0)
            for (int e : order) {
                int q = g.gain(s.mask, e);
                auto b = solver.bounds(s.mask | (Mask(1) << e));
                if (q ? d + q + b.lower > 0 : d - b.upper > 0) {
                    result.move = e;
                    break;
                }
            }
    } catch (SearchAbort &) {
    }
    result.nodes = solver.nodes;
    result.ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return result;
}
} // namespace pencil
