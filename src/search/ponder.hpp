#pragma once
#include "exact.hpp"
#include <thread>

namespace pencil {

struct PonderStats {
    bool started = false, auxiliary_started = false, failed = false, auxiliary_failed = false;
    int drawn = 0;
    uint64_t nodes = 0, auxiliary_nodes = 0;
    double join_ms = 0;
};

// Between responses and the next input line, each worker has exclusive use
// of its existing solver. This object must be destroyed before the engine.
class Ponder {
    const Geometry &g;
    std::atomic<bool> stop{false};
    std::thread primary, auxiliary;
    PonderStats stats;

    template <class Work>
    void launch(std::thread &thread, ExactSolver &solver, bool &started, bool &failed, uint64_t &nodes,
                Work work) noexcept {
        try {
            thread = std::thread([this, &solver, &failed, &nodes, work] {
                const auto previous_nodes = solver.nodes;
                const auto until = Clock::time_point::max();
                solver.budget(until, 0, &stop);
                try {
                    if (!stop.load(std::memory_order_relaxed))
                        work(solver, until, nodes);
                } catch (const SearchAbort &) {
                } catch (...) {
                    // The solver publishes bounds only after a subtree returns. A failed
                    // save validates before replacing an entry, so prior writes stay valid.
                    failed = true;
                }
                nodes += solver.nodes;
                solver.budget(until);
                solver.nodes = previous_nodes;
            });
            started = true;
        } catch (...) {
            failed = true;
        }
    }

  public:
    explicit Ponder(const Geometry &geometry) : g(geometry) {}
    ~Ponder() { finish(); }

    // Caller has already joined the preceding workers and flushed its response.
    void start(State state, ExactSolver &proof, ExactSolver *assistant, int from) noexcept {
        const int drawn = pc(state.mask);
        if (drawn < from || (state.mask & ~g.full) || state.mask == g.full || state.terminal() ||
            state.own < 0 || state.other < 0 || state.own + state.other != g.completed(state.mask))
            return;
        stats.drawn = drawn;
        stop.store(false, std::memory_order_relaxed);
        const int d = state.own - state.other;
        if (assistant)
            assistant->mixed = proof.mixed;
        launch(primary, proof, stats.started, stats.failed, stats.nodes,
               [this, state, d](ExactSolver &solver, Clock::time_point until, uint64_t &nodes) {
                   solver.search(state.mask, -d, 1 - d);
                   if (stop.load(std::memory_order_relaxed))
                       return;
                   // After deciding the winner, improve the root bounds for margin search.
                   nodes += solver.nodes;
                   solver.budget(until, 0, &stop);
                   solver.search(state.mask, -26, 26);
               });
        if (!assistant)
            return;
        launch(auxiliary, *assistant, stats.auxiliary_started, stats.auxiliary_failed,
               stats.auxiliary_nodes,
               [this, state, d](ExactSolver &solver, Clock::time_point until, uint64_t &nodes) {
                   // The opponent can choose any edge. Spread the second table across
                   // unresolved children instead of duplicating the primary root search.
                   Mask pending = g.full & ~state.mask;
                   for (uint64_t quota = 2048; pending && !stop.load(std::memory_order_relaxed);
                        quota = std::min(quota * 4, uint64_t(1) << 30)) {
                       for (Mask todo = pending; todo && !stop.load(std::memory_order_relaxed);
                            todo &= todo - 1) {
                           const int e = bit(todo), q = g.gain(state.mask, e);
                           const Mask move = Mask(1) << e, child = state.mask | move;
                           nodes += solver.nodes;
                           solver.budget(until, quota, &stop);
                           try {
                               if (q)
                                   solver.search(child, -d - q, 1 - d - q);
                               else
                                   solver.search(child, d - 1, d);
                               pending &= ~move;
                           } catch (const SearchAbort &) {
                           }
                       }
                   }
               });
    }

    PonderStats finish() noexcept {
        if (primary.joinable() || auxiliary.joinable()) {
            const auto begin = Clock::now();
            stop.store(true, std::memory_order_relaxed);
            if (primary.joinable())
                primary.join();
            if (auxiliary.joinable())
                auxiliary.join();
            stats.join_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        }
        const auto result = stats;
        stats = {};
        return result;
    }
};

} // namespace pencil
