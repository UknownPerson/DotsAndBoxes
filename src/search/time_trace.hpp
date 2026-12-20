#pragma once
#include <array>
#include <string>
#include <vector>
namespace pencil {
struct RootSnapshot {
    double fraction = 0, elapsed_ms = 0;
    bool on_time = false;
    int first = -1, second = -1;
    uint64_t root_visits = 0, first_visits = 0, second_visits = 0;
    double first_value = 0, second_value = 0, prior_coverage = 0;
    uint64_t expansions = 0, inferences = 0, proof_nodes = 0, solved_revisits = 0, rebuilds = 0;
    std::array<uint64_t, 60> visits{};
    std::array<double, 60> values{};
    std::array<float, 60> priors{};
    std::array<int, 60> proofs{};
};
inline bool stable_stop(const std::vector<RootSnapshot> &snapshots, int budget_ms, int safe) {
    if (budget_ms < 250 || safe < 5 || snapshots.size() < 3)
        return false;
    const auto &a = snapshots[0];
    const auto &b = snapshots[1];
    const auto &c = snapshots[2];
    return a.on_time && b.on_time && c.on_time && a.fraction == .25 && b.fraction == .375 &&
           c.fraction == .5 && a.first == b.first && b.first == c.first && c.first >= 0 &&
           c.rebuilds == 0 && c.root_visits >= 1024 && c.first_visits >= 4 * c.second_visits &&
           c.first_value - c.second_value >= .10 && c.prior_coverage >= .95 && c.proofs[c.first] != -1 &&
           std::abs(c.first_value) > .25;
}
} // namespace pencil
