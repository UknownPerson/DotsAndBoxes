#pragma once
#include "../model/interface.hpp"
#include "../game/features.hpp"
#include "time_management.hpp"
#include <memory>
#include <mutex>
#include "position_proof.hpp"
#ifdef PENCIL_D4_NEURAL_CACHE
#include "symmetry.hpp"
#endif
#include "time_trace.hpp"
#include <thread>
#include <future>
#include <condition_variable>
#ifndef PENCIL_PUCT_CP
#define PENCIL_PUCT_CP 1.6
#endif
#ifndef PENCIL_FPU_REDUCTION
#define PENCIL_FPU_REDUCTION 0.2
#endif
#ifndef PENCIL_SAFE_PROOF_DIVISOR
#define PENCIL_SAFE_PROOF_DIVISOR 20
#endif
namespace pencil {
template <class Evaluator> struct LeafWorker {
    const Evaluator &network;
    const Geometry &geometry;
    std::mutex mutex;
    std::condition_variable wake;
    bool quit = false, ready = false;
    double feature_ms = 0, inference_ms = 0;
    std::packaged_task<Prediction()> job;
    std::thread thread;
    LeafWorker(const Evaluator &n, const Geometry &g)
        : network(n), geometry(g), thread([this] {
              for (;;) {
                  std::packaged_task<Prediction()> task;
                  {
                      std::unique_lock<std::mutex> lock(mutex);
                      wake.wait(lock, [this] { return quit || ready; });
                      if (quit && !ready)
                          return;
                      task = std::move(job);
                      ready = false;
                  }
                  task();
              }
          }) {}
    ~LeafWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            quit = true;
        }
        wake.notify_one();
        if (thread.joinable())
            thread.join();
    }
    std::future<Prediction> submit(State s) {
        std::packaged_task<Prediction()> task([this, s] {
            auto start = Clock::now();
            Features f(geometry, s);
            auto middle = Clock::now();
            auto p = network.predict(f);
            auto end = Clock::now();
            feature_ms += std::chrono::duration<double, std::milli>(middle - start).count();
            inference_ms += std::chrono::duration<double, std::milli>(end - middle).count();
            return p;
        });
        auto result = task.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex);
            job = std::move(task);
            ready = true;
        }
        wake.notify_one();
        return result;
    }
};
struct JoinedAuxiliaryProof {
    std::atomic<bool> &stop;
    std::thread thread;
    explicit JoinedAuxiliaryProof(std::atomic<bool> &s) : stop(s) {}
    void join() {
        if (thread.joinable())
            thread.join();
    }
    ~JoinedAuxiliaryProof() {
        stop.store(true);
        join();
    }
};
struct DeepSample {
    State state;
    int visits = 0, depth = 0, root_move = -1;
};
struct SearchResult {
    bool auxiliary_started = false, auxiliary_failed = false;
    uint64_t auxiliary_nodes = 0, auxiliary_completed_proofs = 0, auxiliary_novel_proofs = 0;
    double auxiliary_wall_ms = 0, auxiliary_join_ms = 0;
    uint64_t cached_bound_checks = 0, cached_bound_wins = 0, cached_bound_losses = 0;
    uint64_t local_proof_attempts = 0, local_proof_nodes = 0, local_proof_win = 0, local_proof_loss = 0,
             local_proof_unknown = 0, local_proof_quota_skip = 0;
    double local_proof_ms = 0, local_proof_overshoot_ms = 0;
    Mask tree_proven_losing = 0;
    uint64_t proof_slices = 0, proof_quota_aborts = 0;
    bool proof_rotated = false;
    int position_proof_status = 0;
    uint64_t position_proof_nodes = 0;
    int move = -1;
    std::array<float, 60> policy{}, root_priors{};
    std::array<uint64_t, 60> root_visits{}, proof_root_nodes{};
    std::array<double, 60> proof_root_ms{};
    std::array<int, 60> proof_root_status{}, root_rank{};
    float value = 0;
    bool exact = false, proven_win = false, unique_exact = true;
    int margin = 0;
    Mask proven_losing = 0;
    uint64_t network_evaluations = 0, expanded_nodes = 0, simulations = 0, unique = 0, proof_nodes = 0,
             rebuilds = 0, neural_hits = 0, exact_hits = 0, solved_revisits = 0,
             discarded_tree_visits = 0;
    double elapsed_ms = 0, feature_ms = 0, inference_ms = 0, proof_wall_ms = 0, worker_feature_ms = 0,
           worker_inference_ms = 0;
    std::vector<DeepSample> deep_samples;
    std::vector<RootSnapshot> snapshots;
    std::string stop_reason = "budget";
    double first_solver_proof_ms = -1, all_losing_ms = -1, stop_requested_ms = 0, extra_margin_ms = 0;
    uint64_t extra_margin_nodes = 0;
};
template <class Evaluator, class Solver = ExactSolver> struct SearchEngine {
    // Opt-in diagnostic collection; never used by ordinary search or its RNG.
    bool capture_network = false;
    std::vector<State> network_states;
    uint64_t cached_bound_checks = 0, cached_bound_wins = 0, cached_bound_losses = 0;
    int proof_extension = 0;
    Mask root_tree_losers = 0;
    Clock::time_point root_deadline;
    std::atomic<bool> *root_cancel = nullptr;
    double local_quota_ms = 0, local_used_ms = 0, local_overshoot_ms = 0;
    uint64_t local_attempts = 0, local_nodes = 0, local_wins = 0, local_losses = 0, local_unknown = 0,
             local_skip = 0;
    bool leaf_proof(int id, float &value) {
        if (proof_extension == 1 && workers == 1 && id != 0) {
            cached_bound_checks++;
            const auto &s = nodes[id].state;
            auto b = proof.bounds(s.mask);
            int d = s.own - s.other;
            if (d + b.lower > 0 || d + b.upper <= 0) {
                value = d + b.lower > 0 ? 1 : -1;
                nodes[id].terminal = true;
                nodes[id].solved = value;
                if (value > 0)
                    cached_bound_wins++;
                else
                    cached_bound_losses++;
                return true;
            }
            return false;
        }

        if (proof_extension != 2 || id == 0 || 60 - pc(nodes[id].state.mask) > 40)
            return false;
        if (local_quota_ms - local_used_ms < 3 ||
            Clock::now() + std::chrono::milliseconds(1) >= root_deadline) {
            local_skip++;
            return false;
        }
        auto start = Clock::now(), until = std::min(root_deadline - std::chrono::milliseconds(1),
                                                    start + std::chrono::milliseconds(2));
        local_attempts++;
        State s = nodes[id].state;
        int d = s.own - s.other;
        bool known = false;
        uint64_t previous = proof.nodes;
        auto bounds = proof.bounds(s.mask);
        if (d + bounds.lower > 0) {
            known = true;
            value = 1;
        } else if (d + bounds.upper <= 0) {
            known = true;
            value = -1;
        } else {
            proof.budget(until, 0, root_cancel);
            try {
                int v = proof.search(s.mask, -d, 1 - d);
                known = true;
                value = d + v > 0 ? 1 : -1;
            } catch (SearchAbort &) {
            }
            local_nodes += proof.nodes;
            proof.nodes += previous;
        }
        double spent = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        local_used_ms += spent;
        local_overshoot_ms += std::max(0., spent - 2.);
        if (known) {
            nodes[id].terminal = true;
            nodes[id].solved = value;
            if (value > 0)
                local_wins++;
            else
                local_losses++;
        } else
            local_unknown++;
        return known;
    }
    const Geometry &g;
    Evaluator network;
    Solver proof;
    std::mt19937 rng{20261001};
    int early_proof_policy = 0, early_proof_budget_ms = 0;
    int workers = 1;
    bool proof_mcts_order = false, proof_position_first = false;
    bool idle_core_leaves = false;
    bool parallel_leaves = false, round_proof = false, proof_round_robin = false, long_quarter = false,
         adaptive_time = false, time_trace = false;
    size_t max_nodes = 100000, max_arcs = 1500000, max_expanded = 400000;
    struct Node {
        State state;
        int first = -1, count = 0, visits = 0;
        double sum = 0;
        bool terminal = false;
        float solved = 0;
        int solved_move = -1;
    };
    struct Arc {
        int edge, child = -1, visits = 0;
        float prior;
        double sum = 0;
    };
    std::vector<Node> nodes;
    std::vector<Arc> arcs;
    struct DagKey {
        Mask mask;
        int own;
        bool operator==(const DagKey &o) const { return mask == o.mask && own == o.own; }
    };
    struct DagHash {
        size_t operator()(const DagKey &k) const {
            return cache_mix(k.mask * 11400714819323198485ull + uint64_t(k.own) * 1099511628211ull);
        }
    };
    std::unordered_map<DagKey, int, DagHash> dag;
    int dag_node(State s) {
        auto key = DagKey{s.mask, s.own};
        auto hit = dag.find(key);
        if (hit != dag.end())
            return hit->second;
        int id = int(nodes.size());
        nodes.push_back({s});
        dag.emplace(key, id);
        return id;
    }
    // Memory-bounded search: when the tree is full, keep its heavily visited part instead of starting
    // over (a deterministic search that restarts mostly repeats itself). Children below the visit
    // threshold are dropped; their arc statistics stay, so selection is unchanged and they are expanded
    // again on demand. Compaction is in place. Returns false when too little space could be freed.
    bool tree_prune = false;
    bool prune_tree() {
        // Smallest visit threshold whose expanded nodes fit in half of the node and arc pools.
        std::vector<std::pair<int, int>> open_sizes;
        for (size_t i = 1; i < nodes.size(); i++)
            if (nodes[i].first >= 0 && !nodes[i].terminal)
                open_sizes.push_back({nodes[i].visits, nodes[i].count});
        std::sort(open_sizes.begin(), open_sizes.end(),
                  [](const auto &a, const auto &b) { return a.first > b.first; });
        size_t arc_total = nodes[0].count, node_total = 1;
        int threshold = 0;
        for (const auto &n : open_sizes) {
            arc_total += n.second;
            node_total++;
            if (arc_total > max_arcs / 2 || node_total > max_nodes / 2) {
                threshold = n.first;
                break;
            }
        }
        std::vector<char> keep;
        std::vector<int> stack;
        for (;;) {
            keep.assign(nodes.size(), 0);
            keep[0] = 1;
            size_t kept = 1;
            stack.assign(1, 0);
            while (!stack.empty()) {
                int id = stack.back();
                stack.pop_back();
                for (int i = nodes[id].first; i < nodes[id].first + nodes[id].count; i++) {
                    auto &a = arcs[i];
                    if (a.child < 0)
                        continue;
                    const Node &c = nodes[a.child];
                    const bool open = c.first >= 0 && !c.terminal && c.visits > threshold;
                    if (!open && !(c.terminal && a.visits > threshold)) {
                        a.child = -1;
                        continue;
                    }
                    if (!keep[a.child]) {
                        keep[a.child] = 1;
                        kept++;
                        if (open)
                            stack.push_back(a.child);
                    }
                }
            }
            // Terminal children count against the node pool too; raising the threshold only drops more.
            if (kept <= max_nodes * 5 / 8 || threshold >= nodes[0].visits)
                break;
            threshold = 2 * threshold + 1;
        }
        std::vector<int> remap(nodes.size(), -1), blocks;
        size_t used = 0;
        for (size_t i = 0; i < nodes.size(); i++) {
            if (!keep[i])
                continue;
            Node node = nodes[i];
            if (i && node.terminal) {
                node.first = -1;
                node.count = 0;
            }
            remap[i] = int(used);
            if (node.first >= 0)
                blocks.push_back(int(used));
            nodes[used++] = node;
        }
        nodes.erase(nodes.begin() + used, nodes.end());
        std::sort(blocks.begin(), blocks.end(),
                  [&](int a, int b) { return nodes[a].first < nodes[b].first; });
        size_t write = 0;
        for (int id : blocks) {
            const int first = nodes[id].first, count = nodes[id].count;
            if (size_t(first) != write)
                std::copy(arcs.begin() + first, arcs.begin() + first + count, arcs.begin() + write);
            nodes[id].first = int(write);
            write += count;
        }
        arcs.erase(arcs.begin() + write, arcs.end());
        for (auto &a : arcs)
            if (a.child >= 0)
                a.child = remap[a.child];
        dag.clear();
        for (size_t i = 0; i < nodes.size(); i++)
            dag.emplace(DagKey{nodes[i].state.mask, nodes[i].state.own}, int(i));
        return nodes.size() < max_nodes * 3 / 4 && arcs.size() < max_arcs * 3 / 4;
    }

#ifdef PENCIL_OPENING_CONTINUATION
    struct OpeningContinuation {
        State state;
        int visits = 0;
        std::array<float, 60> policy{};
    };
    std::vector<OpeningContinuation> opening_continuations;

    void warm_opening_root(State state) {
        for (const auto &item : opening_continuations) {
            if (item.state.mask != state.mask || item.state.own != state.own ||
                item.state.other != state.other)
                continue;
            for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; i++) {
                auto &arc = arcs[i];
                arc.prior = .65f * arc.prior + .35f * item.policy[arc.edge];
            }
            return;
        }
    }

    void save_opening_replies(State state, int move) {
        opening_continuations.clear();
        if (pc(state.mask) >= 14 || move < 0 || g.gain(state.mask, move) || nodes[0].first < 0)
            return;
        for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; i++) {
            const auto &chosen = arcs[i];
            if (chosen.edge != move || chosen.child < 0)
                continue;
            const auto &opponent = nodes[chosen.child];
            if (opponent.first < 0)
                return;
            for (int j = opponent.first; j < opponent.first + opponent.count; j++) {
                const auto &reply = arcs[j];
                if (reply.child < 0 || g.gain(opponent.state.mask, reply.edge))
                    continue;
                const auto &next = nodes[reply.child];
                if (next.first < 0 || next.terminal)
                    continue;
                OpeningContinuation item;
                item.state = next.state;
                for (int k = next.first; k < next.first + next.count; k++)
                    item.visits += arcs[k].visits;
                if (item.visits < 64)
                    continue;
                for (int k = next.first; k < next.first + next.count; k++)
                    item.policy[arcs[k].edge] = float(arcs[k].visits) / item.visits;
                opening_continuations.push_back(item);
            }
            return;
        }
    }
#endif

    double unvisited_value(int id) const {
#ifdef PENCIL_FPU_PARENT
        const auto &n = nodes[id];
#ifdef PENCIL_RETAIN_ROOT_HISTORY
        if (id == 0) {
            auto visits = uint64_t(n.visits) + root_history_total;
            auto sum = n.sum + root_history_sum_total;
            return std::max(-1.0, std::min(1.0, visits ? sum / visits : 0.0) - PENCIL_FPU_REDUCTION);
        }
#endif
        return std::max(-1.0, std::min(1.0, n.visits ? n.sum / n.visits : 0.0) - PENCIL_FPU_REDUCTION);
#else
        (void)id;
        return 0;
#endif
    }
#ifdef PENCIL_RETAIN_ROOT_HISTORY
    std::array<uint64_t, 60> root_history_visits{};
    std::array<double, 60> root_history_sums{};
    uint64_t root_history_total = 0;
    double root_history_sum_total = 0;
    double history_selection_score(int id, const Arc &a) const {
        uint64_t count = a.visits + (id == 0 ? root_history_visits[a.edge] : 0);
        double sum = a.sum + (id == 0 ? root_history_sums[a.edge] : 0);
        double parent = nodes[id].visits + (id == 0 ? root_history_total : 0);
        return (count ? sum / count : unvisited_value(id)) +
               PENCIL_PUCT_CP * a.prior * std::sqrt(parent + 1) / (1 + count);
    }
#endif
    std::unique_ptr<LeafWorker<Evaluator>> leaf_worker;
    std::unordered_map<Mask, uint32_t> expanded;
    uint64_t network_evaluations = 0, expanded_nodes = 0, unique_expanded = 0, solved_revisits = 0;
    bool unique_exact = true;
    double feature_ms = 0, inference_ms = 0;
    struct Cached {
        Mask mask = 0;
        int own = -1, other = -1;
        std::string version;
        Prediction prediction;
    };
    std::vector<Cached> cache = std::vector<Cached>(16384);
    uint64_t cache_hits = 0;
    State neural_key(State s) const {
#ifdef PENCIL_D4_NEURAL_CACHE
        return d4_orientation(g, s).canonical;
#else
        return s;
#endif
    }
    Cached *cache_slot(State s) {
        s = neural_key(s);
        if (cache.empty())
            return nullptr;
        uint64_t hash =
            s.mask * 11400714819323198485ull + uint64_t(s.own * 37 + s.other) * 1099511628211ull;
        return &cache[cache_mix(hash) & (cache.size() - 1)];
    }
    bool cached(State s, Prediction &p) {
        auto *c = cache_slot(s);
        State key = neural_key(s);
        if (c && c->mask == key.mask && c->own == key.own && c->other == key.other &&
            c->version == network.version) {
#ifdef PENCIL_D4_NEURAL_CACHE
            p = d4_restore(g, d4_orientation(g, s), c->prediction);
#else
            p = c->prediction;
#endif
            cache_hits++;
            return true;
        }
        return false;
    }
    void remember(State s, const Prediction &p) {
        auto *c = cache_slot(s);
        if (c) {
            auto key = neural_key(s);
            auto stored = p;
#ifdef PENCIL_D4_NEURAL_CACHE
            auto o = d4_orientation(g, s);
            for (int e = 0; e < g.edges; e++)
                stored.logits[g.symmetry[o.to_canonical][e]] = p.logits[e];
#endif
            *c = {key.mask, key.own, key.other, network.version, stored};
        }
    }
    Prediction predict(State s) {
        Prediction hit;
        if (cached(s, hit))
            return hit;
        if (capture_network && network_states.size() < 4096)
            network_states.push_back(s);
        auto begin = Clock::now();
        State key = neural_key(s);
        Features f(g, key);
        auto middle = Clock::now();
        auto p = network.predict(f);
        network_evaluations++;
        auto end = Clock::now();
        feature_ms += std::chrono::duration<double, std::milli>(middle - begin).count();
        inference_ms += std::chrono::duration<double, std::milli>(end - middle).count();
#ifdef PENCIL_D4_NEURAL_CACHE
        p = d4_stabilize(g, key, p);
        if (auto *c = cache_slot(key))
            *c = {key.mask, key.own, key.other, network.version, p};
        return d4_restore(g, d4_orientation(g, s), p);
#else
        remember(s, p);
        return p;
#endif
    }
    bool auxiliary_proof = false, tournament_clock = false;
    std::unique_ptr<Solver> auxiliary_solver;
    void enable_auxiliary(bool enabled, int mib = 256) {
        auxiliary_proof = enabled;
        if (enabled && !auxiliary_solver) {
#ifdef PENCIL_SHARED_PROOF_TABLE
            // Both workers share the larger table: release a smaller primary table before
            // allocating it, so startup never holds both against the memory limit.
            if (size_t(mib) * 1024 * 1024 >= proof.table_size() * sizeof(typename Solver::Entry))
                proof.resize_table(1, false);
#endif
            auxiliary_solver = std::make_unique<Solver>(g, mib);
#ifdef PENCIL_SHARED_PROOF_TABLE
            if (auxiliary_solver->table_size() >= proof.table_size())
                proof.share_from(*auxiliary_solver);
            else
                auxiliary_solver->share_from(proof);
#endif
        }
        if (!enabled)
            auxiliary_solver.reset();
    }
    SearchEngine(const Geometry &geometry, int threads = 1)
        : g(geometry), proof(g, threads == 2 ? 64 : 32), workers(threads) {
        nodes.reserve(max_nodes);
        arcs.reserve(max_arcs);
    }
    static void validate_memory(size_t tree_scale, size_t proof_mib, size_t neural_entries) {
        if (tree_scale < 1 || tree_scale > 8 || proof_mib < 1 || proof_mib > 1024 ||
            neural_entries < 1 || neural_entries > (size_t(1) << 20) ||
            (neural_entries & (neural_entries - 1)))
            throw std::invalid_argument("invalid search memory configuration");
    }
    void configure_memory(size_t tree_scale, size_t proof_mib, size_t neural_entries,
                          bool retain = false) {
        if (!nodes.empty() || !arcs.empty())
            throw std::logic_error("memory configuration requires an unused engine");
        validate_memory(tree_scale, proof_mib, neural_entries);
        std::vector<Cached> new_cache(neural_entries);
        if (retain)
            for (const auto &entry : cache)
                if (entry.own >= 0 && entry.other >= 0 && entry.version == network.version) {
                    uint64_t hash = entry.mask * 11400714819323198485ull +
                                    uint64_t(entry.own * 37 + entry.other) * 1099511628211ull;
                    new_cache[cache_mix(hash) & (neural_entries - 1)] = entry;
                }
        // Grow the search DAG on demand. Most early positions never approach the
        // hard limits, so reserving the full Arc pool wastes committed memory.
        nodes.reserve(std::min<size_t>(8192, 100000 * tree_scale));
        arcs.reserve(std::min<size_t>(65536, 1500000 * tree_scale));
#ifdef PENCIL_SHARED_PROOF_TABLE
        if (!auxiliary_solver ||
            proof_mib > proof.table_size() * sizeof(typename Solver::Entry) / (1024 * 1024)) {
            proof.resize_table(int(proof_mib), retain);
            if (auxiliary_solver)
                auxiliary_solver->share_from(proof);
        }
#else
        proof.resize_table(int(proof_mib), retain);
#endif
        cache.swap(new_cache);
        cache_hits = 0;
        max_nodes = 100000 * tree_scale;
        max_arcs = 1500000 * tree_scale;
        max_expanded = 400000 * tree_scale;
    }
    float playout(State s) {
        if (s.terminal())
            return s.outcome();
        auto o = loony(g, s.mask);
        if (o.exact)
            return s.own - s.other + o.value > 0 ? 1 : -1;
        int best = -1000;
        std::array<int, 60> moves;
        int count = 0;
        for (int e = 0; e < 60; e++)
            if (!(s.mask >> e & 1)) {
                int score = 20 * g.gain(s.mask, e) - 5 * g.thirds(s.mask, e);
                if (score > best) {
                    best = score;
                    count = 0;
                }
                if (score == best)
                    moves[count++] = e;
            }
        if (!count)
            return s.outcome();
        int e = moves[rng() % count], q = g.gain(s.mask, e);
        s.apply(g, e);
        float v = playout(s);
        return q ? v : -v;
    }
    float estimated_leaf_value(State s, float neural) {
#ifdef PENCIL_VALUE_ROLLOUTS
        // Experimental stochastic estimates remain estimates, never proof flags.
        if (pc(s.mask) < 24) {
            float sum = 0;
            for (int i = 0; i < PENCIL_VALUE_ROLLOUTS; i++)
                sum += playout(s);
            return .5f * (neural + sum / PENCIL_VALUE_ROLLOUTS);
        }
#endif
        return neural;
    }
    float capacity_leaf_value(State s) {
        if (s.terminal())
            return s.outcome();
        auto o = loony(g, s.mask);
        if (o.exact)
            return s.own - s.other + o.value > 0 ? 1 : -1;
        return network.ready ? estimated_leaf_value(s, predict(s).win) : playout(s);
    }
    float expand(int id, const Prediction *provided = nullptr) {
        expanded_nodes++;
        State s = nodes[id].state;
        uint32_t score = uint32_t(1) << s.own;
        auto found = expanded.find(s.mask);
        if (found == expanded.end() && expanded.size() >= max_expanded)
            unique_exact = false;
        else {
            auto &seen = expanded[s.mask];
            if (!(seen & score)) {
                seen |= score;
                unique_expanded++;
            }
        }
        if (s.terminal()) {
            nodes[id].terminal = true;
            return nodes[id].solved = s.outcome();
        }
        auto o = loony(g, s.mask);
        if (o.exact) {
            nodes[id].terminal = true;
            return nodes[id].solved = s.own - s.other + o.value > 0 ? 1 : -1;
        }
        float strict;
        if (leaf_proof(id, strict))
            return strict;
        std::array<float, 60> logits;
        float value;
        if (network.ready) {
            auto p = provided ? *provided : predict(s);
            logits = p.logits;
            value = estimated_leaf_value(s, p.win);
        } else {
            for (int e = 0; e < 60; e++)
                logits[e] = 2 * g.gain(s.mask, e) - g.thirds(s.mask, e);
            value = playout(s);
        }
        int count = 60 - pc(s.mask);
        if (arcs.size() + count > max_arcs)
            return value;
        float maximum = -1e30f, total = 0;
        for (int e = 0; e < 60; e++)
            if (!(s.mask >> e & 1))
                maximum = std::max(maximum, logits[e]);
        for (int e = 0; e < 60; e++)
            if (!(s.mask >> e & 1))
                total += std::exp(logits[e] - maximum);
        nodes[id].first = arcs.size();
        nodes[id].count = count;
        for (int e = 0; e < 60; e++)
            if (!(s.mask >> e & 1))
                arcs.push_back({e, -1, 0, std::exp(logits[e] - maximum) / total, 0});
        return value;
    }
    // A child value is from the child-to-move perspective. A capture keeps the
    // same player; otherwise the value changes sign. Only terminal children
    // carry proofs, so an unexpanded or capacity-limited action remains unknown.
    bool propagate_solved(int id) {
        if (nodes[id].terminal || nodes[id].first < 0)
            return nodes[id].terminal;
        bool all_proved = true;
        for (int i = nodes[id].first; i < nodes[id].first + nodes[id].count; i++) {
            auto &a = arcs[i];
            if (a.child < 0 || !nodes[a.child].terminal) {
                all_proved = false;
                continue;
            }
            int q = g.gain(nodes[id].state.mask, a.edge);
            float value = q ? nodes[a.child].solved : -nodes[a.child].solved;
            if (id == 0 && proof_extension && value < 0)
                root_tree_losers |= Mask(1) << a.edge;
            if (value > 0) {
                nodes[id].solved = 1;
                nodes[id].solved_move = a.edge;
                nodes[id].terminal = true;
                return true;
            }
        }
        if (all_proved) {
            nodes[id].solved = -1;
            if (id != 0)
                nodes[id].terminal = true;
        }
        return nodes[id].terminal;
    }
    float simulate(int id, Mask avoid = 0) {
        if (nodes[id].terminal) {
            solved_revisits++;
            return nodes[id].solved;
        }
        if (nodes[id].first < 0) {
            float v = expand(id);
            nodes[id].visits++;
            nodes[id].sum += v;
            return v;
        }
        if ((g.full & ~nodes[id].state.mask & ~avoid) == 0)
            avoid = 0;
        int chosen = -1;
        double best = -1e30;
        for (int i = nodes[id].first; i < nodes[id].first + nodes[id].count; i++) {
            auto &a = arcs[i];
            if (avoid >> a.edge & 1)
                continue;
#ifdef PENCIL_RETAIN_ROOT_HISTORY
            double score = history_selection_score(id, a);
#else
            double q = a.visits ? a.sum / a.visits : unvisited_value(id);
            double score =
                q + PENCIL_PUCT_CP * a.prior * std::sqrt(nodes[id].visits + 1) / (1 + a.visits);
#endif
            if (score > best) {
                best = score;
                chosen = i;
            }
        }
        State s = nodes[id].state;
        int q = g.gain(s.mask, arcs[chosen].edge);
        s.apply(g, arcs[chosen].edge);
        float child;
        if (arcs[chosen].child < 0) {
            if (nodes.size() >= max_nodes)
                child = capacity_leaf_value(s);
            else {
                int next = dag_node(s);
                arcs[chosen].child = next;
                child = simulate(next);
            }
        } else
            child = simulate(arcs[chosen].child);
        float v = q ? child : -child;
        arcs[chosen].visits++;
        arcs[chosen].sum += v;
        nodes[id].visits++;
        nodes[id].sum += v;
        if (propagate_solved(id))
            return nodes[id].solved;
        return v;
    }
    struct LeafPath {
        int leaf = 0;
        std::vector<int> parents, edges;
    };
    LeafPath select_leaf(Mask avoid) {
        LeafPath p;
        while (!nodes[p.leaf].terminal && nodes[p.leaf].first >= 0) {
            int id = p.leaf, chosen = -1;
            double best = -1e30;
            if (!(g.full & ~nodes[id].state.mask & ~avoid))
                avoid = 0;
            for (int i = nodes[id].first; i < nodes[id].first + nodes[id].count; i++) {
                auto &a = arcs[i];
                if (id == 0 && (avoid >> a.edge & 1))
                    continue;
#ifdef PENCIL_RETAIN_ROOT_HISTORY
                double score = history_selection_score(id, a);
#else
                double q = a.visits ? a.sum / a.visits : unvisited_value(id);
                double score =
                    q + PENCIL_PUCT_CP * a.prior * std::sqrt(nodes[id].visits + 1) / (1 + a.visits);
#endif
                if (score > best) {
                    best = score;
                    chosen = i;
                }
            }
            p.parents.push_back(id);
            p.edges.push_back(chosen);
            nodes[id].visits++;
            nodes[id].sum -= 1;
            arcs[chosen].visits++;
            arcs[chosen].sum -= 1;
            if (arcs[chosen].child < 0) {
                State s = nodes[id].state;
                s.apply(g, arcs[chosen].edge);
                int child = dag_node(s);
                arcs[chosen].child = child;
            }
            p.leaf = arcs[chosen].child;
        }
        return p;
    }
    void finish_leaf(const LeafPath &p, const Prediction *prediction) {
        if (nodes[p.leaf].terminal)
            solved_revisits++;
        float v = nodes[p.leaf].terminal    ? nodes[p.leaf].solved
                  : nodes[p.leaf].first < 0 ? expand(p.leaf, prediction)
                  : prediction              ? prediction->win
                                            : predict(nodes[p.leaf].state).win;
        nodes[p.leaf].visits++;
        nodes[p.leaf].sum += v;
        for (int k = int(p.parents.size()) - 1; k >= 0; k--) {
            int id = p.parents[k], arc = p.edges[k];
            int q = g.gain(nodes[id].state.mask, arcs[arc].edge);
            if (!q)
                v = -v;
            nodes[id].sum += 1 + v;
            arcs[arc].sum += 1 + v;
            if (propagate_solved(id))
                v = nodes[id].solved;
        }
    }
    uint64_t parallel_step(Mask avoid) {
        if (nodes.size() + 120 >= max_nodes || arcs.size() + 120 >= max_arcs) {
            simulate(0, avoid);
            return 1;
        }
        auto a = select_leaf(avoid), b = select_leaf(avoid);
        State first = nodes[a.leaf].state, second = nodes[b.leaf].state;
        bool need_a = !first.terminal() && !loony(g, first.mask).exact,
             need_b = !second.terminal() && !loony(g, second.mask).exact;
        Prediction pa, pb;
        std::future<Prediction> pending;
        bool asynchronous = false;
        bool worker_hit = false;
#ifndef PENCIL_DISABLE_WORKER_CACHE
        if (need_a)
            worker_hit = cached(first, pa);
#endif
        if (need_a && !worker_hit) {
            pending = leaf_worker->submit(first);
            network_evaluations++;
            asynchronous = true;
        }
        bool shared_leaf = a.leaf == b.leaf && need_a && need_b;
        if (need_b && !shared_leaf)
            pb = predict(second);
        if (asynchronous) {
            pa = pending.get();
#ifndef PENCIL_DISABLE_WORKER_CACHE
            remember(first, pa);
#endif
        }
        if (shared_leaf)
            pb = pa;
        finish_leaf(a, need_a ? &pa : nullptr);
        finish_leaf(b, need_b ? &pb : nullptr);
        return 2;
    }
#ifdef PENCIL_TIME_MEASURE
    std::vector<int> measurement_checkpoints_ms;
    bool measurement_stop_on_proof = false;
#endif
    SearchResult search(State s, int ms, bool collect_deep = false, uint64_t simulation_limit = 0,
                        bool skip_root_proof = false, int table_proof_permil = -1,
                        Clock::time_point request_deadline = Clock::time_point::max(),
                        bool table_cached_loss = false) {
        cached_bound_checks = cached_bound_wins = cached_bound_losses = 0;
        root_tree_losers = 0;
        local_quota_ms = local_used_ms = local_overshoot_ms = 0;
        local_attempts = local_nodes = local_wins = local_losses = local_unknown = local_skip = 0;
        proof.mixed = proof_extension != 0;
        if (s.mask & ~g.full)
            throw std::invalid_argument("mask contains edges outside board");
        if (s.own < 0 || s.other < 0 || s.own > 25 || s.other > 25 ||
            s.own + s.other != g.completed(s.mask))
            throw std::invalid_argument("scores disagree with board");
        expanded.clear();
        network_evaluations = expanded_nodes = unique_expanded = solved_revisits = 0;
        unique_exact = true;
        feature_ms = inference_ms = 0;
        uint64_t old_hits = proof.hits, old_neural_hits = cache_hits;
        auto begin = Clock::now(),
             end = std::min(request_deadline, begin + std::chrono::milliseconds(ms));
        SearchResult result;
        std::atomic<bool> stop{false};
        std::atomic<int> winner{-1};
        std::atomic<Mask> losers{0};
        root_deadline = end;
        root_cancel = &stop;

#ifdef PENCIL_RETAIN_ROOT_HISTORY
        root_history_visits.fill(0);
        root_history_sums.fill(0);
        root_history_total = 0;
        root_history_sum_total = 0;
#endif
        if (s.terminal()) {
            nodes.clear();
            arcs.clear();
            dag.clear();
            result.stop_reason = "terminal";
            result.value = s.outcome();
            result.proven_win = result.value > 0;
            result.exact = s.mask == g.full;
            return result;
        }
        auto oracle = loony(g, s.mask);
        if (oracle.exact && oracle.move >= 0) {
            result.stop_reason = "loony_exact";
            result.move = oracle.move;
            result.policy[result.move] = 1;
            result.exact = true;
            result.margin = oracle.value;
            result.value = s.own - s.other + oracle.value > 0 ? 1 : -1;
            result.proven_win = result.value > 0;
            result.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            return result;
        }
#ifdef PENCIL_DIRECT_EARLY_POLICY
        if (g.edges == 60 && pc(s.mask) < 16 && network.ready) {
            auto prediction = predict(s);
            int best = -1;
            for (int e = 0; e < 60; e++)
                if (!(s.mask >> e & 1) && (best < 0 || prediction.logits[e] > prediction.logits[best]))
                    best = e;
            result.move = best;
            result.policy[best] = result.root_priors[best] = 1;
            result.unique_exact = false;
            result.value = prediction.win;
            result.stop_reason = "opening_policy_direct";
            result.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            return result;
        }
#endif
        nodes.clear();
        arcs.clear();
        dag.clear();
        dag_node(s);
        expand(0);
        int d = s.own - s.other;
        int root_free = 60 - pc(s.mask);
#ifdef PENCIL_OPENING_CONTINUATION
        if (pc(s.mask) < 16)
            warm_opening_root(s);
#endif
        std::vector<std::pair<float, int>> ranked;
        int safe = 0;
        for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; i++) {
            auto &a = arcs[i];
            ranked.push_back({-a.prior, a.edge});
            safe += !g.gain(s.mask, a.edge) && !g.thirds(s.mask, a.edge);
        }
        std::sort(ranked.begin(), ranked.end());
        std::vector<int> order;
        for (auto p : ranked)
            order.push_back(p.second);
        double proof_wall = 0;
#ifdef PENCIL_EARLY_PROGRAM
        if (!skip_root_proof && !simulation_limit && !proof_mcts_order && network.ready) {
            std::array<float, 60> proof_logits;
            if (network.root_proof_logits(g, s, proof_logits))
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    return proof_logits[a] != proof_logits[b] ? proof_logits[a] > proof_logits[b]
                                                              : a < b;
                });
        }
#endif
        if (proof_mcts_order && !skip_root_proof && !simulation_limit && workers == 1) {
            auto rank_end =
                std::min(end, begin + std::chrono::milliseconds(std::min(200, std::max(1, ms / 20))));
            while (Clock::now() < rank_end && !nodes[0].terminal) {
                simulate(0, root_tree_losers);
                result.simulations++;
            }
            std::array<int, 60> rank_visits{};
            std::array<float, 60> rank_prior{};
            for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; i++) {
                auto &a = arcs[i];
                rank_visits[a.edge] = a.visits;
                rank_prior[a.edge] = a.prior;
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return rank_visits[a] != rank_visits[b] ? rank_visits[a] > rank_visits[b]
                       : rank_prior[a] != rank_prior[b] ? rank_prior[a] > rank_prior[b]
                                                        : a < b;
            });
        }
        const Mask legal_root = g.full & ~s.mask;
        const bool table_loss_margin = table_proof_permil >= 0 && workers == 1 && !simulation_limit;
        // Keep time inside the request window for a margin search if proof finishes at its cap.
        auto proof_deadline = end;
#ifdef PENCIL_TIME_CANDIDATE_A
        if (table_loss_margin && !skip_root_proof && !table_cached_loss)
            proof_deadline = std::max(begin, end - std::chrono::milliseconds(std::min(2000, ms / 2)));
#endif
        std::atomic<int64_t> first_solver_proof_ns{std::numeric_limits<int64_t>::max()};
        auto record_proof = [&] {
            const auto now =
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
            auto previous = first_solver_proof_ns.load(std::memory_order_relaxed);
            while (now < previous && !first_solver_proof_ns.compare_exchange_weak(
                                         previous, now, std::memory_order_relaxed)) {
            }
        };
        auto mark_losing = [&](Mask edges) {
            const Mask previous = losers.fetch_or(edges);
            if (((previous | edges) & legal_root) == legal_root) {
                record_proof();
                if (table_proof_permil >= 0)
                    stop.store(true, std::memory_order_relaxed);
            }
            return previous;
        };
        if (table_loss_margin && table_cached_loss)
            mark_losing(legal_root);
        // The worker receives immutable root moves and owns its solver, not the tree.
        const bool rotate_proof =
            (workers == 2 && round_proof) || (workers == 1 && proof_round_robin && ms >= 1000);
        result.proof_rotated = rotate_proof;
        auto prove = [&, order](Clock::time_point until) {
            auto proof_begin = Clock::now();
            uint64_t total_nodes = 0, quota = rotate_proof ? 2048 : 0;
            if (proof_position_first && workers == 1 && !auxiliary_proof && g.edges - root_free >= 16 &&
                g.edges - root_free <= 23 && Clock::now() < until) {
                auto position = prove_position_first(g, proof, s, order, until, &stop);
                result.position_proof_status = position.status;
                result.position_proof_nodes = position.nodes;
                total_nodes += position.nodes;
                if (position.status < 0)
                    mark_losing(legal_root);
                else if (position.move >= 0) {
                    winner = position.move;
                    record_proof();
                    result.proof_root_status[position.move] = 1;
                }
            }
            bool again = true;
            while (again && Clock::now() < until && !stop.load() && winner < 0) {
                again = false;
                for (int e : order) {
                    if (losers.load() >> e & 1)
                        continue;
                    if (Clock::now() >= until || stop.load() || winner >= 0)
                        break;
                    auto action_begin = Clock::now();
                    result.proof_slices++;
                    proof.budget(until, quota, &stop);
                    try {
                        int q = g.gain(s.mask, e);
                        Mask m = s.mask | (Mask(1) << e);
                        int v = q ? proof.search(m, -d - q, 1 - d - q) : proof.search(m, d - 1, d);
                        bool win = q ? v >= 1 - d - q : v <= d - 1;
                        result.proof_root_status[e] = win ? 1 : -1;
                        if (win) {
                            winner = e;
                            record_proof();
                        } else
                            mark_losing(Mask(1) << e);
                    } catch (SearchAbort &) {
                        if (rotate_proof)
                            again = true;
                        if (quota && proof.nodes > quota)
                            result.proof_quota_aborts++;
                    }
                    total_nodes += proof.nodes;
                    result.proof_root_nodes[e] += proof.nodes;
                    result.proof_root_ms[e] +=
                        std::chrono::duration<double, std::milli>(Clock::now() - action_begin).count();
                    if (!quota && again == false && Clock::now() >= until)
                        break;
                }
                if (quota)
                    quota = std::min<uint64_t>(quota * 4, uint64_t(1) << 30);
            }
            proof.nodes = total_nodes;
            proof_wall = std::chrono::duration<double, std::milli>(Clock::now() - proof_begin).count();
        };
        struct AuxiliaryOutcome {
            uint64_t nodes = 0, completed = 0, novel = 0;
            double wall_ms = 0;
            bool failed = false;
        } auxiliary_outcome;
        JoinedAuxiliaryProof auxiliary_task(stop);
        if (auxiliary_proof && auxiliary_solver && !simulation_limit && !skip_root_proof &&
            !table_cached_loss && order.size() > 1 &&
            (table_proof_permil < 0 || Clock::now() < proof_deadline)) {
            auxiliary_solver->mixed = proof.mixed;
            auto auxiliary_order = order;
            std::rotate(auxiliary_order.begin(), auxiliary_order.begin() + 1, auxiliary_order.end());
            try {
                auxiliary_task.thread = std::thread([&, auxiliary_order] {
                    auto started = Clock::now();
                    auto &solver = *auxiliary_solver;
                    uint64_t quota = 2048;
                    try {
                        auto position =
                            prove_position_first(g, solver, s, auxiliary_order, proof_deadline, &stop);
                        auxiliary_outcome.nodes += position.nodes;
                        if (position.status < 0) {
                            Mask legal = g.full & ~s.mask;
                            Mask previous = mark_losing(legal);
                            auxiliary_outcome.completed++;
                            if ((previous & legal) != legal)
                                auxiliary_outcome.novel++;
                        } else if (position.move >= 0) {
                            auxiliary_outcome.completed++;
                            int expected = -1;
                            if (winner.compare_exchange_strong(expected, position.move)) {
                                record_proof();
                                auxiliary_outcome.novel++;
                                stop.store(true);
                            }
                        }
                        while (Clock::now() < proof_deadline && !stop.load() && winner.load() < 0) {
                            bool unknown = false;
                            for (int e : auxiliary_order) {
                                if (Clock::now() >= proof_deadline || stop.load() || winner.load() >= 0)
                                    break;
                                if (losers.load() >> e & 1)
                                    continue;
                                solver.budget(proof_deadline, quota, &stop);
                                try {
                                    int q = g.gain(s.mask, e);
                                    Mask m = s.mask | (Mask(1) << e);
                                    int v = q ? solver.search(m, -d - q, 1 - d - q)
                                              : solver.search(m, d - 1, d);
                                    bool win = q ? v >= 1 - d - q : v <= d - 1;
                                    auxiliary_outcome.completed++;
                                    if (win) {
                                        int expected = -1;
                                        if (winner.compare_exchange_strong(expected, e)) {
                                            record_proof();
                                            auxiliary_outcome.novel++;
                                            stop.store(true);
                                        }
                                    } else {
                                        Mask bit = Mask(1) << e;
                                        if (!(mark_losing(bit) & bit))
                                            auxiliary_outcome.novel++;
                                    }
                                } catch (SearchAbort &) {
                                    unknown = true;
                                }
                                auxiliary_outcome.nodes += solver.nodes;
                            }
                            if (!unknown)
                                break;
                            quota = std::min<uint64_t>(quota * 4, uint64_t(1) << 30);
                        }
                    } catch (...) {
                        auxiliary_outcome.failed = true;
                    }
                    auxiliary_outcome.wall_ms =
                        std::chrono::duration<double, std::milli>(Clock::now() - started).count();
                });
                result.auxiliary_started = true;
            } catch (const std::system_error &) {
                result.auxiliary_failed = true;
            }
        }
        auto probe_end =
            begin +
            std::chrono::milliseconds(
                early_proof_budget_ms ? std::min(early_proof_budget_ms, concentrated_proof_budget(ms))
                : (tournament_clock || auxiliary_proof) && g.edges - root_free >= 16 &&
                        g.edges - root_free <= 23 && ms >= 300000
                    ? concentrated_proof_budget(ms)
                : root_free == 42 ? std::min(200000, std::max(1, 2 * ms / 3))
                                  : std::max(1, ms / (safe < 4 ? 4
                                                               : (long_quarter && ms >= 5000 &&
                                                                          PENCIL_SAFE_PROOF_DIVISOR == 20
                                                                      ? 4
                                                                      : PENCIL_SAFE_PROOF_DIVISOR))));
        if (table_proof_permil >= 0)
            probe_end = std::min(proof_deadline,
                                 begin + std::chrono::milliseconds(ms * table_proof_permil / 1000));
        std::thread worker;
        bool leaf_mode = network.ready &&
                         ((!skip_root_proof && parallel_leaves && workers == 2) ||
                          (skip_root_proof && idle_core_leaves && auxiliary_proof && !simulation_limit));
        if (leaf_mode) {
            try {
                leaf_worker = std::make_unique<LeafWorker<Evaluator>>(network, g);
            } catch (const std::system_error &) {
                leaf_mode = false;
            }
        }
        if (!skip_root_proof && !table_cached_loss) {
            if (workers == 2 && !leaf_mode) {
                try {
                    worker = std::thread(prove, end);
                } catch (const std::system_error &) {
                    workers = 1;
                    prove(probe_end);
                }
            } else
                prove(probe_end);
        }
        if (proof_extension == 2 && table_proof_permil < 0)
            local_quota_ms =
                .20 *
                std::max(0., std::chrono::duration<double, std::milli>(end - Clock::now()).count());
        std::array<uint64_t, 60> visits{};
        std::array<double, 60> sums{};
        bool margin_attempted = false, margin_complete = false, stability_checked = false;
        int margin_move = -1, exact_margin = 0;
        size_t snapshot_index = 0;
        const std::array<double, 4> fractions{{.25, .375, .5, .75}};
        auto elapsed = [&] {
            return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        };
        auto snapshot = [&](double fraction) {
            RootSnapshot out;
            out.fraction = fraction;
            out.elapsed_ms = elapsed();
            out.on_time = out.elapsed_ms <= ms * fraction + std::max(2., ms * .01);
            out.rebuilds = result.rebuilds;
            out.expansions = expanded_nodes;
            out.inferences = network_evaluations;
            out.proof_nodes = workers == 1 ? proof.nodes : 0;
            out.solved_revisits = solved_revisits;
            Mask losing = losers.load() | root_tree_losers;
            for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; i++) {
                const auto &a = arcs[i];
                int e = a.edge;
                out.visits[e] = visits[e] + a.visits;
                out.values[e] = out.visits[e] ? (sums[e] + a.sum) / out.visits[e] : 0;
                out.priors[e] = a.prior;
                out.root_visits += out.visits[e];
                int status = 0;
                if (a.child >= 0 && nodes[a.child].terminal)
                    status = (g.gain(s.mask, e) ? nodes[a.child].solved : -nodes[a.child].solved) > 0
                                 ? 1
                                 : -1;
                if (losing >> e & 1)
                    status = -1;
                if (winner.load() == e)
                    status = 1;
                out.proofs[e] = status;
            }
            Mask eligible = g.full & ~s.mask & ~losing;
            if (!eligible)
                eligible = g.full & ~s.mask;
            for (int e = 0; e < 60; e++)
                if (eligible >> e & 1) {
                    if (out.first < 0 || out.visits[e] > out.visits[out.first]) {
                        out.second = out.first;
                        out.first = e;
                    } else if (out.second < 0 || out.visits[e] > out.visits[out.second])
                        out.second = e;
                }
            if (out.first >= 0) {
                out.first_visits = out.visits[out.first];
                out.first_value = out.values[out.first];
            }
            if (out.second >= 0) {
                out.second_visits = out.visits[out.second];
                out.second_value = out.values[out.second];
            }
            for (int e = 0; e < 60; e++)
                if (out.visits[e] || out.proofs[e])
                    out.prior_coverage += out.priors[e];
            return out;
        };
#ifdef PENCIL_TIME_MEASURE
        size_t measurement_index = 0;
        auto inspect_measurement = [&] {
            while (measurement_index < measurement_checkpoints_ms.size() &&
                   elapsed() >= measurement_checkpoints_ms[measurement_index]) {
                auto point = snapshot(double(measurement_checkpoints_ms[measurement_index++]) / ms);
                Mask eligible = g.full & ~s.mask & ~(losers.load() | root_tree_losers);
                if (!eligible)
                    eligible = g.full & ~s.mask;
                point.first = -1;
                for (int e = 0; e < 60; e++)
                    if (eligible >> e & 1) {
                        const int best = point.first;
                        if (best < 0 || point.visits[e] > point.visits[best] ||
                            (point.visits[e] == point.visits[best] &&
                             point.priors[e] > point.priors[best]))
                            point.first = e;
                    }
                if (nodes[0].terminal && nodes[0].solved > 0)
                    point.first = nodes[0].solved_move;
                result.snapshots.push_back(std::move(point));
            }
        };
#endif
        auto inspect_time = [&] {
            if (simulation_limit || workers != 1)
                return;
            const Mask legal = g.full & ~s.mask;
            bool all_losing =
                ((losers.load() | root_tree_losers) & legal) == legal || nodes[0].solved < 0;
            if (all_losing && result.all_losing_ms < 0)
                result.all_losing_ms = elapsed();
#ifdef PENCIL_TIME_CANDIDATE_A
            if ((adaptive_time || table_loss_margin) && all_losing && !margin_attempted) {
                const auto attempt_begin = Clock::now();
                if (table_loss_margin && attempt_begin >= end)
                    return;
                margin_attempted = true;
                const double remaining_ms =
                    std::max(0., std::chrono::duration<double, std::milli>(end - attempt_begin).count());
                const int attempt_ms =
                    table_loss_margin ? 2000 : std::max(1, std::min(2000, int(remaining_ms * .10)));
                const uint64_t previous = proof.nodes;
                proof.budget(std::min(end, attempt_begin + std::chrono::milliseconds(attempt_ms)));
                try {
                    int value = proof.search(s.mask, -26, 26);
                    for (int e = 0; e < 60; e++)
                        if (legal >> e & 1) {
                            int q = g.gain(s.mask, e);
                            int v = q ? q + proof.search(s.mask | (Mask(1) << e), -26, 26)
                                      : -proof.search(s.mask | (Mask(1) << e), -26, 26);
                            if (v == value) {
                                margin_move = e;
                                exact_margin = value;
                                margin_complete = true;
                                break;
                            }
                        }
                } catch (SearchAbort &) {
                }
                result.extra_margin_nodes += proof.nodes;
                proof.nodes += previous;
                result.extra_margin_ms +=
                    std::chrono::duration<double, std::milli>(Clock::now() - attempt_begin).count();
                if (margin_complete)
                    result.stop_reason = "proven_loss_exact_margin";
            }
#endif
            if (time_trace || adaptive_time)
                while (snapshot_index < fractions.size() &&
                       elapsed() >= ms * fractions[snapshot_index]) {
                    result.snapshots.push_back(snapshot(fractions[snapshot_index++]));
                }
#ifdef PENCIL_TIME_CANDIDATE_B
            if (adaptive_time && !stability_checked && elapsed() >= ms * .5) {
                stability_checked = true;
                if (stable_stop(result.snapshots, ms, safe))
                    result.stop_reason = "stable_root";
            }
#endif
        };
        inspect_time();
        while (Clock::now() < end &&
               (simulation_limit ? result.simulations < simulation_limit
                                 : (winner < 0 && !(nodes[0].terminal && nodes[0].solved > 0)))) {
            if (margin_complete || result.stop_reason == "stable_root")
                break;
            if (table_proof_permil >= 0 &&
                ((losers.load() | root_tree_losers) & legal_root) == legal_root) {
                inspect_time();
                break;
            }
#ifdef PENCIL_TIME_MEASURE
            if (measurement_stop_on_proof && (losers.load() & legal_root) == legal_root)
                break;
            if (measurement_index < measurement_checkpoints_ms.size())
                inspect_measurement();
#endif
#ifdef PENCIL_STOP_PROVEN_LOSS
            if (!simulation_limit && (losers.load() & (g.full & ~s.mask)) == (g.full & ~s.mask))
                break;
#endif
            if (leaf_mode)
                result.simulations += parallel_step(losers.load() | root_tree_losers);
            else {
                simulate(0, losers.load() | root_tree_losers);
                result.simulations++;
            }
            if (nodes.size() >= max_nodes || arcs.size() + 60 >= max_arcs) {
                if (tree_prune && prune_tree())
                    result.rebuilds++;
                else {
                    for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; i++) {
                        auto &a = arcs[i];
                        visits[a.edge] += a.visits;
                        sums[a.edge] += a.sum;
                    }
#ifdef PENCIL_RETAIN_ROOT_HISTORY
                    root_history_visits = visits;
                    root_history_sums = sums;
                    root_history_total = std::accumulate(visits.begin(), visits.end(), uint64_t(0));
                    root_history_sum_total = std::accumulate(sums.begin(), sums.end(), 0.0);
#endif
                    result.discarded_tree_visits += nodes[0].visits;
                    result.unique += nodes.size();
                    nodes.clear();
                    arcs.clear();
                    dag.clear();
                    dag_node(s);
                    expand(0);
                    result.rebuilds++;
                }
            }
            if ((time_trace || adaptive_time || table_loss_margin) &&
                (result.simulations % 128 < (leaf_mode ? 2u : 1u)))
                inspect_time();
        }
        if (table_loss_margin)
            inspect_time();
        result.stop_requested_ms = elapsed();
        if (time_trace)
            result.snapshots.push_back(snapshot(1));
        stop = true;
        {
            auto join_start = Clock::now();
            auxiliary_task.join();
            result.auxiliary_join_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - join_start).count();
        }
        result.auxiliary_nodes = auxiliary_outcome.nodes;
        result.auxiliary_completed_proofs = auxiliary_outcome.completed;
        result.auxiliary_novel_proofs = auxiliary_outcome.novel;
        result.auxiliary_wall_ms = auxiliary_outcome.wall_ms;
        result.auxiliary_failed = result.auxiliary_failed || auxiliary_outcome.failed;
        if (leaf_worker) {
            result.worker_feature_ms = leaf_worker->feature_ms;
            result.worker_inference_ms = leaf_worker->inference_ms;
        }
        leaf_worker.reset();
        if (worker.joinable())
            worker.join();
        const auto first_ns = first_solver_proof_ns.load(std::memory_order_relaxed);
        if (first_ns != std::numeric_limits<int64_t>::max())
            result.first_solver_proof_ms = first_ns * 1e-6;
        result.proof_nodes = proof.nodes;
        result.unique += nodes.size();
        for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; i++) {
            auto &a = arcs[i];
            visits[a.edge] += a.visits;
            sums[a.edge] += a.sum;
        }
        std::array<float, 60> fallback_priors{};
        for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; i++)
            fallback_priors[arcs[i].edge] = arcs[i].prior;
        uint64_t total = 0, best = 0;
        Mask lost = losers.load() | root_tree_losers, eligible = g.full & ~s.mask & ~lost;
        if (!eligible)
            eligible = g.full & ~s.mask;
        for (int e = 0; e < 60; e++)
            if (!(s.mask >> e & 1)) {
                total += visits[e];
                if ((eligible >> e & 1) &&
                    (result.move < 0 || visits[e] > best ||
                     (visits[e] == best && fallback_priors[e] > fallback_priors[result.move]))) {
                    best = visits[e];
                    result.move = e;
                }
            }
        if (winner >= 0) {
            result.stop_reason = "root_win_proof";
            result.move = winner;
            result.proven_win = true;
        } else if (nodes[0].terminal && nodes[0].solved > 0) {
            result.stop_reason = "mcts_win_proof";
            result.move = nodes[0].solved_move;
            result.proven_win = true;
        }
        result.cached_bound_checks = cached_bound_checks;
        result.cached_bound_wins = cached_bound_wins;
        result.cached_bound_losses = cached_bound_losses;
        result.network_evaluations = network_evaluations;
        result.expanded_nodes = expanded_nodes;
        result.unique = unique_expanded;
        result.unique_exact = unique_exact;
        result.proven_losing = lost;
        result.solved_revisits = solved_revisits;
        result.root_visits = visits;
        for (int i = nodes[0].first; i < nodes[0].first + nodes[0].count; i++)
            result.root_priors[arcs[i].edge] = arcs[i].prior;
        std::vector<int> final_rank;
        for (int e = 0; e < 60; e++)
            if (!(s.mask >> e & 1))
                final_rank.push_back(e);
        std::sort(final_rank.begin(), final_rank.end(),
                  [&](int a, int b) { return visits[a] != visits[b] ? visits[a] > visits[b] : a < b; });
        for (size_t i = 0; i < final_rank.size(); i++)
            result.root_rank[final_rank[i]] = int(i) + 1;
        for (int e = 0; e < 60; e++)
            result.policy[e] = result.proven_win ? float(e == result.move)
                               : total           ? float(double(visits[e]) / total)
                                                 : float(e == result.move);
        result.value = result.proven_win ? 1
                       : best            ? sums[result.move] / std::max<uint64_t>(1, visits[result.move])
                                         : 0;
#ifdef PENCIL_STOP_PROVEN_LOSS
        if ((lost & (g.full & ~s.mask)) == (g.full & ~s.mask))
            result.value = -1;
#endif
        if (margin_complete) {
            result.move = margin_move;
            result.exact = true;
            result.margin = exact_margin;
            result.value = s.own - s.other + exact_margin > 0 ? 1 : -1;
            result.policy.fill(0);
            result.policy[result.move] = 1;
        }
        if (simulation_limit && result.simulations >= simulation_limit)
            result.stop_reason = "simulation_limit";
#ifdef PENCIL_OPENING_CONTINUATION
        save_opening_replies(s, result.move);
#endif
        if (collect_deep && !nodes.empty()) {
            std::vector<DeepSample> candidates;
            std::vector<std::pair<int, int>> stack{{0, -1}};
            std::vector<Mask> sampled_paths(nodes.size());
            const int minimum = std::max(32, nodes[0].visits / 200);
            while (!stack.empty()) {
                auto [id, root_move] = stack.back();
                stack.pop_back();
                Mask attribution = Mask(1) << (root_move < 0 ? 60 : root_move);
                if (sampled_paths[id] & attribution)
                    continue;
                sampled_paths[id] |= attribution;
                const auto &node = nodes[id];
                int depth = pc(node.state.mask) - pc(s.mask);
                if (depth >= 2 && depth <= 12 && node.visits >= minimum && !node.state.terminal())
                    candidates.push_back({node.state, node.visits, depth, root_move});
                if (depth < 12 && node.first >= 0)
                    for (int a = node.first; a < node.first + node.count; a++)
                        if (arcs[a].child >= 0)
                            stack.push_back({arcs[a].child, id == 0 ? arcs[a].edge : root_move});
            }
            std::sort(candidates.begin(), candidates.end(),
                      [](const auto &a, const auto &b) { return a.visits > b.visits; });
            std::array<int, 60> per_root{};
            for (const auto &sample : candidates)
                if (sample.root_move >= 0 && per_root[sample.root_move] < 4) {
                    result.deep_samples.push_back(sample);
                    per_root[sample.root_move]++;
                    if (result.deep_samples.size() >= 32)
                        break;
                }
        }
        result.local_proof_attempts = local_attempts;
        result.local_proof_nodes = local_nodes;
        result.local_proof_win = local_wins;
        result.local_proof_loss = local_losses;
        result.local_proof_unknown = local_unknown;
        result.local_proof_quota_skip = local_skip;
        result.local_proof_ms = local_used_ms;
        result.local_proof_overshoot_ms = local_overshoot_ms;
        result.tree_proven_losing = root_tree_losers;
        root_cancel = nullptr;
        result.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        result.feature_ms = feature_ms;
        result.inference_ms = inference_ms;
        result.proof_wall_ms = proof_wall;
        result.neural_hits = cache_hits - old_neural_hits;
        result.exact_hits = proof.hits - old_hits;
        return result;
    }
};
} // namespace pencil
