// Competition profile v36c. Keep the feature flags before the header-only engine.
#pragma GCC optimize("O3", "fp-contract=off")
#pragma GCC target("popcnt")
#define CLET_FAST_GELU
#define PENCIL_ATTENTION_SIMD_EXP
#define PENCIL_WORKERS 1
#define PENCIL_FAST_GEOMETRY
#define PENCIL_MIXED_HASH
#define PENCIL_TIME_CANDIDATE_A
#define PENCIL_TIME_DEFAULT_ALL
#define PENCIL_ISOLATED_CAPTURE
#define PENCIL_G8_DEFAULT_EXTENSION 1
#define PENCIL_DIAGNOSTICS
#define PENCIL_EXACT_BUCKET4
#define PENCIL_DENSE_EXACT_ENTRY
#define PENCIL_PROOF_EDGE_BUCKETS
#define PENCIL_PROOF_REMAINING
#define PENCIL_PROOF_MIXED_COUNTS
#define PENCIL_PROOF_SYMMETRY_ROWS
#ifndef PENCIL_V27_BASELINE
#define PENCIL_SHARED_PROOF_TABLE
#endif
#define PENCIL_PROOF_QUICK_MIXED
#define PENCIL_PROOF_MIXED_SCAN
#define PENCIL_PROOF_MIXED_BOUND
#define PENCIL_EARLY_PROGRAM
#define PENCIL_TRANSFORMER

#include "model/transformer/hybrid.hpp"
#include "../third_party/nlohmann/json.hpp"
#define PENCIL_STOP_PROVEN_LOSS
#include "search/time_management.hpp"
#include "search/mcts.hpp"
#include "search/ponder.hpp"
#include "search/full_margin.hpp"
#include "search/time_policy.hpp"
#include "platform/resources.hpp"
#include <iostream>
#ifdef PENCIL_DIAGNOSTICS
#include <ctime>
#ifdef __linux__
#include <sys/resource.h>
#include <pthread.h>
#endif
#endif

using namespace pencil;
using json = nlohmann::json;
using DeploymentNetwork = HybridNetwork;
#ifdef PENCIL_DIAGNOSTICS
#ifdef PENCIL_TRANSFORMER
json transformer_diagnostics() {
    const auto &status = DeploymentNetwork::transformer_status();
    return {{"transformer_isa", status.isa},
            {"transformer_selftest", status.selftest},
            {"transformer_selftest_ms", status.selftest_ms}};
}
#endif
json runtime_diagnostics() {
    json out = {{"cpu_seconds", double(std::clock()) / CLOCKS_PER_SEC}};
#ifdef PENCIL_TRANSFORMER
    out.update(transformer_diagnostics());
#endif
#ifdef __linux__
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        out["cpu_seconds"] = usage.ru_utime.tv_sec + usage.ru_stime.tv_sec +
                             (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
        out["peak_rss_kib"] = usage.ru_maxrss;
    }
    auto limits = [&](int resource, const char *name) {
        rlimit value{};
        if (getrlimit(resource, &value) == 0) {
            out[std::string(name) + "_soft"] =
                value.rlim_cur == RLIM_INFINITY ? json("unlimited") : json(uint64_t(value.rlim_cur));
            out[std::string(name) + "_hard"] =
                value.rlim_max == RLIM_INFINITY ? json("unlimited") : json(uint64_t(value.rlim_max));
        }
    };
    limits(RLIMIT_CPU, "cpu_limit_seconds");
    limits(RLIMIT_AS, "address_space_limit_bytes");
    limits(RLIMIT_STACK, "main_stack_limit_bytes");
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) == 0) {
        size_t bytes = 0;
        if (pthread_attr_getstacksize(&attr, &bytes) == 0)
            out["default_worker_stack_bytes"] = bytes;
        pthread_attr_destroy(&attr);
    }
    for (const char *name : {"memory.max", "memory.current", "memory.peak", "memory.events", "cpu.max",
                             "pids.max", "pids.current"}) {
        std::ifstream file(std::string("/sys/fs/cgroup/") + name);
        if (file) {
            std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            out[std::string("cgroup_") + name] = text.substr(0, 256);
        }
    }
#endif
    return out;
}
#endif
struct SolveContext {
    Geometry geometry;
    ExactSolver solver;
    SolveContext(int w, int h, int mib) : geometry(w, h), solver(geometry, mib) {}
};
json report(const SearchResult &r) {
    json out = {{"auxiliary_started", r.auxiliary_started},
                {"auxiliary_failed", r.auxiliary_failed},
                {"auxiliary_nodes", r.auxiliary_nodes},
                {"auxiliary_completed_proofs", r.auxiliary_completed_proofs},
                {"auxiliary_novel_proofs", r.auxiliary_novel_proofs},
                {"auxiliary_wall_ms", r.auxiliary_wall_ms},
                {"auxiliary_join_ms", r.auxiliary_join_ms},
                {"cached_bound_checks", r.cached_bound_checks},
                {"cached_bound_wins", r.cached_bound_wins},
                {"cached_bound_losses", r.cached_bound_losses},
                {"proof_rotated", r.proof_rotated},
                {"position_proof_status", r.position_proof_status},
                {"position_proof_nodes", r.position_proof_nodes},
                {"proof_slices", r.proof_slices},
                {"proof_quota_aborts", r.proof_quota_aborts},
                {"network_evaluations", r.network_evaluations},
                {"expanded_nodes", r.expanded_nodes},
                {"move", r.move},
                {"policy", r.policy},
                {"root_priors", r.root_priors},
                {"root_visits", r.root_visits},
                {"root_rank", r.root_rank},
                {"proof_root_nodes", r.proof_root_nodes},
                {"proof_root_ms", r.proof_root_ms},
                {"proof_root_status", r.proof_root_status},
                {"value", r.value},
                {"exact", r.exact},
                {"proven_win", r.proven_win},
                {"proven_losing", std::to_string(r.proven_losing)},
                {"margin", r.exact ? json(r.margin) : json(nullptr)},
                {"simulations", r.simulations},
                {"new_search_visits", r.simulations},
                {"inherited_search_visits", 0},
                {"unique", r.unique},
                {"unique_exact", r.unique_exact},
                {"proof_nodes", r.proof_nodes},
                {"rebuilds", r.rebuilds},
                {"solved_revisits", r.solved_revisits},
                {"discarded_tree_visits", r.discarded_tree_visits},
                {"elapsed_ms", r.elapsed_ms},
                {"feature_ms", r.feature_ms},
                {"inference_ms", r.inference_ms},
                {"worker_feature_ms", r.worker_feature_ms},
                {"worker_inference_ms", r.worker_inference_ms},
                {"proof_wall_ms", r.proof_wall_ms},
                {"neural_hits", r.neural_hits},
                {"exact_hits", r.exact_hits}};
    out["first_solver_proof_ms"] =
        r.first_solver_proof_ms < 0 ? json(nullptr) : json(r.first_solver_proof_ms);
    out["local_proof_attempts"] = r.local_proof_attempts;
    out["local_proof_nodes"] = r.local_proof_nodes;
    out["local_proof_ms"] = r.local_proof_ms;
    out["local_proof_win"] = r.local_proof_win;
    out["local_proof_loss"] = r.local_proof_loss;
    out["local_proof_unknown"] = r.local_proof_unknown;
    out["local_proof_quota_skip"] = r.local_proof_quota_skip;
    out["local_proof_overshoot_ms"] = r.local_proof_overshoot_ms;
    out["tree_proven_losing"] = std::to_string(r.tree_proven_losing);
    out["stop_reason"] = r.stop_reason;
    out["all_losing_ms"] = r.all_losing_ms < 0 ? json(nullptr) : json(r.all_losing_ms);
    out["stop_requested_ms"] = r.stop_requested_ms;
    out["extra_margin_ms"] = r.extra_margin_ms;
    out["extra_margin_nodes"] = r.extra_margin_nodes;
    out["snapshots"] = json::array();
    for (const auto &s : r.snapshots)
        out["snapshots"].push_back({{"fraction", s.fraction},
                                    {"elapsed_ms", s.elapsed_ms},
                                    {"on_time", s.on_time},
                                    {"first", s.first},
                                    {"second", s.second},
                                    {"root_visits", s.root_visits},
                                    {"first_visits", s.first_visits},
                                    {"second_visits", s.second_visits},
                                    {"first_value", s.first_value},
                                    {"second_value", s.second_value},
                                    {"prior_coverage", s.prior_coverage},
                                    {"visits", s.visits},
                                    {"values", s.values},
                                    {"priors", s.priors},
                                    {"proofs", s.proofs},
                                    {"expansions", s.expansions},
                                    {"inferences", s.inferences},
                                    {"proof_nodes", s.proof_nodes},
                                    {"solved_revisits", s.solved_revisits},
                                    {"rebuilds", s.rebuilds}});
    return out;
}
json feature_json(const Features &f) {
    json j;
    j["nodes"] = f.nodes;
    j["actions"] = f.actions;
    j["links"] = f.links;
    j["global_stats"] = f.global;
    j["active"] = f.active;
    j["distance"] = f.distance;
    json adj = json::array();
    for (auto ab : f.adjacent)
        adj.push_back({ab[0], ab[1] < 0 ? 25 : ab[1]});
    j["adjacent"] = adj;
    return j;
}
int main(int argc, char **argv) {
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << R"(DotsAndBoxes | 5x5 dots-and-boxes engine
Usage: dots [MODE] [OPTIONS] < requests.jsonl

  --analyze          Choose a legal move with neural search
  --analyze-visits   Limit the tree search by visits
  --infer            Evaluate a 5x5 board and return logits
  --solve            Compute the exact future margin and optimal moves
  --solve-binary     Test whether the player to move can win
  --protocol         Play a persistent match with diagnostic output
  (no arguments)     Play a persistent match

Offline requests are one JSON object per line. Example for --analyze:
{"mask":"0","own":0,"other":0,"ms":100}
See docs/protocol.md for the edge numbering and output fields.
)";
        return 0;
    }
    try {
        const bool emit_diagnostics = argc > 1;
        std::string ponder_policy = "auto";
        int ponder_from = 14;
        std::string auxiliary_policy = "auto";
        int auxiliary_mib_override = 0;
        bool window15_enabled = true;
        bool schedule_explicit = false, prune_explicit = false, opening_leaves = true;
        int opening_ms = -1, opening_from = 8;
        bool offline = argc > 1 && std::string(argv[1]).rfind("--", 0) == 0;
        std::string mode = offline ? argv[1] : "";
        if (mode == "--protocol")
            offline = false;
        double clock_seconds = 900;
        int first_ms = 1500;
        int initial_workers = PENCIL_WORKERS;
        bool skip_online_root_proof = false, time_policy_explicit = false, proof_budget_explicit = false,
             extension_explicit = false;
        int first_option = 2;
        std::string protocol_time_policy = "table";
        int speed_permil = time_data::platform_speed_permil;
        bool max_margin = true;
#ifdef PENCIL_EVAL_BUDGET
        int eval_move_ms = 0, eval_refinement_ms = 0;
#endif
        if (mode == "--ponder" || mode == "--ponder-from" || mode == "--max-margin") {
            mode.clear();
            offline = false;
            first_option = 1;
        }
        if (mode == "--time-policy") {
            mode.clear();
            offline = false;
            first_option = 1;
        }
#ifdef PENCIL_AUTO_RESOURCES
        if (!offline)
            initial_workers = detect_resources().tournament() ? 2 : 1;
#endif
        Geometry geometry;
        SearchEngine<DeploymentNetwork> engine(geometry, initial_workers);
        engine.network.load_clet("@embedded");
        size_t tree_scale = 1,
               proof_mib = engine.proof.table_size() * sizeof(ExactSolver::Entry) / (1024 * 1024),
               neural_entries = engine.cache.size();
        bool memory_configured = false, defer_memory = false, workers_explicit = false,
             proof_explicit = false;
        Ponder ponder(geometry);

#ifdef PENCIL_PARALLEL_LEAVES
        engine.parallel_leaves = true;
#endif
#ifdef PENCIL_ROUND_PROOF
        engine.round_proof = true;
#endif
        for (int i = first_option; i < argc; i++) {
            std::string arg = argv[i];
            if (arg == "--time-policy" && i + 1 < argc) {
                const std::string policy = argv[i + 1];
                if (policy == "legacy" || policy == "table") {
                    if (!offline)
                        protocol_time_policy = policy;
                    ++i;
                    continue;
                }
            }
            if (arg == "--time-speed-permil" && i + 1 < argc) {
                speed_permil = std::stoi(argv[++i]);
                if (speed_permil < 500 || speed_permil > 2000)
                    throw std::invalid_argument("invalid time speed");
                continue;
            }
            if (arg == "--max-margin" && i + 1 < argc) {
                const std::string policy = argv[++i];
                if (policy != "on" && policy != "off")
                    throw std::invalid_argument("invalid max-margin policy");
                max_margin = policy == "on";
                continue;
            }
#ifdef PENCIL_EVAL_BUDGET
            if (arg == "--eval-move-ms" && i + 1 < argc) {
                eval_move_ms = std::stoi(argv[++i]);
                if (eval_move_ms < 1)
                    throw std::invalid_argument("invalid eval move budget");
                continue;
            }
            if (arg == "--eval-refinement-ms" && i + 1 < argc) {
                eval_refinement_ms = std::stoi(argv[++i]);
                if (eval_refinement_ms < 1)
                    throw std::invalid_argument("invalid eval refinement budget");
                continue;
            }
#endif
            if (arg == "--window15" && i + 1 < argc) {
                std::string setting = argv[++i];
                if (setting != "on" && setting != "off")
                    throw std::invalid_argument("invalid window15 policy");
                window15_enabled = setting == "on";
                continue;
            }
            if (arg == "--ponder" && i + 1 < argc) {
                ponder_policy = argv[++i];
                if (ponder_policy != "on" && ponder_policy != "off" && ponder_policy != "auto")
                    throw std::invalid_argument("invalid ponder policy");
            } else if (arg == "--ponder-from" && i + 1 < argc) {
                std::string value = argv[++i];
                size_t parsed = 0;
                ponder_from = std::stoi(value, &parsed);
                if (parsed != value.size() || ponder_from < 0 || ponder_from > 60)
                    throw std::invalid_argument("invalid ponder threshold");
            } else if (arg == "--aux-proof" && i + 1 < argc) {
                auxiliary_policy = argv[++i];
                if (auxiliary_policy != "on" && auxiliary_policy != "off" && auxiliary_policy != "auto")
                    throw std::invalid_argument("invalid auxiliary proof policy");
            } else if (arg == "--aux-proof-mib" && i + 1 < argc) {
                auxiliary_mib_override = std::stoi(argv[++i]);
                if (auxiliary_mib_override < 1 || auxiliary_mib_override > 1280)
                    throw std::invalid_argument("invalid auxiliary table size");
            } else if (arg == "--proof-extension" && i + 1 < argc) {
                extension_explicit = true;
                std::string x = argv[++i];
                if (x != "off" && x != "mixed" && x != "lookahead")
                    throw std::invalid_argument("invalid proof extension");
                engine.proof_extension = x == "off" ? 0 : x == "mixed" ? 1 : 2;
            } else if (arg == "--clet-policy-only")
                throw std::invalid_argument("G8 value mixing forbidden");
            else if (arg == "--clet-weights" && i + 1 < argc)
                engine.network.load_clet(argv[++i]);
            else if (arg == "--weights" && i + 1 < argc)
                throw std::invalid_argument("Use --clet-weights with independent weights");
            else if (arg == "--time-policy" && i + 1 < argc) {
                time_policy_explicit = true;
                std::string policy = argv[++i];
                if (policy != "baseline" && policy != "adaptive")
                    throw std::invalid_argument("invalid time policy");
                engine.adaptive_time = policy == "adaptive";
            } else if (arg == "--early-proof" && i + 1 < argc) {
                std::string policy = argv[++i];
                if (policy == "off")
                    engine.early_proof_policy = 0;
                else if (policy == "e12")
                    engine.early_proof_policy = 12;
                else if (policy == "e14")
                    engine.early_proof_policy = 14;
                else if (policy == "e15")
                    engine.early_proof_policy = 15;
                else if (policy == "adaptive")
                    engine.early_proof_policy = 18;
                else
                    throw std::invalid_argument("invalid early proof policy");
            } else if (arg == "--proof-schedule" && i + 1 < argc) {
                schedule_explicit = true;
                std::string schedule = argv[++i];
                if (schedule != "sequential" && schedule != "round-robin" &&
                    schedule != "mcts-round-robin" && schedule != "position-first")
                    throw std::invalid_argument("invalid proof schedule");
                engine.proof_round_robin = schedule == "round-robin" || schedule == "mcts-round-robin";
                engine.proof_mcts_order = schedule == "mcts-round-robin";
                engine.proof_position_first = schedule == "position-first";
            } else if (arg == "--proof-budget" && i + 1 < argc) {
                proof_budget_explicit = true;
                std::string budget = argv[++i];
                if (budget != "baseline" && budget != "long-quarter")
                    throw std::invalid_argument("invalid proof budget");
                engine.long_quarter = budget == "long-quarter";
            } else if (arg == "--no-network")
                throw std::invalid_argument("Independent network cannot be disabled");
            else if (arg == "--workers" && i + 1 < argc) {
                engine.workers = std::stoi(argv[++i]);
                workers_explicit = true;
            } else if (arg == "--clock" && i + 1 < argc)
                clock_seconds = std::stod(argv[++i]);
            else if (arg == "--first-ms" && i + 1 < argc)
                first_ms = std::stoi(argv[++i]);
            else if (arg == "--defer-memory")
                defer_memory = true;
            else if (arg == "--opening-ms" && i + 1 < argc) {
                opening_ms = std::stoi(argv[++i]);
                if (opening_ms < 0 || opening_ms > 120000)
                    throw std::invalid_argument("invalid opening time");
            } else if (arg == "--opening-from" && i + 1 < argc) {
                opening_from = std::stoi(argv[++i]);
                if (opening_from < 0 || opening_from > 15)
                    throw std::invalid_argument("invalid opening start");
            } else if (arg == "--tree-prune" && i + 1 < argc) {
                prune_explicit = true;
                std::string x = argv[++i];
                if (x != "on" && x != "off")
                    throw std::invalid_argument("invalid tree pruning");
                engine.tree_prune = x == "on";
            } else if (arg == "--search-no-root-proof")
                skip_online_root_proof = true;
            else if (arg == "--opening-leaves" && i + 1 < argc) {
                std::string x = argv[++i];
                if (x != "on" && x != "off")
                    throw std::invalid_argument("invalid opening leaf policy");
                opening_leaves = x == "on";
            }
#ifdef PENCIL_TRANSFORMER
            else if (arg == "--tf-value" && i + 1 < argc) {
                engine.network.value_weight = std::stof(argv[++i]);
                if (!(engine.network.value_weight >= 0 && engine.network.value_weight <= 1))
                    throw std::invalid_argument("invalid transformer value weight");
            } else if (arg == "--tf-policy" && i + 1 < argc) {
                engine.network.policy_weight = std::stof(argv[++i]);
                if (!(engine.network.policy_weight >= 0 && engine.network.policy_weight <= 1))
                    throw std::invalid_argument("invalid transformer policy weight");
            } else if (arg == "--tf-min-drawn" && i + 1 < argc)
                engine.network.min_drawn = std::stoi(argv[++i]);
            else if (arg == "--tf-max-drawn" && i + 1 < argc)
                engine.network.max_drawn = std::stoi(argv[++i]);
#endif
            else if (arg == "--tree-scale" && i + 1 < argc) {
                tree_scale = std::stoull(argv[++i]);
                memory_configured = true;
            } else if (arg == "--proof-mib" && i + 1 < argc) {
                proof_mib = std::stoull(argv[++i]);
                memory_configured = true;
                proof_explicit = true;
            } else if (arg == "--neural-entries" && i + 1 < argc) {
                neural_entries = std::stoull(argv[++i]);
                memory_configured = true;
            } else
                throw std::invalid_argument("unknown argument " + arg);
        }
        if (mode != "--solve" && mode != "--solve-binary" && !engine.network.ready)
            throw std::runtime_error("Independent weights required");
        if (!offline && !proof_budget_explicit && (clock_seconds == 30 || clock_seconds == 900))
            engine.long_quarter = true;
#ifdef PENCIL_G8_DEFAULT_EXTENSION
        if (!offline && !extension_explicit && (clock_seconds == 30 || clock_seconds == 900))
            engine.proof_extension = PENCIL_G8_DEFAULT_EXTENSION;
#endif
        engine.proof.mixed = engine.proof_extension != 0;
        if (engine.proof_extension && engine.workers != 1)
            throw std::invalid_argument("proof extensions require one worker");
        if (engine.workers != 1)
            throw std::invalid_argument("primary search requires one worker; use --aux-proof on for the "
                                        "independent proof assistant");
#ifdef PENCIL_D4_NEURAL_CACHE
        if (engine.workers != 1 || engine.parallel_leaves)
            throw std::invalid_argument(
                "D4 candidate qualification requires one worker and no parallel leaves");
#endif
#ifdef PENCIL_TIME_DEFAULT_30
        if (!time_policy_explicit && !offline && clock_seconds == 30)
            engine.adaptive_time = true;
#elif defined(PENCIL_TIME_DEFAULT_ALL)
        if (!time_policy_explicit && !offline)
            engine.adaptive_time = true;
#endif
        if (engine.proof_round_robin && engine.workers != 1)
            throw std::invalid_argument("round-robin proof requires one worker");
        if (engine.adaptive_time && engine.workers != 1)
            throw std::invalid_argument("adaptive time requires one worker");
#ifdef PENCIL_TIME_TRACE
        engine.time_trace = true;
#endif
        // Automatic defaults; explicit experimental overrides preserve the requested profile.
#ifdef PENCIL_AUTO_RESOURCES
        if (workers_explicit && !proof_explicit && engine.workers != initial_workers) {
            proof_mib = engine.workers == 2 ? 64 : 32;
            if (!memory_configured)
                engine.configure_memory(1, proof_mib, engine.cache.size());
        }
#endif
#ifdef PENCIL_EARLY_PROGRAM
        // Platform tournament sandbox (2 cores / 2 GiB): both provers share the 1280 MiB auxiliary
        // table; 640 MiB is the primary size only when no auxiliary prover runs. The 1 core / 512 MiB
        // daily sandbox runs one prover with a 360 MiB request (320 MiB after rounding).
        const bool tournament_memory = !offline && detect_resources().tournament();
        if (!offline && !proof_explicit) {
            proof_mib = tournament_memory ? 640 : 360;
            memory_configured = true;
        }
        if (!auxiliary_mib_override)
            auxiliary_mib_override = tournament_memory ? 1280 : 160;
        // Count an auxiliary table only when the allocation condition below enables it.
        const bool auxiliary_allocated =
            !(offline && (mode == "--solve" || mode == "--solve-binary" || mode == "--prove-actions")) &&
            (auxiliary_policy == "on" ||
             (auxiliary_policy == "auto" && !offline && detect_resources().tournament()));
        const size_t auxiliary_budget = auxiliary_allocated ? size_t(auxiliary_mib_override) : 0;
        if (engine.workers < 1 || engine.workers + int(auxiliary_allocated) > 2)
            throw std::invalid_argument("early tournament profile permits at most two compute workers");
        const size_t table_limit = tournament_memory || proof_explicit ? 1920 : 1280;
        if (proof_mib + auxiliary_budget > table_limit || tree_scale > 2 || neural_entries > 65536)
            throw std::invalid_argument("early tournament memory profile exceeds reserved headroom");
#else
        if (!offline && !proof_explicit) {
            proof_mib = detect_resources().tournament() ? 640 : 360;
            memory_configured = true;
        }
#endif
        if (memory_configured)
            SearchEngine<DeploymentNetwork>::validate_memory(tree_scale, proof_mib, neural_entries);
        bool memory_pending = memory_configured && defer_memory && !offline;
        const bool standalone_solve =
            offline && (mode == "--solve" || mode == "--solve-binary" || mode == "--prove-actions");
        const bool enable_aux =
            !standalone_solve && (auxiliary_policy == "on" || (auxiliary_policy == "auto" && !offline &&
                                                               detect_resources().tournament()));
#ifdef PENCIL_SHARED_PROOF_TABLE
        // Both provers end up on the auxiliary table, so with the default profile the primary only needs
        // a placeholder: a default-size table would be built and released right away.
        if (enable_aux && !offline && !proof_explicit && memory_configured &&
            proof_mib <= size_t(auxiliary_mib_override))
            proof_mib = 1;
#endif
        if (memory_configured && !memory_pending && !standalone_solve)
            engine.configure_memory(tree_scale, proof_mib, neural_entries);
        if (enable_aux) {
            auto resources = detect_resources();
            engine.enable_auxiliary(true, auxiliary_mib_override
                                              ? auxiliary_mib_override
                                              : (resources.tournament() ? 1280 : 160));
        }
        // Tournament sandbox: moves that skip the root proof (long opening searches) leave the second
        // core idle. It then evaluates a second tree leaf during those moves.
        engine.idle_core_leaves = opening_leaves && !offline && engine.auxiliary_proof;
        engine.tournament_clock = !offline && clock_seconds >= 900;
        const bool use_table = engine.tournament_clock && enable_aux &&
                               protocol_time_policy == "table" && !time_policy_explicit;
        bool table_previous_win = false;
        if (use_table)
            engine.adaptive_time = false;
#ifdef PENCIL_EARLY_PROGRAM
        // Daily sandbox (1 core / 512 MiB) in automatic mode: there is no second core for the auxiliary
        // prover, so the primary prover starts with the position-level proof (what the auxiliary does
        // first in the tournament profile) and then walks the root moves. Explicit flags keep their
        // profile.
        if (!offline && !tournament_memory && !proof_explicit && !schedule_explicit &&
            auxiliary_policy == "auto")
            engine.proof_position_first = true;
#endif
        // Online play in both sandboxes: prune a full search tree instead of clearing it, and search
        // longer from 8 to 15 drawn edges. Offline analysis keeps both off unless asked.
        if (opening_ms < 0)
            opening_ms = offline ? 0 : 20000;
        if (!offline && !prune_explicit)
            engine.tree_prune = true;
        std::map<std::pair<int, int>, std::unique_ptr<SolveContext>> contexts;
        std::string line;
        Mask mask = 0;
        int me = 0;
        bool handshake = false, early_bank_used = false;
        double spent = 0, early_proof_spent_ms = 0;
        const bool ponder_enabled = ponder_policy == "on" || (ponder_policy == "auto" && !offline);
#ifdef PENCIL_TRANSFORMER
        if (!offline)
            DeploymentNetwork::transformer_status();
#endif
        while (std::getline(std::cin, line)) {
            // The referee's clock already runs, so count stopping the background work too.
            auto start = Clock::now();
            const auto previous_ponder = ponder.finish();
            if (line.empty())
                continue;
            json input = json::parse(line);
#ifdef PENCIL_DIAGNOSTICS
            json diagnostic;
            int planned_ms = 0;
            SearchResult diagnostic_search;
            bool searched = false, trusted_state = false, request_pass = false, pass_known = false;
            const char *stage = "parse_envelope";
            State fallback_state{geometry.full, 0, 0};
            int window15_ms = 0;
            json window15_cached_root;
            try {
#endif
                if (offline) {
                    if (mode == "--clock-plan") {
                        const int drawn = input.at("drawn").get<int>();
                        bool used = input.value("early_bank_used", false);
                        const auto b =
                            protocol_budget(clock_seconds, input.value("spent", 0.), first_ms,
                                            input.value("handshake", true), input.at("drawn").get<int>(),
                                            input.at("safe").get<int>(), used);
                        int early_ms =
                            early_proof_budget(engine.early_proof_policy, input.at("drawn").get<int>(),
                                               input.value("degree2", 0), b.remaining,
                                               input.value("early_proof_spent_ms", 0.));
                        const int window_ms =
                            window15_budget(clock_seconds, drawn, b.remaining,
                                            window15_enabled && engine.auxiliary_proof &&
                                                engine.early_proof_policy == 0);
                        if (window_ms)
                            early_ms = concentrated_proof_budget(window_ms);
                        std::cout << json({{"early_proof_ms", early_ms},
                                           {"window15_ms", window_ms},
                                           {"planned_ms",
                                            window_ms ? window_ms
                                            : early_ms
                                                ? std::min(int(b.remaining * 1000),
                                                           std::max(b.milliseconds,
                                                                    int(std::ceil(early_ms / .85))))
                                                : b.milliseconds},
                                           {"reserve_seconds", b.reserve},
                                           {"available_seconds", b.remaining},
                                           {"early_bank_used", used},
                                           {"concentrated_proof_ms",
                                            concentrated_proof_budget(window_ms ? window_ms
                                                                                : b.milliseconds)}})
                                         .dump()
                                  << std::endl;
                        continue;
                    }
#ifdef PENCIL_TIME_TRACE
                    engine.time_trace = input.value("trace", true);
#endif
                    int w = input.value("w", 5), h = input.value("h", 5);
                    if (w < 1 || w > 5 || h < 1 || h > 5)
                        throw std::invalid_argument("expected board dimensions in [1, 5]");
                    if ((w != 5 || h != 5) && mode != "--solve" && mode != "--solve-binary" &&
                        mode != "--prove-actions")
                        throw std::invalid_argument("neural search requires a 5x5 board");
                    Geometry g(w, h);
                    const auto bits = input.at("mask").get<std::string>();
                    if (bits.empty() || bits.find_first_not_of("0123456789") != std::string::npos)
                        throw std::invalid_argument("mask must be a decimal string");
                    Mask m = std::stoull(bits);
                    if (m & ~g.full)
                        throw std::invalid_argument("mask exceeds board");
                    State s{m, input.value("own", 0), input.value("other", 0)};
                    if (s.own < 0 || s.own > g.boxes || s.other < 0 || s.other > g.boxes ||
                        s.own + s.other != g.completed(m))
                        throw std::invalid_argument("scores must sum to the completed boxes");
                    if (mode == "--prove-actions") {
                        auto &context = contexts[{w, h}];
                        if (!context)
                            context = std::make_unique<SolveContext>(
                                w, h, int(proof_explicit ? proof_mib : 16));
                        auto &solver = context->solver;
                        solver.mixed = engine.proof_extension != 0;
                        if (input.value("cold", false))
                            solver.clear();
                        std::vector<int> order = input.at("order").get<std::vector<int>>();
                        Mask listed = 0;
                        for (int e : order) {
                            if (e < 0 || e >= g.edges || (m >> e & 1) || (listed >> e & 1))
                                throw std::invalid_argument("invalid proof action order");
                            listed |= Mask(1) << e;
                        }
                        if (listed != (g.full & ~m))
                            throw std::invalid_argument("proof order must include all legal actions");
                        Mask losing = input.value("losing", Mask(0));
                        if (losing & ~listed)
                            throw std::invalid_argument("invalid losing actions");
                        auto begin = Clock::now(),
                             end = begin + std::chrono::milliseconds(input.value("ms", 1000));
                        bool rotate = input.value("rotate", false),
                             bound_priority = input.value("bound_priority", false);
                        uint64_t quota = rotate ? input.value("quota", uint64_t(2048)) : 0, total = 0;
                        int winner = -1, d = s.own - s.other;
                        bool again = true;
                        double priority_sort_ms = 0;
                        json action_nodes = json::array();
                        auto bound_rank = [&](int e) {
                            int q = g.gain(m, e), threshold = q ? 1 - d - q : d - 1;
                            auto b = solver.bounds(m | (Mask(1) << e));
                            if (q) {
                                if (b.lower >= threshold)
                                    return std::pair<int, int>{0, 0};
                                if (b.upper < threshold)
                                    return std::pair<int, int>{2, 0};
                                return std::pair<int, int>{1, b.upper - threshold};
                            }
                            if (b.upper <= threshold)
                                return std::pair<int, int>{0, 0};
                            if (b.lower > threshold)
                                return std::pair<int, int>{2, 0};
                            return std::pair<int, int>{1, threshold - b.lower};
                        };
                        while (again && Clock::now() < end && winner < 0) {
                            again = false;
                            if (bound_priority) {
                                std::vector<int> pending = order, aborted;
                                while (!pending.empty() && Clock::now() < end && winner < 0) {
                                    auto sort_begin = Clock::now();
                                    std::stable_sort(pending.begin(), pending.end(), [&](int a, int b) {
                                        auto x = bound_rank(a), y = bound_rank(b);
                                        return x.first != y.first ? x.first < y.first
                                                                  : x.second > y.second;
                                    });
                                    priority_sort_ms += std::chrono::duration<double, std::milli>(
                                                            Clock::now() - sort_begin)
                                                            .count();
                                    int e = pending.front();
                                    pending.erase(pending.begin());
                                    if (losing >> e & 1)
                                        continue;
                                    solver.budget(end, quota);
                                    try {
                                        int q = g.gain(m, e);
                                        int v = q ? solver.search(m | (Mask(1) << e), -d - q, 1 - d - q)
                                                  : solver.search(m | (Mask(1) << e), d - 1, d);
                                        if (q ? v >= 1 - d - q : v <= d - 1)
                                            winner = e;
                                        else
                                            losing |= Mask(1) << e;
                                    } catch (SearchAbort &) {
                                        if (rotate) {
                                            again = true;
                                            aborted.push_back(e);
                                        }
                                    }
                                    total += solver.nodes;
                                    action_nodes.push_back({{"move", e}, {"nodes", solver.nodes}});
                                }
                                if (rotate && again)
                                    order = std::move(aborted);
                            } else {
                                for (int e : order) {
                                    if (losing >> e & 1)
                                        continue;
                                    if (Clock::now() >= end)
                                        break;
                                    solver.budget(end, quota);
                                    try {
                                        int q = g.gain(m, e);
                                        int v = q ? solver.search(m | (Mask(1) << e), -d - q, 1 - d - q)
                                                  : solver.search(m | (Mask(1) << e), d - 1, d);
                                        if (q ? v >= 1 - d - q : v <= d - 1)
                                            winner = e;
                                        else
                                            losing |= Mask(1) << e;
                                    } catch (SearchAbort &) {
                                        again = rotate;
                                    }
                                    total += solver.nodes;
                                    action_nodes.push_back({{"move", e}, {"nodes", solver.nodes}});
                                    if (winner >= 0)
                                        break;
                                }
                            }
                            if (quota)
                                quota = std::min<uint64_t>(quota * 4, uint64_t(1) << 30);
                        }
                        std::cout << json({{"winning_move", winner},
                                           {"losing", losing},
                                           {"nodes", total},
                                           {"next_quota", quota},
                                           {"action_nodes", action_nodes},
                                           {"bound_priority", bound_priority},
                                           {"priority_sort_ms", priority_sort_ms},
                                           {"elapsed_ms", std::chrono::duration<double, std::milli>(
                                                              Clock::now() - begin)
                                                              .count()}})
                                         .dump()
                                  << std::endl;
                    } else if (mode == "--solve" || mode == "--solve-binary") {
                        auto &context = contexts[{w, h}];
                        if (!context)
                            context = std::make_unique<SolveContext>(
                                w, h, int(proof_explicit ? proof_mib : 16));
                        auto &solver = context->solver;
                        solver.mixed = engine.proof_extension != 0;
                        if (input.value("cold", false))
                            solver.clear();
                        auto solve_start = Clock::now();
                        solver.budget(Clock::now() + std::chrono::milliseconds(input.value("ms", 10000)),
                                      input.value("nodes", uint64_t(0)));
                        json out;
                        try {
                            if (mode == "--solve-binary") {
                                int d = s.own - s.other;
                                int value = solver.search(m, -d, 1 - d);
                                int winner = -1;
                                if (d + value > 0 && m != g.full) {
                                    for (int e = 0; e < g.edges; e++)
                                        if (!(m >> e & 1)) {
                                            int gain = g.gain(m, e);
                                            auto bounds = solver.bounds(m | (Mask(1) << e));
                                            if (gain ? d + gain + bounds.lower > 0
                                                     : d - bounds.upper > 0) {
                                                winner = e;
                                                break;
                                            }
                                        }
                                    if (winner < 0)
                                        for (int e = 0; e < g.edges; e++)
                                            if (!(m >> e & 1)) {
                                                int gain = g.gain(m, e);
                                                Mask child = m | (Mask(1) << e);
                                                int v = gain ? gain + solver.search(child, -d - gain,
                                                                                    1 - d - gain)
                                                             : -solver.search(child, d - 1, d);
                                                if (d + v > 0) {
                                                    winner = e;
                                                    break;
                                                }
                                            }
                                    if (winner < 0)
                                        throw std::logic_error("missing binary winning witness");
                                }
                                out = {{"exact", true},
                                       {"status", d + value > 0 ? "win" : "loss"},
                                       {"winning_move", winner}};
                            } else {
                                int value = solver.search(m, -26, 26);
                                std::vector<int> optimal, winning;
                                json action_margins = json::array();
                                for (int e = 0; e < g.edges; e++)
                                    if (!(m >> e & 1)) {
                                        int q = g.gain(m, e);
                                        int v = q ? q + solver.search(m | (Mask(1) << e), -26, 26)
                                                  : -solver.search(m | (Mask(1) << e), -26, 26);
                                        action_margins.push_back({{"move", e}, {"margin", v}});
                                        if (v == value)
                                            optimal.push_back(e);
                                        if (s.own - s.other + v > 0)
                                            winning.push_back(e);
                                    }
                                out = {{"exact", true},
                                       {"margin", value},
                                       {"optimal", optimal},
                                       {"winning", winning},
                                       {"action_margins", action_margins}};
                            }
                        } catch (SearchAbort &) {
                            auto b = solver.bounds(m);
                            out = {{"exact", false}, {"lower", b.lower}, {"upper", b.upper}};
                            if (mode == "--solve-binary") {
                                const int difference = s.own - s.other;
                                if (difference + b.lower > 0)
                                    out["proven_status"] = "win";
                                else if (difference + b.upper <= 0)
                                    out["proven_status"] = "loss";
                            }
                        }
                        out["nodes"] = solver.nodes;
                        out["actual_proof_mib"] =
                            solver.table_size() * sizeof(ExactSolver::Entry) / (1024 * 1024);
                        out["elapsed_ms"] =
                            std::chrono::duration<double, std::milli>(Clock::now() - solve_start)
                                .count();
                        out["mixed_hits"] = solver.mixed_hits;
                        out["mixed_handouts"] = solver.mixed_handouts;
                        std::cout << out.dump() << std::endl;
                    } else if (mode == "--sample-network") {
                        if (w != 5 || h != 5 || s.terminal())
                            throw std::invalid_argument(
                                "sample-network requires nonterminal standard board");
                        engine.network_states.clear();
                        engine.capture_network = true;
                        auto result = engine.search(s, input.value("ms", 1000));
                        engine.capture_network = false;
                        json out = report(result);
                        out["network_states"] = json::array();
                        for (const auto &state : engine.network_states)
                            out["network_states"].push_back({{"mask", std::to_string(state.mask)},
                                                             {"own", state.own},
                                                             {"other", state.other}});
                        std::cout << out.dump() << std::endl;
                    } else if (mode == "--features")
                        std::cout << feature_json(Features(g, s)).dump() << std::endl;
                    else if (mode == "--infer") {
                        if (!engine.network.ready)
                            throw std::runtime_error("inference requires weights");
#ifdef PENCIL_D4_NEURAL_CACHE
                        auto p = d4_predict(g, engine.network, s);
#else
                    auto p = engine.network.predict(Features(g, s));
#endif
                        std::cout
                            << json({{"logits", p.logits}, {"win", p.win}, {"margin", p.margin}}).dump()
                            << std::endl;
                    } else if (mode == "--infer-profile") {
                        if (!engine.network.ready)
                            throw std::runtime_error("inference requires weights");
                        int repeats = input.value("repeats", 128);
                        if (repeats < 1 || repeats > 100000)
                            throw std::invalid_argument("invalid inference repeats");
                        Features f(g, s);
                        InferenceProfile profile;
                        Prediction p;
                        for (int i = 0; i < 2; i++)
                            p = engine.network.predict(f);
                        auto begin = Clock::now();
                        for (int i = 0; i < repeats; i++)
                            p = engine.network.predict(f);
                        double elapsed =
                            std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
                        engine.network.predict(f, &profile);
                        std::cout << json({{"logits", p.logits},
                                           {"win", p.win},
                                           {"margin", p.margin},
                                           {"repeats", repeats},
                                           {"elapsed_ms", elapsed},
                                           {"stage_ms", profile.milliseconds}})
                                         .dump()
                                  << std::endl;
                    }
#ifdef PENCIL_TIME_MEASURE
                    else if (mode == "--measure-time") {
                        if (w != 5 || h != 5 || s.terminal())
                            throw std::invalid_argument("invalid timing root");
                        const int ms = input.at("ms").get<int>();
                        const bool tree = input.value("tree", false);
                        engine.idle_core_leaves = tree && engine.auxiliary_proof;
                        engine.tree_prune = tree;
                        engine.measurement_checkpoints_ms =
                            input.value("checkpoints_ms", std::vector<int>{});
                        engine.measurement_stop_on_proof = !tree;
                        engine.early_proof_budget_ms = tree ? 0 : ms * 85 / 100;
                        auto result = engine.search(s, ms, false, 0, tree);
                        std::cout << report(result).dump() << std::endl;
                    }
#endif
                    else if (mode == "--analyze" || mode == "--analyze-visits" ||
                             mode == "--analyze-no-root-proof") {
                        if (w != 5 || h != 5 || s.terminal())
                            throw std::invalid_argument("analyze requires nonterminal standard board");
                        uint64_t visits =
                            mode == "--analyze-visits" ? input.at("visits").get<uint64_t>() : 0;
                        if (mode == "--analyze-visits" && !visits)
                            throw std::invalid_argument(
                                "analyze-visits requires a positive visit limit");
                        bool skip_root = mode != "--analyze";
                        engine.early_proof_budget_ms = input.value("root_proof_ms", 0);
                        if (engine.early_proof_budget_ms < 0 ||
                            engine.early_proof_budget_ms > input.value("ms", 100))
                            throw std::invalid_argument("invalid root proof budget");
                        auto result = engine.search(s, input.value("ms", 100), false, visits, skip_root);
                        std::cout << report(result).dump() << std::endl;
                        if (ponder_enabled && result.move >= 0) {
                            s.apply(geometry, result.move);
                            ponder.start(s, engine.proof, engine.auxiliary_solver.get(), ponder_from);
                        }
                    } else if (mode == "--sample-tree") {
                        if (w != 5 || h != 5 || s.terminal())
                            throw std::invalid_argument(
                                "sample-tree requires nonterminal standard board");
                        auto result = engine.search(s, input.value("ms", 100), true,
                                                    input.value("visits", uint64_t(0)), true);
                        json out = report(result);
                        out["deep_samples"] = json::array();
                        for (const auto &sample : result.deep_samples)
                            out["deep_samples"].push_back({{"mask", std::to_string(sample.state.mask)},
                                                           {"own", sample.state.own},
                                                           {"other", sample.state.other},
                                                           {"visits", sample.visits},
                                                           {"depth", sample.depth},
                                                           {"root_move", sample.root_move}});
                        std::cout << out.dump() << std::endl;
                    } else
                        throw std::invalid_argument("unknown mode");
                    continue;
                }
                json request;
                if (input.contains("requests")) {
                    mask = 0;
                    for (auto &r : input["requests"]) {
                        int e = geometry.edge(r.value("x", -1), r.value("y", -1));
                        if (e >= 0)
                            mask |= Mask(1) << e;
                    }
                    for (auto r : input.value("responses", json::array())) {
                        if (r.contains("response"))
                            r = r["response"];
                        int e = geometry.edge(r.value("x", -1), r.value("y", -1));
                        if (e >= 0)
                            mask |= Mask(1) << e;
                    }
                    request = input["requests"].back();
                } else
                    request = input.at("request");
                const bool pass = request.value("pass", 0) != 0;
#ifdef PENCIL_DIAGNOSTICS
                request_pass = pass;
                pass_known = true;
#endif
                me = request.value("me", me);
                int e = geometry.edge(request.value("x", -1), request.value("y", -1));
                if (e >= 0)
                    mask |= Mask(1) << e;
                int x = -1, y = -1;
#ifdef PENCIL_DIAGNOSTICS
                stage = "parse_pass_and_scores";
#endif
                State ponder_state{geometry.full, 0, 0};
                MarginChoice margin_choice;
                TimePlan table_plan;
                int cached_winning_move = -1;
                bool table_cached_loss = false;
                int margin_fallback = -1;
                const int free_edges = geometry.edges - pc(mask);
                auto refine_until = [&](bool preserve_win) {
                    auto until =
                        use_table
                            ? start + std::chrono::milliseconds(preserve_win ? table_plan.win_margin_ms
                                                                             : table_plan.margin_ms)
                            : refinement_deadline(
                                  start, clock_seconds - spent,
                                  std::min(clock_seconds >= 900 ? 12. : 60., clock_seconds / 15),
                                  free_edges);
#ifdef PENCIL_EVAL_BUDGET
                    if (eval_refinement_ms)
                        until = std::min(until,
                                         Clock::now() + std::chrono::milliseconds(eval_refinement_ms));
#endif
                    return until;
                };
                auto refine_margin = [&](State state, int fallback, bool proven_win = false,
                                         double proof_ms = 0., bool anytime = false) {
                    margin_fallback = fallback;
                    margin_choice =
                        improve_full_margin(geometry, engine.proof, state, fallback,
                                            refine_until(anytime), proven_win, proof_ms, anytime);
                };
                if (ponder_enabled && pass && request.contains("scores") && me >= 0 && me < 2) {
                    const auto &scores = request["scores"];
                    if (scores.is_array() && scores.size() == 2 && scores[0].is_number_integer() &&
                        scores[1].is_number_integer())
                        ponder_state = {mask, scores[1 - me].get<int>(), scores[me].get<int>()};
                }
                if (!pass) {
                    auto scores = request.at("scores");
                    State s{mask, scores[me].get<int>(), scores[1 - me].get<int>()};
                    if (use_table) {
                        const int remaining_ms = int(std::max(0., clock_seconds - spent) * 1000.);
                        const auto bounds = engine.proof.bounds(s.mask);
                        const int lead = s.own - s.other;
                        const bool cached_win = lead + bounds.lower > 0;
                        const bool cached_loss = lead + bounds.upper <= 0;
                        table_cached_loss = cached_loss;
                        if (!s.terminal() && !cached_loss && pc(mask) >= ponder_from) {
                            for (Mask moves = geometry.full & ~s.mask; moves; moves &= moves - 1) {
                                const int action = bit(moves);
                                const auto child = move_margin_bounds(geometry, engine.proof, s, action);
                                if (lead + child.lower > 0) {
                                    cached_winning_move = action;
                                    break;
                                }
                            }
                        }
                        table_plan =
                            plan_time(pc(mask), remaining_ms, s.terminal(), cached_win, cached_loss,
                                      speed_permil, table_previous_win && !cached_loss);
                    }
                    // pencil_full keeps requesting moves after one side reaches 13 boxes. The result is
                    // already fixed then, but an answer of (-1,-1) would be an illegal move and a
                    // technical loss, so always return a legal edge while the board has one.
                    if (s.terminal() && mask != geometry.full) {
                        int pick = -1, best = -1000;
                        for (int k = 0; k < geometry.edges; k++)
                            if (!(mask >> k & 1)) {
                                int score = 20 * geometry.gain(mask, k) - 5 * geometry.thirds(mask, k);
                                if (score > best) {
                                    best = score;
                                    pick = k;
                                }
                            }
                        if (max_margin && s.own >= 0 && s.other >= 0 &&
                            s.own + s.other == geometry.completed(s.mask))
                            refine_margin(s, pick, false, 0., use_table && s.own >= 13);
                        e = margin_choice.certified ? margin_choice.move : pick;
                        auto xy = geometry.xy[e];
                        x = xy.first;
                        y = xy.second;
                        mask |= Mask(1) << e;
                    } else if (!s.terminal() && mask != geometry.full) {
                        if (memory_pending && handshake) {
                            engine.nodes.clear();
                            engine.arcs.clear();
                            engine.expanded.clear();
                            engine.configure_memory(tree_scale, proof_mib, neural_entries, true);
                            memory_pending = false;
                        }
                        int safe = 0;
                        for (int k = 0; k < 60; k++)
                            safe +=
                                !(mask >> k & 1) && !geometry.gain(mask, k) && !geometry.thirds(mask, k);
                        int ms = table_plan.search_ms, window_ms = 0;
                        bool opening_extended = false;
                        engine.early_proof_budget_ms = 0;
                        if (!use_table) {
                            const auto budget =
                                protocol_budget(clock_seconds, spent, first_ms, handshake, pc(mask),
                                                safe, early_bank_used);
                            int degree2 = 0;
                            for (int b = 0; b < geometry.boxes; b++)
                                degree2 += pc(geometry.box[b] & ~mask) == 2;
                            ms = budget.milliseconds;
                            engine.early_proof_budget_ms =
                                early_proof_budget(engine.early_proof_policy, pc(mask), degree2,
                                                   budget.remaining, early_proof_spent_ms);
                            if (engine.early_proof_budget_ms) {
                                ms = std::max(ms, int(std::ceil(engine.early_proof_budget_ms / .85)));
                                ms = std::min(ms, int(budget.remaining * 1000));
                            }
                            window_ms = window15_budget(clock_seconds, pc(mask), budget.remaining,
                                                        window15_enabled && engine.auxiliary_proof &&
                                                            engine.early_proof_policy == 0);
                            if (window_ms) {
                                ms = window_ms;
                                engine.early_proof_budget_ms = concentrated_proof_budget(window_ms);
                            }
                            // Optional longer tree search before the proof windows (at most 5% of the
                            // remaining clock per move). Where this lengthens a move below 15 drawn
                            // edges, the root proof (which cannot finish that early) is skipped so the
                            // time goes to the tree.
                            const int opening_target =
                                opening_ms > 0 && clock_seconds >= 900 && pc(mask) >= opening_from &&
                                        pc(mask) < 16 && budget.remaining >= 200.
                                    ? std::min(opening_ms, int(budget.remaining * .05 * 1000.))
                                    : 0;
                            opening_extended = opening_target > ms;
                            if (opening_extended)
                                ms = opening_target;
                        } else {
                            const auto elapsed_ms =
                                std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() -
                                                                                      start)
                                    .count();
                            ms = int(std::max<int64_t>(0, ms - elapsed_ms));
                        }
#ifdef PENCIL_DIAGNOSTICS
                        window15_ms = window_ms;
                        if (window_ms) {
                            // Peek at the same auxiliary table the position-first search will use.
                            const auto b = engine.auxiliary_solver->bounds(s.mask);
                            const int d = s.own - s.other;
                            window15_cached_root = {{"lower", b.lower},
                                                    {"upper", b.upper},
                                                    {"status", d + b.lower > 0    ? 1
                                                               : d + b.upper <= 0 ? -1
                                                                                  : 0}};
                        }
                        stage = "search";
                        trusted_state = s.own >= 0 && s.other >= 0 && s.own <= 25 && s.other <= 25 &&
                                        s.own + s.other == geometry.completed(mask);
                        fallback_state = s;
                        diagnostic = {
                            {"root_mask", std::to_string(mask)}, {"own", s.own}, {"other", s.other}};
                        planned_ms = std::max(1, ms);
#ifdef PENCIL_TEST_DIAGNOSTIC_EXCEPTION
                        static int test_calls = 0;
                        if (++test_calls == 2)
                            throw std::runtime_error("diagnostic exception test");
#endif
#endif
#ifdef PENCIL_EVAL_BUDGET
                        if (eval_move_ms) {
                            ms = std::min(ms, eval_move_ms);
                            engine.early_proof_budget_ms =
                                std::min(engine.early_proof_budget_ms, std::max(1, ms * 85 / 100));
                        }
#endif
                        SearchResult result;
                        if (use_table && cached_winning_move >= 0) {
                            result.move = cached_winning_move;
                            result.proven_win = true;
                            result.value = 1;
                            result.policy[result.move] = 1;
                            result.first_solver_proof_ms =
                                std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                            result.stop_reason = "cached_win_proof";
                        } else if (use_table && ms == 0) {
                            int best = -1000;
                            for (int k = 0; k < geometry.edges; k++)
                                if (!(s.mask >> k & 1)) {
                                    const int score =
                                        20 * geometry.gain(s.mask, k) - 5 * geometry.thirds(s.mask, k);
                                    if (score > best) {
                                        best = score;
                                        result.move = k;
                                    }
                                }
                            result.stop_reason = "clock_reserve";
                        } else {
                            const bool skip_root = skip_online_root_proof ||
                                                   (use_table ? table_plan.root_proof_permil == 0
                                                              : opening_extended && pc(mask) < 15);
                            const auto deadline =
                                use_table ? start + std::chrono::milliseconds(table_plan.search_ms)
                                          : Clock::time_point::max();
                            result = engine.search(s, std::max(1, ms), false, 0, skip_root,
                                                   use_table ? table_plan.root_proof_permil : -1,
                                                   deadline, table_cached_loss);
                        }
                        if (use_table && result.proven_win)
                            table_previous_win = true;
                        if (!window_ms && engine.early_proof_budget_ms)
                            early_proof_spent_ms += result.proof_wall_ms;
                        const Mask legal = geometry.full & ~s.mask;
                        const bool all_losing =
                            !result.proven_win &&
                            (result.exact || legal == (legal & result.proven_losing));
                        if (max_margin && (result.proven_win || (all_losing && pc(s.mask) >= 30)) &&
                            !result.auxiliary_failed && (!use_table || !result.exact)) {
                            const double proof_ms = result.first_solver_proof_ms >= 0
                                                        ? result.first_solver_proof_ms
                                                        : result.elapsed_ms;
                            refine_margin(s, result.move, result.proven_win, proof_ms,
                                          use_table && result.proven_win);
                            if (margin_choice.certified) {
                                const int margin = s.own - s.other + margin_choice.future_margin;
                                if ((margin > 0) != result.proven_win) {
                                    margin_choice.certified = margin_choice.settled = false;
                                    margin_choice.failed = true;
                                } else {
                                    result.move = margin_choice.move;
                                    result.exact = margin_choice.settled;
                                    result.margin = margin_choice.future_margin;
                                    result.policy.fill(0);
                                    result.policy[result.move] = 1;
                                    result.value = margin > 0 ? 1 : -1;
                                }
                            }
                        }
#ifdef PENCIL_DIAGNOSTICS
                        planned_ms = std::max(1, ms);
                        diagnostic_search = result;
                        searched = true;
                        diagnostic = {
                            {"root_mask", std::to_string(mask)}, {"own", s.own}, {"other", s.other}};
#endif
                        e = result.move;
                        if (e < 0 || mask >> e & 1)
                            throw std::runtime_error("search returned illegal edge");
                        auto xy = geometry.xy[e];
                        x = xy.first;
                        y = xy.second;
                        mask |= Mask(1) << e;
                        if (ponder_enabled) {
                            s.apply(geometry, e);
                            ponder_state = s;
                        }
                    }
                }
                json response = {{"response", {{"x", x}, {"y", y}}}};
#ifdef PENCIL_DIAGNOSTICS
                diagnostic.update(runtime_diagnostics());
                diagnostic["proof_table_bytes"] = engine.proof.table_size() * sizeof(ExactSolver::Entry);
                diagnostic["auxiliary_table_bytes"] =
                    engine.auxiliary_solver
                        ? engine.auxiliary_solver->table_size() * sizeof(ExactSolver::Entry)
                        : 0;
                diagnostic["workers"] = engine.workers + int(engine.auxiliary_proof);
                diagnostic["primary_workers"] = engine.workers;
                diagnostic["auxiliary_proof_enabled"] = engine.auxiliary_proof;
                diagnostic["planned_ms"] = planned_ms;
                diagnostic["early_proof_policy"] = engine.early_proof_policy;
                diagnostic["early_proof_budget_ms"] = engine.early_proof_budget_ms;
                diagnostic["early_proof_spent_ms"] = early_proof_spent_ms;
                diagnostic["spent_before_seconds"] = spent;
                diagnostic["searched"] = searched;
                diagnostic["search_ms"] = diagnostic_search.elapsed_ms;
                diagnostic["remaining_clock_seconds"] = std::max(0., clock_seconds - spent);
                diagnostic["search"] = report(diagnostic_search);
                diagnostic["proof_nodes"] = diagnostic_search.proof_nodes;
                diagnostic["simulations"] = diagnostic_search.simulations;
                diagnostic["rebuilds"] = diagnostic_search.rebuilds;
                if (emit_diagnostics)
                    response["debug"] = diagnostic;
#endif
#ifdef PENCIL_DIAGNOSTICS
                if (emit_diagnostics) {
                    if (use_table)
                        response["debug"]["time_policy"] = {
                            {"name", "table"},
                            {"search_ms", table_plan.search_ms},
                            {"root_proof_permil", table_plan.root_proof_permil},
                            {"margin_ms", table_plan.margin_ms},
                            {"win_margin_ms", table_plan.win_margin_ms},
                            {"reserve_ms", table_plan.reserve_ms},
                            {"speed_permil", speed_permil}};
                    response["debug"]["max_margin"] = {
                        {"enabled", max_margin},
                        {"used", margin_choice.certified},
                        {"settled", margin_choice.settled},
                        {"failed", margin_choice.failed},
                        {"ms", margin_choice.ms},
                        {"nodes", margin_choice.nodes},
                        {"fallback_move", margin_fallback},
                        {"move", margin_choice.move},
                        {"future_margin",
                         margin_choice.settled ? json(margin_choice.future_margin) : json(nullptr)},
                        {"guarantee",
                         margin_choice.move >= 0 ? json(margin_choice.future_margin) : json(nullptr)},
                        {"initial_guarantee", margin_choice.move >= 0
                                                  ? json(margin_choice.initial_guarantee)
                                                  : json(nullptr)},
                        {"probes", margin_choice.probes},
                        {"improvements", margin_choice.improvements},
                        {"reserve_seconds",
                         use_table ? table_plan.reserve_ms / 1000.
                                   : std::min(clock_seconds >= 900 ? 12. : 60., clock_seconds / 15) +
                                         10. * std::max(0, free_edges - 1)}};
                    response["debug"]["window15_ms"] = window15_ms;
                    response["debug"]["early_bank_used"] = early_bank_used;
                    if (window15_ms)
                        response["debug"]["window15_cached_root"] = window15_cached_root;
                }
#if defined(PENCIL_TRANSFORMER) && (defined(_BOTZONE_ONLINE) || defined(BOTARENA_ONLINE))
                // Stock platform launch has no arguments. Attach only the small SIMD status
                // to moves, keeping the verbose per-search report gated as before.
                else if (searched)
                    response["debug"] = transformer_diagnostics();
#endif
                if (emit_diagnostics && ponder_enabled)
                    response["debug"]["ponder"] = {
                        {"started", previous_ponder.started},
                        {"auxiliary_started", previous_ponder.auxiliary_started},
                        {"failed", previous_ponder.failed},
                        {"auxiliary_failed", previous_ponder.auxiliary_failed},
                        {"drawn", previous_ponder.drawn},
                        {"nodes", previous_ponder.nodes},
                        {"auxiliary_nodes", previous_ponder.auxiliary_nodes},
                        {"join_ms", previous_ponder.join_ms}};
#endif
                std::cout << response.dump() << '\n';
                if (!handshake) {
                    std::cout << ">>>BOTZONE_REQUEST_KEEP_RUNNING<<<\n";
                    handshake = true;
                }
                std::cout.flush();
                spent += std::chrono::duration<double>(Clock::now() - start).count();
                if (use_table)
                    spent += time_data::request_guard_ms / 1000.;
                if (ponder_enabled)
                    ponder.start(ponder_state, engine.proof, engine.auxiliary_solver.get(), ponder_from);
#ifdef PENCIL_DIAGNOSTICS
            } catch (const std::exception &error) {
                if (offline)
                    throw;
                diagnostic.update(runtime_diagnostics());
                diagnostic["caught_exception"] = std::string(error.what()).substr(0, 256);
                diagnostic["failure_stage"] = stage;
                diagnostic["root_mask"] = std::to_string(mask);
                diagnostic["state_validated"] = trusted_state;
                diagnostic["planned_ms"] = planned_ms;
                diagnostic["early_proof_policy"] = engine.early_proof_policy;
                diagnostic["early_proof_budget_ms"] = engine.early_proof_budget_ms;
                diagnostic["early_proof_spent_ms"] = early_proof_spent_ms;
                diagnostic["workers"] = engine.workers + int(engine.auxiliary_proof);
                diagnostic["primary_workers"] = engine.workers;
                diagnostic["auxiliary_proof_enabled"] = engine.auxiliary_proof;
                int fallback = -1, best = -1000;
                if (pass_known && !request_pass && mask != geometry.full)
                    for (int e = 0; e < geometry.edges; e++)
                        if (!(mask >> e & 1)) {
                            int score = 20 * geometry.gain(mask, e) - 5 * geometry.thirds(mask, e);
                            if (score > best) {
                                best = score;
                                fallback = e;
                            }
                        }
                int x = -1, y = -1;
                if (fallback >= 0) {
                    auto xy = geometry.xy[fallback];
                    x = xy.first;
                    y = xy.second;
                    mask |= Mask(1) << fallback;
                }
                diagnostic["fallback_move"] = fallback;
                json fallback_response = {{"response", {{"x", x}, {"y", y}}}};
                if (emit_diagnostics)
                    fallback_response["debug"] = diagnostic;
                std::cout << fallback_response.dump() << '\n';
                if (!handshake) {
                    std::cout << ">>>BOTZONE_REQUEST_KEEP_RUNNING<<<\n";
                    handshake = true;
                }
                std::cout.flush();
                spent += std::chrono::duration<double>(Clock::now() - start).count();
                if (use_table)
                    spent += time_data::request_guard_ms / 1000.;
                if (ponder_enabled && fallback >= 0 && !(fallback_state.mask >> fallback & 1)) {
                    fallback_state.apply(geometry, fallback);
                    if (fallback_state.mask == mask)
                        ponder.start(fallback_state, engine.proof, engine.auxiliary_solver.get(),
                                     ponder_from);
                }
            }
#endif
        }
        ponder.finish();
    } catch (std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
