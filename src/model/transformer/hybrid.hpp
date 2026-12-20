#pragma once
// The current small network blended with a compact transformer.  The transformer is used for positions
// with min_drawn..max_drawn drawn edges; elsewhere, and on a CPU without AVX2/FMA, only the small
// network runs.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include "../early/evaluator.hpp"
#include "network.hpp"

namespace pencil {
struct HybridNetwork {
    EarlyNetwork early;
    bool ready = false;
    std::string version = "hybrid-unloaded";
    float value_weight = .9f, policy_weight = .5f;
    int min_drawn = 8, max_drawn = 25; // training data starts at 8 drawn edges
    static bool simd() { return EarlyNetwork::simd(); }

    struct TransformerStatus {
        const char *isa;
        const char *selftest;
        double selftest_ms;
        bool wide = false;
        bool reference_layout = false;
    };

  private:
    static const Geometry &transformer_geometry() {
        static const Geometry geometry;
        return geometry;
    }
    static pencil_tf::Network &transformer_model() {
        // The leaf worker and the search thread must not share mutable scratch space.
        static thread_local std::unique_ptr<pencil_tf::Network> model;
        if (!model)
            model = std::make_unique<pencil_tf::Network>();
        return *model;
    }

    static __attribute__((noinline)) TransformerStatus select_transformer() {
        if (!simd())
            return {"disabled", "unsupported", 0};
#ifdef PENCIL_FORCE_AVX2
        return {"avx2", "forced", 0};
#else
        if (!__builtin_cpu_supports("avx512f"))
            return {"avx2", "unsupported", 0};
        const auto start = Clock::now();
        auto elapsed = [&] {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };
        try {
            auto &model = transformer_model();
            const auto &geometry = transformer_geometry();
            // Legal prefixes containing scattered edges and captures. The last block has
            // 53, 43 and 36 query rows. The AVX2 reference uses the original key layout
            // loop, so the comparison also covers the new transpose on the wide path.
            constexpr int moves[] = {0,  30, 5, 31, 14, 50, 19, 51, 29, 59, 4,  35, 25,
                                     54, 1,  3, 41, 58, 20, 22, 26, 34, 42, 44, 55};
            State state;
            double ms = 0;
            for (int i = 0; i < 25; i++) {
                state.apply(geometry, moves[i]);
                if (i != 7 && i != 17 && i != 24)
                    continue;
                const EarlyDescriptor descriptor(geometry, state);
                const auto reference =
                    model.evaluate<false, true>(descriptor, state.mask, state.own, state.other);
                const auto candidate =
                    model.evaluate<true>(descriptor, state.mask, state.own, state.other);
                // Compare each field's object representation without any struct padding.
                if (std::memcmp(&reference.logit, &candidate.logit, sizeof(float)) ||
                    std::memcmp(&reference.probability, &candidate.probability, sizeof(float)) ||
                    std::memcmp(reference.logits.data(), candidate.logits.data(),
                                reference.logits.size() * sizeof(float)))
                    return {"avx2", "mismatch", elapsed(), false, true};
                ms = elapsed();
                if (ms >= 50.)
                    return {"avx2", "timeout", ms, false, true};
            }
            return {"avx512", "passed", ms, true};
        } catch (...) {
            return {"avx2", "error", elapsed(), false, true};
        }
#endif
    }

  public:
    static const TransformerStatus &transformer_status() {
        // C++ local static initialization publishes a single immutable decision to all threads.
        static const TransformerStatus status = select_transformer();
        return status;
    }
    void load_clet(const std::string &path) {
        early.load_clet(path);
        ready = early.ready;
        version = "tf:" + early.version;
    }
    bool root_proof_logits(const Geometry &g, const State &s, std::array<float, 60> &logits) const {
        return early.root_proof_logits(g, s, logits);
    }
    Prediction predict(const Features &f, InferenceProfile *profile = nullptr) const {
        Prediction p = early.predict(f, profile);
        State s;
        for (int e = 0; e < 60; e++)
            if (f.actions[e][0] < .5f)
                s.mask |= Mask(1) << e;
        s.own = int(std::lround(f.global[0] * 25));
        s.other = int(std::lround(f.global[1] * 25));
        const int drawn = pc(s.mask);
        if (drawn < min_drawn || drawn > max_drawn || s.terminal() ||
            (value_weight <= 0 && policy_weight <= 0) || !simd())
            return p;
#ifndef PENCIL_FORCE_AVX2
        static const auto &status = transformer_status();
#endif
        auto &model = transformer_model();
        const EarlyDescriptor descriptor(transformer_geometry(), s);
#ifndef PENCIL_FORCE_AVX2
        const auto t = status.wide ? model.evaluate<true>(descriptor, s.mask, s.own, s.other)
                       : status.reference_layout
                           ? model.evaluate<false, true>(descriptor, s.mask, s.own, s.other)
                           : model.evaluate<false>(descriptor, s.mask, s.own, s.other);
#else
        const auto t = model.evaluate<false>(descriptor, s.mask, s.own, s.other);
#endif
        p.win = p.margin = (1 - value_weight) * p.win + value_weight * (2 * t.probability - 1);
        if (policy_weight > 0) {
            // Mix the two policy distributions over the legal edges.
            float old_max = -1e30f, new_max = -1e30f;
            for (int e = 0; e < 60; e++)
                if (!(s.mask >> e & 1)) {
                    old_max = std::max(old_max, p.logits[e]);
                    new_max = std::max(new_max, t.logits[e]);
                }
            std::array<float, 60> a{}, b{};
            float old_sum = 0, new_sum = 0;
            for (int e = 0; e < 60; e++)
                if (!(s.mask >> e & 1)) {
                    a[e] = std::exp(p.logits[e] - old_max);
                    old_sum += a[e];
                    b[e] = std::exp(t.logits[e] - new_max);
                    new_sum += b[e];
                }
            for (int e = 0; e < 60; e++)
                if (!(s.mask >> e & 1))
                    p.logits[e] = std::log((1 - policy_weight) * a[e] / old_sum +
                                           policy_weight * b[e] / new_sum + 1e-12f);
        }
        return p;
    }
};
} // namespace pencil
