#pragma once
#include "../model/interface.hpp"
#include "../game/features.hpp"

namespace pencil {
// Physical D4 only: the exact solver's corner-edge equivalence is not used.
struct D4Orientation {
    State canonical;
    int to_canonical = 0;
};
inline D4Orientation d4_orientation(const Geometry &g, State s) {
    D4Orientation result{s, 0};
    int count = g.w == g.h ? 8 : 4;
    for (int k = 1; k < count; k++) {
        Mask m = g.transformed(s.mask, k);
        if (m < result.canonical.mask) {
            result.canonical.mask = m;
            result.to_canonical = k;
        }
    }
    return result;
}
inline Prediction d4_stabilize(const Geometry &g, State canonical, const Prediction &p) {
    Prediction result = p;
    std::array<double, 60> sums{};
    int count = g.w == g.h ? 8 : 4, stabilizers = 0;
    for (int k = 0; k < count; k++)
        if (g.transformed(canonical.mask, k) == canonical.mask) {
            stabilizers++;
            for (int e = 0; e < g.edges; e++)
                sums[e] += p.logits[g.symmetry[k][e]];
        }
    for (int e = 0; e < g.edges; e++)
        result.logits[e] = float(sums[e] / stabilizers);
    return result;
}
inline Prediction d4_restore(const Geometry &g, const D4Orientation &o, const Prediction &canonical) {
    Prediction result = canonical;
    for (int e = 0; e < g.edges; e++)
        result.logits[e] = canonical.logits[g.symmetry[o.to_canonical][e]];
    return result;
}
template <class Evaluator>
inline Prediction d4_predict(const Geometry &g, const Evaluator &network, State s) {
    auto orientation = d4_orientation(g, s);
    auto canonical = network.predict(Features(g, orientation.canonical));
    return d4_restore(g, orientation, d4_stabilize(g, orientation.canonical, canonical));
}
} // namespace pencil
