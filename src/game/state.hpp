#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace pencil {
using Mask = uint64_t;
inline int pc(Mask x) {
    return __builtin_popcountll(x);
}
inline int bit(Mask x) {
    return __builtin_ctzll(x);
}
inline uint64_t cache_mix(uint64_t x) {
#ifdef PENCIL_MIXED_HASH
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
#endif
    return x;
}
using Clock = std::chrono::steady_clock;

struct Geometry {
    int w, h, edges, boxes, horiz;
    Mask full;
    std::array<Mask, 25> box{};
    std::array<std::array<int, 2>, 60> adjacent{};
    std::array<std::array<int, 4>, 25> sides{};
    std::array<std::pair<int, int>, 60> xy{};
    std::array<std::array<int, 60>, 8> symmetry{};
#ifdef PENCIL_FAST_GEOMETRY
#ifdef PENCIL_PROOF_SYMMETRY_ROWS
    struct alignas(64) SymmetryRow {
        std::array<Mask, 8> masks;
    };
    std::vector<SymmetryRow> symmetry_lut;
#else
    std::vector<Mask> symmetry_lut;
#endif
#endif
    std::array<std::pair<int, int>, 4> corners{};
    Geometry(int width = 5, int height = 5)
        : w(width), h(height), edges(width * (height + 1) + (width + 1) * height), boxes(width * height),
          horiz(width * (height + 1)) {
        if (w < 1 || h < 1 || w > 5 || h > 5)
            throw std::invalid_argument("board dimensions");
        full = (Mask(1) << edges) - 1;
        for (auto &a : adjacent)
            a = {-1, -1};
        for (int r = 0; r <= h; r++)
            for (int c = 0; c < w; c++)
                xy[r * w + c] = {2 * c + 1, 2 * r};
        for (int r = 0; r < h; r++)
            for (int c = 0; c <= w; c++)
                xy[horiz + r * (w + 1) + c] = {2 * c, 2 * r + 1};
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++) {
                int b = r * w + c;
                sides[b] = {r * w + c, horiz + r * (w + 1) + c + 1, (r + 1) * w + c,
                            horiz + r * (w + 1) + c};
                for (int e : sides[b]) {
                    box[b] |= Mask(1) << e;
                    auto &a = adjacent[e];
                    if (a[0] < 0)
                        a[0] = b;
                    else
                        a[1] = b;
                }
            }
        corners = {std::pair<int, int>{0, horiz},
                   {w - 1, horiz + w},
                   {h * w, horiz + (h - 1) * (w + 1)},
                   {h * w + w - 1, horiz + (h - 1) * (w + 1) + w}};
        for (int s = 0; s < 8; s++)
            for (int e = 0; e < edges; e++) {
                auto [x, y] = xy[e];
                if (w == h) {
                    if (s >= 4)
                        x = 2 * w - x;
                    for (int k = 0; k < s % 4; k++) {
                        int t = x;
                        x = 2 * w - y;
                        y = t;
                    }
                } else {
                    if (s & 1)
                        x = 2 * w - x;
                    if (s & 2)
                        y = 2 * h - y;
                }
                symmetry[s][e] = edge(x, y);
            }
#ifdef PENCIL_FAST_GEOMETRY
#ifdef PENCIL_PROOF_SYMMETRY_ROWS
        symmetry_lut.resize(8 * 256);
        for (int chunk = 0; chunk < 8; chunk++)
            for (int v = 1; v < 256; v++) {
                int e = chunk * 8 + bit(Mask(v)), offset = chunk * 256;
                for (int s = 0; s < 8; s++)
                    symmetry_lut[offset + v].masks[s] = symmetry_lut[offset + (v & (v - 1))].masks[s] |
                                                        (e < edges ? Mask(1) << symmetry[s][e] : 0);
            }
#else
        symmetry_lut.resize(8 * 8 * 256);
        for (int s = 0; s < 8; s++)
            for (int chunk = 0; chunk < 8; chunk++)
                for (int v = 1; v < 256; v++) {
                    int e = chunk * 8 + bit(Mask(v));
                    size_t offset = (s * 8 + chunk) * 256;
                    symmetry_lut[offset + v] = symmetry_lut[offset + (v & (v - 1))] |
                                               (e < edges ? Mask(1) << symmetry[s][e] : 0);
                }
#endif
#endif
    }
    int edge(int x, int y) const {
        if (x < 0 || y < 0 || x > 2 * w || y > 2 * h || (x + y) % 2 != 1)
            return -1;
        return y % 2 == 0 ? (y / 2) * w + x / 2 : horiz + (y / 2) * (w + 1) + x / 2;
    }
    int completed(Mask m) const {
        int n = 0;
        for (int b = 0; b < boxes; b++)
            n += (m & box[b]) == box[b];
        return n;
    }
    int gain(Mask m, int e) const {
        if (m >> e & 1)
            return 0;
        int q = 0;
        for (int b : adjacent[e])
            if (b >= 0) {
#ifdef PENCIL_FAST_GEOMETRY
                Mask missing = box[b] & ~m;
                q += missing && !(missing & (missing - 1));
#else
                q += pc(box[b] & ~m) == 1;
#endif
            }
        return q;
    }
    int thirds(Mask m, int e) const {
        int q = 0;
        for (int b : adjacent[e])
            if (b >= 0) {
#ifdef PENCIL_FAST_GEOMETRY
                Mask missing = box[b] & ~m, rest = missing & (missing - 1);
                q += rest && !(rest & (rest - 1));
#else
                q += pc(box[b] & ~m) == 2;
#endif
            }
        return q;
    }
    Mask transformed(Mask m, int s) const {
        Mask t = 0;
#ifdef PENCIL_FAST_GEOMETRY
#ifdef PENCIL_PROOF_SYMMETRY_ROWS
        for (int chunk = 0; chunk < 8; chunk++)
            t |= symmetry_lut[chunk * 256 + ((m >> (chunk * 8)) & 255)].masks[s];
#else
        const Mask *table = symmetry_lut.data() + s * 8 * 256;
        for (int chunk = 0; chunk < 8; chunk++)
            t |= table[chunk * 256 + ((m >> (chunk * 8)) & 255)];
#endif
#else
        while (m) {
            int e = bit(m);
            m &= m - 1;
            t |= Mask(1) << symmetry[s][e];
        }
#endif
        return t;
    }
    Mask canonical(Mask m, bool corner_equivalence = true) const {
        Mask best = full;
        int count = w == h ? 8 : 4;
        for (int s = 0; s < count; s++) {
            Mask t = transformed(m, s);
            if (corner_equivalence && w >= 2 && h >= 2)
                for (auto [a, b] : corners) {
                    const Mask low = Mask(1) << std::min(a, b), high = Mask(1) << std::max(a, b);
                    // The only case that changes is the higher of the two edges drawn alone.
                    if ((t & (low | high)) == high)
                        t ^= low | high;
                }
            best = std::min(best, t);
        }
        return best;
    }
#if defined(PENCIL_FAST_GEOMETRY) && defined(PENCIL_PROOF_SYMMETRY_ROWS)
    Mask proof_canonical(Mask m) const {
        if (w != 5 || h != 5)
            return canonical(m);
        // A row contains the eight transforms of one input byte. Combining rows
        // reads one cache line per byte and lets the compiler OR multiple lanes.
        std::array<Mask, 8> frames{};
        for (int chunk = 0; chunk < 8; chunk++) {
            const auto &row = symmetry_lut[chunk * 256 + (m & 255)].masks;
            for (int s = 0; s < 8; s++)
                frames[s] |= row[s];
            m >>= 8;
        }
        Mask best = full;
        for (Mask t : frames) {
            // Corner pairs are (0,30), (4,35), (25,54) and (29,59).
            // Move a lone vertical edge to the horizontal edge of the same corner.
            const Mask low30 = (t >> 30) & ~t & ((Mask(1) << 0) | (Mask(1) << 29));
            const Mask low31 = (t >> 31) & ~t & (Mask(1) << 4);
            const Mask low29 = (t >> 29) & ~t & (Mask(1) << 25);
            t ^= low30 | (low30 << 30) | low31 | (low31 << 31) | low29 | (low29 << 29);
            best = std::min(best, t);
        }
        return best;
    }
#endif
};

// Scores are always relative to the current player. A non-capture swaps them.
struct State {
    Mask mask = 0;
    int own = 0, other = 0;
    struct Undo {
        Mask mask;
        int own, other;
    };
    Undo apply(const Geometry &g, int e) {
        if (e < 0 || e >= g.edges || (mask >> e & 1))
            throw std::invalid_argument("illegal edge");
        Undo u{mask, own, other};
        int q = g.gain(mask, e);
        mask |= Mask(1) << e;
        if (q)
            own += q;
        else
            std::swap(own, other);
        return u;
    }
    void undo(Undo u) {
        mask = u.mask;
        own = u.own;
        other = u.other;
    }
    bool terminal() const { return own >= 13 || other >= 13; }
    float outcome() const { return own > other ? 1.f : -1.f; }
};

struct Topology {
    std::array<int, 25> degree{}, internal{}, boundary{}, component{};
    std::array<std::array<int, 25>, 25> distance{};
    std::array<Mask, 25> neighbours{};
    struct Component {
        std::vector<int> nodes;
        int links = 0, ports = 0, open = 0;
        bool chain = false, loop = false;
    };
    std::vector<Component> components;
    Topology(const Geometry &g, Mask m, bool compute_distance = true) {
        component.fill(-1);
        for (auto &row : distance)
            row.fill(99);
        for (int b = 0; b < g.boxes; b++)
            degree[b] = pc(g.box[b] & ~m);
        for (int e = 0; e < g.edges; e++)
            if (!(m >> e & 1)) {
                auto [a, b] = g.adjacent[e];
                if (b < 0)
                    boundary[a]++;
                else {
                    internal[a]++;
                    internal[b]++;
                    neighbours[a] |= Mask(1) << b;
                    neighbours[b] |= Mask(1) << a;
                }
            }
        for (int start = 0; start < g.boxes; start++)
            if (degree[start] && component[start] < 0) {
                int id = components.size();
                components.push_back({});
                auto &c = components.back();
                c.nodes.push_back(start);
                component[start] = id;
                for (size_t i = 0; i < c.nodes.size(); i++) {
                    int b = c.nodes[i];
                    c.links += internal[b];
                    c.ports += boundary[b];
                    c.open += degree[b] == 1;
                    Mask n = neighbours[b];
                    while (n) {
                        int j = bit(n);
                        n &= n - 1;
                        if (component[j] < 0) {
                            component[j] = id;
                            c.nodes.push_back(j);
                        }
                    }
                }
                c.links /= 2;
                bool alltwo = true, path = true;
                for (int b : c.nodes) {
                    alltwo &= degree[b] == 2;
                    path &= internal[b] <= 2;
                }
                c.chain = alltwo && path && c.ports == 2 && c.links == int(c.nodes.size()) - 1;
                c.loop = alltwo && c.ports == 0 && c.links == int(c.nodes.size());
            }
        if (compute_distance)
            for (int start = 0; start < g.boxes; start++)
                if (degree[start]) {
                    std::array<int, 25> queue{};
                    int head = 0, tail = 1;
                    queue[0] = start;
                    distance[start][start] = 0;
                    while (head < tail) {
                        int b = queue[head++];
                        Mask n = neighbours[b];
                        while (n) {
                            int j = bit(n);
                            n &= n - 1;
                            if (distance[start][j] == 99) {
                                distance[start][j] = distance[start][b] + 1;
                                queue[tail++] = j;
                            }
                        }
                    }
                }
    }
    bool bridge(int a, int b) const {
        if (a < 0 || b < 0)
            return false;
        Mask seen = Mask(1) << a;
        std::array<int, 25> q{};
        q[0] = a;
        int head = 0, tail = 1;
        while (head < tail) {
            int i = q[head++];
            Mask n = neighbours[i];
            if (i == a)
                n &= ~(Mask(1) << b);
            if (i == b)
                n &= ~(Mask(1) << a);
            n &= ~seen;
            while (n) {
                int j = bit(n);
                n &= n - 1;
                if (j == b)
                    return false;
                seen |= Mask(1) << j;
                q[tail++] = j;
            }
        }
        return true;
    }
};

} // namespace pencil
