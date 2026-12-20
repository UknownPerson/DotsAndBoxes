#pragma once
// Included inside namespace pencil after lab_speed.hpp. The loony-core decision
// depends on the position only through the multiset of chain lengths and loop
// lengths, and every recursive sub-position of that evaluation is such a
// multiset too. One per-solver table therefore remembers values of whole
// structures and of their substructures across calls; a hit still scans the
// components, because the reported move depends on the actual geometry.
// Nothing here is static or global: each solver instance owns its table.

struct LabParts {
    uint64_t w[3];
    LabParts() : w{0, 0, 0} {}
    static int shift(int p) { return p < 100 ? (p - 1) * 5 : (25 + ((p - 104) >> 1)) * 5; }
    void add(int p) {
        const int s = shift(p);
        w[s >> 6] += uint64_t(1) << (s & 63);
    }
    void drop(int p) {
        const int s = shift(p);
        w[s >> 6] -= uint64_t(1) << (s & 63);
    }
    bool same(const LabParts &o) const { return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2]; }
    uint64_t mix() const {
        return cache_mix(w[0] ^ cache_mix(w[1] ^ cache_mix(w[2] + 0x9e3779b97f4a7c15ull)));
    }
};

struct LabOracle {
    static constexpr int CACHE = 8192;
    static constexpr int8_t UNKNOWN = -128;
    struct Slot {
        LabParts k;
        int16_t value;
        int8_t best;
        uint8_t live;
    };
    std::array<Slot, CACHE> slots{};
    uint64_t calls = 0, lookups = 0, hits = 0;
    // Matching slot, else a free slot, else the first probed slot to overwrite.
    Slot *probe(const LabParts &k) {
        const uint64_t h = k.mix();
        Slot *victim = &slots[h & (CACHE - 1)];
        for (int p = 0; p < 8; p++) {
            Slot &s = slots[(h + uint64_t(p)) & (CACHE - 1)];
            if (!s.live)
                return &s;
            if (s.k.same(k))
                return &s;
            if (p == 0)
                victim = &s;
        }
        return victim;
    }
    // Value of one multiset; fills the table for the whole substructure tree.
    int eval(const int *part, int np, LabParts key) {
        if (!np)
            return 0;
        Slot *s = probe(key);
        ++lookups;
        if (s->live && s->k.same(key)) {
            ++hits;
            return s->value;
        }
        int best = 100;
        for (int i = 0; i < np;) {
            const int p = part[i];
            int cnt = 1;
            while (i + cnt < np && part[i + cnt] == p)
                ++cnt;
            int rest[25], rn = 0;
            for (int j = 0; j < i; j++)
                rest[rn++] = part[j];
            for (int j = i + 1; j < np; j++)
                rest[rn++] = part[j];
            LabParts sub = key;
            sub.drop(p);
            const int cv = eval(rest, rn, sub), n = p % 100, hand = p >= 100 ? 4 : 2;
            const int cand = p < 3 ? p - cv : n - hand + std::abs(cv - hand);
            if (cand < best)
                best = cand;
            i += cnt;
        }
        s = probe(key);
        s->k = key;
        s->value = (int16_t)best;
        s->best = UNKNOWN;
        s->live = 1;
        return best;
    }
    // The first kind in ascending order whose continuation reaches the value.
    int best_of(const int *part, int np, LabParts key, int value) {
        for (int i = 0; i < np;) {
            const int p = part[i];
            int cnt = 1;
            while (i + cnt < np && part[i + cnt] == p)
                ++cnt;
            int rest[25], rn = 0;
            for (int j = 0; j < i; j++)
                rest[rn++] = part[j];
            for (int j = i + 1; j < np; j++)
                rest[rn++] = part[j];
            LabParts sub = key;
            sub.drop(p);
            const int cv = eval(rest, rn, sub), n = p % 100, hand = p >= 100 ? 4 : 2;
            if ((p < 3 ? p - cv : n - hand + std::abs(cv - hand)) == value)
                return p;
            i += cnt;
        }
        return -1;
    }
};

inline Oracle lab_loony_cached(const Geometry &g, Mask m, Mask done, LabOracle &o) {
    if (m == g.full)
        return {true, 0, -1};
    ++o.calls;
    const Mask active = ((Mask(1) << g.boxes) - 1) & ~done;
    std::array<Mask, 25> nb{};
    std::array<int8_t, 25> ports{};
    for (int b = 0; b < g.boxes; b++)
        if (active >> b & 1) {
            Mask free = g.box[b] & ~m;
            int q = 0;
            while (free) {
                const int e = bit(free);
                free &= free - 1;
                const auto &ab = g.adjacent[e];
                if (ab[1] < 0) {
                    ++q;
                    continue;
                }
                nb[b] |= Mask(1) << (ab[0] == b ? ab[1] : ab[0]);
            }
            ports[b] = (int8_t)q;
        }
    int comp[25], size_of[25], part[25], np = 0, ncomp = 0;
    bool loop_of[25];
    for (int i = 0; i < g.boxes; i++)
        comp[i] = -1;
    for (int start = 0; start < g.boxes; start++)
        if ((active >> start & 1) && comp[start] < 0) {
            const int id = ncomp++;
            int head = 0, tail = 0, q = 0;
            int queue[25];
            queue[tail++] = start;
            comp[start] = id;
            while (head < tail) {
                const int b = queue[head++];
                q += ports[b];
                Mask n = nb[b];
                while (n) {
                    const int j = bit(n);
                    n &= n - 1;
                    if (comp[j] < 0) {
                        comp[j] = id;
                        queue[tail++] = j;
                    }
                }
            }
            if (q == 2)
                part[np++] = tail;
            else if (q == 0 && tail >= 4 && tail % 2 == 0)
                part[np++] = 100 + tail;
            else
                return {};
            size_of[id] = tail;
            loop_of[id] = (q == 0);
        }
    for (int i = 1; i < np; i++) {
        const int v = part[i];
        int j = i;
        while (j && part[j - 1] > v) {
            part[j] = part[j - 1];
            --j;
        }
        part[j] = v;
    }
    LabParts key;
    for (int i = 0; i < np; i++)
        key.add(part[i]);
    const int value = o.eval(part, np, key);
    LabOracle::Slot *slot = o.probe(key);
    int best = slot->best;
    if (best == LabOracle::UNKNOWN)
        slot->best = (int8_t)(best = o.best_of(part, np, key, value));
    for (int id = 0; id < ncomp; id++)
        if ((loop_of[id] ? 100 : 0) + size_of[id] == best) {
            const bool loop = loop_of[id];
            const int size = size_of[id];
            for (int e = 0; e < g.edges; e++)
                if (!(m >> e & 1)) {
                    const auto &ab = g.adjacent[e];
                    if (comp[ab[0]] == id && (size == 2 && !loop ? ab[1] >= 0 : (loop || ab[1] < 0)))
                        return {true, -value, e};
                }
        }
    return {true, -value, -1};
}
