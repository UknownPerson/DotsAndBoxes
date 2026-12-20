#pragma once
// Included inside namespace pencil, after controlled_value().

// Each edge touches at most two boxes. These two masks give the union and the
// intersection by contribution count for a single free-side count.
struct LabEdgeClass {
    Mask any = 0, both = 0;
    void add(Mask edges) {
        both |= any & edges;
        any |= edges;
    }
    void drop(Mask edges) {
        any &= ~(edges & ~both);
        both &= ~edges;
    }
};

// The classes correspond to one, two, three and four free sides. The first two
// are B's captures and created thirds. The last two supply A's quiet layers.
// Each frame owns its state. Only Geometry and the atomic TT can be shared.
struct LabState {
    LabEdgeClass capture, third, second, untouched;
    uint32_t bad = 0, done = 0;
};

inline LabState lab_state_build(const Geometry &g, Mask m) {
    LabState s;
    for (int b = 0; b < g.boxes; b++) {
        const Mask missing = g.box[b] & ~m;
        const uint32_t box_bit = uint32_t(1) << b;
        switch (pc(missing)) {
        case 0:
            s.done |= box_bit;
            break;
        case 1:
            s.capture.add(missing);
            s.bad |= box_bit;
            break;
        case 2:
            s.third.add(missing);
            break;
        case 3:
            s.second.add(missing);
            s.bad |= box_bit;
            break;
        case 4:
            s.untouched.add(missing);
            s.bad |= box_bit;
            break;
        }
    }
    return s;
}

inline LabState lab_state_child(const Geometry &g, const LabState &parent, Mask m, int e) {
    LabState child = parent;
    const Mask edge = Mask(1) << e;
    for (int b : g.adjacent[e]) {
        if (b < 0)
            break;
        const Mask old_missing = g.box[b] & ~m, new_missing = old_missing & ~edge;
        const uint32_t box_bit = uint32_t(1) << b;
        switch (pc(old_missing)) {
        case 1:
            child.capture.drop(edge);
            child.bad &= ~box_bit;
            child.done |= box_bit;
            break;
        case 2:
            child.third.drop(old_missing);
            child.capture.add(new_missing);
            child.bad |= box_bit;
            break;
        case 3:
            child.second.drop(old_missing);
            child.third.add(new_missing);
            child.bad &= ~box_bit;
            break;
        case 4:
            child.untouched.drop(old_missing);
            child.second.add(new_missing);
            break;
        }
    }
    return child;
}

// ------------------------------------------------------------- loony core --
// Same decision and value as loony() in exact.hpp, but the component scan uses
// fixed arrays instead of Topology (which also zeroes a 25x25 distance matrix).
// The caller has established that every box has zero or two free sides.
inline Oracle lab_loony_core(const Geometry &g, Mask m, Mask done) {
    if (m == g.full)
        return {true, 0, -1};
    const Mask allbox = (Mask(1) << g.boxes) - 1;
    const Mask active = allbox & ~done;
    std::array<Mask, 25> nb{};
    std::array<int, 25> intern{}, bound{};
    Mask free = g.full & ~m;
    while (free) {
        const int e = bit(free);
        free &= free - 1;
        const auto &ab = g.adjacent[e];
        if (ab[1] < 0)
            bound[ab[0]]++;
        else {
            intern[ab[0]]++;
            intern[ab[1]]++;
            nb[ab[0]] |= Mask(1) << ab[1];
            nb[ab[1]] |= Mask(1) << ab[0];
        }
    }
    std::array<int, 25> comp{}, queue{};
    comp.fill(-1);
    int part[25], np = 0;
    bool chain_of[25] = {}, loop_of[25] = {};
    int size_of[25] = {};
    int ncomp = 0;
    for (int start = 0; start < g.boxes; start++)
        if ((active >> start & 1) && comp[start] < 0) {
            const int id = ncomp++;
            int head = 0, tail = 0;
            queue[tail++] = start;
            comp[start] = id;
            int links2 = 0, ports = 0;
            bool path = true;
            while (head < tail) {
                const int b = queue[head++];
                links2 += intern[b];
                ports += bound[b];
                if (intern[b] > 2)
                    path = false;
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
            const int links = links2 / 2, size = tail;
            const bool chain = path && ports == 2 && links == size - 1;
            const bool loop = ports == 0 && links == size;
            if (chain)
                part[np++] = size;
            else if (loop && size >= 4 && size % 2 == 0)
                part[np++] = 100 + size;
            else
                return {};
            chain_of[id] = chain;
            loop_of[id] = loop;
            size_of[id] = size;
        }
    std::sort(part, part + np);
    std::vector<int> parts(part, part + np);
    std::map<std::vector<int>, int> memo;
    const int v = controlled_value(parts, memo);
    int bestType = -1;
    for (int p : parts) {
        auto rest = parts;
        rest.erase(std::find(rest.begin(), rest.end(), p));
        int hand = p >= 100 ? 4 : 2;
        if ((p < 3 ? p - controlled_value(rest, memo)
                   : p % 100 - hand + std::abs(controlled_value(rest, memo) - hand)) == v) {
            bestType = p;
            break;
        }
    }
    for (int id = 0; id < ncomp; id++)
        if ((loop_of[id] ? 100 : 0) + size_of[id] == bestType) {
            const bool chain = chain_of[id];
            const bool loop = loop_of[id];
            const int size = size_of[id];
            for (int e = 0; e < g.edges; e++)
                if (!(m >> e & 1)) {
                    const auto &ab = g.adjacent[e];
                    if (comp[ab[0]] == id && (chain && size == 2 ? ab[1] >= 0 : (loop || ab[1] < 0)))
                        return {true, -v, e};
                }
        }
    return {true, -v, -1};
}
