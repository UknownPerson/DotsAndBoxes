#pragma once
// Included inside namespace pencil after Geometry and SearchAbort are defined.
struct MixedReduction {
    bool valid = false;
    Mask residual = 0;
    int captured = 0, handout = 0;
};
// Each accepted chain owns a disjoint prefix of the per-call edge buffer.
// Only initialized edges in [0,count) are read; no heap allocation or copying.
struct CaptureEdges {
    int *data = nullptr;
    size_t count = 0;
    void push_back(int e) {
        if (count >= 25)
            throw std::logic_error("capture chain capacity");
        data[count++] = e;
    }
    int *begin() { return data; }
    int *end() { return data + count; }
    const int *begin() const { return data; }
    const int *end() const { return data + count; }
};
struct CaptureChain {
    uint32_t coins = 0;
    CaptureEdges edges;
    bool half = false;
};
struct CaptureChains {
    std::array<CaptureChain, 25> data;
    size_t count = 0;
    CaptureChain *begin() { return data.data(); }
    CaptureChain *end() { return data.data() + count; }
    bool empty() const { return !count; }
    size_t size() const { return count; }
    CaptureChain &operator[](size_t i) { return data[i]; }
};
inline MixedReduction mixed_reduction(const Geometry &g, Mask m,
#ifdef PENCIL_PROOF_MIXED_SCAN
                                      Mask initial_captures,
#endif
                                      Clock::time_point deadline, std::atomic<bool> *cancel = nullptr) {
    // The search loop checks the deadline and the stop flag every 128 nodes, and
    // one reduction is a bounded amount of work, so this helper does not poll.
#ifdef PENCIL_PROOF_MIXED_SCAN
    uint32_t starts = 0, junctions = 0;
    for (Mask free = initial_captures; free; free &= free - 1) {
        int e = bit(free);
        Mask edge = Mask(1) << e;
        for (int b : g.adjacent[e])
            if (b >= 0 && (g.box[b] & ~m) == edge)
                starts |= uint32_t(1) << b;
    }
#else
    std::array<int, 25> degree{};
    for (int b = 0; b < g.boxes; b++)
        degree[b] = pc(g.box[b] & ~m);
#endif
    CaptureChains chains;
    std::array<int, 60> edge_buffer;
    size_t edge_used = 0;
    uint32_t claimed = 0;
#ifdef PENCIL_PROOF_MIXED_SCAN
    while (starts) {
        int start = bit(starts);
        starts &= starts - 1;
        if (claimed >> start & 1)
            continue;
#else
    for (int start = 0; start < g.boxes; start++)
        if (degree[start] == 1 && !(claimed >> start & 1)) {
#endif
        if (chains.count >= 25 || edge_used >= edge_buffer.size())
            throw std::logic_error("capture buffer capacity");
        auto &chain = chains[chains.count];
        chain.edges.data = edge_buffer.data() + edge_used;
        int current = start, incoming = -1;
        for (int steps = 0;; steps++) {
            if (steps > g.boxes || claimed >> current & 1 || chain.coins >> current & 1)
                return {};
            chain.coins |= uint32_t(1) << current;
            Mask free = g.box[current] & ~m;
            if (incoming >= 0)
                free &= ~(Mask(1) << incoming);
            if (pc(free) != 1)
                return {};
            int e = bit(free);
            chain.edges.push_back(e);
            auto ab = g.adjacent[e];
            int next = ab[0] == current ? ab[1] : ab[0];
            if (next < 0) {
                chain.half = true;
                break;
            }
#ifdef PENCIL_PROOF_MIXED_SCAN
            Mask rest = (g.box[next] & ~m) & ~(Mask(1) << e);
            if (rest & (rest - 1)) {
                chain.half = true;
                junctions |= uint32_t(1) << next;
                break;
            }
            if (!rest) {
                if (claimed >> next & 1 || chain.coins >> next & 1)
                    return {};
                chain.coins |= uint32_t(1) << next;
                break;
            }
            incoming = e;
            current = next;
#else
                if (degree[next] >= 3) {
                    chain.half = true;
                    break;
                }
                if (degree[next] == 1) {
                    if (claimed >> next & 1 || chain.coins >> next & 1)
                        return {};
                    chain.coins |= uint32_t(1) << next;
                    break;
                }
                if (degree[next] != 2)
                    return {};
                incoming = e;
                current = next;
#endif
        }
        claimed |= chain.coins;
        edge_used += chain.edges.count;
        chains.count++;
    }
    if (chains.empty())
        return {};
    Mask residual = m;
    int captured = 0;
    for (const auto &chain : chains)
        for (int e : chain.edges) {
            if (residual >> e & 1)
                return {};
            int gain = g.gain(residual, e);
            if (gain <= 0)
                return {};
            captured += gain;
            residual |= Mask(1) << e;
        }
#ifndef PENCIL_PROOF_MIXED_COUNTS
    captured = g.completed(residual) - g.completed(m);
#endif
    if (captured != pc(claimed))
        return {};
    // A shared junction becoming capturable invalidates independent chain handling.
#ifdef PENCIL_PROOF_MIXED_SCAN
    // Every drawn chain edge either stays inside its claimed boxes or meets a
    // tracked junction. Other surviving boxes retain their initial degree >= 2.
    for (uint32_t pending = junctions; pending; pending &= pending - 1) {
        Mask missing = g.box[bit(pending)] & ~residual;
        if (!(missing & (missing - 1)))
            return {};
    }
#else
    for (int b = 0; b < g.boxes; b++)
        if (!(claimed >> b & 1) && degree[b] > 0 && pc(g.box[b] & ~residual) < 2)
            return {};
#endif
    int handout = 0;
    for (size_t chosen = 0; chosen < chains.size(); chosen++) {
        const auto &chain = chains[chosen];
        int h = chain.half ? 2 : 4, n = pc(chain.coins);
        if (n < h || (handout && h >= handout))
            continue;
        Mask before = m;
        // Chain boxes are disjoint and every drawn chain edge completes its own box,
        // so the gains of the other chains sum to captured-n independently of order.
        // Only the duplicate-draw rejection of the original loop is still needed.
        for (size_t c = 0; c < chains.size(); c++)
            if (c != chosen)
                for (int e : chains[c].edges) {
                    if (before >> e & 1)
                        return {};
                    before |= Mask(1) << e;
                }
        int gained = 0;
        for (int e : chain.edges) {
            if (gained == n - h)
                break;
            int q = g.gain(before, e);
            if (q <= 0 || gained + q > n - h)
                return {};
            before |= Mask(1) << e;
            gained += q;
        }
        if (gained != n - h)
            return {};
        for (int cut : chain.edges) {
            if (before >> cut & 1 || g.gain(before, cut) != 0)
                continue;
            Mask after = before | (Mask(1) << cut);
            int given = 0;
            bool progress = true;
            while (progress) {
                progress = false;
                for (int e : chain.edges) {
                    if (!(after >> e & 1)) {
                        int q = g.gain(after, e);
                        if (q > 0) {
                            given += q;
                            after |= Mask(1) << e;
                            progress = true;
                        }
                    }
                }
            }
            if (after != residual || given != h)
                continue;
#ifdef PENCIL_PROOF_MIXED_COUNTS
            // taken = captured-n, so taken+gained == captured-h holds here exactly.
            handout = h;
            break;
#else
            bool valid_count = g.completed(before) - g.completed(m) == captured - h;
            if (valid_count) {
                handout = h;
                break;
            }
#endif
        }
        // A long chain with no physically verified handout is outside this rule.
        if (!handout)
            return {};
    }
    return {true, residual, captured, handout};
}
