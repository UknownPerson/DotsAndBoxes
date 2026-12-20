#pragma once
#include "../game/state.hpp"
#include <memory>
namespace pencil {
struct Oracle {
    bool exact = false;
    int value = 0, move = -1;
};
inline int controlled_value(std::vector<int> parts, std::map<std::vector<int>, int> &memo) {
    if (parts.empty())
        return 0;
    auto found = memo.find(parts);
    if (found != memo.end())
        return found->second;
    int best = 100;
    for (size_t i = 0; i < parts.size(); i++) {
        if (i && parts[i] == parts[i - 1])
            continue;
        int p = parts[i], n = p % 100, hand = p >= 100 ? 4 : 2;
        auto rest = parts;
        rest.erase(rest.begin() + i);
        best = std::min(best, (p < 3 ? n - controlled_value(rest, memo)
                                     : n - hand + std::abs(controlled_value(rest, memo) - hand)));
    }
    return memo[parts] = best;
}
#include "lab_speed.hpp"
#include "lab_oracle.hpp"
inline Oracle loony(const Geometry &g, Mask m) {
    if (m == g.full)
        return {true, 0, -1};
    for (int b = 0; b < g.boxes; b++) {
        int d = pc(g.box[b] & ~m);
        if (d && d != 2)
            return {};
    }
    Topology t(g, m, false);
    std::vector<int> parts;
    for (auto &c : t.components) {
        int n = c.nodes.size();
        if (c.chain && n >= 1)
            parts.push_back(n);
        else if (c.loop && n >= 4 && n % 2 == 0)
            parts.push_back(100 + n);
        else
            return {};
    }
    std::sort(parts.begin(), parts.end());
    std::map<std::vector<int>, int> memo;
    int v = controlled_value(parts, memo), bestType = -1;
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
    for (auto &c : t.components)
        if ((c.loop ? 100 : 0) + int(c.nodes.size()) == bestType) {
            for (int e = 0; e < g.edges; e++)
                if (!(m >> e & 1)) {
                    auto [a, b] = g.adjacent[e];
                    if (t.component[a] == t.component[c.nodes[0]] &&
                        (c.chain && c.nodes.size() == 2 ? b >= 0 : (c.loop || b < 0)))
                        return {true, -v, e};
                }
        }
    return {true, -v, -1};
}

struct SearchAbort {};
#ifdef PENCIL_OPEN_COMPONENT
inline Oracle opened_loony(const Geometry &g, Mask m) {
    std::array<int, 25> degree{};
    Mask unseen = 0;
    int open_count = 0;
    for (int b = 0; b < g.boxes; b++) {
        int d = degree[b] = pc(g.box[b] & ~m);
        if (d > 2)
            return {};
        open_count += d == 1;
        if (open_count > 2)
            return {};
        if (d)
            unseen |= Mask(1) << b;
    }
    if (!open_count)
        return {};
    std::array<Mask, 25> neighbours{};
    Mask free = g.full & ~m;
    while (free) {
        int e = bit(free);
        free &= free - 1;
        auto [a, b] = g.adjacent[e];
        if (b >= 0) {
            neighbours[a] |= Mask(1) << b;
            neighbours[b] |= Mask(1) << a;
        }
    }
    std::array<int, 25> part_buffer{};
    int part_count = 0, n = 0, hand = 0;
    Mask opened_nodes = 0;
    while (unseen) {
        Mask pending = Mask(1) << bit(unseen), component = 0;
        int size = 0, links_twice = 0, ports = 0, open = 0;
        bool all_two = true;
        while (pending) {
            int b = bit(pending);
            pending &= pending - 1;
            if (!(unseen >> b & 1))
                continue;
            unseen &= ~(Mask(1) << b);
            component |= Mask(1) << b;
            size++;
            int internal = pc(neighbours[b]);
            links_twice += internal;
            ports += degree[b] - internal;
            open += degree[b] == 1;
            all_two &= degree[b] == 2;
            pending |= neighbours[b] & unseen;
        }
        int links = links_twice / 2;
        if (all_two && ports == 2 && links == size - 1 && size >= 3) {
            part_buffer[part_count++] = size;
            continue;
        }
        if (all_two && ports == 0 && links == size && size >= 4 && size % 2 == 0) {
            part_buffer[part_count++] = 100 + size;
            continue;
        }
        bool path = links == size - 1;
        int give = path && ports == 1 && open == 1 ? 2 : path && ports == 0 && open == 2 ? 4 : 0;
        // Requiring more than the handout leaves a scoring first move under either
        // optimal continuation. Small handout positions use ordinary exact search.
        if (!give || size <= give || opened_nodes)
            return {};
        opened_nodes = component;
        n = size;
        hand = give;
    }
    if (!opened_nodes)
        return {};
    // No vectors, maps or distance matrices are built on a rejected structure.
    std::vector<int> parts(part_buffer.begin(), part_buffer.begin() + part_count);
    std::sort(parts.begin(), parts.end());
    std::map<std::vector<int>, int> memo;
    int rest = -controlled_value(parts, memo);
    int value = std::max(n + rest, n - 2 * hand - rest);
    for (int e = 0; e < g.edges; e++)
        if (!(m >> e & 1) && g.gain(m, e)) {
            auto [a, b] = g.adjacent[e];
            if (opened_nodes >> a & 1)
                return {true, value, e};
        }
    return {};
}
#endif
struct Bounds {
    int lower, upper;
    bool exact() const { return lower == upper; }
};
#include "mixed_chain.hpp"
// A canonical key is the minimum over the board symmetries of the transformed
// mask after the corner-pair adjustment. Keeping those eight adjusted
// transforms for the current mask lets a child's key be derived with eight ORs
// instead of a full retransform. The swap bits remember the one case the
// adjustment is not invertible for (a lone high corner edge moved down).
struct LabFrames {
    std::array<Mask, 8> f;
    std::array<uint8_t, 8> sw;
};
struct ExactSolver {
    // The bucket index and stored tag jointly retain all 64 bits of a bijective
    // hash. Multiplication by an odd integer and cache_mix are permutations.
    // This is not a probabilistic truncated-key table.
    struct Entry {
        uint64_t bits = 0;
        bool valid() const { return (bits >> 51) & 1; }
        uint64_t tag(unsigned index_bits) const {
            return bits & ((uint64_t(1) << (64 - index_bits)) - 1);
        }
        int lower() const { return int((bits >> 52) & 63) - 25; }
        int upper() const { return int((bits >> 58) & 63) - 25; }
        int remaining() const { return int((bits >> 45) & 63); }
        Entry() = default;
        Entry(uint64_t tag, int l, int u, int remaining, unsigned index_bits) {
            if (tag >= (uint64_t(1) << (64 - index_bits)) || l < -25 || u > 25 || l > u ||
                remaining < 0 || remaining > 60)
                throw std::logic_error("invalid indexed entry");
            bits = tag | (uint64_t(l + 25) << 52) | (uint64_t(u + 25) << 58) | (uint64_t(1) << 51);
            if (index_bits >= 19)
                bits |= uint64_t(remaining) << 45;
        }
    };
    static_assert(sizeof(Entry) == 8, "indexed entry");
#ifdef PENCIL_SHARED_PROOF_TABLE
    using AtomicEntry = std::atomic<uint64_t>;
    static_assert(AtomicEntry::is_always_lock_free && sizeof(AtomicEntry) == sizeof(Entry),
                  "64-bit lock-free proof entries required");
    struct SharedTable {
        explicit SharedTable(size_t size) : slots(size) {}
        std::vector<AtomicEntry> slots;
    };
    std::shared_ptr<SharedTable> shared_table;
    // Touch the first slot of a bucket ahead of the lookup; a pure hint.
    void prefetch_hash(uint64_t hash) const { __builtin_prefetch(&shared_table->slots[bucket(hash)]); }
#else
    std::vector<Entry> table;
    void prefetch_hash(uint64_t hash) const { __builtin_prefetch(&table[bucket(hash)]); }
#endif
    bool mixed = false;
    uint64_t mixed_hits = 0, mixed_handouts = 0;
    const Geometry &g;
    uint64_t nodes = 0, hits = 0, oracle_hits = 0, limit = 0;
    LabOracle lab_oracle;
    Clock::time_point deadline = Clock::time_point::max();
    std::atomic<bool> *stop = nullptr;
    unsigned index_bits = 0;
    std::array<int8_t, 60> lab_partner{};
    // Per-edge preimage bits under every board symmetry, one cache line per edge.
    std::array<std::array<Mask, 8>, 60> lab_edge_bits{};
    std::array<std::array<uint8_t, 8>, 60> lab_edge_pair{};
    std::array<Mask, 4> lab_pair_lo{}, lab_pair_hi{};
    Mask lab_corner_edges = 0;
    int lab_sym_count = 8;
#ifdef PENCIL_PROOF_HASH_MOVES
    // Raw-state hints affect ordering only. A separate full-key cache avoids
    // mixing board orientations or weakening the exact bound table's identity.
    struct MoveHint {
        Mask mask = 0;
        int edge = -1;
    };
    std::vector<MoveHint> move_hints = std::vector<MoveHint>(1 << 18);
    int preferred_move(Mask m) const {
        const auto &h = move_hints[hash_key(m) & (move_hints.size() - 1)];
        return h.mask == m && h.edge >= 0 && h.edge < g.edges && !(m >> h.edge & 1) ? h.edge : -1;
    }
    void remember_move(Mask m, int edge) {
        if (edge >= 0)
            move_hints[hash_key(m) & (move_hints.size() - 1)] = {m, edge};
    }
#endif
    ExactSolver(const Geometry &geometry, int mib = 32) : g(geometry) {
        if (mib < 1)
            throw std::invalid_argument("proof budget");
        size_t n = 1;
        while ((n << 1) * 5 * sizeof(Entry) <= size_t(mib) * 1024 * 1024) {
            n <<= 1;
            index_bits++;
        }
        if (index_bits < 13 || index_bits >= 64)
            throw std::logic_error("insufficient index bits");
        lab_partner.fill(-1);
        lab_sym_count = g.w == g.h ? 8 : 4;
        for (int e = 0; e < g.edges; e++)
            for (int s = 0; s < lab_sym_count; s++)
                lab_edge_bits[e][s] = Mask(1) << g.symmetry[s][e];
        // Remember the lower edge of each corner pair so the duplicate-move test is
        // one table lookup instead of a scan over g.corners.
        if (g.w >= 2 && g.h >= 2)
            for (int p = 0; p < 4; p++) {
                const auto &pair = g.corners[p];
                const int lo = std::min(pair.first, pair.second), hi = std::max(pair.first, pair.second);
                if (hi < 60)
                    lab_partner[hi] = (int8_t)lo;
                lab_pair_lo[p] = Mask(1) << lo;
                lab_pair_hi[p] = Mask(1) << hi;
                lab_corner_edges |= lab_pair_lo[p] | lab_pair_hi[p];
            }
        for (int e = 0; e < g.edges; e++)
            if ((lab_corner_edges >> e) & 1)
                for (int s = 0; s < lab_sym_count; s++) {
                    const Mask bit = Mask(1) << g.symmetry[s][e];
                    for (int p = 0; p < 4; p++)
                        if (bit & (lab_pair_lo[p] | lab_pair_hi[p])) {
                            lab_edge_pair[e][s] = (uint8_t)p;
                            break;
                        }
                }
#ifdef PENCIL_SHARED_PROOF_TABLE
        shared_table = std::make_shared<SharedTable>(n * 5);
        clear();
#else
        table.resize(n * 5);
#endif
    }
    void budget(Clock::time_point end, uint64_t maxnodes = 0, std::atomic<bool> *cancel = nullptr) {
        deadline = end;
        limit = maxnodes;
        nodes = 0;
        stop = cancel;
    }
    void clear() {
#ifdef PENCIL_SHARED_PROOF_TABLE
        if (shared_table.use_count() != 1)
            throw std::logic_error("clearing a shared proof table requires detaching workers");
        for (auto &slot : shared_table->slots)
            slot.store(0, std::memory_order_relaxed);
#else
        std::fill(table.begin(), table.end(), Entry{});
#endif
#ifdef PENCIL_PROOF_HASH_MOVES
        std::fill(move_hints.begin(), move_hints.end(), MoveHint{});
#endif
    }
    static uint64_t hash_key(Mask k) { return cache_mix(k * 11400714819323198485ull); }
    bool matches(const Entry &e, uint64_t hash) const {
        return e.valid() && e.tag(index_bits) == (hash >> index_bits);
    }

    static Mask inverse_hash(uint64_t x) {
#ifdef PENCIL_MIXED_HASH
        x ^= x >> 31;
        x ^= x >> 62;
        x *= 0x319642b2d24d8ec3ull;
        x ^= x >> 27;
        x ^= x >> 54;
        x *= 0x96de1b173f119089ull;
        x ^= x >> 30;
        x ^= x >> 60;
#endif
        return x * 0xf1de83e19937733dull;
    }
    Mask decoded_key(const Entry &e, size_t first_index) const {
        return inverse_hash((e.tag(index_bits) << index_bits) | (first_index / 5));
    }
    size_t table_size() const {
#ifdef PENCIL_SHARED_PROOF_TABLE
        return shared_table->slots.size();
#else
        return table.size();
#endif
    }
#ifdef PENCIL_SHARED_PROOF_TABLE
    // Attach only between requests, after both proof and ponder workers have joined.
    void share_from(const ExactSolver &owner) {
        if (&owner.g != &g)
            throw std::invalid_argument("different geometry for shared proof table");
        shared_table = owner.shared_table;
        index_bits = owner.index_bits;
    }
    ExactSolver(const ExactSolver &owner)
        : shared_table(owner.shared_table), g(owner.g), index_bits(owner.index_bits),
          lab_partner(owner.lab_partner), lab_edge_bits(owner.lab_edge_bits),
          lab_edge_pair(owner.lab_edge_pair), lab_pair_lo(owner.lab_pair_lo),
          lab_pair_hi(owner.lab_pair_hi), lab_corner_edges(owner.lab_corner_edges),
          lab_sym_count(owner.lab_sym_count) {}
#endif
    void resize_table(int mib, bool retain) {
        ExactSolver fresh(g, mib);
        if (retain)
            for (size_t i = 0; i < table_size(); i++) {
                Entry old = load_entry(i);
                if (old.valid())
                    fresh.save_key(decoded_key(old, i - i % 5), old.lower(), old.upper());
            }
#ifdef PENCIL_SHARED_PROOF_TABLE
        shared_table.swap(fresh.shared_table);
#else
        table.swap(fresh.table);
#endif
        index_bits = fresh.index_bits;
    }
    Entry load_entry(size_t index) const {
#ifdef PENCIL_SHARED_PROOF_TABLE
        Entry entry;
        entry.bits = shared_table->slots[index].load(std::memory_order_relaxed);
        return entry;
#else
        return table[index];
#endif
    }
    size_t bucket(uint64_t hash) const { return (hash & ((size_t(1) << index_bits) - 1)) * 5; }
    Entry lookup_hash(uint64_t hash) const {
        size_t index = bucket(hash);
        for (size_t i = index; i < index + 5; i++) {
            const Entry entry = load_entry(i);
            if (matches(entry, hash))
                return entry;
        }
        return {};
    }
    Mask canonical(Mask m) const {
#if defined(PENCIL_FAST_GEOMETRY) && defined(PENCIL_PROOF_SYMMETRY_ROWS)
        return g.proof_canonical(m);
#else
        return g.canonical(m);
#endif
    }
    Mask lab_corner_fix(Mask t) const {
        if (!(g.w >= 2 && g.h >= 2))
            return t;
        if (g.w == 5 && g.h == 5) {
            const Mask low30 = (t >> 30) & ~t & ((Mask(1) << 0) | (Mask(1) << 29));
            const Mask low31 = (t >> 31) & ~t & (Mask(1) << 4);
            const Mask low29 = (t >> 29) & ~t & (Mask(1) << 25);
            return t ^ (low30 | (low30 << 30) | low31 | (low31 << 31) | low29 | (low29 << 29));
        }
        for (const auto &pair : g.corners) {
            const Mask lo = Mask(1) << std::min(pair.first, pair.second),
                       hi = Mask(1) << std::max(pair.first, pair.second);
            if ((t & (lo | hi)) == hi)
                t ^= lo | hi;
        }
        return t;
    }
    LabFrames lab_frames_from_mask(Mask m) const {
        LabFrames fr;
        for (int s = 0; s < lab_sym_count; s++) {
            const Mask raw = g.transformed(m, s);
            fr.f[s] = lab_corner_fix(raw);
            uint8_t sw = 0;
            for (int p = 0; p < 4; p++)
                if ((raw & lab_pair_hi[p]) && !(raw & lab_pair_lo[p]))
                    sw |= (uint8_t)(1u << p);
            fr.sw[s] = sw;
        }
        return fr;
    }
    LabFrames lab_frames_child(const LabFrames &parent, int e) const {
        LabFrames fr;
        const auto &bits = lab_edge_bits[e];
        if (!((lab_corner_edges >> e) & 1)) {
            for (int s = 0; s < lab_sym_count; s++) {
                fr.f[s] = parent.f[s] | bits[s];
                fr.sw[s] = parent.sw[s];
            }
            return fr;
        }
        const auto &pairs = lab_edge_pair[e];
        for (int s = 0; s < lab_sym_count; s++) {
            const int p = pairs[s];
            const Mask lo = lab_pair_lo[p], hi = lab_pair_hi[p];
            const Mask Fp = parent.f[s] & (lo | hi);
            const Mask Tp = (parent.f[s] & ~(lo | hi)) | (((parent.sw[s] >> p) & 1) ? hi : Fp);
            const Mask cp = Tp | bits[s];
            const bool flag = (cp & hi) && !(cp & lo);
            fr.f[s] = (parent.f[s] & ~(lo | hi)) | (flag ? lo : cp);
            fr.sw[s] = (uint8_t)((parent.sw[s] & ~(1u << p)) | (flag ? (1u << p) : 0));
        }
        return fr;
    }
    LabFrames lab_frames_residual(const LabFrames &parent, Mask m, Mask drawn) const {
        if (pc(drawn) <= 8) {
            LabFrames fr = parent;
            for (Mask x = drawn; x; x &= x - 1)
                fr = lab_frames_child(fr, bit(x));
            return fr;
        }
        return lab_frames_from_mask(m | drawn);
    }
    Mask lab_key(const LabFrames &fr) const {
        Mask best = fr.f[0];
        for (int s = 1; s < lab_sym_count; s++)
            best = std::min(best, fr.f[s]);
        return best + 1;
    }
    Bounds bounds(Mask m) {
        Mask k = canonical(m) + 1;
        uint64_t h = hash_key(k);
        auto e = lookup_hash(h);
        if (e.valid())
            return Bounds{e.lower(), e.upper()};
        int r = g.boxes - g.completed(m);
        return Bounds{-r, r};
    }
    void save(Mask m, int l, int u) { save_key(canonical(m) + 1, l, u); }
    void save_key(Mask k, int l, int u) { save_hash(k, hash_key(k), l, u); }
    void save_hash(Mask k, uint64_t h, int l, int u) {
        const size_t index = bucket(h);
        size_t victim = index;
        Entry previous;
        int weakest = 100000;
        for (size_t i = index; i < index + 5; i++) {
            const Entry entry = load_entry(i);
            if (matches(entry, h)) {
                victim = i;
                previous = entry;
                break;
            }
            const int quality =
                entry.valid()
                    ? (entry.lower() == entry.upper() ? 4096 : 0) +
                          64 * (index_bits >= 19 ? entry.remaining()
                                                 : g.edges - pc(decoded_key(entry, index) - 1)) +
                          (50 - (entry.upper() - entry.lower()))
                    : -1;
            if (quality < weakest || (quality == -1 && weakest == -1)) {
                weakest = quality;
                victim = i;
                previous = entry;
            }
        }
        if (matches(previous, h)) {
            l = std::max(l, previous.lower());
            u = std::min(u, previous.upper());
        }
        if (l > u)
            throw std::logic_error("contradictory exact bounds");
        const Entry next(h >> index_bits, l, u, g.edges - pc(k - 1), index_bits);
#ifdef PENCIL_SHARED_PROOF_TABLE
        // One snapshot contains tag and both bounds. On contention, discard the
        // update rather than merging with an entry that changed since the read.
        if (previous.bits != next.bits)
            shared_table->slots[victim].compare_exchange_strong(
                previous.bits, next.bits, std::memory_order_relaxed, std::memory_order_relaxed);
#else
        table[victim] = next;
#endif
    }
    void check() {
        if ((limit && nodes > limit) ||
            ((nodes & 127) == 0 &&
             (Clock::now() >= deadline || (stop && stop->load(std::memory_order_relaxed)))))
            throw SearchAbort{};
    }
    int search(Mask m, int alpha, int beta) {
        const LabState state = lab_state_build(g, m);
#ifdef PENCIL_PROOF_REMAINING
        const int remaining = g.boxes - pc(state.done);
#else
        const int remaining = 0;
#endif
        const LabFrames frames = lab_frames_from_mask(m);
        const Mask key = lab_key(frames);
        return search_position(m, alpha, beta, remaining, state, key, hash_key(key), frames);
    }

  private:
    int search_child(Mask m, int edge, int alpha, int beta, int remaining, const LabState &state,
                     const LabFrames &parent) {
        const Mask child = m | (Mask(1) << edge);
        const LabFrames frames = lab_frames_child(parent, edge);
        const Mask key = lab_key(frames);
        const uint64_t hash = hash_key(key);
        prefetch_hash(hash);
        return search_position(child, alpha, beta, remaining, lab_state_child(g, state, m, edge), key,
                               hash, frames);
    }
    int search_position(Mask m, int alpha, int beta, int remaining, const LabState &state, Mask key,
                        uint64_t hash, const LabFrames &frames) {
        ++nodes;
        check();
        if (m == g.full)
            return 0;
        int originalAlpha = alpha, originalBeta = beta;
        auto entry = lookup_hash(hash);
#ifdef PENCIL_PROOF_REMAINING
        int r = remaining;
#else
        int r = entry.valid() ? 0 : g.boxes - g.completed(m);
#endif
        Bounds b = entry.valid() ? Bounds{entry.lower(), entry.upper()} : Bounds{-r, r};
        if (b.exact() || b.lower >= beta) {
            hits++;
            return b.lower;
        }
        if (b.upper <= alpha) {
            hits++;
            return b.upper;
        }
        alpha = std::max(alpha, b.lower);
        beta = std::min(beta, b.upper);
#ifndef PENCIL_PROOF_REMAINING
        if (entry.valid())
            r = g.boxes - g.completed(m);
#endif
        if (!state.bad) {
            const auto oracle = lab_loony_cached(g, m, state.done, lab_oracle);
            if (oracle.exact) {
                oracle_hits++;
                save_hash(key, hash, oracle.value, oracle.value);
                return oracle.value;
            }
        }
        const Mask initial_captures = state.capture.any;
#ifdef PENCIL_PROOF_EDGE_BUCKETS
        const Mask double_captures = state.capture.both;
        const Mask third_edges = state.third.any, double_thirds = state.third.both;
        const Mask third_once = state.second.any, third_twice = state.second.both;
        const Mask empty_adjacent = state.untouched.any;
#else
        // The gain and thirds buckets use Geometry when edge buckets are disabled.
#endif
#ifdef PENCIL_ISOLATED_CAPTURE
        // An isolated free edge closes every incident box and leaves all other
        // components unchanged. Taking these points first preserves the turn and
        // weakly dominates deferring them; general open chains do not satisfy this.
        Mask isolated_free = initial_captures;
        while (isolated_free) {
            int e = bit(isolated_free);
            isolated_free &= isolated_free - 1;
            auto [a, b] = g.adjacent[e];
            if (pc(g.box[a] & ~m) != 1 || (b >= 0 && pc(g.box[b] & ~m) != 1))
                continue;
            int q = b < 0 ? 1 : 2;
            int value = q + search_child(m, e, alpha - q, beta - q, r - q, state, frames);
            if (value <= originalAlpha)
                save_hash(key, hash, -r, value);
            else if (value >= originalBeta)
                save_hash(key, hash, value, r);
            else
                save_hash(key, hash, value, value);
            return value;
        }
#endif
#ifdef PENCIL_PROOF_QUICK_MIXED
        // A sole one-box capture toward a degree-three-or-four junction is a
        // length-one half chain. The junction keeps two or more free sides and
        // this half chain has no legal handout, so mixed reduction takes it.
        if (mixed && initial_captures && !(initial_captures & (initial_captures - 1))) {
            int edge = bit(initial_captures);
            auto [a, b] = g.adjacent[edge];
            if (b >= 0) {
                Mask after = (g.box[a] | g.box[b]) & ~(m | initial_captures);
                if (after && (after & (after - 1))) {
                    ++mixed_hits;
                    int value = 1 + search_child(m, edge, alpha - 1, beta - 1, r - 1, state, frames);
                    if (value <= originalAlpha)
                        save_hash(key, hash, -r, value);
                    else if (value >= originalBeta)
                        save_hash(key, hash, value, r);
                    else
                        save_hash(key, hash, value, value);
                    return value;
                }
            }
        }
#endif
        // If a legal all-capture sequence consumes every remaining box, its value is R.
        Mask captured = m, captures = initial_captures;
        bool first = true;
        while (captures) {
            int e = bit(captures);
            captures &= captures - 1;
            first = false;
            captured |= Mask(1) << e;
            auto [a, b] = g.adjacent[e];
            Mask missing = g.box[a] & ~captured;
            if (missing && !(missing & (missing - 1)))
                captures |= missing;
            if (b >= 0) {
                missing = g.box[b] & ~captured;
                if (missing && !(missing & (missing - 1)))
                    captures |= missing;
            }
        }
        if (!first && captured == g.full) {
            save_hash(key, hash, r, r);
            return r;
        }
#ifdef PENCIL_OPEN_COMPONENT
        // Reuse the all-capture probe: an opened component requires a capture,
        // while a fully capturable board has already been solved above.
        if (!first) {
            auto opened = opened_loony(g, m);
            if (opened.exact) {
                oracle_hits++;
                save_hash(key, hash, opened.value, opened.value);
                return opened.value;
            }
        }
#endif
        if (mixed && !first) {
            auto reduction = mixed_reduction(g, m,
#ifdef PENCIL_PROOF_MIXED_SCAN
                                             initial_captures,
#endif
                                             deadline, stop);
            if (reduction.valid) {
                mixed_hits++;
                int C = reduction.captured;
                Mask R = reduction.residual;
#ifdef PENCIL_PROOF_MIXED_BOUND
                if (reduction.handout) {
                    // max(C+v,C-2*h-v) = C-h+abs(v+h). The residual margin v has
                    // the parity of the remaining boxes, so abs(v+h) may be at least one.
                    int h = reduction.handout;
                    int guaranteed = C - h + ((r - C + h) & 1);
                    if (guaranteed >= originalBeta) {
                        save_hash(key, hash, guaranteed, r);
                        return guaranteed;
                    }
                }
#endif
                const LabFrames residual_frames = lab_frames_residual(frames, m, R & ~m);
                const Mask residual_key = lab_key(residual_frames);
                const uint64_t residual_hash = hash_key(residual_key);
                prefetch_hash(residual_hash);
                // A reduction can draw several edges. Rebuild once for both continuations.
                const LabState residual_state = lab_state_build(g, R);
                int value = C + search_position(R, alpha - C, beta - C, r - C, residual_state,
                                                residual_key, residual_hash, residual_frames);
                alpha = std::max(alpha, value);
                if (alpha < beta && reduction.handout) {
                    mixed_handouts++;
                    int k = C - 2 * reduction.handout;
                    value = std::max(value,
                                     k - search_position(R, k - beta, k - alpha, r - C, residual_state,
                                                         residual_key, residual_hash, residual_frames));
                }
                if (value <= originalAlpha)
                    save_hash(key, hash, -r, value);
                else if (value >= originalBeta)
                    save_hash(key, hash, value, r);
                else
                    save_hash(key, hash, value, value);
                return value;
            }
        }
        std::array<int, 60> moves;
        int count = 0;
        Mask buckets[24] = {};
        Mask free = g.full & ~m;
#ifdef PENCIL_PROOF_EDGE_BUCKETS
        const Mask gains[3] = {double_captures, initial_captures & ~double_captures,
                               free & ~initial_captures};
        const Mask thirds[3] = {free & ~third_edges, third_edges & ~double_thirds, double_thirds};
        for (int q = 0; q < 2; q++)
            for (int t = 0; t < 3; t++)
                buckets[3 * q + t] = gains[q] & thirds[t];
        // Quiet moves are reordered by how many one-side-drawn boxes they touch
        // (most first) and then by whether they also touch an untouched box.  This
        // is a pure permutation of the searched move list.
        for (int t = 0; t < 3; t++) {
            const Mask x = gains[2] & thirds[t];
            const Mask two = x & third_twice, one = x & third_once & ~third_twice,
                       zero = x & ~third_once;
            Mask *out = buckets + 6 + 6 * t;
            out[0] = two & empty_adjacent;
            out[1] = two & ~empty_adjacent;
            out[2] = one & empty_adjacent;
            out[3] = one & ~empty_adjacent;
            out[4] = zero & empty_adjacent;
            out[5] = zero & ~empty_adjacent;
        }
#else
        while (free) {
            int e = bit(free);
            free &= free - 1;
            int q = g.gain(m, e), t = g.thirds(m, e);
            buckets[(2 - q) * 3 + t] |= Mask(1) << e;
        }
#endif
        for (Mask edges : buckets)
            while (edges) {
                moves[count++] = bit(edges);
                edges &= edges - 1;
            }
#ifdef PENCIL_PROOF_HASH_MOVES
        int hint = preferred_move(m), best_move = -1;
        for (int i = 0; i < count; i++)
            if (moves[i] == hint) {
                std::rotate(moves.begin(), moves.begin() + i, moves.begin() + i + 1);
                break;
            }
#endif
        int value = -r;
        for (int i = 0; i < count;) {
            struct Child {
                Mask key;
                uint64_t hash;
                int edge;
                LabFrames frames;
            };
            Child batch[2];
            int n = 0;
            // Prefetch the next two buckets, then visit children in A's move order.
            while (i < count && n < 2) {
                const int e = moves[i++], partner = lab_partner[e];
                if (partner >= 0 && !(m >> partner & 1))
                    continue;
                const LabFrames cf = lab_frames_child(frames, e);
                const Mask key = lab_key(cf);
                const uint64_t hash = hash_key(key);
                prefetch_hash(hash);
                batch[n++] = {key, hash, e, cf};
            }
            for (int j = 0; j < n; j++) {
                const auto &next = batch[j];
                const int e = next.edge;
#ifdef PENCIL_PROOF_EDGE_BUCKETS
                const int q = int(initial_captures >> e & 1) + int(double_captures >> e & 1);
#else
                const int q = g.gain(m, e);
#endif
                const Mask child = m | (Mask(1) << e);
                const LabState child_state = lab_state_child(g, state, m, e);
                const int v = q ? q + search_position(child, alpha - q, beta - q, r - q, child_state,
                                                      next.key, next.hash, next.frames)
                                : -search_position(child, -beta, -alpha, r, child_state, next.key,
                                                   next.hash, next.frames);
#ifdef PENCIL_PROOF_HASH_MOVES
                if (best_move < 0 || v > value)
                    best_move = e;
#endif
                value = std::max(value, v);
                alpha = std::max(alpha, value);
                if (alpha >= beta)
                    break;
            }
            if (alpha >= beta)
                break;
        }
#ifdef PENCIL_PROOF_HASH_MOVES
        remember_move(m, best_move);
#endif
        if (value <= originalAlpha)
            save_hash(key, hash, -r, value);
        else if (value >= originalBeta)
            save_hash(key, hash, value, r);
        else
            save_hash(key, hash, value, value);
        return value;
    }
};
} // namespace pencil
