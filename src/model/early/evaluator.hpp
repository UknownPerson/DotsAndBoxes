#pragma once
#include "../../../third_party/nlohmann/json.hpp"
#include "../../game/features.hpp"
#include "../interface.hpp"
#include "joint_graph.hpp"
#include "../../../weights/early_weights.hpp"
#include <fstream>
#include <immintrin.h>
#include <sstream>

namespace pencil {
struct EarlyDescriptor {
    std::array<float, 32> x{};
    std::array<int, 25> degree{}, sizes{};
    std::array<Mask, 25> neighbours{};
    std::array<int, 60> gain{}, thirds{};
    EarlyDescriptor(const Geometry &g, State s) {
        std::array<int, 25> ports{};
        Mask legal = g.full & ~s.mask;
        x[0] = s.own;
        x[1] = s.other;
        x[2] = pc(legal);
        x[22] = pc(s.mask) / 60.f;
        x[31] = 1;
        for (int b = 0; b < 25; b++) {
            degree[b] = pc(g.box[b] & ~s.mask);
            if (degree[b]) {
                x[3]++;
                x[5 + degree[b]]++;
            }
        }
        for (int e = 0; e < 60; e++)
            if (legal >> e & 1) {
                auto [a, b] = g.adjacent[e];
                gain[e] = (degree[a] == 1) + (b >= 0 && degree[b] == 1);
                thirds[e] = (degree[a] == 2) + (b >= 0 && degree[b] == 2);
                x[4] += !gain[e] && !thirds[e];
                x[5] += gain[e] > 0;
                x[23] = std::max(x[23], float(gain[e]));
                if (b < 0) {
                    ports[a]++;
                    x[19]++;
                } else {
                    neighbours[a] |= Mask(1) << b;
                    neighbours[b] |= Mask(1) << a;
                }
            }
        Mask seen = 0;
        std::array<int, 25> queue{};
        for (int start = 0; start < 25; start++)
            if (degree[start] == 2 && !(seen >> start & 1)) {
                int tail = 1, links = 0;
                queue[0] = start;
                seen |= Mask(1) << start;
                for (int head = 0; head < tail; head++) {
                    int a = queue[head];
                    Mask n = neighbours[a];
                    while (n) {
                        int b = bit(n);
                        n &= n - 1;
                        if (degree[b] != 2)
                            continue;
                        links++;
                        if (!(seen >> b & 1)) {
                            seen |= Mask(1) << b;
                            queue[tail++] = b;
                        }
                    }
                }
                for (int i = 0; i < tail; i++)
                    sizes[queue[i]] = tail;
                if (links / 2 == tail) {
                    x[14]++;
                    x[15] += tail;
                } else if (tail >= 3) {
                    x[10]++;
                    x[13] += tail;
                } else
                    x[tail == 2 ? 11 : 12]++;
                x[24] = std::max(x[24], float(tail));
            }
        seen = 0;
        for (int start = 0; start < 25; start++)
            if (degree[start] && !(seen >> start & 1)) {
                int tail = 1, boundary = 0;
                bool alltwo = true;
                queue[0] = start;
                seen |= Mask(1) << start;
                for (int head = 0; head < tail; head++) {
                    int a = queue[head];
                    alltwo &= degree[a] == 2;
                    boundary += ports[a];
                    Mask n = neighbours[a] & ~seen;
                    while (n) {
                        int b = bit(n);
                        n &= n - 1;
                        seen |= Mask(1) << b;
                        queue[tail++] = b;
                    }
                }
                x[16]++;
                if (alltwo && boundary == 2) {
                    x[17]++;
                    x[tail < 3 ? 20 : 25] += tail;
                } else if (alltwo && !boundary)
                    x[18]++;
            }
        x[21] = (int(x[2] - x[3]) % 2 + 2) % 2;
        x[26] = x[6];
    }
    bool bridge(int a, int b) const {
        if (b < 0)
            return false;
        Mask seen = Mask(1) << a;
        std::array<int, 25> q{};
        q[0] = a;
        int tail = 1;
        for (int h = 0; h < tail; h++) {
            int i = q[h];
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
struct EarlyLayer {
    int inputs = 0, outputs = 0;
    std::vector<float> bias;
    std::vector<std::vector<std::pair<int, float>>> rows;
    std::vector<std::vector<float>> dense;
    // Input-major weights for the deployed MLP widths. The original rows are
    // still needed by the scalar path and the legacy graph/residual circuits.
    std::vector<float> packed;
    bool skip_zero_weights = false;

    void pack() {
        if (outputs != 12 && outputs != 24 && outputs != 48)
            return;
        const int stride = (outputs + 7) & ~7;
        packed.resize(inputs * stride);
        for (int o = 0; o < outputs; o++)
            for (int k = 0; k < inputs; k++) {
                const float w = dense[o][k];
                packed[k * stride + o] = w;
                skip_zero_weights |= (w == 0.f);
            }
    }
};

// SIMD lanes are independent outputs. Each lane starts with the original bias
// and adds its products in ascending input order, with FP32 rounding after
// both the multiplication and the addition.
template <int Outputs, bool Sparse>
__attribute__((target("avx2,fma"), optimize("fp-contract=off"), noinline, noclone)) inline void
early_hidden_avx2(const EarlyLayer &layer, const float *input, float *output) {
    constexpr int tiles = (Outputs + 7) / 8;
    constexpr int stride = tiles * 8;
    __m256 acc[tiles];
    const __m256 zero = _mm256_setzero_ps();
#pragma GCC unroll 6
    for (int t = 0; t < tiles; t++) {
        if constexpr (Outputs == 12) {
            if (t == 1) {
                acc[t] =
                    _mm256_insertf128_ps(_mm256_setzero_ps(), _mm_loadu_ps(layer.bias.data() + 8), 0);
                continue;
            }
        }
        acc[t] = _mm256_loadu_ps(layer.bias.data() + 8 * t);
    }
    const float *weights = layer.packed.data();
    for (int k = 0; k < layer.inputs; k++, weights += stride) {
        const __m256 x = _mm256_broadcast_ss(input + k);
#pragma GCC unroll 6
        for (int t = 0; t < tiles; t++) {
            const __m256 w = _mm256_loadu_ps(weights + 8 * t);
            const __m256 next = _mm256_add_ps(acc[t], _mm256_mul_ps(x, w));
            if constexpr (Sparse) {
                // Scalar rows omit both signs of zero. Retain the old bits in those
                // lanes, including an accumulated -0 that addition of +0 would change.
                acc[t] = _mm256_blendv_ps(next, acc[t], _mm256_cmp_ps(w, zero, _CMP_EQ_OQ));
            } else
                acc[t] = next;
        }
    }
#pragma GCC unroll 6
    for (int t = 0; t < tiles; t++)
        _mm256_storeu_ps(output + 8 * t, _mm256_max_ps(acc[t], zero));
}
#include "opening_graph.hpp"
struct EarlyNetwork {
    bool ready = false;
    std::string version = "early-unloaded";
    enum class OpeningPolicy { structure, board, graph };
    std::vector<EarlyLayer> policy, value, opening_policy, middle_policy;
    int opening_policy_max_drawn = 15;
    static constexpr int middle_start = 16, graph_max_drawn = 23;
    int middle_policy_min_drawn = middle_start;
    OpeningPolicy opening_kind = OpeningPolicy::structure;
    float lookahead = 0;
    std::vector<EarlyLayer> opening_value;
    int opening_value_min_drawn = 0, opening_value_max_drawn = 15;
    float opening_value_scale = 0;
    bool opening_value_structure = false;
    std::vector<EarlyLayer> middle_graph_value, graph_value_encoder;
    float middle_graph_value_scale = 0;
    int graph_value_first = middle_start, graph_value_last = graph_max_drawn;
    JointEdgeBoxGraph joint_graph;
    struct MemoryRow {
        int own = 0, other = 0;
        std::array<float, 60> logits{};
    };
    std::unordered_map<Mask, std::vector<MemoryRow>> memory;
    float memory_mix = 0;
    std::unordered_map<uint64_t, float> motifs;
    float motif_scale = 0;
    int motif_max_drawn = 16;
    static bool simd() {
        static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        return ok;
    }
    struct MotifFrames {
        std::array<std::array<std::array<int, 10>, 4>, 60> probes{};
        std::array<std::array<uint64_t, 4>, 60> valid{};
        MotifFrames(const Geometry &g) {
            const int dx[] = {0, -1, 1, 0, -1, 1, -2, 2, 0, 0},
                      dy[] = {-2, -1, -1, 2, 1, 1, 0, 0, -4, 4};
            for (int e = 0; e < 60; e++) {
                auto [x, y] = g.xy[e];
                int k = 0;
                for (int sx : {-1, 1})
                    for (int sy : {-1, 1}) {
                        for (int i = 0; i < 10; i++) {
                            int u = sx * dx[i], v = sy * dy[i];
                            int j = e < 30 ? g.edge(x + u, y + v) : g.edge(x - v, y + u);
                            probes[e][k][i] = j;
                            if (j >= 0)
                                valid[e][k] |= uint64_t(1) << i;
                        }
                        k++;
                    }
            }
        }
    };
    static uint64_t motif_key(const Geometry &g, Mask m, int e) {
        static const MotifFrames frames(g);
        uint64_t best = ~uint64_t(0);
        for (int k = 0; k < 4; k++) {
            uint64_t key = frames.valid[e][k];
            for (int i = 0; i < 10; i++) {
                int j = frames.probes[e][k][i];
                if (j >= 0 && m >> j & 1)
                    key |= uint64_t(1) << (10 + i);
            }
            best = std::min(best, key);
        }
        return best | (uint64_t(pc(m) / 4) << 20);
    }
    static EarlyLayer layer(const nlohmann::json &entry, int inputs) {
        EarlyLayer l;
        auto weights = entry.at("weight").get<std::vector<std::vector<float>>>();
        l.bias = entry.at("bias").get<std::vector<float>>();
        l.outputs = weights.size();
        l.inputs = inputs;
        if (l.outputs < 1 || l.outputs > 64 || l.bias.size() != weights.size())
            throw std::invalid_argument("invalid early shape");
        for (size_t i = 0; i < weights.size(); i++) {
            if (weights[i].size() != size_t(inputs) || !std::isfinite(l.bias[i]))
                throw std::invalid_argument("invalid early tensor");
            l.rows.emplace_back();
            for (int k = 0; k < inputs; k++) {
                float v = weights[i][k];
                if (!std::isfinite(v))
                    throw std::invalid_argument("nonfinite early weight");
                if (v)
                    l.rows.back().push_back({k, v});
            }
        }
        l.dense = std::move(weights);
        return l;
    }
    static std::vector<EarlyLayer> layers(const nlohmann::json &j, int previous = 32) {
        if (!j.is_array() || j.empty() || j.size() > 8)
            throw std::invalid_argument("invalid early layers");
        std::vector<EarlyLayer> result;
        for (const auto &entry : j) {
            result.push_back(layer(entry, previous));
            previous = result.back().outputs;
            if (simd())
                result.back().pack();
        }
        if (previous != 1)
            throw std::invalid_argument("early output must be scalar");
        return result;
    }
    static std::vector<EarlyLayer> graph_layers(const nlohmann::json &tensors, size_t depth) {
        if (!tensors.is_array() || tensors.size() != depth)
            throw std::invalid_argument("invalid opening graph depth");
        std::vector<EarlyLayer> result;
        for (size_t i = 0; i < depth; i++) {
            bool last = i + 1 == depth;
            result.push_back(layer(tensors[i], i == 0 ? 32 : (last ? 12 : 60)));
            if (result.back().outputs != (last ? 1 : 12))
                throw std::invalid_argument("invalid opening graph shape");
        }
        return result;
    }
    void load_clet(const std::string &path) {
        nlohmann::json j;
        if (path == "@embedded")
            j = nlohmann::json::parse(early_weights_json);
        else {
            std::ifstream stream(path);
            if (!stream)
                throw std::runtime_error("early weights open failed");
            stream >> j;
        }
        if (j.at("format") != "EARLY_PROGRAM_V1" || j.at("feature_schema") != "early_structure_v1")
            throw std::invalid_argument("early ABI mismatch");
        auto p = layers(j.at("policy")), v = layers(j.at("value"));
        float a = j.at("lookahead");
        if (!std::isfinite(a) || std::abs(a) > 100)
            throw std::invalid_argument("invalid early lookahead");
        std::vector<EarlyLayer> op, middle;
        int op_max = 15, middle_min = middle_start;
        OpeningPolicy op_kind = OpeningPolicy::structure;
        if (j.contains("opening_policy")) {
            const auto &o = j.at("opening_policy");
            if (!o.at("max_drawn").is_number_integer())
                throw std::invalid_argument("invalid opening policy phase");
            auto schema = o.value("feature_schema", std::string("early_structure_v1"));
            bool is_graph = schema == "early_edge_graph_v1" || schema == "early_edge_graph_deep_v1";
            op_max = o.at("max_drawn").get<int>();
            if (op_max < 0 || op_max > (is_graph ? graph_max_drawn : middle_start - 1))
                throw std::invalid_argument("invalid opening policy phase");
            if (o.contains("middle_min_drawn") &&
                (!o.contains("middle_layers") || !o.at("middle_min_drawn").is_number_integer()))
                throw std::invalid_argument("invalid middle graph policy phase");
            middle_min = o.value("middle_min_drawn", middle_start);
            if (o.contains("middle_layers") && (!is_graph || middle_min < 0 || middle_min > op_max))
                throw std::invalid_argument("invalid middle graph policy");
            const auto &tensors = o.at("layers");
            if (schema == "early_structure_v1")
                op = layers(tensors);
            else if (schema == "early_board64_d4_v1") {
                op_kind = OpeningPolicy::board;
                op = layers(tensors, 64);
            } else if (is_graph) {
                op_kind = OpeningPolicy::graph;
                size_t depth = schema == "early_edge_graph_v1" ? 3 : 4;
                op = graph_layers(tensors, depth);
                if (o.contains("middle_layers"))
                    middle = graph_layers(o.at("middle_layers"), depth);
            } else
                throw std::invalid_argument("invalid opening policy feature schema");
        }
        std::vector<EarlyLayer> ov;
        int ov_min = 0, ov_max = 15;
        float ov_scale = 0;
        bool ov_structure = false;
        if (j.contains("opening_value")) {
            const auto &o = j.at("opening_value");
            if (!o.at("max_drawn").is_number_integer() ||
                (o.contains("min_drawn") && !o.at("min_drawn").is_number_integer()))
                throw std::invalid_argument("invalid opening value phase");
            ov_min = o.value("min_drawn", 0);
            ov_max = o.at("max_drawn").get<int>();
            ov_scale = o.at("scale").get<float>();
            auto schema = o.at("feature_schema").get<std::string>();
            ov_structure = schema == "early_state_structure32_v1";
            if (ov_min < 0 || ov_min > ov_max || ov_max > (ov_structure ? graph_max_drawn : 15))
                throw std::invalid_argument("invalid opening value phase");
            if (!std::isfinite(ov_scale) || ov_scale < 0 || ov_scale > 1)
                throw std::invalid_argument("invalid opening value scale");
            if (!ov_structure && schema != "early_state64_d4_v1")
                throw std::invalid_argument("invalid opening value feature schema");
            ov = layers(o.at("layers"), ov_structure ? 32 : 64);
        }
        std::vector<EarlyLayer> mgv, mgv_encoder;
        float mgv_scale = 0;
        int mgv_first = middle_start, mgv_last = graph_max_drawn;
        if (j.contains("middle_graph_value")) {
            const auto &o = j.at("middle_graph_value");
            if ((o.contains("min_drawn") && !o.at("min_drawn").is_number_integer()) ||
                (o.contains("max_drawn") && !o.at("max_drawn").is_number_integer()))
                throw std::invalid_argument("invalid graph value phase");
            mgv_first = o.value("min_drawn", middle_start);
            mgv_last = o.value("max_drawn", graph_max_drawn);
            if (o.contains("encoder")) {
                const auto &encoder = o.at("encoder");
                const auto schema = encoder.at("feature_schema").get<std::string>();
                if (schema != "early_edge_graph_v1" && schema != "early_edge_graph_deep_v1")
                    throw std::invalid_argument("invalid graph value encoder");
                mgv_encoder =
                    graph_layers(encoder.at("layers"), schema == "early_edge_graph_v1" ? 3 : 4);
            }
            if (!ov.empty() || mgv_first < 0 || mgv_first > mgv_last || mgv_last > graph_max_drawn ||
                (mgv_encoder.empty() && (op_kind != OpeningPolicy::graph || mgv_last > op_max)))
                throw std::invalid_argument("graph value requires a graph encoder and no opening value");
            mgv_scale = o.at("scale").get<float>();
            if (o.at("feature_schema") != "early_edge_pool56_v1" || !std::isfinite(mgv_scale) ||
                mgv_scale < 0 || mgv_scale > 1)
                throw std::invalid_argument("invalid middle graph value");
            mgv = layers(o.at("layers"), 56);
        }
        JointEdgeBoxGraph joint;
        if (j.contains("joint_graph"))
            joint.load(j.at("joint_graph"));
        memory.clear();
        memory_mix = j.value("memory_mix", 1.f);
        if (!std::isfinite(memory_mix) || memory_mix < 0 || memory_mix > 1)
            throw std::invalid_argument("invalid memory mix");
        motifs.clear();
        motif_scale = j.value("motif_scale", 1.f);
        motif_max_drawn = j.value("motif_max_drawn", 16);
        if (!std::isfinite(motif_scale) || std::abs(motif_scale) > 10 || motif_max_drawn < 0 ||
            motif_max_drawn > 59)
            throw std::invalid_argument("invalid motif scale/phase");
        if (j.contains("motifs")) {
            if (j.value("motif_schema", std::string()) != "early_edge10_d4_v1" ||
                !j["motifs"].is_object())
                throw std::invalid_argument("invalid motif schema");
            for (auto it = j["motifs"].begin(); it != j["motifs"].end(); ++it) {
                uint64_t key = std::stoull(it.key());
                float v = it.value();
                if (key >= (1ull << 24) || !std::isfinite(v))
                    throw std::invalid_argument("invalid motif tensor");
                motifs[key] = v;
            }
        }
        if (j.contains("memory")) {
            if (!j["memory"].is_array() || j["memory"].size() > 100000)
                throw std::invalid_argument("invalid memory rows");
            for (const auto &r : j["memory"]) {
                Mask m = std::stoull(r.at("mask").get<std::string>());
                MemoryRow row;
                row.own = r.at("own");
                row.other = r.at("other");
                row.logits.fill(-8.f);
                if (m >> 60 || row.own < 0 || row.other < 0 || row.own > 25 || row.other > 25)
                    throw std::invalid_argument("invalid memory state");
                for (auto it = r.at("logits").begin(); it != r.at("logits").end(); ++it) {
                    int e = std::stoi(it.key());
                    float v = it.value();
                    if (e < 0 || e >= 60 || m >> e & 1 || !std::isfinite(v))
                        throw std::invalid_argument("invalid memory action");
                    row.logits[e] = v;
                }
                memory[m].push_back(row);
            }
        }
        policy = std::move(p);
        value = std::move(v);
        opening_policy = std::move(op);
        middle_policy = std::move(middle);
        opening_policy_max_drawn = op_max;
        middle_policy_min_drawn = middle_min;
        opening_kind = op_kind;
        lookahead = a;
        version = "early:" + path + ":" + j.at("style").get<std::string>();
        ready = true;
        opening_value = std::move(ov);
        opening_value_min_drawn = ov_min;
        opening_value_max_drawn = ov_max;
        opening_value_scale = ov_scale;
        opening_value_structure = ov_structure;
        middle_graph_value = std::move(mgv);
        graph_value_encoder = std::move(mgv_encoder);
        middle_graph_value_scale = mgv_scale;
        graph_value_first = mgv_first;
        graph_value_last = mgv_last;
        joint_graph = std::move(joint);
    }
    template <int Outputs>
    static void hidden_avx2(const EarlyLayer &layer, const float *input, float *output) {
        if (layer.skip_zero_weights)
            early_hidden_avx2<Outputs, true>(layer, input, output);
        else
            early_hidden_avx2<Outputs, false>(layer, input, output);
    }
    template <size_t N>
    static float forward_scalar(const std::array<float, N> &input,
                                const std::vector<EarlyLayer> &layers) {
        std::array<float, 64> a{}, b{};
        std::copy(input.begin(), input.end(), a.begin());
        for (size_t i = 0; i < layers.size(); i++) {
            const auto &l = layers[i];
            for (int o = 0; o < l.outputs; o++) {
                float z = l.bias[o];
                for (auto [k, w] : l.rows[o])
                    z += a[k] * w;
                b[o] = i + 1 == layers.size() ? z : std::max(0.f, z);
            }
            a.swap(b);
        }
        return a[0];
    }
    template <size_t N>
    static float forward(const std::array<float, N> &input, const std::vector<EarlyLayer> &layers,
                         bool vectorized) {
        if (!vectorized)
            return forward_scalar(input, layers);
        std::array<float, 64> scratch[2];
        const float *a = input.data();
        for (size_t i = 0; i < layers.size(); i++) {
            const auto &l = layers[i];
            float *b = scratch[i % 2].data();
            const bool last = i + 1 == layers.size();
            if (!last && !l.packed.empty()) {
                switch (l.outputs) {
                case 12:
                    hidden_avx2<12>(l, a, b);
                    break;
                case 24:
                    hidden_avx2<24>(l, a, b);
                    break;
                case 48:
                    hidden_avx2<48>(l, a, b);
                    break;
                }
            } else {
                for (int o = 0; o < l.outputs; o++) {
                    float z = l.bias[o];
                    for (auto [k, w] : l.rows[o])
                        z += a[k] * w;
                    b[o] = last ? z : std::max(0.f, z);
                }
            }
            a = b;
        }
        return a[0];
    }
    float state_residual(Mask board, State s) const {
        // Before edge 16 the board input is sparse. Preserve ascending input order.
        std::array<float, 64> a{}, b{};
        const auto &first = opening_value.front();
        const float tail[] = {s.own / 25.f, s.other / 25.f, pc(s.mask) / 60.f, 1.f};
        for (int o = 0; o < first.outputs; o++) {
            float z = first.bias[o];
            Mask bits = board;
            while (bits) {
                int e = bit(bits);
                bits &= bits - 1;
                z += first.dense[o][e];
            }
            for (int j = 0; j < 4; j++)
                z += tail[j] * first.dense[o][60 + j];
            a[o] = opening_value.size() == 1 ? z : std::max(0.f, z);
        }
        for (size_t i = 1; i < opening_value.size(); i++) {
            const auto &l = opening_value[i];
            for (int o = 0; o < l.outputs; o++) {
                float z = l.bias[o];
                for (auto [k, w] : l.rows[o])
                    z += a[k] * w;
                b[o] = i + 1 == opening_value.size() ? z : std::max(0.f, z);
            }
            a.swap(b);
        }
        return a[0];
    }
    float state_value(const Geometry &g, State s, const std::array<float, 32> &descriptor, Mask board,
                      bool vectorized) const {
        float raw = forward(descriptor, value, vectorized);
        if (!opening_value.empty() && opening_value_scale > 0 && pc(s.mask) >= opening_value_min_drawn &&
            pc(s.mask) <= opening_value_max_drawn) {
            if (opening_value_structure)
                raw += opening_value_scale * std::tanh(forward(descriptor, opening_value, vectorized));
            else {
                if (board == ~Mask(0)) {
                    board = s.mask;
                    for (int k = 1; k < 8; k++)
                        board = std::min(board, g.transformed(s.mask, k));
                }
                raw += opening_value_scale * std::tanh(state_residual(board, s));
            }
        }
        return std::tanh(raw);
    }
    bool root_proof_logits(const Geometry &g, const State &s, std::array<float, 60> &logits) const {
        if (!joint_graph.proof_only || !joint_graph.enabled(pc(s.mask)))
            return false;
        logits = joint_graph.predict(g, s).logits;
        return true;
    }
    Prediction predict(const Features &f, InferenceProfile *profile = nullptr) const {
        const bool vectorized = simd();
        if (!ready)
            throw std::runtime_error("early network unavailable");
        static const Geometry g;
        State s;
        for (int e = 0; e < 60; e++)
            if (f.actions[e][0] < .5)
                s.mask |= Mask(1) << e;
        s.own = std::lround(f.global[0] * 25);
        s.other = std::lround(f.global[1] * 25);
        const int drawn = pc(s.mask);
        if (!joint_graph.proof_only && joint_graph.enabled(drawn)) {
            Prediction joint = joint_graph.predict(g, s);
            if (!joint_graph.use_value) {
                EarlyDescriptor d(g, s);
                joint.win = joint.margin = state_value(g, s, d.x, ~Mask(0), vectorized);
            }
            return joint;
        }
        EarlyDescriptor d(g, s);
        Prediction p;
        const bool opening = !opening_policy.empty() && drawn <= opening_policy_max_drawn;
        const bool residual = !opening_value_structure && !opening_value.empty() &&
                              opening_value_scale > 0 && pc(s.mask) <= opening_value_max_drawn;
        const bool opening_board = opening && opening_kind == OpeningPolicy::board;
        const bool opening_graph = opening && opening_kind == OpeningPolicy::graph;
        const auto &active_policy =
            opening && opening_kind == OpeningPolicy::structure ? opening_policy : policy;
        std::array<Mask, 8> board_frames{};
        Mask board = ~Mask(0);
        if (opening_board || residual)
            for (int k = 0; k < 8; k++) {
                board_frames[k] = g.transformed(s.mask, k);
                board = std::min(board, board_frames[k]);
            }
        std::array<float, 60> graph_logits;
        const bool pooled_value =
            drawn >= graph_value_first && drawn <= graph_value_last && middle_graph_value_scale > 0;
        const bool reuse_policy = pooled_value && graph_value_encoder.empty();
        if (!pooled_value)
            p.win = p.margin = state_value(g, s, d.x, board, vectorized);
        OpeningGraphPool pool;
        Mask safe = 0;
        if (pooled_value)
            for (int e = 0; e < 60; e++)
                if (!d.gain[e] && !d.thirds[e])
                    safe |= Mask(1) << e;
        if (opening_graph) {
            const auto &graph = drawn >= middle_policy_min_drawn && !middle_policy.empty()
                                    ? middle_policy
                                    : opening_policy;
            graph_logits =
                opening_graph_logits(g, s, d.degree, graph, reuse_policy ? &pool : nullptr, safe);
        }
        if (pooled_value) {
            if (!reuse_policy)
                opening_graph_logits(g, s, d.degree, graph_value_encoder, &pool, safe);
            const float correction =
                middle_graph_value_scale *
                std::tanh(forward(pool.features(d.x), middle_graph_value, vectorized));
            p.win = p.margin = std::tanh(forward(d.x, value, vectorized) + correction);
        }
#ifdef PENCIL_DESCRIPTOR_VALUE_CACHE
        struct ValueMemo {
            std::array<float, 32> descriptor;
            float value;
        };
        std::array<ValueMemo, 16> value_memo;
        int value_memo_count = 0;
#endif
        for (int e = 0; e < 60; e++) {
            if (s.mask >> e & 1 || s.terminal()) {
                p.logits[e] = -1e9f;
                continue;
            }
            auto [a, b] = g.adjacent[e];
            int q = d.gain[e], mn = b < 0 ? d.degree[a] : std::min(d.degree[a], d.degree[b]),
                mx = b < 0 ? d.degree[a] : std::max(d.degree[a], d.degree[b]);
            State child = s;
            child.apply(g, e);
            EarlyDescriptor c(g, child);
            auto [x, y] = g.xy[e];
            std::array<float, 32> v{};
            v[0] = q;
            v[1] = d.thirds[e];
            v[2] = b < 0;
            v[3] = mn;
            v[4] = mx;
            v[5] = d.bridge(a, b);
            for (int k = 2; k <= 4; k++)
                v[4 + k] = (d.degree[a] == k) + (b >= 0 && d.degree[b] == k);
            v[9] = 1 - (std::abs(x - 5) + std::abs(y - 5)) / 10.f;
            auto corner = [](int i) { return i == 0 || i == 4 || i == 20 || i == 24; };
            v[10] = corner(a) || corner(b);
            const int source[] = {7, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24};
            for (int k = 0; k < 12; k++)
                v[11 + k] = c.x[source[k]] - d.x[source[k]];
            v[23] = q > 0;
            v[24] = s.own + q >= 13;
            v[25] = d.x[4] > 0;
            v[26] = d.x[5] > 0;
            v[27] = d.x[22];
            v[28] = b < 0 ? d.sizes[a] : std::max(d.sizes[a], d.sizes[b]);
            v[29] = c.x[20] - d.x[20];
            v[30] = c.x[23];
            v[31] = 1;
            Mask child_board = ~Mask(0);
            if (residual && pc(child.mask) <= opening_value_max_drawn)
                for (int k = 0; k < 8; k++)
                    child_board = std::min(child_board, board_frames[k] | (Mask(1) << g.symmetry[k][e]));
            float child_value;
#ifdef PENCIL_DESCRIPTOR_VALUE_CACHE
            // Descriptor-only circuits give identical values for identical descriptors.
            // A board residual depends on additional occupied-edge bits, so bypass it.
            bool value_hit = false;
            if (!residual)
                for (int i = 0; i < value_memo_count; i++)
                    if (value_memo[i].descriptor == c.x) {
                        child_value = value_memo[i].value;
                        value_hit = true;
                        break;
                    }
            if (!value_hit) {
                child_value = state_value(g, child, c.x, child_board, vectorized);
                if (!residual && value_memo_count < int(value_memo.size()))
                    value_memo[value_memo_count++] = {c.x, child_value};
            }
#else
            child_value = state_value(g, child, c.x, child_board, vectorized);
#endif
            p.logits[e] = forward(v, active_policy, vectorized) + lookahead * (q ? 1 : -1) * child_value;
            if (opening_board) {
                int focal = 60;
                Mask board = ~Mask(0);
                for (int k = 0; k < 8; k++) {
                    int f = g.symmetry[k][e];
                    if (f < focal || (f == focal && board_frames[k] < board)) {
                        focal = f;
                        board = board_frames[k];
                    }
                }
                std::array<float, 64> input{};
                for (int j = 0; j < 60; j++)
                    input[j] = (board >> j) & 1;
                input[60] = focal / 59.f;
                input[61] = s.own / 25.f;
                input[62] = s.other / 25.f;
                input[63] = pc(s.mask) / 60.f;
                p.logits[e] += forward(input, opening_policy, vectorized);
            }
            if (opening_graph)
                p.logits[e] += graph_logits[e];
            if (!motifs.empty() && pc(s.mask) <= motif_max_drawn && !q && !d.thirds[e]) {
                auto it = motifs.find(motif_key(g, s.mask, e));
                if (it != motifs.end())
                    p.logits[e] += motif_scale * it->second;
            }
        }
        if (!memory.empty()) {
            std::array<float, 60> sum{};
            int count = 0;
            for (int k = 0; k < 8; k++) {
                Mask m = g.transformed(s.mask, k);
                auto it = memory.find(m);
                if (it == memory.end())
                    continue;
                for (const auto &r : it->second)
                    if (r.own == s.own && r.other == s.other) {
                        count++;
                        for (int e = 0; e < 60; e++)
                            sum[e] += r.logits[g.symmetry[k][e]];
                    }
            }
            if (count)
                for (int e = 0; e < 60; e++)
                    if (!(s.mask >> e & 1))
                        p.logits[e] = (1 - memory_mix) * p.logits[e] + memory_mix * sum[e] / count;
        }
        return p;
    }
};
} // namespace pencil
