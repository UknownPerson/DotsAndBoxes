#pragma once
// Included after EarlyLayer, inside namespace pencil.
struct OpeningGraphNeighbours {
    struct Relation {
        std::array<int, 4> edges{};
        int count = 0;
    };
    std::array<std::array<Relation, 3>, 60> neighbours{};

    explicit OpeningGraphNeighbours(const Geometry &g) {
        for (int edge = 0; edge < 60; edge++) {
            auto [x, y] = g.xy[edge];
            auto add = [&](int relation, int dx, int dy) {
                int neighbour = g.edge(x + dx, y + dy);
                if (neighbour >= 0) {
                    auto &group = neighbours[edge][relation];
                    group.edges[group.count++] = neighbour;
                }
            };
            for (int sign : {-1, 1}) {
                add(0, x % 2 ? 0 : 2 * sign, x % 2 ? 2 * sign : 0);
                add(2, x % 2 ? 2 * sign : 0, x % 2 ? 0 : 2 * sign);
                for (int dy : {-1, 1})
                    add(1, sign, dy);
            }
            for (auto &group : neighbours[edge])
                std::sort(group.edges.begin(), group.edges.begin() + group.count);
        }
    }

    template <size_t Channels>
    void messages(const std::array<std::array<float, Channels>, 60> &state, int edge,
                  float *output) const {
        std::copy(state[edge].begin(), state[edge].end(), output);
        for (const auto &group : neighbours[edge]) {
            output += Channels;
            float inverse = group.count ? 1.f / group.count : 0.f;
            for (size_t c = 0; c < Channels; c++) {
                float sum = 0;
                for (int i = 0; i < group.count; i++)
                    sum += state[group.edges[i]][c];
                output[c] = sum * inverse;
            }
        }
    }
};

template <size_t Inputs>
inline float opening_graph_linear(const std::array<float, Inputs> &x, const EarlyLayer &layer,
                                  int channel) {
    float sum = layer.bias[channel];
    const auto &weights = layer.dense[channel];
    for (size_t i = 0; i < Inputs; i++)
        sum += x[i] * weights[i];
    return sum;
}

inline std::array<float, 12> opening_graph_step(const OpeningGraphNeighbours &graph,
                                                const std::array<std::array<float, 12>, 60> &state,
                                                const std::array<float, 12> &pooled, int edge,
                                                const EarlyLayer &layer) {
    std::array<float, 60> messages;
    graph.messages(state, edge, messages.data());
    std::copy(pooled.begin(), pooled.end(), messages.begin() + 48);
    std::array<float, 12> hidden;
    for (int c = 0; c < 12; c++)
        hidden[c] = std::max(0.f, opening_graph_linear(messages, layer, c));
    return hidden;
}

struct OpeningGraphPool {
    std::array<float, 12> legal{}, safe{};
    int legal_count = 0, safe_count = 0;

    void add(const std::array<float, 12> &hidden, bool is_safe) {
        ++legal_count;
        for (int c = 0; c < 12; c++)
            legal[c] += hidden[c];
        if (is_safe) {
            ++safe_count;
            for (int c = 0; c < 12; c++)
                safe[c] += hidden[c];
        }
    }

    std::array<float, 56> features(const std::array<float, 32> &descriptor) const {
        std::array<float, 56> result;
        std::copy(descriptor.begin(), descriptor.end(), result.begin());
        for (int c = 0; c < 12; c++) {
            result[32 + c] = legal[c] / std::max(1, legal_count);
            result[44 + c] = safe[c] / std::max(1, safe_count);
        }
        return result;
    }
};

inline std::array<float, 60> opening_graph_logits(const Geometry &g, State s,
                                                  const std::array<int, 25> &degree,
                                                  const std::vector<EarlyLayer> &layers,
                                                  OpeningGraphPool *pool = nullptr, Mask safe_mask = 0) {
    static const OpeningGraphNeighbours graph(g);
    std::array<std::array<float, 8>, 60> input;
    std::array<std::array<float, 12>, 60> first;
    std::array<float, 12> pooled{};
    const float phase = pc(s.mask) / 60.f;
    for (int edge = 0; edge < 60; edge++) {
        auto [x, y] = g.xy[edge];
        auto [a, b] = g.adjacent[edge];
        int first_degree = degree[a], second_degree = b < 0 ? first_degree : degree[b];
        input[edge] = {float(s.mask >> edge & 1),
                       float(b < 0),
                       1.f - (std::abs(x - 5) + std::abs(y - 5)) / 10.f,
                       std::min(first_degree, second_degree) / 4.f,
                       std::max(first_degree, second_degree) / 4.f,
                       s.own / 25.f,
                       s.other / 25.f,
                       phase};
    }
    for (int edge = 0; edge < 60; edge++) {
        std::array<float, 32> messages;
        graph.messages(input, edge, messages.data());
        for (int c = 0; c < 12; c++) {
            float value = std::max(0.f, opening_graph_linear(messages, layers[0], c));
            first[edge][c] = value;
            pooled[c] += value;
        }
    }
    for (auto &value : pooled)
        value /= 60.f;
    if (layers.size() == 4) {
        std::array<std::array<float, 12>, 60> second;
        std::array<float, 12> next_pool{};
        for (int edge = 0; edge < 60; edge++) {
            second[edge] = opening_graph_step(graph, first, pooled, edge, layers[1]);
            for (int c = 0; c < 12; c++)
                next_pool[c] += second[edge][c];
        }
        for (auto &value : next_pool)
            value /= 60.f;
        std::array<float, 60> logits{};
        for (int edge = 0; edge < 60; edge++)
            if (!(s.mask >> edge & 1)) {
                auto hidden = opening_graph_step(graph, second, next_pool, edge, layers[2]);
                logits[edge] = opening_graph_linear(hidden, layers[3], 0);
                if (pool)
                    pool->add(hidden, safe_mask >> edge & 1);
            }
        return logits;
    }
    std::array<float, 60> logits{};
    for (int edge = 0; edge < 60; edge++) {
        if (s.mask >> edge & 1)
            continue;
        auto hidden = opening_graph_step(graph, first, pooled, edge, layers[1]);
        logits[edge] = opening_graph_linear(hidden, layers[2], 0);
        if (pool)
            pool->add(hidden, safe_mask >> edge & 1);
    }
    return logits;
}
