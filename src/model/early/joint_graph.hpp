#pragma once
#include "../../game/state.hpp"
#include "../interface.hpp"
#include "../../../third_party/nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace pencil {

class JointEdgeBoxGraph {
    static constexpr int width = 32;
    using Hidden = std::array<float, width>;

    struct Linear {
        std::vector<float> weights, bias;

        void load(const nlohmann::json &json, int inputs, int outputs) {
            const auto rows = json.at("weight").get<std::vector<std::vector<float>>>();
            bias = json.at("bias").get<std::vector<float>>();
            if (rows.size() != size_t(outputs) || bias.size() != size_t(outputs))
                throw std::invalid_argument("invalid joint graph output shape");
            for (const auto &row : rows) {
                if (row.size() != size_t(inputs))
                    throw std::invalid_argument("invalid joint graph input shape");
            }
            // Adjacent output channels can accumulate independently in a SIMD vector.
            weights.resize(size_t(inputs) * outputs);
            for (int i = 0; i < inputs; ++i)
                for (int j = 0; j < outputs; ++j)
                    weights[i * outputs + j] = rows[j][i];
            for (float x : weights)
                if (!std::isfinite(x))
                    throw std::invalid_argument("nonfinite joint weights");
            for (float x : bias)
                if (!std::isfinite(x))
                    throw std::invalid_argument("nonfinite joint bias");
        }

        template <int Output, size_t Input>
        std::array<float, Output> forward(const std::array<float, Input> &x) const {
            std::array<float, Output> y{};
            for (size_t i = 0; i < Input; ++i)
                for (int j = 0; j < Output; ++j)
                    y[j] += weights[i * Output + j] * x[i];
            for (int j = 0; j < Output; ++j)
                y[j] += bias[j];
            return y;
        }
    };

    struct Normalization {
        Hidden weight, bias;
    };
    struct Block {
        Linear box, edge;
        Normalization box_norm, edge_norm;
    };
    Linear edge_input, box_input, policy_hidden, policy_output, value_hidden, value_output;
    std::array<Block, 4> blocks;
    int first = 60, last = -1;

    static void load_norm(Normalization &norm, const nlohmann::json &json) {
        const auto read = [&json](const char *name) {
            const auto &values = json.at(name);
            if (!values.is_array() || values.size() != width)
                throw std::invalid_argument("invalid joint normalization shape");
            return values.get<Hidden>();
        };
        norm.weight = read("weight");
        norm.bias = read("bias");
        for (float x : norm.weight)
            if (!std::isfinite(x))
                throw std::invalid_argument("nonfinite joint normalization");
        for (float x : norm.bias)
            if (!std::isfinite(x))
                throw std::invalid_argument("nonfinite joint normalization");
    }

    static Hidden relu(Hidden x) {
        for (auto &value : x)
            value = std::max(0.f, value);
        return x;
    }

    static void update(Hidden &x, const Hidden &delta, const Normalization &norm) {
        float mean = 0;
        for (int k = 0; k < width; ++k) {
            x[k] += std::max(0.f, delta[k]);
            mean += x[k];
        }
        mean /= width;
        float variance = 0;
        for (float value : x)
            variance += (value - mean) * (value - mean);
        const float scale = 1.f / std::sqrt(variance / width + 1e-5f);
        for (int k = 0; k < width; ++k)
            x[k] = (x[k] - mean) * scale * norm.weight[k] + norm.bias[k];
    }

  public:
    bool use_value = false;
    bool proof_only = false;

    void load(const nlohmann::json &json) {
        if (json.at("schema") != "joint_edge_box32x4_v1")
            throw std::invalid_argument("invalid joint graph schema");
        first = json.at("first").get<int>();
        last = json.at("last").get<int>();
        if (first < 8 || last > 59 || first > last)
            throw std::invalid_argument("invalid joint graph phase");
        use_value = json.at("use_value").get<bool>();
        proof_only = json.value("proof_only", false);
        if (proof_only && use_value)
            throw std::invalid_argument("proof-only graph cannot replace the value head");
        edge_input.load(json.at("edge_input"), 6, width);
        box_input.load(json.at("box_input"), 8, width);
        policy_hidden.load(json.at("policy_hidden"), width, width);
        policy_output.load(json.at("policy_output"), width, 1);
        value_hidden.load(json.at("value_hidden"), 2 * width + 3, width);
        value_output.load(json.at("value_output"), width, 1);
        const auto &layers = json.at("blocks");
        if (!layers.is_array() || layers.size() != blocks.size())
            throw std::invalid_argument("invalid joint graph depth");
        for (size_t i = 0; i < blocks.size(); ++i) {
            auto &block = blocks[i];
            const auto &layer = layers[i];
            block.box.load(layer.at("box"), 2 * width, width);
            block.edge.load(layer.at("edge"), 3 * width, width);
            load_norm(block.box_norm, layer.at("box_norm"));
            load_norm(block.edge_norm, layer.at("edge_norm"));
        }
    }

    bool enabled(int drawn) const { return first <= drawn && drawn <= last; }

    Prediction predict(const Geometry &g, const State &state) const {
        std::array<Hidden, 60> edges;
        std::array<Hidden, 25> boxes;
        std::array<int, 25> free;
        const std::array<float, 3> context{state.own / 25.f, state.other / 25.f, pc(state.mask) / 60.f};
        for (int box = 0; box < 25; ++box) {
            free[box] = pc(g.box[box] & ~state.mask);
            std::array<float, 8> input{};
            input[free[box]] = 1;
            std::copy(context.begin(), context.end(), input.begin() + 5);
            boxes[box] = relu(box_input.forward<width>(input));
        }
        for (int edge = 0; edge < 60; ++edge) {
            const auto [a, b] = g.adjacent[edge];
            const float degree = b < 0 ? free[a] / 4.f : (free[a] + free[b]) / 8.f;
            std::array<float, 6> input{float((state.mask >> edge) & 1),
                                       float(b < 0),
                                       degree,
                                       context[0],
                                       context[1],
                                       context[2]};
            edges[edge] = relu(edge_input.forward<width>(input));
        }
        Hidden global{};
        for (const auto &block : blocks) {
            global.fill(0);
            for (int box = 0; box < 25; ++box) {
                std::array<float, 2 * width> input{};
                std::copy(boxes[box].begin(), boxes[box].end(), input.begin());
                for (Mask remaining = g.box[box]; remaining; remaining &= remaining - 1) {
                    const auto &edge = edges[bit(remaining)];
                    for (int k = 0; k < width; ++k)
                        input[width + k] += edge[k] * .25f;
                }
                update(boxes[box], block.box.forward<width>(input), block.box_norm);
                for (int k = 0; k < width; ++k)
                    global[k] += boxes[box][k] / 25.f;
            }
            for (int edge = 0; edge < 60; ++edge) {
                const auto [a, b] = g.adjacent[edge];
                std::array<float, 3 * width> input;
                for (int k = 0; k < width; ++k) {
                    input[k] = edges[edge][k];
                    input[width + k] = b < 0 ? boxes[a][k] : (boxes[a][k] + boxes[b][k]) * .5f;
                    input[2 * width + k] = global[k];
                }
                update(edges[edge], block.edge.forward<width>(input), block.edge_norm);
            }
        }
        Prediction prediction;
        std::array<float, 2 * width + 3> value_features{};
        const int legal = 60 - pc(state.mask);
        for (int edge = 0; edge < 60; ++edge) {
            if (((state.mask >> edge) & 1) || state.terminal()) {
                prediction.logits[edge] = -1e9f;
                continue;
            }
            prediction.logits[edge] =
                policy_output.forward<1>(relu(policy_hidden.forward<width>(edges[edge])))[0];
            if (use_value)
                for (int k = 0; k < width; ++k)
                    value_features[k] += edges[edge][k] / legal;
        }
        if (use_value) {
            std::copy(global.begin(), global.end(), value_features.begin() + width);
            std::copy(context.begin(), context.end(), value_features.begin() + 2 * width);
            const float logit =
                value_output.forward<1>(relu(value_hidden.forward<width>(value_features)))[0];
            prediction.win = prediction.margin = std::tanh(.5f * logit);
        }
        return prediction;
    }
};

} // namespace pencil
