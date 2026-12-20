#pragma once
#include <array>
namespace pencil {
struct Prediction {
    std::array<float, 60> logits{};
    float win = 0, margin = 0;
};
struct InferenceProfile {
    std::array<double, 4> milliseconds{};
};
} // namespace pencil
