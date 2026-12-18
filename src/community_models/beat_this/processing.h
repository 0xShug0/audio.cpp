#pragma once

#include <cstddef>
#include <functional>
#include <vector>

namespace engine::community_models::beat_this {

struct Events {
    std::vector<double> beats;
    std::vector<double> downbeats;
};

using Predict = std::function<std::vector<float>(const std::vector<float> &)>;
std::vector<float> log_mel(const std::vector<float> & samples, int rate, int channels, size_t threads);
std::vector<float> track(const std::vector<float> & mel, const Predict & predict);
Events minimal(const std::vector<float> & logits);

}
