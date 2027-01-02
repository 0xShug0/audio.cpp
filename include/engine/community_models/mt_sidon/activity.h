#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace engine::community_models::mt_sidon {

// Convert the diarizer's interleaved 10 ms output to the W2V-BERT 20 ms clock.
// Keep every channel: even unselected speakers must contribute to the background.
class Activity {
public:
    Activity(const std::vector<float> & probabilities, size_t channels, int requested) {
        if (!channels || probabilities.empty() || probabilities.size() % channels ||
            requested < 0 || static_cast<size_t>(requested) > channels)
            throw std::invalid_argument("Invalid MT-Sidon speaker count or probability matrix");
        const size_t frames = std::max<size_t>(1, probabilities.size() / channels / 2);
        masks_.resize(channels, std::vector<float>(frames));
        std::vector<double> mass(channels);
        std::vector<size_t> onset(channels, frames);
        for (size_t c = 0; c < channels; ++c) {
            size_t active = 0;
            for (size_t t = 0; t < frames; ++t) {
                const size_t i = 2 * t * channels + c;
                const float p = (probabilities[i] + (i + channels < probabilities.size() ?
                    probabilities[i + channels] : probabilities[i])) * .5f;
                if (!std::isfinite(p)) throw std::runtime_error("Non-finite Sortformer probability");
                masks_[c][t] = p;
                mass[c] += p;
                if (p > .5f) {
                    onset[c] = std::min(onset[c], t);
                    ++active;
                }
            }
            if (requested || active > 50) speakers_.push_back(c);
        }
        if (speakers_.empty())
            speakers_.push_back(std::max_element(mass.begin(), mass.end()) - mass.begin());
        std::stable_sort(speakers_.begin(), speakers_.end(), [&](auto a, auto b) { return mass[a] > mass[b]; });
        speakers_.resize(std::min<size_t>(speakers_.size(), requested ? requested : 4));
        std::stable_sort(speakers_.begin(), speakers_.end(), [&](auto a, auto b) { return onset[a] < onset[b]; });
    }

    size_t size() const { return speakers_.size(); }
    std::vector<std::vector<float>> window(size_t speaker, size_t offset, size_t count) const {
        const auto id = speakers_.at(speaker);
        std::vector<std::vector<float>> result(2, std::vector<float>(count));
        for (size_t t = 0; t < count; ++t) {
            const size_t frame = std::min(offset + t, masks_[id].size() - 1);
            result[0][t] = masks_[id][frame];
            for (size_t c = 0; c < masks_.size(); ++c)
                if (c != id) result[1][t] = std::max(result[1][t], masks_[c][frame]);
        }
        return result;
    }

private:
    std::vector<size_t> speakers_;
    std::vector<std::vector<float>> masks_;
};
} // namespace engine::community_models::mt_sidon
