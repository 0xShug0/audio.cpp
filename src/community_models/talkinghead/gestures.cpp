#include "engine/community_models/talkinghead/gestures.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace engine::community_models::talkinghead {

std::vector<GestureOffset> gesture_offsets(const std::vector<Gesture> & gestures, size_t frames, size_t first_frame) {
    constexpr double pi = 3.141592653589793238462643383279502884;
    // Accumulate as Python doubles and convert once, preserving overlap sums.
    std::vector<std::array<std::optional<double>, 3>> accumulated(frames);
    for (const auto & gesture : gestures) {
        size_t axis;
        double oscillations;
        double sign = 1.0;
        if (gesture.type == "nod") {
            axis = 0;
            oscillations = 1.0;
        } else if (gesture.type == "double_nod") {
            axis = 0;
            oscillations = 2.0;
        } else if (gesture.type == "shake") {
            axis = 1;
            oscillations = 1.5;
        } else if (gesture.type == "tilt") {
            axis = 2;
            oscillations = .5;
        } else if (gesture.type == "look_left" || gesture.type == "look_right") {
            axis = 1;
            oscillations = .5;
            sign = gesture.type == "look_left" ? -1.0 : 1.0;
        } else if (gesture.type == "look_up") {
            axis = 0;
            oscillations = .5;
            sign = -1.0;
        } else {
            throw std::invalid_argument("Unknown TalkingHead gesture: " + gesture.type);
        }
        // nearbyint uses ties-to-even under the default floating-point mode,
        // matching Python round rather than C++ round's ties-away-from-zero.
        const auto start = static_cast<int64_t>(std::nearbyint(gesture.time_sec * 25.0));
        const auto count = std::max<int64_t>(2, static_cast<int64_t>(std::nearbyint(gesture.duration_sec * 25.0)));
        for (int64_t j = 0; j < count; ++j) {
            const auto index = start + j;
            if (index < 0 || static_cast<uint64_t>(index) < first_frame ||
                static_cast<uint64_t>(index) - first_frame >= frames)
                continue;
            const double u = static_cast<double>(j) / static_cast<double>(count - 1);
            const double envelope = .5 - .5 * std::cos(2.0 * pi * u);
            const double value = gesture.amplitude * sign * envelope *
                                 (oscillations >= 1.0 ? std::sin(2.0 * pi * oscillations * u) : 1.0);
            auto & offset = accumulated[static_cast<size_t>(index) - first_frame][axis];
            offset = offset.value_or(0.0) + value;
        }
    }
    std::vector<GestureOffset> result(frames);
    for (size_t i = 0; i < frames; ++i)
        for (size_t axis = 0; axis < 3; ++axis)
            if (accumulated[i][axis])
                result[i][axis] = static_cast<float>(*accumulated[i][axis]);
    return result;
}

std::vector<Gesture> auto_gestures(const std::vector<float> & wav16k, uint64_t seed) {
    constexpr int64_t hop = 640;
    constexpr int64_t frame_length = 1280;
    const auto samples = static_cast<int64_t>(wav16k.size());
    const auto frames = static_cast<size_t>(1 + samples / hop);
    std::vector<float> db(frames);
    float reference_power = 0.0f;
    // librosa RMS: centered constant-zero padding, mean of float32 squares,
    // sqrt, then amplitude_to_db squares the RMS again before power_to_db.
    // A double accumulator avoids extra rounding from sequential float sums;
    // NumPy's reduction order need not be bit-identical at threshold boundaries.
    for (size_t i = 0; i < frames; ++i) {
        const auto first = static_cast<int64_t>(i) * hop - frame_length / 2;
        double sum = 0.0;
        for (int64_t j = 0; j < frame_length; ++j) {
            const auto index = first + j;
            if (index >= 0 && index < samples) {
                const float sample = wav16k[static_cast<size_t>(index)];
                const float square = sample * sample;
                sum += square;
            }
        }
        const float rms = std::sqrt(static_cast<float>(sum / static_cast<double>(frame_length)));
        db[i] = rms * rms;
        reference_power = std::max(reference_power, db[i]);
    }
    constexpr float amin = 1e-5f;
    constexpr float min_power = amin * amin;
    const float reference_db = 10.0f * std::log10(std::max(min_power, reference_power));
    for (auto & value : db)
        value = 10.0f * std::log10(std::max(min_power, value)) - reference_db;
    const float floor_db = *std::max_element(db.begin(), db.end()) - 80.0f;
    for (auto & value : db)
        value = std::max(value, floor_db);

    auto ordered = db;
    std::sort(ordered.begin(), ordered.end());
    const size_t middle = frames / 2;
    const float median = frames % 2 ? ordered[middle] : (ordered[middle - 1] + ordered[middle]) / 2.0f;
    std::vector<bool> speech(frames);
    for (size_t i = 0; i < frames; ++i)
        speech[i] = db[i] > median - 3.0f;
    std::vector<size_t> peaks;
    for (size_t i = 2; i + 2 < frames; ++i) {
        const float local_max = *std::max_element(db.begin() + (i - 2), db.begin() + (i + 3));
        if (db[i] == local_max && db[i] > median + 6.0f)
            peaks.push_back(i);
    }
    std::stable_sort(peaks.begin(), peaks.end(), [&](size_t a, size_t b) { return db[a] > db[b]; });
    std::seed_seq seed_words{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
    std::mt19937 rng(seed_words);
    std::vector<Gesture> result;
    for (size_t k = 0; k < peaks.size(); ++k) {
        const double t = static_cast<double>(peaks[k]) / 25.0;
        const bool separated = std::all_of(result.begin(), result.end(), [&](const Gesture & gesture) {
            return std::abs(t - gesture.time_sec - .15) >= 1.2;
        });
        if (separated && k % 2 == 0) {
            const double duration = std::uniform_real_distribution<double>(.45, .6)(rng);
            const double amplitude = std::uniform_real_distribution<double>(2.5, 4.5)(rng);
            result.push_back({std::max(0.0, t - .15), "nod", duration, amplitude});
        }
    }
    size_t run = 0;
    double last = -10.0;
    constexpr std::array<const char *, 4> phrase_types{"tilt", "look_left", "look_right", "nod"};
    for (size_t i = 0; i < frames; ++i) {
        run = speech[i] ? 0 : run + 1;
        if (run == 8 && i > 25) {
            const size_t first = i > 20 ? i - 20 : 0;
            const size_t end = i - 7;
            size_t spoken = 0;
            for (size_t j = first; j < end; ++j)
                spoken += speech[j] ? 1 : 0;
            const double t = static_cast<double>(i) / 25.0;
            if (static_cast<double>(spoken) / static_cast<double>(end - first) > .6 && t - last > 2.5) {
                last = t;
                const auto type = phrase_types[std::uniform_int_distribution<size_t>(0, phrase_types.size() - 1)(rng)];
                const double duration = std::uniform_real_distribution<double>(.8, 1.1)(rng);
                const double amplitude = std::uniform_real_distribution<double>(2.0, 4.0)(rng);
                result.push_back({std::max(0.0, last - .5), type, duration, amplitude});
            }
        }
    }
    std::stable_sort(result.begin(), result.end(), [](const Gesture & a, const Gesture & b) {
        return a.time_sec < b.time_sec;
    });
    return result;
}

}  // namespace engine::community_models::talkinghead
