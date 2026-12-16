#include "engine/framework/audio/time_stretch.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace engine::audio {
namespace {

constexpr double kPi = 3.14159265358979323846;

void validate_options(const WsolaTimeStretchOptions & options) {
    if (!std::isfinite(options.frame_seconds) || options.frame_seconds <= 0.0) {
        throw std::runtime_error("WSOLA time stretch frame_seconds must be positive and finite");
    }
    if (!std::isfinite(options.search_seconds) || options.search_seconds < 0.0) {
        throw std::runtime_error("WSOLA time stretch search_seconds must be non-negative and finite");
    }
    if (!std::isfinite(options.max_analysis_hop_fraction) ||
        options.max_analysis_hop_fraction <= 0.0 || options.max_analysis_hop_fraction > 1.0) {
        throw std::runtime_error("WSOLA time stretch max_analysis_hop_fraction must be in (0, 1]");
    }
    if (!std::isfinite(options.max_compression_ratio) || options.max_compression_ratio < 1.0) {
        throw std::runtime_error("WSOLA time stretch max_compression_ratio must be at least 1");
    }
}

double normalized_correlation(const std::vector<float> & input,
                              int64_t candidate, int64_t reference,
                              int64_t length, int64_t step) {
    double dot = 0.0;
    double energy = 0.0;
    for (int64_t i = 0; i < length; i += step) {
        const double value = static_cast<double>(input[static_cast<size_t>(candidate + i)]);
        dot += value * static_cast<double>(input[static_cast<size_t>(reference + i)]);
        energy += value * value;
    }
    if (energy <= 1e-12) {
        return -std::numeric_limits<double>::infinity();
    }
    return dot / std::sqrt(energy);
}

}  // namespace

std::vector<float> time_stretch_wsola_mono(
    const std::vector<float> & input, int sample_rate, int64_t target_samples,
    const WsolaTimeStretchOptions & options) {
    const int64_t n = static_cast<int64_t>(input.size());
    if (n <= 0 || target_samples <= 0) {
        return {};
    }
    if (sample_rate <= 0) {
        throw std::runtime_error("WSOLA time stretch requires a positive sample rate");
    }
    validate_options(options);
    if (target_samples == n) {
        return input;
    }
    if (target_samples > n) {
        std::vector<float> padded(input);
        padded.resize(static_cast<size_t>(target_samples), 0.0F);
        return padded;
    }
    if (static_cast<double>(n) >
        static_cast<double>(target_samples) * options.max_compression_ratio) {
        const double ratio = static_cast<double>(n) / static_cast<double>(target_samples);
        std::ostringstream message;
        message << "WSOLA time compression requires " << ratio
                << "x, exceeding the supported " << options.max_compression_ratio
                << "x maximum";
        throw std::runtime_error(message.str());
    }

    int64_t frame = static_cast<int64_t>(
        std::llround(options.frame_seconds * static_cast<double>(sample_rate)));
    frame = std::min<int64_t>(frame, target_samples / 2);
    frame = std::min<int64_t>(frame, n / 2);
    if (frame < 8) {
        throw std::runtime_error("WSOLA time compression input and target are too short for a frame");
    }
    const int64_t span_out = target_samples - frame;
    const int64_t span_in = n - frame;
    if (span_out <= 0 || span_in <= 0) {
        throw std::runtime_error(
            "WSOLA time compression could not schedule frames for the requested target length");
    }
    // Each frame overlaps its predecessor by at least half a frame. When heavy
    // compression would make the analysis hop skip input samples, add more
    // overlapping frames so the whole input is covered.
    int64_t hops = std::max<int64_t>(
        1, static_cast<int64_t>(std::llround(
               static_cast<double>(span_out) / (static_cast<double>(frame) * 0.5))));
    const int64_t max_in_hop = std::max<int64_t>(
        1, static_cast<int64_t>(std::llround(
               static_cast<double>(frame) * options.max_analysis_hop_fraction)));
    hops = std::max<int64_t>(hops, (span_in + max_in_hop - 1) / max_in_hop);
    hops = std::max<int64_t>(hops, (span_out + frame - 2) / (frame - 1));
    if (hops > span_out || hops > 100000) {
        throw std::runtime_error(
            "WSOLA time compression could not schedule frames for the requested target length");
    }
    const int64_t search_radius = std::max<int64_t>(
        0, static_cast<int64_t>(
               std::llround(options.search_seconds * static_cast<double>(sample_rate))));

    std::vector<double> window(static_cast<size_t>(frame));
    for (int64_t i = 0; i < frame; ++i) {
        window[static_cast<size_t>(i)] =
            0.5 - 0.5 * std::cos(2.0 * kPi * (static_cast<double>(i) + 0.5) /
                                static_cast<double>(frame));
    }
    std::vector<double> accum(static_cast<size_t>(target_samples), 0.0);
    std::vector<double> weight_sum(static_cast<size_t>(target_samples), 0.0);
    int64_t previous_in = 0;
    int64_t previous_out = 0;
    for (int64_t hop = 0; hop <= hops; ++hop) {
        const int64_t out_pos =
            hop == 0 ? 0
                     : (hop == hops
                            ? span_out
                            : static_cast<int64_t>(std::llround(
                                  static_cast<double>(span_out) * static_cast<double>(hop) /
                                  static_cast<double>(hops))));
        int64_t in_pos = 0;
        if (hop > 0) {
            const int64_t nominal = static_cast<int64_t>(
                std::llround(static_cast<double>(span_in) * static_cast<double>(hop) /
                             static_cast<double>(hops)));
            in_pos = std::clamp<int64_t>(nominal, 0, span_in);
            const int64_t shift = out_pos - previous_out;
            const int64_t overlap = frame - shift;
            const int64_t template_start = previous_in + shift;
            if (overlap > 2 && template_start >= 0 && template_start + overlap <= n) {
                const int64_t begin = std::max<int64_t>(0, nominal - search_radius);
                const int64_t end = std::min<int64_t>(span_in, nominal + search_radius);
                const int64_t step = std::max<int64_t>(1, overlap / 160);
                double best_score = -std::numeric_limits<double>::infinity();
                int64_t best_position = in_pos;
                for (int64_t candidate = begin; candidate <= end; ++candidate) {
                    const double score = normalized_correlation(
                        input, candidate, template_start, overlap, step);
                    if (score > best_score) {
                        best_score = score;
                        best_position = candidate;
                    }
                }
                in_pos = std::clamp<int64_t>(best_position, 0, span_in);
            }
        }
        for (int64_t i = 0; i < frame; ++i) {
            const size_t index = static_cast<size_t>(out_pos + i);
            const double weight = window[static_cast<size_t>(i)];
            accum[index] +=
                weight * static_cast<double>(input[static_cast<size_t>(in_pos + i)]);
            weight_sum[index] += weight;
        }
        previous_in = in_pos;
        previous_out = out_pos;
    }
    std::vector<float> out(static_cast<size_t>(target_samples), 0.0F);
    for (int64_t i = 0; i < target_samples; ++i) {
        const double weight = weight_sum[static_cast<size_t>(i)];
        if (weight > 1e-9) {
            out[static_cast<size_t>(i)] =
                static_cast<float>(accum[static_cast<size_t>(i)] / weight);
        }
    }
    return out;
}

}  // namespace engine::audio
