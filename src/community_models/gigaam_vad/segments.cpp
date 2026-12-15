#include "engine/community_models/gigaam_vad/segments.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <tuple>

namespace engine::community_models::gigaam_vad {
namespace {

int64_t ceil_eps(double value) {
    return static_cast<int64_t>(std::ceil(value - 1e-9));
}

// _min_prob_cuts: split [start, end] into ceil((end - start) / limit) parts at the least likely frames, keeping
// `margin` from both ends; equal parts when no frame fits.
std::vector<double> min_prob_cuts(double start, double end, const std::vector<float> & probs, double steps_per_sec,
    double limit, double margin) {
    if (end - start <= limit) {
        return {};
    }
    const auto parts = static_cast<int64_t>(std::ceil((end - start) / limit));
    int64_t best = -1;
    for (int64_t k = ceil_eps((start + margin) * steps_per_sec); k < ceil_eps((end - margin) * steps_per_sec); ++k) {
        const double t = static_cast<double>(k) / steps_per_sec;
        if (static_cast<int64_t>(std::ceil((t - start) / limit)) + static_cast<int64_t>(std::ceil((end - t) / limit)) !=
            parts) {
            continue;
        }
        if (k < static_cast<int64_t>(probs.size()) &&
            (best < 0 || probs[static_cast<size_t>(k)] < probs[static_cast<size_t>(best)])) {
            best = k;
        }
    }
    std::vector<double> cuts;
    if (best < 0) {
        for (int64_t q = 1; q < parts; ++q) {
            cuts.push_back(start + (end - start) * static_cast<double>(q) / static_cast<double>(parts));
        }
        return cuts;
    }
    const double cut = static_cast<double>(best) / steps_per_sec;
    cuts = min_prob_cuts(start, cut, probs, steps_per_sec, limit, margin);
    cuts.push_back(cut);
    const auto right = min_prob_cuts(cut, end, probs, steps_per_sec, limit, margin);
    cuts.insert(cuts.end(), right.begin(), right.end());
    return cuts;
}

}  // namespace

std::vector<Span> speech_timestamps(const std::vector<float> & probs, double step_sec, double duration,
    const SegmentOptions & o) {
    const int64_t min_silence_steps = ceil_eps(o.min_silence / step_sec);
    const double steps_per_sec = 1.0 / step_sec;
    std::vector<Span> speeches;
    bool triggered = false;
    int64_t start = 0, temp_end = -1;
    for (int64_t step = 0; step < static_cast<int64_t>(probs.size()); ++step) {
        const float prob = probs[static_cast<size_t>(step)];
        if (prob >= o.threshold) {
            temp_end = -1;
            if (!triggered) {
                triggered = true;
                start = step;
            }
            continue;
        }
        if (prob < o.neg_threshold && triggered) {
            if (temp_end < 0) temp_end = step;
            if (step - temp_end + 1 < min_silence_steps) continue;
            if (static_cast<double>(temp_end - start) * step_sec > o.min_speech) {
                speeches.emplace_back(static_cast<double>(start) / steps_per_sec,
                    static_cast<double>(temp_end) / steps_per_sec);
            }
            temp_end = -1;
            triggered = false;
        }
    }
    if (triggered && duration - static_cast<double>(start) / steps_per_sec > o.min_speech) {
        speeches.emplace_back(static_cast<double>(start) / steps_per_sec, duration);
    }
    return speeches;
}

std::vector<Span> longform_segments(const std::vector<float> & probs, double step_sec, double total,
    const SegmentOptions & o) {
    const double inner = o.limit - std::max(2 * o.pad, o.merge_gap) - 0.001;
    if (!(inner > 0.0)) {
        throw std::runtime_error("GigaAM VAD segment limit must exceed the merge gap and twice the padding");
    }
    const auto speech = speech_timestamps(probs, step_sec, total, o);
    const double margin = 0.1 * o.limit;
    std::vector<Span> segs;
    for (const auto & [start, end] : speech) {
        std::vector<double> edges{start};
        const auto cuts = min_prob_cuts(start, end, probs, 1.0 / step_sec, inner, margin);
        edges.insert(edges.end(), cuts.begin(), cuts.end());
        edges.push_back(end);
        for (size_t i = 0; i + 1 < edges.size(); ++i) segs.emplace_back(edges[i], edges[i + 1]);
    }
    std::vector<std::pair<size_t, size_t>> groups;
    for (size_t q = 0; q < segs.size(); ++q) {
        if (!groups.empty() && segs[q].first - segs[q - 1].second <= o.merge_gap + 1e-9) {
            groups.back().second = q;
        } else {
            groups.emplace_back(q, q);
        }
    }
    std::vector<Span> boundaries;
    for (const auto & [i, j] : groups) {
        double start = std::max(0.0, segs[i].first - o.pad);
        const double end = std::min(total, segs[j].second + o.pad);
        size_t k = i;
        while (end - start > o.limit + 1e-9) {
            // The widest pause whose middle keeps the segment within the limit (ties: later middle, later pause).
            bool found = false;
            std::tuple<double, double, size_t> best{0.0, 0.0, 0};
            for (size_t m = k; m < j; ++m) {
                const double mid = (segs[m].second + segs[m + 1].first) / 2;
                if (mid - start > o.limit + 1e-9) break;
                const std::tuple<double, double, size_t> candidate{segs[m + 1].first - segs[m].second, mid, m};
                if (!found || candidate > best) best = candidate;
                found = true;
            }
            if (!found) {
                throw std::runtime_error("GigaAM VAD could not split a segment within the limit");
            }
            boundaries.emplace_back(start, std::get<1>(best));
            start = std::get<1>(best);
            k = std::get<2>(best) + 1;
        }
        boundaries.emplace_back(start, end);
    }
    return boundaries;
}

}  // namespace engine::community_models::gigaam_vad
