#include "engine/models/irodori_tts_v5/duration.h"

#include "test_assert.h"

#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// Reference values: tests/irodori_tts_v5/generate_duration_reference.py.

namespace {

using namespace engine::models::irodori_tts_v5;
using engine::test::require;

const std::vector<std::string> kSpecialTokens = {"<slow>", "</slow>", "<soft>", "</soft>", "<x>"};
constexpr int64_t kBaseVocab = 12;
const std::vector<int8_t> kBracketCodes = {0, 0, 0, 5, 2, 5, 2, 2, 9, 5, 0, 7, 0, 0, 0, 0, 0};
const std::vector<std::pair<int32_t, int32_t>> kScopePairs = {{12, 13}, {14, 15}};

struct LayoutCase {
    std::vector<int32_t> ids;
    std::vector<uint8_t> silent;
    std::vector<int64_t> unit;
    std::vector<int64_t> scope_source;
};

const std::vector<LayoutCase> kLayoutCases = {
    {{0, 1, 2, 1}, {0, 0, 0, 0}, {-1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1}},
    {{0, 3, 1, 4, 2}, {0, 1, 1, 1, 0}, {-1, 0, 0, 0, -1}, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1}},
    {{0, 5, 1, 6, 2}, {0, 1, 1, 1, 0}, {-1, 0, 0, 0, -1}, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1}},
    {{0, 8, 1, 7, 1}, {0, 1, 0, 0, 0}, {-1, 0, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1}},
    {{0, 3, 1, 2}, {0, 0, 0, 0}, {-1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1}},
    {{0, 9, 1, 4, 3, 10, 4},
     {0, 1, 1, 1, 1, 1, 1},
     {-1, 0, 0, 0, 1, 1, 1},
     {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}},
    {{0, 3, 11, 1, 4}, {0, 1, 1, 1, 1}, {-1, 0, 1, 1, 1}, {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1}},
    {{0, 12, 1, 2, 13, 1},
     {0, 1, 0, 0, 1, 0},
     {-1, -1, -1, -1, -1, -1},
     {-1, -1, -1, -1, 1, -1, 1, -1, -1, -1, -1, -1}},
    {{0, 12, 1, 12, 2, 13, 1, 13, 2},
     {0, 1, 0, 1, 0, 1, 0, 1, 0},
     {-1, -1, -1, -1, -1, -1, -1, -1, -1},
     {-1, -1, -1, -1, 1, -1, -1, -1, 3, -1, -1, -1, 1, -1, -1, -1, -1, -1}},
    {{0, 13, 1, 12, 2, 14, 1, 13, 2, 15, 1},
     {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0},
     {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
     {-1, -1, -1, -1, -1, -1, -1, -1, 3, -1, 3, -1, 3, 5, -1, 5, -1, 5, -1, -1, -1, -1}},
    {{0, 14, 3, 1, 4, 15, 16, 1},
     {0, 1, 1, 1, 1, 1, 0, 0},
     {-1, -1, 0, 0, 0, -1, -1, -1},
     {-1, -1, -1, -1, -1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, -1}},
};

struct HeadCase {
    size_t row;
    std::vector<float> h;
    float log_frames;
};

// Token logit h, scope rate logit 0.5 * h - 0.2, bracket unit logit
// 0.3 * mean(h over the unit) - 1.
const std::vector<HeadCase> kHeadCases = {
    {0, {0.5F, 1.0F, -2.0F, 3.0F}, 1.866071105003357F},
    {5, {0.1F, 2.0F, -1.0F, 0.7F, 1.5F, -0.3F, 0.9F}, 0.90846186876297F},
    {8, {0.0F, 4.0F, 1.0F, 5.0F, 0.5F, -3.0F, 2.0F, 6.0F, 1.0F}, 3.512558937072754F},
    {9, {0.2F, 1.0F, 0.4F, 2.0F, -0.5F, 9.0F, 1.2F, -1.0F, 0.8F, 3.0F, 0.6F}, 4.055546760559082F},
    {10, {1.0F, 2.0F, 0.3F, -0.7F, 1.1F, 0.4F, 0.9F, 2.2F}, 1.8232699632644653F},
};

struct PredictedCase {
    double frames, scale, min_seconds, max_seconds;
    int64_t expected_frames, expected_samples;
};

const PredictedCase kPredictedCases[] = {
    {20.5, 1.0, 0.5, 60.0, 20, 38400},
    {21.5, 1.0, 0.5, 60.0, 22, 42240},
    {40.0, 1.3, 0.5, 60.0, 52, 99840},
    {3.0, 1.0, 0.5, 60.0, 13, 24960},
    {2000.0, 1.0, 0.5, 60.0, 1500, 2880000},
    {100.0, 1.0, 0.5, 2.01, 50, 96000},
    {5.0, 1.0, 0.5, 0.51, 13, 24480},
    {31.25, 0.8, 0.5, 58.8, 25, 48000},
};

struct ManualCase {
    double seconds, min_seconds, max_seconds;
    int64_t expected_frames, expected_samples;
};

const ManualCase kManualCases[] = {
    {2.5, 0.5, 60.0, 63, 120000},
    {0.1, 0.5, 60.0, 13, 24000},
    {75.0, 0.5, 60.0, 1500, 2880000},
    {1.234567, 0.5, 60.0, 31, 59259},
};

constexpr int64_t kSampleRate = 48000;
constexpr int64_t kHopLength = 1920;

void test_scope_pairs() {
    require(irodori_v5_scope_pairs(kSpecialTokens, kBaseVocab) == kScopePairs, "scope pairs of the special tokens");
}

void test_layout() {
    for (const auto &item : kLayoutCases) {
        const auto layout = build_irodori_v5_duration_layout(item.ids, kBracketCodes, kScopePairs);
        require(layout.pairs == 2, "two scope pairs");
        require(layout.silent == item.silent, "silent tokens");
        require(layout.unit == item.unit, "bracket units");
        require(layout.scope_source == item.scope_source, "scope sources");
    }
}

void test_head() {
    for (const auto &item : kHeadCases) {
        const auto layout = build_irodori_v5_duration_layout(kLayoutCases[item.row].ids, kBracketCodes, kScopePairs);
        std::vector<float> alpha;
        for (const float value : item.h) {
            alpha.push_back(0.5F * value - 0.2F);
        }
        std::vector<float> sums;
        std::vector<float> counts;
        for (size_t i = 0; i < item.h.size(); ++i) {
            const int64_t unit = layout.unit[i];
            if (unit < 0) {
                continue;
            }
            if (sums.size() <= static_cast<size_t>(unit)) {
                sums.resize(static_cast<size_t>(unit) + 1, 0.0F);
                counts.resize(static_cast<size_t>(unit) + 1, 0.0F);
            }
            sums[static_cast<size_t>(unit)] += item.h[i];
            counts[static_cast<size_t>(unit)] += 1.0F;
        }
        std::vector<float> unit_logits;
        for (size_t u = 0; u < sums.size(); ++u) {
            unit_logits.push_back(0.3F * (sums[u] / counts[u]) - 1.0F);
        }
        const float log_frames = irodori_v5_duration_log_frames(layout, item.h, alpha, unit_logits);
        require(std::fabs(log_frames - item.log_frames) <= 1e-5F * std::max(1.0F, std::fabs(item.log_frames)),
                "log1p frames of row " + std::to_string(item.row) + ": " + std::to_string(log_frames));
    }
}

void test_length() {
    for (const auto &item : kPredictedCases) {
        IrodoriV5LengthBounds bounds;
        bounds.duration_scale = item.scale;
        bounds.min_seconds = item.min_seconds;
        bounds.max_seconds = item.max_seconds;
        const auto length = resolve_irodori_v5_length(bounds, item.frames, kSampleRate, kHopLength);
        require(length.frames == item.expected_frames && length.samples == item.expected_samples,
                "predicted length of " + std::to_string(item.frames) + " frames");
    }
    for (const auto &item : kManualCases) {
        IrodoriV5LengthBounds bounds;
        bounds.manual_seconds = item.seconds;
        bounds.min_seconds = item.min_seconds;
        bounds.max_seconds = item.max_seconds;
        const auto length = resolve_irodori_v5_length(bounds, 0.0, kSampleRate, kHopLength);
        require(length.frames == item.expected_frames && length.samples == item.expected_samples,
                "manual length of " + std::to_string(item.seconds) + " s");
    }
}

}  // namespace

int main() {
    try {
        test_scope_pairs();
        test_layout();
        test_head();
        test_length();
        std::cout << "irodori_tts_v5_duration_test passed\n";
        return 0;
    } catch (const std::exception &ex) {
        std::cerr << "irodori_tts_v5_duration_test failed: " << ex.what() << "\n";
        return 1;
    }
}
