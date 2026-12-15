// GigaAM VAD segmentation against modeling_gigaam (speech_timestamps and transcribe_longform's _segment_audio_file):
// the expected spans were produced by the checkpoint's own Python code from the same probabilities.

#include "engine/community_models/gigaam_vad/segments.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace engine::community_models::gigaam_vad;

namespace {

// 104.01 s at 40 ms steps: speech, a merged 0.6 s pause, a dip below neg_threshold shorter than min_silence, a span
// held by the hysteresis, a 2-frame blip, 48 s of speech that has to be cut at its least likely frame, a chain of 2 s
// phrases joined by short pauses (split at the widest pause) and speech that runs to the end.
std::vector<float> make_fixture() {
    std::vector<int> p(2600, 5);
    const auto fill = [&](int a, int b, int v) {
        for (int k = a; k < b; ++k) p[static_cast<size_t>(k)] = v;
    };
    fill(25, 75, 90); fill(75, 90, 10); fill(90, 100, 80); fill(100, 102, 20); fill(102, 110, 40); fill(110, 130, 90);
    fill(200, 202, 90);
    for (int k = 260; k < 1460; ++k) p[static_cast<size_t>(k)] = 55 + (k * 37) % 40;
    for (int k = 1480, gap = 5; k < 2500;) {
        fill(k, k + 50, 85);
        k += 50;
        fill(k, k + gap, 10);
        k += gap;
        gap = 5 + (gap * 7) % 13;
    }
    fill(2550, 2600, 90);
    std::vector<float> probs(p.size());
    for (size_t i = 0; i < p.size(); ++i) probs[i] = static_cast<float>(p[i] / 100.0);
    return probs;
}

int failures = 0;

void check(const std::string & name, const std::vector<Span> & actual, const std::vector<Span> & expected) {
    bool ok = actual.size() == expected.size();
    for (size_t i = 0; ok && i < actual.size(); ++i) {
        ok = std::abs(actual[i].first - expected[i].first) < 1e-9 &&
             std::abs(actual[i].second - expected[i].second) < 1e-9;
    }
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s:", name.c_str());
        for (const auto & [a, b] : actual) std::fprintf(stderr, " (%.6f, %.6f)", a, b);
        std::fprintf(stderr, "\n");
        ++failures;
    }
}

}  // namespace

int main() {
    const auto probs = make_fixture();
    const double total = 104.01;
    check("speech_timestamps", speech_timestamps(probs, 0.04, total, {}),
        std::vector<Span>{
            {1.0, 3.0}, {3.6, 5.2}, {10.4, 58.4}, {59.2, 61.2}, {61.4, 63.4},
            {63.96, 65.96}, {66.44, 68.44}, {68.88, 70.88}, {71.56, 73.56}, {73.84, 75.84},
            {76.44, 78.44}, {78.68, 80.68}, {81.0, 83.0}, {83.36, 85.36}, {86.0, 88.0},
            {88.52, 90.52}, {90.72, 92.72}, {93.28, 95.28}, {95.76, 97.76}, {98.2, 100.2},
            {102.0, 104.01}});
    check("longform_segments 30 s", longform_segments(probs, 0.04, total, {}),
        std::vector<Span>{
            {0.8, 5.4}, {10.200000000000001, 30.4}, {30.4, 58.6}, {59.0, 71.22}, {71.22, 100.4},
            {101.8, 104.01}});
    SegmentOptions limit25;
    limit25.limit = 25.0;
    check("longform_segments 25 s", longform_segments(probs, 0.04, total, limit25),
        std::vector<Span>{
            {0.8, 5.4}, {10.200000000000001, 34.12}, {34.12, 58.6}, {59.0, 71.22}, {71.22, 85.68},
            {85.68, 100.4}, {101.8, 104.01}});
    SegmentOptions strict;
    strict.threshold = 0.85f;
    strict.neg_threshold = 0.6f;
    strict.min_speech = 0.2;
    strict.min_silence = 0.2;
    check("speech_timestamps 0.85/0.6, 200 ms", speech_timestamps(probs, 0.04, total, strict),
        std::vector<Span>{
            {1.0, 3.0}, {4.4, 5.2}, {10.68, 58.4}, {59.2, 61.2}, {61.4, 63.4},
            {63.96, 65.96}, {66.44, 68.44}, {68.88, 70.88}, {71.56, 73.56}, {73.84, 75.84},
            {76.44, 78.44}, {78.68, 80.68}, {81.0, 83.0}, {83.36, 85.36}, {86.0, 88.0},
            {88.52, 90.52}, {90.72, 92.72}, {93.28, 95.28}, {95.76, 97.76}, {98.2, 100.2},
            {102.0, 104.01}});
    check("no speech", speech_timestamps(std::vector<float>(250, 0.1f), 0.04, 10.0, {}), {});
    check("empty", longform_segments({}, 0.04, 0.0, {}), {});
    if (failures == 0) std::printf("gigaam_vad segments test passed\n");
    return failures == 0 ? 0 : 1;
}
