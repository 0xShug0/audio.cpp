#include "engine/community_models/vieneu_v3_turbo/loader.h"
#include "engine/community_models/vieneu_v3_turbo/orchestration.h"
#include "engine/community_models/vieneu_v3_turbo/types.h"
#include "test_assert.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace vieneu = engine::models::vieneu_v3_turbo;
namespace rt = engine::runtime;

namespace {

constexpr int64_t kSampleRate = 48000;
constexpr int64_t kFrameSamples = 3840;  // 80 ms at 48 kHz (8 * 10 ms windows)

std::vector<float> make_signal(int64_t total_samples, int64_t speech_start, int64_t speech_end) {
    std::vector<float> out(static_cast<size_t>(total_samples), 0.0F);
    for (int64_t i = std::max<int64_t>(0, speech_start); i < std::min(total_samples, speech_end); ++i) {
        out[static_cast<size_t>(i)] = 0.25F;
    }
    return out;
}

int64_t run_streaming_tracker(
    const std::vector<float> & previous_tail,
    const std::vector<float> & next_chunk,
    double pause_seconds,
    std::vector<int64_t> * per_frame_pads = nullptr) {
    vieneu::StreamingPauseTracker tracker(previous_tail, kSampleRate, pause_seconds);
    int64_t total_pad = 0;
    for (size_t offset = 0; offset < next_chunk.size(); offset += static_cast<size_t>(kFrameSamples)) {
        const size_t end = std::min(next_chunk.size(), offset + static_cast<size_t>(kFrameSamples));
        std::vector<float> frame(
            next_chunk.begin() + static_cast<std::ptrdiff_t>(offset),
            next_chunk.begin() + static_cast<std::ptrdiff_t>(end));
        const int64_t pad = tracker.pad_before_frame(frame);
        total_pad += pad;
        if (per_frame_pads != nullptr) {
            per_frame_pads->push_back(pad);
        }
    }
    total_pad += tracker.flush_shortfall();
    return total_pad;
}

void test_pause_tracker_parity() {
    // 1. Speech starts immediately in frame 0 (no leading silence in chunk 2).
    {
        const auto prev = make_signal(kFrameSamples * 3, 0, kFrameSamples * 2 + 1920);  // 40 ms tail silence
        const auto next = make_signal(kFrameSamples * 3, 0, kFrameSamples * 2);
        const int64_t offline_pad = vieneu::pause_pad_samples(prev, next, kSampleRate, 0.50);
        std::vector<int64_t> frame_pads;
        const int64_t stream_pad = run_streaming_tracker(prev, next, 0.50, &frame_pads);
        engine::test::require_eq(stream_pad, offline_pad, "case1 immediate speech total pad");
        engine::test::require_eq(frame_pads.size(), size_t{3}, "case1 frame count");
        engine::test::require(frame_pads[0] > 0, "case1 pad emitted before frame 0");
        engine::test::require_eq(frame_pads[1], int64_t{0}, "case1 frame 1 no pad");
        engine::test::require_eq(frame_pads[2], int64_t{0}, "case1 frame 2 no pad");
    }

    // 2. Speech starts mid-frame after 2 all-silent frames (160 ms + 20 ms = 180 ms lead).
    {
        const auto prev = make_signal(kFrameSamples * 3, 0, kFrameSamples * 2 + 1920);  // 40 ms tail silence
        const auto next = make_signal(kFrameSamples * 4, kFrameSamples * 2 + 960, kFrameSamples * 4);
        const int64_t offline_pad = vieneu::pause_pad_samples(prev, next, kSampleRate, 0.50);
        std::vector<int64_t> frame_pads;
        const int64_t stream_pad = run_streaming_tracker(prev, next, 0.50, &frame_pads);
        engine::test::require_eq(stream_pad, offline_pad, "case2 delayed speech total pad");
        engine::test::require_eq(frame_pads[0], int64_t{0}, "case2 silent frame 0 emits immediately");
        engine::test::require_eq(frame_pads[1], int64_t{0}, "case2 silent frame 1 emits immediately");
        engine::test::require(frame_pads[2] > 0, "case2 pad emitted before first non-silent frame 2");
        engine::test::require_eq(frame_pads[3], int64_t{0}, "case2 frame 3 no pad");
    }

    // 3. Previous tail silence already meets wanted pause (0 pad, settled immediately).
    {
        const auto prev = make_signal(kFrameSamples * 8, 0, kFrameSamples * 3);  // 5 * 80ms = 400ms tail >= 300ms
        const auto next = make_signal(kFrameSamples * 2, 0, kFrameSamples * 2);
        const int64_t offline_pad = vieneu::pause_pad_samples(prev, next, kSampleRate, 0.30);
        vieneu::StreamingPauseTracker tracker(prev, kSampleRate, 0.30);
        engine::test::require(tracker.settled(), "case3 settled immediately when tail >= wanted");
        const int64_t stream_pad = run_streaming_tracker(prev, next, 0.30);
        engine::test::require_eq(offline_pad, int64_t{0}, "case3 offline pad is zero");
        engine::test::require_eq(stream_pad, int64_t{0}, "case3 streaming pad is zero");
    }

    // 4. All-silent previous tail + partial leading silence.
    {
        const auto prev = make_signal(kFrameSamples * 2, 0, 0);  // 160 ms all-silent
        const auto next = make_signal(kFrameSamples * 3, kFrameSamples + 1440, kFrameSamples * 3);
        const int64_t offline_pad = vieneu::pause_pad_samples(prev, next, kSampleRate, 0.70);
        const int64_t stream_pad = run_streaming_tracker(prev, next, 0.70);
        engine::test::require_eq(stream_pad, offline_pad, "case4 all-silent prev tail");
    }

    // 5. Multiple all-silent leading frames exceeding wanted pause (settled without padding).
    {
        const auto prev = make_signal(kFrameSamples * 2, 0, kFrameSamples * 2);  // 0 ms tail
        const auto next = make_signal(kFrameSamples * 6, kFrameSamples * 5, kFrameSamples * 6);  // 400 ms lead > 300 ms
        const int64_t offline_pad = vieneu::pause_pad_samples(prev, next, kSampleRate, 0.30);
        std::vector<int64_t> frame_pads;
        const int64_t stream_pad = run_streaming_tracker(prev, next, 0.30, &frame_pads);
        engine::test::require_eq(offline_pad, int64_t{0}, "case5 offline pad is zero");
        engine::test::require_eq(stream_pad, int64_t{0}, "case5 streaming pad is zero");
    }

    // 6. Entirely silent next chunk shorter than requested seam pause (500 ms pause, 160 ms silent chunk -> 340 ms shortfall).
    {
        const auto prev = make_signal(kFrameSamples * 2, 0, kFrameSamples * 2);  // 0 ms tail
        const auto next = make_signal(kFrameSamples * 2, 0, 0);                  // 160 ms all-silent chunk
        const int64_t offline_pad = vieneu::pause_pad_samples(prev, next, kSampleRate, 0.50);
        std::vector<int64_t> frame_pads;
        const int64_t stream_pad = run_streaming_tracker(prev, next, 0.50, &frame_pads);
        engine::test::require_eq(offline_pad, static_cast<int64_t>(0.34 * kSampleRate), "case6 offline pad is 340 ms");
        engine::test::require_eq(stream_pad, offline_pad, "case6 streaming flushes 340 ms shortfall at chunk end");
        engine::test::require_eq(frame_pads[0], int64_t{0}, "case6 silent frame 0 emits 0 pad");
        engine::test::require_eq(frame_pads[1], int64_t{0}, "case6 silent frame 1 emits 0 pad");
    }
}

void test_loader_capabilities() {
    const auto loader = vieneu::make_vieneu_v3_turbo_loader();
    engine::test::require(loader != nullptr, "loader is non-null");
    const auto caps = loader->advertised_capabilities();
    bool found_tts_offline = false;
    bool found_tts_streaming = false;
    for (const auto & task : caps.supported_tasks) {
        if (task.task == rt::VoiceTaskKind::Tts) {
            for (const auto mode : task.modes) {
                if (mode == rt::RunMode::Offline) {
                    found_tts_offline = true;
                } else if (mode == rt::RunMode::Streaming) {
                    found_tts_streaming = true;
                }
            }
        }
    }
    engine::test::require(found_tts_offline, "advertised_capabilities includes Tts Offline");
    engine::test::require(found_tts_streaming, "advertised_capabilities includes Tts Streaming");
}

void test_code_predictor_backend_option() {
    engine::test::require(
        vieneu::parse_code_predictor_backend("auto") == vieneu::VieNeuCodePredictorBackend::Auto,
        "parse_code_predictor_backend accepts auto");
    engine::test::require(
        vieneu::parse_code_predictor_backend("AUTO") == vieneu::VieNeuCodePredictorBackend::Auto,
        "parse_code_predictor_backend is case-insensitive for auto");
    engine::test::require(
        vieneu::parse_code_predictor_backend("cpu") == vieneu::VieNeuCodePredictorBackend::Cpu,
        "parse_code_predictor_backend accepts cpu");
    engine::test::require(
        vieneu::parse_code_predictor_backend("CPU") == vieneu::VieNeuCodePredictorBackend::Cpu,
        "parse_code_predictor_backend is case-insensitive for cpu");

    bool threw = false;
    try {
        (void) vieneu::parse_code_predictor_backend("vulkan");
    } catch (const std::runtime_error &) {
        threw = true;
    }
    engine::test::require(threw, "parse_code_predictor_backend rejects invalid values");
}

}  // namespace

int main() {
    try {
        test_pause_tracker_parity();
        test_loader_capabilities();
        test_code_predictor_backend_option();
        std::cout << "vieneu_v3_turbo_streaming_test: all assertions passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
