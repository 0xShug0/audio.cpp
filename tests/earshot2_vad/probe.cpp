// Dump Earshot VAD per-frame scores and segments as JSON for parity checks.
//
// Usage: earshot2_vad_probe <model dir|file> <wav> [--threads N] [--bench N] [--isa auto|baseline|avx2|avx512]
//                          [--log-file path]
//
// The wav is converted to 16 kHz mono. "scores_q15" are the frame scores as
// upstream's Q15 integers (score * 32768, exact). "stream_mismatches" counts the
// frames where the frame-by-frame detector differs from the batched scores; it
// must be 0. `--bench N` times N batched and N frame-by-frame passes and reports
// the best of each. The segments use the default options.

#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/community_models/earshot_vad/earshot2.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace ev = engine::community_models::earshot_vad::v2;

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::cerr << "usage: earshot2_vad_probe <model> <wav> [--threads N] [--bench N] [--isa auto|baseline|avx2|avx512]\n";
        return 2;
    }
    int threads = 1;
    int bench = 0;
    std::string isa_name = "auto";
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (arg == "--bench" && i + 1 < argc) {
            bench = std::atoi(argv[++i]);
        } else if (arg == "--isa" && i + 1 < argc) {
            isa_name = argv[++i];
        } else if (arg == "--log-file" && i + 1 < argc) {
            engine::debug::configure_logging({true, std::string(argv[++i])});
        } else {
            std::cerr << "unknown argument: " << arg << "\n";
            return 2;
        }
    }
    try {
        const auto weights = ev::load_earshot_weights_cached(ev::resolve_earshot_assets(argv[1]).checkpoint_path);
        const auto audio = engine::audio::read_wav_f32_as_mono_linear_resampled(argv[2], ev::kSampleRate);
        const auto n = static_cast<int64_t>(audio.size());
        const auto isa = ev::earshot_isa_from_options(
            {{"earshot2_vad.exec_plan", "{\"detector\":{\"params\":{\"isa\":\"" + isa_name + "\"}}}"}});

        const auto scores = ev::score_earshot_frames(weights, audio.data(), n, threads, isa);

        // Streaming path, frame by frame, must reproduce the batched scores.
        ev::EarshotDetector detector(weights, isa);
        long long stream_mismatches = 0;
        for (size_t f = 0; f < scores.size(); ++f) {
            stream_mismatches += detector.predict(audio.data() + static_cast<int64_t>(f) * ev::kFrameSize) != scores[f];
        }

        const auto segments = ev::segment_earshot_scores(scores, ev::EarshotSegmenterConfig{});

        double offline_ms = 0.0;
        double streaming_ms = 0.0;
        for (int r = 0; r < bench; ++r) {
            auto start = std::chrono::steady_clock::now();
            const auto again = ev::score_earshot_frames(weights, audio.data(), n, threads, isa);
            const double batched = engine::debug::elapsed_ms(start);
            if (again.size() != scores.size()) return 3;
            start = std::chrono::steady_clock::now();
            detector.reset();
            float sink = 0.0f;
            for (size_t f = 0; f < scores.size(); ++f) {
                sink += detector.predict(audio.data() + static_cast<int64_t>(f) * ev::kFrameSize);
            }
            const double streamed = engine::debug::elapsed_ms(start);
            if (sink < 0.0f) return 3;
            offline_ms = r == 0 ? batched : std::min(offline_ms, batched);
            streaming_ms = r == 0 ? streamed : std::min(streaming_ms, streamed);
        }

        std::printf("{\"sample_rate\":16000,\"frame_size\":%lld,\"num_samples\":%lld,\"scores_q15\":[",
                    static_cast<long long>(ev::kFrameSize), static_cast<long long>(n));
        for (size_t i = 0; i < scores.size(); ++i) {
            std::printf(i ? ",%ld" : "%ld", std::lround(scores[i] * 32768.0f));
        }
        std::printf("],\"segments\":[");
        for (size_t i = 0; i < segments.size(); ++i) {
            std::printf(i ? ",[%lld,%lld]" : "[%lld,%lld]",
                        static_cast<long long>(segments[i].start_frame * ev::kFrameSize),
                        static_cast<long long>(segments[i].end_frame * ev::kFrameSize));
        }
        std::printf("],\"stream_mismatches\":%lld,\"offline_ms\":%.6f,\"streaming_ms\":%.6f,\"kernel\":\"%s\"}\n",
                    stream_mismatches, offline_ms, streaming_ms, ev::earshot_kernel_name(isa));
    } catch (const std::exception & error) {
        std::cerr << "earshot2_vad_probe: " << error.what() << "\n";
        return 1;
    }
    return 0;
}