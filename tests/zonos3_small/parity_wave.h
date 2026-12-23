#pragma once

// zonos3_small_parity wave <wave-encoder.gguf> <goldens dir> [--threads N] [--device NAME]
//
// Encodes wave_tts.npy and wave_asr.npy (mono 44.1 kHz) against latents_tts.npy / latents_asr.npy, a clip on the
// graph of the previous one against a fresh encoder, then 300 s of noise, the longest window a transcription encodes.

#include "parity_refcomp.h"

#include "engine/community_models/zonos3/shared/npy.h"
#include "engine/community_models/zonos3_small/assets.h"
#include "engine/community_models/zonos3_small/wave_encoder.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace zonos3_small_test {

inline int run_wave_parity(int argc, char ** argv) {
    namespace zonos3 = engine::models::zonos3;
    namespace small = engine::models::zonos3::small;
    namespace fs = std::filesystem;
    using namespace refcomp_detail;
    if (argc < 2) throw std::runtime_error("wave: expected <wave-encoder.gguf> <goldens dir> [--threads N] [--device NAME]");
    const fs::path gguf = argv[0];
    const fs::path goldens = argv[1];
    int threads = 8;
    engine::core::BackendConfig backend;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) {
            threads = std::stoi(argv[++i]);
        } else if (arg == "--device" && i + 1 < argc) {
            const auto resolved = engine::core::resolve_backend_device(argv[++i]);
            backend.type = resolved.type;
            backend.device = resolved.device;
        } else {
            throw std::runtime_error("wave: unknown option " + arg);
        }
    }

    const auto hp = small::load_wave_encoder_hparams(gguf);
    backend.threads = threads;
    engine::core::ExecutionContext execution(backend);
    auto start = std::chrono::steady_clock::now();
    small::WaveEncoder encoder(engine::assets::open_tensor_source(gguf), hp, execution);
    std::printf("wave: loaded in %.2f s (%d threads)\n", seconds_since(start), threads);

    // Float32 weights against the float32 reference. On the CPU every op runs in F32 and the latents stay within
    // relative L2 2e-6 (step 307900); dropping the oldest key of every attention window already moves them by 1e-3.
    // CUDA reads F16 attention keys and values and multiplies in TF32 (2.5e-3, minimum cosine 0.99996); the
    // reference's own BF16 GPU path lands at 2.4e-2 / 0.99. No lookahead (1.2e-1) or NEOX rotary pairs (6.3e-1)
    // fail either bound.
    const bool cpu = backend.type == engine::core::BackendType::Cpu;
    const double kMinCosine = cpu ? 0.9999999 : 0.9999;
    const double kMaxRelativeL2 = cpu ? 1e-4 : 1e-2;
    const auto width = static_cast<size_t>(hp.latent_dim);
    bool pass = true;
    for (const char * name : {"tts", "asr"}) {
        const auto wave = zonos3::read_f32_npy(goldens / (std::string("wave_") + name + ".npy"));
        const auto golden = zonos3::read_f32_npy(goldens / (std::string("latents_") + name + ".npy"));
        const int64_t frames = (static_cast<int64_t>(wave.data.size()) + hp.frame_samples - 1) / hp.frame_samples;
        if (wave.shape.size() != 1 || golden.shape.size() != 2 || golden.shape[0] != frames || golden.shape[1] != hp.latent_dim) {
            throw std::runtime_error(std::string("wave_") + name + ".npy / latents_" + name + ".npy have unexpected shapes");
        }
        start = std::chrono::steady_clock::now();
        const auto ours = encoder.encode(wave.data);
        const double elapsed = seconds_since(start);
        if (ours.size() != golden.data.size()) throw std::runtime_error("wave: latent frame count differs from the golden");
        const auto m = compare_rows(ours, golden.data, width);
        const bool ok = m.min_cosine >= kMinCosine && m.relative_l2 <= kMaxRelativeL2;
        pass = pass && ok;
        std::printf("wave %s: %.2f s -> %lld frames in %.2f s; frame cosine min %.8f mean %.8f, max |diff| %.4g, "
                    "rel L2 %.3e %s\n", name, static_cast<double>(wave.data.size()) / hp.sample_rate,
                    static_cast<long long>(frames), elapsed, m.min_cosine, m.mean_cosine, m.max_abs, m.relative_l2,
                    ok ? "ok" : "FAIL");
    }

    // A clip with the frame count of the last one runs on its graph, whose inputs have to follow the new clip: the
    // ASR clip reversed must give what a fresh encoder gives. Stale samples or overwritten masks miss by far more.
    {
        const auto asr = zonos3::read_f32_npy(goldens / "wave_asr.npy").data;
        const std::vector<float> reversed(asr.rbegin(), asr.rend());
        const auto reused = encoder.encode(reversed);
        small::WaveEncoder fresh(engine::assets::open_tensor_source(gguf), hp, execution);
        const auto m = compare_rows(reused, fresh.encode(reversed), width);
        const bool ok = m.min_cosine >= 0.9999999 && m.relative_l2 <= 1e-6;
        pass = pass && ok;
        std::printf("wave: reused graph vs fresh encoder: frame cosine min %.8f, rel L2 %.3e %s\n", m.min_cosine,
                    m.relative_l2, ok ? "ok" : "FAIL");
    }

    // 300 s of noise: memory and time at the longest transcription window, every latent finite.
    constexpr int kLongSeconds = 300;
    std::mt19937 rng(1234);
    std::normal_distribution<float> noise(0.0f, 0.05f);
    std::vector<float> wave(static_cast<size_t>(kLongSeconds) * static_cast<size_t>(hp.sample_rate));
    for (auto & x : wave) x = noise(rng);
    start = std::chrono::steady_clock::now();
    const auto latents = encoder.encode(wave);
    const double elapsed = seconds_since(start);
    const bool long_ok = latents.size() == static_cast<size_t>(kLongSeconds * 15) * width &&
                         std::all_of(latents.begin(), latents.end(), [](float v) { return std::isfinite(v); });
    pass = pass && long_ok;
    std::printf("wave: %d s of noise in %.2f s, peak RSS %.0f MiB %s\n", kLongSeconds, elapsed, peak_rss_mib(),
                long_ok ? "ok" : "FAIL");

    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace zonos3_small_test
