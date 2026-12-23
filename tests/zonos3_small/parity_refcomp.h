#pragma once

// zonos3_small_parity refcomp <refcomp.gguf> <goldens dir> [--threads N] [--device NAME]
//
// Encodes latents_tts.npy (wave-encoder latents) at x_tts and x_user frames per row against refcomp_latents_x<x>.npy,
// then a synthetic 4500-frame (300 s) segment of random latents, the longest reference a request may carry.

#include "engine/community_models/zonos3/shared/npy.h"
#include "engine/community_models/zonos3_small/assets.h"
#include "engine/community_models/zonos3_small/refcomp.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/core/host_memory.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace zonos3_small_test {

namespace refcomp_detail {

namespace zonos3 = engine::models::zonos3;

struct RowMetrics {
    double min_cosine = 1.0;
    double mean_cosine = 0.0;
    double max_abs = 0.0;
    double relative_l2 = 0.0;
};

inline RowMetrics compare_rows(const std::vector<float> & ours, const std::vector<float> & theirs, size_t width) {
    RowMetrics m;
    const size_t rows = theirs.size() / width;
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        double ab = 0.0, aa = 0.0, bb = 0.0;
        for (size_t i = r * width; i < (r + 1) * width; ++i) {
            const double a = ours[i], b = theirs[i];
            ab += a * b;
            aa += a * a;
            bb += b * b;
            diff2 += (a - b) * (a - b);
            m.max_abs = std::max(m.max_abs, std::abs(a - b));
        }
        ref2 += bb;
        const double cosine = ab / std::sqrt(std::max(aa * bb, 1e-300));
        m.min_cosine = std::min(m.min_cosine, cosine);
        m.mean_cosine += cosine / static_cast<double>(rows);
    }
    m.relative_l2 = std::sqrt(diff2 / std::max(ref2, 1e-300));
    return m;
}

inline double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

inline double peak_rss_mib() { return static_cast<double>(engine::core::process_memory_peak().rss_bytes) / (1024.0 * 1024.0); }

}  // namespace refcomp_detail

inline int run_refcomp_parity(int argc, char ** argv) {
    namespace zonos3 = engine::models::zonos3;
    namespace small = engine::models::zonos3::small;
    namespace fs = std::filesystem;
    using namespace refcomp_detail;
    if (argc < 2) throw std::runtime_error("refcomp: expected <refcomp.gguf> <goldens dir> [--threads N] [--device NAME]");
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
            throw std::runtime_error("refcomp: unknown option " + arg);
        }
    }

    const auto hp = small::load_refcomp_hparams(gguf);
    backend.threads = threads;
    engine::core::ExecutionContext execution(backend);
    auto start = std::chrono::steady_clock::now();
    small::Refcomp refcomp(engine::assets::open_tensor_source(gguf), hp, execution);
    std::printf("refcomp: loaded in %.2f s (%d threads)\n", seconds_since(start), threads);

    // max_frames: the whole golden segment.
    const auto latents = zonos3::read_reference_latents_npy(goldens / "latents_tts.npy", hp.latent_dim, 1 << 20);
    const auto width = static_cast<size_t>(hp.out_dim);
    // The F16 matrices (exact copies of the BF16 checkpoint) round their activations to F16, the dominant error
    // against the F32 reference: rows reach 1 - cosine 3e-8 and relative L2 2e-4. The limits leave 5x headroom for
    // other backends' accumulation orders while the encoder defects tried (at step 235400, on codec-code input)
    // land well outside: no attention temperature (1 - cosine 1.4e-2, relative L2 0.12), NEOX RoPE pairs (6.7e-2,
    // 0.32).
    constexpr double kMinCosine = 0.999999;
    constexpr double kMaxRelativeL2 = 1e-3;
    bool pass = true;
    const int frames = static_cast<int>(latents.size() / static_cast<size_t>(hp.latent_dim));
    for (const int x : {hp.x_tts, hp.x_user}) {
        const std::string name = "refcomp_latents_x" + std::to_string(x) + ".npy";
        const auto golden = zonos3::read_f32_npy(goldens / name);
        const int64_t rows = (frames + x - 1) / x;
        if (golden.shape.size() != 2 || golden.shape[0] != rows || golden.shape[1] != hp.out_dim) {
            throw std::runtime_error(name + " must be [ceil(F/x), out_dim]");
        }
        start = std::chrono::steady_clock::now();
        const auto ours = refcomp.encode(latents, x);
        const double elapsed = seconds_since(start);
        if (ours.size() != golden.data.size()) throw std::runtime_error("refcomp: encoded row count differs from the golden");
        const auto m = compare_rows(ours, golden.data, width);
        const bool ok = m.min_cosine >= kMinCosine && m.relative_l2 <= kMaxRelativeL2;
        pass = pass && ok;
        std::printf("refcomp x=%d: %d frames -> %lld rows in %.2f s; row cosine min %.8f mean %.8f, "
                    "max |diff| %.4g, rel L2 %.3e %s\n", x, frames, static_cast<long long>(rows), elapsed,
                    m.min_cosine, m.mean_cosine, m.max_abs, m.relative_l2, ok ? "ok" : "FAIL");
    }
    std::printf("refcomp: peak RSS %.0f MiB after the golden segments\n", peak_rss_mib());

    // 300 s of random latents: bounded attention memory and finite rows at the longest supported segment.
    constexpr int kLongFrames = 4500;
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal;
    std::vector<float> long_latents(static_cast<size_t>(kLongFrames) * static_cast<size_t>(hp.latent_dim));
    for (auto & v : long_latents) v = normal(rng);
    start = std::chrono::steady_clock::now();
    const auto long_rows = refcomp.encode(long_latents, hp.x_tts);
    const double long_elapsed = seconds_since(start);
    const bool long_ok = long_rows.size() == static_cast<size_t>((kLongFrames + hp.x_tts - 1) / hp.x_tts) * width &&
                         std::all_of(long_rows.begin(), long_rows.end(), [](float v) { return std::isfinite(v); });
    pass = pass && long_ok;
    std::printf("refcomp x=%d: %d synthetic frames in %.2f s, peak RSS %.0f MiB %s\n", hp.x_tts, kLongFrames,
                long_elapsed, peak_rss_mib(), long_ok ? "ok" : "FAIL");

    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

}  // namespace zonos3_small_test
