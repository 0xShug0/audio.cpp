#include "app/cli/args.h"
#include "engine/community_models/reuse/runtime.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/debug/profiler.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    try {
        const auto model = minitts::cli::find_arg(argc, argv, "--model").value();
        const auto reference = minitts::cli::find_arg(argc, argv, "--reference").value();
        const auto audio = minitts::cli::find_arg(argc, argv, "--audio").value();
        const auto backend = minitts::cli::find_arg(argc, argv, "--backend").value_or("vulkan");
        const auto log = minitts::cli::find_arg(argc, argv, "--log-file").value();
        if (!minitts::cli::has_arg(argc, argv, "--log")) {
            throw std::runtime_error("--log is required");
        }
        minitts::cli::require_known_args(argc, argv);
        engine::debug::configure_logging({true, log});

        const auto wav = engine::audio::read_wav_f32(std::filesystem::path(audio));
        std::vector<float> waveform(wav.samples.size() / wav.channels);
        for (size_t i = 0; i < waveform.size(); ++i) {
            waveform[i] = wav.samples[i * wav.channels];
        }
        engine::core::ExecutionContext execution({minitts::cli::parse_backend(backend), 0, 4});
        const auto restore = [&](const std::string & package) {
            engine::models::reuse::ReuseRuntime runtime(
                engine::models::reuse::load_reuse_assets(package), execution,
                engine::assets::TensorStorageType::Native);
            return runtime.restore(waveform, wav.sample_rate);
        };
        const auto expected = restore(reference);
        const auto actual = restore(model);
        if (actual.size() != expected.size()) {
            throw std::runtime_error("Output length differs from the reference package");
        }
        double aa = 0, bb = 0, ab = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            aa += static_cast<double>(actual[i]) * actual[i];
            bb += static_cast<double>(expected[i]) * expected[i];
            ab += static_cast<double>(actual[i]) * expected[i];
        }
        const double cosine = ab / std::sqrt(aa * bb);
        engine::debug::trace_log_scalar("reuse.weight_storage.waveform_cosine", cosine);
        // Written so that a NaN cosine also fails.
        if (!(cosine > 0.9999)) {
            throw std::runtime_error("Reduced-storage waveform diverged from the reference package");
        }
        engine::debug::log_message("PASS RE-USE reduced weight storage");
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
