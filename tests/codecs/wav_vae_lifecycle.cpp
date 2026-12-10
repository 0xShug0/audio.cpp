#include "app/cli/args.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/codecs/wav_vae_runtime.h"
#include "engine/framework/debug/profiler.h"
#include "engine/models/longcat_audiodit2/assets.h"
#include "tests/codecs/lifecycle.h"

#include <ggml-cpu.h>

#include <limits>
#include <memory>

int main(int argc, char ** argv) {
    const auto started = std::chrono::steady_clock::now();
    try {
        using minitts::cli::find_arg;
        if (!minitts::cli::has_arg(argc, argv, "--log"))
            throw std::invalid_argument("--log required");
        engine::debug::configure_logging({true, find_arg(argc, argv, "--log-file").value()});
        // The model adapter supplies checkpoint bindings/configuration only.
        // Every inference call below goes directly to the framework runtime.
        const auto assets = engine::models::longcat_audiodit2::load_assets(find_arg(argc, argv, "--model").value());
        const auto wav = engine::audio::read_wav_f32(std::filesystem::path(find_arg(argc, argv, "--audio").value()));
        if (wav.channels != 1 || wav.sample_rate != assets->sample_rate)
            throw std::invalid_argument("supply mono speech at the checkpoint sample rate");
        const size_t hop = static_cast<size_t>(assets->hop);
        const size_t samples = std::min(wav.samples.size(), static_cast<size_t>(wav.sample_rate)) / hop * hop;
        if (samples < 2 * hop)
            throw std::invalid_argument("supply at least two latent hops of audio");
        std::vector<float> a(wav.samples.begin(), wav.samples.begin() + samples);
        auto b = a;
        std::reverse(b.begin(), b.end());
        auto c = a;
        c.resize(samples / (2 * hop) * hop);
        engine::core::ExecutionContext execution(minitts::cli::parse_backend_config_from_cli(argc, argv, 8));
        const auto run = [&](auto & runtime, const auto & audio) {
            auto moments = runtime.encode_moments(audio);
            const int64_t frames = static_cast<int64_t>(audio.size() / hop);
            const auto mean_values = static_cast<size_t>(frames * assets->vae.latent_dim);
            if (moments.size() != 2 * mean_values)
                throw std::runtime_error("WavVAE encoder output shape mismatch");
            std::vector<float> mean(moments.begin(), moments.begin() + mean_values);
            const auto decoded = runtime.decode(mean, frames);
            if (decoded.size() != audio.size())
                throw std::runtime_error("WavVAE decoder output shape mismatch");
            moments.insert(moments.end(), decoded.begin(), decoded.end());
            if (!std::all_of(moments.begin(), moments.end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("WavVAE returned nonfinite values");
            return moments;
        };
        if (minitts::cli::has_arg(argc, argv, "--memory-cycles")) {
            for (const bool release_inactive : {false, true}) {
                engine::codecs::WavVaeRuntimeOptions options;
                options.release_inactive_buffers = release_inactive;
                for (int cycle = 0; cycle < 4; ++cycle) {
                    auto runtime = std::make_unique<engine::codecs::WavVaeRuntime>(
                        assets->weights, execution, assets->vae, options);
                    (void)run(*runtime, a);
                    (void)run(*runtime, a);
                    ggml_backend_synchronize(execution.backend());
                    const auto loaded = engine::core::query_backend_memory(execution.backend(), 0);
                    runtime.reset();
                    ggml_backend_synchronize(execution.backend());
                    const auto released = engine::core::query_backend_memory(execution.backend(), 0);
                    if (!loaded.available || !released.available)
                        throw std::runtime_error("backend memory reporting unavailable");
                    std::cout << "release_inactive_buffers=" << release_inactive
                              << " destroy_cycle=" << cycle << " loaded_bytes=" << loaded.used_bytes
                              << " released_bytes=" << released.used_bytes << std::endl;
                }
            }
            engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
            return 0;
        }
        for (const bool release_inactive : {false, true}) {
            engine::codecs::WavVaeRuntimeOptions options;
            options.release_inactive_buffers = release_inactive;
            const auto make = [&] {
                return std::make_unique<engine::codecs::WavVaeRuntime>(assets->weights, execution, assets->vae, options);
            };
            std::cout << "release_inactive_buffers=" << release_inactive << std::endl;
            check_runtime_lifecycle(make, run, a, b, c, [](auto & runtime) { runtime.release_runtime_graphs(); });
            const auto reference = run(*make(), a);
            const int64_t frames = static_cast<int64_t>(a.size() / hop);
            const auto mean_values = static_cast<size_t>(frames * assets->vae.latent_dim);
            const std::vector<float> mean(reference.begin(), reference.begin() + mean_values);
            auto decoder_first = make();
            const auto decoded = decoder_first->decode(mean, frames);
            if (decoded.size() != a.size() ||
                !std::equal(decoded.begin(), decoded.end(), reference.begin() + 2 * mean_values))
                throw std::runtime_error("fresh WavVAE decoder output changed");
            const auto encoded = decoder_first->encode_moments(a);
            if (encoded.size() != 2 * mean_values ||
                !std::equal(encoded.begin(), encoded.end(), reference.begin()))
                throw std::runtime_error("WavVAE decode-to-encode output changed");
            std::cout << "decoder_first_then_encode exact=1" << std::endl;
        }
        if (minitts::cli::has_arg(argc, argv, "--abort-retry")) {
            if (execution.backend_type() != engine::core::BackendType::Cpu)
                throw std::invalid_argument("--abort-retry requires CPU");
            engine::codecs::WavVaeRuntimeOptions options;
            options.release_inactive_buffers = true;
            const auto make = [&] {
                return std::make_unique<engine::codecs::WavVaeRuntime>(assets->weights, execution, assets->vae, options);
            };
            std::pair<size_t, size_t> calls{0, std::numeric_limits<size_t>::max()};
            const auto callback = [](void * data) {
                auto & state = *static_cast<std::pair<size_t, size_t> *>(data);
                return ++state.first >= state.second;
            };
            ggml_backend_cpu_set_abort_callback(execution.backend(), callback, &calls);
            const auto expected = run(*make(), a);
            calls = {0, std::max(size_t{1}, calls.first / 2)};
            auto runtime = make();
            bool aborted = false;
            try { (void)run(*runtime, a); }
            catch (const std::runtime_error & error) {
                const std::string message = error.what();
                if (message != "wav_vae.encode graph execution failed" &&
                    message != "wav_vae.decode graph execution failed") throw;
                aborted = calls.first >= calls.second;
            }
            ggml_backend_cpu_set_abort_callback(execution.backend(), nullptr, nullptr);
            if (!aborted || run(*runtime, a) != expected)
                throw std::runtime_error("WavVAE abort/retry failed");
            std::cout << "abort_retry_A exact=1" << std::endl;
        }
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & error) {
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
