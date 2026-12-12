#include "app/cli/args.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/codecs/semantic_dac_vae_runtime.h"
#include "engine/framework/debug/profiler.h"
#include "engine/models/irodori_tts/assets.h"
#include "tests/codecs/lifecycle.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <limits>
#include <ggml-cpu.h>

int main(int argc, char **argv) {
    const auto started = std::chrono::steady_clock::now();
    try {
        using minitts::cli::find_arg;
        if (!minitts::cli::has_arg(argc, argv, "--log")) throw std::invalid_argument("--log required");
        engine::debug::configure_logging({true, find_arg(argc, argv, "--log-file").value()});
        // The model adapter supplies checkpoint/config only; inference below is framework-only.
        const auto assets = engine::models::irodori_tts::load_irodori_tts_assets(find_arg(argc, argv, "--model").value());
        const auto wav = engine::audio::read_wav_f32(std::filesystem::path(find_arg(argc, argv, "--audio").value()));
        const auto &config = assets->codec;
        const auto hop = static_cast<size_t>(config.hop_length);
        if (wav.channels != 1 || wav.sample_rate != config.sample_rate || wav.samples.size() < 100 * hop)
            throw std::invalid_argument("supply at least four seconds of mono speech at the codec sample rate");
        // A is deliberately unaligned; C is shorter and aligned. B changes every input
        // sample without changing the shape, exercising refills rather than only rebuilds.
        std::vector<float> a(wav.samples.begin(), wav.samples.begin() + 100 * hop - 7);
        auto b = a;
        std::reverse(b.begin(), b.end());
        std::vector<float> c(a.begin(), a.begin() + 40 * hop);
        engine::core::ExecutionContext execution(minitts::cli::parse_backend_config_from_cli(argc, argv, 8));
        const auto make = [&] {
            return std::make_unique<engine::codecs::SemanticDacVaeRuntime>(assets->codec_weights, execution, config);
        };
        const auto roundtrip = [&](auto &runtime, const auto &input) {
            int64_t frames = 0;
            auto encoded = runtime.encode(input, frames);
            if (frames != static_cast<int64_t>((input.size() + hop - 1) / hop) ||
                encoded.size() != static_cast<size_t>(frames * config.codebook_dim))
                throw std::runtime_error("Semantic DACVAE encoder shape mismatch");
            const auto audio = runtime.decode(encoded, frames, static_cast<int64_t>(input.size()));
            if (audio.sample_rate != config.sample_rate || audio.channels != 1 || audio.samples.size() != input.size())
                throw std::runtime_error("Semantic DACVAE decoder shape mismatch");
            encoded.insert(encoded.end(), audio.samples.begin(), audio.samples.end());
            if (!std::all_of(encoded.begin(), encoded.end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("Semantic DACVAE returned nonfinite values");
            return encoded;
        };
        check_runtime_lifecycle(make, roundtrip, a, b, c, [](auto &runtime) { runtime.release_runtime_graphs(); });

        // Decode first, then encode: neither phase may invalidate the other's weights/graphs.
        auto fresh = make();
        int64_t frames = 0;
        const auto latent = fresh->encode(a, frames);
        const auto whole = fresh->decode(latent, frames, static_cast<int64_t>(a.size()));
        auto reused = make();
        if (reused->decode(latent, frames, static_cast<int64_t>(a.size())).samples != whole.samples ||
            reused->encode(a, frames) != latent)
            throw std::runtime_error("Semantic DACVAE decoder-first phase transition changed output");
        std::cout << "decoder_first_then_encode exact=1" << std::endl;

        // Fixed graph size, multiple windows with different contents and a partial last
        // contribution. Compare every output against a fresh identically configured runtime.
        const auto configure = [](auto &runtime) {
            runtime.set_encode_chunking(24, 16);
            runtime.set_decode_chunking(24, 16);
        };
        configure(*fresh);
        configure(*reused);
        const auto expected_chunked = roundtrip(*fresh, a);
        if (roundtrip(*reused, a) != expected_chunked)
            throw std::runtime_error("Semantic DACVAE whole-to-chunk transition changed output");
        const auto changed_chunked = roundtrip(*fresh, b);
        if (changed_chunked == expected_chunked) throw std::runtime_error("different speech contents produced identical codec output");
        if (roundtrip(*reused, b) != changed_chunked || roundtrip(*reused, a) != expected_chunked)
            throw std::runtime_error("Semantic DACVAE chunked refill changed output");
        auto chunk_latent = reused->encode(a, frames);
        std::vector<float> published;
        const auto chunked = reused->decode(chunk_latent, frames, static_cast<int64_t>(a.size()),
            [&](const auto &chunk) { published.insert(published.end(), chunk.samples.begin(), chunk.samples.end()); }, 24);
        if (published != chunked.samples || chunked.samples.empty() || published.size() != a.size())
            throw std::runtime_error("Semantic DACVAE callback concatenation/trim mismatch");
        reused->set_encode_chunking(0, 16);
        reused->set_decode_chunking(0, 16);
        const auto expected_whole = roundtrip(*make(), a);
        if (roundtrip(*reused, a) != expected_whole)
            throw std::runtime_error("Semantic DACVAE chunk-to-whole transition changed output");
        std::cout << "chunk_transitions_refills_callback_trim exact=1" << std::endl;

        // An invalid input must fail explicitly and leave a valid prepared graph reusable.
        auto bad = latent;
        bad.pop_back();
        bool rejected = false;
        try { (void)reused->decode(bad, frames); }
        catch (const std::invalid_argument &) { rejected = true; }
        if (!rejected || reused->decode(latent, frames, static_cast<int64_t>(a.size())).samples != whole.samples)
            throw std::runtime_error("Semantic DACVAE invalid-input recovery failed");
        std::cout << "invalid_input_retry exact=1" << std::endl;

        // Compare the same warmed A after explicit release against its pre-release value.
        const auto before = roundtrip(*reused, a);
        reused->release_runtime_graphs();
        reused->release_runtime_graphs();
        if (roundtrip(*reused, a) != before) throw std::runtime_error("Semantic DACVAE double release/reprepare failed");
        std::cout << "double_release_reprepare exact=1" << std::endl;
        const std::vector<float> one_hop(a.begin(), a.begin() + hop);
        if (roundtrip(*reused, one_hop) != roundtrip(*make(), one_hop) ||
            roundtrip(*reused, a) != before)
            throw std::runtime_error("Semantic DACVAE one-frame boundary/recovery failed");
        std::cout << "one_frame_return_A exact=1" << std::endl;
        if (minitts::cli::has_arg(argc, argv, "--abort-retry")) {
            if (execution.backend_type() != engine::core::BackendType::Cpu)
                throw std::invalid_argument("--abort-retry requires CPU");
            int64_t expected_frames = 0;
            const auto expected_c = make()->encode(c, expected_frames);
            std::pair<size_t, size_t> calls{0, std::numeric_limits<size_t>::max()};
            const auto callback = [](void *data) {
                auto &state = *static_cast<std::pair<size_t, size_t> *>(data);
                return ++state.first >= state.second;
            };
            ggml_backend_cpu_set_abort_callback(execution.backend(), callback, &calls);
            (void)reused->encode(c, frames);
            calls = {0, std::max(size_t{1}, calls.first / 2)};
            bool aborted = false;
            try { (void)reused->encode(c, frames); }
            catch (const std::runtime_error &) { aborted = calls.first >= calls.second; }
            ggml_backend_cpu_set_abort_callback(execution.backend(), nullptr, nullptr);
            // A prepared CPU plan retains the registered callback and its data.
            // End cancellation through that stable state before retrying the same graph.
            calls = {0, std::numeric_limits<size_t>::max()};
            if (!aborted || reused->encode(c, frames) != expected_c || roundtrip(*reused, a) != before)
                throw std::runtime_error("Semantic DACVAE abort/retry failed");
            std::cout << "abort_retry exact=1" << std::endl;
        }
        if (minitts::cli::has_arg(argc, argv, "--memory-cycles")) {
            fresh.reset();
            reused.reset();
            for (int cycle = 0; cycle < 3; ++cycle) {
                auto runtime = make();
                (void)roundtrip(*runtime, a);
                ggml_backend_synchronize(execution.backend());
                // Device-wide observations verify substantial buffer release. A process-
                // specific monitor must assess accumulation; desktop allocations also count here.
                const auto loaded = engine::core::query_backend_memory(execution.backend(), 0);
                runtime->release_runtime_graphs();
                ggml_backend_synchronize(execution.backend());
                const auto graphs_released = engine::core::query_backend_memory(execution.backend(), 0);
                runtime.reset();
                ggml_backend_synchronize(execution.backend());
                const auto destroyed = engine::core::query_backend_memory(execution.backend(), 0);
                if (!loaded.available || !graphs_released.available || !destroyed.available)
                    throw std::runtime_error("backend memory reporting unavailable");
                std::cout << "destroy_cycle=" << cycle << " device_loaded_bytes=" << loaded.used_bytes
                          << " device_graphs_released_bytes=" << graphs_released.used_bytes
                          << " device_destroyed_bytes=" << destroyed.used_bytes << std::endl;
                if (graphs_released.used_bytes >= loaded.used_bytes || destroyed.used_bytes >= graphs_released.used_bytes)
                    throw std::runtime_error("Semantic DACVAE graph/weight release did not release device memory");
            }
        }
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception &error) {
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
