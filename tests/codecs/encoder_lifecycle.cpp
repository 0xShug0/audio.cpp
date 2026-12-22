#include "app/cli/args.h"
#include "lifecycle.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/audio/mel_spectrogram_frontend.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/codecs/qwen3_audio_tokenizer_runtime.h"
#include "engine/framework/conditioners/musicgen_style_conditioner_runtime.h"
#include "engine/framework/conditioners/clap_audio_conditioner_runtime.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/speech_encoders/s3_tokenizer.h"
#include "engine/framework/modules/vocoders/vocos_vocoder.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <limits>
#include <ggml-cpu.h>

int main(int argc, char ** argv) {
    const auto started = std::chrono::steady_clock::now();
    try {
        using minitts::cli::find_arg;
        engine::debug::configure_logging({true, find_arg(argc, argv, "--log-file").value()});
        if (!minitts::cli::has_arg(argc, argv, "--log")) throw std::runtime_error("--log required");
        const auto component = find_arg(argc, argv, "--component").value();
        const auto source = engine::assets::open_tensor_source(
            std::filesystem::path(find_arg(argc, argv, "--model").value()),
            find_arg(argc, argv, "--prefix").value_or(""));
        const auto wav = engine::audio::read_wav_f32(std::filesystem::path(find_arg(argc, argv, "--audio").value()));
        if (wav.channels != 1 || wav.samples.size() < 2) throw std::runtime_error("supply a nonempty mono recording");
        engine::runtime::AudioBuffer audio{wav.sample_rate, wav.channels, wav.samples};
        if (component == "wav2vec2" || component == "musicgen_style") {
            if (audio.sample_rate != 24000) throw std::runtime_error("MERT input must be 24 kHz");
            audio.samples.resize(std::min(audio.samples.size(), size_t{4 * 24000}));
        }
        auto b = audio;
        std::reverse(b.samples.begin(), b.samples.end());
        auto c = audio;
        c.samples.resize(c.samples.size() / 2);
        engine::core::ExecutionContext execution(minitts::cli::parse_backend_config_from_cli(argc, argv, 8));
        if (component == "vocos") {
            engine::modules::VocosVocoderConfig cfg;
            if (minitts::cli::has_arg(argc, argv, "--soulx")) cfg = {128, 1920, 480, false};
            engine::audio::MelSpectrogramFrontendConfig params;
            params.sample_rate = cfg.center_padding ? 24000 : 48000;
            params.n_fft = params.win_length = cfg.n_fft;
            params.hop_length = cfg.hop_length;
            params.n_mels = cfg.mel_bins;
            params.mel_fmax = params.sample_rate / 2;
            params.layout = engine::audio::MelOutputLayout::TimeMajor;
            params.resample_mode = engine::audio::MelResampleMode::Linear;
            const engine::audio::MelSpectrogramFrontend frontend(params);
            const auto features = [&](const auto & input) {
                return frontend.extract_audio(input.samples, input.sample_rate, 1, 8).values;
            };
            const auto make = [&] {
                if (minitts::cli::has_arg(argc, argv, "--checkpoint"))
                    return std::make_unique<engine::modules::VocosVocoder>(
                        find_arg(argc, argv, "--model").value(), execution);
                return std::make_unique<engine::modules::VocosVocoder>(source, execution, cfg);
            };
            const auto decode = [&](auto & runtime, const auto & input) {
                auto result = runtime.decode(input);
                if (runtime.cached_graph_count() != 1 ||
                    result.size() != (input.size() / cfg.mel_bins - cfg.center_padding) * cfg.hop_length)
                    throw std::runtime_error("Unexpected Vocos cache size or waveform length");
                return result;
            };
            check_runtime_lifecycle(make, decode, features(audio), features(b), features(c), [](auto & runtime) {
                runtime.release_runtime_graphs();
                if (runtime.cached_graph_count() != 0) throw std::runtime_error("Vocos graph retained after release");
            });
        } else if (component == "qwen3") {
            const auto attention = find_arg(argc, argv, "--attention").value_or("eager");
            if (attention != "eager" && attention != "flash") throw std::runtime_error("expected eager or flash attention");
            const auto make = [&] {
                return std::make_unique<engine::codecs::Qwen3SpeechTokenizerEncoderRuntime>(
                    source, execution, 16ull << 20, engine::assets::TensorStorageType::F32,
                    engine::assets::TensorStorageType::F32, attention == "flash");
            };
            check_runtime_lifecycle(make, [](auto & runtime, const auto & input) { return runtime.encode(input).codes; }, audio, b, c);
        } else if (component == "s3") {
            const auto construction = find_arg(argc, argv, "--construction").value_or("factory");
            if (construction != "factory" && construction != "weights") throw std::runtime_error("expected factory or weights construction");
            std::shared_ptr<const engine::modules::S3TokenizerWeights> weights;
            if (construction == "weights") {
                auto loaded = engine::modules::S3TokenizerComponent::load_from_source(source, execution);
                weights = loaded.weights();
                std::cout << "public_weights_constructor valid_loaded_weights=1" << std::endl;
            }
            const auto make = [&] {
                if (weights) return std::make_unique<engine::modules::S3TokenizerComponent>(weights, execution);
                return std::make_unique<engine::modules::S3TokenizerComponent>(
                    engine::modules::S3TokenizerComponent::load_from_source(source, execution));
            };
            const auto encode = [](auto & runtime, const auto & input) { return runtime.tokenize(input, std::nullopt).tokens; };
            check_runtime_lifecycle(make, encode, audio, b, c, [](auto & runtime) { runtime.release_runtime_cache(); });
        } else if (component == "wav2vec2") {
            auto config = engine::conditioners::MusicGenStyleConfig::mert_default().mert;
            config.release_graph_after_encode = false;
            engine::modules::Wav2Vec2EncoderWeightBinding binding;
            binding.layer.post_attention_layer_norm = "layer_norm";
            const auto make = [&] {
                return std::make_unique<engine::modules::Wav2Vec2EncoderRuntime>(
                    engine::modules::Wav2Vec2EncoderRuntime::load_from_tensor_source(source, execution.config(), config, binding));
            };
            const auto encode = [](auto & runtime, const auto & input) {
                return runtime.encode(input.samples, 1, static_cast<int64_t>(input.samples.size())).hidden_states;
            };
            check_runtime_lifecycle(make, encode, audio, b, c, [](auto & runtime) { runtime.release_runtime_graph(); });
        } else if (component == "clap") {
            // CLAP pads every waveform to the same length. Vary batch instead
            // to exercise actual graph replacement rather than only padding.
            c = audio;
            c.channels = 2;
            c.samples.insert(c.samples.end(), b.samples.begin(), b.samples.end());
            const auto make = [&] {
                return std::make_unique<engine::conditioners::ClapAudioConditionerRuntime>(source, execution);
            };
            const auto encode = [](auto & runtime, const auto & input) {
                return runtime.encode_audio(input.samples, input.channels,
                    static_cast<int64_t>(input.samples.size() / input.channels)).values;
            };
            if (minitts::cli::has_arg(argc, argv, "--abort-retry")) {
                if (execution.backend_type() != engine::core::BackendType::Cpu)
                    throw std::runtime_error("--abort-retry requires CPU");
                struct AbortState { size_t calls = 0, stop = 0; } state;
                ggml_backend_cpu_set_abort_callback(execution.backend(), [](void * data) {
                    auto & s = *static_cast<AbortState *>(data);
                    return ++s.calls == s.stop;
                }, &state);
                const auto expected = encode(*make(), audio);
                const auto midpoint = state.calls / 2;
                auto runtime = make();
                const auto check_abort = [&](size_t stop, const char * message) {
                    state = {0, stop};
                    try { (void)encode(*runtime, b); }
                    catch (const std::runtime_error & error) {
                        if (std::string(error.what()) != message) throw;
                        return;
                    }
                    throw std::runtime_error("CLAP failed to report an aborted graph");
                };
                check_abort(1, "framework.clap_audio graph execution failed");
                check_abort(midpoint, "framework.clap_audio.encoder graph execution failed");
                state = {};
                const auto actual = encode(*runtime, audio);
                ggml_backend_cpu_set_abort_callback(execution.backend(), nullptr, nullptr);
                if (actual != expected) throw std::runtime_error("CLAP retry differs from fresh runtime");
            } else if (minitts::cli::has_arg(argc, argv, "--memory-cycles")) {
                for (int cycle = 0; cycle < 4; ++cycle) {
                    auto runtime = make();
                    (void)encode(*runtime, audio);
                    // Measure after both stages have reused the workspace.
                    (void)encode(*runtime, audio);
                    ggml_backend_synchronize(execution.backend());
                    const auto loaded = engine::core::query_backend_memory(execution.backend(), 0);
                    runtime.reset();
                    ggml_backend_synchronize(execution.backend());
                    const auto released = engine::core::query_backend_memory(execution.backend(), 0);
                    if (!loaded.available || !released.available)
                        throw std::runtime_error("backend memory reporting unavailable");
                    std::cout << "destroy_cycle=" << cycle << " loaded_bytes=" << loaded.used_bytes
                              << " released_bytes=" << released.used_bytes << std::endl;
                }
            } else {
                check_runtime_lifecycle(make, encode, audio, b, c, [](auto & runtime) { runtime.release_runtime_graphs(); });
            }
        } else if (component == "musicgen_style") {
            const auto auxiliary = engine::assets::open_tensor_source(
                std::filesystem::path(find_arg(argc, argv, "--model").value()),
                find_arg(argc, argv, "--aux-prefix").value());
            const auto make = [&] {
                return std::make_unique<engine::conditioners::MusicGenStyleConditionerRuntime>(source, auxiliary, execution);
            };
            const auto encode = [](auto & runtime, const auto & input) {
                return runtime.encode_audio(input.samples, 1, static_cast<int64_t>(input.samples.size())).values;
            };
            if (minitts::cli::has_arg(argc, argv, "--abort-retry")) {
                if (execution.backend_type() != engine::core::BackendType::Cpu)
                    throw std::runtime_error("--abort-retry requires CPU");
                std::pair<size_t, size_t> calls{0, std::numeric_limits<size_t>::max()};
                const auto callback = [](void * data) {
                    auto & state = *static_cast<std::pair<size_t, size_t> *>(data);
                    return ++state.first >= state.second;
                };
                ggml_backend_cpu_set_abort_callback(execution.backend(), callback, &calls);
                const auto expected = encode(*make(), audio);
                const size_t complete_calls = calls.first;
                calls = {0, std::max(size_t{1}, complete_calls / 2)};
                auto runtime = make();
                bool aborted = false;
                try { (void)encode(*runtime, audio); }
                catch (const std::runtime_error & error) {
                    if (std::string(error.what()) != "MusicGen style graph compute failed") throw;
                    aborted = true;
                }
                ggml_backend_cpu_set_abort_callback(execution.backend(), nullptr, nullptr);
                if (!aborted) throw std::runtime_error("style abort was not reached");
                const auto actual = encode(*runtime, audio);
                size_t different = 0;
                double max_abs = 0;
                for (size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
                    different += actual[i] != expected[i];
                    max_abs = std::max(max_abs, std::abs(double(actual[i]) - expected[i]));
                }
                std::cout << "abort_retry_A exact=" << (actual == expected)
                          << " different=" << different << " max_abs=" << max_abs
                          << " full_callbacks=" << complete_calls << " abort_at=" << calls.second << std::endl;
                if (actual != expected) throw std::runtime_error("MusicGen abort/retry output changed");
            } else {
                check_runtime_lifecycle(make, encode, audio, b, c, [](auto & runtime) { runtime.release_runtime_graphs(); });
            }
        } else {
            throw std::runtime_error("expected component qwen3, s3, wav2vec2, clap or musicgen_style");
        }
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & error) {
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
