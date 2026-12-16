#include "app/cli/args.h"
#include "engine/models/dialogue_sidon2/runtime.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/model_spec/package.h"
#include "test_assert.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

int main(int argc, char ** argv) {
    using namespace engine;
    const auto started = std::chrono::steady_clock::now();
    try {
        using minitts::cli::find_arg;
        if (!minitts::cli::has_arg(argc, argv, "--log")) throw std::runtime_error("--log is required");
        debug::configure_logging({true, find_arg(argc, argv, "--log-file").value()});
        const auto resources = model_spec::load_resource_bundle_for_family(find_arg(argc, argv, "--model").value(), "dialogue_sidon2");
        const auto source = resources.open_tensor_source("weights");
        const auto reference = assets::open_tensor_source(find_arg(argc, argv, "--reference").value());
        const auto & metadata = reference->require_metadata("prepared");
        const auto audio = reference->require_f32("prepared", metadata.shape);
        test::require(audio.size() >= 4 * 24000, "supply at least four seconds of upstream-prepared input");
        const auto config = models::dialogue_sidon2::load_config(resources);
        core::ExecutionContext execution({minitts::cli::parse_backend(find_arg(argc, argv, "--backend").value_or("cuda")), 0, 8});
        const auto features = models::dialogue_sidon2::extract_features(audio);
        const auto & shape = reference->require_metadata("features").shape;
        const auto expected = reference->require_f32("features", shape);
        test::require(features.values.size() == expected.size(), "frontend valid frame count");
        float max_error = 0;
        double dot = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            max_error = std::max(max_error, std::abs(expected[i] - features.values[i]));
            dot += double(expected[i]) * features.values[i]; aa += double(expected[i]) * expected[i]; bb += double(features.values[i]) * features.values[i];
        }
        const double cosine = dot / std::sqrt(aa * bb);
        debug::trace_log_scalar("dialogue_sidon2.frontend.max_abs", max_error);
        debug::trace_log_scalar("dialogue_sidon2.frontend.cosine", cosine);
        test::require(cosine > .99999 && max_error < .01, "frontend differs from upstream");
        modules::Wav2Vec2BertEncoderConfig ec;
        ec.num_hidden_layers = ec.output_hidden_layer = config.layers;
        ec.apply_semantic_normalization = false; ec.mask_padded_frames = false;
        ec.project_relative_keys_first = true; ec.pointwise_conv_as_linear = true;
        ec.projection_precision = GGML_PREC_DEFAULT;
        modules::Wav2Vec2BertEncoderWeightBinding binding;
        binding.matmul_storage_type = binding.conv_storage_type = assets::TensorStorageType::Native;
        {
            auto encoder = modules::Wav2Vec2BertEncoderComponent::load_from_tensor_source(
                source, nullptr, execution, 16 * 1024 * 1024, 8 * 1024 * 1024, ec, binding);
            auto exact = features; exact.values = expected;
            encoder.prepare(exact.frames);
            const auto actual = encoder.encode(exact);
            const auto target = reference->require_f32("hidden", reference->require_metadata("hidden").shape);
            double dot = 0, aa = 0, bb = 0;
            for (size_t i = 0; i < target.size(); ++i) {
                dot += double(actual.values[i]) * target[i];
                aa += double(actual.values[i]) * actual.values[i]; bb += double(target[i]) * target[i];
            }
            const double similarity = dot / std::sqrt(aa * bb);
            debug::trace_log_scalar("dialogue_sidon2.encoder.cosine", similarity);
            test::require(similarity > .99, "encoder output differs substantially from Python");
            if (execution.backend_type() == core::BackendType::Cuda) {
                ec.relative_bias_layout = modules::Wav2Vec2BertRelativeBiasLayout::Shifted;
                auto shifted = modules::Wav2Vec2BertEncoderComponent::load_from_tensor_source(
                    source, nullptr, execution, 16 * 1024 * 1024, 8 * 1024 * 1024, ec, binding);
                // One frame, clipped relative positions, and the complete reference input.
                for (int64_t frames : {int64_t(1), int64_t(65), exact.frames}) {
                    auto probe = exact;
                    probe.frames = frames;
                    probe.values.resize(static_cast<size_t>(frames * exact.dims));
                    probe.attention_mask.assign(static_cast<size_t>(frames), 1);
                    encoder.prepare(frames); shifted.prepare(frames);
                    test::require(encoder.encode(probe).values == shifted.encode(probe).values,
                        "indexed and shifted relative-bias layouts differ");
                }
            }
        }
        {
            models::dialogue_sidon2::Runtime runtime(source, execution, config);
            modules::Wav2Vec2BertEncoderOutput encoded;
            encoded.frames = features.frames; encoded.dims = config.hidden;
            encoded.values = reference->require_f32("hidden", reference->require_metadata("hidden").shape);
            const auto actual = runtime.decode(encoded, audio.size());
            const auto target = reference->require_f32("decoded", reference->require_metadata("decoded").shape);
            for (size_t speaker = 0; speaker < 2; ++speaker) {
                double dot = 0, aa = 0, bb = 0;
                for (size_t i = 0; i < audio.size(); ++i) {
                    const double x = actual[speaker][i], y = target[speaker * audio.size() + i];
                    dot += x * y; aa += x * x; bb += y * y;
                }
                const double similarity = dot / std::sqrt(aa * bb);
                debug::trace_log_scalar("dialogue_sidon2.decoder.cosine." + std::to_string(speaker), similarity);
                test::require(similarity > .99, "forced-input decoder differs substantially from Python");
            }
        }
        const std::vector<float> a(audio.begin(), audio.begin() + 2 * 24000);
        const std::vector<float> b(audio.begin() + 2 * 24000, audio.begin() + 4 * 24000);
        const std::vector<float> c(audio.begin(), audio.begin() + 4 * 24000);
        const std::array<std::vector<float>, 3> cases{a, b, c};
        std::array<std::array<std::vector<float>, 2>, 3> fresh;
        for (size_t i = 0; i < cases.size(); ++i) {
            models::dialogue_sidon2::Runtime runtime(source, execution, config);
            fresh[i] = runtime.separate(cases[i]);
        }
        models::dialogue_sidon2::Runtime reused(source, execution, config);
        for (int i : {0, 0, 1, 0, 2, 0}) {
            const auto actual = reused.separate(cases[i]);
            for (size_t speaker = 0; speaker < 2; ++speaker)
                test::require(actual[speaker] == fresh[i][speaker], "fresh/reused speaker waveform differs");
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cout << "DialogueSidon2 frontend and lifecycle: PASS\n";
        return 0;
    } catch (const std::exception & error) {
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
