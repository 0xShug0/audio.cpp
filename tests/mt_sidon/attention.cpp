#include "engine/community_models/mt_sidon/attention.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/modules/speech_encoders/wav2vec2_bert_encoder.h"
#include "../unittests/test_assert.h"
#include <iostream>

using namespace engine;

// Exercise long logical tensor names, both conditioning kernels and a partial
// final query block. Fixed feature values keep this probe independent of ASR.
int main(int argc, char ** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("mt_sidon_attention MT_SIDON_GGUF");
        model_spec::ScopedSpecOverride scope(std::nullopt, argv[1]);
        auto bundle = model_spec::load_resource_bundle_for_family(argv[1], "mt_sidon");
        auto source = bundle.open_tensor_source("weights");
        core::ExecutionContext execution({core::BackendType::Cuda, 0, 4});
        modules::Wav2Vec2BertEncoderConfig config;
        config.num_hidden_layers = config.output_hidden_layer = 2;
        config.apply_semantic_normalization = config.mask_padded_frames = false;
        config.project_relative_keys_first = config.pointwise_conv_as_linear = true;
        config.projection_precision = GGML_PREC_DEFAULT;
        config.relative_bias_layout = modules::Wav2Vec2BertRelativeBiasLayout::Shifted;
        modules::Wav2Vec2BertEncoderWeightBinding names;
        names.activity_kernels = {"kernels.target", "kernels.background"};
        names.matmul_storage_type = names.conv_storage_type = assets::TensorStorageType::Native;
        const auto make = [&](bool blocked) {
            config.shifted_attention = blocked ? community_models::mt_sidon::build_blocked_attention : nullptr;
            return modules::Wav2Vec2BertEncoderComponent::load_from_tensor_source(
                source, nullptr, execution, 16 * 1024 * 1024, 8 * 1024 * 1024, config, names);
        };
        auto full = make(false);
        auto tiled = make(true);
        bool exact = true;
        for (int frames : {65, 769, 1499, 1500, 1536, 1537}) {
            modules::Wav2Vec2BertEncoderInput input;
            input.frames = frames;
            input.dims = config.feature_dim;
            input.attention_mask.assign(frames, 1);
            input.activity.resize(2, std::vector<float>(frames));
            for (int t = 0; t < frames; ++t) {
                input.activity[0][t] = t % 7 / 6.f;
                input.activity[1][t] = t % 11 / 10.f;
                for (int j = 0; j < input.dims; ++j)
                    input.values.push_back(((t + 3) * (j + 1) % 97 - 48) / 48.f);
            }
            full.prepare(frames);
            tiled.prepare(frames);
            auto expected = full.encode(input);
            auto actual = tiled.encode(input);
            test::require(expected.values.size() == actual.values.size(), "encoder size");
            double error = 0, power = 0, peak = 0;
            size_t index = 0;
            for (size_t i = 0; i < expected.values.size(); ++i) {
                double d = expected.values[i] - actual.values[i];
                power += double(expected.values[i]) * expected.values[i];
                error += d * d;
                if (std::abs(d) > peak) { peak = std::abs(d); index = i; }
            }
            std::cout << frames << " rel " << std::sqrt(error / power) << " max " << peak
                      << " frame " << index / config.hidden_size << std::endl;
            exact = exact && actual.values == expected.values;
        }
        test::require(exact, "query tiling changed encoder output");
        std::cout << "MT-Sidon CUDA query tiling: PASS\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
