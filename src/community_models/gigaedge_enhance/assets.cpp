#include "engine/community_models/gigaedge_enhance/assets.h"

#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace engine::community_models::gigaedge_enhance {

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path) {
    auto assets = std::make_shared<Assets>();
    assets->resources = model_spec::load_resource_bundle(path, model_spec::default_spec_path("gigaedge_enhance"));
    assets->tensors = assets->resources.open_tensor_source("weights", engine::assets::TensorSourceOptions{true});
    const auto config = assets->resources.parse_json("config");

    auto & out = assets->config;
    out.model_type = io::json::require_string(config, "model_type");
    out.sampling_freq = io::json::require_i32(config, "sampling_freq");
    out.frame_size_ms = io::json::require_i32(config, "frame_size_ms");
    out.frame_stride_ms = io::json::require_i32(config, "frame_stride_ms");
    out.window_type = io::json::require_string(config, "window_type");
    out.num_freqs = io::json::require_i32(config, "num_freqs");
    out.num_mels = io::json::require_i32(config, "num_mels");
    if (const auto * value = config.find("model_input_ctx_len")) {
        if (!value->is_number()) throw std::runtime_error("GigaEdge Enhance model_input_ctx_len must be an integer");
        const int64_t context = value->as_i64();
        if (context < 0 || context > kMaxModelInputCtxLen) {
            throw std::runtime_error("GigaEdge Enhance model_input_ctx_len must be in [0, " +
                std::to_string(kMaxModelInputCtxLen) + "]");
        }
        out.model_input_ctx_len = static_cast<int>(context);
    }
    const auto * architecture = config.find("architecture");
    if (!architecture || !architecture->is_object()) {
        throw std::runtime_error("GigaEdge Enhance missing architecture metadata");
    }
    out.fb_hidden_size = io::json::require_i32(*architecture, "fb_model_hidden_size");
    out.blend_num_blocks = io::json::require_i32(*architecture, "blender_num_blocks");
    out.hybrid = out.model_type == "denoiser_hybrid_web_model";
    out.fast8 = out.model_type == "denoiser_discr_hq_model";
    out.skip_zeroed_chunks = io::json::optional_bool(config, "skip_zeroed_chunks", false);
    if (out.fast8) {
        if (out.sampling_freq != 8000 || out.frame_size_ms != 32 || out.frame_stride_ms != 16 ||
            out.window_type != "hanning" || out.num_freqs != 129 || out.num_mels != 128 ||
            out.fb_hidden_size != 96 || out.blend_num_blocks != 0) {
            throw std::runtime_error("GigaEdge Enhance expects the 8 kHz fast8 configuration");
        }
        const auto require_fast8_int = [&](const char * key, int64_t expected) {
            const auto & value = architecture->require(key);
            if (!value.is_number() || value.as_i64() != expected) {
                throw std::runtime_error(std::string("GigaEdge Enhance unsupported fast8 topology: ") + key);
            }
        };
        require_fast8_int("feature_channels", 128);
        require_fast8_int("fb_model_num_layers", 2);
        require_fast8_int("fb_model_input_size", 128);
        require_fast8_int("fb_model_output_size", 128);
        require_fast8_int("lstm_hidden_size", 96);
        require_fast8_int("lstm_num_layers", 2);
        if (io::json::require_string(*architecture, "aligner_activation") != "sigmoid" ||
            io::json::require_string(*architecture, "lstm_direction") != "forward" ||
            io::json::require_string(*architecture, "lstm_gate_order") != "input_forget_cell_output") {
            throw std::runtime_error("GigaEdge Enhance unsupported fast8 aligner or LSTM layout");
        }
        const auto & lstm_sizes = architecture->require("lstm_input_sizes");
        if (!lstm_sizes.is_array() || lstm_sizes.as_array().size() != 2 ||
            !lstm_sizes.as_array()[0].is_number() || !lstm_sizes.as_array()[1].is_number() ||
            lstm_sizes.as_array()[0].as_i64() != 128 || lstm_sizes.as_array()[1].as_i64() != 96) {
            throw std::runtime_error("GigaEdge Enhance unsupported fast8 LSTM input sizes");
        }
        constexpr const char * kConvNames[] = {
            "conv1", "conv2", "conv1_1", "conv2_1", "conv1_2", "conv2_2",
            "conv1_3", "conv2_3", "conv1_4", "conv2_4", "conv1_5", "conv2_5", "final",
        };
        constexpr int64_t kConvGroups[] = {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 2};
        constexpr int64_t kConvKernels[] = {1, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 1};
        constexpr int64_t kConvInputs[] = {
            128, 128, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256,
        };
        constexpr int64_t kConvOutputs[] = {
            128, 128, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 258,
        };
        const auto & convolutions = architecture->require("convolutions");
        if (!convolutions.is_array() || convolutions.as_array().size() != 13) {
            throw std::runtime_error("GigaEdge Enhance unsupported fast8 convolution count");
        }
        out.convolutions.reserve(convolutions.as_array().size());
        for (size_t index = 0; index < convolutions.as_array().size(); ++index) {
            if (!convolutions.as_array()[index].is_object()) {
                throw std::runtime_error("GigaEdge Enhance invalid fast8 convolution entry");
            }
            const auto & item = convolutions.as_array()[index];
            Fast8ConvolutionSpec spec;
            spec.name = io::json::require_string(item, "name");
            spec.group = io::json::require_i32(item, "group");
            spec.kernel_size = io::json::require_i32(item, "kernel_size");
            spec.input_channels = io::json::require_i32(item, "input_channels");
            spec.output_channels = io::json::require_i32(item, "output_channels");
            spec.input_scale = io::json::require_f32(item, "input_scale");
            spec.input_zero_point = io::json::require_i32(item, "input_zero_point");
            spec.output_scale = io::json::require_f32(item, "output_scale");
            spec.output_zero_point = io::json::require_i32(item, "output_zero_point");
            if (spec.name != kConvNames[index] || spec.group != kConvGroups[index] ||
                spec.kernel_size != kConvKernels[index] ||
                spec.input_channels != kConvInputs[index] || spec.output_channels != kConvOutputs[index] ||
                !std::isfinite(spec.input_scale) || spec.input_scale <= 0.0f ||
                !std::isfinite(spec.output_scale) || spec.output_scale <= 0.0f ||
                spec.input_zero_point < 0 || spec.input_zero_point > 255 ||
                spec.output_zero_point < 0 || spec.output_zero_point > 255) {
                throw std::runtime_error("GigaEdge Enhance unsupported fast8 convolution topology: " + spec.name);
            }
            out.convolutions.push_back(spec);
        }
        const auto * quantization = architecture->find("quantization");
        if (!quantization || !quantization->is_object() ||
            !io::json::require_bool(*quantization, "dynamic_lstm_activation_quantization")) {
            throw std::runtime_error("GigaEdge Enhance unsupported fast8 quantization metadata");
        }
        const auto * projection = quantization->find("projection");
        if (!projection || !projection->is_object()) {
            throw std::runtime_error("GigaEdge Enhance missing fast8 projection quantization metadata");
        }
        out.projection_input_scale = io::json::require_f32(*projection, "input_scale");
        out.projection_input_zero_point = io::json::require_i32(*projection, "input_zero_point");
        out.projection_output_scale = io::json::require_f32(*projection, "output_scale");
        out.projection_output_zero_point = io::json::require_i32(*projection, "output_zero_point");
        if (!std::isfinite(out.projection_input_scale) || out.projection_input_scale <= 0.0f ||
            !std::isfinite(out.projection_output_scale) || out.projection_output_scale <= 0.0f ||
            out.projection_input_zero_point < 0 || out.projection_input_zero_point > 255 ||
            out.projection_output_zero_point < 0 || out.projection_output_zero_point > 255) {
            throw std::runtime_error("GigaEdge Enhance unsupported fast8 projection quantization");
        }
        const auto * topology = architecture->find("topology");
        if (!topology || !topology->is_object()) {
            throw std::runtime_error("GigaEdge Enhance missing fast8 topology metadata");
        }
        const auto & branches = topology->require("conv_branches");
        auto operations_match = [](const io::json::Value & branch, std::initializer_list<const char *> expected) {
            if (!branch.is_object()) return false;
            const auto & operations = branch.require("operations");
            if (!operations.is_array() || operations.as_array().size() != expected.size()) return false;
            size_t index = 0;
            for (const char * name : expected) {
                if (!operations.as_array()[index].is_string() || operations.as_array()[index].as_string() != name) return false;
                ++index;
            }
            return true;
        };
        if (!branches.is_array() || branches.as_array().size() != 2 ||
            !operations_match(branches.as_array()[0], {}) ||
            !operations_match(branches.as_array()[1], {"conv1", "conv2"})) {
            throw std::runtime_error("GigaEdge Enhance unsupported fast8 branch order");
        }
        const auto * output = architecture->find("output");
        if (!output || !output->is_object() ||
            io::json::require_string(*output, "mask_mode") != "magnitude_cap_1") {
            throw std::runtime_error("GigaEdge Enhance unsupported fast8 output mask mode");
        }
    } else {
        if (out.model_type != "denoiser_discr_web_model" && !out.hybrid) {
            throw std::runtime_error("GigaEdge Enhance unsupported model_type: " + out.model_type);
        }
        if (out.fb_hidden_size <= 0 || out.blend_num_blocks != 5) {
            throw std::runtime_error("GigaEdge Enhance unsupported architecture dimensions");
        }
        if (out.hybrid) {
            const auto require_generator_int = [&](const char * key, int64_t expected) {
                const auto & value = architecture->require(key);
                if (!value.is_number() || value.as_i64() != expected) {
                    throw std::runtime_error(std::string("GigaEdge Enhance unsupported generator topology: ") + key);
                }
            };
            require_generator_int("generative_feature_channels", 64);
            require_generator_int("generative_input_features", 6);
            require_generator_int("generative_temporal_hidden_size", 64);
            require_generator_int("generative_frequency_inner_channels", 128);
            require_generator_int("generative_frequency_kernel_size", 9);
            require_generator_int("generative_num_blocks", 5);
            require_generator_int("generative_output_features", 2);
            const auto & gru_blocks = architecture->require("generative_gru_blocks");
            if (!gru_blocks.is_array() || gru_blocks.as_array().size() != 2 ||
                !gru_blocks.as_array()[0].is_number() || !gru_blocks.as_array()[1].is_number() ||
                gru_blocks.as_array()[0].as_i64() != 1 || gru_blocks.as_array()[1].as_i64() != 3) {
                throw std::runtime_error("GigaEdge Enhance unsupported generator GRU block indices");
            }
        }
        if (out.sampling_freq != 48000 || out.frame_size_ms != 32 || out.frame_stride_ms != 16 ||
            out.window_type != "hanning" || out.num_freqs != 769 || out.num_mels != 160) {
            throw std::runtime_error("GigaEdge Enhance expects the 48 kHz quality48/hybrid48 configuration");
        }
    }
    return assets;
}

}  // namespace engine::community_models::gigaedge_enhance
