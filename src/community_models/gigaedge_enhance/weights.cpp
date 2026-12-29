#include "weights.h"

#include "engine/framework/modules/weight_binding.h"

#include <stdexcept>
#include <string>

namespace engine::community_models::gigaedge_enhance {
namespace {

namespace binding = modules::binding;
constexpr auto kF32 = assets::TensorStorageType::F32;

core::TensorShape shape1(int64_t a) { return core::TensorShape::from_dims({a}); }
core::TensorShape shape2(int64_t a, int64_t b) { return core::TensorShape::from_dims({a, b}); }
core::TensorShape shape3(int64_t a, int64_t b, int64_t c) { return core::TensorShape::from_dims({a, b, c}); }

modules::LinearWeights linear_from_source(core::BackendWeightStore & store,
                                          const assets::TensorSource & source,
                                          const std::string & prefix,
                                          int64_t out_features,
                                          int64_t in_features,
                                          bool use_bias = true) {
    return binding::linear_from_source(store, source, prefix, kF32, out_features, in_features, use_bias);
}

modules::GRUCellWeights gru_cell_from_source(core::BackendWeightStore & store,
                                             const assets::TensorSource & source,
                                             const std::string & prefix,
                                             int64_t input_size,
                                             int64_t hidden_size) {
    modules::GRUCellWeights out;
    const int64_t gates = 3 * hidden_size;
    out.input.weight = store.load_tensor(source, prefix + ".weight_ih", kF32, {gates, input_size});
    out.input.bias = store.load_f32_tensor(source, prefix + ".bias_ih", {gates});
    out.recurrent.weight = store.load_tensor(source, prefix + ".weight_hh", kF32, {gates, hidden_size});
    out.recurrent.bias = store.load_f32_tensor(source, prefix + ".bias_hh", {gates});
    out.input_size = input_size;
    out.hidden_size = hidden_size;
    return out;
}

modules::LSTMCellWeights lstm_cell_from_source(core::BackendWeightStore & store,
                                               const assets::TensorSource & source,
                                               const std::string & prefix,
                                               int64_t input_size,
                                               int64_t hidden_size) {
    const int64_t gates = 4 * hidden_size;
    return {
        store.load_tensor(source, prefix + ".weight_ih", kF32, {gates, input_size}),
        store.load_tensor(source, prefix + ".weight_hh", kF32, {gates, hidden_size}),
        store.load_f32_tensor(source, prefix + ".bias_ih", {gates}),
        store.load_f32_tensor(source, prefix + ".bias_hh", {gates}),
    };
}

modules::Conv1dWeights pointwise_conv_from_source(core::BackendWeightStore & store,
                                                  const assets::TensorSource & source,
                                                  const std::string & prefix,
                                                  int64_t channels) {
    return {
        store.load_tensor_as_shape(source, prefix + ".weight", kF32,
            std::vector<int64_t>{channels, channels}, shape3(channels, channels, 1)),
        store.load_f32_tensor(source, prefix + ".bias", {channels}),
    };
}

SnrEmbeddingWeights load_snr_embedding(core::BackendWeightStore & store,
                                       const assets::TensorSource & source,
                                       const std::string & prefix) {
    SnrEmbeddingWeights out;
    const auto basis_shape = source.require_metadata(prefix + ".fourier_B").shape;
    if (basis_shape.size() != 1 || basis_shape[0] <= 0) {
        throw std::runtime_error("GigaEdge Enhance invalid Fourier basis shape: " + prefix);
    }
    const int64_t fourier_dim = basis_shape[0];
    const auto proj0_shape = source.require_metadata(prefix + ".proj.0.weight").shape;
    if (proj0_shape.size() != 2 || proj0_shape[0] <= 0 || proj0_shape[1] != 2 * fourier_dim) {
        throw std::runtime_error("GigaEdge Enhance invalid SNR projection shape: " + prefix);
    }
    const int64_t embed_dim = proj0_shape[0];
    out.fourier_basis = store.load_f32_tensor(source, prefix + ".fourier_B", {fourier_dim});
    out.proj0 = linear_from_source(store, source, prefix + ".proj.0", embed_dim, 2 * fourier_dim);
    out.proj2 = linear_from_source(store, source, prefix + ".proj.2", embed_dim, embed_dim);
    return out;
}

PrefixWeights load_prefix_weights(core::BackendWeightStore & store,
                                  const assets::TensorSource & source,
                                  const Config & config) {
    const int64_t mel_bins = config.num_mels;
    const int64_t freqs = config.num_freqs;
    if (mel_bins <= 0 || freqs <= 0) {
        throw std::runtime_error("GigaEdge Enhance invalid prefix dimensions");
    }
    PrefixWeights out;
    out.mel_scale_values = source.require_f32("mel_scale.fb", {mel_bins, freqs});
    out.mel_scale = {store.make_f32(shape2(mel_bins, freqs), out.mel_scale_values), std::nullopt};
    const auto gamma = source.require_f32("fb_norm.gamma", {1, mel_bins, 1});
    const auto beta = source.require_f32("fb_norm.beta", {1, mel_bins, 1});
    out.fb_norm_gamma = store.make_f32(shape1(mel_bins), gamma);
    out.fb_norm_beta = store.make_f32(shape1(mel_bins), beta);
    out.fb_norm_gamma_values = gamma;
    out.fb_norm_beta_values = beta;
    out.snr_fb = load_snr_embedding(store, source, "snr_emb_fb");
    out.snr_sb = load_snr_embedding(store, source, "snr_emb_sb");
    out.fb_film = linear_from_source(store, source, "fb_film", 2 * mel_bins, out.snr_fb.proj2.weight.shape.dims[0]);
    out.sb_film = linear_from_source(store, source, "sb_film", 2, out.snr_sb.proj2.weight.shape.dims[0]);
    return out;
}

FbModelWeights load_fb_model_weights(core::BackendWeightStore & store,
                                     const assets::TensorSource & source,
                                     const Config & config) {
    const int64_t mel_bins = config.num_mels;
    const int64_t hidden = config.fb_hidden_size;
    FbModelWeights out;
    out.layer_norm1 = binding::norm_from_source(store, source, "fb_model.layer_norm1", mel_bins);
    out.layer_norm2 = binding::norm_from_source(store, source, "fb_model.layer_norm2", mel_bins);
    out.gru[0] = gru_cell_from_source(store, source, "fb_model.gru_0", mel_bins, hidden);
    out.gru[1] = gru_cell_from_source(store, source, "fb_model.gru_1", hidden, hidden);
    out.fc_output_layer = linear_from_source(store, source, "fb_model.fc_output_layer", mel_bins, hidden);
    return out;
}

ResidualBlockWeights load_residual_block(core::BackendWeightStore & store,
                                         const assets::TensorSource & source,
                                         const std::string & prefix,
                                         int64_t channels,
                                         bool subband) {
    const auto depthwise_shape = source.require_metadata(prefix + ".depthwise1.weight").shape;
    if (depthwise_shape.size() != 3 || depthwise_shape[0] != channels || depthwise_shape[1] != 1 ||
        depthwise_shape[2] <= 0) {
        throw std::runtime_error("GigaEdge Enhance invalid residual depthwise shape: " + prefix);
    }
    ResidualBlockWeights out;
    out.depthwise1 = binding::depthwise_conv1d_from_source(
        store, source, prefix + ".depthwise1", kF32, channels, depthwise_shape[2], false);
    out.depthwise2 = binding::depthwise_conv1d_from_source(
        store, source, prefix + ".depthwise2", kF32, channels, 1, false);
    out.pointwise1 = pointwise_conv_from_source(store, source, prefix + ".pointwise1", channels);
    out.pointwise2 = pointwise_conv_from_source(store, source, prefix + ".pointwise2", channels);
    if (!subband) {
        out.act1 = store.load_f32_tensor(source, prefix + ".act1.weight", {channels});
        out.act2 = store.load_f32_tensor(source, prefix + ".act2.weight", {channels});
    }
    return out;
}

BlenderWeights load_blender_weights(core::BackendWeightStore & store,
                                    const assets::TensorSource & source,
                                    const Config & config) {
    const int64_t mel_bins = config.num_mels;
    const int64_t freqs = config.num_freqs;
    if (config.blend_num_blocks <= 0) {
        throw std::runtime_error("GigaEdge Enhance invalid blender topology");
    }
    BlenderWeights out;
    out.sb_processor = load_residual_block(store, source, "blender.sb_processor.0", mel_bins, true);
    out.blocks.reserve(static_cast<size_t>(config.blend_num_blocks));
    for (int64_t i = 0; i < config.blend_num_blocks; ++i) {
        out.blocks.push_back(load_residual_block(
            store, source, "blender.blocks." + std::to_string(i), 2 * mel_bins, false));
    }
    out.final_conv = {
        store.load_tensor_as_shape(source, "blender.final.weight", kF32,
            std::vector<int64_t>{2 * freqs, mel_bins}, shape3(2 * freqs, mel_bins, 1)),
        store.load_f32_tensor(source, "blender.final.bias", {2 * freqs}),
    };
    return out;
}

GeneratorWeights load_generator_weights(core::BackendWeightStore & store,
                                        const assets::TensorSource & source,
                                        const Config & config) {
    const int64_t mel_bins = config.num_mels;
    const int64_t freqs = config.num_freqs;
    GeneratorWeights out;
    out.mel_analysis = {store.load_f32_tensor(source, "generative.mel_analysis", {mel_bins, freqs}), std::nullopt};
    out.input_projection = linear_from_source(
        store, source, "generative.input_projection", kGeneratorChannels, kGeneratorInputFeatures);
    out.frequency_blocks.reserve(static_cast<size_t>(kGeneratorFrequencyBlocks));
    out.temporal_blocks.reserve(static_cast<size_t>(kGeneratorTemporalBlocks));
    for (int64_t i = 0; i < kGeneratorBlocks; ++i) {
        const auto prefix = "generative.blocks." + std::to_string(i);
        if (i % 2 == 0) {
            GeneratorFrequencyBlockWeights block;
            block.norm = binding::norm_from_source(store, source, prefix + ".norm", kGeneratorChannels);
            block.depthwise = binding::depthwise_conv1d_from_source(
                store, source, prefix + ".depthwise", kF32, kGeneratorChannels, kGeneratorFrequencyKernel, true);
            block.pointwise0 = linear_from_source(store, source, prefix + ".pointwise.0",
                kGeneratorFrequencyChannels, kGeneratorChannels);
            block.pointwise3 = linear_from_source(store, source, prefix + ".pointwise.3",
                kGeneratorChannels, kGeneratorFrequencyChannels);
            out.frequency_blocks.push_back(block);
        } else {
            GeneratorTemporalBlockWeights block;
            block.norm = binding::norm_from_source(store, source, prefix + ".norm", kGeneratorChannels);
            block.gru = gru_cell_from_source(store, source, prefix + ".gru",
                kGeneratorTemporalHidden, kGeneratorTemporalHidden);
            block.proj = linear_from_source(store, source, prefix + ".proj",
                kGeneratorChannels, kGeneratorTemporalHidden);
            out.temporal_blocks.push_back(block);
        }
    }
    out.output_norm = binding::norm_from_source(store, source, "generative.output_norm", kGeneratorChannels);
    out.output_projection = linear_from_source(
        store, source, "generative.output_projection", 2, kGeneratorChannels);
    out.mel_to_linear = linear_from_source(store, source, "generative.mel_to_linear", freqs, mel_bins, false);
    return out;
}

Fast8Weights load_fast8_weights(core::BackendWeightStore & store,
                                const assets::TensorSource & source,
                                const Config & config) {
    const int64_t freqs = config.num_freqs;
    const int64_t features = config.num_mels;
    const int64_t hidden = config.fb_hidden_size;
    Fast8Weights out;
    out.aligner = linear_from_source(store, source, "aligner", features, freqs);
    out.layer_norm1 = binding::norm_from_source(store, source, "fb_model.layer_norm1", features);
    out.layer_norm2 = binding::norm_from_source(store, source, "fb_model.layer_norm2", features);
    out.lstm[0] = lstm_cell_from_source(store, source, "fb_model.lstm_0", features, hidden);
    out.lstm[1] = lstm_cell_from_source(store, source, "fb_model.lstm_1", hidden, hidden);
    out.fc_output_layer = linear_from_source(store, source, "fb_model.fc_output_layer", features, hidden);
    out.convolutions.reserve(config.convolutions.size());
    for (const auto & spec : config.convolutions) {
        if (spec.input_channels <= 0 || spec.output_channels <= 0 || spec.group <= 0 ||
            spec.kernel_size <= 0 || spec.input_channels % spec.group != 0) {
            throw std::runtime_error("GigaEdge Enhance invalid fast8 convolution spec: " + spec.name);
        }
        const int64_t in_per_group = spec.input_channels / spec.group;
        modules::Conv1dWeights conv;
        if (spec.kernel_size == 1) {
            conv.weight = store.load_tensor_as_shape(source, spec.name + ".weight", kF32,
                std::vector<int64_t>{spec.output_channels, in_per_group},
                shape3(spec.output_channels, in_per_group, 1));
        } else {
            conv.weight = store.load_tensor(source, spec.name + ".weight", kF32,
                {spec.output_channels, in_per_group, spec.kernel_size});
        }
        conv.bias = store.load_f32_tensor(source, spec.name + ".bias", {spec.output_channels});
        out.convolutions.push_back(conv);
    }
    return out;
}

}  // namespace

void load_network_weights(core::BackendWeightStore & store,
                          const assets::TensorSource & source,
                          const Config & config,
                          bool rknn_prefix_only,
                          NetworkWeights & weights) {
    if (rknn_prefix_only) {
        if (config.hybrid || config.fast8) {
            throw std::runtime_error("GigaEdge Enhance RKNN supports only the quality48 checkpoint");
        }
        weights.prefix = load_prefix_weights(store, source, config);
        return;
    }
    if (config.fast8) {
        weights.fast8 = load_fast8_weights(store, source, config);
        return;
    }
    weights.prefix = load_prefix_weights(store, source, config);
    weights.fb_model = load_fb_model_weights(store, source, config);
    weights.blender = load_blender_weights(store, source, config);
    if (config.hybrid) {
        weights.generator = load_generator_weights(store, source, config);
    }
}

}  // namespace engine::community_models::gigaedge_enhance
