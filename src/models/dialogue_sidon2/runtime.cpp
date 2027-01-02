#include "engine/models/dialogue_sidon2/runtime.h"
#include "engine/framework/codecs/dac_autoencoder_runtime.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::models::dialogue_sidon2 {
using core::TensorShape;
using core::TensorValue;

namespace {
codecs::DacAutoencoderConfig decoder_config(const Config & model, int64_t lanes) {
    codecs::DacAutoencoderConfig config;
    config.latent_dim = model.latent;
    config.decoder_dim = 1536;
    config.decoder_rates = model.decoder_rates;
    config.output_sample_rate = 24000;
    config.padding = codecs::DacPadding::SymmetricCrop;
    config.reciprocal_snake = true;
    config.decoder_batch = lanes;
    return config;
}

codecs::DacAutoencoderOptions decoder_options(core::BackendType backend) {
    codecs::DacAutoencoderOptions options;
    options.trace_name = "dialogue_sidon2";
    options.pointwise_as_linear = true;
    options.decoder_conv = codecs::DacConvImpl::ImplicitGemm;
    options.prepack_col2im = core::uses_ggml_cuda_or_hip_backend(backend) ||
        backend == core::BackendType::Vulkan || backend == core::BackendType::Metal;
    if (backend == core::BackendType::Cuda)
        options.temporal_weight_storage = assets::TensorStorageType::F16;
    return options;
}
} // namespace

struct Runtime::State {
    core::ExecutionContext & execution;
    Config config;
    const int64_t lanes = config.activity_kernels.empty() ? 2 : 1;
    std::shared_ptr<const assets::TensorSource> source;
    core::BackendWeightStore store;
    modules::LinearWeights projection, head_in, head_out;
    TensorValue scale, mean;
    modules::Wav2Vec2BertEncoderComponent encoder;
    codecs::DacAutoencoderRuntime decoder;
    std::unique_ptr<core::PreparedGraph> graph;
    TensorValue input, output;
    int64_t frames = 0;

    State(std::shared_ptr<const assets::TensorSource> tensors, core::ExecutionContext & context, Config c)
        : execution(context), config(std::move(c)), source(std::move(tensors)),
          store(context.backend(), context.backend_type(), "dialogue_sidon2.readout", 4 * 1024 * 1024),
          decoder(*source, context, decoder_config(config, lanes), decoder_options(context.backend_type())) {
        using namespace modules::binding;
        constexpr auto native = assets::TensorStorageType::Native;
        projection = linear_from_named_source(store, *source, "readout.projection.weight", "readout.projection.bias", native);
        head_in = linear_from_named_source(store, *source, "readout.head.0.weight", "readout.head.0.bias", native);
        head_out = linear_from_named_source(store, *source, "readout.head.2.weight", "readout.head.2.bias", native);
        scale = tensor_from_named_source(store, *source, "latent_scale", native);
        mean = tensor_from_named_source(store, *source, "latent_mean", native);
        store.upload();
        modules::Wav2Vec2BertEncoderConfig ec;
        ec.hidden_size = config.hidden;
        ec.intermediate_size = config.intermediate;
        ec.num_attention_heads = config.heads;
        ec.num_hidden_layers = ec.output_hidden_layer = config.layers;
        ec.apply_semantic_normalization = false;
        ec.mask_padded_frames = false;
        ec.project_relative_keys_first = true;
        ec.pointwise_conv_as_linear = true;
        ec.projection_precision = GGML_PREC_DEFAULT;
        if (context.backend_type() == core::BackendType::Cuda) {
            ec.relative_bias_layout = modules::Wav2Vec2BertRelativeBiasLayout::Shifted;
            ec.shifted_attention = config.cuda_attention;
        }
        modules::Wav2Vec2BertEncoderWeightBinding binding;
        binding.activity_kernels = config.activity_kernels;
        binding.matmul_storage_type = assets::TensorStorageType::Native;
        binding.conv_storage_type = assets::TensorStorageType::Native;
        encoder = modules::Wav2Vec2BertEncoderComponent::load_from_tensor_source(
            source, nullptr, execution, 16 * 1024 * 1024, (ec.shifted_attention ? 24 : 8) * 1024 * 1024, ec, binding);
    }

    void prepare(int64_t length) {
        if (graph && frames == length) return;
        graph.reset();
        auto next = std::make_unique<core::PreparedGraph>(execution,
            core::PreparedGraphConfig{"dialogue_sidon2.decoder", 8 * 1024 * 1024, 8192});
        auto & ctx = next->build_context();
        auto next_input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, length, config.hidden}));
        ggml_set_input(next_input.tensor);
        const auto linear = [&](TensorValue x, const modules::LinearWeights & weights) {
            const auto & dims = weights.weight.shape.dims;
            return modules::LinearModule({dims[1], dims[0], true}).build(ctx, x, weights);
        };
        auto x = linear(next_input, projection);
        x = modules::GeluModule().build(ctx, linear(x, head_in));
        x = linear(x, head_out);
        x = core::reshape_tensor(ctx, x, TensorShape::from_dims({length, lanes, config.latent}));
        x = modules::TransposeModule({{1, 2, 0, 3}, 3}).build(ctx, x);
        x = modules::MulModule(true).build(ctx, x, scale);
        x = modules::AddModule(false, true).build(ctx, x, mean);
        x = decoder.build_decoder(ctx, x);
        ggml_set_output(x.tensor);
        ggml_build_forward_expand(next->graph(), x.tensor);
        next->allocate();
        input = next_input; output = x; frames = length; graph = std::move(next);
    }
};

Runtime::Runtime(std::shared_ptr<const assets::TensorSource> source, core::ExecutionContext & execution, Config config)
    : state_(std::make_unique<State>(std::move(source), execution, std::move(config))) {}
Runtime::~Runtime() = default;

std::array<std::vector<float>, 2> Runtime::separate(const std::vector<float> & audio24) {
    auto & s = *state_;
    modules::Wav2Vec2BertEncoderInput input;
    debug::timing_log_scalar("dialogue_sidon2.frontend.ms", debug::measure_ms([&] { input = extract_features(audio24, s.execution.config().threads); }));
    modules::Wav2Vec2BertEncoderOutput encoded;
    debug::timing_log_scalar("dialogue_sidon2.encoder.ms", debug::measure_ms([&] { s.encoder.prepare(input.frames); encoded = s.encoder.encode(input); }));
    return decode(encoded, audio24.size());
}

std::vector<float> Runtime::restore(const modules::Wav2Vec2BertEncoderInput & input, size_t samples) {
    auto & s = *state_;
    if (s.config.activity_kernels.empty()) throw std::logic_error("restore requires a conditioned checkpoint");
    s.encoder.prepare(input.frames);
    const auto encoded = s.encoder.encode(input);
    // Bound the DAC activation buffers independently of the transformer window.
    // 16 frames of real context on either side cover the convolutional receptive field.
    constexpr int64_t block = 256, margin = 16, hop = 480;
    if (encoded.frames <= block) return std::move(decode(encoded, samples)[0]);
    std::vector<float> result;
    result.reserve(samples);
    modules::Wav2Vec2BertEncoderOutput slice;
    slice.frames = block;
    slice.dims = encoded.dims;
    for (int64_t cursor = 0; cursor < encoded.frames;) {
        const auto start = std::clamp(cursor - margin, int64_t{0}, encoded.frames - block);
        const auto end = start + block == encoded.frames ? encoded.frames : start + block - margin;
        const auto begin = encoded.values.begin() + start * slice.dims;
        slice.values.assign(begin, begin + block * slice.dims);
        auto audio = decode(slice, block * hop);
        result.insert(result.end(), audio[0].begin() + (cursor - start) * hop, audio[0].begin() + (end - start) * hop);
        cursor = end;
    }
    result.resize(samples);
    return result;
}

std::array<std::vector<float>, 2> Runtime::decode(const modules::Wav2Vec2BertEncoderOutput & encoded, size_t samples) {
    auto & s = *state_;
    if (encoded.frames <= 0 || encoded.dims != s.config.hidden ||
        encoded.values.size() != static_cast<size_t>(encoded.frames * encoded.dims) || samples == 0)
        throw std::invalid_argument("DialogueSidon2 decoder requires valid encoder frames and output length");
    std::vector<float> values;
    debug::timing_log_scalar("dialogue_sidon2.decoder.ms", debug::measure_ms([&] {
        s.prepare(encoded.frames);
        core::write_tensor_f32(s.input, encoded.values);
        s.graph->compute();
        values = core::read_tensor_f32(s.output.tensor);
    }));
    const size_t count = values.size() / s.lanes;
    if (std::abs(static_cast<int64_t>(count) - static_cast<int64_t>(samples)) > 480)
        throw std::runtime_error("DialogueSidon2 decoder frame count disagrees with audio duration");
    std::array<std::vector<float>, 2> result;
    for (size_t speaker = 0; speaker < static_cast<size_t>(s.lanes); ++speaker) {
        const size_t copied = std::min(count, samples);
        result[speaker].assign(values.begin() + speaker * count, values.begin() + speaker * count + copied);
        result[speaker].resize(samples, 0.f);
        for (float value : result[speaker])
            if (!std::isfinite(value)) throw std::runtime_error("DialogueSidon2 produced non-finite audio");
    }
    return result;
}
} // namespace engine::models::dialogue_sidon2
