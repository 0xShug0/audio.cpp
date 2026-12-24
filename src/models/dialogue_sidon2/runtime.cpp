#include "engine/models/dialogue_sidon2/runtime.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace engine::models::dialogue_sidon2 {
using core::TensorShape;
using core::TensorValue;

struct Runtime::State {
    core::ExecutionContext & execution;
    Config config;
    const int64_t lanes = config.activity_kernels.empty() ? 2 : 1;
    std::shared_ptr<const assets::TensorSource> source;
    core::BackendWeightStore store;
    std::map<std::string, TensorValue> weights;
    modules::Wav2Vec2BertEncoderComponent encoder;
    std::vector<modules::ConvTranspose1dWeights> upsample;
    std::unique_ptr<core::PreparedGraph> graph;
    TensorValue input, output;
    int64_t frames = 0;

    State(std::shared_ptr<const assets::TensorSource> tensors, core::ExecutionContext & context, Config c)
        : execution(context), config(std::move(c)), source(std::move(tensors)),
          store(context.backend(), context.backend_type(), "dialogue_sidon2.decoder.weights", 4 * 1024 * 1024) {
        for (const auto & tensor : source->tensors()) {
            if (tensor.name.rfind("decoder.", 0) == 0 || tensor.name.rfind("readout.", 0) == 0 ||
                tensor.name == "latent_mean" || tensor.name == "latent_scale") {
                if (tensor.name.find(".alpha") != std::string::npos || tensor.name.find(".inv_alpha") != std::string::npos) {
                    auto values = source->require_f32(tensor.name, tensor.shape);
                    const auto shape = TensorShape::from_dims({1, lanes * tensor.shape.at(1), 1});
                    if (lanes == 2) {
                        auto copy = values;
                        values.insert(values.end(), copy.begin(), copy.end());
                    }
                    weights.emplace(tensor.name, store.make_f32(shape, std::move(values)));
                    continue;
                }
                auto storage = assets::TensorStorageType::Native;
                if (tensor.name.size() >= 5 && tensor.name.compare(tensor.name.size() - 5, 5, ".bias") == 0)
                    storage = assets::TensorStorageType::F32;
                const bool transpose = tensor.name.find(".block.1.weight") != std::string::npos &&
                    tensor.name.find(".block.", tensor.name.find(".block.") + 1) == std::string::npos;
                if (transpose) continue;
                if (context.backend_type() == core::BackendType::Cuda &&
                    tensor.shape.size() == 3 && tensor.shape[2] > 1)
                    storage = assets::TensorStorageType::F16;
                weights.emplace(tensor.name, store.load_tensor(*source, tensor.name, storage, tensor.shape));
            }
        }
        const bool prepack = core::uses_ggml_cuda_or_hip_backend(context.backend_type()) ||
            context.backend_type() == core::BackendType::Vulkan || context.backend_type() == core::BackendType::Metal;
        for (size_t stage = 0; stage < config.decoder_rates.size(); ++stage) {
            const auto prefix = "decoder.model." + std::to_string(stage + 1) + ".block.1";
            upsample.push_back(modules::binding::conv_transpose1d_from_named_source(store, *source,
                prefix + ".weight", prefix + ".bias", assets::TensorStorageType::Native, prepack));
        }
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
        const auto linear = [&](TensorValue x, const std::string & name) {
            const auto & w = weights.at(name + ".weight");
            return modules::LinearModule({w.shape.dims[1], w.shape.dims[0], true})
                .build(ctx, x, {w, weights.at(name + ".bias")});
        };
        auto x = linear(next_input, "readout.projection");
        x = modules::GeluModule().build(ctx, linear(x, "readout.head.0"));
        x = linear(x, "readout.head.2");
        x = core::reshape_tensor(ctx, x, TensorShape::from_dims({length, lanes, config.latent}));
        x = modules::TransposeModule({{1, 2, 0, 3}, 3}).build(ctx, x);
        x = modules::MulModule(true).build(ctx, x, weights.at("latent_scale"));
        x = modules::AddModule(false, true).build(ctx, x, weights.at("latent_mean"));
        const auto conv = [&](TensorValue value, const std::string & name, int dilation) {
            const auto & w = weights.at(name + ".weight");
            const auto & d = w.shape.dims;
            if (d[2] == 1) {
                value = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, value);
                auto matrix = core::reshape_tensor(ctx, w, TensorShape::from_dims({d[0], d[1]}));
                value = modules::LinearModule({d[1], d[0], true}).build(ctx, value,
                    {matrix, weights.at(name + ".bias")});
                return modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, value);
            }
            const int padding = int(d[2] / 2) * dilation;
            modules::Conv2dConfig convolution{d[1], d[0], 1, d[2]};
            convolution.padding_width = padding;
            convolution.dilation_width = dilation;
            convolution.implicit_gemm = true;
            const modules::Conv2dModule conv2d(convolution);
            if (conv2d.uses_implicit_gemm(ctx.backend_type, value.type, w.type)) {
                // A height of one preserves the two speaker lanes and the temporal dilation.
                const auto batch = value.shape.dims[0], time = value.shape.dims[2];
                value = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, value),
                    TensorShape::from_dims({batch, d[1], 1, time}));
                auto matrix = core::reshape_tensor(ctx, w, TensorShape::from_dims({d[0], d[1], 1, d[2]}));
                value = conv2d.build(ctx, value, {matrix, weights.at(name + ".bias")});
                return core::reshape_tensor(ctx, value, TensorShape::from_dims({batch, d[0], time}));
            }
            const auto result = modules::Conv1dModule({d[1], d[0], d[2], 1, padding, dilation, false})
                .build(ctx, value, {w, std::nullopt});
            const auto bias = core::reshape_tensor(ctx, weights.at(name + ".bias"), TensorShape::from_dims({1, d[0], 1}));
            return modules::AddModule(false, true).build(ctx, result, bias);
        };
        const auto snake = [&](TensorValue value, const std::string & name) {
            const auto channels = value.shape.dims[1], time = value.shape.dims[2];
            // Speakers are independent lanes. Flatten their batch into channels so the
            // existing two-dimensional CUDA Snake fusion can consume the same math.
            value = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, value),
                TensorShape::from_dims({1, lanes * channels, time}));
            value = modules::Snake1dModule({lanes * channels}).build(ctx, value,
                {weights.at(name + ".alpha"), weights.at(name + ".inv_alpha")});
            return core::reshape_tensor(ctx, value, TensorShape::from_dims({lanes, channels, time}));
        };
        x = conv(x, "decoder.model.0", 1);
        for (size_t stage = 0; stage < config.decoder_rates.size(); ++stage) {
            const auto prefix = "decoder.model." + std::to_string(stage + 1) + ".block.";
            x = snake(x, prefix + "0");
            const auto & w = upsample[stage].weight;
            const auto & d = w.shape.dims;
            const int stride = static_cast<int>(config.decoder_rates[stage]);
            const int padding = (stride + 1) / 2;
            modules::ConvTranspose1dConfig up{d[0], d[1], d[2], stride, padding, 1, true};
            const bool crop = !modules::is_conv_transpose1d_col2im_fast_path_eligible(ctx, up);
            if (crop) up.padding = 0;
            x = modules::ConvTranspose1dModule(up).build(ctx, x, upsample[stage]);
            if (crop) x = modules::SliceModule({2, padding, x.shape.dims[2] - 2 * padding}).build(ctx, x);
            int unit = 2;
            for (int dilation : {1, 3, 9}) {
                const auto block = prefix + std::to_string(unit++) + ".block.";
                auto residual = conv(snake(x, block + "0"), block + "1", dilation);
                residual = conv(snake(residual, block + "2"), block + "3", 1);
                x = modules::AddModule().build(ctx, x, residual);
            }
        }
        const auto final = "decoder.model." + std::to_string(config.decoder_rates.size() + 1);
        x = modules::TanhModule().build(ctx, conv(snake(x, final),
            "decoder.model." + std::to_string(config.decoder_rates.size() + 2), 1));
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
