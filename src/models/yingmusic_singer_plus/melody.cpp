#include "engine/models/yingmusic_singer_plus/melody.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/modules/conformer_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::models::yingmusic_singer_plus {
namespace {
using core::TensorValue;
using core::TensorShape;
struct Block {
    std::array<modules::NormWeights, 5> norms;
    std::array<modules::FeedForwardWeights, 2> feed_forward;
    modules::LinearWeights query, kv, output;
    modules::ConformerConvModuleWeights conv;
};
struct Pair { std::array<Block, 2> streams; std::array<modules::LinearWeights, 2> gates; };
}

class MelodyEncoder::Impl {
public:
    Impl(core::ExecutionContext & execution, const assets::TensorSource & source, assets::TensorStorageType storage)
        : execution_(execution), store_(execution.backend(), execution.backend_type(), "yingmusic_singer_plus.melody.weights", 4 * 1024 * 1024) {
        const std::string root = "midi_teacher.midi_conform.";
        mel_bank_ = {source.require_f32("melody_spectrogram_extract.mel_basis", {80, 1025}), {80, 1025}};
        auto linear = [&](const std::string & name, int64_t out, int64_t in, bool bias = true) {
            return modules::binding::linear_from_source(store_, source, name, storage, out, in, bias);
        };
        auto load = [&](const std::string & name) {
            Block b;
            for (size_t i = 0; i < b.norms.size(); ++i) {
                auto n = name + ".norm" + std::to_string(i + 1);
                b.norms[i] = {store_.load_f32_tensor(source, n + ".weight", {512}),
                              store_.load_f32_tensor(source, n + ".bias", {512})};
            }
            for (size_t i = 0; i < b.feed_forward.size(); ++i) {
                auto n = name + ".ffn" + std::to_string(i + 1);
                auto first = linear(n + ".ln1", 2048, 512), second = linear(n + ".ln2", 512, 2048);
                b.feed_forward[i] = {first.weight, first.bias, second.weight, second.bias};
            }
            b.query = linear(name + ".att.to_q", 512, 512, false);
            b.kv = linear(name + ".att.to_kv", 1024, 512, false);
            b.output = linear(name + ".att.to_out.0", 512, 512);
            b.conv.norm = b.norms[2];
            auto pointwise = [&](const std::string & n, int64_t out, int64_t in) {
                return modules::LinearWeights{store_.load_tensor_as_shape(source, n + ".weight", storage,
                    {out, in, 1}, TensorShape::from_dims({out, in})), store_.load_f32_tensor(source, n + ".bias", {out})};
            };
            b.conv.pointwise_in = pointwise(name + ".conv.pointwise_conv1", 1024, 512);
            b.conv.pointwise_out = pointwise(name + ".conv.pointwise_conv2", 512, 512);
            b.conv.depthwise = {store_.load_tensor(source, name + ".conv.depthwise_conv.weight", storage, {512, 1, 31}),
                                store_.load_f32_tensor(source, name + ".conv.depthwise_conv.bias", {512})};
            b.conv.depthwise_norm = modules::binding::batch_norm_eval_from_source(store_, source,
                name + ".conv.norm", 512, 1e-5f);
            return b;
        };
        input_[0] = linear(root + "inln", 512, 80);
        input_[1] = linear(root + "inln1", 512, 80);
        for (size_t i = 0; i < 8; ++i) {
            const auto p = root + "cf_lay." + std::to_string(i);
            Pair pair;
            for (size_t stream = 0; stream < 2; ++stream) {
                pair.streams[stream] = load(p + ".att" + std::to_string(stream + 1));
                pair.gates[stream] = linear(p + ".glu" + std::to_string(stream + 1) + ".0", 1024, 512);
            }
            layers_.push_back(std::move(pair));
        }
        final_ = load(root + "att1");
        output_projection_ = linear(root + "outln", 128, 512);
        store_.upload();
    }

    TensorValue block(core::ModuleBuildContext & ctx, TensorValue x, const Block & w) {
        const modules::LayerNormModule norm({512, 1e-5f, true, true});
        modules::FeedForwardConfig ff;
        ff.hidden_size = 512; ff.intermediate_size = 2048; ff.activation = modules::FeedForwardActivation::Silu;
        auto y = modules::FeedForwardModule(ff).build(ctx, norm.build(ctx, x, w.norms[0]), w.feed_forward[0]);
        x = modules::AddModule().build(ctx, x, modules::ScaleBiasModule({0.5f, 0}).build(ctx, y));
        y = norm.build(ctx, x, w.norms[1]);
        auto q = modules::LinearModule({512, 512, false}).build(ctx, y, w.query);
        auto kv = modules::LinearModule({512, 1024, false}).build(ctx, y, w.kv);
        auto heads = [&](TensorValue v) {
            v = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, v), TensorShape::from_dims({1, frames_, 8, 64}));
            return modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, v);
        };
        auto k = modules::SliceModule({2, 0, 512}).build(ctx, kv);
        auto v = modules::SliceModule({2, 512, 512}).build(ctx, kv);
        const auto lowering = execution_.backend_type() == core::BackendType::Cpu
            ? modules::ScaledDotProductAttentionLowering::Explicit : modules::ScaledDotProductAttentionLowering::Flash;
        y = modules::ScaledDotProductAttentionModule({64, lowering, GGML_PREC_F32}).build(ctx, heads(q), heads(k), heads(v));
        y = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, y), TensorShape::from_dims({1, frames_, 512}));
        y = modules::LinearModule({512, 512, true}).build(ctx, y, w.output);
        x = modules::AddModule().build(ctx, x, y);
        y = modules::ConformerConvModule({512, 31, true, 1e-5f, 0, true}).build(ctx, x, w.conv);
        x = modules::AddModule().build(ctx, x, y);
        y = modules::FeedForwardModule(ff).build(ctx, norm.build(ctx, x, w.norms[3]), w.feed_forward[1]);
        x = modules::AddModule().build(ctx, x, modules::ScaleBiasModule({0.5f, 0}).build(ctx, y));
        return norm.build(ctx, x, w.norms[4]);
    }

    std::vector<float> encode_audio(const std::vector<float> & reference,
        const std::vector<float> & melody, size_t threads) {
        const audio::STFTConfig config{2048, 512, 2048, true, audio::STFTPadMode::Reflect,
                                      audio::STFTFamily::PeriodicF32};
        const auto & window = audio::get_cached_stft_window(config);
        std::vector<float> features;
        int64_t total_frames = 0;
        for (const auto * waveform : {&reference, &melody}) {
            const auto magnitude = audio::STFT().compute_magnitude(*waveform, window, 1,
                static_cast<int64_t>(waveform->size()), config, threads);
            const auto frames = magnitude.shape[2];
            const auto mel = audio::MelFilterbank().compute_custom(magnitude.values, 1, 1025, frames, mel_bank_);
            const auto offset = features.size();
            features.resize(offset + static_cast<size_t>(frames * 80));
            for (int64_t t = 0; t < frames; ++t) for (int64_t m = 0; m < 80; ++m)
                features[offset + static_cast<size_t>(t * 80 + m)] =
                    std::log(std::max(mel.values[static_cast<size_t>(m * frames + t)], 1e-5f));
            total_frames += frames;
        }
        return encode(features, total_frames);
    }

    std::vector<float> encode(const std::vector<float> & features, int64_t frames) {
        if (frames <= 0 || features.size() != static_cast<size_t>(frames * 80))
            throw std::invalid_argument("YingMusic melody features must be T,80");
        if (!graph_ || frames != frames_) {
            frames_ = frames;
            graph_ = std::make_unique<core::PreparedGraph>(execution_, core::PreparedGraphConfig{
                "yingmusic_singer_plus.melody", 32 * 1024 * 1024, 32768, 0});
            auto & ctx = graph_->build_context();
            input_tensor_ = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, frames, 80}));
            ggml_set_input(input_tensor_.tensor);
            auto x = modules::LinearModule({80, 512, true}).build(ctx, input_tensor_, input_[0]);
            auto boundary = modules::LinearModule({80, 512, true}).build(ctx, input_tensor_, input_[1]);
            for (const auto & layer : layers_) {
                x = block(ctx, x, layer.streams[0]);
                boundary = block(ctx, boundary, layer.streams[1]);
                auto a = modules::GLUModule({true}).build(ctx, modules::LinearModule({512, 1024, true}).build(ctx, x, layer.gates[0]));
                auto b = modules::GLUModule({true}).build(ctx, modules::LinearModule({512, 1024, true}).build(ctx, boundary, layer.gates[1]));
                x = modules::AddModule().build(ctx, x, b);
                boundary = modules::AddModule().build(ctx, boundary, a);
            }
            x = block(ctx, x, final_);
            output_tensor_ = modules::LinearModule({512, 128, true}).build(ctx, x, output_projection_);
            ggml_set_output(output_tensor_.tensor);
            ggml_build_forward_expand(graph_->graph(), output_tensor_.tensor);
            graph_->allocate();
        }
        core::write_tensor_f32(input_tensor_, features);
        graph_->compute();
        return core::read_tensor_f32(output_tensor_.tensor);
    }
private:
    core::ExecutionContext & execution_;
    audio::AudioTensor mel_bank_;
    core::BackendWeightStore store_;
    std::array<modules::LinearWeights, 2> input_;
    std::vector<Pair> layers_;
    Block final_;
    modules::LinearWeights output_projection_;
    std::unique_ptr<core::PreparedGraph> graph_;
    TensorValue input_tensor_, output_tensor_;
    int64_t frames_ = 0;
};
MelodyEncoder::MelodyEncoder(core::ExecutionContext & execution, const assets::TensorSource & source,
    assets::TensorStorageType storage) : impl_(std::make_unique<Impl>(execution, source, storage)) {}
MelodyEncoder::~MelodyEncoder() = default;
std::vector<float> MelodyEncoder::encode(const std::vector<float> & features, int64_t frames) {
    return impl_->encode(features, frames);
}
std::vector<float> MelodyEncoder::encode_audio(const std::vector<float> & reference,
    const std::vector<float> & melody, size_t threads) {
    return impl_->encode_audio(reference, melody, threads);
}
} // namespace engine::models::yingmusic_singer_plus
