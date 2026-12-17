#include "engine/community_models/speaker_encoders/session.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/kaldi_fbank.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include <ggml-cpp.h>
#include <cmath>
#include <cstring>

namespace engine::community_models::speaker_encoders {
namespace {
using Tensor = ggml_tensor *;

struct Assets {
    std::string family;
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> source;
};

struct Weights {
    core::BackendWeightStore store;
    const assets::TensorSource & source;
    std::unordered_map<std::string, Tensor> tensors;
    Weights(core::ExecutionContext & exec, const Assets & model)
        : store(exec.backend(), exec.backend_type(), model.family, 2 << 20), source(*model.source) {}
    Tensor operator()(const std::string & key, std::initializer_list<int64_t> shape) {
        auto & t = tensors[key];
        if (!t) t = store.load_f32_tensor(source, key, shape).tensor;
        return t;
    }
};

// GGML axes are fastest first. Spatial tensors are [time, frequency, channels];
// pointwise linear layers and attention use [channels, positions].
struct Graph {
    ggml_context * c;
    Weights & w;

    Tensor transpose(Tensor x) { return ggml_cont(c, ggml_transpose(c, x)); }
    Tensor swap12(Tensor x) { return ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3)); }
    Tensor add(Tensor x, Tensor y) { return ggml_add(c, x, y); }
    Tensor mul(Tensor x, Tensor y) { return ggml_mul(c, x, y); }
    Tensor relu(Tensor x) { return ggml_relu(c, x); }
    Tensor affine(Tensor x, const std::string & p) {
        return add(mul(x, w(p + ".weight", {x->ne[0]})), w(p + ".bias", {x->ne[0]}));
    }
    Tensor norm(Tensor x, const std::string & p) { return affine(ggml_norm(c, x, 1e-6f), p); }
    Tensor linear(Tensor x, const std::string & p, int out) {
        return add(ggml_mul_mat(c, w(p + ".weight", {out, x->ne[0]}), x), w(p + ".bias", {out}));
    }
    Tensor conv(Tensor x, const std::string & p, int out, int kt = 3, int kf = 3, int stride = 1, int groups = 1) {
        const auto in = x->ne[2] / groups;
        auto kernel = w(p + ".weight", {out, in, kf, kt});
        auto input = ggml_reshape_4d(c, x, x->ne[0], x->ne[1], in, groups);
        // Strided, non-overlapping ReDimNet patches use the group as batch.
        auto col = ggml_im2col(c, kernel, input, groups > 1 ? kt : stride, groups > 1 ? kf : stride,
                               groups > 1 ? 0 : kt / 2, groups > 1 ? 0 : kf / 2, 1, 1, true, GGML_TYPE_F32);
        auto patches = ggml_reshape_3d(c, col, in * kt * kf, col->ne[1] * col->ne[2], groups);
        auto filters = ggml_reshape_3d(c, kernel, in * kt * kf, out / groups, groups);
        auto y = swap12(ggml_mul_mat(c, filters, patches));
        y = ggml_reshape_2d(c, y, out, patches->ne[1]);
        return ggml_reshape_3d(c, transpose(add(y, w(p + ".bias", {out}))), col->ne[1], col->ne[2], out);
    }
    Tensor pointwise(Tensor x, const std::string & p, int out) {
        auto input = transpose(ggml_reshape_2d(c, x, x->ne[0] * x->ne[1], x->ne[2]));
        auto kernel = ggml_reshape_2d(c, w(p + ".weight", {out, x->ne[2], 1, 1}), x->ne[2], out);
        auto y = add(ggml_mul_mat(c, kernel, input), w(p + ".bias", {out}));
        return ggml_reshape_3d(c, transpose(y), x->ne[0], x->ne[1], out);
    }
    Tensor spatial_affine(Tensor x, const std::string & p) {
        auto scale = ggml_reshape_3d(c, w(p + ".weight", {x->ne[2]}), 1, 1, x->ne[2]);
        auto bias = ggml_reshape_3d(c, w(p + ".bias", {x->ne[2]}), 1, 1, x->ne[2]);
        return add(mul(x, scale), bias);
    }
    Tensor depthwise(Tensor x, const std::string & p) {
        auto kernel = w(p + ".weight", {x->ne[2], 1, 3, 3});
        return ggml_conv_2d_dw_direct(c, kernel, x, 1, 1, 1, 1, 1, 1);
    }
    Tensor deviation(Tensor x, Tensor mean, float eps) {
        auto ss = ggml_sum_rows(c, ggml_sqr(c, ggml_sub(c, x, ggml_repeat(c, mean, x))));
        return ggml_sqrt(c, ggml_scale_bias(c, ss, 1.f / (x->ne[0] - 1), eps));
    }
    Tensor wespeaker(Tensor features) {
        auto x = relu(conv(transpose(features), "stem", 32));
        int channels = 32;
        int stage_index = 0;
        for (int blocks : {3, 4, 6, 3}) {
            const auto p = "s" + std::to_string(stage_index++) + ".";
            for (int i = 0; i < blocks; ++i) {
                const auto b = p + "b" + std::to_string(i) + ".";
                bool down = i == 0 && channels > 32;
                auto y = relu(conv(x, b + "conv1", channels, 3, 3, down ? 2 : 1));
                y = conv(y, b + "conv2", channels);
                if (down) x = conv(x, b + "shortcut", channels, 1, 1, 2);
                x = relu(add(x, y));
            }
            channels *= 2;
        }
        x = ggml_reshape_2d(c, x, x->ne[0], 2560);
        auto mean = ggml_mean(c, x);
        auto stats = ggml_concat(c, mean, deviation(x, mean, 0), 1);
        return linear(ggml_reshape_1d(c, stats, 5120), "head", 256);
    }
    Tensor frontend(Tensor frames) {
        auto spectrum = [&](const std::string & name) {
            return ggml_sqr(
                c, ggml_mul_mat(c, ggml_reshape_2d(c, w(name + ".weight", {256, 1, 400}), 400, 256), frames));
        };
        auto power = ggml_clamp(c, add(spectrum("real"), spectrum("imag")), 1e-8f, 1e8f);
        auto mel = ggml_mul_mat(c, w("mel.weight", {72, 256}), power);
        auto logmel = transpose(ggml_log(c, ggml_scale_bias(c, ggml_clamp(c, mel, 1e-8f, 1e8f), 1, 1e-8f)));
        auto centered = ggml_sub(c, logmel, ggml_repeat(c, ggml_mean(c, logmel), logmel));
        // Center before cropping to the multiple of four required by the time strides.
        const auto t = frames->ne[1] / 4 * 4;
        auto x = conv(ggml_cont(c, ggml_view_2d(c, centered, t, 72, centered->nb[1], 0)), "stem", 64);
        x = norm(transpose(ggml_reshape_2d(c, x, t * 72, 64)), "norm");
        return ggml_reshape_2d(c, swap12(ggml_reshape_3d(c, transpose(x), t, 72, 64)), t, 4608);
    }
    Tensor attention(Tensor x, const std::string & p, int dim) {
        const auto t = x->ne[1];
        const int d = dim / 4;
        auto heads = [&](const std::string & name) {
            return swap12(ggml_reshape_3d(c, linear(x, p + name, dim), d, 4, t));
        };
        auto q = ggml_scale(c, heads("q"), 1.f / std::sqrt(float(d)));
        auto scores = ggml_soft_max(c, ggml_mul_mat(c, heads("k"), q));
        auto context = ggml_mul_mat(c, transpose(heads("v")), scores);
        auto merged = ggml_reshape_2d(c, swap12(context), dim, t);
        x = norm(add(x, linear(merged, p + "out", dim)), p + "attn_norm");
        auto ff = ggml_gelu(c, linear(x, p + "fc1", dim));
        return norm(add(x, linear(ff, p + "fc2", dim)), p + "ff_norm");
    }
    Tensor temporal(Tensor x, const std::string & p, int dim) {
        auto y = norm(linear(transpose(x), p + "reduce", dim), p + "norm");
        int j = 0;
        for (int k : {7, 19, 31, 59}) {
            const auto b = p + "t" + std::to_string(j++) + ".";
            auto kernel = ggml_reshape_4d(c, w(b + "dw.weight", {dim, 1, k}), k, 1, 1, dim);
            auto input = ggml_reshape_3d(c, transpose(y), x->ne[0], 1, dim);
            auto dw = ggml_conv_2d_dw_direct(c, kernel, input, 1, 1, k / 2, 0, 1, 1);
            auto z = add(transpose(ggml_reshape_2d(c, dw, x->ne[0], dim)), w(b + "dw.bias", {dim}));
            y = add(y, linear(ggml_gelu_erf(c, affine(z, b + "bn")), b + "pw", dim));
        }
        return add(x, transpose(linear(attention(y, p, dim), p + "expand", 4608)));
    }
    Tensor pool(Tensor x) {
        x = ggml_reshape_2d(c, x, x->ne[0], 2016);
        auto mean = ggml_mean(c, x);
        auto stddev = deviation(x, mean, 1e-7f);
        auto all = ggml_concat(c, ggml_concat(c, x, ggml_repeat(c, mean, x), 1), ggml_repeat(c, stddev, x), 1);
        auto h = ggml_tanh(c, linear(transpose(all), "pool1", 128));
        auto alpha = ggml_soft_max(c, transpose(linear(h, "pool2", 2016)));
        auto mu = ggml_sum_rows(c, mul(x, alpha));
        auto second = ggml_sum_rows(c, mul(ggml_sqr(c, x), alpha));
        auto sigma = ggml_sqrt(c, ggml_clamp(c, ggml_sub(c, second, ggml_sqr(c, mu)), 1e-7f, INFINITY));
        auto stats = ggml_reshape_1d(c, ggml_concat(c, mu, sigma, 1), 4032);
        return linear(affine(stats, "pool_norm"), "head", 192);
    }
    Tensor redimnet(Tensor frames) {
        struct Stage {
            int channels, groups, kt, kf, width, blocks, dim;
        };
        static constexpr Stage stages[] = {{64, 64, 1, 1, 192, 3, 72},   {64, 64, 1, 2, 256, 4, 72},
                                           {128, 128, 2, 1, 256, 5, 96}, {128, 128, 2, 2, 256, 5, 96},
                                           {256, 64, 4, 1, 192, 4, 144}, {256, 256, 4, 2, 256, 3, 192}};
        std::vector<Tensor> skips{frontend(frames)};
        const auto t = skips.front()->ne[0];
        // Every stage reinterprets the same 4608 features as frequency x channels.
        for (int i = 0; i <= 6; ++i) {
            const auto p = "s" + std::to_string(i) + ".";
            Tensor mix = nullptr;
            for (int j = 0; j <= i; ++j) {
                auto weight = ggml_reshape_2d(c, w(p + "mix" + std::to_string(j), {4608}), 1, 4608);
                auto z = mul(skips[j], weight);
                mix = mix ? add(mix, z) : z;
            }
            if (i == 6) return pool(pointwise(swap12(ggml_reshape_3d(c, mix, t, 512, 9)), "final", 224));
            const auto & s = stages[i];
            auto x = swap12(ggml_reshape_3d(c, mix, t, s.channels, 4608 / s.channels));
            x = conv(x, p + "down", s.width, s.kt, s.kf, 1, s.groups);
            for (int j = 0; j < s.blocks; ++j) {
                const auto b = p + "b" + std::to_string(j) + ".";
                auto y = relu(pointwise(depthwise(x, b + "dw1"), b + "pw1", s.width));
                y = depthwise(spatial_affine(y, b + "bn"), b + "dw2");
                x = relu(add(x, pointwise(y, b + "pw2", s.width)));
            }
            if (i != 3) x = pointwise(x, p + "project", 4608 / x->ne[1]);
            auto z = temporal(ggml_reshape_2d(c, swap12(x), t / s.kt, 4608), p, s.dim);
            skips.push_back(s.kt == 1 ? z : ggml_interpolate(c, z, t, 4608, 1, 1, GGML_SCALE_MODE_NEAREST));
        }
        throw std::logic_error("missing ReDimNet pooling stage");
    }
};

std::vector<float> fbank(const std::vector<float> & mono) {
    audio::KaldiFbankOptions options;
    options.lfr_m = options.lfr_n = 1;
    options.upscale_samples = true;
    auto f = audio::extract_kaldi_fbank(mono, options);
    for (int col = 0; col < 80; ++col) {
        double sum = 0;
        for (int i = 0; i < f.frames; ++i)
            sum += f.values[i * 80 + col];
        for (int i = 0; i < f.frames; ++i)
            f.values[i * 80 + col] -= float(sum / f.frames);
    }
    return std::move(f.values);
}

// Reflect one sample for pre-emphasis, then zero-pad both ends by 80.
std::vector<float> frame_audio(const std::vector<float> & mono, const assets::TensorSource & source) {
    auto kernel = source.require_f32("pre.weight", {1, 1, 2});
    std::vector<float> padded(mono.size() + 160);
    for (size_t i = 0; i < mono.size(); ++i)
        padded[i + 80] = kernel[0] * mono[i ? i - 1 : 1] + kernel[1] * mono[i];
    const auto n = (padded.size() - 400) / 160 + 1;
    std::vector<float> frames(n * 400);
    for (size_t i = 0; i < n; ++i)
        std::copy_n(padded.data() + i * 160, 400, frames.data() + i * 400);
    return frames;
}

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
    std::shared_ptr<const Assets> model_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<Weights> weights_;
    ggml_gallocr_ptr allocator_;

  public:
    Session(const runtime::SessionOptions & options, std::shared_ptr<const Assets> model,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), model_(std::move(model)), contract_(std::move(contract)),
          allocator_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution_context().backend()))) {}
    std::string family() const override { return model_->family; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::SpeakerRecognition; }
    runtime::RunMode run_mode() const override { return runtime::RunMode::Offline; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_,
                                                      family());
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("speaker embedding");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_,
                                                      family());
        if (!request.audio_input) throw std::invalid_argument("speaker embedding requires audio");
        const auto & audio = *request.audio_input;
        if (audio.channels <= 0 || audio.sample_rate <= 0 || audio.samples.empty() ||
            audio.samples.size() % audio.channels)
            throw std::invalid_argument("invalid speaker audio");
        const auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
            audio.samples, audio.sample_rate, audio.channels, 16000);
        if (mono.size() < 2000 || mono.size() > 480000)
            throw std::invalid_argument("speaker embeddings require a 0.125 to 30 second clip");
        const bool redim = family() == "redimnet";
        auto data = redim ? frame_audio(mono, *model_->source) : fbank(mono);
        auto & exec = execution_context();
        ggml_context_ptr ctx(ggml_init({8 << 20, nullptr, true}));
        auto c = ctx.get();
        const int width = redim ? 400 : 80;
        auto input = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, data.size() / width);
        ggml_set_input(input);
        auto fresh = weights_ ? nullptr : std::make_unique<Weights>(exec, *model_);
        Graph graph{c, fresh ? *fresh : *weights_};
        auto out = redim ? graph.redimnet(input) : graph.wespeaker(input);
        if (fresh) {
            fresh->store.upload();
            weights_ = std::move(fresh);
        }
        auto gf = ggml_new_graph_custom(c, 8192, false);
        ggml_build_forward_expand(gf, out);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            auto node = ggml_graph_node(gf, i);
            if (!ggml_backend_supports_op(exec.backend(), node))
                throw std::runtime_error(family() + " backend does not support " + ggml_op_name(node->op));
        }
        if (!ggml_gallocr_alloc_graph(allocator_.get(), gf))
            throw std::runtime_error("speaker graph allocation failed");
        ggml_backend_tensor_set(input, data.data(), 0, data.size() * sizeof(float));
        if (core::compute_backend_graph(exec.backend(), gf) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("speaker graph execution failed");
        std::vector<float> embedding(ggml_nelements(out));
        ggml_backend_tensor_get(out, embedding.data(), 0, ggml_nbytes(out));
        double sum = 0;
        for (float v : embedding)
            sum += double(v) * v;
        if (!(sum > 0) || !std::isfinite(sum)) throw std::runtime_error("invalid speaker embedding");
        const float scale = 1.f / std::sqrt(sum);
        for (auto & v : embedding)
            v *= scale;
        std::vector<std::byte> bytes(ggml_nbytes(out));
        std::memcpy(bytes.data(), embedding.data(), bytes.size());
        runtime::TaskResult result;
        result.output_artifacts.push_back(runtime::make_voice_artifact(
            runtime::ArtifactKind::SpeakerEmbedding, "speaker_embedding", std::move(bytes),
            {{"source_family", family()},
             {"embedding_dim", std::to_string(embedding.size())},
             {"normalization", "l2"},
             {"extension", "f32"},
             {"mime", "application/octet-stream"}}));
        return result;
    }
};

std::shared_ptr<runtime::IVoiceModelLoader> loader(const std::string & family) {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = family;
    config.load_assets = [family](const std::filesystem::path & path) {
        auto m = std::make_shared<Assets>();
        m->family = family;
        m->resources = model_spec::load_resource_bundle_for_family(path, family);
        m->source = m->resources.open_tensor_source("weights");
        return m;
    };
    config.create_session = [family](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                                     std::shared_ptr<const Assets> m,
                                     std::shared_ptr<const model_spec::ModelContract> contract) {
        if (task.task != runtime::VoiceTaskKind::SpeakerRecognition || task.mode != runtime::RunMode::Offline)
            throw std::invalid_argument(family + " supports offline speaker embeddings only");
        runtime::validate_spec_backed_session_options(options, *contract, family, family);
        return std::make_unique<Session>(options, std::move(m), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
} // namespace
std::shared_ptr<runtime::IVoiceModelLoader> make_redimnet_loader() {
    return loader("redimnet");
}
std::shared_ptr<runtime::IVoiceModelLoader> make_wespeaker_loader() {
    return loader("wespeaker");
}
} // namespace engine::community_models::speaker_encoders
