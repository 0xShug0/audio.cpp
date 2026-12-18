#include "network.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <numeric>

namespace engine::community_models::beat_this {

namespace {
modules::FeedForwardConfig ff_config(int64_t width) {
    return {width, 4 * width, true, modules::GeluApproximation::ExactErf, GGML_PREC_F32};
}

core::TensorValue features(ggml_tensor * x) {
    return core::wrap_tensor(x, core::TensorShape::from_dims({x->ne[2], x->ne[1], x->ne[0]}));
}
}

std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path) {
    auto resources = model_spec::load_resource_bundle_for_family(path, "beat_this");
    const auto config = resources.parse_json("config");
    const auto checkpoint = config.require("checkpoint").as_string();
    if (checkpoint != "small0" && checkpoint != "final0")
        throw std::runtime_error("Unsupported Beat This! checkpoint");
    auto weights = resources.open_tensor_source("weights");
    return std::make_shared<ModelAssets>(ModelAssets{
        std::move(resources), std::move(weights), checkpoint == "small0" ? 128 : 512});
}

Network::Network(const ModelAssets & model, const core::ExecutionContext & execution)
    : store_(execution.backend(), execution.backend_type(), "beat_this.weights", 256 * 1024),
      graph_(execution, {"beat_this", 4 * 1024 * 1024, 4096}) {
    auto load = [&](const std::string & name, std::initializer_list<int64_t> shape) {
        return store_.load_f32_tensor(*model.weights, name, shape).tensor;
    };
    auto bn = [&](const std::string & name, int width) {
        return Affine{load(name + ".scale", {width}), load(name + ".bias", {width})};
    };
    constexpr auto storage = assets::TensorStorageType::F32;
    auto projection = [&](const std::string & name, int in, int out, bool bias = true) {
        return modules::binding::linear_from_source(store_, *model.weights, name, storage, out, in, bias);
    };
    auto transformer = [&](const std::string & attn, const std::string & ff, int width) {
        Block layer;
        layer.attention_norm = load(attn + ".norm.gamma", {width});
        layer.qkv = projection(attn + ".to_qkv", width, 3 * width, false);
        layer.gates = projection(attn + ".to_gates", width, width / 32);
        layer.output = projection(attn + ".to_out.0", width, width, false);
        layer.ff_norm = load(ff + ".net.0.gamma", {width});
        layer.ff = modules::binding::feed_forward_from_source(store_, *model.weights,
            {ff + ".net.1.weight", ff + ".net.1.bias", ff + ".net.4.weight", ff + ".net.4.bias"},
            ff_config(width), storage, execution.backend_type());
        return layer;
    };
    input_norm_ = bn("frontend.stem.bn1d", 128);
    stem_ = {load("frontend.stem.conv2d.weight", {32, 1, 4, 3}), bn("frontend.stem.bn2d", 32)};
    for (int i = 0; i < 3; ++i) {
        const auto prefix = "frontend.blocks." + std::to_string(i);
        const int width = 32 << i;
        frequency_[i] = transformer(prefix + ".partial.attnF", prefix + ".partial.ffF", width);
        time_[i] = transformer(prefix + ".partial.attnT", prefix + ".partial.ffT", width);
        convolutions_[i] = {load(prefix + ".conv2d.weight", {2 * width, width, 2, 3}), bn(prefix + ".norm", 2 * width)};
    }
    frontend_ = projection("frontend.linear", 1024, model.width);
    for (int i = 0; i < 6; ++i) {
        const auto prefix = "transformer_blocks.layers." + std::to_string(i);
        layers_[i] = transformer(prefix + ".0", prefix + ".1", model.width);
    }
    output_norm_ = load("transformer_blocks.norm.gamma", {model.width});
    head_ = projection("task_heads.beat_downbeat_lin", model.width, 2);
    store_.upload();
}

ggml_tensor * Network::linear(Tensor x, const modules::LinearWeights & weights) {
    modules::LinearModule module({x->ne[0], weights.weight.tensor->ne[1], weights.bias.has_value(), GGML_PREC_F32});
    return module.build(graph_.build_context(), features(x), weights).tensor;
}

ggml_tensor * Network::norm(Tensor x, Tensor gamma) {
    return ggml_mul(ctx_, ggml_rms_norm(ctx_, x, 1e-24f), gamma);
}

ggml_tensor * Network::affine(Tensor x, const Affine & weights) {
    return ggml_add(ctx_, ggml_mul(ctx_, x, weights.scale), weights.bias);
}

ggml_tensor * Network::convolution(Tensor x, const Convolution & layer) {
    auto * kernel = layer.kernel;
    const auto stride = kernel->ne[1];
    auto * columns = ggml_im2col(ctx_, kernel, x, 1, stride, 1, 0, 1, 1, true, GGML_TYPE_F32);
    auto * matrix = ggml_reshape_2d(ctx_, kernel, columns->ne[0], kernel->ne[3]);
    auto * patches = ggml_reshape_2d(ctx_, columns, columns->ne[0], columns->ne[1] * columns->ne[2]);
    auto * y = ggml_mul_mat(ctx_, matrix, patches);
    ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    y = ggml_gelu_erf(ctx_, affine(y, layer.norm));
    y = ggml_reshape_3d(ctx_, y, kernel->ne[3], columns->ne[1], columns->ne[2]);
    return ggml_cont(ctx_, ggml_permute(ctx_, y, 0, 2, 1, 3));
}

ggml_tensor * Network::block(Tensor x, const Block & layer) {
    const auto width = x->ne[0], length = x->ne[1], batch = x->ne[2];
    constexpr int head = 32;
    const auto heads = width / head;
    auto & pos = positions_[length];
    if (!pos) {
        pos = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, length);
        ggml_set_input(pos);
    }
    auto * normalized = norm(x, layer.attention_norm);
    auto * qkv = linear(normalized, layer.qkv);
    auto split = [&](int index) {
        auto * part = ggml_view_4d(ctx_, qkv, head, heads, length, batch,
                                  head * sizeof(float), qkv->nb[1], qkv->nb[2], index * width * sizeof(float));
        if (index < 2) part = ggml_rope(ctx_, part, pos, head, GGML_ROPE_TYPE_NORMAL);
        return core::wrap_tensor(ggml_permute(ctx_, part, 0, 2, 1, 3),
                                 core::TensorShape::from_dims({batch, heads, length, head}));
    };
    const auto q = split(0), k = split(1), v = split(2);
    auto & context = graph_.build_context();
    const modules::ScaledDotProductAttentionModule sdpa({head});
    // Vulkan guarantees only 128 MiB per storage buffer. Each query attends to all keys.
    constexpr int64_t score_limit = 128 * 1024 * 1024;
    const int64_t rows = score_limit / (batch * heads * length * sizeof(float));
    core::TensorValue attention;
    if (context.backend_type == core::BackendType::Vulkan && length > rows) {
        for (int64_t first = 0; first < length; first += rows) {
            auto query = modules::SliceModule({2, first, std::min(rows, length - first)}).build(context, q);
            query = core::ensure_backend_addressable_layout(context, query);
            const auto tile = sdpa.build(context, query, k, v);
            attention = attention.valid() ? modules::ConcatModule({1}).build(context, attention, tile) : tile;
        }
    } else {
        attention = sdpa.build(context, q, k, v);
    }
    auto * out = ggml_cont(ctx_, attention.tensor);
    auto * gates = ggml_sigmoid(ctx_, linear(normalized, layer.gates));
    out = ggml_mul(ctx_, out, ggml_reshape_4d(ctx_, gates, 1, heads, length, batch));
    out = ggml_reshape_3d(ctx_, out, width, length, batch);
    x = ggml_add(ctx_, x, linear(out, layer.output));
    auto hidden = features(norm(x, layer.ff_norm));
    auto ff = modules::FeedForwardModule(ff_config(width)).build(context, hidden, layer.ff);
    return ggml_add(ctx_, x, ff.tensor);
}

void Network::build(int frames) {
    frames_ = 0;
    graph_.reset();
    positions_.clear();
    ctx_ = graph_.build_context().ggml;
    input_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, 128, frames);
    ggml_set_input(input_);
    auto * x = ggml_cont(ctx_, ggml_transpose(ctx_, affine(input_, input_norm_)));
    x = convolution(x, stem_);
    for (int i = 0; i < 3; ++i) {
        x = block(x, frequency_[i]);
        x = ggml_cont(ctx_, ggml_permute(ctx_, x, 0, 2, 1, 3));
        x = block(x, time_[i]);
        x = ggml_cont(ctx_, ggml_permute(ctx_, x, 2, 0, 1, 3));
        x = convolution(x, convolutions_[i]);
    }
    x = ggml_cont(ctx_, ggml_transpose(ctx_, x));
    x = linear(ggml_reshape_2d(ctx_, x, 1024, frames), frontend_);
    for (const auto & layer : layers_) x = block(x, layer);
    output_ = linear(norm(x, output_norm_), head_);
    ggml_set_output(output_);
    ggml_build_forward_expand(graph_.graph(), output_);
    graph_.allocate();
    frames_ = frames;
}

std::vector<float> Network::predict(const std::vector<float> & mel) {
    if (mel.empty() || mel.size() % 128 || mel.size() > 1500 * 128)
        throw std::invalid_argument("Invalid Beat This! mel shape");
    const int frames = mel.size() / 128;
    if (frames != frames_) build(frames);
    for (const auto & [length, tensor] : positions_) {
        std::vector<int32_t> indices(length);
        std::iota(indices.begin(), indices.end(), 0);
        ggml_backend_tensor_set(tensor, indices.data(), 0, ggml_nbytes(tensor));
    }
    ggml_backend_tensor_set(input_, mel.data(), 0, ggml_nbytes(input_));
    graph_.compute();
    std::vector<float> logits(2 * frames);
    ggml_backend_tensor_get(output_, logits.data(), 0, ggml_nbytes(output_));
    for (int i = 0; i < frames; ++i) logits[2 * i] += logits[2 * i + 1];
    return logits;
}

}
