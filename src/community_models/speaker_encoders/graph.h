#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace engine::community_models::speaker_encoders {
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
    Tensor deviation(Tensor x, Tensor mean, float eps) {
        auto ss = ggml_sum_rows(c, ggml_sqr(c, ggml_sub(c, x, ggml_repeat(c, mean, x))));
        return ggml_sqrt(c, ggml_scale_bias(c, ss, 1.f / (x->ne[0] - 1), eps));
    }
};

struct EncoderGraph {
    Tensor input;
    Tensor output;
    std::vector<float> data;
};

EncoderGraph build_redimnet(Graph graph, const std::vector<float> & mono);
EncoderGraph build_wespeaker(Graph graph, const std::vector<float> & mono);

}  // namespace engine::community_models::speaker_encoders
