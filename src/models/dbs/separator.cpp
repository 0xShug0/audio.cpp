#include "engine/models/dbs/graph.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include <cmath>
#include <string>
#include <vector>

namespace engine::models::dbs {
namespace {
ggml_tensor * resize(core::ModuleBuildContext & ctx, ggml_tensor * x, int64_t size) {
    return modules::Interpolate1dModule({size, modules::Interpolate1dMode::Nearest})
        .build(ctx, core::wrap_tensor(x, core::TensorShape::from_dims({x->ne[2], x->ne[1], x->ne[0]}))).tensor;
}
}

ggml_tensor * GraphBuilder::separate_bsrnn(ggml_tensor * x, const Config & c, ggml_tensor * mask) const {
    x = ggml_mul(g, x, mask);
    for (int64_t layer = 0; layer < c.depth; ++layer) {
        for (int axis = 0; axis < 2; ++axis) {
            if (axis) x = permute(x, 2, 1, 0);
            else {
                // Time sequences are independent across bands. Omit unused slots;
                // their outputs are discarded by the mask before band recurrence.
                ggml_tensor * active = nullptr;
                int64_t offset = 0;
                for (const auto & region : c.regions) {
                    auto * part = ggml_cont(g, slice(x, 2, offset, region.tokens));
                    active = active ? ggml_concat(g, active, part, 2) : part;
                    offset += region.slots;
                }
                x = active;
            }
            const auto p = "separator.layers." + std::to_string(layer) + "." + std::to_string(axis);
            auto * y = channel_norm(x, p + ".norm");
            y = bilstm(permute(y, 1, 0, 2), p + ".rnn");
            y = pointwise(permute(y, 1, 0, 2), p + ".to_out.0");
            x = ggml_add(g, x, y);
            if (axis) x = permute(x, 2, 1, 0);
            else {
                ggml_tensor * restored = nullptr;
                int64_t offset = 0;
                for (const auto & region : c.regions) {
                    auto * part = ggml_cont(g, slice(x, 2, offset, region.tokens));
                    if (region.slots > region.tokens)
                        part = ggml_pad(g, part, 0, 0, region.slots - region.tokens, 0);
                    restored = restored ? ggml_concat(g, restored, part, 2) : part;
                    offset += region.tokens;
                }
                x = restored;
            }
            x = ggml_mul(g, x, mask);
        }
    }
    return channel_norm(x, "separator.norm");
}

ggml_tensor * GraphBuilder::injection(ggml_tensor * local, ggml_tensor * global,
                                       const std::string & p) const {
    const auto groups = static_cast<int>(local->ne[1]);
    const auto convnorm = [&](ggml_tensor * x, const std::string & suffix) {
        auto * out = conv1(x, p + suffix + ".conv", 1, groups);
        return group_norm(out, p + suffix + ".norm", 1e-8F);
    };
    auto * gate = resize(ctx, ggml_sigmoid(g, convnorm(global, ".global_act")), local->ne[0]);
    auto * feature = resize(ctx, convnorm(global, ".global_embedding"), local->ne[0]);
    return ggml_add(g, ggml_mul(g, convnorm(local, ".local_embedding"), gate), feature);
}

ggml_tensor * GraphBuilder::uconv(ggml_tensor * x, const std::string & p, int64_t depth) const {
    auto * projected = prelu(group_norm(conv1(x, p + ".proj_1x1.conv"), p + ".proj_1x1.norm", 1e-8F),
                            p + ".proj_1x1.act");
    std::vector<ggml_tensor *> levels;
    for (int64_t i = 0; i < depth; ++i) {
        const auto s = p + ".spp_dw." + std::to_string(i);
        projected = group_norm(conv1(projected, s + ".conv", i ? 2 : 1,
                                    static_cast<int>(projected->ne[1])), s + ".norm", 1e-8F);
        levels.push_back(projected);
    }
    const auto size = levels.back()->ne[0];
    ggml_tensor * global = nullptr;
    for (auto * feature : levels) {
        if (feature->ne[0] == size) {
            global = global ? ggml_add(g, global, feature) : feature;
            continue;
        }
        if (feature->ne[0] % size == 0) {
            const int width = static_cast<int>(feature->ne[0] / size);
            auto * image = ggml_reshape_4d(g, feature, feature->ne[0], 1, feature->ne[1], feature->ne[2]);
            auto * pooled = ggml_pool_2d(g, image, GGML_OP_POOL_AVG, width, 1, width, 1, 0, 0);
            pooled = ggml_reshape_3d(g, pooled, size, feature->ne[1], feature->ne[2]);
            global = global ? ggml_add(g, global, pooled) : pooled;
            continue;
        }
        // PyTorch floor/ceil bins include overlaps. Cache their exact linear map.
        const auto key = std::to_string(feature->ne[0]) + ":" + std::to_string(size);
        auto found = pool_weights.find(key);
        if (found == pool_weights.end()) {
            std::vector<float> coefficients(static_cast<size_t>(feature->ne[0] * size), 0);
            for (int64_t i = 0; i < size; ++i) {
                const int64_t start = i * feature->ne[0] / size;
                const int64_t end = ((i + 1) * feature->ne[0] + size - 1) / size;
                for (int64_t j = start; j < end; ++j)
                    coefficients[static_cast<size_t>(i * feature->ne[0] + j)] = 1.0F / static_cast<float>(end - start);
            }
            auto tensor = constants->make_f32(core::TensorShape::from_dims({size, feature->ne[0]}), coefficients);
            found = pool_weights.emplace(key, tensor.tensor).first;
        }
        auto * pooled = ggml_mul_mat(g, found->second, feature);
        ggml_mul_mat_set_prec(pooled, GGML_PREC_F32);
        global = global ? ggml_add(g, global, pooled) : pooled;
    }
    const auto mlp = p + ".globalatt";
    global = group_norm(conv1(global, mlp + ".fc1.conv"), mlp + ".fc1.norm", 1e-8F);
    global = ggml_relu(g, conv1(global, mlp + ".dwconv", 1, static_cast<int>(global->ne[1])));
    global = group_norm(conv1(global, mlp + ".fc2.conv"), mlp + ".fc2.norm", 1e-8F);
    for (int64_t i = 0; i < depth; ++i)
        levels[static_cast<size_t>(i)] = injection(levels[static_cast<size_t>(i)], global,
                                                  p + ".loc_glo_fus." + std::to_string(i));
    ggml_tensor * expanded = nullptr;
    for (int64_t i = depth - 2; i >= 0; --i)
        expanded = injection(levels[static_cast<size_t>(i)], i == depth - 2 ? levels[static_cast<size_t>(i - 1)] : expanded,
                              p + ".last_layer." + std::to_string(i));
    return ggml_add(g, x, conv1(expanded, p + ".res_conv"));
}

ggml_tensor * GraphBuilder::attention(ggml_tensor * x, const std::string & p) const {
    // TIGER attends over one axis after flattening channels and the other axis.
    // This is not independent per-frame attention.
    const auto projection = [&](const std::string & name, ggml_tensor * input) {
        auto * y = pointwise(input, name + ".conv");
        y = prelu(y, name + ".act");
        return channel_norm(y, name + ".norm", true);
    };
    ggml_tensor * heads = nullptr;
    for (int head = 0; head < 4; ++head) {
        auto * q = projection(p + ".Queries." + std::to_string(head), x);
        auto * k = projection(p + ".Keys." + std::to_string(head), x);
        auto * v = projection(p + ".Values." + std::to_string(head), x);
        const auto flat = [&](ggml_tensor * t) {
            return ggml_reshape_2d(g, permute(t, 2, 0, 1), t->ne[1] * t->ne[2], t->ne[0]);
        };
        auto * probs = ggml_soft_max(g, ggml_scale(g, ggml_mul_mat(g, flat(k), flat(q)),
                                                    1.0F / std::sqrt(static_cast<float>(q->ne[1] * q->ne[2]))));
        auto * value = ggml_mul_mat(g, ggml_cont(g, ggml_transpose(g, flat(v))), probs);
        value = permute(ggml_reshape_3d(g, value, v->ne[1], v->ne[2], v->ne[0]), 1, 2, 0);
        heads = heads ? ggml_concat(g, heads, value, 1) : value;
    }
    return ggml_add(g, x, projection(p + ".attn_concat_proj", heads));
}

ggml_tensor * GraphBuilder::separate_tiger(ggml_tensor * x, const Config & c, ggml_tensor * mask) const {
    x = ggml_mul(g, x, mask);
    auto * mixture = x;
    for (int64_t i = 0; i < c.depth; ++i) {
        if (i) {
            x = ggml_add(g, mixture, x);
            auto * scale = ggml_reshape_3d(g, weight("separator.concat_block.0.weight"), 1, c.dim, 1);
            auto * bias = ggml_reshape_3d(g, weight("separator.concat_block.0.bias"), 1, c.dim, 1);
            x = prelu(ggml_add(g, ggml_mul(g, x, scale), bias), "separator.concat_block.1");
        }
        x = ggml_mul(g, x, mask);
        auto * freq = permute(x, 2, 1, 0);
        freq = uconv(freq, "separator.freq_path.0", c.upsampling_depth);
        freq = channel_norm(attention(freq, "separator.freq_path.1"), "separator.freq_path.2", true);
        x = ggml_add(g, x, permute(freq, 2, 1, 0));
        auto * frame = uconv(x, "separator.frame_path.0", c.upsampling_depth);
        frame = channel_norm(attention(frame, "separator.frame_path.1"), "separator.frame_path.2", true);
        x = ggml_mul(g, ggml_add(g, frame, x), mask);
    }
    return x;
}

ggml_tensor * GraphBuilder::decode_masks(ggml_tensor * x, const std::string & p, bool tiger) const {
    const auto block = p + (tiger ? ".freq_refine_blocks.0" : ".refine_blocks.0");
    auto * y = permute(x, 2, 1, 0);
    // Conv2d [D,1,3,1] is depthwise convolution over frequency, independently per frame.
    auto kernel = weights.at(block + ".dw.weight");
    auto kernel3 = core::wrap_tensor(ggml_reshape_3d(g, kernel.tensor, 3, 1, x->ne[1]),
                                     core::TensorShape::from_dims({x->ne[1], 1, 3}));
    y = modules::DepthwiseConv1dModule({x->ne[1], 3, 1, 1, 1, false}).build(ctx,
        core::wrap_tensor(y, core::TensorShape::from_dims({y->ne[2], y->ne[1], y->ne[0]})), {kernel3, std::nullopt}).tensor;
    y = prelu(permute(y, 2, 1, 0), block + ".act");
    y = ggml_add(g, x, pointwise(y, block + ".pw"));
    y = group_norm(permute(y, 0, 2, 1), block + ".norm", tiger ? 1e-8F : 1e-5F, true);
    y = permute(y, 0, 2, 1);
    y = prelu(y, p + ".mask_net.0");
    y = pointwise(y, p + ".mask_net.1");
    y = prelu(y, p + ".mask_net.2");
    return tiger ? conv1(y, p + ".mask_net.3", 1, 3) : pointwise(y, p + ".mask_net.3");
}
}
