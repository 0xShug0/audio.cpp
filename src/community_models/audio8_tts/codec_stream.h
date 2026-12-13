#pragma once

#include "engine/framework/core/backend.h"
#include "engine/framework/modules/attention/streaming_frame_attention_cache.h"
#include "engine/framework/modules/structural_modules.h"

#include <ggml-backend.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

namespace engine::models::audio8_tts {

// State belongs to one fixed-size decode graph. The layer inputs are retained
// on the backend, including the input to each overlapping transposed convolution.
class CodecStream {
public:
    static constexpr int64_t history = 127; // 128-key causal window, including the current key

    core::TensorValue prepend(core::ModuleBuildContext & ctx, const core::TensorValue & x,
                              int axis, int64_t count) {
        auto shape = x.shape;
        shape.dims[axis] = count;
        auto past = core::make_tensor(ctx, x.type, shape);
        ggml_set_input(past.tensor);
        ggml_set_output(past.tensor);
        auto joined = modules::ConcatModule({axis}).build(ctx, past, x);
        auto tail = modules::SliceModule({axis, x.shape.dims[axis], count}).build(ctx, joined);
        updates_.push_back(ggml_cpy(ctx.ggml, tail.tensor, past.tensor));
        return joined;
    }

    ggml_tensor * prepend_channels(core::ModuleBuildContext & ctx, ggml_tensor * x, int64_t count) {
        auto shape = core::TensorShape::from_dims({x->ne[1], x->ne[0]});
        return prepend(ctx, core::wrap_tensor(x, shape, x->type), 0, count).tensor;
    }

    void extend_attention(core::ModuleBuildContext & ctx, core::TensorValue & k, core::TensorValue & v) {
        auto shape = k.shape;
        shape.dims[2] = history;
        auto key = core::make_tensor(ctx, GGML_TYPE_F32, shape);
        auto value = core::make_tensor(ctx, GGML_TYPE_F32, shape);
        ggml_set_input(key.tensor);
        ggml_set_input(value.tensor);
        ggml_set_output(key.tensor);
        ggml_set_output(value.tensor);
        auto cache = modules::StreamingFrameAttentionCacheModule({history}).build(ctx, key, value, k, v);
        attention_.add_layer(key.tensor, value.tensor, cache.next_key_cache.tensor, cache.next_value_cache.tensor);
        k = cache.key_context;
        v = cache.value_context;
    }

    void build_inputs(core::ModuleBuildContext & ctx, int64_t frames) {
        positions = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({frames}));
        mask = core::make_tensor(ctx, GGML_TYPE_F16, core::TensorShape::from_dims({frames, history + frames}));
        ggml_set_input(positions.tensor);
        ggml_set_input(mask.tensor);
    }

    void append_updates(ggml_context * ctx, ggml_cgraph * graph) const {
        attention_.build_commit_forward_expand(ctx, graph);
        for (auto * update : updates_) {
            ggml_build_forward_expand(graph, update);
        }
    }

    void prepare(ggml_backend_t backend, int64_t offset) {
        if (offset == 0) {
            attention_.zero_inputs(backend);
            for (auto * update : updates_) {
                auto * state = update->src[1];
                ggml_backend_tensor_memset(state, 0, 0, ggml_nbytes(state));
            }
        }
        const int64_t frames = positions.shape.dims[0];
        std::vector<int32_t> ids(frames);
        std::iota(ids.begin(), ids.end(), static_cast<int32_t>(offset));
        core::write_tensor_i32(positions, ids);
        // Right-align history. Mask unused slots at startup and evict one
        // old key per row once the attention window is full.
        const int64_t width = history + frames;
        std::vector<ggml_fp16_t> values(frames * width, ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity()));
        for (int64_t row = 0; row < frames; ++row) {
            auto start = values.begin() + row * width;
            std::fill(start + std::max(row, history - offset), start + history + row + 1, ggml_fp32_to_fp16(0.0F));
        }
        ggml_backend_tensor_set(mask.tensor, values.data(), 0, values.size() * sizeof(ggml_fp16_t));
    }

    core::TensorValue positions;
    core::TensorValue mask;

private:
    modules::StreamingFrameAttentionCache attention_;
    std::vector<ggml_tensor *> updates_;
};

} // namespace engine::models::audio8_tts
