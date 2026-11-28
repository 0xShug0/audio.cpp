#include "engine/community_models/talkinghead/audio_encoder.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::community_models::talkinghead {
namespace {
namespace m = engine::modules;
using core::TensorShape;
using core::TensorValue;
constexpr std::array<int, 7> kernels{10, 3, 3, 3, 3, 2, 2};
constexpr std::array<int, 7> strides{5, 2, 2, 2, 2, 2, 2};

struct StudentWeights {
    // Store is destroyed after all tensor handles; graph retains shared ownership.
    std::shared_ptr<core::BackendWeightStore> store;
    std::array<m::Conv1dWeights, 7> frontend;
    std::array<m::NormWeights, 7> frontend_norm;
    m::NormWeights input_norm, output_norm;
    m::LinearWeights input, output;
    m::Conv1dWeights position;
    struct Layer {
        m::LinearWeights qkv, attention_out, linear1, linear2;
        m::NormWeights norm1, norm2;
    };
    std::vector<Layer> layers;
};

struct StudentGraph {
    std::shared_ptr<const StudentWeights> weights;
    core::PreparedGraph prepared;
    int64_t samples;
    int64_t n25;
    TensorValue input, mask, output;

    StudentGraph(core::ExecutionContext & execution, const HubertStudentConfig & c,
                 std::shared_ptr<const StudentWeights> w, int64_t sample_count, int64_t frames)
        : weights(std::move(w)),
          prepared(execution, {"talkinghead.audio_encoder", c.graph_metadata_bytes, c.graph_nodes,
                               ggml_tensor_overhead()}),
          samples(sample_count), n25(frames) {
        auto & ctx = prepared.build_context();
        input = core::make_tensor(ctx, GGML_TYPE_F32, TensorShape::from_dims({1, 1, samples}));
        ggml_set_input(input.tensor);
        auto h = input;
        const m::GeluModule gelu({m::GeluApproximation::ExactErf});
        for (size_t i = 0; i < kernels.size(); ++i) {
            h = m::Conv1dModule({i == 0 ? 1 : 512, 512, kernels[i], strides[i], 0, 1, true})
                    .build(ctx, h, weights->frontend[i]);
            h = m::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, h);
            h = m::LayerNormModule({512, 1e-5F, true, true}).build(ctx, h, weights->frontend_norm[i]);
            h = gelu.build(ctx, h);
            if (i + 1 != kernels.size()) h = m::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, h);
        }
        const int64_t tokens = h.shape.dims[1];
        h = m::LayerNormModule({512, 1e-5F, true, true}).build(ctx, h, weights->input_norm);
        h = m::LinearModule({512, c.d, true, GGML_PREC_F32}).build(ctx, h, weights->input);

        // Conv1dModule is ungrouped: compose 16 independent framework convs,
        // slicing the native [d,d/16,31] kernel along its output channels.
        auto channel_first = m::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, h);
        // SliceModule's ggml views require a contiguous innermost axis. Copy
        // before slicing: a view of the transpose would lose its time stride.
        channel_first = core::ensure_backend_addressable_layout(ctx, channel_first);
        TensorValue position;
        const int64_t group_width = c.d / 16;
        for (int64_t g = 0; g < 16; ++g) {
            auto group_input = m::SliceModule({1, g * group_width, group_width}).build(ctx, channel_first);
            m::Conv1dWeights group_weights{
                m::SliceModule({0, g * group_width, group_width}).build(ctx, weights->position.weight),
                m::SliceModule({0, g * group_width, group_width}).build(ctx, *weights->position.bias)};
            auto part = m::Conv1dModule({group_width, group_width, 31, 1, 15, 1, true})
                            .build(ctx, group_input, group_weights);
            position = g == 0 ? part : m::ConcatModule({1}).build(ctx, position, part);
        }
        position = m::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, position);
        h = m::AddModule().build(ctx, h, position); // No positional GELU.
        // Write once into separate storage: transient graph scratch may be
        // recycled after the last attention layer and across encode calls.
        mask = core::make_tensor(prepared.persistent_build_context(), GGML_TYPE_F32,
                                 TensorShape::from_dims({tokens, tokens}));
        ggml_set_input(mask.tensor);
        const int64_t head_dim = c.d / c.heads;
        const m::FeedForwardModule feed_forward({c.d, c.ff, true,
            m::GeluApproximation::ExactErf, GGML_PREC_F32,
            m::FeedForwardActivation::Gelu, m::FeedForwardPrecisionPolicy::Native});
        for (const auto & layer : weights->layers) {
            auto normalized = m::LayerNormModule({c.d, 1e-5F, true, true}).build(ctx, h, layer.norm1);
            auto qkv = m::LinearModule({c.d, 3 * c.d, true, GGML_PREC_F32}).build(ctx, normalized, layer.qkv);
            std::array<TensorValue, 3> heads;
            for (int i = 0; i < 3; ++i) {
                auto part = m::SliceModule({2, i * c.d, c.d}).build(ctx, qkv);
                part = core::ensure_backend_addressable_layout(ctx, part);
                part = core::reshape_tensor(ctx, part, TensorShape::from_dims({1, tokens, c.heads, head_dim}));
                heads[i] = m::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, part);
            }
            auto attention = m::ScaledDotProductAttentionModule({head_dim,
                m::ScaledDotProductAttentionLowering::Explicit, GGML_PREC_F32})
                .build(ctx, heads[0], heads[1], heads[2], mask);
            attention = core::ensure_backend_addressable_layout(ctx, attention);
            attention = core::reshape_tensor(ctx, attention, TensorShape::from_dims({1, tokens, c.d}));
            attention = m::LinearModule({c.d, c.d, true, GGML_PREC_F32}).build(ctx, attention, layer.attention_out);
            h = m::AddModule().build(ctx, h, attention);
            auto ff = m::LayerNormModule({c.d, 1e-5F, true, true}).build(ctx, h, layer.norm2);
            ff = feed_forward.build(ctx, ff, {layer.linear1.weight, layer.linear1.bias,
                                             layer.linear2.weight, layer.linear2.bias});
            h = m::AddModule().build(ctx, h, ff);
        }
        const int64_t target = 2 * n25;
        if (tokens < target) {
            auto last = m::SliceModule({1, tokens - 1, 1}).build(ctx, h);
            last = m::RepeatModule({TensorShape::from_dims({1, target - tokens, c.d})}).build(ctx, last);
            h = m::ConcatModule({1}).build(ctx, h, last);
        } else if (tokens > target) {
            h = m::SliceModule({1, 0, target}).build(ctx, h);
        }
        h = core::ensure_backend_addressable_layout(ctx, h);
        h = core::reshape_tensor(ctx, h, TensorShape::from_dims({1, n25, 2, c.d}));
        h = m::ReduceMeanModule({2}).build(ctx, h);
        h = core::ensure_backend_addressable_layout(ctx, h);
        h = core::reshape_tensor(ctx, h, TensorShape::from_dims({1, n25, c.d}));
        h = m::LayerNormModule({c.d, 1e-5F, true, true}).build(ctx, h, weights->output_norm);
        output = m::LinearModule({c.d, c.out_dim, true, GGML_PREC_F32}).build(ctx, h, weights->output);
        ggml_set_output(output.tensor);
        ggml_build_forward_expand(prepared.graph(), output.tensor);
        prepared.allocate_persistent();
        prepared.allocate();
        std::vector<float> mask_values(static_cast<size_t>(tokens * tokens), -std::numeric_limits<float>::infinity());
        for (int64_t query = 0; query < tokens; ++query) {
            for (int64_t key = 0; key < tokens; ++key) {
                const int64_t rel = key - query;
                if (rel >= -c.past && rel <= c.future) mask_values[static_cast<size_t>(query * tokens + key)] = 0.0F;
            }
        }
        ggml_backend_tensor_set(mask.tensor, mask_values.data(), 0, mask_values.size() * sizeof(float));
    }
};
}  // namespace

struct HubertStudentRuntime::State {
    core::ExecutionContext & execution;
    HubertStudentConfig config;
    std::shared_ptr<const assets::TensorSource> source;
    std::shared_ptr<const StudentWeights> weights;
    std::unique_ptr<StudentGraph> graph;

    State(std::shared_ptr<const assets::TensorSource> s, core::ExecutionContext & e, HubertStudentConfig c)
        : execution(e), config(c), source(std::move(s)) {
        if (!source || c.d <= 0 || c.layers <= 0 || c.heads <= 0 || c.d % c.heads != 0 ||
            c.d % 16 != 0 || c.ff <= 0 || c.past < 0 || c.future < 0 || c.out_dim != 1024) {
            throw std::invalid_argument("TalkingHead HuBERT student: invalid source or checkpoint config");
        }
        auto w = std::make_shared<StudentWeights>();
        w->store = std::make_shared<core::BackendWeightStore>(e.backend(), e.backend_type(),
            "talkinghead.audio_encoder.weights", c.weight_metadata_bytes);
        auto & store = *w->store;
        for (size_t i = 0; i < kernels.size(); ++i) {
            const std::string prefix = "fe.conv_layers." + std::to_string(i);
            w->frontend[i] = m::binding::conv1d_from_source(store, *source, prefix + ".conv",
                c.weight_storage, 512, i == 0 ? 1 : 512, kernels[i], true);
            w->frontend_norm[i] = m::binding::norm_from_source(store, *source, prefix + ".layer_norm", 512);
        }
        w->input_norm = m::binding::norm_from_source(store, *source, "proj_in.0", 512);
        w->input = m::binding::linear_from_source(store, *source, "proj_in.1", c.weight_storage, c.d, 512, true);
        w->position = m::binding::conv1d_from_source(store, *source, "pos", c.weight_storage, c.d, c.d / 16, 31, true);
        w->layers.resize(static_cast<size_t>(c.layers));
        for (int64_t i = 0; i < c.layers; ++i) {
            auto & layer = w->layers[static_cast<size_t>(i)];
            const std::string prefix = "tf.layers." + std::to_string(i);
            layer.qkv = {store.load_tensor(*source, prefix + ".self_attn.in_proj_weight", c.weight_storage, {3 * c.d, c.d}),
                         store.load_f32_tensor(*source, prefix + ".self_attn.in_proj_bias", {3 * c.d})};
            layer.attention_out = m::binding::linear_from_source(store, *source, prefix + ".self_attn.out_proj", c.weight_storage, c.d, c.d, true);
            layer.norm1 = m::binding::norm_from_source(store, *source, prefix + ".norm1", c.d);
            layer.norm2 = m::binding::norm_from_source(store, *source, prefix + ".norm2", c.d);
            layer.linear1 = m::binding::linear_from_source(store, *source, prefix + ".linear1", c.weight_storage, c.ff, c.d, true);
            layer.linear2 = m::binding::linear_from_source(store, *source, prefix + ".linear2", c.weight_storage, c.d, c.ff, true);
        }
        w->output_norm = m::binding::norm_from_source(store, *source, "out.0", c.d);
        w->output = m::binding::linear_from_source(store, *source, "out.1", c.weight_storage, c.out_dim, c.d, true);
        store.upload();
        weights = std::move(w);
    }
};

HubertStudentRuntime::HubertStudentRuntime(std::shared_ptr<const assets::TensorSource> source,
    core::ExecutionContext & execution, HubertStudentConfig config)
    : state_(std::make_unique<State>(std::move(source), execution, config)) {}
HubertStudentRuntime::~HubertStudentRuntime() = default;

std::vector<float> HubertStudentRuntime::encode(const std::vector<float> & wav16k, int64_t n25) {
    const auto started = std::chrono::steady_clock::now();
    if (wav16k.size() > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
        n25 <= 0 || n25 > std::numeric_limits<int64_t>::max() / 1024) {
        throw std::invalid_argument("TalkingHead HuBERT student: invalid input/output length");
    }
    const int64_t samples = static_cast<int64_t>(wav16k.size());
    int64_t tokens = samples;
    for (size_t i = 0; i < kernels.size(); ++i) {
        if (tokens < kernels[i]) throw std::invalid_argument("TalkingHead HuBERT student: waveform shorter than frontend receptive field (400 samples)");
        tokens = (tokens - kernels[i]) / strides[i] + 1;
    }
    auto & s = *state_;
    const auto build_started = std::chrono::steady_clock::now();
    if (!s.graph || s.graph->samples != samples || s.graph->n25 != n25) {
        s.graph.reset();
        s.graph = std::make_unique<StudentGraph>(s.execution, s.config, s.weights, samples, n25);
        debug::timing_log_scalar("talkinghead.audio_encoder.graph.build_ms", debug::elapsed_ms(build_started));
    } else {
        debug::timing_log_scalar("talkinghead.audio_encoder.graph.build_ms", 0.0);
    }
    ggml_backend_tensor_set(s.graph->input.tensor, wav16k.data(), 0, wav16k.size() * sizeof(float));
    const auto compute_started = std::chrono::steady_clock::now();
    s.graph->prepared.compute();
    ggml_backend_synchronize(s.execution.backend());
    debug::timing_log_scalar("talkinghead.audio_encoder.graph.compute_ms", debug::elapsed_ms(compute_started));
    std::vector<float> result(static_cast<size_t>(n25 * 1024));
    ggml_backend_tensor_get(s.graph->output.tensor, result.data(), 0, result.size() * sizeof(float));
    debug::timing_log_scalar("talkinghead.audio_encoder.wall_ms", debug::elapsed_ms(started));
    return result;
}

std::pair<size_t, size_t> HubertStudentRuntime::context_frames() const {
    const auto & c = state_->config;
    return {static_cast<size_t>((c.layers * c.past + 16) / 2),
            static_cast<size_t>((c.layers * c.future + 16) / 2)};
}

std::vector<float> HubertStudentRuntime::encode_range(const std::vector<float> & waveform,
                                                     size_t first_frame, size_t frame_count, size_t buffer_first_frame) {
    constexpr size_t hop25 = 640;
    constexpr size_t receptive_field = 400;
    constexpr size_t max_frames = 80;
    const size_t total_frames = buffer_first_frame + waveform.size() / hop25 + (waveform.size() % hop25 != 0);
    if (frame_count > max_frames)
        throw std::invalid_argument("TalkingHead HuBERT student: range is limited to 80 frames");
    if (first_frame > total_frames || frame_count > total_frames - first_frame)
        throw std::invalid_argument("TalkingHead HuBERT student: range exceeds complete waveform");
    if (frame_count == 0) return {};
    const auto & c = state_->config;
    const auto limit = std::numeric_limits<int64_t>::max();
    if (total_frames > static_cast<size_t>((limit - receptive_field) / hop25) ||
        frame_count > static_cast<size_t>(limit / 1024) ||
        c.past > (limit - 16) / c.layers || c.future > (limit - 16) / c.layers)
        throw std::invalid_argument("TalkingHead HuBERT student: contextual range length overflow");

    // A 25-fps output consumes tokens 2f and 2f+1. Each transformer
    // layer expands dependencies by past/future tokens, and the positional
    // convolution expands the final input dependency by 15 tokens per side.
    // Round the left edge down to an even token so pairing remains aligned.
    const auto [left, right] = context_frames();
    const size_t range_end = first_frame + frame_count;
    const size_t window_first = first_frame > left ? first_frame - left : 0;
    const size_t window_end = range_end + std::min(right, total_frames - range_end);
    if (window_first < buffer_first_frame)
        throw std::invalid_argument("TalkingHead HuBERT student: required audio history was discarded");
    const size_t sample_first = (window_first - buffer_first_frame) * hop25;
    const size_t sample_end = (window_end - buffer_first_frame) * hop25 + receptive_field;
    // The full reference pads to max(wav.size(), total_frames*640+400).
    // Do not synthesize frontend tokens beyond that real padded end:
    // positional-convolution boundary zeros must remain boundary zeros,
    // rather than projections of an invented all-zero waveform tail.
    std::vector<float> window(sample_end - sample_first, 0.f);
    if (sample_first < waveform.size()) {
        const size_t available = std::min(sample_end, waveform.size()) - sample_first;
        std::copy_n(waveform.begin() + static_cast<std::ptrdiff_t>(sample_first),
                    available, window.begin());
    }
    // Frontend token t reads [320*t,320*t+400). This window therefore
    // produces 2*(window_end-window_first)+1 tokens, retaining the extra
    // right-context token present in the padded full-waveform graph.
    const auto encoded = encode(window, static_cast<int64_t>(window_end - window_first));
    std::vector<float> result(frame_count * 1024);
    std::copy_n(encoded.begin() + static_cast<std::ptrdiff_t>((first_frame - window_first) * 1024),
                result.size(), result.begin());
    return result;
}

}  // namespace engine::community_models::talkinghead
