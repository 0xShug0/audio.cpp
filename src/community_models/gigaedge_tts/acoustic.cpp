#include "engine/community_models/gigaedge_tts/acoustic.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/optimizations/conv1d_direct.h"
#include "engine/framework/runtime/cache_slots.h"
#include "engine/framework/sampling/noise.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace engine::models::gigaedge_tts {
namespace {

constexpr int64_t kBertWindow = 511;
constexpr int64_t kBertSize = 768;
constexpr int64_t kChannels = 192;     // inter channels of the prior, the flow and the decoder input
constexpr int64_t kPriorChannels = 212; // text channels with the prosody embeddings
constexpr int64_t kFlowLayers = 4;
constexpr int64_t kFlowStateFrames = 2; // (kernel 5 - 1) / 2
constexpr int kSplineBins = 10;
constexpr size_t kWeightArenaBytes = 16ULL * 1024ULL * 1024ULL;
constexpr size_t kGraphArenaBytes = 96ULL * 1024ULL * 1024ULL;
constexpr size_t kIoArenaBytes = 1ULL * 1024ULL * 1024ULL;
constexpr int64_t kMaxFramesPerSymbol = 100;
// Graphs kept per cache, the least recently used evicted: one graph and its buffers per input length otherwise grow
// with every new sentence length of a long session.
constexpr size_t kCachedGraphs = 8;

struct ContextDeleter {
    void operator()(ggml_context * context) const noexcept {
        if (context != nullptr) {
            ggml_free(context);
        }
    }
};
using ContextPtr = std::unique_ptr<ggml_context, ContextDeleter>;

// One ggml graph with its inputs in a buffer of their own and its nodes in a graph allocator.
struct Graph {
    ~Graph() {
        core::free_backend_graph_plan(backend, plan);
        core::release_backend_graph_resources(backend, graph);
        if (allocator != nullptr) {
            ggml_gallocr_free(allocator);
        }
        if (io_buffer != nullptr) {
            ggml_backend_buffer_free(io_buffer);
        }
    }

    ggml_backend_t backend = nullptr;
    ContextPtr io;
    ContextPtr nodes;
    ggml_backend_buffer_t io_buffer = nullptr;
    ggml_gallocr_t allocator = nullptr;
    ggml_backend_graph_plan_t plan = nullptr;
    ggml_cgraph * graph = nullptr;
    std::vector<ggml_tensor *> inputs;
    std::vector<ggml_tensor *> outputs;
    std::deque<modules::conv1d_direct::Params> conv_params; // read by its conv1d_direct ops when it runs

    ggml_tensor * input(ggml_type type, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) {
        auto * tensor = ggml_new_tensor_3d(io.get(), type, ne0, ne1, ne2);
        ggml_set_input(tensor);
        inputs.push_back(tensor);
        return tensor;
    }

    void output(ggml_tensor * tensor) {
        if (!ggml_is_contiguous(tensor)) {
            tensor = ggml_cont(nodes.get(), tensor);
        }
        ggml_set_output(tensor);
        outputs.push_back(tensor);
    }

    void finish(const char * label) {
        graph = ggml_new_graph_custom(nodes.get(), 65536, false);
        for (auto * tensor : outputs) {
            ggml_build_forward_expand(graph, tensor);
        }
        io_buffer = ggml_backend_alloc_ctx_tensors(io.get(), backend);
        allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (io_buffer == nullptr || allocator == nullptr || !ggml_gallocr_reserve(allocator, graph) ||
            !ggml_gallocr_alloc_graph(allocator, graph)) {
            throw std::runtime_error(std::string("GigaEdge TTS failed to allocate the ") + label + " graph");
        }
        core::validate_backend_graph_supported(backend, graph, label);
        plan = core::create_backend_graph_plan_if_host(backend, graph);
    }

    void compute(const char * label) {
        const auto status = core::compute_backend_graph(backend, graph, plan, label);
        ggml_backend_synchronize(backend);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error(std::string(label) + " graph compute failed");
        }
    }
};

std::unique_ptr<Graph> new_graph(ggml_backend_t backend) {
    auto out = std::make_unique<Graph>();
    out->backend = backend;
    out->io.reset(ggml_init({kIoArenaBytes, nullptr, true}));
    out->nodes.reset(ggml_init({kGraphArenaBytes, nullptr, true}));
    if (!out->io || !out->nodes) {
        throw std::runtime_error("GigaEdge TTS failed to create graph contexts");
    }
    return out;
}

void set_f32(ggml_tensor * tensor, const float * values, size_t count) {
    if (count != static_cast<size_t>(ggml_nelements(tensor))) {
        throw std::runtime_error("GigaEdge TTS input size mismatch");
    }
    ggml_backend_tensor_set(tensor, values, 0, count * sizeof(float));
}

void set_i32(ggml_tensor * tensor, const int32_t * values, size_t count) {
    if (count != static_cast<size_t>(ggml_nelements(tensor))) {
        throw std::runtime_error("GigaEdge TTS input size mismatch");
    }
    ggml_backend_tensor_set(tensor, values, 0, count * sizeof(int32_t));
}

std::vector<float> get_f32(const ggml_tensor * tensor) {
    std::vector<float> out(static_cast<size_t>(ggml_nelements(tensor)));
    ggml_backend_tensor_get(tensor, out.data(), 0, out.size() * sizeof(float));
    return out;
}

float sigmoid(float x) {
    return 1.0F / (1.0F + std::exp(-x));
}

// The inverse rational-quadratic spline of the VITS stochastic duration predictor (10 bins, tail bound 5, linear
// tails), as nflows' unconstrained_rational_quadratic_spline computes it in reverse.
float inverse_rational_quadratic(float input, const float * raw_widths, const float * raw_heights,
                                 const float * raw_derivatives) {
    constexpr int bins = kSplineBins;
    constexpr float bound = 5.0F;
    constexpr float min_bin = 1.0e-3F;
    constexpr float min_derivative = 1.0e-3F;
    if (input < -bound || input > bound) {
        return input;
    }
    auto cumulative = [](const float * raw, float * edges) {
        float maximum = raw[0];
        for (int i = 1; i < bins; ++i) {
            maximum = std::max(maximum, raw[i]);
        }
        float values[bins];
        float sum = 0.0F;
        for (int i = 0; i < bins; ++i) {
            values[i] = std::exp(raw[i] - maximum);
            sum += values[i];
        }
        float running = 0.0F;
        edges[0] = -bound;
        for (int i = 0; i < bins; ++i) {
            running += min_bin + (1.0F - min_bin * bins) * values[i] / sum;
            edges[i + 1] = i + 1 == bins ? bound : 2.0F * bound * running - bound;
        }
    };
    float x_edges[bins + 1];
    float y_edges[bins + 1];
    cumulative(raw_widths, x_edges);
    cumulative(raw_heights, y_edges);
    float derivatives[bins + 1];
    derivatives[0] = 1.0F;
    derivatives[bins] = 1.0F;
    for (int i = 1; i < bins; ++i) {
        derivatives[i] = min_derivative + std::log1p(std::exp(raw_derivatives[i - 1]));
    }
    int bin = 0;
    for (int i = 0; i < bins; ++i) {
        const float edge = i + 1 == bins ? y_edges[bins] + 1.0e-6F : y_edges[i + 1];
        if (input >= edge) {
            bin = i + 1;
        }
    }
    bin = std::min(bin, bins - 1);
    const float width = x_edges[bin + 1] - x_edges[bin];
    const float height = y_edges[bin + 1] - y_edges[bin];
    const float delta = height / width;
    const float d0 = derivatives[bin];
    const float d1 = derivatives[bin + 1];
    const float shifted = input - y_edges[bin];
    const float a = shifted * (d0 + d1 - 2.0F * delta) + height * (delta - d0);
    const float b = height * d0 - shifted * (d0 + d1 - 2.0F * delta);
    const float c = -delta * shifted;
    const float discriminant = std::max(0.0F, b * b - 4.0F * a * c);
    const float root = (2.0F * c) / (-b - std::sqrt(discriminant));
    return root * width + x_edges[bin];
}

// ONNX GRU (gates z, r, h; linear_before_reset = 1) over `steps` rows of `input` [steps, size]; the last hidden state.
std::vector<float> gru_last(const std::vector<float> & W, const std::vector<float> & R, const std::vector<float> & B,
                            const float * input, int64_t steps, int64_t size, int64_t hidden) {
    std::vector<float> h(static_cast<size_t>(hidden), 0.0F);
    std::vector<float> x_gates(static_cast<size_t>(3 * hidden));
    std::vector<float> h_gates(static_cast<size_t>(3 * hidden));
    for (int64_t t = 0; t < steps; ++t) {
        const float * x = input + t * size;
        for (int64_t row = 0; row < 3 * hidden; ++row) {
            const float * w = W.data() + row * size;
            double sum = B[static_cast<size_t>(row)];
            for (int64_t k = 0; k < size; ++k) {
                sum += static_cast<double>(w[k]) * x[k];
            }
            x_gates[static_cast<size_t>(row)] = static_cast<float>(sum);
            const float * r = R.data() + row * hidden;
            double hsum = B[static_cast<size_t>(3 * hidden + row)];
            for (int64_t k = 0; k < hidden; ++k) {
                hsum += static_cast<double>(r[k]) * h[static_cast<size_t>(k)];
            }
            h_gates[static_cast<size_t>(row)] = static_cast<float>(hsum);
        }
        for (int64_t k = 0; k < hidden; ++k) {
            const auto i = static_cast<size_t>(k);
            const float z = sigmoid(x_gates[i] + h_gates[i]);
            const float r = sigmoid(x_gates[hidden + i] + h_gates[hidden + i]);
            const float n = std::tanh(x_gates[2 * hidden + i] + r * h_gates[2 * hidden + i]);
            h[i] = (1.0F - z) * n + z * h[i];
        }
    }
    return h;
}

// ONNX LSTM (gates i, o, f, c) in one direction over [steps, size]; the hidden state of every step.
void lstm(const float * W, const float * R, const float * B, const float * input, int64_t steps, int64_t size,
          int64_t hidden, bool reverse, float * out, int64_t out_stride) {
    std::vector<float> h(static_cast<size_t>(hidden), 0.0F);
    std::vector<float> c(static_cast<size_t>(hidden), 0.0F);
    std::vector<float> gates(static_cast<size_t>(4 * hidden));
    for (int64_t step = 0; step < steps; ++step) {
        const int64_t t = reverse ? steps - 1 - step : step;
        const float * x = input + t * size;
        for (int64_t row = 0; row < 4 * hidden; ++row) {
            double sum = static_cast<double>(B[row]) + B[4 * hidden + row];
            const float * w = W + row * size;
            for (int64_t k = 0; k < size; ++k) {
                sum += static_cast<double>(w[k]) * x[k];
            }
            const float * r = R + row * hidden;
            for (int64_t k = 0; k < hidden; ++k) {
                sum += static_cast<double>(r[k]) * h[static_cast<size_t>(k)];
            }
            gates[static_cast<size_t>(row)] = static_cast<float>(sum);
        }
        for (int64_t k = 0; k < hidden; ++k) {
            const auto i = static_cast<size_t>(k);
            const float in = sigmoid(gates[i]);
            const float o = sigmoid(gates[hidden + i]);
            const float f = sigmoid(gates[2 * hidden + i]);
            const float g = std::tanh(gates[3 * hidden + i]);
            c[i] = f * c[i] + in * g;
            h[i] = o * std::tanh(c[i]);
            out[t * out_stride + k] = h[i];
        }
    }
}


}  // namespace

struct GigaEdgeAcoustic::State {
    std::shared_ptr<const GigaEdgeTtsAssets> assets;
    ggml_backend_t backend = nullptr;
    core::BackendType backend_type = core::BackendType::Cpu;
    std::shared_ptr<core::BackendWeightStore> store;
    std::unordered_map<std::string, ggml_tensor *> weights;

    // The conv1d_direct kernel of this session (Off: the ggml_conv_1d graphs) and the flow and decoder convolutions
    // packed for it (empty when off): the convolutions skip im2col, the pads and the concatenations of their streaming
    // states.
    modules::conv1d_direct::Isa direct_isa = modules::conv1d_direct::Isa::Off;
    struct PackedConv {
        ggml_tensor * weight = nullptr;
        int64_t out_channels = 0;
        int64_t in_channels = 0;
        int64_t kernel = 0;
    };
    std::unordered_map<std::string, PackedConv> packed;
    // The parameters of the graph in construction, read by its conv1d_direct ops when it runs; the graph takes them.
    mutable std::deque<modules::conv1d_direct::Params> conv_params;

    // Host copies of the recurrent layers and the small tails computed on the host.
    std::vector<float> gru_text_w, gru_text_r, gru_text_b, gru_bert_w, gru_bert_r, gru_bert_b;
    std::vector<float> bert_tp_w, bert_tp_b;
    std::vector<float> lstm_w, lstm_r, lstm_b, pause_w, pause_b;
    std::array<float, 2> affine_mean{};
    std::array<float, 2> affine_scale{};

    // The graphs by input length, bounded; the flow has two window lengths (the first window and the others).
    runtime::CacheSlots<int64_t, std::unique_ptr<Graph>> bert_graphs{kCachedGraphs}, pause_graphs{kCachedGraphs},
        prior_graphs{kCachedGraphs}, stats_graphs{kCachedGraphs};
    runtime::CacheSlots<std::pair<int64_t, int64_t>, std::unique_ptr<Graph>> text_graphs{kCachedGraphs};
    runtime::CacheSlots<std::pair<int64_t, int>, std::unique_ptr<Graph>> dp_graphs{3 * kCachedGraphs}; // 3 flows
    std::map<int64_t, std::unique_ptr<Graph>> flow_graphs;
    std::unique_ptr<Graph> decoder_graph;
    size_t decoder_states = 0;

    // The sentence in synthesis.
    std::vector<float> z_p; // [192, frames]
    int64_t frames = 0;
    int64_t audio_frames_left = 0;
    int64_t step = 0;
    int64_t speaker = 0;
    float gain = 1.0F;
    std::vector<std::vector<float>> flow_state;
    std::vector<std::vector<float>> decoder_state;
    std::vector<float> decoder_frames; // [frames of the window][192] in TC layout: channel rows of num_frames
    int64_t decoder_count = 0;
    std::vector<float> flow_out;
    double flow_ms = 0.0;
    double decoder_ms = 0.0;

    ggml_tensor * w(const std::string & name) const {
        const auto found = weights.find(name);
        if (found == weights.end()) {
            throw std::runtime_error("GigaEdge TTS missing tensor: " + name);
        }
        return found->second;
    }

    // ---- building blocks; TC layout: ne0 = time, ne1 = channels; CT layout: ne0 = channels, ne1 = time ----

    static ggml_tensor * tr(ggml_context * g, ggml_tensor * x) {
        return ggml_cont(g, ggml_transpose(g, x));
    }

    ggml_tensor * bias_tc(ggml_context * g, ggml_tensor * y, const std::string & name) const {
        auto * b = w(name);
        return ggml_add(g, y, ggml_reshape_2d(g, b, 1, b->ne[0]));
    }

    // A convolution of x [T, Cin] with `pad_left` / `pad_right` zero frames: [T', Cout].
    ggml_tensor * conv_tc(ggml_context * g, ggml_tensor * x, const std::string & prefix, int pad_left, int pad_right,
                          int dilation = 1, bool bias = true) const {
        if (!ggml_is_contiguous(x)) {
            x = ggml_cont(g, x);
        }
        if (direct(prefix)) {
            return direct_conv(g, x, nullptr, prefix, pad_right, dilation, bias, 1.0F, 1.0F, nullptr, pad_left);
        }
        auto * kernel = w(prefix + ".weight");
        auto * x3 = ggml_reshape_3d(g, x, x->ne[0], x->ne[1], 1);
        int pad = 0;
        if (pad_left == pad_right) {
            pad = pad_left;
        } else {
            x3 = ggml_pad_ext(g, x3, pad_left, pad_right, 0, 0, 0, 0, 0, 0);
        }
        auto * y = ggml_conv_1d(g, kernel, x3, 1, pad, dilation);
        y = ggml_reshape_2d(g, y, y->ne[0], y->ne[1]);
        return bias ? bias_tc(g, y, prefix + ".bias") : y;
    }

    // A 1x1 convolution or a linear layer of x [Cin, T]: [Cout, T].
    ggml_tensor * linear_ct(ggml_context * g, ggml_tensor * x, const std::string & weight, const std::string & bias) const {
        auto * kernel = w(weight);
        const int64_t in = kernel->ne[0] * kernel->ne[1] == x->ne[0] ? x->ne[0] : kernel->ne[0];
        auto * k2 = ggml_reshape_2d(g, kernel, in, ggml_nelements(kernel) / in);
        auto * y = ggml_mul_mat(g, k2, x);
        return bias.empty() ? y : ggml_add(g, y, w(bias));
    }

    ggml_tensor * conv1x1_ct(ggml_context * g, ggml_tensor * x, const std::string & prefix) const {
        return linear_ct(g, x, prefix + ".weight", prefix + ".bias");
    }

    bool direct(const std::string & prefix) const {
        return packed.count(prefix) != 0;
    }

    // conv1d_direct of x [T, Cin] (rows contiguous) with an optional left state [S, Cin], `pad_right` zero frames,
    // leaky ReLU before (on x only) and after, the bias and an optional residual: [T', Cout].
    ggml_tensor * direct_conv(ggml_context * g, ggml_tensor * x, ggml_tensor * state, const std::string & prefix,
                              int pad_right, int dilation = 1, bool bias = true, float pre_slope = 1.0F,
                              float post_slope = 1.0F, ggml_tensor * residual = nullptr, int pad_left = 0) const {
        const auto & pc = packed.at(prefix);
        modules::conv1d_direct::Params p;
        p.in_channels = pc.in_channels;
        p.out_channels = pc.out_channels;
        p.kernel = pc.kernel;
        p.dilation = dilation;
        p.pad_left = pad_left;
        p.pad_right = pad_right;
        p.pre_slope = pre_slope;
        p.post_slope = post_slope;
        p.isa = direct_isa;
        conv_params.push_back(p);
        return modules::conv1d_direct::conv(g, x, state, pc.weight, bias ? w(prefix + ".bias") : nullptr, residual,
                                            &conv_params.back());
    }

    // conv1d_direct ConvTranspose1d: the window [out_begin, out_begin + out_length) of the transposed convolution of
    // concat(state, leaky(x)) and `pad_right` zero frames, plus the bias.
    ggml_tensor * direct_conv_transpose(ggml_context * g, ggml_tensor * x, ggml_tensor * state, const std::string & prefix,
                                        int stride, int pad_right, int64_t out_begin, int64_t out_length,
                                        float pre_slope) const {
        const auto & pc = packed.at(prefix);
        modules::conv1d_direct::Params p;
        p.in_channels = pc.in_channels;
        p.out_channels = pc.out_channels;
        p.kernel = pc.kernel;
        p.transposed = true;
        p.stride = stride;
        p.pad_right = pad_right;
        p.out_begin = out_begin;
        p.out_length = out_length;
        p.pre_slope = pre_slope;
        p.isa = direct_isa;
        conv_params.push_back(p);
        return modules::conv1d_direct::conv(g, x, state, pc.weight, w(prefix + ".bias"), nullptr, &conv_params.back());
    }

    ggml_tensor * norm_ct(ggml_context * g, ggml_tensor * x, const std::string & gamma, const std::string & beta,
                          float eps) const {
        return ggml_add(g, ggml_mul(g, ggml_norm(g, x, eps), w(gamma)), w(beta));
    }

    ggml_tensor * norm_tc(ggml_context * g, ggml_tensor * x, const std::string & prefix) const {
        return tr(g, norm_ct(g, tr(g, x), prefix + ".gamma", prefix + ".beta", 1.0e-5F));
    }

    // scores[j, i, h] += rel[i, j - i + 4, h] for |j - i| <= 4: rel [9, T, h] -> [T, T, h].
    static ggml_tensor * relative_to_absolute(ggml_context * g, ggml_tensor * rel, int64_t T) {
        const int64_t P = T + 5;
        auto * padded = ggml_pad(g, rel, static_cast<int>(P - rel->ne[0]), 0, 0, 0);
        auto * view = ggml_view_3d(g, padded, T, T, padded->ne[2], static_cast<size_t>(P - 1) * sizeof(float),
                                   padded->nb[2], 4 * sizeof(float));
        return ggml_cont(g, view);
    }

    // rel[k, i, h] = p[i + k - 4, i, h] (zero outside): p [T, T, h] -> [9, T, h].
    static ggml_tensor * absolute_to_relative(ggml_context * g, ggml_tensor * p, int64_t T) {
        auto * padded = ggml_pad_ext(g, p, 4, 4, 0, 0, 0, 0, 0, 0);
        const int64_t P = T + 8;
        auto * view = ggml_view_3d(g, padded, 9, T, padded->ne[2], static_cast<size_t>(P + 1) * sizeof(float),
                                   padded->nb[2], 0);
        return ggml_cont(g, view);
    }

    // VITS multi-head self-attention with relative positions (window 4) on x [C, T].
    ggml_tensor * relative_attention(ggml_context * g, ggml_tensor * x, const std::string & prefix, int64_t heads) const {
        const int64_t C = x->ne[0];
        const int64_t T = x->ne[1];
        const int64_t d = C / heads;
        auto * q = ggml_scale(g, conv1x1_ct(g, x, prefix + ".conv_q"), 1.0F / std::sqrt(static_cast<float>(d)));
        auto * k = conv1x1_ct(g, x, prefix + ".conv_k");
        auto * v = conv1x1_ct(g, x, prefix + ".conv_v");
        auto * q4 = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, q, d, heads, T), 0, 2, 1, 3)); // [d, T, h]
        auto * k4 = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, k, d, heads, T), 0, 2, 1, 3));
        auto * vt = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, v, d, heads, T), 1, 2, 0, 3)); // [T, d, h]
        auto * scores = ggml_mul_mat(g, k4, q4);                                                     // [Tk, Tq, h]
        auto * ek = w(prefix + ".emb_rel_k");
        auto * rel = ggml_mul_mat(g, ggml_reshape_2d(g, ek, d, ek->ne[1]), q4); // [9, Tq, h]
        scores = ggml_add(g, scores, relative_to_absolute(g, rel, T));
        auto * p = ggml_soft_max(g, scores);
        auto * out = ggml_mul_mat(g, vt, p); // [d, Tq, h]
        auto * ev = w(prefix + ".emb_rel_v");
        auto * evt = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, ev, d, ev->ne[1]))); // [9, d]
        out = ggml_add(g, out, ggml_mul_mat(g, evt, absolute_to_relative(g, p, T)));
        out = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, out, 0, 2, 1, 3)), C, T);
        return conv1x1_ct(g, out, prefix + ".conv_o");
    }

    // One layer of the VITS text encoder on x [C, T].
    ggml_tensor * encoder_layer(ggml_context * g, ggml_tensor * x, const std::string & prefix, int layer,
                                int64_t heads) const {
        const auto l = std::to_string(layer);
        x = ggml_add(g, x, relative_attention(g, x, prefix + ".attn_layers." + l, heads));
        x = norm_ct(g, x, prefix + ".norm_layers_1." + l + ".gamma", prefix + ".norm_layers_1." + l + ".beta", 1.0e-5F);
        auto * y = conv_tc(g, tr(g, x), prefix + ".ffn_layers." + l + ".conv_1", 1, 1);
        y = ggml_relu(g, y);
        y = conv_tc(g, y, prefix + ".ffn_layers." + l + ".conv_2", 1, 1);
        x = ggml_add(g, x, tr(g, y));
        return norm_ct(g, x, prefix + ".norm_layers_2." + l + ".gamma", prefix + ".norm_layers_2." + l + ".beta",
                       1.0e-5F);
    }

    // The speaker embedding [256, 1] of a graph prefix.
    ggml_tensor * speaker_embedding(ggml_context * g, const std::string & prefix, ggml_tensor * speaker_id) const {
        return ggml_get_rows(g, w(prefix + ".emb_g.weight"), speaker_id);
    }

    // DDSConv of the duration predictor on x [T, C] (no mask: one sentence, every position valid).
    ggml_tensor * dds_tc(ggml_context * g, ggml_tensor * x, const std::string & prefix) const {
        const int64_t T = x->ne[0];
        const int64_t C = x->ne[1];
        for (int layer = 0; layer < 3; ++layer) {
            const int dilation = layer == 0 ? 1 : (layer == 1 ? 3 : 9);
            const auto l = std::to_string(layer);
            auto * y = ggml_conv_1d_dw(g, w(prefix + ".convs_sep." + l + ".weight"),
                                       ggml_reshape_3d(g, ggml_cont(g, x), T, C, 1), 1, dilation, dilation);
            y = ggml_reshape_2d(g, y, T, C);
            y = bias_tc(g, y, prefix + ".convs_sep." + l + ".bias");
            y = ggml_gelu_erf(g, norm_tc(g, y, prefix + ".norms_1." + l));
            y = conv_tc(g, y, prefix + ".convs_1x1." + l, 0, 0);
            y = ggml_gelu_erf(g, norm_tc(g, y, prefix + ".norms_2." + l));
            x = ggml_add(g, x, y);
        }
        return x;
    }

    // ---- graphs ----

    std::unique_ptr<Graph> begin_graph() {
        conv_params.clear();
        return new_graph(backend);
    }

    // The graph takes the conv1d_direct parameters of its construction (a swap keeps their addresses).
    void own_params(Graph & graph) {
        graph.conv_params.swap(conv_params);
    }

    // A graph of a bounded cache: evicts before the new one allocates, so that the cache never holds more buffers
    // than its capacity.
    template <typename Key>
    std::unique_ptr<Graph> begin_graph(runtime::CacheSlots<Key, std::unique_ptr<Graph>> & cache) {
        const auto capacity = cache.capacity();
        cache.set_capacity(capacity - 1);
        cache.set_capacity(capacity);
        return begin_graph();
    }

    template <typename Key>
    Graph & keep(runtime::CacheSlots<Key, std::unique_ptr<Graph>> & cache, Key key, std::unique_ptr<Graph> graph) {
        own_params(*graph);
        auto & out = *graph;
        cache.put(std::move(key), std::move(graph));
        return out;
    }

    Graph & bert_graph(int64_t T) {
        if (auto * cached = bert_graphs.find(T)) {
            return **cached;
        }
        auto gr = begin_graph(bert_graphs);
        auto * g = gr->nodes.get();
        auto * ids = gr->input(GGML_TYPE_I32, T);
        auto * x = ggml_get_rows(g, w("bert.embeddings.word_embeddings.weight"), ids); // [768, T]
        auto * pos = w("bert.embeddings.position_embeddings.weight");
        x = ggml_add(g, x, ggml_view_2d(g, pos, kBertSize, T, pos->nb[1], 0));
        auto * type = w("bert.embeddings.token_type_embeddings.weight");
        x = ggml_add(g, x, ggml_view_1d(g, type, kBertSize, 0));
        const std::string p = "bert.encoder.layer.0.";
        x = norm_ct(g, x, "bert.embeddings.LayerNorm.weight", "bert.embeddings.LayerNorm.bias", 1.0e-12F);
        const int64_t heads = 12;
        const int64_t d = kBertSize / heads;
        auto * q = linear_ct(g, x, p + "attention.self.query.weight", p + "attention.self.query.bias");
        auto * k = linear_ct(g, x, p + "attention.self.key.weight", p + "attention.self.key.bias");
        auto * v = linear_ct(g, x, p + "attention.self.value.weight", p + "attention.self.value.bias");
        auto * q4 = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, q, d, heads, T), 0, 2, 1, 3));
        auto * k4 = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, k, d, heads, T), 0, 2, 1, 3));
        auto * vt = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, v, d, heads, T), 1, 2, 0, 3));
        auto * probabilities = ggml_soft_max(g, ggml_scale(g, ggml_mul_mat(g, k4, q4), 1.0F / 8.0F));
        auto * a = ggml_mul_mat(g, vt, probabilities);
        a = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, a, 0, 2, 1, 3)), kBertSize, T);
        a = linear_ct(g, a, p + "attention.output.dense.weight", p + "attention.output.dense.bias");
        x = norm_ct(g, ggml_add(g, a, x), p + "attention.output.LayerNorm.weight", p + "attention.output.LayerNorm.bias",
                    1.0e-12F);
        auto * f = ggml_gelu_erf(g, linear_ct(g, x, p + "intermediate.dense.weight", p + "intermediate.dense.bias"));
        f = linear_ct(g, f, p + "output.dense.weight", p + "output.dense.bias");
        x = norm_ct(g, ggml_add(g, f, x), p + "output.LayerNorm.weight", p + "output.LayerNorm.bias", 1.0e-12F);
        gr->output(x);
        gr->finish("GigaEdge TTS BERT");
        return keep(bert_graphs, T, std::move(gr));
    }

    Graph & pause_graph(int64_t T) {
        if (auto * cached = pause_graphs.find(T)) {
            return **cached;
        }
        auto gr = begin_graph(pause_graphs);
        auto * g = gr->nodes.get();
        auto * x = gr->input(GGML_TYPE_F32, kBertSize, T); // CT
        auto * y = tr(g, x);
        for (int layer = 1; layer <= 3; ++layer) {
            const auto l = std::to_string(layer);
            y = conv_tc(g, y, "pp.conv" + l, 1, 1);
            auto * var = ggml_scale_bias(g, w("pp.bn" + l + ".running_var"), 1.0F, 1.0e-5F);
            auto * scale = ggml_div(g, w("pp.bn" + l + ".weight"), ggml_sqrt(g, var));
            const int64_t C = y->ne[1];
            y = ggml_sub(g, y, ggml_reshape_2d(g, w("pp.bn" + l + ".running_mean"), 1, C));
            y = ggml_mul(g, y, ggml_reshape_2d(g, scale, 1, C));
            y = ggml_add(g, y, ggml_reshape_2d(g, w("pp.bn" + l + ".bias"), 1, C));
            y = ggml_relu(g, y);
        }
        gr->output(tr(g, y)); // [128, T]
        gr->finish("GigaEdge TTS pause model");
        return keep(pause_graphs, T, std::move(gr));
    }

    Graph & text_graph(int64_t L, int64_t T) {
        if (auto * cached = text_graphs.find(std::make_pair(L, T))) {
            return **cached;
        }
        auto gr = begin_graph(text_graphs);
        auto * g = gr->nodes.get();
        auto * ids = gr->input(GGML_TYPE_I32, L);
        auto * bert = gr->input(GGML_TYPE_F32, kBertSize, T);
        auto * speaker_id = gr->input(GGML_TYPE_I32, 1);
        auto * x = ggml_scale(g, ggml_get_rows(g, w("tq.emb.weight"), ids), std::sqrt(static_cast<float>(kChannels)));
        for (int layer = 0; layer < 5; ++layer) {
            x = encoder_layer(g, x, "tq.encoder", layer, 2);
        }
        auto * cond = conv1x1_ct(g, speaker_embedding(g, "tq", speaker_id), "tq.cond");
        auto * text = ggml_add(g, x, cond); // [192, L]
        gr->output(text);

        // The prosody head: BERT tokens query the text.
        auto * bh = ggml_relu(g, linear_ct(g, bert, "tq.qf0.bert_to_hidden.0.weight", "tq.qf0.bert_to_hidden.0.bias"));
        auto * th = ggml_relu(g, linear_ct(g, text, "tq.qf0.text_to_hidden.0.weight", "tq.qf0.text_to_hidden.0.bias"));
        auto * in_w = w("tq.qf0.cross_attn.in_proj_weight"); // [64, 192]
        auto * in_b = w("tq.qf0.cross_attn.in_proj_bias");
        const int64_t E = 64;
        auto proj = [&](ggml_tensor * input, int part) {
            auto * wp = ggml_view_2d(g, in_w, E, E, in_w->nb[1], static_cast<size_t>(part) * E * in_w->nb[1]);
            auto * bp = ggml_view_1d(g, in_b, E, static_cast<size_t>(part) * E * sizeof(float));
            return ggml_add(g, ggml_mul_mat(g, wp, input), bp);
        };
        const int64_t heads = 4;
        const int64_t d = E / heads;
        auto * q = proj(bh, 0);
        auto * k = proj(th, 1);
        auto * v = proj(th, 2);
        auto * q4 = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, q, d, heads, T), 0, 2, 1, 3));
        auto * k4 = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, k, d, heads, L), 0, 2, 1, 3));
        auto * vt = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, v, d, heads, L), 1, 2, 0, 3));
        auto * p = ggml_soft_max(g, ggml_scale(g, ggml_mul_mat(g, k4, q4), 1.0F / std::sqrt(static_cast<float>(d))));
        auto * o = ggml_mul_mat(g, vt, p);
        o = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, o, 0, 2, 1, 3)), E, T);
        o = ggml_relu(g, linear_ct(g, o, "tq.qf0.cross_attn.out_proj.weight", "tq.qf0.cross_attn.out_proj.bias"));
        ggml_tensor * logits = nullptr;
        for (int f = 0; f < 5; ++f) {
            const auto name = "tq.qf0.linears." + std::to_string(f);
            auto * l = linear_ct(g, o, name + ".weight", name + ".bias"); // [6, T]
            l = ggml_reshape_3d(g, l, 1, l->ne[0], T);
            logits = logits ? ggml_concat(g, logits, l, 0) : l;
        }
        gr->output(logits); // [5, 6, T]
        gr->finish("GigaEdge TTS text encoder");
        return keep(text_graphs, std::make_pair(L, T), std::move(gr));
    }

    Graph & prior_graph(int64_t L) {
        if (auto * cached = prior_graphs.find(L)) {
            return **cached;
        }
        auto gr = begin_graph(prior_graphs);
        auto * g = gr->nodes.get();
        auto * text = gr->input(GGML_TYPE_F32, kChannels, L);
        auto * x = text;
        for (int f = 0; f < 5; ++f) {
            auto * labels = gr->input(GGML_TYPE_I32, L);
            x = ggml_concat(g, x, ggml_get_rows(g, w("ft.enc_p.qf0.q_embeddings." + std::to_string(f) + ".weight"), labels),
                            0);
        }
        x = encoder_layer(g, x, "ft.enc_p.q_conditional_block", 0, 2); // [212, L]
        gr->output(x);
        gr->finish("GigaEdge TTS prior encoder");
        return keep(prior_graphs, L, std::move(gr));
    }

    Graph & stats_graph(int64_t L) {
        if (auto * cached = stats_graphs.find(L)) {
            return **cached;
        }
        auto gr = begin_graph(stats_graphs);
        auto * g = gr->nodes.get();
        auto * h = gr->input(GGML_TYPE_F32, kPriorChannels, L);
        auto * sentence = gr->input(GGML_TYPE_F32, kPriorChannels, 1);
        auto * speaker_id = gr->input(GGML_TYPE_I32, 1);
        auto * x = ggml_add(g, h, sentence);
        gr->output(conv1x1_ct(g, x, "ft.enc_p.proj")); // [384, L]
        auto * d = ggml_add(g, conv1x1_ct(g, x, "ft.dp.pre"),
                            conv1x1_ct(g, speaker_embedding(g, "ft", speaker_id), "ft.dp.cond"));
        auto * y = dds_tc(g, tr(g, d), "ft.dp.convs");
        y = conv_tc(g, y, "ft.dp.proj", 0, 0);
        gr->output(y); // [L, 212] TC
        gr->finish("GigaEdge TTS prior statistics");
        return keep(stats_graphs, L, std::move(gr));
    }

    Graph & dp_graph(int64_t L, int flow) {
        if (auto * cached = dp_graphs.find(std::make_pair(L, flow))) {
            return **cached;
        }
        auto gr = begin_graph(dp_graphs);
        auto * g = gr->nodes.get();
        auto * x0 = gr->input(GGML_TYPE_F32, L, 1);
        auto * cond = gr->input(GGML_TYPE_F32, L, kPriorChannels);
        const auto prefix = "ft.dp.flows." + std::to_string(flow);
        auto * h = ggml_add(g, conv_tc(g, x0, prefix + ".pre", 0, 0), cond);
        h = dds_tc(g, h, prefix + ".convs");
        gr->output(conv_tc(g, h, prefix + ".proj", 0, 0)); // [L, 29]
        gr->finish("GigaEdge TTS duration flow");
        return keep(dp_graphs, std::make_pair(L, flow), std::move(gr));
    }

    // Frames of a flow graph for a window of W: rounded up to a multiple of 4 so that the matrix products of its
    // convolutions take the blocked GEMM path. The extra frames are masked out (zero input, as the right padding of
    // the window) and never read; the states are taken at the true window.
    static int64_t flow_frames(int64_t W) {
        return (W + 3) / 4 * 4;
    }

    // A flow window of W frames: x [Wp, 192] TC, the valid frames as a mask, 16 states [2, 192] in and out.
    Graph & flow_graph(int64_t window) {
        auto & slot = flow_graphs[window];
        if (slot) {
            return *slot;
        }
        const int64_t overlap = assets->voice.flow_overlap;
        const int64_t W = flow_frames(window);
        auto gr = begin_graph();
        auto * g = gr->nodes.get();
        auto * x = gr->input(GGML_TYPE_F32, W, kChannels);
        auto * mask = gr->input(GGML_TYPE_F32, W, 1);
        auto * speaker_id = gr->input(GGML_TYPE_I32, 1);
        auto * reverse = gr->input(GGML_TYPE_I32, kChannels);
        std::vector<ggml_tensor *> states;
        for (int64_t i = 0; i < 4 * kFlowLayers; ++i) {
            states.push_back(gr->input(GGML_TYPE_F32, kFlowStateFrames, kChannels));
        }
        auto * gvec = speaker_embedding(g, "fl", speaker_id);
        const int64_t half = kChannels / 2;
        std::vector<ggml_tensor *> new_states;
        int index = 0;
        for (const int flow : {6, 4, 2, 0}) {
            const auto prefix = "fl.flow.flows." + std::to_string(flow);
            x = ggml_get_rows(g, x, reverse);
            auto * x0 = ggml_view_2d(g, x, W, half, x->nb[1], 0);
            auto * x1 = ggml_view_2d(g, x, W, half, x->nb[1], half * x->nb[1]);
            auto * h = ggml_mul(g, direct(prefix + ".pre") ? direct_conv(g, x0, nullptr, prefix + ".pre", 0)
                                                            : conv_tc(g, ggml_cont(g, x0), prefix + ".pre", 0, 0),
                                mask);
            auto * cond = conv1x1_ct(g, gvec, prefix + ".enc.cond_layer"); // [1536, 1]
            cond = ggml_reshape_2d(g, cond, 1, cond->ne[0]);
            ggml_tensor * out = nullptr;
            for (int64_t layer = 0; layer < kFlowLayers; ++layer) {
                const auto l = std::to_string(layer);
                new_states.push_back(ggml_cont(g, ggml_view_2d(g, h, kFlowStateFrames, kChannels, h->nb[1],
                                                                static_cast<size_t>(window - overlap - kFlowStateFrames) *
                                                                    sizeof(float))));
                auto * state = states[static_cast<size_t>(index++)];
                const auto in_layer = prefix + ".enc.in_layers." + l;
                auto * y = direct(in_layer)
                               ? direct_conv(g, h, state, in_layer, static_cast<int>(kFlowStateFrames))
                               : conv_tc(g, ggml_concat(g, state, h, 0), in_layer, 0, static_cast<int>(kFlowStateFrames));
                ggml_tensor * acts = nullptr;
                if (direct(in_layer)) {
                    acts = modules::conv1d_direct::gate_tanh_sigmoid(
                        g, y, ggml_view_1d(g, cond, 2 * kChannels,
                                           static_cast<size_t>(layer) * 2 * kChannels * cond->nb[1]),
                        direct_isa);
                } else {
                    y = ggml_add(g, y, ggml_view_2d(g, cond, 1, 2 * kChannels, cond->nb[1],
                                                     static_cast<size_t>(layer) * 2 * kChannels * cond->nb[1]));
                    auto * t = ggml_tanh(g, ggml_view_2d(g, y, W, kChannels, y->nb[1], 0));
                    auto * s = ggml_sigmoid(g, ggml_view_2d(g, y, W, kChannels, y->nb[1], kChannels * y->nb[1]));
                    acts = ggml_mul(g, t, s);
                }
                const auto res_skip = prefix + ".enc.res_skip_layers." + l;
                auto * rs = direct(res_skip) ? direct_conv(g, acts, nullptr, res_skip, 0) : conv_tc(g, acts, res_skip, 0, 0);
                if (layer + 1 < kFlowLayers) {
                    h = ggml_mul(g, ggml_add(g, h, ggml_view_2d(g, rs, W, kChannels, rs->nb[1], 0)), mask);
                    auto * skip = ggml_view_2d(g, rs, W, kChannels, rs->nb[1], kChannels * rs->nb[1]);
                    out = out ? ggml_add(g, out, skip) : ggml_cont(g, skip);
                } else {
                    out = ggml_add(g, out, rs);
                }
            }
            out = ggml_mul(g, out, mask);
            auto * m = ggml_mul(g, direct(prefix + ".post") ? direct_conv(g, out, nullptr, prefix + ".post", 0)
                                                             : conv_tc(g, out, prefix + ".post", 0, 0),
                                mask);
            auto * x1n = ggml_mul(g, ggml_sub(g, x1, m), mask);
            x = ggml_concat(g, ggml_cont(g, x0), x1n, 1);
        }
        gr->output(x);
        for (auto * state : new_states) {
            gr->output(state);
        }
        gr->finish("GigaEdge TTS flow");
        own_params(*gr);
        slot = std::move(gr);
        return *slot;
    }

    // The decoder window: x [N, 192] TC and the states of every streaming convolution.
    Graph & decoder_window_graph() {
        if (decoder_graph) {
            return *decoder_graph;
        }
        const int64_t N = assets->voice.num_frames;
        const int64_t overlap = assets->voice.decoder_overlap;
        auto gr = begin_graph();
        auto * g = gr->nodes.get();
        auto * x = gr->input(GGML_TYPE_F32, N, kChannels);
        auto * speaker_id = gr->input(GGML_TYPE_I32, 1);
        std::vector<ggml_tensor *> new_states;
        // A convolution with a left state of `half` frames of its input and `half` zero frames on the right.
        auto streaming_conv = [&](ggml_tensor * input, const std::string & prefix, int dilation, int64_t scale,
                                  bool bias) {
            auto * kernel = w(prefix + ".weight");
            const int64_t half = (kernel->ne[0] - 1) * dilation / 2;
            const int64_t length = input->ne[0];
            const int64_t channels = input->ne[1];
            auto * state = gr->input(GGML_TYPE_F32, half, channels);
            new_states.push_back(ggml_cont(g, ggml_view_2d(g, input, half, channels, input->nb[1],
                                                            static_cast<size_t>(length - half - overlap * scale) *
                                                                sizeof(float))));
            auto * cat = ggml_concat(g, state, input, 0);
            return conv_tc(g, cat, prefix, 0, static_cast<int>(half), dilation, bias);
        };
        auto * gvec = speaker_embedding(g, "dc", speaker_id);
        auto * cond = conv1x1_ct(g, gvec, "dc.dec.cond");
        const int strides[4] = {8, 8, 2, 2};
        if (direct("dc.dec.conv_pre")) {
            // The same window through conv1d_direct. A leaky ReLU before a convolution is applied as its input is
            // gathered (the state stays activated, as in the graph below); the one after convs1, the bias and the
            // residual add of convs2 when the tile is stored. The states are taken in the same order as below.
            auto state_of = [&](ggml_tensor * input, int64_t half, int64_t scale, float pre_slope) {
                const int64_t length = input->ne[0];
                const int64_t channels = input->ne[1];
                auto * state = gr->input(GGML_TYPE_F32, half, channels);
                auto * view = ggml_cont(g, ggml_view_2d(g, input, half, channels, input->nb[1],
                                                        static_cast<size_t>(length - half - overlap * scale) *
                                                            sizeof(float)));
                new_states.push_back(pre_slope != 1.0F ? ggml_leaky_relu(g, view, pre_slope, false) : view);
                return state;
            };
            auto conv = [&](ggml_tensor * input, const std::string & prefix, int dilation, int64_t scale, bool bias,
                            float pre_slope, float post_slope, ggml_tensor * residual) {
                const int64_t half = (packed.at(prefix).kernel - 1) * dilation / 2;
                auto * state = state_of(input, half, scale, pre_slope);
                return direct_conv(g, input, state, prefix, static_cast<int>(half), dilation, bias, pre_slope, post_slope,
                                   residual);
            };
            auto * y = ggml_add(g, conv(x, "dc.dec.conv_pre", 1, 1, true, 1.0F, 1.0F, nullptr),
                                ggml_reshape_2d(g, cond, 1, cond->ne[0]));
            int64_t scale = 1;
            for (int stage = 0; stage < 4; ++stage) {
                const int64_t length = y->ne[0];
                auto * state = state_of(y, 1, scale, 0.1F);
                const auto prefix = "dc.dec.ups." + std::to_string(stage);
                const int stride = strides[stage];
                const int64_t crop = (packed.at(prefix).kernel - stride + 2 * stride) / 2;
                auto * up = direct_conv_transpose(g, y, state, prefix, stride, 1, crop, length * stride, 0.1F);
                scale *= stride;
                ggml_tensor * sum = nullptr;
                for (int block = 0; block < 3; ++block) {
                    const auto rb = "dc.dec.resblocks." + std::to_string(stage * 3 + block);
                    auto * xr = up;
                    const int dilations[3] = {1, 3, 5};
                    for (int c = 0; c < 3; ++c) {
                        auto * t = conv(xr, rb + ".convs1." + std::to_string(c), dilations[c], scale, true, 0.1F, 0.1F,
                                        nullptr);
                        xr = conv(t, rb + ".convs2." + std::to_string(c), 1, scale, true, 1.0F, 1.0F, xr);
                    }
                    sum = sum ? ggml_add(g, sum, xr) : xr;
                }
                y = ggml_scale(g, sum, 1.0F / 3.0F);
            }
            y = conv(y, "dc.dec.conv_post", 1, scale, false, 0.01F, 1.0F, nullptr);
            gr->output(y); // [N * 256, 1]
            for (auto * state : new_states) {
                gr->output(state);
            }
            gr->finish("GigaEdge TTS decoder");
            decoder_states = new_states.size();
            own_params(*gr);
            decoder_graph = std::move(gr);
            return *decoder_graph;
        }
        auto * y = ggml_add(g, streaming_conv(x, "dc.dec.conv_pre", 1, 1, true), ggml_reshape_2d(g, cond, 1, cond->ne[0]));
        int64_t scale = 1;
        for (int stage = 0; stage < 4; ++stage) {
            auto * a = ggml_leaky_relu(g, y, 0.1F, false);
            const int64_t length = a->ne[0];
            const int64_t channels = a->ne[1];
            auto * state = gr->input(GGML_TYPE_F32, 1, channels);
            new_states.push_back(ggml_cont(g, ggml_view_2d(g, a, 1, channels, a->nb[1],
                                                            static_cast<size_t>(length - 1 - overlap * scale) *
                                                                sizeof(float))));
            const auto prefix = "dc.dec.ups." + std::to_string(stage);
            auto * kernel = w(prefix + ".weight"); // [K, Cout, Cin]
            const int64_t K = kernel->ne[0];
            const int stride = strides[stage];
            const int64_t out_channels = kernel->ne[1];
            const int64_t crop = (K - stride + 2 * stride) / 2; // the ONNX pads of the transposed convolution
            auto * cat = ggml_pad_ext(g, ggml_concat(g, state, a, 0), 0, 1, 0, 0, 0, 0, 0, 0);
            auto * up = ggml_conv_transpose_1d(g, kernel, ggml_cont(g, cat), stride, 0, 1);
            const int64_t full = up->ne[0];
            up = ggml_reshape_2d(g, up, full, out_channels);
            up = ggml_cont(g, ggml_view_2d(g, up, length * stride, out_channels, up->nb[1],
                                           static_cast<size_t>(crop) * sizeof(float)));
            up = bias_tc(g, up, prefix + ".bias");
            scale *= stride;
            ggml_tensor * sum = nullptr;
            for (int block = 0; block < 3; ++block) {
                const auto rb = "dc.dec.resblocks." + std::to_string(stage * 3 + block);
                auto * xr = up;
                const int dilations[3] = {1, 3, 5};
                for (int c = 0; c < 3; ++c) {
                    auto * t = ggml_leaky_relu(g, xr, 0.1F, false);
                    t = streaming_conv(t, rb + ".convs1." + std::to_string(c), dilations[c], scale, true);
                    t = ggml_leaky_relu(g, t, 0.1F, false);
                    t = streaming_conv(t, rb + ".convs2." + std::to_string(c), 1, scale, true);
                    xr = ggml_add(g, t, xr);
                }
                sum = sum ? ggml_add(g, sum, xr) : xr;
            }
            y = ggml_scale(g, sum, 1.0F / 3.0F);
        }
        y = ggml_leaky_relu(g, y, 0.01F, false);
        y = streaming_conv(y, "dc.dec.conv_post", 1, scale, false);
        gr->output(y); // [N * 256, 1]
        for (auto * state : new_states) {
            gr->output(state);
        }
        gr->finish("GigaEdge TTS decoder");
        decoder_states = new_states.size();
        own_params(*gr);
        decoder_graph = std::move(gr);
        return *decoder_graph;
    }
};

GigaEdgeAcoustic::GigaEdgeAcoustic(std::shared_ptr<const GigaEdgeTtsAssets> assets, core::BackendConfig backend,
                                   modules::conv1d_direct::Policy conv1d_direct)
    : state_(std::make_unique<State>()) {
    auto & s = *state_;
    s.assets = std::move(assets);
    backend.threads = std::max(1, backend.threads);
    s.backend = core::init_backend(backend);
    s.backend_type = core::backend_type(s.backend);
    core::set_backend_threads(s.backend, backend.threads);
    const auto & source = *s.assets->weights;
    s.store = std::make_shared<core::BackendWeightStore>(s.backend, s.backend_type, "gigaedge_tts.weights",
                                                         kWeightArenaBytes);
    // The convolutions of the flow and the decoder for conv1d_direct: packed instead of loaded as they are. The op is a
    // ggml-cpu custom op, so other backends keep the ggml graphs.
    try {
        s.direct_isa = modules::conv1d_direct::select(conv1d_direct, s.backend_type);
    } catch (const std::invalid_argument & e) {
        throw std::runtime_error(std::string("GigaEdge TTS gigaedge_tts.conv1d_direct (backend ") +
                                 ggml_backend_name(s.backend) + "): " + e.what());
    }
    const bool use_direct = s.direct_isa != modules::conv1d_direct::Isa::Off;
    auto packable = [](const std::string & name) {
        const auto ends_with = [&](const char * tail) {
            const std::string t(tail);
            return name.size() > t.size() && name.compare(name.size() - t.size(), t.size(), t) == 0;
        };
        if (!ends_with(".weight") || name.rfind("ts.", 0) == 0 || name.rfind("th.", 0) == 0 ||
            name.rfind("th2.", 0) == 0) {
            return false;
        }
        if (name.rfind("dc.dec.", 0) == 0) {
            return name != "dc.dec.cond.weight";
        }
        if (name.rfind("fl.flow.flows.", 0) == 0) {
            return name.find(".cond_layer.") == std::string::npos;
        }
        // the convolutions of conv_tc in the text encoder, the prior, the duration predictor and the pause predictor
        return name.find(".ffn_layers.") != std::string::npos || name.find(".convs_1x1.") != std::string::npos ||
               name.rfind("pp.conv", 0) == 0 || name == "ft.dp.proj.weight" ||
               (name.rfind("ft.dp.flows.", 0) == 0 &&
                (name.find(".pre.weight") != std::string::npos || name.find(".proj.weight") != std::string::npos));
    };
    for (const auto & tensor : source.tensors()) {
        if (use_direct && packable(tensor.name) && tensor.shape.size() == 3) {
            const auto prefix = tensor.name.substr(0, tensor.name.size() - 7);
            const auto values = source.require_f32(tensor.name);
            State::PackedConv pc;
            std::vector<float> packed;
            if (prefix.rfind("dc.dec.ups.", 0) == 0) {
                const int strides[4] = {8, 8, 2, 2};
                const int stage = std::stoi(prefix.substr(11));
                pc.in_channels = tensor.shape[0]; // ConvTranspose1d [IC, OC, K]
                pc.out_channels = tensor.shape[1];
                pc.kernel = tensor.shape[2];
                packed = modules::conv1d_direct::pack_transposed_weight(values.data(), pc.in_channels, pc.out_channels,
                                                                         pc.kernel, strides[stage]);
            } else {
                pc.out_channels = tensor.shape[0]; // Conv1d [OC, IC, K]
                pc.in_channels = tensor.shape[1];
                pc.kernel = tensor.shape[2];
                packed = modules::conv1d_direct::pack_weight(values.data(), pc.out_channels, pc.in_channels, pc.kernel);
            }
            const auto count = static_cast<int64_t>(packed.size());
            pc.weight = s.store->make_f32(core::TensorShape::from_dims({count}), std::move(packed)).tensor;
            s.packed.emplace(prefix, pc);
            continue;
        }
        if (tensor.name.rfind("ft.enc_p.bert_tp.", 0) == 0 || tensor.name.rfind("pp.LSTM", 0) == 0 ||
            tensor.name == "pp.linear.weight" || tensor.name == "pp.linear.bias" ||
            tensor.name.rfind("ft.dp.flows.0.", 0) == 0 || tensor.name.rfind("ts.", 0) == 0 ||
            tensor.name.rfind("th.", 0) == 0 || tensor.name.rfind("th2.", 0) == 0) {
            continue; // host-side or the text models
        }
        // CUDA/HIP and Vulkan transpose convolution require F32 kernels, including for F16 packages.
        const bool f32_upsample =
            (core::uses_ggml_cuda_or_hip_backend(s.backend_type) || s.backend_type == core::BackendType::Vulkan) &&
            tensor.name.rfind("dc.dec.ups.", 0) == 0 && tensor.shape.size() == 3;
        s.weights.emplace(tensor.name, s.store->load_tensor(source, tensor.name,
                                                            f32_upsample ? assets::TensorStorageType::F32
                                                                         : assets::TensorStorageType::Native,
                                                            tensor.shape)
                                           .tensor);
    }
    s.store->upload();
    s.gru_text_w = source.require_f32("ft.enc_p.bert_tp.gru.GRU.W");
    s.gru_text_r = source.require_f32("ft.enc_p.bert_tp.gru.GRU.R");
    s.gru_text_b = source.require_f32("ft.enc_p.bert_tp.gru.GRU.B");
    s.gru_bert_w = source.require_f32("ft.enc_p.bert_tp.bert_gru.GRU.W");
    s.gru_bert_r = source.require_f32("ft.enc_p.bert_tp.bert_gru.GRU.R");
    s.gru_bert_b = source.require_f32("ft.enc_p.bert_tp.bert_gru.GRU.B");
    s.bert_tp_w = source.require_f32("ft.enc_p.bert_tp.linear.weight");
    s.bert_tp_b = source.require_f32("ft.enc_p.bert_tp.linear.bias");
    s.lstm_w = source.require_f32("pp.LSTM_18.W");
    s.lstm_r = source.require_f32("pp.LSTM_18.R");
    s.lstm_b = source.require_f32("pp.LSTM_18.B");
    s.pause_w = source.require_f32("pp.linear.weight");
    s.pause_b = source.require_f32("pp.linear.bias");
    const auto mean = source.require_f32("ft.dp.flows.0.m");
    const auto log_scale = source.require_f32("ft.dp.flows.0.Exp.0");
    for (size_t i = 0; i < 2; ++i) {
        s.affine_mean[i] = mean.at(i);
        s.affine_scale[i] = std::exp(log_scale.at(i));
    }
}

GigaEdgeAcoustic::~GigaEdgeAcoustic() {
    if (state_ && state_->backend != nullptr) {
        state_->flow_graphs.clear();
        state_->decoder_graph.reset();
        state_->bert_graphs.clear();
        state_->pause_graphs.clear();
        state_->text_graphs.clear();
        state_->prior_graphs.clear();
        state_->stats_graphs.clear();
        state_->dp_graphs.clear();
        state_->store.reset();
        core::cancel_unregister_backend(state_->backend);
        ggml_backend_free(state_->backend);
    }
}

int64_t GigaEdgeAcoustic::sample_rate() const {
    return state_->assets->voice.sample_rate;
}

std::vector<float> GigaEdgeAcoustic::bert(const std::vector<int32_t> & ids) {
    std::vector<float> out;
    out.reserve(ids.size() * kBertSize);
    for (size_t begin = 0; begin < ids.size(); begin += kBertWindow) {
        const auto count = std::min<size_t>(kBertWindow, ids.size() - begin);
        auto & graph = state_->bert_graph(static_cast<int64_t>(count));
        set_i32(graph.inputs[0], ids.data() + begin, count);
        graph.compute("GigaEdge TTS BERT");
        const auto values = get_f32(graph.outputs[0]);
        out.insert(out.end(), values.begin(), values.end());
    }
    return out;
}

std::vector<float> GigaEdgeAcoustic::pause_logits(const std::vector<float> & bert, int64_t tokens) {
    auto & s = *state_;
    auto & graph = s.pause_graph(tokens);
    set_f32(graph.inputs[0], bert.data(), bert.size());
    graph.compute("GigaEdge TTS pause model");
    const auto features = get_f32(graph.outputs[0]); // [T][128]
    constexpr int64_t H = 128;
    std::vector<float> both(static_cast<size_t>(tokens * 2 * H));
    lstm(s.lstm_w.data(), s.lstm_r.data(), s.lstm_b.data(), features.data(), tokens, H, H, false, both.data(), 2 * H);
    lstm(s.lstm_w.data() + 4 * H * H, s.lstm_r.data() + 4 * H * H, s.lstm_b.data() + 8 * H, features.data(), tokens,
         H, H, true, both.data() + H, 2 * H);
    std::vector<float> out(static_cast<size_t>(tokens * 2));
    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t c = 0; c < 2; ++c) {
            double sum = s.pause_b[static_cast<size_t>(c)];
            for (int64_t k = 0; k < 2 * H; ++k) {
                sum += static_cast<double>(s.pause_w[static_cast<size_t>(c * 2 * H + k)]) * both[static_cast<size_t>(t * 2 * H + k)];
            }
            out[static_cast<size_t>(t * 2 + c)] = static_cast<float>(sum);
        }
    }
    return out;
}

GigaEdgeAcoustic::TextOutput GigaEdgeAcoustic::text_qf0(const std::vector<int32_t> & symbols,
                                                        const std::vector<float> & bert, int64_t tokens,
                                                        int64_t speaker) {
    const auto L = static_cast<int64_t>(symbols.size());
    auto & graph = state_->text_graph(L, tokens);
    set_i32(graph.inputs[0], symbols.data(), symbols.size());
    set_f32(graph.inputs[1], bert.data(), bert.size());
    const int32_t speaker_id = static_cast<int32_t>(speaker);
    set_i32(graph.inputs[2], &speaker_id, 1);
    graph.compute("GigaEdge TTS text encoder");
    return {get_f32(graph.outputs[0]), get_f32(graph.outputs[1])};
}

GigaEdgeAcoustic::PriorOutput GigaEdgeAcoustic::full_text(const std::vector<float> & text_emb,
                                                          const std::vector<int32_t> & labels,
                                                          const std::vector<float> & bert, int64_t tokens,
                                                          int64_t speaker, const std::vector<float> & length_scale,
                                                          float noise_scale_w, uint32_t seed) {
    auto & s = *state_;
    const int64_t L = static_cast<int64_t>(text_emb.size()) / kChannels;
    const int64_t features = 5;
    if (static_cast<int64_t>(labels.size()) != L * features || static_cast<int64_t>(length_scale.size()) != L) {
        throw std::runtime_error("GigaEdge TTS prior inputs do not match the symbols");
    }
    auto & prior = s.prior_graph(L);
    set_f32(prior.inputs[0], text_emb.data(), text_emb.size());
    for (int64_t f = 0; f < features; ++f) {
        std::vector<int32_t> column(static_cast<size_t>(L));
        for (int64_t i = 0; i < L; ++i) {
            column[static_cast<size_t>(i)] = labels[static_cast<size_t>(i * features + f)];
        }
        set_i32(prior.inputs[static_cast<size_t>(1 + f)], column.data(), column.size());
    }
    prior.compute("GigaEdge TTS prior encoder");
    const auto h = get_f32(prior.outputs[0]); // [L][212]

    // The sentence vector: the last states of the two GRUs, through the linear layer.
    constexpr int64_t H = 64;
    const auto text_state = gru_last(s.gru_text_w, s.gru_text_r, s.gru_text_b, h.data(), L, kPriorChannels, H);
    const auto bert_state = gru_last(s.gru_bert_w, s.gru_bert_r, s.gru_bert_b, bert.data(), tokens, kBertSize, H);
    std::vector<float> sentence(kPriorChannels);
    for (int64_t o = 0; o < kPriorChannels; ++o) {
        double sum = s.bert_tp_b[static_cast<size_t>(o)];
        const float * row = s.bert_tp_w.data() + o * 2 * H;
        for (int64_t k = 0; k < H; ++k) {
            sum += static_cast<double>(row[k]) * text_state[static_cast<size_t>(k)];
            sum += static_cast<double>(row[H + k]) * bert_state[static_cast<size_t>(k)];
        }
        sentence[static_cast<size_t>(o)] = static_cast<float>(sum);
    }

    auto & stats = s.stats_graph(L);
    set_f32(stats.inputs[0], h.data(), h.size());
    set_f32(stats.inputs[1], sentence.data(), sentence.size());
    const int32_t speaker_id = static_cast<int32_t>(speaker);
    set_i32(stats.inputs[2], &speaker_id, 1);
    stats.compute("GigaEdge TTS prior statistics");
    const auto stat_values = get_f32(stats.outputs[0]); // [L][384]
    const auto conditioning = get_f32(stats.outputs[1]); // [212][L]

    PriorOutput out;
    out.m_p.resize(static_cast<size_t>(kChannels * L));
    out.logs_p.resize(static_cast<size_t>(kChannels * L));
    for (int64_t i = 0; i < L; ++i) {
        for (int64_t c = 0; c < kChannels; ++c) {
            out.m_p[static_cast<size_t>(c * L + i)] = stat_values[static_cast<size_t>(i * 2 * kChannels + c)];
            out.logs_p[static_cast<size_t>(c * L + i)] = stat_values[static_cast<size_t>(i * 2 * kChannels + kChannels + c)];
        }
    }

    // The stochastic duration predictor in reverse: flip, spline flows 7, 5, 3 with flips, the elementwise affine.
    auto z = sampling::generate_normal_noise(static_cast<size_t>(2 * L), seed);
    for (auto & value : z) {
        value *= noise_scale_w;
    }
    auto flip = [&]() {
        for (int64_t i = 0; i < L; ++i) {
            std::swap(z[static_cast<size_t>(i)], z[static_cast<size_t>(L + i)]);
        }
    };
    flip();
    const float scale = 1.0F / std::sqrt(static_cast<float>(kPriorChannels));
    for (const int flow : {7, 5, 3}) {
        auto & graph = s.dp_graph(L, flow);
        set_f32(graph.inputs[0], z.data(), static_cast<size_t>(L));
        set_f32(graph.inputs[1], conditioning.data(), conditioning.size());
        graph.compute("GigaEdge TTS duration flow");
        const auto parameters = get_f32(graph.outputs[0]); // [29][L]
        for (int64_t i = 0; i < L; ++i) {
            float widths[kSplineBins];
            float heights[kSplineBins];
            float derivatives[kSplineBins - 1];
            for (int k = 0; k < kSplineBins; ++k) {
                widths[k] = parameters[static_cast<size_t>(k * L + i)] * scale;
                heights[k] = parameters[static_cast<size_t>((kSplineBins + k) * L + i)] * scale;
            }
            for (int k = 0; k < kSplineBins - 1; ++k) {
                derivatives[k] = parameters[static_cast<size_t>((2 * kSplineBins + k) * L + i)];
            }
            auto & value = z[static_cast<size_t>(L + i)];
            value = inverse_rational_quadratic(value, widths, heights, derivatives);
        }
        flip();
    }
    out.w_ceil.resize(static_cast<size_t>(L));
    double total = 0.0;
    for (int64_t i = 0; i < L; ++i) {
        const float log_w = (z[static_cast<size_t>(i)] - s.affine_mean[0]) * s.affine_scale[0];
        float value = std::ceil(std::exp(log_w) * length_scale[static_cast<size_t>(i)]);
        if (!std::isfinite(value)) {
            value = 1.0F;
        }
        out.w_ceil[static_cast<size_t>(i)] = value;
        total += value;
    }
    out.spec_frames = std::max<int64_t>(1, static_cast<int64_t>(std::max(1.0, total)));
    return out;
}

void GigaEdgeAcoustic::reset() {
    auto & s = *state_;
    if (s.flow_ms > 0.0) {
        debug::timing_log_scalar("gigaedge_tts.flow_graph_ms", s.flow_ms);
        debug::timing_log_scalar("gigaedge_tts.decoder_graph_ms", s.decoder_ms);
    }
    s.flow_ms = 0.0;
    s.decoder_ms = 0.0;
    s.z_p.clear();
    s.frames = 0;
    s.audio_frames_left = 0;
    s.step = 0;
    s.decoder_count = 0;
    s.flow_out.clear();
}

void GigaEdgeAcoustic::start(const PriorOutput & prior, int64_t speaker, float noise_scale, uint32_t seed, float gain) {
    auto & s = *state_;
    reset();
    const auto L = static_cast<int64_t>(prior.w_ceil.size());
    double total = 0.0;
    for (const float value : prior.w_ceil) {
        if (!std::isfinite(value) || value < 0.0F) {
            throw std::runtime_error("GigaEdge TTS duration predictor gave a broken duration");
        }
        total += value;
    }
    const int64_t spec = prior.spec_frames;
    const double max_frames = static_cast<double>(kMaxFramesPerSymbol) * static_cast<double>(L);
    if (total > max_frames || static_cast<double>(spec) > max_frames) {
        throw std::runtime_error("GigaEdge TTS duration predictor gave too many frames");
    }
    const int64_t audio_frames = std::min<int64_t>(std::llround(total), spec);
    if (audio_frames <= 0) {
        return;
    }
    // The length regulator: frame f takes the prior of the symbol whose cumulative duration first exceeds f.
    auto noise = sampling::generate_normal_noise(static_cast<size_t>(kChannels * spec), seed);
    s.z_p.assign(static_cast<size_t>(kChannels * spec), 0.0F);
    std::vector<int64_t> symbol_of(static_cast<size_t>(spec), -1);
    double cumulative = 0.0;
    int64_t frame = 0;
    for (int64_t i = 0; i < L && frame < spec; ++i) {
        cumulative += prior.w_ceil[static_cast<size_t>(i)];
        while (frame < spec && static_cast<double>(frame) < cumulative) {
            symbol_of[static_cast<size_t>(frame++)] = i;
        }
    }
    for (int64_t c = 0; c < kChannels; ++c) {
        for (int64_t f = 0; f < spec; ++f) {
            const auto i = symbol_of[static_cast<size_t>(f)];
            float mean = 0.0F;
            float log_scale = 0.0F;
            if (i >= 0) {
                mean = prior.m_p[static_cast<size_t>(c * L + i)];
                log_scale = prior.logs_p[static_cast<size_t>(c * L + i)];
            }
            const auto at = static_cast<size_t>(c * spec + f);
            s.z_p[at] = mean + noise[at] * std::exp(log_scale) * noise_scale;
        }
    }
    s.frames = spec;
    s.audio_frames_left = audio_frames;
    s.speaker = speaker;
    s.gain = gain;
    s.flow_state.assign(static_cast<size_t>(4 * kFlowLayers),
                        std::vector<float>(static_cast<size_t>(kFlowStateFrames * kChannels), 0.0F));
    auto & decoder = s.decoder_window_graph();
    s.decoder_state.clear();
    for (size_t i = 0; i < s.decoder_states; ++i) {
        s.decoder_state.emplace_back(static_cast<size_t>(ggml_nelements(decoder.inputs[2 + i])), 0.0F);
    }
    s.decoder_frames.assign(static_cast<size_t>(kChannels * s.assets->voice.num_frames), 0.0F);
}

bool GigaEdgeAcoustic::finished() const {
    return state_->audio_frames_left <= 0;
}

const std::vector<float> & GigaEdgeAcoustic::latent() const {
    return state_->z_p;
}

const std::vector<float> & GigaEdgeAcoustic::flow_outputs() const {
    return state_->flow_out;
}

std::vector<float> GigaEdgeAcoustic::next_chunk() {
    auto & s = *state_;
    std::vector<float> chunk;
    if (finished()) {
        return chunk;
    }
    const auto & voice = s.assets->voice;
    const int64_t N = voice.num_frames;
    const int64_t decoder_step = N - voice.decoder_overlap;
    const bool first = s.step == 0;
    const int64_t take = first ? N : decoder_step;
    const int64_t begin = first ? 0 : N + (s.step - 1) * decoder_step;
    const int64_t window = take + voice.flow_overlap;
    const int32_t speaker_id = static_cast<int32_t>(s.speaker);
    if (begin < s.frames) {
        auto & flow = s.flow_graph(window);
        const int64_t frames = State::flow_frames(window);
        std::vector<float> x(static_cast<size_t>(frames * kChannels), 0.0F);
        std::vector<float> mask(static_cast<size_t>(frames), 0.0F);
        const int64_t valid = std::min(window, s.frames - begin);
        for (int64_t c = 0; c < kChannels; ++c) {
            std::copy_n(s.z_p.data() + c * s.frames + begin, valid, x.data() + c * frames);
        }
        std::fill_n(mask.begin(), valid, 1.0F);
        set_f32(flow.inputs[0], x.data(), x.size());
        set_f32(flow.inputs[1], mask.data(), mask.size());
        set_i32(flow.inputs[2], &speaker_id, 1);
        std::vector<int32_t> reverse(kChannels);
        for (int64_t c = 0; c < kChannels; ++c) {
            reverse[static_cast<size_t>(c)] = static_cast<int32_t>(kChannels - 1 - c);
        }
        set_i32(flow.inputs[3], reverse.data(), reverse.size());
        for (size_t i = 0; i < s.flow_state.size(); ++i) {
            set_f32(flow.inputs[4 + i], s.flow_state[i].data(), s.flow_state[i].size());
        }
        const auto flow_start = std::chrono::steady_clock::now();
        flow.compute("GigaEdge TTS flow");
        s.flow_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - flow_start).count();
        const auto out = get_f32(flow.outputs[0]); // [192][frames]
        for (size_t i = 0; i < s.flow_state.size(); ++i) {
            s.flow_state[i] = get_f32(flow.outputs[1 + i]);
        }
        if (s.decoder_count + take > N) {
            throw std::runtime_error("GigaEdge TTS flow window overflows the decoder window");
        }
        for (int64_t c = 0; c < kChannels; ++c) {
            std::copy_n(out.data() + c * frames, take, s.decoder_frames.data() + c * N + s.decoder_count);
            s.flow_out.insert(s.flow_out.end(), out.begin() + c * frames, out.begin() + c * frames + window);
        }
        s.decoder_count += take;
    }
    auto & decoder = s.decoder_window_graph();
    set_f32(decoder.inputs[0], s.decoder_frames.data(), s.decoder_frames.size());
    set_i32(decoder.inputs[1], &speaker_id, 1);
    for (size_t i = 0; i < s.decoder_state.size(); ++i) {
        set_f32(decoder.inputs[2 + i], s.decoder_state[i].data(), s.decoder_state[i].size());
    }
    const auto decoder_start = std::chrono::steady_clock::now();
    decoder.compute("GigaEdge TTS decoder");
    s.decoder_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - decoder_start).count();
    const auto wav = get_f32(decoder.outputs[0]);
    for (size_t i = 0; i < s.decoder_state.size(); ++i) {
        s.decoder_state[i] = get_f32(decoder.outputs[1 + i]);
    }
    const int64_t per_frame = static_cast<int64_t>(wav.size()) / N;
    const int64_t ready = std::min(decoder_step, s.audio_frames_left);
    chunk.resize(static_cast<size_t>(ready * per_frame));
    for (size_t i = 0; i < chunk.size(); ++i) {
        const float value = wav[i] * s.gain;
        chunk[i] = std::isfinite(value) ? std::clamp(value, -1.0F, 1.0F) : 0.0F;
    }
    s.audio_frames_left -= ready;
    const int64_t kept = s.decoder_count > decoder_step ? s.decoder_count - decoder_step : 0;
    for (int64_t c = 0; c < kChannels; ++c) {
        float * row = s.decoder_frames.data() + c * N;
        std::copy(row + s.decoder_count - kept, row + s.decoder_count, row);
        std::fill(row + kept, row + N, 0.0F);
    }
    s.decoder_count = kept;
    ++s.step;
    return chunk;
}

}  // namespace engine::models::gigaedge_tts
