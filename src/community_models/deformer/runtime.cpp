#include "engine/community_models/deformer/runtime.h"

#include "engine/framework/audio/dsp.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::models::deformer {
namespace {

using core::TensorShape;
using core::TensorValue;
using modules::LinearWeights;
using modules::NormWeights;
using Storage = assets::TensorStorageType;

constexpr float kLayerNormEps = 1e-5F;
constexpr float kGroupNormEps = 1e-5F;
constexpr float kQkNormEps = 1e-6F;
constexpr float kRopeBase = 10000.0F;

// Upstream FIS-RoPE splits each head over two id axes (flat position, in-stream position), each
// rotating adjacent channel pairs. GGML's vision RoPE rotates channel i with i + head_dim/2 and
// takes its first head_dim/4 pairs from the first position stream, the next head_dim/4 from the
// second, restarting the frequency ladder per stream. Q/K channels are permuted inside each head
// at load time to that order; the attention scores and the RMS norm are invariant to it.
// Returns old channel index for each new channel index.
std::vector<int64_t> vision_rope_order(int64_t head_dim) {
    const int64_t half = head_dim / 2, quarter = head_dim / 4;
    std::vector<int64_t> order(static_cast<size_t>(head_dim));
    for (int64_t axis = 0; axis < 2; ++axis)
        for (int64_t pair = 0; pair < quarter; ++pair)
            for (int64_t component = 0; component < 2; ++component)
                order[static_cast<size_t>(component * half + axis * quarter + pair)] = axis * half + 2 * pair + component;
    return order;
}

// FIS-RoPE ids for n_streams concatenated streams of n_tokens tokens, in GGML's 4-stream layout.
std::vector<int32_t> stream_positions(int64_t n_streams, int64_t n_tokens) {
    const int64_t length = n_streams * n_tokens;
    std::vector<int32_t> ids(static_cast<size_t>(4 * length), 0);
    for (int64_t s = 0; s < n_streams; ++s)
        for (int64_t t = 0; t < n_tokens; ++t) {
            ids[static_cast<size_t>(s * n_tokens + t)] = static_cast<int32_t>(s * n_tokens + t);
            ids[static_cast<size_t>(length + s * n_tokens + t)] = static_cast<int32_t>(t);
        }
    return ids;
}

struct Positions {
    ggml_tensor * tensor = nullptr;
    std::vector<int32_t> values;
};

// Load-time packed weights. Convolutions over one axis of a channel-last activation are kept as
// per-tap (or per-patch) LinearWeights; the first tap of a forward convolution carries its bias.
struct AttentionWeights {
    NormWeights norm;
    LinearWeights qkv;            // Q/K rows permuted to the vision-RoPE channel order
    NormWeights q_norm, k_norm;   // permuted the same way
    LinearWeights out;
};
struct MlpWeights {
    NormWeights norm;
    LinearWeights fc1, fc2;
};
struct GatedLayerWeights {
    NormWeights norm_in, norm_hidden;
    LinearWeights value, gate;    // GLU halves of the k=3 expand convolution, taps stacked on input channels
    TensorValue depthwise;        // {3, hidden}
    TensorValue depthwise_bias;   // {hidden}
    LinearWeights project;
};
struct EncoderBand {
    std::vector<LinearWeights> taps;   // stride 1: one per tap; stride == kernel: one patch matrix
    std::vector<GatedLayerWeights> layers;
};
struct DecoderBand {
    std::vector<LinearWeights> taps;   // stride 1: one per tap; stride == kernel: all taps stacked on outputs
    TensorValue bias;
};
struct EncoderLevel {
    std::array<EncoderBand, 3> bands;
    modules::Conv2dWeights merge;         // 3x3 convolution over (F, T)
};
using DecoderLevel = std::array<DecoderBand, 3>;
struct FusionWeights {
    AttentionWeights attn;
    MlpWeights mlp;
    LinearWeights proj;
};
struct DemixBlockWeights {
    AttentionWeights time_attn, freq_attn;
    MlpWeights mlp;
};
struct Weights {
    std::array<EncoderLevel, 2> encoder;
    LinearWeights expand, contract;
    TensorValue embed, affine_scale, affine_shift;
    std::vector<DemixBlockWeights> blocks;
    std::array<FusionWeights, 2> fusions;
    DecoderLevel upsampler;               // shared by all slots
    std::vector<DecoderLevel> slot_upsamplers;
};

class WeightLoader {
public:
    WeightLoader(core::BackendWeightStore & store, const assets::TensorSource & source, Storage matrix_storage, core::BackendType backend)
        : store_(store), source_(source), matrix_(matrix_storage), backend_(backend) {}

    Weights load(const Config & c) {
        Weights w;
        for (size_t l = 0; l < 2; ++l) w.encoder[l] = encoder_level(c.levels[l], "encoder." + std::to_string(l));
        w.expand = linear("bottleneck.expand");
        w.contract = linear("bottleneck.contract");
        const auto embed = shape("bottleneck.embed");
        w.embed = store_.make_f32(TensorShape::from_dims({embed[0], embed[3]}), f32("bottleneck.embed"));
        for (const char * name : {"bottleneck.affine_scale", "bottleneck.affine_shift"}) {
            const auto s = shape(name);
            auto value = store_.make_f32(TensorShape::from_dims({s[0], 1, s[3]}), f32(name));
            (std::string(name).find("scale") != std::string::npos ? w.affine_scale : w.affine_shift) = value;
        }
        for (int64_t layer = 0; layer < c.demix_layers; ++layer) {
            const auto prefix = "bottleneck.blocks." + std::to_string(layer);
            w.blocks.push_back({attention(prefix + ".time_attn"), attention(prefix + ".freq_attn"), mlp(prefix + ".mlp")});
        }
        for (size_t f = 0; f < 2; ++f) {
            const auto prefix = "fusions." + std::to_string(f);
            w.fusions[f] = {attention(prefix + ".attn"), mlp(prefix + ".mlp"), linear(prefix + ".proj")};
        }
        w.upsampler = decoder_level(c.levels[1], "upsamplers.0");
        for (int64_t k = 0; k < c.slots(); ++k)
            w.slot_upsamplers.push_back(decoder_level(c.levels[0], "upsamplers.1.slots." + std::to_string(k)));
        return w;
    }

private:
    std::vector<int64_t> shape(const std::string & name) const { return source_.require_metadata(name).shape; }
    std::vector<float> f32(const std::string & name) const { return source_.require_f32(name, shape(name)); }
    TensorValue vector(const std::string & name) {
        return modules::binding::f32_tensor_from_named_source(store_, source_, name);
    }
    TensorValue matrix(const std::string & source_name, int64_t rows, int64_t cols, std::vector<float> values) {
        const auto storage = store_.backend_safe_loaded_storage_type(source_, source_name, matrix_);
        return store_.make_from_f32(TensorShape::from_dims({rows, cols}), storage, std::move(values));
    }
    LinearWeights linear(const std::string & prefix) {
        const auto s = shape(prefix + ".weight");
        if (s.size() == 2) return modules::binding::linear_from_source(store_, source_, prefix, matrix_, s[0], s[1], true);
        // Pointwise Conv1d [out, in, 1].
        return {store_.load_tensor_as_shape(source_, prefix + ".weight", matrix_, s, TensorShape::from_dims({s[0], s[1]})),
                vector(prefix + ".bias")};
    }
    NormWeights norm(const std::string & prefix) {
        return modules::binding::norm_from_source(store_, source_, prefix, shape(prefix + ".weight")[0]);
    }
    bool fold_norm(const std::string & weight) const {
        if (backend_ != core::BackendType::Cuda && backend_ != core::BackendType::Hip &&
            backend_ != core::BackendType::Vulkan) return false;
        const auto type = assets::resolve_tensor_storage_type(source_, weight, matrix_);
        return type == Storage::F16 || type == Storage::BF16 || type == Storage::F32;
    }
    // LayerNorm's sole consumer is a projection. Fold its affine into W and b before upload.
    void fold_affine(const std::string & prefix, int64_t width, std::vector<float> & weights,
                     std::vector<float> & bias) const {
        const auto scale = source_.require_f32(prefix + ".weight", {width});
        const auto shift = source_.require_f32(prefix + ".bias", {width});
        for (size_t r = 0; r < bias.size(); ++r) {
            auto * row = weights.data() + r * width;
            double offset = bias[r];
            for (int64_t i = 0; i < width; ++i) {
                offset += row[i] * shift[i];
                row[i] *= scale[i];
            }
            bias[r] = static_cast<float>(offset);
        }
    }
    MlpWeights mlp(const std::string & prefix) {
        const auto first = prefix + ".mlp.0";
        if (!fold_norm(first + ".weight"))
            return {norm(prefix + ".norm"), linear(first), linear(prefix + ".mlp.2")};

        const auto width = shape(prefix + ".norm.weight").at(0);
        auto weights = source_.require_f32(first + ".weight", {4 * width, width});
        auto bias = source_.require_f32(first + ".bias", {4 * width});
        fold_affine(prefix + ".norm", width, weights, bias);
        return {{}, {matrix(first + ".weight", 4 * width, width, std::move(weights)),
                     store_.make_f32(TensorShape::from_dims({4 * width}), std::move(bias))}, linear(prefix + ".mlp.2")};
    }

    AttentionWeights attention(const std::string & prefix) {
        const auto base = prefix + ".attn";
        const int64_t width = shape(base + ".qkv.weight")[1];
        const int64_t heads = pick_num_heads(width), head_dim = width / heads;
        const auto order = vision_rope_order(head_dim);
        const auto weight = source_.require_f32(base + ".qkv.weight", {3 * width, width});
        const auto bias = source_.require_f32(base + ".qkv.bias", {3 * width});
        std::vector<float> packed_weight(weight.size()), packed_bias(bias.size());
        for (int64_t row = 0; row < 3 * width; ++row) {
            const int64_t part = row / width, head = (row % width) / head_dim, channel = row % head_dim;
            const int64_t source_row = part == 2 ? row : part * width + head * head_dim + order[static_cast<size_t>(channel)];
            std::copy_n(weight.begin() + source_row * width, width, packed_weight.begin() + row * width);
            packed_bias[static_cast<size_t>(row)] = bias[static_cast<size_t>(source_row)];
        }
        const auto scale = [&](const std::string & name) {
            const auto values = source_.require_f32(name, {head_dim});
            std::vector<float> permuted(static_cast<size_t>(head_dim));
            for (int64_t i = 0; i < head_dim; ++i) permuted[static_cast<size_t>(i)] = values[static_cast<size_t>(order[static_cast<size_t>(i)])];
            return NormWeights{store_.make_f32(TensorShape::from_dims({head_dim}), std::move(permuted)), std::nullopt};
        };
        AttentionWeights w;
        if (fold_norm(base + ".qkv.weight")) fold_affine(prefix + ".norm", width, packed_weight, packed_bias);
        else w.norm = norm(prefix + ".norm");
        w.qkv = {matrix(base + ".qkv.weight", 3 * width, width, std::move(packed_weight)),
                 store_.make_f32(TensorShape::from_dims({3 * width}), std::move(packed_bias))};
        w.q_norm = scale(base + ".q_norm.scale");
        w.k_norm = scale(base + ".k_norm.scale");
        w.out = linear(base + ".out");
        return w;
    }

    // sparse.py GatedConvLayer: Conv1d [2h, C, 3] -> GLU value/gate matrices {h, 3 * C}, tap outermost.
    GatedLayerWeights gated_layer(const std::string & prefix) {
        GatedLayerWeights w;
        w.norm_in = norm(prefix + ".norm_in");
        w.norm_hidden = norm(prefix + ".norm_hidden");
        const auto s = shape(prefix + ".expand.weight");
        const int64_t hidden = s[0] / 2, c = s[1], k = s[2];
        const auto values = f32(prefix + ".expand.weight");
        const auto bias = f32(prefix + ".expand.bias");
        for (int64_t part = 0; part < 2; ++part) {
            std::vector<float> packed(static_cast<size_t>(hidden * k * c));
            for (int64_t o = 0; o < hidden; ++o)
                for (int64_t i = 0; i < c; ++i)
                    for (int64_t t = 0; t < k; ++t)
                        packed[static_cast<size_t>((o * k + t) * c + i)] = values[static_cast<size_t>(((part * hidden + o) * c + i) * k + t)];
            LinearWeights half{matrix(prefix + ".expand.weight", hidden, k * c, std::move(packed)),
                               store_.make_f32(TensorShape::from_dims({hidden}),
                                               std::vector<float>(bias.begin() + part * hidden, bias.begin() + (part + 1) * hidden))};
            (part == 0 ? w.value : w.gate) = std::move(half);
        }
        // Depthwise Conv1d [h, 1, 3] -> {3, h}.
        const auto depthwise = f32(prefix + ".depthwise.weight");
        std::vector<float> packed(depthwise.size());
        for (int64_t o = 0; o < hidden; ++o)
            for (int64_t t = 0; t < 3; ++t) packed[static_cast<size_t>(t * hidden + o)] = depthwise[static_cast<size_t>(o * 3 + t)];
        w.depthwise = store_.make_f32(TensorShape::from_dims({3, hidden}), std::move(packed));
        w.depthwise_bias = vector(prefix + ".depthwise.bias");
        w.project = linear(prefix + ".project");
        return w;
    }

    EncoderLevel encoder_level(const Level & level, const std::string & prefix) {
        EncoderLevel w;
        for (size_t b = 0; b < 3; ++b) {
            const auto & band = level.bands[b];
            const auto name = prefix + ".band_convs." + std::to_string(b);
            // Conv2d [Cout, Cin, k, 1] over frequency.
            const auto s = shape(name + ".weight");
            const int64_t cout = s[0], cin = s[1], k = s[2];
            const auto values = f32(name + ".weight");
            auto & out = w.bands[b];
            if (band.stride == 1) {
                for (int64_t t = 0; t < k; ++t) {
                    std::vector<float> tap(static_cast<size_t>(cout * cin));
                    for (int64_t o = 0; o < cout; ++o)
                        for (int64_t c = 0; c < cin; ++c) tap[static_cast<size_t>(o * cin + c)] = values[static_cast<size_t>((o * cin + c) * k + t)];
                    out.taps.push_back({matrix(name + ".weight", cout, cin, std::move(tap)), std::nullopt});
                }
            } else {
                std::vector<float> patch(values.size());
                for (int64_t o = 0; o < cout; ++o)
                    for (int64_t c = 0; c < cin; ++c)
                        for (int64_t t = 0; t < k; ++t)
                            patch[static_cast<size_t>((o * k + t) * cin + c)] = values[static_cast<size_t>((o * cin + c) * k + t)];
                out.taps.push_back({matrix(name + ".weight", cout, k * cin, std::move(patch)), std::nullopt});
            }
            out.taps.front().bias = vector(name + ".bias");
            for (int64_t d = 0; d < band.depth; ++d)
                out.layers.push_back(gated_layer(prefix + ".band_mixers." + std::to_string(b) + ".layers." + std::to_string(d)));
        }
        const auto merge = shape(prefix + ".merge.weight");
        w.merge = modules::binding::conv2d_from_source(store_, source_, prefix + ".merge", matrix_,
                                                        merge[0], merge[1], merge[2], merge[3], true);
        return w;
    }

    // sparse.py BandSplitUp: ConvTranspose2d [Cin, Cout, k, 1] over frequency.
    DecoderLevel decoder_level(const Level & level, const std::string & prefix) {
        DecoderLevel w;
        for (size_t b = 0; b < 3; ++b) {
            const auto name = prefix + ".band_convs." + std::to_string(b);
            const auto s = shape(name + ".weight");
            const int64_t cin = s[0], cout = s[1], k = s[2];
            const auto values = f32(name + ".weight");
            std::vector<float> packed(values.size());   // {k, Cout, Cin}
            for (int64_t c = 0; c < cin; ++c)
                for (int64_t o = 0; o < cout; ++o)
                    for (int64_t t = 0; t < k; ++t) packed[static_cast<size_t>((t * cout + o) * cin + c)] = values[static_cast<size_t>((c * cout + o) * k + t)];
            auto & out = w[b];
            if (level.bands[b].stride == 1) {
                for (int64_t t = 0; t < k; ++t)
                    out.taps.push_back({matrix(name + ".weight", cout, cin,
                                               std::vector<float>(packed.begin() + t * cout * cin,
                                                                  packed.begin() + (t + 1) * cout * cin)),
                                        std::nullopt});
            } else {
                out.taps.push_back({matrix(name + ".weight", k * cout, cin, std::move(packed)), std::nullopt});
            }
            out.bias = vector(name + ".bias");
        }
        return w;
    }

    core::BackendWeightStore & store_;
    const assets::TensorSource & source_;
    Storage matrix_;
    core::BackendType backend_;
};

// Builds the network graph. Activations use channel-last layouts: encoder/decoder features are
// ggml [C, T, F] (logical {F, T, C}); De-Mix streams are ggml [W, T, K, Fr].
class GraphBuilder {
public:
    GraphBuilder(core::ModuleBuildContext & ctx, const Config & config) : ctx_(ctx), g_(ctx.ggml), config_(config) {}

    void set_demix(bool enabled) { demix_ = enabled; }

    bool batched_demix() const { return demix_ && ctx_.backend_type == core::BackendType::Metal; }

    static TensorValue value(ggml_tensor * x) {
        return core::wrap_tensor(x, TensorShape::from_dims({x->ne[3], x->ne[2], x->ne[1], x->ne[0]}), x->type);
    }
    // Keep Metal De-Mix batches intact. Elsewhere a 2D projection lets GELU reuse the output in place.
    ggml_tensor * project(ggml_tensor * x, const LinearWeights & w) const {
        modules::LinearConfig config;
        config.out_features = w.weight.shape.dims[0];
        config.in_features = w.weight.shape.dims[1];
        config.use_bias = w.bias.has_value();
        // Metal and Vulkan narrow F32 matmul inputs to F16 by default; exact mode keeps them in F32.
        const bool f32_inputs = !demix_ && w.weight.type == GGML_TYPE_F32;
        config.metal_f32_activation_lowering = f32_inputs && ctx_.backend_type == core::BackendType::Metal;
        config.vulkan_f32_activation_lowering = f32_inputs && ctx_.backend_type == core::BackendType::Vulkan;
        config.preserve_batch_dims = batched_demix();
        const modules::LinearModule module(config);
        if (config.preserve_batch_dims) return module.build(ctx_, value(x), w).tensor;
        const int64_t in = x->ne[0], rows = ggml_nelements(x) / in;
        auto * matrix = ggml_n_dims(x) <= 2 ? x : ggml_reshape_2d(g_, x, in, rows);
        const auto run = [&](ggml_tensor * m) {
            return module.build(ctx_, core::wrap_tensor(m, TensorShape::from_dims({m->ne[1], in})), w).tensor;
        };
        const int64_t limit = rows_per_chunk(std::max(in, config.out_features));
        if (rows <= limit) return run(matrix);
        ggml_tensor * out = nullptr;
        for (int64_t start = 0; start < rows; start += limit)
            out = append_rows(out, run(row_slice(matrix, start, std::min(limit, rows - start))));
        return out;
    }
    // On Metal (M5 Max) a 2D matmul with an operand of 2 GiB or more returns NaN, and Vulkan rejects a
    // matmul whose buffers exceed its 4 GiB storage-buffer range. On those backends projections over
    // wide De-Mix activations are split by rows so that every operand stays below 2 GiB; other
    // backends take each projection whole.
    int64_t rows_per_chunk(int64_t width) const {
        if (ctx_.backend_type != core::BackendType::Metal && ctx_.backend_type != core::BackendType::Vulkan)
            return std::numeric_limits<int64_t>::max();
        return ((int64_t{1} << 31) - 1) / static_cast<int64_t>(sizeof(float) * width);
    }
    ggml_tensor * row_slice(ggml_tensor * matrix, int64_t start, int64_t count) const {
        return ggml_view_2d(g_, matrix, matrix->ne[0], count, matrix->nb[1], static_cast<size_t>(start) * matrix->nb[1]);
    }
    ggml_tensor * append_rows(ggml_tensor * out, ggml_tensor * part) const {
        return out == nullptr ? part : ggml_concat(g_, out, part, 1);
    }
    // project() reshaped back to the layout of x with the last dimension replaced.
    ggml_tensor * linear(ggml_tensor * x, const LinearWeights & w) const {
        auto * y = project(x, w);
        if (ggml_n_dims(x) <= 2 || batched_demix()) return y;
        return ggml_reshape_4d(g_, y, y->ne[0], x->ne[1], x->ne[2], x->ne[3]);
    }
    ggml_tensor * layer_norm(ggml_tensor * x, const NormWeights & w) const {
        modules::NormConfig config;
        config.hidden_size = x->ne[0];
        config.eps = kLayerNormEps;
        config.use_weight = w.weight.has_value();
        config.use_bias = w.bias.has_value();
        return modules::LayerNormModule(config).build(ctx_, value(x), w).tensor;
    }
    ggml_tensor * gelu(ggml_tensor * x) const { return modules::GeluModule().build(ctx_, value(x)).tensor; }

    // Slice of a contiguous tensor along its outermost used dimension (ne2).
    ggml_tensor * slice2(ggml_tensor * x, int64_t start, int64_t count) const {
        return ggml_view_3d(g_, x, x->ne[0], x->ne[1], count, x->nb[1], x->nb[2], static_cast<size_t>(start) * x->nb[2]);
    }
    ggml_tensor * pad(ggml_tensor * x, int64_t t0, int64_t t1, int64_t f0, int64_t f1) const {
        if (t0 == 0 && t1 == 0 && f0 == 0 && f1 == 0) return x;
        return ggml_pad_ext(g_, x, 0, 0, static_cast<int>(t0), static_cast<int>(t1),
                            static_cast<int>(f0), static_cast<int>(f1), 0, 0);
    }

    // Pre-norm residual joint attention over x [W, L, B] with QK-RMSNorm and FIS-RoPE.
    ggml_tensor * attention(ggml_tensor * x, const AttentionWeights & w, ggml_tensor * positions) const {
        const int64_t width = x->ne[0], length = x->ne[1], batch = x->ne[2];
        const int64_t heads = pick_num_heads(width), head_dim = width / heads;
        auto * qkv = linear(layer_norm(x, w.norm), w.qkv);
        const auto head_shape = TensorShape::from_dims({batch, length, heads, head_dim});
        const auto part = [&](int64_t index) {
            return ggml_view_4d(g_, qkv, head_dim, heads, length, batch, static_cast<size_t>(head_dim) * sizeof(float),
                                qkv->nb[1], qkv->nb[2], static_cast<size_t>(index * width) * sizeof(float));
        };
        modules::NormConfig qk_norm;
        qk_norm.hidden_size = head_dim;
        qk_norm.eps = kQkNormEps;
        qk_norm.use_bias = false;
        qk_norm.preserve_input_layout = true;
        int sections[4] = {static_cast<int>(head_dim / 4), static_cast<int>(head_dim / 4), 0, 0};
        const auto rotate = [&](ggml_tensor * part_view, const NormWeights & scale) {
            auto * normed = modules::RMSNormModule(qk_norm).build(ctx_, core::wrap_tensor(part_view, head_shape), scale).tensor;
            return ggml_rope_multi(g_, normed, positions, nullptr, static_cast<int>(head_dim / 2), sections,
                                   GGML_ROPE_TYPE_VISION, 0, kRopeBase, 1.0F, 0.0F, 1.0F, 0.0F, 0.0F);
        };
        const auto heads_view = [&](ggml_tensor * t) {
            return core::wrap_tensor(ggml_permute(g_, t, 0, 2, 1, 3), TensorShape::from_dims({batch, heads, length, head_dim}), t->type);
        };
        const auto q = heads_view(rotate(part(0), w.q_norm));
        ggml_tensor * k_rows = rotate(part(1), w.k_norm);
        ggml_tensor * v_rows = part(2);
        if (ctx_.backend_type == core::BackendType::Metal) {
            // On Metal, casting before the head permute makes the copy a sequential write
            // (about 0.3 s of a DeFormer-M window); the values are the same.
            k_rows = ggml_cast(g_, k_rows, GGML_TYPE_F16);
            v_rows = ggml_cast(g_, v_rows, GGML_TYPE_F16);
        }
        auto k = heads_view(k_rows);
        auto v = heads_view(v_rows);
        if (ctx_.backend_type != core::BackendType::Cpu && ctx_.backend_type != core::BackendType::Metal) {
            // GPU flash-attention kernels use F16 K/V tiles; casting the head-major views first takes
            // the faster path without changing the kernel's rounding.
            k = core::wrap_tensor(ggml_cast(g_, k.tensor, GGML_TYPE_F16), k.shape, GGML_TYPE_F16);
            v = core::wrap_tensor(ggml_cast(g_, v.tensor, GGML_TYPE_F16), v.shape, GGML_TYPE_F16);
        }
        modules::ScaledDotProductAttentionConfig sdpa;
        sdpa.head_dim = head_dim;
        // Flash attention reads the permuted Q/K/V views directly; no head-major copies.
        sdpa.lowering = modules::ScaledDotProductAttentionLowering::FlashPreserveViews;
        const auto context = modules::ScaledDotProductAttentionModule(sdpa).build(ctx_, q, k, v);
        if (ctx_.backend_type == core::BackendType::Cuda && demix_ && head_dim == 64)
            ggml_flash_attn_ext_set_lowering(context.tensor, GGML_FLASH_ATTN_EXT_LOWERING_CUDA_TILE_128);
        auto * merged = ggml_reshape_3d(g_, context.tensor, width, length, batch);
        return ggml_add(g_, x, linear(merged, w.out));
    }
    ggml_tensor * mlp(ggml_tensor * x, const MlpWeights & w) const {
        // The hidden activation is the widest tensor of the graph (3.2 GB for DeFormer-S, 4.8 GB for M).
        // Limit the 16-bit copy of the hidden activation that CUDA and HIP stage for the second projection.
        auto * normed = layer_norm(x, w.norm);
        if (batched_demix())
            return ggml_add(g_, x, project(gelu(project(normed, w.fc1)), w.fc2));
        const int64_t width = normed->ne[0], rows = ggml_nelements(normed) / width;
        auto * matrix = ggml_reshape_2d(g_, normed, width, rows);
        const bool block_demix = demix_ &&
                                (ctx_.backend_type == core::BackendType::Cuda || ctx_.backend_type == core::BackendType::Hip) &&
                                (w.fc2.weight.type == GGML_TYPE_F16 || w.fc2.weight.type == GGML_TYPE_BF16);
        const int64_t limit = block_demix ? 98304 : rows_per_chunk(w.fc1.weight.shape.dims[0]);
        ggml_tensor * out = nullptr;
        for (int64_t start = 0; start < rows; start += limit) {
            auto * block = limit >= rows ? matrix : row_slice(matrix, start, std::min(limit, rows - start));
            out = append_rows(out, project(gelu(project(block, w.fc1)), w.fc2));
        }
        return ggml_add(g_, x, ggml_reshape(g_, out, x));
    }

    // GroupNorm(1, C) of every frequency row of x [C, T, F]: LayerNorm over the flattened (C, T)
    // row, then the per-channel affine. GroupNormModule expects channel-first activations.
    ggml_tensor * group_norm(ggml_tensor * x, const NormWeights & w) const {
        const int64_t c = x->ne[0], t = x->ne[1], f = x->ne[2];
        modules::NormConfig config;
        config.hidden_size = c * t;
        config.eps = kGroupNormEps;
        config.use_weight = false;
        config.use_bias = false;
        auto * n = modules::LayerNormModule(config).build(ctx_, value(ggml_reshape_2d(g_, x, c * t, f)), {}).tensor;
        n = ggml_reshape_3d(g_, n, c, t, f);
        return ggml_add(g_, ggml_mul(g_, n, w.weight->tensor), w.bias->tensor);
    }
    // Time-shifted copies [x(t-1); x(t); x(t+1)] stacked on channels: [3C, T, F].
    ggml_tensor * time_taps(ggml_tensor * x) const {
        auto * p = pad(x, 1, 1, 0, 0);
        const auto tap = [&](int64_t k) {
            return ggml_view_3d(g_, p, x->ne[0], x->ne[1], x->ne[2], p->nb[1], p->nb[2], static_cast<size_t>(k) * p->nb[1]);
        };
        return ggml_concat(g_, ggml_concat(g_, tap(0), tap(1), 0), tap(2), 0);
    }
    // sparse.py GatedConvLayer: residual update over time for every frequency row of x [C, T, F].
    ggml_tensor * gated_layer(ggml_tensor * x, const GatedLayerWeights & w) const {
        auto * taps = time_taps(group_norm(x, w.norm_in));
        auto * h = ggml_mul(g_, linear(taps, w.value), modules::SigmoidModule().build(ctx_, value(linear(taps, w.gate))).tensor);
        // Depthwise k=3 convolution over time on channel-last rows: three broadcast multiply-adds.
        auto * p = pad(h, 1, 1, 0, 0);
        const int64_t hidden = h->ne[0];
        ggml_tensor * d = w.depthwise_bias.tensor;
        for (int64_t k = 0; k < 3; ++k) {
            auto * tap = ggml_view_3d(g_, p, hidden, h->ne[1], h->ne[2], p->nb[1], p->nb[2], static_cast<size_t>(k) * p->nb[1]);
            auto * wk = ggml_view_1d(g_, w.depthwise.tensor, hidden, static_cast<size_t>(k * hidden) * sizeof(float));
            auto * term = ggml_mul(g_, tap, wk);
            d = k == 0 ? ggml_add(g_, term, d) : ggml_add(g_, d, term);
        }
        d = modules::SiluModule().build(ctx_, value(group_norm(d, w.norm_hidden))).tensor;
        return linear(d, w.project);
    }
    // Sum of per-tap projections, each reading the input shifted by one tap along frequency.
    ggml_tensor * tap_sum(ggml_tensor * x, const std::vector<LinearWeights> & taps, int64_t bins) const {
        ggml_tensor * out = nullptr;
        for (size_t k = 0; k < taps.size(); ++k) {
            auto * term = linear(slice2(x, static_cast<int64_t>(k), bins), taps[k]);
            out = out == nullptr ? term : ggml_add(g_, out, term);
        }
        return out;
    }
    // Strided band convolution over frequency: x [Cin, T, bins] -> [Cout, T, bins_out].
    ggml_tensor * band_conv(ggml_tensor * x, const Band & band, const EncoderBand & w) const {
        auto * p = pad(x, 0, 0, band.pad_before, band.pad_after);
        if (band.stride == 1) return tap_sum(p, w.taps, band.bins_out);
        const int64_t cin = x->ne[0], frames = x->ne[1];
        auto * patches = ggml_reshape_4d(g_, p, cin, frames, band.stride, band.bins_out);
        patches = ggml_cont(g_, ggml_permute(g_, patches, 0, 2, 1, 3));
        patches = ggml_reshape_3d(g_, patches, cin * band.stride, frames, band.bins_out);
        return linear(patches, w.taps.front());
    }
    // sparse.py BandSplitDown. Returns {merged output, skip}.
    std::pair<ggml_tensor *, ggml_tensor *> encode_level(ggml_tensor * x, const Level & level, const EncoderLevel & w) const {
        ggml_tensor * skip = nullptr;
        int64_t offset = 0;
        for (size_t b = 0; b < 3; ++b) {
            const auto & band = level.bands[b];
            auto * y = band_conv(slice2(x, offset, band.bins_in), band, w.bands[b]);
            offset += band.bins_in;
            for (const auto & layer : w.bands[b].layers) y = ggml_add(g_, y, gated_layer(y, layer));
            y = gelu(y);
            skip = skip == nullptr ? y : ggml_concat(g_, skip, y, 2);
        }
        // 3x3 "same" convolution over (F, T); channel-last [C, T, F] is BHWC with H = F, W = T.
        modules::Conv2dConfig merge;
        merge.in_channels = merge.out_channels = skip->ne[0];
        merge.kernel_height = merge.kernel_width = 3;
        merge.padding_height = merge.padding_width = 1;
        // Metal's native channel-last lowering narrows the im2col GEMM to F16; per-tap GEMMs keep F32.
        merge.metal_per_tap = !demix_ && w.merge.weight.type == GGML_TYPE_F32;
        const auto bhwc = core::wrap_tensor(skip, TensorShape::from_dims({1, skip->ne[2], skip->ne[1], skip->ne[0]}));
        auto * merged = ggml_reshape(g_, modules::Conv2dModule(merge).build(ctx_, bhwc, w.merge, modules::Conv2dLayout::ChannelsLast).tensor, skip);
        return {merged, skip};
    }
    // sparse.py BandSplitUp: per-band transposed convolution over frequency, centred trim.
    ggml_tensor * decode_level(ggml_tensor * x, const Level & level, const DecoderLevel & w) const {
        ggml_tensor * out = nullptr;
        int64_t offset = 0;
        for (size_t b = 0; b < 3; ++b) {
            const auto & band = level.bands[b];
            auto * input = slice2(x, offset, band.bins_out);
            offset += band.bins_out;
            ggml_tensor * up = nullptr;
            if (band.stride == 1) {
                for (size_t k = 0; k < w[b].taps.size(); ++k) {
                    auto * y = pad(linear(input, w[b].taps[k]), 0, 0, static_cast<int64_t>(k),
                                   band.kernel - 1 - static_cast<int64_t>(k));
                    up = up == nullptr ? y : ggml_add(g_, up, y);
                }
            } else {
                const int64_t cout = w[b].bias.shape.dims[0];
                auto * y = ggml_reshape_4d(g_, project(input, w[b].taps.front()), cout, band.kernel, input->ne[1], band.bins_out);
                y = ggml_cont(g_, ggml_permute(g_, y, 0, 2, 1, 3));
                up = ggml_reshape_3d(g_, y, cout, input->ne[1], band.kernel * band.bins_out);
            }
            up = ggml_add(g_, up, w[b].bias.tensor);
            const int64_t length = up->ne[2];
            const int64_t start = std::llabs(band.bins_in - length) / 2;
            if (start + band.bins_in > length) throw std::runtime_error("DeFormer decoder band is shorter than its target");
            auto * piece = slice2(up, start, band.bins_in);
            out = out == nullptr ? piece : ggml_concat(g_, out, piece, 2);
        }
        return out;
    }
    // blocks.py JointFusionLayer over x, skip [C, T, Fr].
    ggml_tensor * fusion(ggml_tensor * x, ggml_tensor * skip, const FusionWeights & w, ggml_tensor * positions) const {
        const int64_t c = x->ne[0], t = x->ne[1], f = x->ne[2];
        auto * h = ggml_concat(g_, x, skip, 1);
        h = mlp(attention(h, w.attn, positions), w.mlp);
        h = ggml_cont(g_, ggml_permute(g_, ggml_reshape_4d(g_, h, c, t, 2, f), 0, 2, 1, 3));
        return linear(ggml_reshape_3d(g_, h, 2 * c, t, f), w.proj);
    }
    // blocks.py DeMixBottleneck: latent [C, T, Fr] -> slot latents [C, T, K, Fr].
    ggml_tensor * demix(ggml_tensor * latent, const Weights & w, ggml_tensor * time_positions, ggml_tensor * freq_positions) const {
        const int64_t t = latent->ne[1], f = latent->ne[2], k = config_.slots(), width = config_.slot_width;
        auto * h = linear(latent, w.expand);
        h = ggml_add(g_, ggml_reshape_4d(g_, h, width, k, t, f), w.embed.tensor);
        h = ggml_cont(g_, ggml_permute(g_, h, 0, 2, 1, 3));                      // [W, T, K, Fr]
        for (const auto & block : w.blocks) {
            h = attention(ggml_reshape_3d(g_, h, width, t * k, f), block.time_attn, time_positions);
            h = ggml_cont(g_, ggml_permute(g_, ggml_reshape_4d(g_, h, width, t, k, f), 0, 3, 2, 1));  // [W, Fr, K, T]
            h = attention(ggml_reshape_3d(g_, h, width, f * k, t), block.freq_attn, freq_positions);
            h = mlp(h, block.mlp);
            h = ggml_cont(g_, ggml_permute(g_, ggml_reshape_4d(g_, h, width, f, k, t), 0, 3, 2, 1));  // [W, T, K, Fr]
        }
        auto * slots = linear(h, w.contract);
        return ggml_add(g_, ggml_mul(g_, slots, w.affine_scale.tensor), w.affine_shift.tensor);
    }

private:
    core::ModuleBuildContext & ctx_;
    ggml_context * g_;
    const Config & config_;
    bool demix_ = false;
};

}  // namespace

struct Runtime::Impl {
    std::shared_ptr<const Assets> assets;
    core::ExecutionContext & execution;
    core::BackendWeightStore store;
    Weights weights;
    core::PreparedGraph graph;
    ggml_tensor * input = nullptr;
    std::vector<ggml_tensor *> outputs;
    std::vector<Positions> positions;
    ggml_backend_set_graph_fusions_t set_fusions = nullptr;

    ~Impl() {
        if (set_fusions) {
            ggml_backend_synchronize(execution.backend());
            set_fusions(execution.backend(), graph.graph(), 0);
        }
    }

    Impl(std::shared_ptr<const Assets> a, core::ExecutionContext & e, Storage matrix_storage)
        : assets(std::move(a)), execution(e),
          store(e.backend(), e.backend_type(), "deformer.weights", 16 * 1024 * 1024),
          graph(e, {"deformer.window", 256 * 1024 * 1024, 65536, 1024 * 1024}) {
        weights = WeightLoader(store, *assets->tensors, matrix_storage, e.backend_type()).load(assets->config);
        store.upload();
        try {
            build();
        } catch (...) {
            if (set_fusions) set_fusions(execution.backend(), graph.graph(), 0);
            throw;
        }
    }

    ggml_tensor * make_positions(int64_t streams, int64_t tokens) {
        Positions p;
        p.values = stream_positions(streams, tokens);
        p.tensor = ggml_new_tensor_1d(graph.persistent_build_context().ggml, GGML_TYPE_I32, static_cast<int64_t>(p.values.size()));
        positions.push_back(std::move(p));
        return positions.back().tensor;
    }

    void build() {
        const auto & c = assets->config;
        auto & ctx = graph.build_context();
        ctx.elide_identity_reshapes = true;
        GraphBuilder builder(ctx, c);
        auto * time_positions = make_positions(c.slots(), c.frames);
        auto * freq_positions = make_positions(c.slots(), c.latent_freq());
        auto * fusion_positions = make_positions(2, c.frames);
        graph.allocate_persistent();
        for (const auto & p : positions)
            ggml_backend_tensor_set(p.tensor, p.values.data(), 0, p.values.size() * sizeof(int32_t));

        input = ggml_new_tensor_3d(ctx.ggml, GGML_TYPE_F32, 2 * c.channels, c.frames, c.freq_bins);
        ggml_set_input(input);
        // On Metal, the encoder and decoder keep F32 matmul inputs: the full-resolution fusion attention
        // is where F16 narrowing costs the most accuracy (about 25 dB worst-stem SNR against PyTorch
        // instead of 47 dB, measured on DeFormer-S). The De-Mix bottleneck holds most of the FLOPs and
        // contributes little error, so it keeps the faster default path.
        auto [x1, skip1] = builder.encode_level(input, c.levels[0], weights.encoder[0]);
        auto [latent, skip2] = builder.encode_level(x1, c.levels[1], weights.encoder[1]);
        builder.set_demix(true);
        auto * slots = builder.demix(latent, weights, time_positions, freq_positions);
        builder.set_demix(false);
        for (int64_t k = 0; k < c.slots(); ++k) {
            auto * x = ggml_cont(ctx.ggml, ggml_view_3d(ctx.ggml, slots, slots->ne[0], slots->ne[1], slots->ne[3],
                                                        slots->nb[1], slots->nb[3], static_cast<size_t>(k) * slots->nb[2]));
            x = builder.fusion(x, skip2, weights.fusions[0], fusion_positions);
            x = builder.decode_level(x, c.levels[1], weights.upsampler);
            x = builder.fusion(x, skip1, weights.fusions[1], fusion_positions);
            x = builder.decode_level(x, c.levels[0], weights.slot_upsamplers[static_cast<size_t>(k)]);
            ggml_set_output(x);
            ggml_build_forward_expand(graph.graph(), x);
            outputs.push_back(x);
        }
        // Fusion registration can reorder nodes. Allocate buffers only after their lifetimes are final.
        if (execution.backend_type() == core::BackendType::Cuda || execution.backend_type() == core::BackendType::Hip) {
            const auto device = ggml_backend_get_device(execution.backend());
            set_fusions = reinterpret_cast<ggml_backend_set_graph_fusions_t>(
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_graph_fusions"));
            if (set_fusions) {
                const auto enabled = set_fusions(execution.backend(), graph.graph(),
                    GGML_BACKEND_GRAPH_FUSION_RMS_NORM_VISION_ROPE | GGML_BACKEND_GRAPH_FUSION_BIAS_GELU_ERF);
                debug::trace_log_scalar("deformer.graph_fusions", enabled);
            }
        }
        graph.allocate();
        debug::timing_log_scalar("deformer.graph_nodes", ggml_graph_n_nodes(graph.graph()));
        debug::timing_log_scalar("deformer.workspace_mb", static_cast<double>(graph.workspace_bytes()) / (1024.0 * 1024.0));
    }

    std::vector<float> separate(const std::vector<float> & planar) {
        const auto & c = assets->config;
        const int64_t padded = c.segment_samples + c.stft_pad;
        if (static_cast<int64_t>(planar.size()) != c.channels * c.segment_samples)
            throw std::runtime_error("DeFormer window size mismatch");
        auto start = std::chrono::steady_clock::now();
        std::vector<float> wave(static_cast<size_t>(c.channels * padded), 0.0F);
        for (int64_t ch = 0; ch < c.channels; ++ch)
            std::copy_n(planar.begin() + ch * c.segment_samples, c.segment_samples, wave.begin() + ch * padded);
        const audio::STFTConfig stft{c.n_fft, c.hop, c.n_fft, true, audio::STFTPadMode::Reflect, audio::STFTFamily::Default};
        const std::vector<float> window(static_cast<size_t>(c.n_fft), 1.0F);   // rectangular, normalized STFT
        const auto threads = static_cast<size_t>(execution.config().threads);
        const auto spec = audio::STFT{}.compute_complex(wave, window, c.channels, padded, stft, threads);
        if (spec.shape.size() != 4 || spec.shape[1] != c.freq_bins || spec.shape[2] != c.frames)
            throw std::runtime_error("DeFormer STFT shape mismatch");
        const float norm = 1.0F / std::sqrt(static_cast<float>(c.n_fft));
        // [ch, F, T, re/im] -> graph input [F][T][ch * 2 + re/im]
        std::vector<float> features(static_cast<size_t>(2 * c.channels * c.frames * c.freq_bins));
        for (int64_t ch = 0; ch < c.channels; ++ch)
            for (int64_t f = 0; f < c.freq_bins; ++f)
                for (int64_t t = 0; t < c.frames; ++t)
                    for (int64_t r = 0; r < 2; ++r)
                        features[static_cast<size_t>((f * c.frames + t) * 2 * c.channels + ch * 2 + r)] =
                            spec.values[static_cast<size_t>(((ch * c.freq_bins + f) * c.frames + t) * 2 + r)] * norm;
        ggml_backend_tensor_set(input, features.data(), 0, features.size() * sizeof(float));
        debug::timing_log_scalar("deformer.stft_ms", debug::elapsed_ms(start));

        start = std::chrono::steady_clock::now();
        graph.compute();
        debug::timing_log_scalar("deformer.graph_ms", debug::elapsed_ms(start));

        start = std::chrono::steady_clock::now();
        std::vector<float> result(static_cast<size_t>(c.slots() * c.channels * c.segment_samples));
        std::vector<float> stem(features.size()), complex(features.size());
        const float scale = std::sqrt(static_cast<float>(c.n_fft));
        for (int64_t k = 0; k < c.slots(); ++k) {
            ggml_backend_tensor_get(outputs[static_cast<size_t>(k)], stem.data(), 0, stem.size() * sizeof(float));
            for (int64_t ch = 0; ch < c.channels; ++ch)
                for (int64_t f = 0; f < c.freq_bins; ++f)
                    for (int64_t t = 0; t < c.frames; ++t)
                        for (int64_t r = 0; r < 2; ++r)
                            complex[static_cast<size_t>(((ch * c.freq_bins + f) * c.frames + t) * 2 + r)] =
                                stem[static_cast<size_t>((f * c.frames + t) * 2 * c.channels + ch * 2 + r)] * scale;
            const auto wav = audio::ISTFT{}.compute(complex, window, c.channels, c.freq_bins, c.frames, padded, stft, threads);
            for (int64_t ch = 0; ch < c.channels; ++ch)
                std::copy_n(wav.values.begin() + ch * padded, c.segment_samples,
                            result.begin() + (k * c.channels + ch) * c.segment_samples);
        }
        debug::timing_log_scalar("deformer.istft_ms", debug::elapsed_ms(start));
        return result;
    }
};

Runtime::Runtime(std::shared_ptr<const Assets> assets, core::ExecutionContext & execution, Storage matrix_storage)
    : impl_(std::make_unique<Impl>(std::move(assets), execution, matrix_storage)) {}
Runtime::~Runtime() = default;
std::vector<float> Runtime::separate_window(const std::vector<float> & planar) { return impl_->separate(planar); }
size_t Runtime::workspace_bytes() const { return impl_->graph.workspace_bytes(); }

}  // namespace engine::models::deformer
