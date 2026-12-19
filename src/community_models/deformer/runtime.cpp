#include "engine/community_models/deformer/runtime.h"

#include "engine/framework/audio/dsp.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace engine::models::deformer {
namespace {

using core::TensorShape;
using Storage = assets::TensorStorageType;

constexpr float kLayerNormEps = 1e-5F;
constexpr float kGroupNormEps = 1e-5F;
constexpr float kQkNormEps = 1e-6F;
constexpr float kRopeBase = 10000.0F;

bool ends_with(const std::string & value, const std::string & suffix) {
    return value.size() >= suffix.size() && value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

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

// Builds the network graph from load-time packed weights. Activations use channel-last
// layouts: encoder/decoder features are ggml [C, T, F]; De-Mix streams are [W, T, K, Fr].
class GraphBuilder {
public:
    GraphBuilder(core::ModuleBuildContext & ctx, const std::unordered_map<std::string, ggml_tensor *> & weights,
                 const Config & config)
        : ctx_(ctx), g_(ctx.ggml), weights_(weights), config_(config) {}

    ggml_tensor * weight(const std::string & name) const {
        const auto it = weights_.find(name);
        if (it == weights_.end()) throw std::runtime_error("DeFormer weight missing: " + name);
        return it->second;
    }
    // Metal narrows F32 matmul inputs to F16 by default; exact mode keeps them in F32.
    void set_exact_matmul(bool exact) { exact_matmul_ = exact; }
    ggml_tensor * mm(ggml_tensor * a, ggml_tensor * b) const {
        auto * out = ggml_mul_mat(g_, a, b);
        if (exact_matmul_ && ctx_.backend_type == core::BackendType::Metal && a->type == GGML_TYPE_F32 &&
            b->type == GGML_TYPE_F32)
            ggml_mul_mat_set_lowering(out, GGML_MUL_MAT_LOWERING_METAL_F32_INPUTS);
        return out;
    }
    ggml_tensor * linear(ggml_tensor * x, const std::string & prefix) const {
        return ggml_add(g_, mm(weight(prefix + ".weight"), x), weight(prefix + ".bias"));
    }
    ggml_tensor * layer_norm(ggml_tensor * x, const std::string & prefix) const {
        return ggml_add(g_, ggml_mul(g_, ggml_norm(g_, x, kLayerNormEps), weight(prefix + ".weight")),
                        weight(prefix + ".bias"));
    }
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
    ggml_tensor * attention(ggml_tensor * x, const std::string & prefix, ggml_tensor * positions) const {
        const int64_t width = x->ne[0], length = x->ne[1], batch = x->ne[2];
        const int64_t heads = pick_num_heads(width), head_dim = width / heads;
        auto * qkv = linear(layer_norm(x, prefix + ".norm"), prefix + ".attn.qkv");
        const auto part = [&](int64_t index) {
            return ggml_view_4d(g_, qkv, head_dim, heads, length, batch, static_cast<size_t>(head_dim) * sizeof(float),
                                qkv->nb[1], qkv->nb[2], static_cast<size_t>(index * width) * sizeof(float));
        };
        int sections[4] = {static_cast<int>(head_dim / 4), static_cast<int>(head_dim / 4), 0, 0};
        const auto rotate = [&](ggml_tensor * value, const std::string & norm) {
            value = ggml_mul(g_, ggml_rms_norm(g_, value, kQkNormEps), weight(norm));
            value = ggml_rope_multi(g_, value, positions, nullptr, static_cast<int>(head_dim / 2), sections,
                                    GGML_ROPE_TYPE_VISION, 0, kRopeBase, 1.0F, 0.0F, 1.0F, 0.0F, 0.0F);
            return core::wrap_tensor(ggml_permute(g_, value, 0, 2, 1, 3),
                                     TensorShape::from_dims({batch, heads, length, head_dim}));
        };
        const auto q = rotate(part(0), prefix + ".attn.q_norm.scale");
        const auto k = rotate(part(1), prefix + ".attn.k_norm.scale");
        auto v = core::wrap_tensor(ggml_permute(g_, part(2), 0, 2, 1, 3),
                                         TensorShape::from_dims({batch, heads, length, head_dim}));
        auto kk = k;
        if (ctx_.backend_type != core::BackendType::Cpu) {
            // GPU flash-attention kernels use F16 K/V tiles; casting first takes the faster path
            // (about 7% of a window on Metal) without changing the kernel's rounding.
            kk = core::wrap_tensor(ggml_cast(g_, k.tensor, GGML_TYPE_F16), k.shape, GGML_TYPE_F16);
            v = core::wrap_tensor(ggml_cast(g_, v.tensor, GGML_TYPE_F16), v.shape, GGML_TYPE_F16);
        }
        modules::ScaledDotProductAttentionConfig sdpa;
        sdpa.head_dim = head_dim;
        // Flash attention reads the permuted Q/K/V views directly; no head-major copies.
        sdpa.lowering = modules::ScaledDotProductAttentionLowering::FlashPreserveViews;
        const auto context = modules::ScaledDotProductAttentionModule(sdpa).build(ctx_, q, kk, v);
        auto * merged = ggml_reshape_3d(g_, context.tensor, width, length, batch);
        return ggml_add(g_, x, linear(merged, prefix + ".attn.out"));
    }
    ggml_tensor * mlp(ggml_tensor * x, const std::string & prefix) const {
        auto * h = linear(layer_norm(x, prefix + ".norm"), prefix + ".mlp.0");
        return ggml_add(g_, x, linear(ggml_gelu_erf(g_, h), prefix + ".mlp.2"));
    }

    // GroupNorm(1, C) of every frequency row of x [C, T, F] over (C, T).
    ggml_tensor * group_norm(ggml_tensor * x, const std::string & prefix) const {
        const int64_t c = x->ne[0], t = x->ne[1], f = x->ne[2];
        auto * n = ggml_norm(g_, ggml_reshape_2d(g_, x, c * t, f), kGroupNormEps);
        n = ggml_reshape_3d(g_, n, c, t, f);
        return ggml_add(g_, ggml_mul(g_, n, weight(prefix + ".weight")), weight(prefix + ".bias"));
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
    ggml_tensor * gated_layer(ggml_tensor * x, const std::string & prefix) const {
        auto * taps = time_taps(group_norm(x, prefix + ".norm_in"));
        auto * value = ggml_add(g_, mm(weight(prefix + ".expand.value"), taps), weight(prefix + ".expand.value_bias"));
        auto * gate = ggml_add(g_, mm(weight(prefix + ".expand.gate"), taps), weight(prefix + ".expand.gate_bias"));
        auto * h = ggml_mul(g_, value, ggml_sigmoid(g_, gate));
        auto * p = pad(h, 1, 1, 0, 0);
        auto * depthwise = weight(prefix + ".depthwise.weight");
        const int64_t hidden = h->ne[0];
        ggml_tensor * d = weight(prefix + ".depthwise.bias");
        for (int64_t k = 0; k < 3; ++k) {
            auto * tap = ggml_view_3d(g_, p, hidden, h->ne[1], h->ne[2], p->nb[1], p->nb[2], static_cast<size_t>(k) * p->nb[1]);
            auto * w = ggml_view_1d(g_, depthwise, hidden, static_cast<size_t>(k * hidden) * sizeof(float));
            auto * term = ggml_mul(g_, tap, w);
            d = k == 0 ? ggml_add(g_, term, d) : ggml_add(g_, d, term);
        }
        d = ggml_silu(g_, group_norm(d, prefix + ".norm_hidden"));
        return linear(d, prefix + ".project");
    }
    // Strided band convolution over frequency: x [Cin, T, bins] -> [Cout, T, bins_out].
    ggml_tensor * band_conv(ggml_tensor * x, const Band & band, const std::string & prefix) const {
        auto * p = pad(x, 0, 0, band.pad_before, band.pad_after);
        ggml_tensor * out = nullptr;
        if (band.stride == 1) {
            auto * w = weight(prefix + ".weight");
            const int64_t cin = w->ne[0], cout = w->ne[1];
            for (int64_t k = 0; k < band.kernel; ++k) {
                auto * wk = ggml_view_2d(g_, w, cin, cout, w->nb[1], static_cast<size_t>(k) * w->nb[2]);
                auto * term = mm(wk, slice2(p, k, band.bins_out));
                out = out == nullptr ? term : ggml_add(g_, out, term);
            }
        } else {
            const int64_t cin = x->ne[0], frames = x->ne[1];
            auto * patches = ggml_reshape_4d(g_, p, cin, frames, band.stride, band.bins_out);
            patches = ggml_cont(g_, ggml_permute(g_, patches, 0, 2, 1, 3));
            patches = ggml_reshape_3d(g_, patches, cin * band.stride, frames, band.bins_out);
            out = mm(weight(prefix + ".weight"), patches);
        }
        return ggml_add(g_, out, weight(prefix + ".bias"));
    }
    // 3x3 "same" convolution over (F, T) of x [C, T, F].
    ggml_tensor * merge_conv(ggml_tensor * x, const std::string & prefix) const {
        auto * taps = time_taps(pad(x, 0, 0, 1, 1));
        auto * w = weight(prefix + ".weight");
        ggml_tensor * out = nullptr;
        for (int64_t k = 0; k < 3; ++k) {
            auto * wk = ggml_view_2d(g_, w, w->ne[0], w->ne[1], w->nb[1], static_cast<size_t>(k) * w->nb[2]);
            auto * term = mm(wk, slice2(taps, k, x->ne[2]));
            out = out == nullptr ? term : ggml_add(g_, out, term);
        }
        return ggml_add(g_, out, weight(prefix + ".bias"));
    }
    // sparse.py BandSplitDown. Returns {merged output, skip}.
    std::pair<ggml_tensor *, ggml_tensor *> encode_level(ggml_tensor * x, const Level & level, const std::string & prefix) const {
        ggml_tensor * skip = nullptr;
        int64_t offset = 0;
        for (size_t b = 0; b < 3; ++b) {
            const auto & band = level.bands[b];
            auto * y = band_conv(slice2(x, offset, band.bins_in), band, prefix + ".band_convs." + std::to_string(b));
            offset += band.bins_in;
            for (int64_t d = 0; d < band.depth; ++d)
                y = ggml_add(g_, y, gated_layer(y, prefix + ".band_mixers." + std::to_string(b) + ".layers." + std::to_string(d)));
            y = ggml_gelu_erf(g_, y);
            skip = skip == nullptr ? y : ggml_concat(g_, skip, y, 2);
        }
        return {merge_conv(skip, prefix + ".merge"), skip};
    }
    // sparse.py BandSplitUp: per-band transposed convolution over frequency, centred trim.
    ggml_tensor * decode_level(ggml_tensor * x, const Level & level, const std::string & prefix) const {
        ggml_tensor * out = nullptr;
        int64_t offset = 0;
        for (size_t b = 0; b < 3; ++b) {
            const auto & band = level.bands[b];
            const auto name = prefix + ".band_convs." + std::to_string(b);
            auto * input = slice2(x, offset, band.bins_out);
            offset += band.bins_out;
            auto * w = weight(name + ".weight");
            const int64_t cin = w->ne[0], cout = w->ne[1];
            ggml_tensor * up = nullptr;
            if (band.stride == 1) {
                for (int64_t k = 0; k < band.kernel; ++k) {
                    auto * wk = ggml_view_2d(g_, w, cin, cout, w->nb[1], static_cast<size_t>(k) * w->nb[2]);
                    auto * term = pad(mm(wk, input), 0, 0, k, band.kernel - 1 - k);
                    up = up == nullptr ? term : ggml_add(g_, up, term);
                }
            } else {
                auto * flat = ggml_reshape_2d(g_, w, cin, cout * band.kernel);
                auto * y = ggml_reshape_4d(g_, mm(flat, input), cout, band.kernel, input->ne[1], band.bins_out);
                y = ggml_cont(g_, ggml_permute(g_, y, 0, 2, 1, 3));
                up = ggml_reshape_3d(g_, y, cout, input->ne[1], band.kernel * band.bins_out);
            }
            up = ggml_add(g_, up, weight(name + ".bias"));
            const int64_t length = up->ne[2];
            const int64_t start = std::llabs(band.bins_in - length) / 2;
            if (start + band.bins_in > length) throw std::runtime_error("DeFormer decoder band is shorter than its target");
            auto * piece = slice2(up, start, band.bins_in);
            out = out == nullptr ? piece : ggml_concat(g_, out, piece, 2);
        }
        return out;
    }
    // blocks.py JointFusionLayer over x, skip [C, T, Fr].
    ggml_tensor * fusion(ggml_tensor * x, ggml_tensor * skip, const std::string & prefix, ggml_tensor * positions) const {
        const int64_t c = x->ne[0], t = x->ne[1], f = x->ne[2];
        auto * h = ggml_concat(g_, x, skip, 1);
        h = mlp(attention(h, prefix + ".attn", positions), prefix + ".mlp");
        h = ggml_cont(g_, ggml_permute(g_, ggml_reshape_4d(g_, h, c, t, 2, f), 0, 2, 1, 3));
        return linear(ggml_reshape_3d(g_, h, 2 * c, t, f), prefix + ".proj");
    }
    // blocks.py DeMixBottleneck: latent [C, T, Fr] -> slot latents [C, T, K, Fr].
    ggml_tensor * demix(ggml_tensor * latent, ggml_tensor * time_positions, ggml_tensor * freq_positions) const {
        const int64_t t = latent->ne[1], f = latent->ne[2], k = config_.slots(), w = config_.slot_width;
        auto * h = linear(latent, "bottleneck.expand");
        h = ggml_add(g_, ggml_reshape_4d(g_, h, w, k, t, f), weight("bottleneck.embed"));
        h = ggml_cont(g_, ggml_permute(g_, h, 0, 2, 1, 3));                      // [W, T, K, Fr]
        for (int64_t layer = 0; layer < config_.demix_layers; ++layer) {
            const auto prefix = "bottleneck.blocks." + std::to_string(layer);
            h = attention(ggml_reshape_3d(g_, h, w, t * k, f), prefix + ".time_attn", time_positions);
            h = ggml_cont(g_, ggml_permute(g_, ggml_reshape_4d(g_, h, w, t, k, f), 0, 3, 2, 1));  // [W, Fr, K, T]
            h = attention(ggml_reshape_3d(g_, h, w, f * k, t), prefix + ".freq_attn", freq_positions);
            h = mlp(h, prefix + ".mlp");
            h = ggml_cont(g_, ggml_permute(g_, ggml_reshape_4d(g_, h, w, f, k, t), 0, 3, 2, 1));  // [W, T, K, Fr]
        }
        auto * slots = linear(h, "bottleneck.contract");
        return ggml_add(g_, ggml_mul(g_, slots, weight("bottleneck.affine_scale")), weight("bottleneck.affine_shift"));
    }

private:
    core::ModuleBuildContext & ctx_;
    ggml_context * g_;
    const std::unordered_map<std::string, ggml_tensor *> & weights_;
    const Config & config_;
    bool exact_matmul_ = false;
};

}  // namespace

struct Runtime::Impl {
    std::shared_ptr<const Assets> assets;
    core::ExecutionContext & execution;
    core::BackendWeightStore store;
    std::unordered_map<std::string, ggml_tensor *> weights;
    core::PreparedGraph graph;
    ggml_tensor * input = nullptr;
    std::vector<ggml_tensor *> outputs;
    std::vector<Positions> positions;

    Impl(std::shared_ptr<const Assets> a, core::ExecutionContext & e, Storage matrix_storage)
        : assets(std::move(a)), execution(e),
          store(e.backend(), e.backend_type(), "deformer.weights", 16 * 1024 * 1024),
          graph(e, {"deformer.window", 256 * 1024 * 1024, 65536, 1024 * 1024}) {
        load_weights(matrix_storage);
        store.upload();
        build();
    }

    // Load checkpoint tensors and repack convolution/attention weights into the matmul layouts
    // used by GraphBuilder. Logical shapes are listed outermost first.
    void load_weights(Storage matrix_storage) {
        const auto & source = *assets->tensors;
        const auto put = [&](const std::string & name, std::initializer_list<int64_t> shape, Storage storage,
                             std::vector<float> values) {
            weights[name] = store.make_from_f32(TensorShape::from_dims(shape), storage, std::move(values)).tensor;
        };
        const auto vector = [&](const std::string & name) {
            const auto meta = source.require_metadata(name);
            weights[name] = store.load_f32_tensor(source, name, meta.shape).tensor;
        };
        for (const auto & meta : source.tensors()) {
            const auto & name = meta.name;
            const auto & s = meta.shape;
            if (s.size() == 1) {
                if (ends_with(name, ".expand.bias") && name.find("band_mixers") != std::string::npos) {
                    auto values = source.require_f32(name, s);
                    const int64_t hidden = s[0] / 2;
                    put(name.substr(0, name.size() - 5) + ".value_bias", {hidden}, Storage::F32,
                        std::vector<float>(values.begin(), values.begin() + hidden));
                    put(name.substr(0, name.size() - 5) + ".gate_bias", {hidden}, Storage::F32,
                        std::vector<float>(values.begin() + hidden, values.end()));
                } else if (ends_with(name, ".qkv.bias") || ends_with(name, "_norm.scale")) {
                    continue;  // permuted with their attention weights below
                } else {
                    vector(name);
                }
                continue;
            }
            auto values = source.require_f32(name, s);
            if (name.find("band_convs") != std::string::npos && name.rfind("encoder.", 0) == 0) {
                // Conv2d [Cout, Cin, k, 1]: stride-one bands use per-tap matrices {k, Cout, Cin};
                // stride == kernel bands use patch matrices {Cout, k * Cin} with the tap outermost.
                const int64_t cout = s[0], cin = s[1], k = s[2];
                const bool stride_one = name.find("band_convs.0.") != std::string::npos;
                std::vector<float> packed(values.size());
                for (int64_t o = 0; o < cout; ++o)
                    for (int64_t c = 0; c < cin; ++c)
                        for (int64_t t = 0; t < k; ++t)
                            packed[static_cast<size_t>(stride_one ? (t * cout + o) * cin + c : (o * k + t) * cin + c)] =
                                values[static_cast<size_t>((o * cin + c) * k + t)];
                if (stride_one) put(name, {k, cout, cin}, matrix_storage, std::move(packed));
                else put(name, {cout, k * cin}, matrix_storage, std::move(packed));
            } else if (name.find("band_convs") != std::string::npos) {
                // ConvTranspose2d [Cin, Cout, k, 1] -> {k, Cout, Cin}.
                const int64_t cin = s[0], cout = s[1], k = s[2];
                std::vector<float> packed(values.size());
                for (int64_t c = 0; c < cin; ++c)
                    for (int64_t o = 0; o < cout; ++o)
                        for (int64_t t = 0; t < k; ++t)
                            packed[static_cast<size_t>((t * cout + o) * cin + c)] = values[static_cast<size_t>((c * cout + o) * k + t)];
                put(name, {k, cout, cin}, matrix_storage, std::move(packed));
            } else if (ends_with(name, ".expand.weight") && name.find("band_mixers") != std::string::npos) {
                // Conv1d [2h, C, 3] -> GLU value/gate matrices {h, 3 * C} with the tap outermost.
                const int64_t hidden = s[0] / 2, c = s[1], k = s[2];
                const auto base = name.substr(0, name.size() - 7);
                for (int64_t part = 0; part < 2; ++part) {
                    std::vector<float> packed(static_cast<size_t>(hidden * k * c));
                    for (int64_t o = 0; o < hidden; ++o)
                        for (int64_t i = 0; i < c; ++i)
                            for (int64_t t = 0; t < k; ++t)
                                packed[static_cast<size_t>((o * k + t) * c + i)] =
                                    values[static_cast<size_t>(((part * hidden + o) * c + i) * k + t)];
                    put(base + (part == 0 ? ".value" : ".gate"), {hidden, k * c}, matrix_storage, std::move(packed));
                }
            } else if (ends_with(name, ".depthwise.weight")) {
                // [h, 1, 3] -> {3, h}
                const int64_t hidden = s[0], k = s[2];
                std::vector<float> packed(values.size());
                for (int64_t o = 0; o < hidden; ++o)
                    for (int64_t t = 0; t < k; ++t)
                        packed[static_cast<size_t>(t * hidden + o)] = values[static_cast<size_t>(o * k + t)];
                put(name, {k, hidden}, Storage::F32, std::move(packed));
            } else if (ends_with(name, ".project.weight")) {
                put(name, {s[0], s[1]}, matrix_storage, std::move(values));
            } else if (ends_with(name, ".merge.weight")) {
                // Conv2d [C, C, 3(F), 3(T)] -> {3(F), Cout, 3(T) * Cin}.
                const int64_t cout = s[0], cin = s[1], kf = s[2], kt = s[3];
                std::vector<float> packed(values.size());
                for (int64_t o = 0; o < cout; ++o)
                    for (int64_t c = 0; c < cin; ++c)
                        for (int64_t f = 0; f < kf; ++f)
                            for (int64_t t = 0; t < kt; ++t)
                                packed[static_cast<size_t>(((f * cout + o) * kt + t) * cin + c)] =
                                    values[static_cast<size_t>(((o * cin + c) * kf + f) * kt + t)];
                put(name, {kf, cout, kt * cin}, matrix_storage, std::move(packed));
            } else if (ends_with(name, ".qkv.weight")) {
                load_qkv(name.substr(0, name.size() - 11), s[1], std::move(values), matrix_storage);
            } else if (ends_with(name, "bottleneck.embed")) {
                put(name, {s[0], s[3]}, Storage::F32, std::move(values));
            } else if (ends_with(name, "bottleneck.affine_scale") || ends_with(name, "bottleneck.affine_shift")) {
                put(name, {s[0], 1, s[3]}, Storage::F32, std::move(values));
            } else if (s.size() == 2) {
                put(name, {s[0], s[1]}, matrix_storage, std::move(values));
            } else {
                throw std::runtime_error("Unexpected DeFormer tensor: " + name);
            }
        }
    }

    void load_qkv(const std::string & prefix, int64_t width, std::vector<float> weight, Storage matrix_storage) {
        const auto & source = *assets->tensors;
        const int64_t heads = pick_num_heads(width), head_dim = width / heads;
        const auto order = vision_rope_order(head_dim);
        auto bias = source.require_f32(prefix + ".qkv.bias", {3 * width});
        std::vector<float> packed_weight(weight.size()), packed_bias(bias.size());
        for (int64_t row = 0; row < 3 * width; ++row) {
            const int64_t part = row / width, head = (row % width) / head_dim, channel = row % head_dim;
            const int64_t source_row = part == 2 ? row : part * width + head * head_dim + order[static_cast<size_t>(channel)];
            std::copy_n(weight.begin() + source_row * width, width, packed_weight.begin() + row * width);
            packed_bias[static_cast<size_t>(row)] = bias[static_cast<size_t>(source_row)];
        }
        weights[prefix + ".qkv.weight"] = store.make_from_f32(TensorShape::from_dims({3 * width, width}), matrix_storage,
                                                              std::move(packed_weight)).tensor;
        weights[prefix + ".qkv.bias"] = store.make_f32(TensorShape::from_dims({3 * width}), std::move(packed_bias)).tensor;
        for (const char * norm : {".q_norm.scale", ".k_norm.scale"}) {
            const auto scale = source.require_f32(prefix + norm, {head_dim});
            std::vector<float> permuted(static_cast<size_t>(head_dim));
            for (int64_t i = 0; i < head_dim; ++i) permuted[static_cast<size_t>(i)] = scale[static_cast<size_t>(order[static_cast<size_t>(i)])];
            weights[prefix + norm] = store.make_f32(TensorShape::from_dims({head_dim}), std::move(permuted)).tensor;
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
        GraphBuilder builder(ctx, weights, c);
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
        builder.set_exact_matmul(true);
        auto [x1, skip1] = builder.encode_level(input, c.levels[0], "encoder.0");
        auto [latent, skip2] = builder.encode_level(x1, c.levels[1], "encoder.1");
        builder.set_exact_matmul(false);
        auto * slots = builder.demix(latent, time_positions, freq_positions);
        builder.set_exact_matmul(true);
        for (int64_t k = 0; k < c.slots(); ++k) {
            auto * x = ggml_cont(ctx.ggml, ggml_view_3d(ctx.ggml, slots, slots->ne[0], slots->ne[1], slots->ne[3],
                                                        slots->nb[1], slots->nb[3], static_cast<size_t>(k) * slots->nb[2]));
            x = builder.fusion(x, skip2, "fusions.0", fusion_positions);
            x = builder.decode_level(x, c.levels[1], "upsamplers.0");
            x = builder.fusion(x, skip1, "fusions.1", fusion_positions);
            x = builder.decode_level(x, c.levels[0], "upsamplers.1.slots." + std::to_string(k));
            ggml_set_output(x);
            ggml_build_forward_expand(graph.graph(), x);
            outputs.push_back(x);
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
