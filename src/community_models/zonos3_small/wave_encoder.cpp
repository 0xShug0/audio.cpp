#include "engine/community_models/zonos3_small/wave_encoder.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::models::zonos3::small {
namespace {

using core::TensorValue;

// Queries per attention block (zonos3/wave_encoder.py QUERY_BLOCK_TOKENS). Any block size gives the same banded
// attention; key windows are padded to a multiple of 256 keys, as CUDA flash attention needs.
constexpr int64_t kBlock = 256;
// Blocks per flash-attention call (BLOCKS_PER_PASS): bounds the copied key and value windows of long clips.
constexpr int64_t kPassBlocks = 64;
constexpr size_t kGraphNodes = 8192;
constexpr size_t kPersistentTensors = 64;

// Logical [rows, features] view of a ggml [features, rows] matrix.
TensorValue matrix(ggml_tensor * x) { return core::wrap_tensor(x, core::TensorShape::from_dims({x->ne[1], x->ne[0]})); }

struct LayerWeights {
    modules::NormWeights attn_norm, ffn_norm;
    modules::LinearWeights qkv, attn_out, ffn_up, ffn_down;
    TensorValue attn_scale, ffn_scale;
};

struct StageWeights {
    std::optional<modules::LinearWeights> in_proj;
    std::vector<LayerWeights> layers;
    modules::LinearWeights out_proj;
    int64_t width = 0;
    int64_t head_dim = 0;
};

// Inputs of one stage for one clip: rotary tables at the absolute token positions (float64 phases, like the
// reference's) and the attention masks of blocks of kBlock queries. Block b reads keys [b * kBlock - reach_back,
// b * kBlock - reach_back + window); only blocks whose window crosses an end of the clip need their own mask.
struct StageInputs {
    int64_t tokens = 0;
    int64_t blocks = 0;
    int64_t window = 0;
    int64_t reach_back = 0;
    int64_t head_end = 0;    // blocks [0, head_end) reach before the first token
    int64_t tail_begin = 0;  // blocks [tail_begin, blocks) reach past the last token
    ggml_tensor * cos = nullptr;   // [head_dim / 2, 1, tokens]: cos of every pair angle
    ggml_tensor * sin = nullptr;   // [head_dim / 2, 1, tokens]
    // F16 [window, kBlock, 1, n]: the shared mask of the other blocks, once per block of a call (CUDA flash attention
    // misreads a mask broadcast over many blocks).
    ggml_tensor * band = nullptr;
    ggml_tensor * head_mask = nullptr;  // F16 [window, kBlock, 1, head_end]
    ggml_tensor * tail_mask = nullptr;  // F16 [window, kBlock, 1, blocks - tail_begin]
};

}  // namespace

class WaveEncoder::Impl {
public:
    Impl(std::shared_ptr<const assets::TensorSource> source, const WaveEncoderHparams & hparams,
         core::ExecutionContext & execution)
        : source_(std::move(source)), hp_(hparams), execution_(execution) {
        const int gcd = std::gcd(hp_.sample_rate, hp_.internal_sample_rate);
        orig_ = hp_.sample_rate / gcd;
        new_ = hp_.internal_sample_rate / gcd;
        load_weights();
    }

    ~Impl() { graph_.reset(); }

    std::vector<float> encode(const std::vector<float> & samples) {
        if (samples.empty()) return {};
        const int64_t frames = (static_cast<int64_t>(samples.size()) + hp_.frame_samples - 1) / hp_.frame_samples;
        if (!graph_ || frames_ != frames) build_graph(frames);
        // One silent frame before the clip and two after it (with the remainder of the last frame), as in training.
        std::vector<float> padded(static_cast<size_t>(ggml_nelements(wave_)), 0.0f);
        std::copy(samples.begin(), samples.end(), padded.begin() + hp_.frame_samples);
        ggml_backend_tensor_set(wave_, padded.data(), 0, padded.size() * sizeof(float));
        graph_->compute();
        std::vector<float> out(static_cast<size_t>(ggml_nelements(output_)));
        ggml_backend_tensor_get(output_, out.data(), 0, out.size() * sizeof(float));
        return out;
    }

private:
    // The graph of one frame count; its rotary tables and masks depend on nothing else.
    void build_graph(int64_t frames) {
        graph_.reset();
        frames_ = 0;
        const size_t metadata = ggml_graph_overhead_custom(kGraphNodes, false) + kGraphNodes * ggml_tensor_overhead();
        graph_ = std::make_unique<core::PreparedGraph>(execution_, core::PreparedGraphConfig{
            "zonos3_small.wave_encoder", metadata, kGraphNodes, kPersistentTensors * ggml_tensor_overhead()});
        auto * pg = graph_->persistent_build_context().ggml;
        wave_ = ggml_new_tensor_1d(pg, GGML_TYPE_F32, (frames + 3) * hp_.frame_samples);
        ggml_set_input(wave_);
        const auto stages = plan_stages(pg, frames);
        graph_->allocate_persistent();
        fill_stage_inputs(stages);

        auto & ctx = graph_->build_context();
        auto * h = patches(ctx, wave_, frames);
        for (size_t s = 0; s < stages_.size(); ++s) {
            const auto & stage = stages_[s];
            if (stage.in_proj) h = linear(ctx, h, *stage.in_proj);
            for (const auto & layer : stage.layers) h = layer_forward(ctx, h, layer, stage, stages[s]);
            h = merge(ctx, linear(ctx, h, stage.out_proj), hp_.stages[s].merge);
        }
        output_ = h;
        ggml_set_output(output_);
        ggml_build_forward_expand(graph_->graph(), output_);
        graph_->allocate();
        frames_ = frames;
    }

    void load_weights() {
        const auto & source = *source_;
        store_ = std::make_unique<core::BackendWeightStore>(execution_.backend(), execution_.backend_type(),
                                                            "zonos3_small.wave_encoder.weights", 4 * 1024 * 1024);
        size_t loaded = 0;
        auto f32 = [&](const std::string & name, std::vector<int64_t> shape) {
            ++loaded;
            return store_->load_f32_tensor(source, name, shape);
        };
        auto norm = [&](const std::string & prefix, int64_t size) {
            loaded += 2;
            return modules::binding::norm_from_source(*store_, source, prefix, size);
        };
        auto projection = [&](const std::string & prefix, int64_t out, int64_t in) {
            ++loaded;
            return modules::binding::linear_from_source(*store_, source, prefix, assets::TensorStorageType::F32, out, in, false);
        };
        auto rows_of = [&](const std::string & name, size_t dim) { return source.require_metadata(name).shape.at(dim); };
        int64_t width_in = hp_.patch_samples;
        for (size_t s = 0; s < hp_.stages.size(); ++s) {
            const auto & config = hp_.stages[s];
            const std::string p = "stage." + std::to_string(s) + ".";
            StageWeights stage;
            stage.width = rows_of(p + "layer.0.qkv.weight", 1);
            if (stage.width % config.heads != 0 || (stage.width / config.heads) % 2 != 0) {
                throw std::runtime_error("zonos3_small: wave encoder stage " + std::to_string(s) +
                                         " width does not split into even-width heads");
            }
            stage.head_dim = stage.width / config.heads;
            const int64_t w = stage.width, ff = rows_of(p + "layer.0.ffn_up.weight", 0);
            if (source.has_tensor(p + "in_proj.weight")) {
                stage.in_proj = projection(p + "in_proj", w, width_in);
            } else if (width_in != w) {
                throw std::runtime_error("zonos3_small: wave encoder stage " + std::to_string(s) + " lacks in_proj");
            }
            for (int i = 0; i < config.layers; ++i) {
                const std::string l = p + "layer." + std::to_string(i) + ".";
                LayerWeights layer;
                layer.attn_norm = norm(l + "attn_norm", w);
                layer.qkv = projection(l + "qkv", 3 * w, w);
                layer.attn_out = projection(l + "attn_out", w, w);
                layer.attn_scale = f32(l + "attn_scale", {w});
                layer.ffn_norm = norm(l + "ffn_norm", w);
                layer.ffn_up = projection(l + "ffn_up", ff, w);
                layer.ffn_down = projection(l + "ffn_down", w, ff);
                layer.ffn_scale = f32(l + "ffn_scale", {w});
                stage.layers.push_back(std::move(layer));
            }
            const int64_t out = rows_of(p + "out_proj.weight", 0);
            stage.out_proj = projection(p + "out_proj", out, w);
            width_in = out * config.merge;
            stages_.push_back(std::move(stage));
        }
        if (width_in != hp_.latent_dim) throw std::runtime_error("zonos3_small: wave encoder output width differs from latent_dim");
        taps_ = rows_of("resample.kernel", 1);
        const int64_t margin = (taps_ - orig_) / 2;
        if (rows_of("resample.kernel", 0) != new_ || taps_ < orig_ || taps_ > 2 * orig_ || (taps_ - orig_) % 2 != 0 ||
            margin > hp_.frame_samples) {
            throw std::runtime_error("zonos3_small: wave encoder resample.kernel does not match its sample rates");
        }
        kernel_ = f32("resample.kernel", {new_, taps_});
        if (source.tensors().size() != loaded) {
            throw std::runtime_error("zonos3_small: wave-encoder GGUF: tensor count does not match its metadata");
        }
        store_->upload();
        source_->release_storage();
    }

    std::vector<StageInputs> plan_stages(ggml_context * pg, int64_t frames) const {
        std::vector<StageInputs> out;
        int64_t tokens = frames * (hp_.internal_frame_samples / hp_.patch_samples);
        for (size_t s = 0; s < hp_.stages.size(); ++s) {
            const auto & config = hp_.stages[s];
            StageInputs in;
            in.tokens = tokens;
            in.blocks = (tokens + kBlock - 1) / kBlock;
            in.reach_back = config.context - 1;
            in.window = (kBlock + in.reach_back + hp_.lookahead + kBlock - 1) / kBlock * kBlock;
            in.head_end = std::min(in.blocks, (in.reach_back + kBlock - 1) / kBlock);
            const int64_t past = tokens + in.reach_back - in.window;  // windows of blocks b > past / kBlock end past it
            in.tail_begin = std::clamp(past < 0 ? int64_t{0} : past / kBlock + 1, in.head_end, in.blocks);
            const int64_t hd = stages_[s].head_dim;
            in.cos = ggml_new_tensor_3d(pg, GGML_TYPE_F32, hd / 2, 1, tokens);
            in.sin = ggml_new_tensor_3d(pg, GGML_TYPE_F32, hd / 2, 1, tokens);
            ggml_set_input(in.cos);
            ggml_set_input(in.sin);
            if (in.tail_begin > in.head_end) {
                in.band = ggml_new_tensor_4d(pg, GGML_TYPE_F16, in.window, kBlock, 1, std::min(kPassBlocks, in.tail_begin - in.head_end));
                ggml_set_input(in.band);
            }
            if (in.head_end > 0) {
                in.head_mask = ggml_new_tensor_4d(pg, GGML_TYPE_F16, in.window, kBlock, 1, in.head_end);
                ggml_set_input(in.head_mask);
            }
            if (in.tail_begin < in.blocks) {
                in.tail_mask = ggml_new_tensor_4d(pg, GGML_TYPE_F16, in.window, kBlock, 1, in.blocks - in.tail_begin);
                ggml_set_input(in.tail_mask);
            }
            out.push_back(in);
            tokens /= config.merge;
        }
        return out;
    }

    void fill_stage_inputs(const std::vector<StageInputs> & stages) const {
        const ggml_fp16_t open = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t closed = ggml_fp32_to_fp16(-INFINITY);
        for (size_t s = 0; s < stages.size(); ++s) {
            const auto & in = stages[s];
            const int64_t hd = stages_[s].head_dim, context = hp_.stages[s].context;
            const int64_t half = hd / 2;
            std::vector<float> cos(static_cast<size_t>(half * in.tokens)), sin(cos.size());
            for (int64_t i = 0; i < half; ++i) {
                const double frequency = std::exp(static_cast<double>(i) * (-std::log(static_cast<double>(hp_.rope_freq_base)) * 2.0 /
                                                                        static_cast<double>(hd)));
                for (int64_t t = 0; t < in.tokens; ++t) {
                    const double phase = static_cast<double>(t) * frequency;
                    cos[static_cast<size_t>(t * half + i)] = static_cast<float>(std::cos(phase));
                    sin[static_cast<size_t>(t * half + i)] = static_cast<float>(std::sin(phase));
                }
            }
            ggml_backend_tensor_set(in.cos, cos.data(), 0, cos.size() * sizeof(float));
            ggml_backend_tensor_set(in.sin, sin.data(), 0, sin.size() * sizeof(float));

            // Query j of block b (token b * kBlock + j) sees window key w (token b * kBlock + w - reach_back) when
            // their distance d = j + reach_back - w lies in [-lookahead, context) and the key is in the clip; a
            // query always sees itself.
            auto allowed = [&](int64_t b, int64_t j, int64_t w) {
                const int64_t d = j + in.reach_back - w, key = b * kBlock + w - in.reach_back;
                return d == 0 || (d >= -hp_.lookahead && d < context && key >= 0 && key < in.tokens);
            };
            const auto plane = static_cast<size_t>(in.window * kBlock);
            if (in.band) {
                std::vector<ggml_fp16_t> band(plane * static_cast<size_t>(in.band->ne[3]));
                for (int64_t j = 0; j < kBlock; ++j) {
                    for (int64_t w = 0; w < in.window; ++w) {
                        const int64_t d = j + in.reach_back - w;
                        band[static_cast<size_t>(j * in.window + w)] = d >= -hp_.lookahead && d < context ? open : closed;
                    }
                }
                for (size_t b = 1; b < static_cast<size_t>(in.band->ne[3]); ++b) {
                    std::copy_n(band.begin(), plane, band.begin() + static_cast<std::ptrdiff_t>(b * plane));
                }
                ggml_backend_tensor_set(in.band, band.data(), 0, band.size() * sizeof(ggml_fp16_t));
            }
            auto edge = [&](ggml_tensor * mask, int64_t first, int64_t last) {
                std::vector<ggml_fp16_t> values(plane * static_cast<size_t>(last - first));
                for (int64_t b = first; b < last; ++b) {
                    for (int64_t j = 0; j < kBlock; ++j) {
                        for (int64_t w = 0; w < in.window; ++w) {
                            values[static_cast<size_t>(((b - first) * kBlock + j) * in.window + w)] = allowed(b, j, w) ? open : closed;
                        }
                    }
                }
                ggml_backend_tensor_set(mask, values.data(), 0, values.size() * sizeof(ggml_fp16_t));
            };
            if (in.head_mask) edge(in.head_mask, 0, in.head_end);
            if (in.tail_mask) edge(in.tail_mask, in.tail_begin, in.blocks);
        }
    }

    ggml_tensor * linear(core::ModuleBuildContext & ctx, ggml_tensor * x, const modules::LinearWeights & w) const {
        return modules::LinearModule({w.weight.shape.dims[1], w.weight.shape.dims[0], w.bias.has_value(), GGML_PREC_F32})
            .build(ctx, matrix(x), w).tensor;
    }

    ggml_tensor * layer_norm(core::ModuleBuildContext & ctx, ggml_tensor * x, const modules::NormWeights & w) const {
        return modules::LayerNormModule({w.weight->shape.dims[0], hp_.norm_eps, true, true}).build(ctx, matrix(x), w).tensor;
    }

    // The clip resampled to the internal rate (zonos3.audio.apply_sinc_kernel: output phase j of resampling frame r
    // reads taps input samples from r * orig - margin), without the silent lead frame: [patch_samples, tokens].
    ggml_tensor * patches(core::ModuleBuildContext & ctx, ggml_tensor * wave, int64_t frames) const {
        auto * g = ctx.ggml;
        const int64_t margin = (taps_ - orig_) / 2;
        const int64_t lead = hp_.frame_samples / orig_;  // resampling frames per latent frame
        const int64_t count = frames * lead;
        // Window r: its own orig samples, then the first taps - orig samples of the next frame.
        const size_t first = static_cast<size_t>(lead * orig_ - margin) * sizeof(float), stride = static_cast<size_t>(orig_) * sizeof(float);
        auto * own = ggml_view_2d(g, wave, orig_, count, stride, first);
        auto * next = ggml_view_2d(g, wave, taps_ - orig_, count, stride, first + stride);
        auto * internal = ggml_mul_mat(g, kernel_.tensor, ggml_concat(g, own, next, 0));  // [new, count]
        ggml_mul_mat_set_prec(internal, GGML_PREC_F32);
        return ggml_reshape_2d(g, internal, hp_.patch_samples, count * new_ / hp_.patch_samples);
    }

    // Rotary positions on the interleaved pairs (re, im) of x [head_dim, heads, tokens]: (re cos - im sin,
    // re sin + im cos). The result holds each head's rotated pairs de-interleaved, [re..., im...]: queries and keys
    // share the layout, so the attention scores do not depend on it.
    ggml_tensor * rotate(core::ModuleBuildContext & ctx, ggml_tensor * x, const StageInputs & in, int64_t hd) const {
        auto * g = ctx.ggml;
        const int64_t half = hd / 2, heads = x->ne[1], tokens = x->ne[2];
        auto * pairs = ggml_view_4d(g, x, 2, half, heads, tokens, 2 * sizeof(float), x->nb[1], x->nb[2], 0);
        auto * split = ggml_cont(g, ggml_permute(g, pairs, 1, 0, 2, 3));  // [half, 2, heads, tokens]
        auto part = [&](int i) {
            return ggml_view_3d(g, split, half, heads, tokens, split->nb[2], split->nb[3], static_cast<size_t>(i) * split->nb[1]);
        };
        auto * re = part(0);
        auto * im = part(1);
        auto * rotated_re = ggml_sub(g, ggml_mul(g, re, in.cos), ggml_mul(g, im, in.sin));
        auto * rotated_im = ggml_add(g, ggml_mul(g, re, in.sin), ggml_mul(g, im, in.cos));
        return ggml_concat(g, rotated_re, rotated_im, 0);
    }

    // Banded attention of q, k, v [head_dim, heads, tokens] -> [width, tokens].
    ggml_tensor * attend(core::ModuleBuildContext & ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                         const StageInputs & in, int64_t hd) const {
        auto * g = ctx.ggml;
        const int64_t heads = q->ne[1];
        // Token padding of a contiguous [head_dim, heads, tokens], done flat: CUDA's pad kernel puts the outer axes in
        // grid dimensions limited to 65535.
        auto pad = [&](ggml_tensor * t, int64_t before, int64_t after) {
            const int64_t row = hd * heads;
            auto * flat = ggml_pad_ext(g, ggml_reshape_1d(g, t, ggml_nelements(t)), static_cast<int>(before * row),
                                       static_cast<int>(after * row), 0, 0, 0, 0, 0, 0);
            return ggml_reshape_3d(g, flat, hd, heads, in.tokens + before + after);
        };
        auto * queries = pad(q, 0, in.blocks * kBlock - in.tokens);
        // Keys and values with reach_back slots before the clip and room for the last window after it.
        const int64_t keys = (in.blocks - 1) * kBlock + in.window;
        auto * kp = pad(k, in.reach_back, keys - in.reach_back - in.tokens);
        auto * vp = pad(ggml_cont(g, v), in.reach_back, keys - in.reach_back - in.tokens);
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        // Keys or values of blocks [first, first + n): [head_dim, window, heads, n], copied from window / kBlock
        // chunks of kBlock keys (block b's window is chunks b, b + 1, ...); F16 off the CPU, where flash attention
        // reads F16 keys.
        auto windows = [&](ggml_tensor * t, int64_t first, int64_t n) {
            ggml_tensor * w = nullptr;
            for (int64_t c = 0; c < in.window / kBlock; ++c) {
                auto * chunk = ggml_view_4d(g, t, hd, heads, kBlock, n, t->nb[1], t->nb[2], t->nb[2] * kBlock,
                                            t->nb[2] * kBlock * static_cast<size_t>(first + c));
                w = w ? ggml_concat(g, w, chunk, 2) : chunk;
            }
            if (ctx.backend_type != core::BackendType::Cpu) w = ggml_cast(g, w, GGML_TYPE_F16);
            return ggml_permute(g, w, 0, 2, 1, 3);
        };
        auto group = [&](int64_t first, int64_t n, ggml_tensor * mask) {
            auto * qv = ggml_permute(g, ggml_view_4d(g, queries, hd, heads, kBlock, n, queries->nb[1], queries->nb[2],
                                                     queries->nb[2] * kBlock, queries->nb[2] * kBlock * static_cast<size_t>(first)),
                                     0, 2, 1, 3);
            auto * out = ggml_flash_attn_ext(g, qv, windows(kp, first, n), windows(vp, first, n), mask, scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
            return out;  // [head_dim, heads, kBlock, n]
        };
        ggml_tensor * out = nullptr;
        auto append = [&](ggml_tensor * part) { out = out ? ggml_concat(g, out, part, 3) : part; };
        if (in.head_end > 0) append(group(0, in.head_end, in.head_mask));
        for (int64_t b = in.head_end; b < in.tail_begin; b += kPassBlocks) {
            const int64_t n = std::min(kPassBlocks, in.tail_begin - b);
            append(group(b, n, ggml_view_4d(g, in.band, in.window, kBlock, 1, n, in.band->nb[1], in.band->nb[2], in.band->nb[3], 0)));
        }
        if (in.tail_begin < in.blocks) append(group(in.tail_begin, in.blocks - in.tail_begin, in.tail_mask));
        auto * flat = ggml_reshape_2d(g, out, hd * heads, in.blocks * kBlock);
        return ggml_view_2d(g, flat, flat->ne[0], in.tokens, flat->nb[1], 0);
    }

    ggml_tensor * layer_forward(core::ModuleBuildContext & ctx, ggml_tensor * h, const LayerWeights & w,
                                const StageWeights & stage, const StageInputs & in) const {
        auto * g = ctx.ggml;
        const int64_t width = stage.width, hd = stage.head_dim, heads = width / hd, tokens = h->ne[1];
        auto * qkv = linear(ctx, layer_norm(ctx, h, w.attn_norm), w.qkv);
        auto part = [&](int i) {
            return ggml_view_3d(g, qkv, hd, heads, tokens, static_cast<size_t>(hd) * sizeof(float), qkv->nb[1],
                                static_cast<size_t>(i * width) * sizeof(float));
        };
        auto * attended = attend(ctx, rotate(ctx, part(0), in, hd), rotate(ctx, part(1), in, hd), part(2), in, hd);
        h = ggml_add(g, h, ggml_mul(g, linear(ctx, attended, w.attn_out), w.attn_scale.tensor));
        const auto gelu = modules::GeluModule().build(ctx, matrix(linear(ctx, layer_norm(ctx, h, w.ffn_norm), w.ffn_up)));
        return ggml_add(g, h, ggml_mul(g, linear(ctx, gelu.tensor, w.ffn_down), w.ffn_scale.tensor));
    }

    // [channels, tokens] -> [merge * channels, tokens / merge]; feature c * merge + m of group t is channel c of token
    // t * merge + m.
    static ggml_tensor * merge(core::ModuleBuildContext & ctx, ggml_tensor * x, int merge) {
        if (merge == 1) return x;
        auto * g = ctx.ggml;
        const int64_t channels = x->ne[0], groups = x->ne[1] / merge;
        auto * grouped = ggml_permute(g, ggml_reshape_3d(g, x, channels, merge, groups), 1, 0, 2, 3);
        return ggml_reshape_2d(g, ggml_cont(g, grouped), merge * channels, groups);
    }

    std::shared_ptr<const assets::TensorSource> source_;
    WaveEncoderHparams hp_;
    core::ExecutionContext & execution_;
    std::unique_ptr<core::BackendWeightStore> store_;
    std::vector<StageWeights> stages_;
    TensorValue kernel_;
    // One graph for the last frame count; a clip of another length rebuilds it.
    std::unique_ptr<core::PreparedGraph> graph_;
    int64_t frames_ = 0;
    ggml_tensor * wave_ = nullptr;
    ggml_tensor * output_ = nullptr;
    int64_t orig_ = 0;  // reduced input rate (735)
    int64_t new_ = 0;   // reduced internal rate (736)
    int64_t taps_ = 0;
};

WaveEncoder::WaveEncoder(std::shared_ptr<const assets::TensorSource> source, const WaveEncoderHparams & hparams,
                         core::ExecutionContext & execution)
    : impl_(std::make_unique<Impl>(std::move(source), hparams, execution)) {}

WaveEncoder::~WaveEncoder() = default;

std::vector<float> WaveEncoder::encode(const std::vector<float> & samples_44k) { return impl_->encode(samples_44k); }

}  // namespace engine::models::zonos3::small
