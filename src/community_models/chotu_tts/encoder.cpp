#include "engine/community_models/chotu_tts/encoder.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "looped_transformer.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace engine::community_models::chotu_tts {
namespace {
constexpr int width = 96, heads = 4, dim = 24, window = 60, sinks = 2;
constexpr int iterations = 4;
constexpr int cache_size = heads * window * dim;
void finite(const std::vector<float> & values) {
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("Chotu input contains nonfinite values");
}
}

class Encoder::Impl {
public:
    Impl(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces)
        : weights_(execution.backend(), execution.backend_type(), "chotu.encoder.weights", 64 * 1024),
          graph_(execution, {"chotu.encoder", 2 * 1024 * 1024, 4096}) {
        retain_traces_ = retain_traces;
        auto load = [&](const std::string & name, std::initializer_list<int64_t> shape) {
            return weights_.load_f32_tensor(source, name, shape).tensor;
        };
        embedding_ = load("pred.emb.weight", {179, width});
        loop_weights_ = detail::load_loop(weights_, source, "pred.encoder", width);
        for (int layer = 0; layer < iterations; ++layer) {
            const auto prefix = "pred.encoder.loop" + std::to_string(layer);
            loop_[layer] = load(prefix + ".embedding", {1, 1, width});
            sink_k_[layer] = load(prefix + ".sink_k", {1, heads, sinks, dim});
            sink_v_[layer] = load(prefix + ".sink_v", {1, heads, sinks, dim});
        }
        duration_in_ = detail::load_linear(weights_, source, "pred.dur_head.0", width, 32);
        duration_out_ = detail::load_linear(weights_, source, "pred.dur_head.2", 32, 1);
        frequencies_ = source.require_f32("pred.encoder.rope_frequencies", {1, dim / 2});
        finite(frequencies_);
        weights_.upload();
    }

    void reset() { graph_.reset(); length_ = 0; trace_.clear(); }
    size_t graph_builds() const { return builds_; }

    void build(int64_t length) {
        reset();
        auto context = graph_.build_context();
        auto * ctx = context.ggml;
        const auto all = sinks + window + length;
        const auto input = [&](ggml_type type, int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
            auto * value = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
            ggml_set_input(value);
            return value;
        };
        ids_ = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, length);
        ggml_set_input(ids_);
        voice_ = input(GGML_TYPE_F32, width);
        for (int layer = 0; layer < iterations; ++layer) {
            old_k_[layer] = input(GGML_TYPE_F32, dim, window, heads);
            old_v_[layer] = input(GGML_TYPE_F32, dim, window, heads);
        }
        cos_ = input(GGML_TYPE_F32, dim / 2, length);
        sin_ = input(GGML_TYPE_F32, dim / 2, length);
        mask_ = input(GGML_TYPE_F32, all, length);
        auto * x = ggml_add(ctx, ggml_get_rows(ctx, embedding_, ids_), voice_);
        trace_["embedding"] = x;
        for (int layer = 0; layer < iterations; ++layer) {
            const auto prefix = "loop" + std::to_string(layer) + "_";
            x = detail::build_loop(context, loop_weights_,
                {x, loop_[layer], sink_k_[layer], sink_v_[layer], old_k_[layer], old_v_[layer], cos_, sin_, mask_},
                width, 0.20412415266036987F, trace_, prefix);
        }
        trace_.erase("loop3_output");
        trace_["output"] = x;
        // The trace owns storage rather than LinearModule's final reshape view.
        trace_["duration_logits"] = ggml_cont(ctx,
            detail::project(context, ggml_silu(ctx, detail::project(context, x, duration_in_, width, 32, length)),
                duration_out_, 32, 1, length));
        if (!retain_traces_) {
            for (auto it = trace_.begin(); it != trace_.end();) {
                const auto & name = it->first;
                const bool state = name.find("_k_rot") != std::string::npos || name.find("_v") != std::string::npos;
                if (name != "output" && name != "duration_logits" && !state) it = trace_.erase(it);
                else ++it;
            }
        }
        for (auto & item : trace_) {
            ggml_set_output(item.second); // Preserve intermediate buffers for validation.
            ggml_build_forward_expand(graph_.graph(), item.second);
        }
        graph_.allocate();
        length_ = length;
        ++builds_;
    }

    EncoderResult run(const EncoderInput & in) {
        if (in.ids.empty() || in.ids.size() > 1024 || in.voice.size() != 224 || in.kv.size() != iterations * 2 * cache_size ||
            in.commit <= 0 || in.commit > static_cast<int64_t>(in.ids.size()) || in.position < 0 || in.position > 1000000)
            throw std::invalid_argument("invalid Chotu encoder input shape, position or commit");
        for (const auto id : in.ids) if (id < 0 || id >= 179) throw std::invalid_argument("invalid Chotu phoneme ID");
        finite(in.voice);
        finite(in.kv);
        const auto length = static_cast<int64_t>(in.ids.size());
        if (length_ != length) build(length);
        const auto upload = [](ggml_tensor * tensor, const void * data) {
            ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor));
        };
        upload(ids_, in.ids.data());
        upload(voice_, in.voice.data());
        for (int layer = 0; layer < iterations; ++layer) {
            upload(old_k_[layer], in.kv.data() + layer * 2 * cache_size);
            upload(old_v_[layer], in.kv.data() + (layer * 2 + 1) * cache_size);
        }
        std::vector<float> cos(length * dim / 2), sin(cos.size()), mask((sinks + window + length) * length);
        for (int64_t t = 0; t < length; ++t) {
            for (int j = 0; j < dim / 2; ++j) {
                const float angle = static_cast<float>(in.position + t) * frequencies_[j];
                cos[t * dim / 2 + j] = std::cos(angle);
                sin[t * dim / 2 + j] = std::sin(angle);
            }
            for (int64_t s = 0; s < sinks + window + length; ++s) {
                const auto p = in.position + s - sinks - window;
                const bool valid = s < sinks || (p >= 0 && p >= in.position + t - window + 1 && p <= in.position + t + 2);
                mask[t * (sinks + window + length) + s] = valid ? 0.0F : -1.0e9F;
            }
        }
        upload(cos_, cos.data()); upload(sin_, sin.data()); upload(mask_, mask.data());
        graph_.compute();
        EncoderResult result;
        result.position = in.position + in.commit;
        for (const auto & item : trace_) {
            auto & values = result.tensors[item.first];
            values.resize(ggml_nelements(item.second));
            ggml_backend_tensor_get(item.second, values.data(), 0, ggml_nbytes(item.second));
            finite(values);
        }
        auto & next = result.tensors["new_kv"];
        next.resize(iterations * 2 * cache_size);
        // Commit only the requested prefix, retaining the newest 60 slots.
        for (int layer = 0; layer < iterations; ++layer) for (int kind = 0; kind < 2; ++kind) {
            const auto prefix = "loop" + std::to_string(layer) + "_";
            const auto & current = result.tensors.at(prefix + (kind == 0 ? "k_rot" : "v"));
            const auto base = (layer * 2 + kind) * cache_size;
            for (int h = 0; h < heads; ++h) for (int t = 0; t < window; ++t) {
                const auto offset = in.commit + t;
                const float * src = offset < window ?
                    in.kv.data() + base + (h * window + offset) * dim :
                    current.data() + (h * length + offset - window) * dim;
                std::copy_n(src, dim, next.data() + base + (h * window + t) * dim);
            }
        }
        for (float log_duration : result.tensors.at("duration_logits")) {
            const float duration = std::exp(std::clamp(log_duration, 0.0F, 4.5F));
            // ONNX Round is ties-to-even, independent of the process rounding mode.
            const auto lower = static_cast<int64_t>(std::floor(duration));
            const float fraction = duration - static_cast<float>(lower);
            const auto rounded = lower + (fraction > 0.5F || (fraction == 0.5F && lower % 2 != 0));
            result.durations.push_back(std::max<int64_t>(1, rounded));
            if (static_cast<int64_t>(result.durations.size()) <= in.commit)
                result.committed_frames += result.durations.back();
        }
        if (!retain_traces_) {
            for (auto it = result.tensors.begin(); it != result.tensors.end();) {
                if (it->first != "output" && it->first != "new_kv") it = result.tensors.erase(it);
                else ++it;
            }
        }
        return result;
    }
private:
    core::BackendWeightStore weights_;
    core::PreparedGraph graph_;
    modules::LinearWeights duration_in_, duration_out_;
    detail::LoopWeights loop_weights_;
    ggml_tensor * embedding_;
    std::array<ggml_tensor *, iterations> loop_{}, sink_k_{}, sink_v_{}, old_k_{}, old_v_{};
    ggml_tensor * ids_ = nullptr, * voice_ = nullptr;
    ggml_tensor * cos_ = nullptr, * sin_ = nullptr, * mask_ = nullptr;
    std::map<std::string, ggml_tensor *> trace_;
    std::vector<float> frequencies_;
    int64_t length_ = 0;
    size_t builds_ = 0;
    bool retain_traces_ = true;
};

Encoder::Encoder(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces)
    : impl_(std::make_unique<Impl>(source, execution, retain_traces)) {}
Encoder::~Encoder() = default;
EncoderResult Encoder::run(const EncoderInput & input) { return impl_->run(input); }
void Encoder::reset() { impl_->reset(); }
size_t Encoder::graph_builds() const { return impl_->graph_builds(); }
} // namespace engine::community_models::chotu_tts
