#include "engine/community_models/chotu_tts/decoder.h"
#include "engine/framework/core/prepared_graph.h"
#include "looped_transformer.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace engine::community_models::chotu_tts {
namespace {
constexpr int width = 160, dim = 40, heads = 4, iterations = 4, window = 122, sinks = 2;
constexpr int cache_size = heads * window * dim;
constexpr int max_frames = 2048;
void finite(const std::vector<float> & values) {
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
        throw std::invalid_argument("Chotu decoder received nonfinite tensor data");
}
}

class Decoder::Impl {
public:
    Impl(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces)
        : weights_(execution.backend(), execution.backend_type(), "chotu.decoder.weights", 64 * 1024),
          graph_(execution, {"chotu.decoder", 2 * 1024 * 1024, 4096}) {
        retain_traces_ = retain_traces;
        loop_weights_ = detail::load_loop(weights_, source, "pred.decoder", width);
        input_projection_ = detail::load_linear(weights_, source, "pred.dec_in", 102, width);
        speaker_projection_ = detail::load_linear(weights_, source, "pred.dec_spk_proj", 128, width);
        film_in_ = detail::load_linear(weights_, source, "pred.dec_film.0", 128, 16);
        film_out_ = detail::load_linear(weights_, source, "pred.dec_film.2", 16, 8 * width);
        output_projection_ = detail::load_linear(weights_, source, "pred.out_head", width, 88);
        for (int layer = 0; layer < iterations; ++layer) {
            const auto prefix = "pred.decoder.loop" + std::to_string(layer);
            loop_[layer] = weights_.load_f32_tensor(source, prefix + ".embedding", {1, 1, width}).tensor;
            sink_k_[layer] = weights_.load_f32_tensor(source, prefix + ".sink_k", {1, heads, sinks, dim}).tensor;
            sink_v_[layer] = weights_.load_f32_tensor(source, prefix + ".sink_v", {1, heads, sinks, dim}).tensor;
        }
        frequencies_ = source.require_f32("pred.decoder.rope_frequencies", {1, dim / 2});
        finite(frequencies_);
        weights_.upload();
    }
    void reset() { graph_.reset(); length_ = 0; trace_.clear(); }
    size_t graph_builds() const { return builds_; }

    void build(int64_t length) {
        reset();
        auto context = graph_.build_context();
        auto * ctx = context.ggml;
        const auto input = [&](int64_t n0, int64_t n1 = 1, int64_t n2 = 1) {
            auto * value = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
            ggml_set_input(value);
            return value;
        };
        expanded_ = input(102, length);
        voice_ = input(128);
        cos_ = input(dim / 2, length);
        sin_ = input(dim / 2, length);
        mask_ = input(sinks + window + length, length);
        for (int layer = 0; layer < iterations; ++layer) {
            old_k_[layer] = input(dim, window, heads);
            old_v_[layer] = input(dim, window, heads);
        }
        auto * speaker = ggml_cont(ctx, detail::project(context, voice_, speaker_projection_, 128, width, 1));
        auto * film = ggml_cont(ctx, detail::project(context,
            ggml_silu(ctx, detail::project(context, voice_, film_in_, 128, 16, 1)), film_out_, 16, 8 * width, 1));
        trace_["speaker"] = speaker;
        trace_["film"] = film;
        auto * x = ggml_add(ctx, detail::project(context, expanded_, input_projection_, 102, width, length), speaker);
        trace_["projection"] = x;
        for (int layer = 0; layer < iterations; ++layer) {
            const auto prefix = "loop" + std::to_string(layer) + "_";
            auto * gamma = ggml_view_1d(ctx, film, width, layer * 2 * width * sizeof(float));
            auto * beta = ggml_view_1d(ctx, film, width, (layer * 2 + 1) * width * sizeof(float));
            auto * scale = ggml_scale_bias(ctx, gamma, 1.0F, 1.0F);
            x = detail::build_loop(context, loop_weights_,
                {x, loop_[layer], sink_k_[layer], sink_v_[layer], old_k_[layer], old_v_[layer],
                 cos_, sin_, mask_, scale, beta}, width, 0.15811388300841897F, trace_, prefix);
        }
        trace_["output"] = ggml_cont(ctx, detail::project(context, x, output_projection_, width, 88, length));
        if (!retain_traces_) {
            for (auto it = trace_.begin(); it != trace_.end();) {
                const auto & name = it->first;
                const bool state = name.find("_k_rot") != std::string::npos || name.find("_v") != std::string::npos;
                if (name != "output" && name != "duration_logits" && !state) it = trace_.erase(it);
                else ++it;
            }
        }
        for (const auto & item : trace_) {
            ggml_set_output(item.second);
            ggml_build_forward_expand(graph_.graph(), item.second);
        }
        graph_.allocate();
        length_ = length;
        ++builds_;
    }

    DecoderResult run(const DecoderInput & in) {
        if (in.durations.empty() || in.durations.size() > 1024 || in.hidden.size() != in.durations.size() * 96 ||
            in.voice.size() != 224 || in.kv.size() != iterations * 2 * cache_size ||
            in.commit <= 0 || in.commit > static_cast<int64_t>(in.durations.size()) || in.position < 0 || in.position > 1000000)
            throw std::invalid_argument("invalid Chotu decoder shape, position or commit");
        DecoderResult result;
        for (size_t i = 0; i < in.durations.size(); ++i) {
            const auto duration = in.durations[i];
            if (duration < 1 || duration > 90) throw std::invalid_argument("Chotu duration must be in [1,90]");
            result.frames += duration;
            if (i < static_cast<size_t>(in.commit)) result.committed_frames += duration;
        }
        if (result.frames > max_frames) throw std::invalid_argument("Chotu decoder exceeds the 2048-frame probe limit");
        finite(in.hidden); finite(in.voice); finite(in.kv);
        result.position = in.position + result.committed_frames;
        const auto length = result.frames;
        if (length_ != length) build(length);
        auto & expanded = result.tensors["expanded"];
        expanded.resize(length * 102);
        int64_t frame = 0;
        for (size_t token = 0; token < in.durations.size(); ++token) {
            const auto duration = in.durations[token];
            for (int64_t t = 0; t < duration; ++t, ++frame) {
                auto * row = expanded.data() + frame * 102;
                std::copy_n(in.hidden.data() + token * 96, 96, row);
                const float fraction = duration > 1 ? static_cast<float>(t) / static_cast<float>(duration - 1) : 0.5F;
                row[96] = fraction;
                row[97] = fraction * fraction;
                row[98] = static_cast<float>(std::min<int64_t>(t, 10)) / 10.0F;
                row[99] = static_cast<float>(std::min<int64_t>(duration - 1 - t, 10)) / 10.0F;
                row[100] = std::log(static_cast<float>(duration));
                row[101] = std::tanh((static_cast<float>(in.position) + static_cast<float>(frame)) / 300.0F);
            }
        }
        const auto upload = [](ggml_tensor * t, const float * data) {
            ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
        };
        upload(expanded_, expanded.data()); upload(voice_, in.voice.data() + 96);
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
                const bool valid = s < sinks || (p >= 0 && p >= in.position + t - window + 1 && p <= in.position + t + 4);
                mask[t * (sinks + window + length) + s] = valid ? 0.0F : -1.0e9F;
            }
        }
        upload(cos_, cos.data()); upload(sin_, sin.data()); upload(mask_, mask.data());
        graph_.compute();
        for (const auto & item : trace_) {
            auto & values = result.tensors[item.first];
            values.resize(ggml_nelements(item.second));
            ggml_backend_tensor_get(item.second, values.data(), 0, ggml_nbytes(item.second));
            finite(values);
        }
        auto & next = result.tensors["new_kv"];
        next.resize(iterations * 2 * cache_size);
        for (int layer = 0; layer < iterations; ++layer) for (int kind = 0; kind < 2; ++kind) {
            const auto prefix = "loop" + std::to_string(layer) + "_";
            const auto & current = result.tensors.at(prefix + (kind == 0 ? "k_rot" : "v"));
            const auto base = (layer * 2 + kind) * cache_size;
            for (int h = 0; h < heads; ++h) for (int t = 0; t < window; ++t) {
                const auto offset = result.committed_frames + t;
                const float * src = offset < window ? in.kv.data() + base + (h * window + offset) * dim :
                    current.data() + (h * length + offset - window) * dim;
                std::copy_n(src, dim, next.data() + base + (h * window + t) * dim);
            }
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
    detail::LoopWeights loop_weights_;
    modules::LinearWeights input_projection_, speaker_projection_, film_in_, film_out_, output_projection_;
    std::array<ggml_tensor *, iterations> loop_{}, sink_k_{}, sink_v_{}, old_k_{}, old_v_{};
    ggml_tensor * expanded_ = nullptr, * voice_ = nullptr, * cos_ = nullptr, * sin_ = nullptr, * mask_ = nullptr;
    std::vector<float> frequencies_;
    std::map<std::string, ggml_tensor *> trace_;
    int64_t length_ = 0;
    size_t builds_ = 0;
    bool retain_traces_ = true;
};
Decoder::Decoder(const assets::TensorSource & source, const core::ExecutionContext & execution, bool retain_traces)
    : impl_(std::make_unique<Impl>(source, execution, retain_traces)) {}
Decoder::~Decoder() = default;
DecoderResult Decoder::run(const DecoderInput & input) { return impl_->run(input); }
void Decoder::reset() { impl_->reset(); }
size_t Decoder::graph_builds() const { return impl_->graph_builds(); }
} // namespace engine::community_models::chotu_tts
