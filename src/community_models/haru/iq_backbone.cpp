#include "iq_backbone.h"

#include "engine/community_models/haru/assets.h"
#include "engine/framework/moe_engine/moe_engine.h"
#include "engine/framework/moe_engine/moe_prepared_graph.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <ggml-cpp.h>

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace engine::community_models::haru {
namespace {

constexpr const char * output_weight = "backbone/output.weight";

std::string block_name(int64_t layer) { return "backbone/blk." + std::to_string(layer) + "."; }

class IqAttentionSource final : public assets::TensorSource {
public:
    IqAttentionSource(std::shared_ptr<const assets::TensorSource> source, const modules::Qwen35DecoderConfig & config)
        : source_(std::move(source)) {
        bind("lm.embed_tokens.weight", "backbone/token_embd.weight");
        bind("lm_head.weight", output_weight);
        bind("lm.norm.weight", "backbone/output_norm.weight", Transform::UnshiftNorm);
        for (int64_t layer = 0; layer < config.layers; ++layer) {
            const auto key = "lm.layers." + std::to_string(layer) + ".";
            const auto block = block_name(layer);
            bind(key + "input_layernorm.weight", block + "attn_norm.weight", Transform::UnshiftNorm);
            bind(key + "post_attention_layernorm.weight", block + "post_attention_norm.weight", Transform::UnshiftNorm);
            if ((layer + 1) % config.full_attention_interval == 0) {
                const auto prefix = key + "self_attn.";
                bind(prefix + "q_proj.weight", block + "attn_q.weight");
                bind(prefix + "k_proj.weight", block + "attn_k.weight");
                bind(prefix + "v_proj.weight", block + "attn_v.weight");
                bind(prefix + "o_proj.weight", block + "attn_output.weight");
                bind(prefix + "q_norm.weight", block + "attn_q_norm.weight", Transform::UnshiftNorm);
                bind(prefix + "k_norm.weight", block + "attn_k_norm.weight", Transform::UnshiftNorm);
            } else {
                const auto prefix = key + "linear_attn.";
                bind(prefix + "in_proj_qkv.weight", block + "attn_qkv.weight");
                bind(prefix + "in_proj_z.weight", block + "attn_gate.weight");
                bind(prefix + "in_proj_b.weight", block + "ssm_beta.weight");
                bind(prefix + "in_proj_a.weight", block + "ssm_alpha.weight");
                bind(prefix + "conv1d.weight", block + "ssm_conv1d.weight", Transform::ConvAxis);
                bind(prefix + "dt_bias", block + "ssm_dt.bias");
                bind(prefix + "A_log", block + "ssm_a", Transform::LogDecay);
                bind(prefix + "norm.weight", block + "ssm_norm.weight");
                bind(prefix + "out_proj.weight", block + "ssm_out.weight");
            }
        }
    }

    const std::filesystem::path & source_path() const noexcept override { return source_->source_path(); }
    bool has_tensor(std::string_view name) const noexcept override { return aliases_.find(name) != aliases_.end(); }

    assets::TensorMetadata require_metadata(std::string_view name) const override {
        const auto & entry = alias(name);
        auto metadata = source_->require_metadata(entry.name);
        metadata.name = name;
        if (entry.transform == Transform::ConvAxis) metadata.shape.insert(metadata.shape.begin() + 1, 1);
        return metadata;
    }

    std::vector<assets::TensorMetadata> tensors() const override {
        std::vector<assets::TensorMetadata> result;
        result.reserve(aliases_.size());
        for (const auto & item : aliases_) result.push_back(require_metadata(item.first));
        return result;
    }

    assets::RawTensorData require_tensor_data(std::string_view name) const override {
        const auto & entry = alias(name);
        auto data = source_->require_tensor_data(entry.name);
        data.metadata = require_metadata(name);
        if (entry.transform == Transform::LogDecay || entry.transform == Transform::UnshiftNorm) {
            auto values = require_f32(name, std::nullopt);
            if (data.bytes.size() != values.size() * sizeof(float)) throw std::runtime_error("Haru IQ F32 bytes differ");
            std::memcpy(data.bytes.data(), values.data(), data.bytes.size());
        }
        return data;
    }

    std::vector<float> require_f32(std::string_view name,
        const std::optional<std::vector<int64_t>> & shape) const override {
        const auto & entry = alias(name);
        if (shape) assets::require_tensor_shape(*this, name, *shape);
        auto values = source_->require_f32(entry.name);
        if (entry.transform == Transform::UnshiftNorm) {
            for (auto & value : values) value -= 1.0F;
        } else if (entry.transform == Transform::LogDecay) {
            for (auto & value : values) {
                if (!(value < 0) || !std::isfinite(value)) throw std::invalid_argument("invalid Haru IQ decay");
                value = std::log(-value);
            }
        }
        return values;
    }

    std::optional<std::vector<float>> optional_f32(std::string_view name,
        const std::optional<std::vector<int64_t>> & shape) const override {
        if (!has_tensor(name)) return std::nullopt;
        return require_f32(name, shape);
    }

    int64_t require_i64_scalar(std::string_view name) const override {
        return source_->require_i64_scalar(alias(name).name);
    }

    void set_backend_tensor(ggml_tensor * tensor, std::string_view name, assets::TensorStorageType storage,
        const std::vector<int64_t> & shape) const override {
        const auto & entry = alias(name);
        if (entry.transform == Transform::None) source_->set_backend_tensor(tensor, entry.name, storage, shape);
        else TensorSource::set_backend_tensor(tensor, name, storage, shape);
    }

private:
    enum class Transform { None, UnshiftNorm, ConvAxis, LogDecay };
    struct Alias { std::string name; Transform transform; };

    void bind(std::string name, std::string source, Transform transform = Transform::None) {
        const auto metadata = source_->require_metadata(source);
        if ((transform != Transform::None && assets::ggml_type_for_tensor_dtype(metadata.dtype) != GGML_TYPE_F32) ||
            (transform == Transform::ConvAxis && metadata.shape.size() != 2)) {
            throw std::invalid_argument("invalid Haru IQ tensor layout: " + source);
        }
        aliases_.emplace(std::move(name), Alias{std::move(source), transform});
    }

    const Alias & alias(std::string_view name) const {
        const auto found = aliases_.find(name);
        if (found == aliases_.end()) throw std::invalid_argument("unknown Haru IQ decoder binding: " + std::string(name));
        return found->second;
    }

    std::shared_ptr<const assets::TensorSource> source_;
    std::map<std::string, Alias, std::less<>> aliases_;
};

class IqExperts {
public:
    IqExperts(std::shared_ptr<const assets::TensorSource> source, const IqMoeConfig & config,
        int64_t hidden, int64_t layers, core::ExecutionContext & execution, moe::EngineConfig placement)
        : source_(std::move(source)),
          weights_(execution.backend(), execution.backend_type(), "haru.iq.experts", 16ull * 1024ull * 1024ull),
          experts_(execution, weights_, *source_, std::move(placement)),
          shared_({hidden, config.shared_width, false, modules::GatedFeedForwardActivation::Silu}) {
        namespace binding = modules::binding;
        using assets::TensorStorageType;
        using moe::ProjectionRole;
        moe::LayerMath math;
        math.routing.experts = config.experts;
        math.routing.selected = config.selected;
        math.routing.scoring = moe::Scoring::SelectedSoftmax;
        math.routing.normalization = moe::Normalization::None;
        math.routing.precision = GGML_PREC_F32;
        math.routing.contiguous_ids = true;
        layers_.reserve(static_cast<size_t>(layers));
        for (int64_t i = 0; i < layers; ++i) {
            const auto prefix = block_name(i);
            const auto bank = [&](const char * suffix, ProjectionRole role, int64_t outputs, int64_t inputs) {
                const auto name = prefix + suffix;
                return moe::ExpertTensorBinding{name, {}, {config.experts, outputs, inputs}, TensorStorageType::Native, role};
            };
            moe::LayerBindings routing;
            routing.router = weights_.load_tensor(*source_, prefix + "ffn_gate_inp.weight", TensorStorageType::F32,
                {config.experts, hidden});
            routing.selection_bias = weights_.load_f32_tensor(*source_, prefix + "exp_probs_b.bias", {config.experts});
            routing.experts = {bank("ffn_gate_exps.weight", ProjectionRole::Gate, config.expert_width, hidden),
                bank("ffn_up_exps.weight", ProjectionRole::Up, config.expert_width, hidden),
                bank("ffn_down_exps.weight", ProjectionRole::Down, hidden, config.expert_width)};
            Layer layer;
            layer.id = experts_.register_layer(std::move(routing), math);
            layer.gate = weights_.load_f32_tensor(*source_, prefix + "ffn_gate_inp_shexp.weight", {hidden});
            layer.shared.gate_proj = binding::linear_from_source(weights_, *source_, prefix + "ffn_gate_shexp",
                TensorStorageType::Native, config.shared_width, hidden, false);
            layer.shared.up_proj = binding::linear_from_source(weights_, *source_, prefix + "ffn_up_shexp",
                TensorStorageType::Native, config.shared_width, hidden, false);
            layer.shared.down_proj = binding::linear_from_source(weights_, *source_, prefix + "ffn_down_shexp",
                TensorStorageType::Native, hidden, config.shared_width, false);
            layers_.push_back(std::move(layer));
        }
        weights_.upload();
        experts_.finalize_weights();
    }

    core::TensorValue build(core::ModuleBuildContext & ctx, size_t index, const core::TensorValue & input,
        moe::MoePreparedGraph * graph) {
        const auto & layer = layers_.at(index);
        const auto hidden = input.shape.dims[2];
        const auto steps = input.shape.dims[1];
        auto * flat = ggml_reshape_2d(ctx.ggml, ggml_cont(ctx.ggml, input.tensor), hidden, steps);
        auto * routed = graph ? experts_.build(*graph, layer.id, flat) : experts_.build_resident(ctx, layer.id, flat);
        auto * weight = ggml_reshape_2d(ctx.ggml, layer.gate.tensor, hidden, 1);
        auto * logits = ggml_mul_mat(ctx.ggml, weight, flat);
        ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
        auto * gate = ggml_sigmoid(ctx.ggml, logits);
        const auto shared = shared_.build(ctx, input, layer.shared);
        auto * shared_flat = ggml_reshape_2d(ctx.ggml, ggml_cont(ctx.ggml, shared.tensor), hidden, steps);
        auto * output = ggml_add(ctx.ggml, routed, ggml_mul(ctx.ggml, shared_flat, gate));
        return core::wrap_tensor(ggml_reshape_3d(ctx.ggml, output, hidden, steps, 1), input.shape);
    }

private:
    struct Layer {
        moe::LayerId id;
        core::TensorValue gate;
        modules::GatedFeedForwardWeights shared;
    };
    std::shared_ptr<const assets::TensorSource> source_;
    core::BackendWeightStore weights_;
    moe::MoeEngine experts_;
    modules::GatedFeedForwardModule shared_;
    std::vector<Layer> layers_;
};

}  // namespace

std::shared_ptr<const assets::TensorSource> iq_attention_source(
    std::shared_ptr<const assets::TensorSource> package, const modules::Qwen35DecoderConfig & config) {
    return std::make_shared<IqAttentionSource>(std::move(package), config);
}

void bind_iq_experts(const PackageAssets & package, const IqMoeConfig & iq,
    modules::Qwen35DecoderConfig & config, core::ExecutionContext & execution, std::vector<size_t> cpu_expert_layers) {
    moe::EngineConfig placement;
    placement.cpu_layers = std::move(cpu_expert_layers);
    const bool use_scheduler = !placement.cpu_layers.empty();
    auto experts = std::make_shared<IqExperts>(package.weights, iq, config.hidden_size, config.layers, execution,
        std::move(placement));
    if (use_scheduler) {
        config.scheduled_feed_forward = [experts](moe::MoePreparedGraph & graph, size_t layer,
            const core::TensorValue & input) {
            return experts->build(graph.build_context(), layer, input, &graph);
        };
    } else {
        config.feed_forward_override = [experts](core::ModuleBuildContext & ctx, size_t layer,
            const core::TensorValue & input) {
            return experts->build(ctx, layer, input, nullptr);
        };
    }
}

std::vector<float> iq_silence_rows(const PackageAssets & package, const BackboneConfig & config) {
    const auto head = package.weights->require_metadata(output_weight);
    const auto width = static_cast<size_t>(config.decoder.hidden_size);
    const auto row_bytes = width * sizeof(uint16_t);
    const auto & path = package.weights->source_path();
    const auto physical = package.weights->file_tensor_name(output_weight);
    if (!physical || assets::ggml_type_for_tensor_dtype(head.dtype) != GGML_TYPE_BF16 ||
        head.shape != std::vector<int64_t>{config.decoder.vocab_size, config.decoder.hidden_size}) {
        throw std::invalid_argument("Haru IQ requires a BF16 output head");
    }
    gguf_context_ptr gguf(gguf_init_from_file(path.string().c_str(), {true, nullptr}));
    const auto index = gguf ? gguf_find_tensor(gguf.get(), physical->c_str()) : -1;
    if (index < 0 || gguf_get_tensor_size(gguf.get(), index) != static_cast<size_t>(config.decoder.vocab_size) * row_bytes) {
        throw std::invalid_argument("invalid Haru IQ output head storage");
    }
    const auto offset = gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), index);
    std::vector<float> rows(2 * width);
    std::vector<uint16_t> bits(width);
    std::ifstream file(path, std::ios::binary);
    for (size_t row = 0; row < 2; ++row) {
        const auto row_offset = offset + static_cast<size_t>(config.silence_token_ids[row]) * row_bytes;
        if (row_offset < offset || row_offset > static_cast<size_t>(std::numeric_limits<std::streamoff>::max()) ||
            !file.seekg(static_cast<std::streamoff>(row_offset)) ||
            !file.read(reinterpret_cast<char *>(bits.data()), static_cast<std::streamsize>(row_bytes))) {
            throw std::runtime_error("could not read a Haru IQ silence row");
        }
        for (size_t col = 0; col < width; ++col) {
            const uint32_t widened = static_cast<uint32_t>(bits[col]) << 16;
            std::memcpy(&rows[row * width + col], &widened, sizeof(widened));
        }
    }
    return rows;
}

}  // namespace engine::community_models::haru
