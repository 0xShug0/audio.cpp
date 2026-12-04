#include "engine/models/yingmusic_singer_plus/mandarin_encoder.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"
#include <array>
#include <numeric>
#include <stdexcept>

namespace engine::models::yingmusic_singer_plus {
class MandarinEncoder::Impl {
    struct Layer {
        std::array<modules::LinearWeights, 4> attention;
        std::array<modules::NormWeights, 2> norms;
        modules::FeedForwardWeights feed_forward;
    };
public:
    Impl(core::ExecutionContext & execution, const assets::TensorSource & source)
        : execution_(execution), store_(execution.backend(), execution.backend_type(), "yingmusic_singer_plus.mandarin.weights", 2 * 1024 * 1024) {
        const std::string root = "g2p.bert.";
        word_ = store_.load_f32_tensor(source, root + "embeddings.word_embeddings.weight", {21128, 384});
        position_ = store_.load_f32_tensor(source, root + "embeddings.position_embeddings.weight", {512, 384});
        type_ = store_.load_f32_tensor(source, root + "embeddings.token_type_embeddings.weight", {2, 384});
        embedding_norm_ = modules::binding::norm_from_source(store_, source, root + "embeddings.LayerNorm", 384);
        for (size_t i = 0; i < layers_.size(); ++i) {
            auto & layer = layers_[i];
            const auto prefix = root + "encoder.layer." + std::to_string(i);
            size_t j = 0;
            for (const auto * name : {"attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"})
                layer.attention[j++] = modules::binding::linear_from_source(store_, source, prefix + "." + name,
                    assets::TensorStorageType::F32, 384, 384, true);
            layer.norms[0] = modules::binding::norm_from_source(store_, source, prefix + ".attention.output.LayerNorm", 384);
            layer.norms[1] = modules::binding::norm_from_source(store_, source, prefix + ".output.LayerNorm", 384);
            const auto up = modules::binding::linear_from_source(store_, source, prefix + ".intermediate.dense", assets::TensorStorageType::F32, 1536, 384, true);
            const auto down = modules::binding::linear_from_source(store_, source, prefix + ".output.dense", assets::TensorStorageType::F32, 384, 1536, true);
            layer.feed_forward = {up.weight, up.bias, down.weight, down.bias};
        }
        classifier_ = modules::binding::linear_from_source(store_, source, "g2p.classifier", assets::TensorStorageType::F32, 391, 384, true);
        store_.upload();
    }
    std::vector<float> encode(const std::vector<int32_t> & tokens) {
        if (tokens.size() < 2 || tokens.size() > 512)
            throw std::invalid_argument("YingMusic Mandarin encoder requires CLS and 1 to 511 characters");
        for (auto token : tokens) if (token < 0 || token >= 21128)
            throw std::invalid_argument("YingMusic Mandarin token is outside the BERT vocabulary");
        const int64_t frames = static_cast<int64_t>(tokens.size());
        if (!graph_ || frames_ != frames) {
            frames_ = frames;
            graph_ = std::make_unique<core::PreparedGraph>(execution_, core::PreparedGraphConfig{
                "yingmusic_singer_plus.mandarin", 8 * 1024 * 1024, 8192});
            auto & ctx = graph_->build_context();
            const auto input = [&]() {
                auto x = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({frames}));
                ggml_set_input(x.tensor); return x;
            };
            tokens_ = input(); positions_ = input(); types_ = input();
            // These indices are written only when preparing a shape. Keep their
            // storage live through the graph so later calls see the same values.
            ggml_set_output(positions_.tensor);
            ggml_set_output(types_.tensor);
            auto x = modules::EmbeddingModule({21128, 384}).build(ctx, tokens_, word_);
            x = modules::AddModule().build(ctx, x, modules::EmbeddingModule({2, 384}).build(ctx, types_, type_));
            x = modules::AddModule().build(ctx, x, modules::EmbeddingModule({512, 384}).build(ctx, positions_, position_));
            x = core::reshape_tensor(ctx, x, core::TensorShape::from_dims({1, frames, 384}));
            const modules::LayerNormModule norm({384, 1e-12f, true, true});
            x = norm.build(ctx, x, embedding_norm_);
            modules::FeedForwardConfig ff;
            ff.hidden_size = 384; ff.intermediate_size = 1536;
            ff.activation = modules::FeedForwardActivation::Gelu;
            ff.gelu_approximation = modules::GeluApproximation::ExactErf;
            // Head width 32 is outside the CUDA Flash kernel's supported widths.
            // The classifier's short sequences use the portable explicit path.
            const auto lowering = modules::ScaledDotProductAttentionLowering::Explicit;
            for (const auto & layer : layers_) {
                std::array<core::TensorValue, 3> qkv;
                for (size_t i = 0; i < qkv.size(); ++i) {
                    auto value = modules::LinearModule({384, 384, true}).build(ctx, x, layer.attention[i]);
                    value = core::reshape_tensor(ctx, value, core::TensorShape::from_dims({1, frames, 12, 32}));
                    qkv[i] = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, value);
                }
                auto attention = modules::ScaledDotProductAttentionModule({32, lowering, GGML_PREC_F32}).build(ctx, qkv[0], qkv[1], qkv[2]);
                attention = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, attention), x.shape);
                attention = modules::LinearModule({384, 384, true}).build(ctx, attention, layer.attention[3]);
                x = norm.build(ctx, modules::AddModule().build(ctx, x, attention), layer.norms[0]);
                const auto hidden = modules::FeedForwardModule(ff).build(ctx, x, layer.feed_forward);
                x = norm.build(ctx, modules::AddModule().build(ctx, x, hidden), layer.norms[1]);
            }
            x = modules::SliceModule({1, 1, frames - 1}).build(ctx, x);
            output_ = modules::LinearModule({384, 391, true}).build(ctx, x, classifier_);
            ggml_set_output(output_.tensor);
            ggml_build_forward_expand(graph_->graph(), output_.tensor);
            graph_->allocate();
            std::vector<int32_t> positions(tokens.size());
            std::iota(positions.begin(), positions.end(), 0);
            core::write_tensor_i32(positions_, positions);
            core::write_tensor_i32(types_, std::vector<int32_t>(tokens.size(), 0));
        }
        core::write_tensor_i32(tokens_, tokens);
        graph_->compute();
        return core::read_tensor_f32(output_.tensor);
    }
private:
    core::ExecutionContext & execution_;
    core::BackendWeightStore store_;
    core::TensorValue word_, position_, type_, tokens_, positions_, types_, output_;
    modules::NormWeights embedding_norm_;
    std::array<Layer, 6> layers_;
    modules::LinearWeights classifier_;
    std::unique_ptr<core::PreparedGraph> graph_;
    int64_t frames_ = 0;
};
MandarinEncoder::MandarinEncoder(core::ExecutionContext & e, const assets::TensorSource & s)
    : impl_(std::make_unique<Impl>(e, s)) {}
MandarinEncoder::~MandarinEncoder() = default;
std::vector<float> MandarinEncoder::encode(const std::vector<int32_t> & tokens) { return impl_->encode(tokens); }
}
