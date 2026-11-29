#include "engine/community_models/parakeet_tdt/frame_cleaner.h"

#include "engine/community_models/parakeet_tdt/assets.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/streaming_conv_modules.h"
#include "engine/framework/modules/structural_modules.h"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::parakeet_tdt {
namespace {

namespace core = engine::core;
namespace json = engine::io::json;
namespace modules = engine::modules;
using core::TensorShape;
using core::TensorValue;

const std::string kPrefix = "encoder.frame_cleaner.";

struct FrameCleanerWeights {
    modules::LinearWeights down;  // LayerNorm affine folded in
    modules::DepthwiseConv1dWeights mix;
    modules::LinearWeights up;
};

class FrameCleaner final : public EncoderInputBlock {
public:
    FrameCleaner(int64_t hidden, FrameCleanerConfig config, FrameCleanerWeights weights)
        : hidden_(hidden), config_(config), weights_(std::move(weights)) {}

    TensorValue build(core::ModuleBuildContext & ctx, const TensorValue & x, const TensorValue & keep_mask) const override {
        const int64_t frames = x.shape.dims[1];
        const int pad = static_cast<int>(config_.kernel / 2);
        auto y = modules::LayerNormModule({hidden_, 1.0e-5f, false, false}).build(ctx, x, {});
        y = modules::LinearModule({hidden_, config_.dim, true}).build(ctx, y, weights_.down);
        // Zero the padded tail of a reused graph so it reads as the
        // convolution's zero padding, as NeMo sees an unpadded utterance.
        y = modules::MaskingModule().build(ctx, y, keep_mask);
        y = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, y);
        y = core::wrap_tensor(ggml_pad_ext(ctx.ggml, y.tensor, pad, pad, 0, 0, 0, 0, 0, 0),
            TensorShape::from_dims({1, config_.dim, frames + 2 * pad}), GGML_TYPE_F32);
        y = modules::DepthwiseConv1dModule({config_.dim, config_.kernel, 1, 0, 1, true}).build(ctx, y, weights_.mix);
        y = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(ctx, y);
        y = modules::GeluModule().build(ctx, y);
        y = modules::LinearModule({config_.dim, hidden_, true}).build(ctx, y, weights_.up);
        return core::wrap_tensor(ggml_add(ctx.ggml, x.tensor, y.tensor), x.shape, GGML_TYPE_F32);
    }

private:
    int64_t hidden_;
    FrameCleanerConfig config_;
    FrameCleanerWeights weights_;
};

// down(gamma * n + beta) = (W diag(gamma)) n + (b + W beta).
modules::LinearWeights fold_layer_norm(core::BackendWeightStore & store, const assets::TensorSource & source,
                                       assets::TensorStorageType storage_type, int64_t hidden, int64_t dim) {
    const auto gamma = source.require_f32(kPrefix + "ln.weight", {hidden});
    const auto beta = source.require_f32(kPrefix + "ln.bias", {hidden});
    auto weight = source.require_f32(kPrefix + "down.weight", {dim, hidden});
    auto bias = source.require_f32(kPrefix + "down.bias", {dim});
    for (int64_t row = 0; row < dim; ++row) {
        float * w = weight.data() + row * hidden;
        double b = bias[static_cast<size_t>(row)];
        for (int64_t col = 0; col < hidden; ++col) {
            b += static_cast<double>(w[col]) * beta[static_cast<size_t>(col)];
            w[col] *= gamma[static_cast<size_t>(col)];
        }
        bias[static_cast<size_t>(row)] = static_cast<float>(b);
    }
    return {store.make_from_f32(TensorShape::from_dims({dim, hidden}), storage_type, std::move(weight)),
            store.make_f32(TensorShape::from_dims({dim}), std::move(bias))};
}

}  // namespace

FrameCleanerConfig parse_frame_cleaner_config(const json::Value & config) {
    const auto & encoder = config.require("encoder_config");
    FrameCleanerConfig out{json::require_i64(encoder, "frame_cleaner_dim"), json::require_i64(encoder, "frame_cleaner_kernel")};
    if (out.dim <= 0 || out.kernel <= 0 || out.kernel % 2 == 0)
        throw std::runtime_error("Fluid Speech frame cleaner needs a positive width and an odd kernel");
    return out;
}

std::shared_ptr<const EncoderInputBlock> load_frame_cleaner(
    core::BackendWeightStore & store, const ParakeetTDTAssets & assets, assets::TensorStorageType storage_type) {
    const auto config = parse_frame_cleaner_config(assets.resources.parse_json("config"));
    const auto & source = *assets.source;
    const int64_t h = assets.config.encoder.hidden_size;
    const int64_t d = config.dim;
    FrameCleanerWeights w;
    w.down = fold_layer_norm(store, source, storage_type, h, d);
    w.mix = {store.load_f32_tensor(source, kPrefix + "mix.weight", {d, 1, config.kernel}),
             store.load_f32_tensor(source, kPrefix + "mix.bias", {d})};
    w.up = {store.load_tensor(source, kPrefix + "up.weight", storage_type, {h, d}),
            store.load_f32_tensor(source, kPrefix + "up.bias", {h})};
    return std::make_shared<FrameCleaner>(h, config, std::move(w));
}

}  // namespace engine::community_models::parakeet_tdt
