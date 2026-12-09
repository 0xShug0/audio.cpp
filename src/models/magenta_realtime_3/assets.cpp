#include "engine/models/magenta_realtime_3/assets.h"

#include "engine/framework/io/config.h"
#include "engine/framework/model_spec/package.h"

namespace engine::models::magenta_realtime_3 {

std::shared_ptr<const MagentaAssets> load_magenta_realtime_3_assets(const std::filesystem::path & path) {
    auto result = std::make_shared<MagentaAssets>();
    result->resources = model_spec::load_resource_bundle_for_family(path, "magenta_realtime_3");
    const auto config = result->resources.parse_json("config");
    auto & c = result->config;
    c.variant = io::json::require_string(config, "variant");
    c.temporal_dropout_rate = static_cast<float>(config.require("temporal_self_attention_dropout_prob").as_number());
    c.temporal_dropout_alpha = static_cast<float>(config.require("temporal_dropout_alpha").as_number());
    c.encoder_layers = io::json::require_i64(config, "encoder_layers");
    c.encoder_dim = io::json::require_i64(config, "encoder_dim");
    c.encoder_heads = io::json::require_i64(config, "encoder_heads");
    c.encoder_ffn_dim = io::json::require_i64(config, "encoder_ffn_dim");
    if (const auto * value = config.find("encoder_window")) c.encoder_window = value->as_i64();
    if (const auto * value = config.find("cross_window")) c.cross_window = value->as_i64();
    c.temporal_layers = io::json::require_i64(config, "temporal_layers");
    c.temporal_dim = io::json::require_i64(config, "temporal_dim");
    c.temporal_heads = io::json::require_i64(config, "temporal_heads");
    c.temporal_ffn_dim = io::json::require_i64(config, "temporal_ffn_dim");
    c.condition_dim = io::json::require_i64(config, "condition_dim");
    if (const auto * value = config.find("temporal_window")) c.temporal_window = value->as_i64();
    else if (const auto * value = config.find("window")) c.temporal_window = value->as_i64();
    if (const auto * value = config.find("window")) {
        if (value->as_i64() != c.temporal_window)
            throw std::runtime_error("Magenta temporal_window and window disagree");
    }
    c.window = c.temporal_window;
    c.depth_layers = io::json::require_i64(config, "depth_layers");
    c.depth_dim = io::json::require_i64(config, "depth_dim");
    c.depth_heads = io::json::require_i64(config, "depth_heads");
    c.depth_ffn_dim = io::json::require_i64(config, "depth_ffn_dim");
    for (auto value : {c.encoder_layers, c.encoder_dim, c.encoder_heads, c.encoder_ffn_dim,
                       c.encoder_window, c.temporal_window, c.cross_window, c.temporal_layers, c.temporal_dim, c.temporal_heads, c.temporal_ffn_dim,
                       c.condition_dim, c.window, c.depth_layers, c.depth_dim, c.depth_heads, c.depth_ffn_dim})
        io::require_positive(value, "Magenta RealTime 3 configuration dimension");
    if (c.variant != "base") throw std::runtime_error("Magenta RealTime 3 variant must be base");
    io::require_divisible(c.encoder_dim, c.encoder_heads, "Magenta encoder heads");
    io::require_divisible(c.temporal_dim, c.temporal_heads, "Magenta temporal heads");
    io::require_divisible(c.depth_dim, c.depth_heads, "Magenta depth heads");
    if (c.encoder_dim != c.temporal_dim || c.condition_dim != c.encoder_dim)
        throw std::runtime_error("Magenta RealTime 3 encoder, temporal and conditioning dimensions must agree");
    if (c.encoder_dim / c.encoder_heads != 128 || c.temporal_dim / c.temporal_heads != 128 ||
        c.depth_dim / c.depth_heads != 128)
        throw std::runtime_error("Magenta RealTime 3 requires 128-channel attention heads");
    if (c.encoder_window != c.window || c.cross_window != c.window)
        throw std::runtime_error("Magenta RealTime 3 requires matching encoder, temporal and cross-attention windows");
    result->weights = result->resources.open_tensor_source("weights");
    engine::assets::require_tensor_shape(*result->weights, "token_embedding.weight", {12294, c.temporal_dim});
    engine::assets::require_tensor_shape(*result->weights, "depth.to_logits.weight", {12294, c.depth_dim});
    engine::assets::require_tensor_shape(*result->weights, "codec.quantizer.weight", {12, 1024, 256});
    return result;
}

}  // namespace engine::models::magenta_realtime_3
