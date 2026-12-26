#include "engine/community_models/tinyasr/assets.h"

#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace engine::community_models::tinyasr {
namespace {

Config parse_config(const io::json::Value & root) {
    if (root.require("model_type").as_string() != "tinyasr_zipformer2_tdt") {
        throw std::runtime_error("TinyASR package has an unsupported model_type");
    }
    Config config;
    config.languages = io::json::optional_string_array(root, "languages");
    config.vad_on = io::json::optional_f32(root, "vad_on", config.vad_on);
    config.vad_off = io::json::optional_f32(root, "vad_off", config.vad_off);
    if (!(config.vad_off > 0.0F && config.vad_off <= config.vad_on && config.vad_on < 1.0F)) {
        throw std::runtime_error("TinyASR VAD thresholds are inconsistent");
    }
    const auto integer = [&](const char * key) { return io::json::require_i64(root, key); };
    config.vocab_size = integer("vocab_size");
    config.shared_tokens = integer("shared_tokens");
    config.tokens_per_language = integer("tokens_per_language");
    config.blank_id = integer("blank_id");
    config.decoder_dim = integer("decoder_dim");
    config.joiner_dim = integer("joiner_dim");
    config.pos_dim = integer("pos_dim");
    if (integer("context_size") != 2) {
        throw std::runtime_error("TinyASR expects a predictor with two context tokens");
    }
    if (config.languages.empty() || config.shared_tokens <= config.blank_id || config.blank_id < 0 ||
        config.tokens_per_language <= 0 || config.decoder_dim <= 0 || config.joiner_dim <= 0 || config.pos_dim <= 0 ||
        config.vocab_size < config.shared_tokens ||
        (config.vocab_size - config.shared_tokens) % config.tokens_per_language != 0 ||
        (config.vocab_size - config.shared_tokens) / config.tokens_per_language !=
            static_cast<int64_t>(config.languages.size())) {
        throw std::runtime_error("TinyASR vocabulary configuration is inconsistent");
    }
    config.num_encoder_layers = io::json::require_i64_array(root, "num_encoder_layers");
    const size_t stacks = config.num_encoder_layers.size();
    const auto per_stack = [&](const char * key) {
        auto values = io::json::require_i64_array(root, key);
        if (values.size() != stacks || std::any_of(values.begin(), values.end(), [](int64_t v) { return v <= 0; })) {
            throw std::runtime_error(std::string("TinyASR encoder configuration is invalid: ") + key);
        }
        return values;
    };
    if (stacks == 0) {
        throw std::runtime_error("TinyASR encoder has no stacks");
    }
    config.downsampling_factors = per_stack("downsampling_factors");
    config.encoder_dims = per_stack("encoder_dims");
    config.num_heads = per_stack("num_heads");
    config.query_head_dims = per_stack("query_head_dims");
    config.value_head_dims = per_stack("value_head_dims");
    config.pos_head_dims = per_stack("pos_head_dims");
    config.cnn_module_kernels = per_stack("cnn_module_kernels");
    if (config.downsampling_factors.front() != 1) {
        throw std::runtime_error("TinyASR first encoder stack must run at the base frame rate");
    }
    return config;
}

}  // namespace

int64_t Config::encoder_dim() const {
    return *std::max_element(encoder_dims.begin(), encoder_dims.end());
}

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path) {
    auto result = std::make_shared<Assets>();
    result->resources = model_spec::load_resource_bundle_for_family(path, "tinyasr");
    result->config = parse_config(result->resources.parse_json("config"));
    const auto tokens = result->resources.parse_json("tokens");
    for (const auto & token : tokens.as_array()) {
        result->tokens.push_back(token.as_string());
    }
    if (static_cast<int64_t>(result->tokens.size()) != result->config.vocab_size) {
        throw std::runtime_error("TinyASR token table size does not match vocab_size");
    }
    result->weights = result->resources.open_tensor_source("weights");
    result->vad_weights = result->resources.open_tensor_source("vad");
    return result;
}

}  // namespace engine::community_models::tinyasr
