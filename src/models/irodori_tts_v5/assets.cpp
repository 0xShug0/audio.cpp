#include "engine/models/irodori_tts_v5/assets.h"

#include "engine/framework/io/config.h"
#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::models::irodori_tts_v5 {
namespace json = engine::io::json;
namespace {

double optional_nullable_f64(const json::Value & object, const std::string & key, double default_value) {
    const auto * value = object.find(key);
    if (value == nullptr || value->is_null()) {
        return default_value;
    }
    return value->as_number();
}

// The scoped style tokens of a checkpoint that does not list them
// (Python's V5_TEXT_SPECIAL_TOKENS).
std::vector<std::string> default_special_tokens() {
    return {"<whisper>", "</whisper>", "<emphasis>", "</emphasis>", "<soft>",     "</soft>",     "<fast>",
            "</fast>",   "<slow>",     "</slow>",     "<stress>",   "</stress>", "<forceful>", "</forceful>"};
}

// The Hugging Face config of the ModernBERT backbones (text_encoder_config.json).
modules::ModernBertEncoderConfig parse_backbone_config(const assets::ResourceBundle & resources,
                                                       const IrodoriV5Config & config) {
    if (!resources.has_file("pretrained_text_config")) {
        throw std::runtime_error("Irodori-TTS v5 requires text_encoder_config.json");
    }
    const auto root = resources.parse_json("pretrained_text_config");
    const auto model_type = json::optional_string(root, "model_type", "modernbert");
    if (model_type != "modernbert") {
        throw std::runtime_error("Irodori-TTS v5 text encoder must be ModernBERT, got " + model_type);
    }
    modules::ModernBertEncoderConfig backbone;
    backbone.hidden_size = json::require_i64(root, "hidden_size");
    backbone.layers = json::require_i64(root, "num_hidden_layers");
    backbone.attention_heads = json::require_i64(root, "num_attention_heads");
    backbone.intermediate_size = json::require_i64(root, "intermediate_size");
    backbone.vocab_size = config.text_vocab_size_resolved();
    // The model's own norm epsilon, as the Python model builds the backbone.
    backbone.norm_eps = config.norm_eps;
    // Hugging Face's local mask keeps |q - k| <= local_attention / 2.
    const int64_t local_attention = json::optional_i64(root, "local_attention", 0);
    backbone.sliding_window = json::optional_i64(root, "sliding_window", local_attention / 2);
    if (const auto * rope = root.find("rope_parameters"); rope != nullptr && rope->is_object()) {
        for (const auto & [kind, theta] : {std::pair<const char *, float *>{"full_attention", &backbone.full_rope_theta},
                                           {"sliding_attention", &backbone.sliding_rope_theta}}) {
            const auto * entry = rope->find(kind);
            if (entry == nullptr || !entry->is_object()) {
                continue;
            }
            if (json::optional_string(*entry, "rope_type", "default") != "default") {
                throw std::runtime_error(std::string("Irodori-TTS v5 text encoder ") + kind +
                                         " rope must be the default rope");
            }
            *theta = json::optional_f32(*entry, "rope_theta", *theta);
        }
    }
    for (const auto & value : root.require("layer_types").as_array()) {
        const auto type = value.as_string();
        if (type == "full_attention") {
            backbone.layer_attention.push_back(modules::ModernBertAttentionKind::Full);
        } else if (type == "sliding_attention") {
            backbone.layer_attention.push_back(modules::ModernBertAttentionKind::Sliding);
        } else {
            throw std::runtime_error("Irodori-TTS v5 text encoder layer type is unknown: " + type);
        }
    }
    if (static_cast<int64_t>(backbone.layer_attention.size()) != backbone.layers) {
        throw std::runtime_error("Irodori-TTS v5 text encoder layer_types count mismatch");
    }
    // Validates the remaining fields.
    const modules::ModernBertEncoderModule validated(backbone);
    return backbone;
}

IrodoriV5Config parse_config(const assets::ResourceBundle & resources) {
    const auto root = resources.parse_json("model_config");
    if (root.find("prefix_dim") == nullptr) {
        throw std::runtime_error("Irodori-TTS v5 model_config.json has no prefix_dim; earlier checkpoints use "
                                 "--family irodori_tts");
    }
    IrodoriV5Config config;
    const auto parameterization = json::optional_string(root, "flow_parameterization", "rf_velocity");
    if (parameterization != "rf_velocity" && parameterization != "meanflow") {
        throw std::runtime_error("Irodori-TTS v5 flow_parameterization must be rf_velocity or meanflow");
    }
    config.meanflow = parameterization == "meanflow";
    config.prefix_dim = json::optional_i64(root, "prefix_dim", config.prefix_dim);
    config.prefix_layers = json::optional_i64(root, "prefix_layers", config.prefix_layers);
    config.prefix_heads = json::optional_i64(root, "prefix_heads", config.prefix_heads);
    config.prefix_mlp_ratio = optional_nullable_f64(root, "prefix_mlp_ratio", config.prefix_mlp_ratio);
    config.prefix_patch_size = json::optional_i64(root, "prefix_patch_size", config.prefix_patch_size);
    config.latent_dim = json::optional_i64(root, "latent_dim", config.latent_dim);
    config.model_dim = json::optional_i64(root, "model_dim", config.model_dim);
    config.num_layers = json::optional_i64(root, "num_layers", config.num_layers);
    config.num_heads = json::optional_i64(root, "num_heads", config.num_heads);
    config.mlp_ratio = optional_nullable_f64(root, "mlp_ratio", config.mlp_ratio);
    config.speaker_mlp_ratio = optional_nullable_f64(root, "speaker_mlp_ratio", config.speaker_mlp_ratio);
    config.text_vocab_size = json::optional_i64(root, "text_vocab_size", config.text_vocab_size);
    config.text_special_tokens = default_special_tokens();
    if (const auto * tokens = root.find("text_special_tokens"); tokens != nullptr && !tokens->is_null()) {
        config.text_special_tokens.clear();
        for (const auto & token : tokens->as_array()) {
            config.text_special_tokens.push_back(token.as_string());
        }
    }
    config.text_add_bos = json::optional_bool(root, "text_add_bos", config.text_add_bos);
    config.pretrained_projector_hidden_ratio =
        json::optional_f32(root, "pretrained_projector_hidden_ratio",
                           static_cast<float>(config.pretrained_projector_hidden_ratio));
    config.text_dim = json::optional_i64(root, "text_dim", config.text_dim);
    config.caption_dim = json::optional_i64(root, "caption_dim", config.caption_dim);
    config.speaker_dim = json::optional_i64(root, "speaker_dim", config.speaker_dim);
    config.speaker_layers = json::optional_i64(root, "speaker_layers", config.speaker_layers);
    config.speaker_heads = json::optional_i64(root, "speaker_heads", config.speaker_heads);
    config.speaker_patch_size = json::optional_i64(root, "speaker_patch_size", config.speaker_patch_size);
    config.timestep_embed_dim = json::optional_i64(root, "timestep_embed_dim", config.timestep_embed_dim);
    config.adaln_rank = json::optional_i64(root, "adaln_rank", config.adaln_rank);
    config.norm_eps = json::optional_f32(root, "norm_eps", config.norm_eps);
    config.use_duration_predictor = json::optional_bool(root, "use_duration_predictor", false);
    config.duration_hidden_dim = json::optional_i64(root, "duration_hidden_dim", config.duration_hidden_dim);
    config.duration_layers = json::optional_i64(root, "duration_layers", config.duration_layers);
    config.max_text_len = json::optional_i64(root, "max_text_len", config.max_text_len);
    config.max_voice_len = json::optional_i64(root, "max_voice_len", config.max_voice_len);
    config.max_style_len = json::optional_i64(root, "max_style_len", config.max_style_len);
    const float ref_max_seconds = json::optional_f32(root, "ref_max_seconds", 0.0F);
    if (std::isfinite(ref_max_seconds) && ref_max_seconds > 0.0F) {
        config.ref_max_seconds = ref_max_seconds;
    }
    if (const auto * sampling = root.find("sampling"); sampling != nullptr && sampling->is_object()) {
        config.max_clip_frames = json::optional_i64(*sampling, "max_clip_frames", config.max_clip_frames);
        config.max_prefix_frames = json::optional_i64(*sampling, "max_prefix_frames", config.max_prefix_frames);
        config.min_frames = json::optional_i64(*sampling, "min_frames", config.min_frames);
    }
    // Python rejects voice captions on a MeanFlow checkpoint unless its training
    // config shows voice_condition_dropout < 1, which exported configs never carry.
    if (config.meanflow) {
        const auto * dropout = root.find("voice_condition_dropout");
        config.supports_voice_caption = dropout != nullptr && dropout->is_number() && dropout->as_number() < 1.0;
    }

    for (const auto & [value, name] : {
             std::pair{config.prefix_dim, "prefix_dim"}, {config.prefix_layers, "prefix_layers"},
             {config.prefix_heads, "prefix_heads"}, {config.prefix_patch_size, "prefix_patch_size"},
             {config.latent_dim, "latent_dim"}, {config.model_dim, "model_dim"},
             {config.num_layers, "num_layers"}, {config.num_heads, "num_heads"},
             {config.text_vocab_size, "text_vocab_size"}, {config.text_dim, "text_dim"},
             {config.caption_dim, "caption_dim"}, {config.speaker_dim, "speaker_dim"},
             {config.speaker_layers, "speaker_layers"}, {config.speaker_heads, "speaker_heads"},
             {config.speaker_patch_size, "speaker_patch_size"}, {config.timestep_embed_dim, "timestep_embed_dim"},
             {config.adaln_rank, "adaln_rank"}, {config.max_text_len, "max_text_len"},
             {config.max_voice_len, "max_voice_len"}, {config.max_style_len, "max_style_len"},
             {config.max_clip_frames, "max_clip_frames"}, {config.max_prefix_frames, "max_prefix_frames"},
             {config.min_frames, "min_frames"}}) {
        engine::io::require_positive(value, name);
    }
    engine::io::require_positive(static_cast<float>(config.mlp_ratio), "mlp_ratio");
    engine::io::require_positive(static_cast<float>(config.speaker_mlp_ratio), "speaker_mlp_ratio");
    engine::io::require_positive(static_cast<float>(config.prefix_mlp_ratio), "prefix_mlp_ratio");
    engine::io::require_positive(static_cast<float>(config.pretrained_projector_hidden_ratio),
                                 "pretrained_projector_hidden_ratio");
    engine::io::require_positive(config.norm_eps, "norm_eps");
    engine::io::require_divisible(config.model_dim, config.num_heads, "model_dim / num_heads");
    engine::io::require_divisible(config.speaker_dim, config.speaker_heads, "speaker_dim / speaker_heads");
    engine::io::require_divisible(config.prefix_dim, config.prefix_heads, "prefix_dim / prefix_heads");
    if ((config.model_dim / config.num_heads) % 2 != 0 || config.num_heads % 2 != 0) {
        throw std::runtime_error("Irodori-TTS v5 needs an even head dimension and an even head count");
    }
    if (config.min_frames > config.max_clip_frames || config.max_prefix_frames < config.min_frames) {
        throw std::runtime_error(
            "Irodori-TTS v5 sampling config needs min_frames <= max_clip_frames and min_frames <= max_prefix_frames");
    }
    if (config.text_special_tokens.empty()) {
        throw std::runtime_error("Irodori-TTS v5 text_special_tokens must not be empty");
    }
    if (config.use_duration_predictor) {
        engine::io::require_positive(config.duration_hidden_dim, "duration_hidden_dim");
        engine::io::require_positive(config.duration_layers, "duration_layers");
    }
    config.backbone = parse_backbone_config(resources, config);
    return config;
}

int64_t projector_hidden(const IrodoriV5Config & config, int64_t output_dim) {
    return std::max<int64_t>(
        1, static_cast<int64_t>(std::round(static_cast<double>(output_dim) * config.pretrained_projector_hidden_ratio)));
}

void validate_model_weights(const IrodoriV5Config & config, const assets::TensorSource & source) {
    const int64_t vocab = config.text_vocab_size_resolved();
    const int64_t bert = config.backbone.hidden_size;
    if (config.meanflow) {
        assets::require_tensor_shape(source, "delta_cond_module.0.weight", {config.model_dim, config.timestep_embed_dim});
        assets::require_tensor_shape(source, "delta_cond_module.4.weight", {3 * config.model_dim, config.model_dim});
    } else if (source.has_tensor("delta_cond_module.0.weight")) {
        throw std::runtime_error("Irodori-TTS interval weights require flow_parameterization=meanflow in model_config.json");
    }
    for (const char * backbone : {"pretrained_text_backbone", "pretrained_caption_backbone"}) {
        const std::string prefix = std::string(backbone) + ".backbone.";
        assets::require_tensor_shape(source, prefix + "embeddings.tok_embeddings.weight", {vocab, bert});
        assets::require_tensor_shape(source, prefix + "final_norm.weight", {bert});
        assets::require_tensor_shape(source, prefix + "layers.0.attn.Wqkv.weight", {3 * bert, bert});
        assets::require_tensor_shape(source, prefix + "layers.0.mlp.Wi.weight",
                                     {2 * config.backbone.intermediate_size, bert});
    }
    for (const auto & [name, dim] : {std::pair<std::string, int64_t>{"text", config.text_dim},
                                     {"caption", config.caption_dim}, {"style", config.caption_dim}}) {
        assets::require_tensor_shape(source, name + "_encoder.projector.weight", {dim, bert});
        assets::require_tensor_shape(source, name + "_encoder.residual_up.weight", {projector_hidden(config, dim), bert});
        assets::require_tensor_shape(source, name + "_norm.weight", {dim});
    }
    assets::require_tensor_shape(source, "speaker_encoder.in_proj.weight",
                                 {config.speaker_dim, config.latent_dim * config.speaker_patch_size});
    assets::require_tensor_shape(source, "speaker_norm.weight", {config.speaker_dim});
    assets::require_tensor_shape(source, "prefix_encoder.in_proj.weight",
                                 {config.prefix_dim, config.latent_dim * config.prefix_patch_size});
    assets::require_tensor_shape(source, "prefix_norm.weight", {config.prefix_dim});
    assets::require_tensor_shape(source, "in_proj.weight", {config.model_dim, config.latent_dim});
    assets::require_tensor_shape(source, "out_proj.weight", {config.latent_dim, config.model_dim});
    assets::require_tensor_shape(source, "out_norm.weight", {config.model_dim});
    assets::require_tensor_shape(source, "cond_module.4.weight", {3 * config.model_dim, config.model_dim});
    assets::require_tensor_shape(source, "blocks.0.attention.wq.weight", {config.model_dim, config.model_dim});
    for (const auto & [name, dim] : {std::pair<std::string, int64_t>{"text", config.text_dim},
                                     {"speaker", config.speaker_dim}, {"voice", config.caption_dim},
                                     {"style", config.caption_dim}, {"latent", config.prefix_dim}}) {
        assets::require_tensor_shape(source, "blocks.0.attention.wk_" + name + ".weight", {config.model_dim, dim});
        assets::require_tensor_shape(source, "blocks.0.attention.wv_" + name + ".weight", {config.model_dim, dim});
    }
    if (config.use_duration_predictor) {
        const int64_t hidden = config.duration_hidden_dim;
        assets::require_tensor_shape(source, "duration_predictor.token_input_proj.weight", {hidden, config.text_dim});
        assets::require_tensor_shape(source, "duration_predictor.null_speaker", {config.speaker_dim});
        assets::require_tensor_shape(source, "duration_predictor.token_blocks.0.voice_modulation.weight",
                                     {3 * hidden, config.caption_dim});
        assets::require_tensor_shape(source, "duration_predictor.token_blocks.0.style_modulation.weight",
                                     {3 * hidden, config.caption_dim});
        assets::require_tensor_shape(source, "duration_predictor.token_out_proj.weight", {1, hidden});
        assets::require_tensor_shape(source, "duration_predictor.scope_rate_out_proj.weight", {1, hidden});
        assets::require_tensor_shape(source, "duration_predictor.unit_out_proj.weight", {1, hidden});
        assets::require_tensor_shape(source, "duration_predictor.bracket_codes", {vocab});
        const auto codes_dtype = source.require_metadata("duration_predictor.bracket_codes").dtype;
        if (codes_dtype != "I8" && codes_dtype != "i8") {
            throw std::runtime_error("Irodori-TTS duration_predictor.bracket_codes must be int8");
        }
    }
}

void validate_codec_weights(const codecs::SemanticDacVaeConfig & config, const assets::TensorSource & source) {
    assets::require_tensor_shape(source, "quantizer.out_proj.weight_v", {config.latent_dim, config.codebook_dim, 1});
    assets::require_tensor_shape(source, "quantizer.out_proj.weight_g", {config.latent_dim, 1, 1});
    assets::require_tensor_shape(source, "quantizer.out_proj.bias", {config.latent_dim});
    assets::require_tensor_shape(source, "decoder.model.0.weight_v", {config.decoder_dim, config.latent_dim, 7});
    assets::require_tensor_shape(source, "decoder.model.0.weight_g", {config.decoder_dim, 1, 1});
    assets::require_tensor_shape(source, "decoder.model.0.bias", {config.decoder_dim});
}

}  // namespace

int64_t IrodoriV5Config::text_vocab_size_resolved() const noexcept {
    return text_vocab_size + static_cast<int64_t>(text_special_tokens.size());
}

int64_t IrodoriV5Config::default_inference_steps() const noexcept {
    return meanflow ? 4 : 40;
}

std::shared_ptr<const IrodoriV5Assets> load_irodori_tts_v5_assets(const std::filesystem::path & model_path) {
    auto assets = std::make_shared<IrodoriV5Assets>();
    assets->model_dir = std::filesystem::is_directory(model_path) ? model_path : model_path.parent_path();
    assets->resources =
        engine::model_spec::load_resource_bundle(model_path, engine::model_spec::default_spec_path("irodori_tts_v5"));
    assets->config = parse_config(assets->resources);
    if (assets->config.latent_dim != assets->codec.codebook_dim) {
        throw std::runtime_error("Irodori-TTS v5 latent_dim does not match the codec latent width");
    }
    assets->model_weights = assets->resources.open_tensor_source("model_weights");
    assets->codec_weights = assets->resources.open_tensor_source("codec_weights");
    validate_model_weights(assets->config, *assets->model_weights);
    validate_codec_weights(assets->codec, *assets->codec_weights);
    return assets;
}

}  // namespace engine::models::irodori_tts_v5
