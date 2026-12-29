#include "engine/community_models/pokka_tts/assets.h"

#include "engine/framework/io/config.h"
#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"

#include <stdexcept>
#include <utility>

namespace engine::community_models::pokka_tts {
namespace json = engine::io::json;

namespace {

ArchConfig parse_arch(const json::Value & root) {
    const auto & a = root.require("arch");
    ArchConfig out;
    out.d_model = json::require_i64(a, "d_model");
    out.layers = json::require_i64(a, "num_layers");
    out.heads = json::require_i64(a, "num_heads");
    out.kv_heads = json::require_i64(a, "num_kv_heads");
    out.head_dim = json::require_i64(a, "head_dim");
    out.ff_dim = json::require_i64(a, "dim_feedforward");
    out.vocab_rows = json::require_i64(a, "vocab_rows");
    out.latent_dim = json::require_i64(a, "latent_dim");
    out.flow_dim = json::require_i64(a, "flow_dim");
    out.flow_depth = json::require_i64(a, "flow_depth");
    out.rope_theta = json::optional_f32(a, "rope_theta", out.rope_theta);
    out.norm_eps = json::optional_f32(a, "norm_eps", out.norm_eps);
    out.flow_eps = json::optional_f32(a, "flow_eps", out.flow_eps);
    for (const auto & [value, label] : {std::pair{out.d_model, "arch.d_model"}, {out.layers, "arch.num_layers"},
             {out.heads, "arch.num_heads"}, {out.kv_heads, "arch.num_kv_heads"}, {out.head_dim, "arch.head_dim"},
             {out.ff_dim, "arch.dim_feedforward"}, {out.latent_dim, "arch.latent_dim"},
             {out.flow_dim, "arch.flow_dim"}, {out.flow_depth, "arch.flow_depth"}}) {
        io::require_positive(value, label);
    }
    if (out.heads * out.head_dim != out.d_model || out.heads % out.kv_heads != 0 || out.layers < 2)
        throw std::runtime_error("Pokka arch: heads * head_dim must equal d_model and heads must divide by kv_heads");
    return out;
}

VocosConfig parse_vocos(const json::Value & root) {
    const auto & v = root.require("vocos");
    VocosConfig out;
    out.in_dim = json::require_i64(v, "in_dim");
    out.dim = json::require_i64(v, "dim");
    out.layers = json::require_i64(v, "num_layers");
    out.mult = json::require_i64(v, "mult");
    out.pre_kernel = json::require_i64(v, "pre_kernel_size");
    out.kernel = json::require_i64(v, "kernel_size");
    out.upsample = json::require_i64(v, "upsample_factor");
    out.hop = json::require_i64(v, "hop_length");
    out.n_fft = json::require_i64(v, "n_fft");
    out.sample_rate = json::require_i64(v, "sample_rate");
    out.log_mag_min = json::require_f32(v, "log_mag_min");
    out.log_mag_max = json::require_f32(v, "log_mag_max");
    out.pre_right_pad = json::require_i64(v, "pre_right_pad");
    out.block_right_pads = json::require_i64_array(v, "block_right_pads");
    out.istft_lookahead_hops = json::require_i64(v, "istft_lookahead_hops");
    if (static_cast<int64_t>(out.block_right_pads.size()) != out.layers)
        throw std::runtime_error("Pokka Vocos: block_right_pads must have one entry per block");
    if (out.pre_right_pad < 0 || out.pre_right_pad >= out.pre_kernel)
        throw std::runtime_error("Pokka Vocos: pre_right_pad must be in [0, pre_kernel_size)");
    for (const auto pad : out.block_right_pads) {
        if (pad < 0 || pad >= out.kernel) throw std::runtime_error("Pokka Vocos: block right pad out of range");
    }
    if (out.n_fft % out.hop != 0 || out.n_fft % 2 != 0)
        throw std::runtime_error("Pokka Vocos: n_fft must be even and a multiple of hop_length");
    return out;
}

}  // namespace

std::vector<float> PokkaAssets::voice_latents(const std::string & id) const {
    for (const auto & voice : voices) {
        if (voice.id == id) return voice_weights->require_f32(id, std::vector<int64_t>{voice.frames, arch.latent_dim});
    }
    std::string names;
    for (const auto & voice : voices) names += (names.empty() ? "" : ", ") + voice.id;
    throw std::invalid_argument("pokka_tts has no voice " + id + " (voices: " + names + ")");
}

std::shared_ptr<const PokkaAssets> load_pokka_assets(const std::filesystem::path & model_path) {
    auto out = std::make_shared<PokkaAssets>();
    out->resources = model_spec::load_resource_bundle_for_family(model_path, "pokka_tts");
    const auto root = out->resources.parse_json("config");
    if (json::require_string(root, "model_type") != "pokka")
        throw std::runtime_error("pokka_tts expects config.json model_type pokka");
    out->variant = json::require_string(root, "variant");
    out->arch = parse_arch(root);
    out->vocos = parse_vocos(root);
    if (out->vocos.in_dim != out->arch.latent_dim)
        throw std::runtime_error("Pokka Vocos input width does not match the latent width");

    const auto & d = root.require("defaults");
    out->defaults.temperature = json::require_f32(d, "temperature");
    out->defaults.seed = static_cast<uint32_t>(json::require_i64(d, "seed"));
    out->defaults.eos_threshold = json::require_f32(d, "eos_threshold");
    out->defaults.min_steps_before_eos = json::require_i64(d, "min_steps_before_eos");
    out->defaults.steps_after_eos = json::require_i64(d, "steps_after_eos");
    out->defaults.max_tokens_per_chunk = json::require_i64(d, "max_tokens_per_chunk");
    out->defaults.chunk_pause_seconds = json::require_f32(d, "chunk_pause_seconds");

    const auto & f = root.require("frontend");
    out->lang_en_token = static_cast<int32_t>(json::require_i64(f.require("lang_token_ids"), "en"));
    for (const auto & [name, id] : f.require("variety_token_ids").as_object())
        out->variety_tokens[name] = static_cast<int32_t>(id.as_i64());
    for (const auto & [name, id] : f.require("en_phonetic_token_ids").as_object())
        out->en_phone_tokens[name] = static_cast<int32_t>(id.as_i64());
    if (out->en_phone_tokens.empty()) throw std::runtime_error("Pokka config has no English phoneme tokens");

    const auto voices = out->resources.parse_json("voices");
    for (const auto & voice : voices.require("voices").as_array()) {
        out->voices.push_back({json::require_string(voice, "id"), json::optional_string(voice, "variety", ""),
                               json::require_i64(voice, "voice_frames")});
    }
    out->default_voice = json::require_string(voices, "default");
    if (const auto * by_variety = voices.find("default_by_variety"); by_variety != nullptr) {
        for (const auto & [variety, id] : by_variety->as_object()) out->default_voice_by_variety[variety] = id.as_string();
    }
    (void)out->resources.require_file("tokenizer");
    (void)out->resources.require_file("lexicon_en_us");
    (void)out->resources.require_file("lexicon_en_gb");

    out->backbone_weights = out->resources.open_tensor_source("backbone_weights");
    out->vocos_weights = out->resources.open_tensor_source("vocos_weights");
    out->voice_weights = out->resources.open_tensor_source("voice_weights");
    for (const auto & voice : out->voices) {
        if (!out->voice_weights->has_tensor(voice.id))
            throw std::runtime_error("Pokka package is missing voice tensor " + voice.id);
    }
    return out;
}

}  // namespace engine::community_models::pokka_tts
