#include "engine/models/longcat_audiodit2/assets.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/io/json.h"
#include <stdexcept>
#include <numeric>
#include <functional>
#include <cmath>
namespace engine::models::longcat_audiodit2 {
std::shared_ptr<const Assets> load_assets(const std::filesystem::path &path) {
    auto a = std::make_shared<Assets>();
    a->resources = model_spec::load_resource_bundle_for_family(path, "longcat_audiodit2");
    a->weights = a->resources.open_tensor_source("weights");
    a->config = a->resources.parse_json("config");
    if (a->config.require("architecture").as_string() != "nar" || a->config.require("family").as_string() != "dmd" ||
        !a->config.require("merged").as_bool())
        throw std::runtime_error("LongCat-AudioDiT2 requires a merged NAR DMDR checkpoint");
    const auto &h = a->config.require("hparams");
    a->hidden = h.require("dit_dim").as_i64();
    a->layers = h.require("dit_depth").as_i64();
    a->heads = h.require("dit_heads").as_i64();
    a->intermediate = static_cast<int64_t>(a->hidden * h.require("dit_ff_mult").as_number());
    a->latent = h.require("num_mels").as_i64();
    a->text_width = h.require("dit_text_dim").as_i64();
    a->hop = h.require("latent_hop").as_i64() * h.require("hop_size").as_i64();
    a->sample_rate = static_cast<int>(h.require("sampling_rate").as_i64());
    a->max_duration = h.require("max_wav_duration").as_number();
    a->steps = h.require("dmdr").require("dmd_distill_steps").as_i64();
    const auto &v = a->config.require("synthesis").require("vae");
    a->vae_options.graph_arena_bytes = 32ull << 20;
    a->vae_options.weight_context_bytes = 8ull << 20;
    a->vae_options.graph_nodes = 32768;
    a->vae_options.release_inactive_buffers = true;
    a->vae_options.preload_weights = true;
    a->vae.audio_channels = 1;
    a->vae.sample_rate = a->sample_rate;
    a->vae.encoder_prefix = "vae.encoder";
    a->vae.decoder_prefix = "vae.decoder";
    a->vae.resampling_shortcuts = true;
    a->vae.encoder_latent_dim = v.require("encoder_latent_dim").as_i64();
    a->vae.channels = v.require("channels").as_i64();
    a->vae.decoder_latent_dim = v.require("latent_dim").as_i64();
    a->vae.decoder_input_scale = static_cast<float>(v.require("scale").as_number());
    a->vae.c_mults.clear();
    a->vae.strides.clear();
    for (const auto &n : v.require("c_mults").as_array())
        a->vae.c_mults.push_back(n.as_i64());
    for (const auto &n : v.require("strides").as_array())
        a->vae.strides.push_back(n.as_i64());
    if (!std::isfinite(a->vae.decoder_input_scale) || a->vae.decoder_input_scale <= 0 ||
        a->vae.encoder_latent_dim != 2 * a->vae.decoder_latent_dim || a->vae.decoder_latent_dim != a->latent ||
        std::accumulate(a->vae.strides.begin(), a->vae.strides.end(), int64_t{1}, std::multiplies<int64_t>()) != a->hop ||
        v.require("in_channels").as_i64() != 1 || !v.require("use_snake").as_bool() ||
        v.require("final_tanh").as_bool() || v.require("downsample_shortcut").as_string() != "averaging" ||
        v.require("upsample_shortcut").as_string() != "duplicating" ||
        v.require("in_shortcut").as_string() != "duplicating" ||
        v.require("out_shortcut").as_string() != "averaging")
        throw std::runtime_error("Unsupported LongCat WavVAE topology");
    const auto &t = a->config.require("synthesis").require("text_encoder");
    auto &c = a->text;
    c.hidden_size = t.require("d_model").as_i64();
    c.layers = t.require("num_layers").as_i64();
    c.attention_heads = t.require("num_heads").as_i64();
    c.head_dim = t.require("d_kv").as_i64();
    c.intermediate_size = t.require("d_ff").as_i64();
    c.vocab_size = t.require("vocab_size").as_i64();
    c.rms_norm_eps = static_cast<float>(t.require("layer_norm_epsilon").as_number());
    c.relative_attention_num_buckets = t.require("relative_attention_num_buckets").as_i64();
    c.relative_attention_max_distance = t.require("relative_attention_max_distance").as_i64();
    c.shared_relative_position_bias = false;
    c.feed_forward_kind = modules::T5BaseFeedForwardKind::GatedGeluTanh;
    if (t.require("model_type").as_string() != "umt5" || t.require("feed_forward_proj").as_string() != "gated-gelu")
        throw std::runtime_error("LongCat-AudioDiT2 expects the packaged UMT5 gated-GELU encoder");
    for (auto n : {a->hidden, a->layers, a->heads, a->intermediate, a->latent, a->text_width, a->hop, a->steps,
                   c.hidden_size, c.layers})
        if (n <= 0)
            throw std::runtime_error("LongCat-AudioDiT2 dimensions and sampling steps must be positive");
    if (a->hidden % a->heads || a->sample_rate != 24000 || a->max_duration <= 0)
        throw std::runtime_error("LongCat-AudioDiT2 invalid attention or waveform configuration");
    return a;
}
} // namespace engine::models::longcat_audiodit2
