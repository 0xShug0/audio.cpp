#include "model.h"

#include "engine/framework/audio/dsp.h"
#include "engine/framework/model_spec/package.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::community_models::fish_realtime {
namespace {

constexpr size_t mib = 1024 * 1024;

}  // namespace

std::shared_ptr<const Package> load_package(const std::filesystem::path & path, const std::string & family) {
    auto package = std::make_shared<Package>();
    package->resources = model_spec::load_resource_bundle_for_family(path, family);
    const auto config = package->resources.parse_json("config");
    const auto & encoder = config.require("audio_encoder_config");
    const auto & text = config.require("text_config");
    const bool atd = family == "fish_atd";
    const auto & window = encoder.require("attention_window_size").as_array();
    if (config.require("model_type").as_string() != (atd ? "fish_atd" : "fish_omni") ||
        encoder.require("pe_mode").as_string() != "rope" || encoder.require("rope_base").as_i64() != 10000 ||
        encoder.require("num_mel_bins").as_i64() != 128 || encoder.require("n_window").as_i64() != 50 ||
        window.size() != 2 || window[0].as_i64() != 255 || window[1].as_i64() != 0 ||
        !text.require("layernorm_zero_centered_gamma").as_bool() || !text.require("attn_output_gate").as_bool() ||
        text.require("tie_word_embeddings").as_bool() != atd) {
        throw std::invalid_argument("unsupported Fish Realtime1-Mini architecture");
    }
    auto & audio = package->audio;
    audio.d_model = encoder.require("d_model").as_i64();
    audio.encoder_layers = encoder.require("encoder_layers").as_i64();
    audio.encoder_attention_heads = encoder.require("encoder_attention_heads").as_i64();
    audio.encoder_ffn_dim = encoder.require("encoder_ffn_dim").as_i64();
    audio.downsample_hidden_size = encoder.require("downsample_hidden_size").as_i64();
    audio.output_dim = encoder.require("output_dim").as_i64();
    audio.max_source_positions = encoder.require("max_source_positions").as_i64();
    audio.n_window = 50;
    audio.n_window_infer = encoder.require("n_window_infer").as_i64();
    audio.causal_rope_window = 256;

    auto & decoder = package->text;
    decoder.vocab_size = text.require("vocab_size").as_i64();
    decoder.hidden_size = text.require("hidden_size").as_i64();
    decoder.intermediate_size = text.require("intermediate_size").as_i64();
    decoder.layers = text.require("num_hidden_layers").as_i64();
    decoder.kv_heads = text.require("num_key_value_heads").as_i64();
    decoder.weight_prefix = "model.language_model";
    decoder.lm_head_prefix = "lm_head";
    decoder.tie_word_embeddings = atd;
    decoder.linear_qk_norm = modules::GatedDeltaNetQkNorm::SumSquares;
    decoder.lazy_decode_cache = true;
    decoder.decode_cache_steps = atd ? 16000 : 16384;
    if (audio.output_dim != decoder.hidden_size || audio.d_model != 1280 || audio.encoder_layers != 32 ||
        audio.encoder_attention_heads != 20 || audio.encoder_ffn_dim != 5120 || audio.downsample_hidden_size != 480 ||
        decoder.layers != (atd ? 32 : 40) || decoder.hidden_size != (atd ? 2560 : 2048) ||
        decoder.vocab_size != 252288 || decoder.kv_heads != (atd ? 4 : 2) ||
        decoder.intermediate_size != (atd ? 9216 : 512)) {
        throw std::invalid_argument("unexpected Fish Realtime1-Mini dimensions");
    }
    return package;
}

modules::Qwen3AudioFeatures log_mel(const std::vector<float> & samples) {
    const audio::STFTConfig config{400, 160, 400, false, audio::STFTPadMode::Constant, audio::STFTFamily::PeriodicF32};
    if (samples.size() < 400) throw std::invalid_argument("Fish log-mel requires at least 400 samples");
    auto spectrum = audio::STFT{}.compute_magnitude(samples, audio::get_cached_stft_window(config),
        1, static_cast<int64_t>(samples.size()), config);
    for (auto & magnitude : spectrum.values) magnitude *= magnitude;
    modules::Qwen3AudioFeatures features;
    features.frames = spectrum.shape.at(2);
    features.mel_bins = 128;
    features.encoder_tokens = modules::qwen3_audio_encoder_token_count(features.frames);
    features.values = audio::MelFilterbank{}.compute(spectrum.values, 1, 201, features.frames,
        {16000, 400, 128, 0.0F, 8000.0F, true}).values;
    // Fish uses a fixed calibration across all chunks, including silence.
    for (auto & power : features.values) {
        power = (std::max(-6.55840248F, std::log10(std::max(1e-10F, power))) + 4.0F) / 4.0F;
    }
    return features;
}

modules::Qwen3AudioEncoderRuntime make_encoder(const Package & package, core::ExecutionContext & execution) {
    return {package.resources.open_tensor_source("weights"), package.audio, execution,
        {128 * mib, assets::TensorStorageType::Native, "fish_realtime.encoder"}, {"audio_encoder", "audio_encoder"}};
}

}  // namespace engine::community_models::fish_realtime
