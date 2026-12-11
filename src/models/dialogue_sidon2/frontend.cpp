#include "engine/models/dialogue_sidon2/runtime.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/io/json.h"
#include <algorithm>
#include <stdexcept>

namespace engine::models::dialogue_sidon2 {
Config load_config(const assets::ResourceBundle & resources) {
    const auto root = resources.parse_json("config");
    if (io::json::require_string(root, "format") != "dialoguesidon2" || io::json::require_i64(root, "version") != 1)
        throw std::runtime_error("DialogueSidon2 requires a version 1 release");
    const auto & cfg = root.require("cfg");
    const auto & encoder = cfg.require("conditioner").require("hf_config");
    const auto & vae = cfg.require("vae");
    Config c;
    c.layers = io::json::require_i64(encoder, "num_hidden_layers");
    c.hidden = io::json::require_i64(encoder, "hidden_size");
    c.intermediate = io::json::require_i64(encoder, "intermediate_size");
    c.heads = io::json::require_i64(encoder, "num_attention_heads");
    c.latent = io::json::require_i64(vae, "latent_dim");
    c.decoder_rates = io::json::require_i64_array(vae, "decoder_rates");
    int64_t hop = 1;
    for (auto rate : c.decoder_rates) {
        if (rate <= 0) throw std::runtime_error("DialogueSidon2 decoder rates must be positive");
        hop *= rate;
    }
    if (c.layers <= 0 || c.hidden <= 0 || c.intermediate <= 0 || c.heads <= 0 ||
        c.hidden % c.heads || c.latent <= 0 || hop != 480)
        throw std::runtime_error("DialogueSidon2 has an invalid encoder or decoder configuration");
    return c;
}

modules::Wav2Vec2BertEncoderInput extract_features(const std::vector<float> & audio24, int threads) {
    // Match torchaudio.transforms.Resample's cached kernel and fused FP32 convolution.
    audio::TorchaudioSincHannResampleOptions resampling;
    resampling.accumulation = audio::TorchaudioSincHannAccumulation::Float32Fma;
    auto mono = audio::resample_mono_torchaudio_sinc_hann(audio24, 24000, 16000, resampling);
    mono.resize(std::max<size_t>(320, mono.size()), 0.f);
    std::vector<float> padded(mono.size() + 320, 0.f);
    std::copy(mono.begin(), mono.end(), padded.begin() + 160);
    return modules::extract_wav2vec2_bert_features(padded, threads);
}
} // namespace engine::models::dialogue_sidon2
