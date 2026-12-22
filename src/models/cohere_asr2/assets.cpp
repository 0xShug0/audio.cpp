#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/model_spec/package.h"
#include <algorithm>
#include <stdexcept>

namespace engine::models::cohere_asr2 {
std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path) {
    auto a = std::make_shared<Assets>();
    a->resources = model_spec::load_resource_bundle(path, model_spec::default_spec_path("cohere_asr2"));
    a->source = a->resources.open_tensor_source("weights");
    if (!a->source->has_tensor("encoder.subsampler.layers.0.weight"))
        throw std::runtime_error("Cohere Transcribe 2.0 requires normalized audio.cpp weights; use tools/gguf/cohere_asr2_convert.py to convert the official checkpoint");
    const auto json = a->resources.parse_json("config");
    if (io::json::require_string(json, "model_type") != "cohere_asr_v2")
        throw std::runtime_error("Expected an official Cohere Transcribe 2.0 checkpoint");
    const auto & e = json.require("encoder_config"), & d = json.require("decoder_config");
    auto & c = a->config;
    c.encoder_width = io::json::require_i64(e, "hidden_size");
    c.encoder_layers = io::json::require_i64(e, "num_hidden_layers");
    c.encoder_heads = io::json::require_i64(e, "num_attention_heads");
    c.encoder_ffn = io::json::require_i64(e, "intermediate_size");
    c.decoder_width = io::json::require_i64(d, "hidden_size");
    c.decoder_layers = io::json::require_i64(d, "num_hidden_layers");
    c.decoder_heads = io::json::require_i64(d, "num_attention_heads");
    c.decoder_kv_heads = io::json::require_i64(d, "num_key_value_heads");
    c.decoder_ffn = io::json::require_i64(d, "intermediate_size");
    c.head_dim = io::json::require_i64(d, "head_dim");
    c.vocab_size = io::json::require_i64(d, "vocab_size");
    c.context_length = io::json::require_i64(d, "max_position_embeddings");
    c.conv_kernel = io::json::require_i64(e, "conv_kernel_size");
    c.eps = io::json::require_f32(e, "rms_norm_eps");
    c.encoder_theta = io::json::require_f32(e.require("rope_parameters"), "rope_theta");
    c.decoder_theta = io::json::require_f32(d.require("rope_parameters"), "rope_theta");
    c.eos = static_cast<int32_t>(io::json::require_i64(json, "eos_token_id"));
    const auto & alignment = json.require("alignment_head_config");
    c.timestamp_layer = io::json::require_i64(alignment, "word_timestamp_layer");
    c.alignment_vocab_size = io::json::require_i64(alignment, "vocab_size");
    c.boundary_layer = io::json::require_i64(alignment, "word_boundary_layer");
    c.boundary_width = io::json::require_i64(alignment, "hidden_size");
    c.boundary_kernel = io::json::require_i64(alignment, "kernel_size");
    c.boundary_dilations = io::json::require_i64_array(alignment, "word_boundary_dilations");
    if (io::json::require_i64(e, "subsampling_factor") != 8 ||
        io::json::require_i64(e, "subsampling_conv_channels") != 256 ||
        io::json::require_i64(e, "num_mel_bins") != 128)
        throw std::runtime_error("Cohere Transcribe 2.0 requires 128 mel bins and the published stride-8 subsampler");
    a->tokenizer = tokenizers::load_huggingface_tokenizer_json(a->resources.require_file("tokenizer"));
    audio::NemoMelFrontendConfig f;
    f.sample_rate = 16000; f.n_mels = 128;
    f.stft = {512, 160, 400, true, audio::STFTPadMode::Constant};
    f.preemphasis = 0.97f; f.dither_stddev = 1e-5f;
    f.dither_method = audio::DitherMethod::BoxMuller16;
    f.window = audio::MelWindow::FromArgument; f.mel_bank = audio::MelBank::FromArgument;
    f.norm = audio::MelNorm::PerBinF32; f.layout = audio::MelLayout::FeatureMajor;
    const auto window = audio::get_cached_stft_window(f.stft);
    const auto bank = audio::MelFilterbank().build_sparse({16000, 512, 128, 0, 8000, true});
    a->frontend = std::make_shared<audio::NemoMelFrontend>(f, window, bank.dense);
    a->hotwords.emplace(a->tokenizer->id_to_token(), kHotwords);
    return a;
}

std::vector<int32_t> Assets::prompt(const std::string & language, const std::string & mode) const {
    std::vector<int32_t> ids;
    const auto & vocab = tokenizer->id_to_token();
    for (const auto & text : {std::string("▁"), std::string("<|startofcontext|>"), std::string("<|startoftranscript|>"),
        std::string("<|pnc|>"), "<|" + mode + "|>", "<|" + ((language.empty() || language == "auto") ? std::string("unklang") : language) + "|>"}) {
        const auto it = std::find(vocab.begin(), vocab.end(), text);
        if (it == vocab.end()) throw std::runtime_error("Cohere Transcribe 2.0 tokenizer is missing prompt token " + text);
        ids.push_back(static_cast<int32_t>(it - vocab.begin()));
    }
    return ids;
}
}  // namespace engine::models::cohere_asr2
