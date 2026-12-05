#include "engine/community_models/haru/codec.h"

#include "engine/community_models/haru/assets.h"

#include <map>
#include <stdexcept>

namespace engine::community_models::haru {
namespace {

namespace vibevoice = models::vibevoice_asr;

std::string depths_string(const std::vector<int64_t> & depths) {
    std::string result;
    for (const auto depth : depths) {
        if (!result.empty()) result.push_back('-');
        result += std::to_string(depth);
    }
    return result;
}

vibevoice::VibeVoiceTokenizerConfig tokenizer_config(const CodecConfig & codec) {
    vibevoice::VibeVoiceTokenizerConfig config;
    config.vae_dim = codec.latent_dim;
    config.mixer_layer = "depthwise_conv";
    config.conv_norm = "none";
    config.pad_mode = "constant";
    config.layernorm = "RMSNorm";
    config.layernorm_eps = codec.norm_epsilon;
    config.encoder_n_filters = config.decoder_n_filters = codec.base_channels;
    config.encoder_ratios = config.decoder_ratios = codec.ratios;
    config.encoder_depths = depths_string(codec.encoder_depths);
    config.decoder_depths = depths_string(codec.decoder_depths);
    return config;
}

// Haru's checkpoint names differ from the original VibeVoice codec names.
// Map them at load time so neither the GGUF nor the shared graph needs a copy.
class CodecWeights final : public assets::TensorSource {
public:
    CodecWeights(const assets::TensorSource & original, const CodecConfig & config) : original_(original) {
        add_stage_weights("codec.encoder", config.encoder_depths, true);
        add_stage_weights("codec.decoder", config.decoder_depths, false);
    }

    const std::filesystem::path & source_path() const noexcept override { return original_.source_path(); }

    bool has_tensor(std::string_view name) const noexcept override {
        const auto found = names_.find(name);
        return found != names_.end() && original_.has_tensor(found->second);
    }

    assets::TensorMetadata require_metadata(std::string_view name) const override {
        auto metadata = original_.require_metadata(original_name(name));
        metadata.name = name;
        return metadata;
    }

    std::vector<assets::TensorMetadata> tensors() const override {
        std::vector<assets::TensorMetadata> tensors;
        tensors.reserve(names_.size());
        for (const auto & entry : names_) tensors.push_back(require_metadata(entry.first));
        return tensors;
    }

    assets::RawTensorData require_tensor_data(std::string_view name) const override {
        auto data = original_.require_tensor_data(original_name(name));
        data.metadata.name = name;
        return data;
    }

    std::vector<float> require_f32(std::string_view name,
        const std::optional<std::vector<int64_t>> & shape) const override {
        return original_.require_f32(original_name(name), shape);
    }

    std::optional<std::vector<float>> optional_f32(std::string_view name,
        const std::optional<std::vector<int64_t>> & shape) const override {
        const auto found = names_.find(name);
        return found == names_.end() ? std::nullopt : original_.optional_f32(found->second, shape);
    }

    int64_t require_i64_scalar(std::string_view name) const override {
        return original_.require_i64_scalar(original_name(name));
    }

    void set_backend_tensor(ggml_tensor * tensor, std::string_view name, assets::TensorStorageType storage,
        const std::vector<int64_t> & shape) const override {
        original_.set_backend_tensor(tensor, original_name(name), storage, shape);
    }

private:
    const std::string & original_name(std::string_view name) const {
        const auto found = names_.find(name);
        if (found == names_.end()) throw std::invalid_argument("unknown Haru codec binding: " + std::string(name));
        return found->second;
    }

    void weights_and_bias(const std::string & from, const std::string & to) {
        names_.emplace(from + ".weight", to + ".weight");
        names_.emplace(from + ".bias", to + ".bias");
    }

    void add_stage_weights(const std::string & prefix, const std::vector<int64_t> & depths, bool encoder) {
        const std::string resize = prefix + (encoder ? ".downsample_layers." : ".upsample_layers.");
        weights_and_bias(resize + "0.0.conv.conv", prefix + ".stem");
        weights_and_bias(prefix + ".head.conv.conv", prefix + ".head");
        for (size_t stage = 0; stage < depths.size(); ++stage) {
            if (stage > 0) {
                weights_and_bias(resize + std::to_string(stage) +
                    (encoder ? ".0.conv.conv" : ".0.convtr.convtr"),
                    prefix + (encoder ? ".down." : ".up.") + std::to_string(stage - 1));
            }
            for (int64_t block = 0; block < depths[stage]; ++block) {
                const auto base = prefix + ".stages." + std::to_string(stage) + "." + std::to_string(block);
                for (const char * suffix : {".norm.weight", ".gamma", ".ffn_norm.weight", ".ffn_gamma"}) {
                    names_.emplace(base + suffix, base + suffix);
                }
                weights_and_bias(base + ".mixer.conv.conv.conv", base + ".conv");
                weights_and_bias(base + ".ffn.linear1", base + ".fc1");
                weights_and_bias(base + ".ffn.linear2", base + ".fc2");
            }
        }
    }

    const assets::TensorSource & original_;
    std::map<std::string, std::string, std::less<>> names_;
};

}  // namespace

Codec::Codec(const PackageAssets & package, core::ExecutionContext & execution, assets::TensorStorageType storage)
    : config_(package.codec),
      acoustic_(CodecWeights(*package.weights, config_), tokenizer_config(config_),
          "codec.encoder", "codec.decoder", execution, storage) {}

std::vector<float> Codec::encode(const std::vector<float> & mono_24k, CodecState & state, bool final) {
    const auto hop = static_cast<size_t>(config_.frame_samples);
    if (mono_24k.empty() || (!final && mono_24k.size() % hop != 0)) {
        throw std::invalid_argument("Haru codec expects complete mono 24 kHz frames before the final chunk");
    }
    auto encoded = acoustic_.encode(mono_24k, state.encoder, final);
    const auto frames = mono_24k.size() / hop + (mono_24k.size() % hop != 0);
    if (encoded.dim != config_.latent_dim || encoded.frames != static_cast<int64_t>(frames)) {
        throw std::runtime_error("unexpected Haru codec latent shape");
    }
    return std::move(encoded.values);
}

runtime::AudioBuffer Codec::decode(const std::vector<float> & latents, CodecState & state) {
    const auto dim = static_cast<size_t>(config_.latent_dim);
    if (latents.empty() || latents.size() % dim != 0) {
        throw std::invalid_argument("Haru codec expects complete latent frames");
    }
    const auto frames = latents.size() / dim;
    auto pcm = acoustic_.decode({latents, static_cast<int64_t>(frames), config_.latent_dim}, state.decoder);
    if (pcm.samples.size() != frames * static_cast<size_t>(config_.frame_samples)) {
        throw std::runtime_error("unexpected Haru codec sample count");
    }
    return pcm;
}

}  // namespace engine::community_models::haru
