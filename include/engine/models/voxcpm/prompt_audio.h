#pragma once

#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/codecs/dac_autoencoder_runtime.h"
#include "engine/framework/runtime/errors.h"

#include <optional>
#include <string>
#include <vector>

namespace engine::models::voxcpm {

struct EncodedPrompt {
    std::string prompt_text;
    std::vector<float> prompt_features;
    int64_t prompt_patches = 0;
    std::vector<float> reference_features;
    int64_t reference_patches = 0;
};

using TrimSilence = std::vector<float> (*)(const std::vector<float> &, int);

inline EncodedPrompt encode_prompt(
    codecs::DacAutoencoderRuntime & codec, const codecs::DacAutoencoderConfig & config,
    int64_t patch_size, const std::optional<runtime::AudioBuffer> & prompt,
    const std::string & text, const std::optional<runtime::AudioBuffer> & reference,
    TrimSilence trim = nullptr) {
    auto encode = [&](const runtime::AudioBuffer & input, bool left_pad) {
        auto mono = audio::mixdown_interleaved_to_mono_average(input.samples, input.channels);
        if (input.sample_rate != config.sample_rate) {
            audio::SoxrResampleOptions options;
            options.profile = audio::SoxrResampleProfile::ExplicitFloat32Runtime;
            options.output_length_policy = audio::SoxrOutputLengthPolicy::ExactExpected;
            options.output_padding = 256;
            options.require_full_input = true;
            options.reject_empty_output = true;
            options.warning_context = "VoxCPM AudioVAE encoder";
            options.fallback_description = "linear resampling";
            mono = audio::resample_mono_soxr_or_linear(mono, input.sample_rate, config.sample_rate, options);
        }
        if (trim) mono = trim(mono, config.sample_rate);
        return codec.encode(mono, left_pad);
    };
    const auto width = patch_size * config.latent_dim;
    EncodedPrompt out;
    if (prompt) {
        if (text.empty()) throw runtime::InvalidRequestError("VoxCPM prompt audio requires prompt_text or reference_text");
        out.prompt_text = text;
        out.prompt_features = encode(*prompt, true);
        out.prompt_patches = static_cast<int64_t>(out.prompt_features.size()) / width;
    }
    if (reference) {
        out.reference_features = encode(*reference, false);
        out.reference_patches = static_cast<int64_t>(out.reference_features.size()) / width;
    }
    return out;
}

} // namespace engine::models::voxcpm
