#include "components/component_weights.h"
#include "components/audio_processing.h"
#include "engine/framework/audio/reference_audio_frontend.h"
#include "engine/framework/audio/resampling.h"

#include <stdexcept>
#include <utility>

namespace engine::models::chatterbox::components {
std::vector<float> resample_component_torchaudio_hann_mono(
    const std::vector<float> & input,
    int input_sample_rate,
    int output_sample_rate) {
    engine::audio::TorchaudioSincHannResampleOptions options;
    options.kernel_mode = engine::audio::TorchaudioSincHannKernelMode::Float64ComputationStoredAsFloat64;
    return engine::audio::resample_mono_torchaudio_sinc_hann(
        input,
        input_sample_rate,
        output_sample_rate,
        options);
}

CampplusFbankOutputs compute_campplus_fbank(const runtime::AudioBuffer & audio) {
    if (audio.channels != 1) {
        throw std::runtime_error("S3 speaker fbank expects mono audio");
    }

    std::vector<float> mono = audio.sample_rate == 16000
        ? audio.samples
        : resample_component_torchaudio_hann_mono(audio.samples, audio.sample_rate, 16000);

    if (mono.size() < 400) {
        return {};
    }
    auto features = engine::audio::ReferenceAudioFrontend::campplus_fbank_16k(mono);
    return {std::move(features.values), features.frames, features.feature_dim};
}


}  // namespace engine::models::chatterbox::components
