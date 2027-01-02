#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace engine::community_models::kartoffel_tinyvoca {

struct VocoderConfig {
    int32_t in_ch = 80;
    int32_t ch = 256;
    std::vector<int32_t> ups = {8, 4};
    std::vector<int32_t> kernels = {3, 7};
    std::vector<int32_t> dilations = {1, 3, 5};
    int32_t n_fft = 32;
    int32_t hop_istft = 8;
    int32_t harmonics = 8;
    float sine_amp = 0.1f;
    float noise_std = 0.003f;
};

struct ModelConfig {
    int32_t sample_rate = 24000;
    int32_t hop = 256;
    int32_t n_fft = 1024;
    int32_t n_mels = 80;
    float f0_min = 50.0f;
    float f0_max = 600.0f;
    float pitch_reference_hz = 200.0f;
    int32_t vocab_size = 73;

    // Arch (v6 Small)
    int32_t dim = 224;
    int32_t heads = 4;
    int32_t enc_layers = 4;
    int32_t pros_layers = 2;
    int32_t dec_layers = 4;
    int32_t dur_layers = 3;
    int32_t flow_dim = 192;
    int32_t flow_layers = 3;
    int32_t default_flow_steps = 1;
    float default_noise_scale = 0.08f;
    int32_t extra_speakers = 1;

    std::vector<std::string> speakers;
    std::vector<std::string> emotions;
    VocoderConfig vocoder;
    std::string model_format;
};

} // namespace engine::community_models::kartoffel_tinyvoca
