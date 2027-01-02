#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/modules/speech_encoders/wav2vec2_bert_encoder.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine::models::dialogue_sidon2 {

struct Config {
    int64_t layers = 13;
    int64_t hidden = 1024;
    int64_t intermediate = 4096;
    int64_t heads = 16;
    int64_t latent = 32;
    std::vector<int64_t> decoder_rates{8, 5, 4, 3};
    std::vector<std::string> activity_kernels;
    modules::Wav2Vec2BertAttentionBuilder cuda_attention = nullptr;
};

Config load_config(const assets::ResourceBundle & resources);
modules::Wav2Vec2BertEncoderInput extract_features(const std::vector<float> & audio24, int threads = 1);

class Runtime {
public:
    Runtime(std::shared_ptr<const assets::TensorSource> source, core::ExecutionContext & execution, Config config);
    ~Runtime();
    Runtime(const Runtime &) = delete;
    Runtime & operator=(const Runtime &) = delete;
    std::array<std::vector<float>, 2> separate(const std::vector<float> & audio24);
    std::vector<float> restore(const modules::Wav2Vec2BertEncoderInput & input, size_t samples);
    std::array<std::vector<float>, 2> decode(const modules::Wav2Vec2BertEncoderOutput & encoded, size_t samples);
private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace engine::models::dialogue_sidon2
