#pragma once

#include "engine/framework/core/attention_fallback.h"
#include "engine/framework/modules/vocoders/bigvgan_vocoder.h"
#include "engine/framework/tokenizers/qwen_bpe_bundle.h"

namespace engine::models::groovamusic {

struct Model {
    explicit Model(const std::filesystem::path & path);
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> producer, vae;
    std::shared_ptr<tokenizers::LlamaBpeTokenizer> tokenizer;
    modules::BigVganVocoderConfig decoder;
    int style_begin, style_end, lyrics_begin, lyrics_end, audio_begin, abc_begin, abc_end;
    int context, vocabulary, history_layers;
    float history_noise;
    std::vector<float> mean, stddev;
};

struct Request {
    std::vector<int32_t> prompt;
    uint32_t seed;
    int min_patches, max_patches, steps, abc_limit;
    float guidance, temperature, top_p, switch_ratio, eta, momentum, threshold;
    bool zero_star;
};

class Producer {
  public:
    Producer(core::ExecutionContext & execution, const Model & model, int alignment,
             core::AttentionPreference attention, assets::TensorStorageType llm_storage,
             assets::TensorStorageType dit_storage);
    ~Producer();
    void generate(const Request & request, const std::function<void(const std::vector<float> &, bool)> & emit);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::models::groovamusic
