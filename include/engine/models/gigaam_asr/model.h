#pragma once

#include "engine/framework/modules/speech_encoders/conformer_encoder_runtime.h"
#include "engine/models/gigaam_asr/frontend.h"
#include "engine/models/gigaam_asr/zapformer.h"
#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/modules/recurrent_modules.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/tokenizers/sentencepiece.h"

namespace engine::models::gigaam_asr {

struct GigaAMHead {
    std::string name;
    int64_t classes = 0;
    int64_t predictor_hidden = 0;
    int64_t joint_hidden = 0;
    int64_t max_symbols_per_step = 10;
    std::vector<tokenizers::SentencePiecePiece> pieces;
};

struct GigaAMAssets {
    assets::ResourceBundle resources;
    // GigaAM's long-form VAD (the gigaam_vad family): a v3 Conformer with a one-class head, a speech logit every
    // 40 ms, run on independent windows of vad_window_sec.
    bool vad = false;
    double vad_window_sec = 10.0;
    std::shared_ptr<const assets::TensorSource> source;
    modules::RotaryConformerConfig encoder{64, 768, 3072, 16, 5, 5, 5000.0f};
    int64_t layers = 0;
    bool rnnt = false;
    std::vector<std::string> characters;
    std::vector<GigaAMHead> heads;
    std::unique_ptr<GigaAMFrontend> frontend;
    bool zapformer = false;
    ZapformerConfig zapformer_encoder;
    std::vector<std::string> languages;  // Recognition languages, excluding the automatic slot 0.
    std::string default_language;
    std::vector<float> language_embeddings;
    // Streaming contexts from config "streaming.contexts", with the encoder's attention window per chunk.
    struct StreamContext {
        int64_t future_context_ms = 0;
        ZapformerStreamConfig encoder;
    };
    std::vector<StreamContext> stream_contexts;
    const StreamContext & stream_context(int64_t future_context_ms) const;
    // Conformer checkpoints have a single unnamed head.
    size_t head_index(const std::string & name) const;
    const std::vector<tokenizers::SentencePiecePiece> & pieces_for(size_t head) const;
    std::string decode(const std::vector<int32_t> & ids, size_t head = 0) const;
    std::vector<float> language_embedding(std::string language) const;
};

struct GigaAMWeights {
    std::unique_ptr<core::BackendWeightStore> store;
    modules::RotaryConformerWeights encoder;
    ZapformerWeights zapformer;
    size_t head = 0;
    modules::LinearWeights ctc, joint_encoder, joint_predictor, joint_output;
    modules::LSTMCellWeights predictor;
    core::TensorValue embedding;
};

std::shared_ptr<const GigaAMAssets> load_gigaam_assets(const std::filesystem::path & path);
// GigaAM's VAD checkpoint (vad.safetensors and vad_config.json), packaged for the gigaam_vad family.
std::shared_ptr<const GigaAMAssets> load_gigaam_vad_assets(const std::filesystem::path & path);
std::unique_ptr<GigaAMWeights> load_gigaam_weights(
    const GigaAMAssets & assets, core::ExecutionContext & execution, assets::TensorStorageType type, size_t head = 0);

struct GigaAMDecodedTokens {
    std::vector<int32_t> ids;
    std::vector<int64_t> frames;
    int64_t encoder_frames = 0;
    double encoder_ms = 0.0;
    double inference_ms = 0.0;
};

struct GigaAMBatchRow {
    const audio::AudioTensor & features;
    bool timestamps;
    const std::vector<float> & language;
};

class GigaAMRuntime {
public:
    GigaAMRuntime(const GigaAMAssets & assets, const GigaAMWeights & weights, core::ExecutionContext & execution);
    ~GigaAMRuntime();
    GigaAMDecodedTokens transcribe(const audio::AudioTensor & features, bool timestamps,
        const std::vector<float> & language);
    std::vector<GigaAMDecodedTokens> transcribe_batch(const std::vector<GigaAMBatchRow> & rows);
    // VAD checkpoints: one speech logit per encoder frame (4 mel frames) of `features`.
    std::vector<float> speech_logits(const audio::AudioTensor & features);
    // stream_begin resets the encoder caches and the decoder; each stream_chunk takes up to
    // 4 * config.chunk time-major mel frames (fewer only at the end) and returns the new tokens, with frames counted
    // from the start of the stream.
    void stream_begin(const ZapformerStreamConfig & config, const std::vector<float> & language);
    GigaAMDecodedTokens stream_chunk(const float * mel, int64_t mel_frames, bool timestamps = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::shared_ptr<runtime::IVoiceModelLoader> make_gigaam_asr_loader();

}  // namespace engine::models::gigaam_asr
