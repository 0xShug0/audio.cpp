#pragma once

#include "engine/community_models/zonos3/shared/tokenizer.h"
#include "engine/community_models/zonos3_small/assets.h"
#include "engine/framework/model_spec/metadata.h"
#include "engine/framework/runtime/cache_slots.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/streaming_tts_session.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace engine::models::zonos3 {

class Zonos3CodecDecoder;

}  // namespace engine::models::zonos3

namespace engine::models::zonos3::small {

class Backbone;
class Refcomp;
class WaveEncoder;

// ZONOS3-Small: text-to-speech, cloning from reference audio and transcription / speech translation through the chat
// format v1 prompts of the ZONOS3-Small runtime.
class Session final : public runtime::RuntimeSessionBase,
                      public runtime::IOfflineVoiceTaskSession,
                      public runtime::StreamingTtsSessionBase {
public:
    Session(runtime::TaskSpec task, const runtime::SessionOptions & options, std::shared_ptr<const Assets> assets,
            std::shared_ptr<const engine::model_spec::ModelContract> contract);
    ~Session() override;
    std::string family() const override;
    runtime::VoiceTaskKind task_kind() const override;
    runtime::RunMode run_mode() const override;
    void prepare(const runtime::SessionPreparationRequest & request) override;
    runtime::TaskResult run(const runtime::TaskRequest & request) override;

private:
    struct Generation;
    runtime::TaskResult generate_stream(const runtime::TaskRequest & request) override;
    void reset_stream_state() override {}
    runtime::TaskRequest effective_request(const runtime::TaskRequest & request) const;
    runtime::TaskResult synthesize(const runtime::TaskRequest & request, bool streaming);
    runtime::TaskResult transcribe(const runtime::TaskRequest & request);
    // Wave-encoder latents [frames][latent_dim] of 44.1 kHz mono audio, cached per clip.
    std::vector<float> encode_audio(const std::vector<float> & mono_44k);

    std::mutex request_mutex_;
    runtime::TaskSpec task_;
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const engine::model_spec::ModelContract> contract_;
    Zonos3Tokenizer tokenizer_;
    std::unique_ptr<Backbone> backbone_;
    // The CPU context of encoders a GPU session's exec_plan leaves on the CPU.
    std::unique_ptr<core::ExecutionContext> cpu_execution_;
    core::ExecutionContext * wave_encoder_execution_ = nullptr;
    std::unique_ptr<Refcomp> refcomp_;
    std::unique_ptr<Zonos3CodecDecoder> decoder_;
    std::unique_ptr<WaveEncoder> wave_encoder_;  // loaded with the first clip to encode
    int stream_chunk_frames_ = 16;
    runtime::CacheSlots<uint64_t, std::vector<float>> latents_cache_;
    runtime::TaskRequest defaults_;
};

}  // namespace engine::models::zonos3::small
