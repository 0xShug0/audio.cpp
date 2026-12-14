#pragma once

#include "engine/framework/model_spec/metadata.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/streaming_tts_session.h"
#include "engine/models/irodori_tts_v5/assets.h"

#include <memory>
#include <string>

namespace engine::models::irodori_tts_v5 {

std::shared_ptr<runtime::IVoiceModelLoader> make_irodori_tts_v5_loader();

// Requests to Irodori-TTS v5 checkpoints, as Python's InferenceRuntime handles
// one request with one candidate: condition encoding, duration, sampling and
// decoding, including the continuation of preceding audio.
class IrodoriV5Session final : public runtime::RuntimeSessionBase,
                               public runtime::IOfflineVoiceTaskSession,
                               public runtime::StreamingTtsSessionBase {
public:
    IrodoriV5Session(runtime::TaskSpec task, runtime::SessionOptions options,
                     std::shared_ptr<const IrodoriV5Assets> assets,
                     std::shared_ptr<const engine::model_spec::ModelContract> contract);
    ~IrodoriV5Session() override;

    std::string family() const override;
    runtime::VoiceTaskKind task_kind() const override;
    runtime::RunMode run_mode() const override;
    void prepare(const runtime::SessionPreparationRequest & request) override;
    runtime::TaskResult run(const runtime::TaskRequest & request) override;

private:
    runtime::TaskResult generate_stream(const runtime::TaskRequest & request) override;
    void reset_stream_state() override {}
    runtime::TaskResult synthesize(const runtime::TaskRequest & request, bool streaming);

    class Impl;
    runtime::TaskSpec task_;
    std::shared_ptr<const engine::model_spec::ModelContract> contract_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::irodori_tts_v5
