#pragma once

#include "engine/community_models/nemo_conformer_ctc/assets.h"
#include "engine/community_models/nemo_conformer_ctc/runtime.h"
#include "engine/framework/model_spec/metadata.h"
#include "engine/framework/runtime/session_base.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::community_models::nemo_conformer_ctc {

[[nodiscard]] std::shared_ptr<runtime::IVoiceModelLoader> make_nemo_conformer_ctc_loader();

// Splits a recording according to the audio_chunk_mode and audio_chunk_duration_sec
// request options. Spans are in source frames, contiguous, and cover the whole input.
[[nodiscard]] std::vector<runtime::TimeSpan> plan_nemo_conformer_ctc_chunks(
    const runtime::AudioBuffer & audio,
    const std::unordered_map<std::string, std::string> & options);

class NemoConformerCtcSession final
    : public runtime::RuntimeSessionBase
    , public runtime::IOfflineVoiceTaskSession {
public:
    NemoConformerCtcSession(
        runtime::TaskSpec task,
        runtime::SessionOptions options,
        std::shared_ptr<const NemoConformerCtcAssets> assets,
        std::shared_ptr<const engine::model_spec::ModelContract> contract);

    std::string family() const override;
    runtime::VoiceTaskKind task_kind() const override;
    runtime::RunMode run_mode() const override;
    void prepare(const runtime::SessionPreparationRequest & request) override;
    runtime::TaskResult run(const runtime::TaskRequest & request) override;

private:
    runtime::TaskSpec task_;
    std::shared_ptr<const engine::model_spec::ModelContract> contract_;
    NemoConformerCtcRuntime runtime_;
};

}  // namespace engine::community_models::nemo_conformer_ctc
