#include "engine/community_models/mesm_tts/session.h"

#include "engine/community_models/mesm_tts/assets.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/options.h"

#include <chrono>
#include <stdexcept>
#include <utility>

namespace engine::community_models::mesm_tts {
namespace {

// Skeleton session: package loading, option validation and phoneme tokenization are
// live; synthesis lands with the model implementation (docs/models/mesm_tts.md).
class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
  public:
    Session(runtime::TaskSpec task, const runtime::SessionOptions & options,
            std::shared_ptr<const ModelAssets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "mesm_tts", "mesm-tts");
        if (execution_context().backend_type() != core::BackendType::Cpu)
            throw std::invalid_argument("mesm_tts currently supports the CPU backend only");
    }
    std::string family() const override { return "mesm_tts"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        prepared_voice_ = request.voice;
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("mesm_tts run");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "mesm_tts");
        // Text input needs the phonemizer; until it lands, accept prephonemized input only.
        const bool has_arrays = request.option_arrays.count("phonemes") > 0;
        const bool has_serialized = request.options.count("phonemes") > 0;
        if (!has_arrays && !has_serialized)
            throw runtime::InvalidRequestError(
                "mesm_tts synthesis is not implemented yet; supply prephonemized 'phonemes' once it is");
        throw runtime::InvalidRequestError("mesm_tts synthesis is not implemented yet");
    }

  private:
    runtime::TaskSpec task_;
    std::shared_ptr<const ModelAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::optional<runtime::VoiceCondition> prepared_voice_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_mesm_tts_loader() {
    runtime::SpecBackedVoiceModelConfig<ModelAssets> config;
    config.family = "mesm_tts";
    config.load_assets = load_assets;
    config.create_session = [](const auto & task, const auto & options, auto assets, auto contract) {
        if (task.task != runtime::VoiceTaskKind::Tts || task.mode != runtime::RunMode::Offline)
            throw runtime::InvalidRequestError("mesm_tts currently supports offline TTS only");
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::mesm_tts