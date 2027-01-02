#include "engine/community_models/kartoffel_tinyvoca/session.h"
#include "engine/community_models/kartoffel_tinyvoca/acoustic.h"
#include "engine/community_models/kartoffel_tinyvoca/assets.h"
#include "engine/community_models/kartoffel_tinyvoca/frontend.h"
#include "engine/community_models/kartoffel_tinyvoca/vocoder.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

namespace engine::community_models::kartoffel_tinyvoca {
namespace {

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    Session(
        runtime::TaskSpec task,
        const runtime::SessionOptions & options,
        std::shared_ptr<const ModelAssets> assets,
        std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options),
          task_(task),
          assets_(std::move(assets)),
          contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "kartoffel_tinyvoca", "Kartoffel-TinyVoca");
        acoustic_ = std::make_unique<AcousticEngine>(*assets_, execution_context());
        vocoder_ = std::make_unique<Vocoder>(*assets_, execution_context());
    }

    std::string family() const override { return "kartoffel_tinyvoca"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }

    void prepare(const runtime::SessionPreparationRequest & request) override {
        prepared_voice_ = request.voice;
        mark_prepared();
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("Kartoffel-TinyVoca run");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Kartoffel-TinyVoca");

        if (request.audio_input || !request.text_input || request.text_input->text.empty()) {
            throw runtime::InvalidRequestError("Kartoffel-TinyVoca requires non-empty text_input and does not accept audio_input");
        }

        std::string voice_id = runtime::find_option(request.options, {"voice_id"}).value_or("m10");
        const auto voice = request.voice ? request.voice : prepared_voice_;
        if (voice && voice->speaker && voice->speaker->cached_voice_id) {
            voice_id = *voice->speaker->cached_voice_id;
        }
        auto sp_it = assets_->speaker_to_id.find(voice_id);
        if (sp_it == assets_->speaker_to_id.end()) {
            throw runtime::InvalidRequestError("unknown Kartoffel-TinyVoca voice: " + voice_id);
        }

        std::string emotion = runtime::find_option(request.options, {"emotion"}).value_or("neutral");
        auto emo_it = assets_->emotion_to_id.find(emotion);
        if (emo_it == assets_->emotion_to_id.end()) {
            throw runtime::InvalidRequestError("unknown Kartoffel-TinyVoca emotion: " + emotion);
        }

        float emotion_scale = 1.0f;
        if (auto opt = runtime::find_option(request.options, {"emotion_scale"})) {
            emotion_scale = std::stof(*opt);
        }
        uint32_t seed = 1234;
        if (auto opt = runtime::find_option(request.options, {"seed"})) {
            seed = static_cast<uint32_t>(std::stoul(*opt));
        }
        int32_t flow_steps = assets_->config.default_flow_steps;
        if (auto opt = runtime::find_option(request.options, {"flow_steps"})) {
            flow_steps = std::stoi(*opt);
        }
        bool normalize = true;
        if (auto opt = runtime::find_option(request.options, {"normalize"})) {
            normalize = (*opt == "true" || *opt == "1");
        }

        const auto ph = phonemize_german(request.text_input->text);
        const auto ac = acoustic_->run(ph.ids, ph.stress, sp_it->second, emo_it->second, emotion_scale, flow_steps, seed);
        auto wav = vocoder_->run(ac.mel, ac.f0, ac.uv_soft, ac.num_frames, seed, normalize);

        runtime::TaskResult result;
        result.audio_output = runtime::AudioBuffer{assets_->config.sample_rate, 1, std::move(wav)};
        return result;
    }

private:
    runtime::TaskSpec task_;
    std::shared_ptr<const ModelAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<AcousticEngine> acoustic_;
    std::unique_ptr<Vocoder> vocoder_;
    std::optional<runtime::VoiceCondition> prepared_voice_;
};

} // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_kartoffel_tinyvoca_loader() {
    runtime::SpecBackedVoiceModelConfig<ModelAssets> config;
    config.family = "kartoffel_tinyvoca";
    config.load_assets = load_assets;
    config.create_session = [](const auto & task, const auto & options, auto assets, auto contract) {
        if (task.task != runtime::VoiceTaskKind::Tts || task.mode != runtime::RunMode::Offline) {
            throw runtime::InvalidRequestError("Kartoffel-TinyVoca supports offline TTS only");
        }
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

} // namespace engine::community_models::kartoffel_tinyvoca
