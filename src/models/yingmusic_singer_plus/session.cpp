#include "engine/models/yingmusic_singer_plus/session.h"
#include "engine/models/yingmusic_singer_plus/assets.h"
#include "engine/models/yingmusic_singer_plus/pipeline.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/debug/profiler.h"

namespace engine::models::yingmusic_singer_plus {
namespace {
class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    Session(const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const SingerAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "yingmusic_singer_plus", "YingMusic-Singer-Plus");
        if (task.task != runtime::VoiceTaskKind::AudioGeneration || task.mode != runtime::RunMode::Offline)
            throw runtime::InvalidRequestError("YingMusic-Singer-Plus requires offline music generation");
        pipeline_ = std::make_unique<SingerPipeline>(assets_->weights,
            assets_->resources.require_file("phone_vocabulary"), execution_context(), assets::TensorStorageType::Native,
            runtime::find_option(options.options, {"yingmusic_singer_plus.espeak_library_path"}).value_or(""),
            runtime::find_option(options.options, {"yingmusic_singer_plus.espeak_data_path"}).value_or(""));
    }
    std::string family() const override { return "yingmusic_singer_plus"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest &) override { mark_prepared(); }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("YingMusic-Singer-Plus run");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "YingMusic-Singer-Plus");
        if (!request.audio_input || !request.text_input || !request.voice ||
            !request.voice->speaker || !request.voice->speaker->audio)
            throw runtime::InvalidRequestError("YingMusic requires melody audio, target lyrics and reference voice audio");
        const auto reference_text = runtime::find_option(request.options, {"reference_text"}).value_or("");
        GenerationOptions options;
        options.steps = runtime::parse_i64_option(request.options, {"num_inference_steps"}).value_or(32);
        options.guidance_scale = runtime::parse_finite_float_option(request.options, {"guidance_scale"}).value_or(3);
        options.timestep_shift = runtime::parse_positive_finite_float_option(request.options, {"timestep_shift"}).value_or(0.5f);
        options.reference_silence_sec = runtime::parse_finite_float_option(request.options, {"reference_silence_sec"}).value_or(0.5f);
        options.seed = runtime::parse_u32_option(request.options, {"seed"}).value_or(666);
        options.lyric_alignment = runtime::find_option(request.options, {"lyric_alignment"}).value_or("sentence_level");
        options.audio_chunk_duration_sec = runtime::parse_positive_finite_float_option(request.options, {"audio_chunk_duration_sec"}).value_or(15);
        for (const auto & artifact : request.input_artifacts) {
            if (artifact.id != "lyrics") continue;
            if (artifact.kind != runtime::ArtifactKind::TranscriptAlignment || !options.lyric_segments.empty())
                throw runtime::InvalidRequestError("YingMusic requires one lyrics TranscriptAlignment artifact");
            const auto alignment = io::json::parse(std::string_view(
                reinterpret_cast<const char *>(artifact.payload.data()), artifact.payload.size()));
            if (alignment.require("sample_rate").as_i64() != request.audio_input->sample_rate)
                throw runtime::InvalidRequestError("YingMusic lyric alignment sample_rate must match melody audio");
            for (const auto & line : alignment.require("segments").as_array()) {
                const auto index = line.find("line") ? line.require("line").as_i64() : int64_t(options.lyric_segments.size());
                options.lyric_segments.push_back({{line.require("start_sample").as_i64(), line.require("end_sample").as_i64()},
                    index, line.require("text").as_string()});
            }
            if (options.lyric_segments.empty()) throw runtime::InvalidRequestError("YingMusic lyrics alignment has no segments");
        }
        if (runtime::find_option(request.options, {"audio_chunk_duration_sec"}) && options.lyric_segments.empty())
            throw runtime::InvalidRequestError("YingMusic audio_chunk_duration_sec requires a lyrics alignment artifact");
        debug::timing_log_scalar("yingmusic_singer_plus.seed", options.seed);
        runtime::TaskResult result;
        result.audio_output = pipeline_->generate(*request.voice->speaker->audio, *request.audio_input,
            reference_text, request.text_input->text, options);
        return result;
    }
private:
    runtime::TaskSpec task_;
    std::shared_ptr<const SingerAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<SingerPipeline> pipeline_;
};
}
std::shared_ptr<runtime::IVoiceModelLoader> make_yingmusic_singer_plus_loader() {
    runtime::SpecBackedVoiceModelConfig<SingerAssets> config;
    config.family = "yingmusic_singer_plus";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const SingerAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
}
