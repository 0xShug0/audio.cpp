#include "engine/community_models/musicgen/pipeline.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <chrono>

namespace engine::community_models::musicgen {
namespace {

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    Session(const runtime::TaskSpec & task, const runtime::SessionOptions & options,
            std::shared_ptr<const MusicGenAssets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "musicgen", "MusicGen Small");
        if (task.task != runtime::VoiceTaskKind::AudioGeneration || task.mode != runtime::RunMode::Offline)
            throw runtime::InvalidRequestError("MusicGen Small supports offline text-to-music generation");
        pipeline_ = std::make_unique<MusicGenPipeline>(std::move(assets), execution_context(),
            assets::parse_tensor_storage_type(runtime::find_option(options.options,
                {"musicgen.weight_type", "weight_type"}).value_or("native")));
    }
    std::string family() const override { return "musicgen"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest &) override { mark_prepared(); }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("MusicGen run");
        try {
            runtime::validate_spec_backed_request_options(request.options, request.option_arrays,
                *contract_, "MusicGen Small");
        } catch (const std::runtime_error & error) {
            throw runtime::InvalidRequestError(error.what());
        }
        GenerationOptions options;
        options.duration_sec = runtime::parse_finite_float_option(request.options, {"duration_sec"}).value_or(10);
        options.guidance_scale = runtime::parse_finite_float_option(request.options, {"guidance_scale"})
            .value_or(3.0f);
        options.temperature = runtime::parse_finite_float_option(request.options, {"temperature"}).value_or(1.0f);
        options.top_k = runtime::parse_i64_option(request.options, {"top_k"}).value_or(250);
        const auto seed = runtime::parse_i64_option(request.options, {"seed"}).value_or(42);
        if (options.duration_sec < 0.1f || options.duration_sec > 30 || options.guidance_scale < 0 ||
            options.temperature < 0 || options.top_k < 0 || seed < 0)
            throw runtime::InvalidRequestError(
                "MusicGen requires duration_sec in [0.1,30], guidance_scale>=0, temperature>=0, top_k>=0 and seed>=0");
        options.seed = static_cast<uint64_t>(seed);
        debug::timing_log_scalar("musicgen.seed", static_cast<double>(options.seed));
        const auto started = std::chrono::steady_clock::now();
        runtime::TaskResult result;
        // An absent or empty prompt is the unguided (null-conditioning) path, matching
        // AudioCraft's treatment of an empty description.
        result.audio_output = pipeline_->generate(request.text_input ? request.text_input->text : "", options);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return result;
    }
private:
    runtime::TaskSpec task_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<MusicGenPipeline> pipeline_;
};

} // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_musicgen_loader() {
    runtime::SpecBackedVoiceModelConfig<MusicGenAssets> config;
    config.family = "musicgen";
    config.load_assets = load_musicgen_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const MusicGenAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

} // namespace engine::community_models::musicgen
