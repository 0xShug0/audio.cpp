#include "engine/community_models/ditto/session.h"
#include "engine/community_models/ditto/pipeline.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include <cmath>
#include <tuple>

namespace engine::community_models::ditto {
namespace {
RendererConfig renderer_config(const runtime::SessionOptions & options) {
    const char * default_renderer = "ggml";
#ifdef ENGINE_DITTO_ANE
    if (options.backend.type == core::BackendType::Metal) default_renderer = "ane";
#endif
    const auto plan = runtime::parse_exec_plan(
        options.options, "ditto.exec_plan",
        {{"renderer",
          default_renderer,
          {{"ggml", {options.backend.type}, {}, {}, {}}, {"cudnn", {core::BackendType::Cuda}, {}, {}, {}},
           {"ane", {core::BackendType::Metal}, {}, {}, {}}}}});
    const auto & renderer = plan.at("renderer");
    RendererConfig selection;
    auto & config = selection.ggml;
    selection.ane = renderer.impl == "ane";
    config.implicit_gemm = options.backend.type == core::BackendType::Metal;
#ifndef GGML_USE_MUSA
    if (renderer.impl == "ggml" && options.backend.type == core::BackendType::Cuda) {
        config.implicit_gemm = runtime::parse_bool_option(
            runtime::find_option(options.options, {"ditto.renderer_implicit_gemm"}).value_or("true"),
            "ditto.renderer_implicit_gemm");
    }
#endif
    config.cudnn = renderer.impl == "cudnn";
    if (renderer.backend && *renderer.backend != options.backend.type)
        throw runtime::InvalidRequestError("DITTO renderer must use the session backend");
    if (config.cudnn && options.backend.type != core::BackendType::Cuda)
        throw runtime::InvalidRequestError("DITTO cuDNN renderer requires a CUDA session");
    if (config.cudnn) {
        config.f16_activations = true;
        config.weight_type = assets::TensorStorageType::F16;
    }
    return selection;
}
class Session final : public runtime::RuntimeSessionBase,
                      public runtime::IOfflineVoiceTaskSession,
                      public runtime::IStreamingVoiceTaskSession {
    public:
    Session(runtime::TaskSpec task, runtime::SessionOptions options, std::shared_ptr<const ModelAssets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), contract_(std::move(contract)),
          pipeline_(execution_context(), assets, renderer_config(options)),
          default_steps_(static_cast<int>(io::json::require_i64(assets->config, "sampling_steps"))) {
        runtime::validate_spec_backed_session_options(options, *contract_, "ditto", "DITTO");
        if (task.task != runtime::VoiceTaskKind::AudioGeneration)
            throw runtime::InvalidRequestError("DITTO supports portrait video generation through the gen task");
        mark_prepared();
    }
    std::string family() const override {
        return "ditto";
    }
    runtime::VoiceTaskKind task_kind() const override {
        return task_.task;
    }
    runtime::RunMode run_mode() const override {
        return task_.mode;
    }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "DITTO");
        mark_prepared();
    }
    runtime::StreamingPolicy streaming_policy() const override {
        return {runtime::StreamingInputKind::AudioChunks, runtime::StreamingOutputKind::FinalResult, 16000, 1.};
    }
    void set_stream_event_sink(runtime::StreamEventCallback sink) override {
        sink_ = std::move(sink);
    }
    void start_stream(const runtime::TaskRequest & request) override {
        begin(request);
        pipeline_.begin_stream(portrait_, options_);
    }
    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk & chunk) override {
        if (!active_)
            throw std::logic_error("DITTO stream is not active");
        if (chunk.sample_rate != 16000 || chunk.channels != 1)
            throw runtime::InvalidRequestError("DITTO streaming input must be mono 16 kHz PCM");
        received_ += chunk.samples.size();
        pipeline_.push_audio(chunk.samples, false, [&](VideoFrame f) { publish(std::move(f)); });
        runtime::StreamEvent event;
        event.output_artifacts = std::move(pending_);
        pending_.clear();
        return event;
    }
    runtime::TaskResult finalize() override {
        if (!active_ || !received_)
            throw runtime::InvalidRequestError("DITTO requires a non-empty audio stream");
        pipeline_.push_audio({}, true, [&](VideoFrame f) { publish(std::move(f)); });
        active_ = false;
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started_));
        runtime::TaskResult result;
        result.output_artifacts = std::move(pending_);
        pending_.clear();
        return result;
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        if (!request.audio_input || request.audio_input->samples.empty())
            throw runtime::InvalidRequestError("DITTO requires driving speech audio");
        begin(request);
        const auto & input = *request.audio_input;
        const auto mono = audio::mixdown_interleaved_to_mono_average(input.samples, input.channels);
        audio::SoxrResampleOptions resampling;
        resampling.profile = audio::SoxrResampleProfile::ExplicitFloat32Runtime;
        resampling.output_length_policy = audio::SoxrOutputLengthPolicy::ExactExpected;
        resampling.output_padding = 64;
        resampling.require_full_input = true;
        resampling.reject_empty_output = true;
        resampling.warning_context = "ditto";
        const auto waveform = audio::resample_mono_soxr_or_sinc(mono, input.sample_rate, 16000, resampling);
        pipeline_.generate(portrait_, waveform, options_, [&](VideoFrame f) { publish(std::move(f)); });
        active_ = false;
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started_));
        runtime::TaskResult result;
        result.output_artifacts = std::move(pending_);
        pending_.clear();
        return result;
    }
    void reset() override {
        pipeline_.reset();
        pending_.clear();
        received_ = index_ = 0;
        active_ = false;
    }

    private:
    void begin(const runtime::TaskRequest & request) {
        require_prepared("DITTO run");
        started_ = std::chrono::steady_clock::now();
        pending_.clear();
        index_ = received_ = 0;
        active_ = false;
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "DITTO");
        options_ = GenerateOptions{};
        const auto steps = runtime::parse_int_option(request.options, {"num_inference_steps"}).value_or(default_steps_);
        if (steps < 1 || steps > 1000)
            throw runtime::InvalidRequestError("DITTO num_inference_steps must be between 1 and 1000");
        options_.steps = static_cast<int>(steps);
        options_.guidance_scale = runtime::parse_float_option(request.options, {"guidance_scale"}).value_or(2.f);
        if (!std::isfinite(options_.guidance_scale) || options_.guidance_scale < 0)
            throw runtime::InvalidRequestError("DITTO guidance_scale must be finite and nonnegative");
        options_.seed = static_cast<uint64_t>(runtime::parse_int_option(request.options, {"seed"}).value_or(0));
        const auto emotion = runtime::parse_int_option(request.options, {"emotion_id"});
        if (emotion) {
            if (*emotion < 0 || *emotion > 7)
                throw runtime::InvalidRequestError("DITTO emotion_id must be between 0 and 7");
            options_.emotion_id = static_cast<int>(*emotion);
        }
        const auto parse_bool = [&](const char * key, bool fallback) {
            const auto value = runtime::find_option(request.options, {key});
            return value ? runtime::parse_bool_option(*value, key) : fallback;
        };
        options_.relative_motion = parse_bool("relative_motion", true);
        if (runtime::find_option(request.options, {"drive_eyes"}))
            options_.drive_eyes = parse_bool("drive_eyes", false);
        const auto conditioning = runtime::find_option(request.options, {"conditioning"}).value_or("checkpoint");
        if (conditioning != "checkpoint" && conditioning != "source")
            throw runtime::InvalidRequestError("DITTO conditioning must be checkpoint or source");
        options_.source_conditioning = conditioning == "source";
        const auto fade_in = runtime::parse_float_option(request.options, {"fade_in_duration_sec"}).value_or(0.f);
        const auto fade_out = runtime::parse_float_option(request.options, {"fade_out_duration_sec"}).value_or(0.f);
        if (!std::isfinite(fade_in) || !std::isfinite(fade_out) || fade_in < 0 || fade_out < 0)
            throw runtime::InvalidRequestError("DITTO fade durations must be finite and nonnegative");
        options_.fade_in_frames = static_cast<size_t>(std::round(fade_in * 25.f));
        options_.fade_out_frames = static_cast<size_t>(std::round(fade_out * 25.f));
        const auto image = runtime::find_option(request.options, {"reference_image_file"});
        const auto video = runtime::find_option(request.options, {"reference_video_file"});
        if (image.has_value() == video.has_value())
            throw runtime::InvalidRequestError(
                "DITTO requires exactly one reference_image_file or reference_video_file");
        const std::filesystem::path path = video ? *video : *image;
        const auto crop_mode = runtime::find_option(request.options, {"crop_mode"}).value_or("auto");
        if (crop_mode != "auto" && crop_mode != "aligned")
            throw runtime::InvalidRequestError("DITTO crop_mode must be auto or aligned");
        const bool crop = crop_mode == "auto";
        const bool paste_back = parse_bool("paste_back", true);
        const auto key = std::make_tuple(path, std::filesystem::last_write_time(path), video.has_value(), crop,
                                         paste_back, options_.source_conditioning);
        if (!source_key_ || *source_key_ != key) {
            auto next =
                pipeline_.prepare_source(path, video.has_value(), crop, paste_back, options_.source_conditioning);
            portrait_ = std::move(next);
            source_key_ = key;
        }
        active_ = true;
    }
    void publish(VideoFrame frame) {
        const auto index = index_++;
        if (!index && task_.mode == runtime::RunMode::Streaming)
            debug::timing_log_scalar("ditto.stream.first_frame_ms", debug::elapsed_ms(started_));
        auto artifact = runtime::make_voice_artifact(runtime::ArtifactKind::Custom,
                                                     "ditto_video_" + std::to_string(index), std::move(frame.rgb),
                                                     {{"format", "rgb24"},
                                                      {"width", std::to_string(frame.width)},
                                                      {"height", std::to_string(frame.height)},
                                                      {"frames", "1"},
                                                      {"fps", "25"},
                                                      {"chunk_index", std::to_string(index)}});
        if (task_.mode == runtime::RunMode::Streaming && sink_) {
            runtime::StreamEvent event;
            event.output_artifacts.push_back(std::move(artifact));
            sink_(event);
        } else
            pending_.push_back(std::move(artifact));
    }
    runtime::TaskSpec task_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    Pipeline pipeline_;
    int default_steps_;
    GenerateOptions options_;
    std::shared_ptr<const PreparedSource> portrait_;
    using SourceKey = std::tuple<std::filesystem::path, std::filesystem::file_time_type, bool, bool, bool, bool>;
    std::optional<SourceKey> source_key_;
    std::vector<runtime::VoiceArtifact> pending_;
    runtime::StreamEventCallback sink_;
    size_t received_ = 0, index_ = 0;
    bool active_ = false;
    std::chrono::steady_clock::time_point started_;
};
} // namespace
std::shared_ptr<runtime::IVoiceModelLoader> make_ditto_loader() {
    runtime::SpecBackedVoiceModelConfig<ModelAssets> config;
    config.family = "ditto";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const ModelAssets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
} // namespace engine::community_models::ditto
