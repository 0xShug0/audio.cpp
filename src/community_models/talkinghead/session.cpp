#include "engine/community_models/talkinghead/session.h"
#include "engine/community_models/talkinghead/pipeline.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/streaming_resampler.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include <algorithm>
#include <cmath>
#include <tuple>

namespace engine::community_models::talkinghead {
namespace {
RendererConfig renderer_config(const runtime::SessionOptions & options, const io::json::Value & model) {
    const char * default_renderer = "ggml";
#ifdef ENGINE_TALKINGHEAD_CUDNN
    if (options.backend.type == core::BackendType::Cuda) default_renderer = "cudnn";
#endif
#ifdef ENGINE_HAVE_ANE
    if (options.backend.type == core::BackendType::Metal) default_renderer = "ane";
#endif
    const auto plan = runtime::parse_exec_plan(
        options.options, "talkinghead.exec_plan",
        {{"renderer",
          default_renderer,
          {{"ggml", {options.backend.type}, {}, {}, {}}, {"cudnn", {core::BackendType::Cuda}, {}, {}, {}},
           {"ane", {core::BackendType::Metal}, {}, {}, {}}}}});
    const auto & renderer = plan.at("renderer");
    RendererConfig result;
    auto & config = result.ggml;
    result.ane = renderer.impl == "ane";
    config.cudnn = renderer.impl == "cudnn";
    config.implicit_gemm = options.backend.type == core::BackendType::Metal;
    config.hourglass_blocks = static_cast<int>(io::json::require_i64(model, "hourglass_blocks"));
    config.motion_down = static_cast<int>(io::json::require_i64(model, "motion_down"));
    if (renderer.backend && *renderer.backend != options.backend.type)
        throw runtime::InvalidRequestError("TalkingHead renderer must use the session backend");
    if (config.cudnn && options.backend.type != core::BackendType::Cuda)
        throw runtime::InvalidRequestError("TalkingHead cuDNN renderer requires a CUDA session");
    if (config.cudnn) {
        config.f16_activations = true;
        config.weight_type = assets::TensorStorageType::F16;
    }
    if (result.ane) {
#ifndef ENGINE_HAVE_ANE
        throw runtime::InvalidRequestError("TalkingHead ANE renderer requires ENGINE_ENABLE_ANE=ON");
#endif
        if (options.backend.type != core::BackendType::Metal)
            throw runtime::InvalidRequestError("TalkingHead ANE renderer requires a Metal session");
        if (config.motion_down < 1 || 64 % config.motion_down || 64 / config.motion_down < 2 ||
            config.hourglass_blocks < 1 || config.hourglass_blocks > 6 ||
            (64 / config.motion_down) % (1 << config.hourglass_blocks))
            throw runtime::InvalidRequestError("TalkingHead ANE motion dimensions mismatch");
    }
    debug::trace_log_scalar("talkinghead.renderer.impl", renderer.impl);
    return result;
}
class Session final : public runtime::RuntimeSessionBase,
                      public runtime::IOfflineVoiceTaskSession,
                      public runtime::IStreamingVoiceTaskSession {
    public:
    Session(runtime::TaskSpec task, runtime::SessionOptions options, std::shared_ptr<const ModelAssets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), contract_(std::move(contract)),
          pipeline_(execution_context(), assets, renderer_config(options, assets->config)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "talkinghead", "TalkingHead");
        if (task.task != runtime::VoiceTaskKind::AudioGeneration)
            throw runtime::InvalidRequestError("TalkingHead supports portrait video generation through the gen task");
        mark_prepared();
    }
    std::string family() const override {
        return "talkinghead";
    }
    runtime::VoiceTaskKind task_kind() const override {
        return task_.task;
    }
    runtime::RunMode run_mode() const override {
        return task_.mode;
    }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "TalkingHead");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        if (!request.audio_input || request.audio_input->samples.empty())
            throw runtime::InvalidRequestError("TalkingHead requires driving speech audio");
        begin(request);
        const auto waveform = driving_audio(request);
        pipeline_.generate(portrait_, waveform, options_, [&](VideoFrame frame) {
            pending_.push_back(frame_artifact(std::move(frame)));
        });
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started_));
        runtime::TaskResult result;
        result.output_artifacts = std::move(pending_);
        pending_.clear();
        return result;
    }

    runtime::StreamingPolicy streaming_policy() const override {
        return {runtime::StreamingInputKind::AudioChunks, runtime::StreamingOutputKind::FinalResult, 1600, .1};
    }
    void start_stream(const runtime::TaskRequest & request) override {
        reset();
        begin(request);
        pipeline_.start_audio_stream(portrait_, options_);
        streaming_ = true;
    }
    void set_stream_event_sink(runtime::StreamEventCallback sink) override {
        sink_ = std::move(sink);
    }
    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk & chunk) override {
        if (!streaming_) throw std::logic_error("TalkingHead stream has not started");
        try {
            if (chunk.sample_rate <= 0 || chunk.channels <= 0 || chunk.samples.size() % chunk.channels != 0)
                throw runtime::InvalidRequestError("TalkingHead audio chunks require a valid sample rate and complete interleaved frames");
            if (!resampler_) {
                source_rate_ = chunk.sample_rate;
                source_channels_ = chunk.channels;
                resampler_ = std::make_unique<audio::StreamingSoxrResampler>(source_rate_, 16000);
            } else if (chunk.sample_rate != source_rate_ || chunk.channels != source_channels_)
                throw runtime::InvalidRequestError("TalkingHead audio format cannot change within a stream");
            const auto mono = audio::mixdown_interleaved_to_mono_average(chunk.samples, chunk.channels);
            input_frames_ += mono.size();
            const auto normalized = resampler_->process(mono);
            normalized_samples_ += normalized.size();
            return publish_audio(normalized, false);
        } catch (...) {
            reset();
            throw;
        }
    }
    runtime::TaskResult finalize() override {
        if (!streaming_ || !resampler_) throw std::logic_error("TalkingHead finalize requires audio input");
        try {
            auto tail = resampler_->process({}, true);
            // Match the existing offline ExactExpected duration policy. SOXR's
            // natural rounded length can otherwise lose the last video frame.
            const size_t expected = static_cast<size_t>(std::ceil(double(input_frames_) * 16000 / source_rate_));
            if (normalized_samples_ > expected)
                throw std::runtime_error("TalkingHead resampler exceeded the input duration before EOF");
            tail.resize(expected - normalized_samples_, 0.f);
            auto event = publish_audio(tail, true);
            runtime::TaskResult result;
            result.output_artifacts = std::move(event.output_artifacts);
            debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started_));
            reset();
            return result;
        } catch (...) {
            reset();
            throw;
        }
    }
    void reset() override {
        pipeline_.reset();
        resampler_.reset();
        input_frames_ = normalized_samples_ = 0;
        pending_.clear();
        streaming_ = false;
    }

    private:
    runtime::StreamEvent publish_audio(const std::vector<float> & audio, bool final) {
        runtime::StreamEvent collected;
        pipeline_.push_audio(audio, final, [&](VideoFrame frame) {
            auto artifact = frame_artifact(std::move(frame));
            if (sink_) {
                runtime::StreamEvent event;
                event.output_artifacts.push_back(std::move(artifact));
                sink_(event);
            } else collected.output_artifacts.push_back(std::move(artifact));
        });
        return collected;
    }
    std::vector<float> driving_audio(const runtime::TaskRequest & request) {
        const auto & input = *request.audio_input;
        const auto mono = audio::mixdown_interleaved_to_mono_average(input.samples, input.channels);
        audio::SoxrResampleOptions resampling;
        resampling.profile = audio::SoxrResampleProfile::ExplicitFloat32Runtime;
        resampling.output_length_policy = audio::SoxrOutputLengthPolicy::ExactExpected;
        resampling.output_padding = 64;
        resampling.require_full_input = true;
        resampling.reject_empty_output = true;
        resampling.warning_context = "talkinghead";
        return audio::resample_mono_soxr_or_sinc(mono, input.sample_rate, 16000, resampling);
    }
    void begin(const runtime::TaskRequest & request) {
        require_prepared("TalkingHead run");
        started_ = std::chrono::steady_clock::now();
        pending_.clear();
        index_ = 0;
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "TalkingHead");
        options_ = GenerateOptions{};
        options_.head_motion = runtime::parse_float_option(request.options, {"head_motion"});
        if (options_.head_motion && (!std::isfinite(*options_.head_motion) || *options_.head_motion < 0))
            throw runtime::InvalidRequestError("TalkingHead head_motion must be finite and nonnegative");
        options_.seed = static_cast<uint64_t>(runtime::parse_int_option(request.options, {"seed"}).value_or(1));
        if (const auto gestures = runtime::find_option(request.options, {"gestures"})) {
            if (*gestures == "auto") options_.automatic_gestures = true;
            else {
                constexpr std::array<const char *, 7> types{
                    "nod", "double_nod", "shake", "tilt", "look_left", "look_right", "look_up"};
                const auto script = io::json::parse(*gestures);
                for (const auto & item : script.as_array()) {
                    Gesture gesture;
                    gesture.time_sec = item.require("t").as_number();
                    gesture.type = item.require("type").as_string();
                    if (std::find(types.begin(), types.end(), gesture.type) == types.end())
                        throw runtime::InvalidRequestError("TalkingHead received an unsupported gesture type");
                    if (const auto * value = item.find("dur")) gesture.duration_sec = value->as_number();
                    if (const auto * value = item.find("amp")) gesture.amplitude = value->as_number();
                    if (!std::isfinite(gesture.time_sec) || !std::isfinite(gesture.duration_sec) ||
                        !std::isfinite(gesture.amplitude))
                        throw runtime::InvalidRequestError("TalkingHead gesture values must be finite");
                    options_.gestures.push_back(std::move(gesture));
                }
            }
        }
        const auto emotion = runtime::find_option(request.options, {"emotion"});
        if (emotion) {
            constexpr std::array<const char *, 8> emotions{
                "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "contempt"};
            const auto found = std::find(emotions.begin(), emotions.end(), *emotion);
            if (found == emotions.end())
                throw runtime::InvalidRequestError("TalkingHead received an unsupported emotion");
            options_.emotion_id = static_cast<int>(found - emotions.begin());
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
            throw runtime::InvalidRequestError("TalkingHead conditioning must be checkpoint or source");
        options_.source_conditioning = conditioning == "source";
        const auto fade_in = runtime::parse_float_option(request.options, {"fade_in_duration_sec"}).value_or(0.f);
        const auto fade_out = runtime::parse_float_option(request.options, {"fade_out_duration_sec"}).value_or(0.f);
        if (!std::isfinite(fade_in) || !std::isfinite(fade_out) || fade_in < 0 || fade_out < 0)
            throw runtime::InvalidRequestError("TalkingHead fade durations must be finite and nonnegative");
        options_.fade_in_frames = static_cast<size_t>(std::round(fade_in * 25.f));
        options_.fade_out_frames = static_cast<size_t>(std::round(fade_out * 25.f));
        const auto image = runtime::find_option(request.options, {"reference_image_file"});
        const auto video = runtime::find_option(request.options, {"reference_video_file"});
        if (image.has_value() == video.has_value())
            throw runtime::InvalidRequestError(
                "TalkingHead requires exactly one reference_image_file or reference_video_file");
        const std::filesystem::path path = video ? *video : *image;
        const auto crop_mode = runtime::find_option(request.options, {"crop_mode"}).value_or("auto");
        if (crop_mode != "auto" && crop_mode != "aligned")
            throw runtime::InvalidRequestError("TalkingHead crop_mode must be auto or aligned");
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
    }
    runtime::VoiceArtifact frame_artifact(VideoFrame frame) {
        const auto index = index_++;
        if (index == 0)
            debug::log_message(debug::LogLevel::Info, "talkinghead",
                "RGB output: " + std::to_string(frame.width) + "x" + std::to_string(frame.height) + ", 25 fps");
        auto number = std::to_string(index);
        number.insert(number.begin(), number.size() < 6 ? 6 - number.size() : 0, '0');
        return runtime::make_voice_artifact(runtime::ArtifactKind::Custom,
                                                     "talkinghead_video_" + number, std::move(frame.rgb),
                                                     {{"format", "rgb24"}, {"extension", "rgb"},
                                                      {"mime", "application/octet-stream"},
                                                      {"width", std::to_string(frame.width)},
                                                      {"height", std::to_string(frame.height)},
                                                      {"frames", "1"},
                                                      {"fps", "25"},
                                                      {"chunk_index", std::to_string(index)}});
    }
    runtime::TaskSpec task_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    Pipeline pipeline_;
    GenerateOptions options_;
    std::shared_ptr<const PreparedSource> portrait_;
    using SourceKey = std::tuple<std::filesystem::path, std::filesystem::file_time_type, bool, bool, bool, bool>;
    std::optional<SourceKey> source_key_;
    std::vector<runtime::VoiceArtifact> pending_;
    std::unique_ptr<audio::StreamingSoxrResampler> resampler_;
    runtime::StreamEventCallback sink_;
    int source_rate_ = 0, source_channels_ = 0;
    size_t input_frames_ = 0, normalized_samples_ = 0;
    bool streaming_ = false;
    size_t index_ = 0;
    std::chrono::steady_clock::time_point started_;
};
} // namespace
std::shared_ptr<runtime::IVoiceModelLoader> make_talkinghead_loader() {
    runtime::SpecBackedVoiceModelConfig<ModelAssets> config;
    config.family = "talkinghead";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const ModelAssets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
} // namespace engine::community_models::talkinghead
