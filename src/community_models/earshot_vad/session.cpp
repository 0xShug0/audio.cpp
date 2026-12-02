// The loader and session both Earshot families share. Each family's network,
// weights and segmenter are its own; the route table below picks them.

#include "engine/community_models/earshot_vad/session.h"

#include "engine/community_models/earshot_vad/earshot2.h"
#include "engine/community_models/earshot_vad/routing.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/runtime/model_routing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace engine::community_models::earshot_vad {
namespace {

// What the session needs from one network.
struct Earshot1 {
    using Weights = EarshotWeights;
    using Detector = EarshotDetector;
    using Segmenter = EarshotSegmenter;
    static constexpr auto load = &load_earshot_weights_cached;
    static constexpr auto score = &score_earshot_frames;
    static constexpr auto segment = &segment_earshot_scores;
};

struct Earshot2 {
    using Weights = v2::EarshotWeights;
    using Detector = v2::EarshotDetector;
    using Segmenter = v2::EarshotSegmenter;
    static constexpr auto load = &v2::load_earshot_weights_cached;
    static constexpr auto score = &v2::score_earshot_frames;
    static constexpr auto segment = &v2::segment_earshot_scores;
};

runtime::CapabilitySet earshot_capabilities() {
    runtime::CapabilitySet out;
    out.supported_tasks = {
        {runtime::VoiceTaskKind::Vad, {runtime::RunMode::Offline, runtime::RunMode::Streaming}},
    };
    out.supports_timestamps = true;
    return out;
}

runtime::ModelMetadata earshot_metadata(const EarshotImplementation & impl) {
    runtime::ModelMetadata metadata;
    metadata.family = impl.family.name;
    metadata.variant = "16k";
    metadata.description = impl.description;
    metadata.weight_candidates = {impl.family.weight_file};
    return metadata;
}

[[noreturn]] void fail(const EarshotImplementation & impl, const std::string & what) {
    throw std::runtime_error(std::string(impl.family.label) + " " + what);
}

int64_t to_input_sample(int64_t sample_16k, int input_rate) {
    if (input_rate == kSampleRate) {
        return sample_16k;
    }
    return static_cast<int64_t>(std::llround(static_cast<double>(sample_16k) * input_rate / kSampleRate));
}

runtime::SpeechSegment make_segment(int64_t start, int64_t end, float confidence) {
    runtime::SpeechSegment segment;
    segment.span = {start, std::max(start, end)};
    segment.confidence = confidence;
    return segment;
}

template <class Net>
class EarshotVADSession final
    : public runtime::IOfflineVoiceTaskSession
    , public runtime::IStreamingVoiceTaskSession {
public:
    EarshotVADSession(const EarshotImplementation & impl, runtime::TaskSpec task, const runtime::SessionOptions & options,
                      std::shared_ptr<const typename Net::Weights> weights)
        : impl_(impl),
          timing_prefix_(impl.family.name),
          task_(std::move(task)),
          threads_(std::max(1, options.backend.threads)),
          default_config_(earshot_config_from_options(impl.family, options.options)),
          stream_config_(default_config_),
          isa_(earshot_isa_from_options(impl.family, options.options)),
          weights_(std::move(weights)),
          detector_(weights_, isa_),
          segmenter_(default_config_) {
        if (task_.task != runtime::VoiceTaskKind::Vad) {
            fail(impl_, "only supports VoiceTaskKind::Vad");
        }
    }

    std::string family() const override { return impl_.family.name; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }

    void prepare(const runtime::SessionPreparationRequest & request) override {
        (void)earshot_config_from_options(impl_.family, request.options, &default_config_);
        prepared_ = true;
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("run()");
        if (task_.mode != runtime::RunMode::Offline) {
            fail(impl_, "offline run called on non-offline session");
        }
        if (!request.audio_input.has_value()) {
            fail(impl_, "offline run requires audio_input");
        }
        const auto & audio = *request.audio_input;
        if (audio.sample_rate <= 0 || audio.channels <= 0) {
            fail(impl_, "requires a positive sample rate and channel count");
        }
        if (audio.samples.size() % static_cast<size_t>(audio.channels) != 0) {
            fail(impl_, "input size is not divisible by channel count");
        }
        const auto config = earshot_config_from_options(impl_.family, request.options, &default_config_);
        const auto started = std::chrono::steady_clock::now();

        std::vector<float> converted;
        const std::vector<float> * mono = &audio.samples;
        if (audio.sample_rate != kSampleRate || audio.channels != 1) {
            converted = audio::convert_interleaved_audio_to_mono_linear_resampled(
                audio.samples, audio.sample_rate, audio.channels, kSampleRate);
            mono = &converted;
        }
        const int64_t input_frames = static_cast<int64_t>(audio.samples.size()) / audio.channels;
        const int64_t length = static_cast<int64_t>(mono->size());

        const auto scores = Net::score(weights_, mono->data(), length, threads_, isa_);
        debug::timing_log_scalar(timing_prefix_ + ".offline.score_ms", debug::elapsed_ms(started));
        const auto segments = Net::segment(scores, config);

        runtime::TaskResult result;
        result.speech_segments.reserve(segments.size());
        const int64_t scored_frames = static_cast<int64_t>(scores.size());
        for (const auto & segment : segments) {
            const int64_t start = segment.start_frame * kFrameSize;
            // A segment still open at the end also covers the unscored tail samples.
            const int64_t end = segment.end_frame >= scored_frames ? length : segment.end_frame * kFrameSize;
            result.speech_segments.push_back(make_segment(
                std::min(input_frames, to_input_sample(start, audio.sample_rate)),
                std::min(input_frames, to_input_sample(end, audio.sample_rate)),
                segment.confidence));
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return result;
    }

    runtime::StreamingPolicy streaming_policy() const override {
        runtime::StreamingPolicy policy;
        policy.input = runtime::StreamingInputKind::AudioChunks;
        policy.output = runtime::StreamingOutputKind::FinalResult;
        policy.preferred_audio_chunk_samples = kFrameSize;
        return policy;
    }

    void start_stream(const runtime::TaskRequest & request) override {
        require_prepared("start_stream()");
        stream_config_ = earshot_config_from_options(impl_.family, request.options, &default_config_);
        reset_stream();
        debug::timing_log_scalar(timing_prefix_ + ".kernel", std::string_view(detector_.kernel_name()));
    }

    void reset() override {
        require_prepared("reset()");
        reset_stream();
    }

    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk & chunk) override {
        require_prepared("process_audio_chunk()");
        if (task_.mode != runtime::RunMode::Streaming) {
            fail(impl_, "process_audio_chunk called on non-streaming session");
        }
        if (chunk.sample_rate != kSampleRate) {
            fail(impl_, "streaming requires 16000 Hz audio chunks");
        }
        if (chunk.channels != 1) {
            fail(impl_, "streaming requires mono audio chunks");
        }
        if (!stream_started_) {
            stream_origin_ = chunk.start_sample;
            stream_started_ = true;
        } else if (chunk.start_sample != stream_origin_ + received_) {
            fail(impl_, "streaming chunks must be contiguous");
        }
        const auto started = std::chrono::steady_clock::now();
        received_ += static_cast<int64_t>(chunk.samples.size());

        runtime::StreamEvent event;
        const float * data = chunk.samples.data();
        const size_t size = chunk.samples.size();
        const size_t frame = static_cast<size_t>(kFrameSize);
        size_t used = 0;
        if (!pending_.empty()) {
            // Complete the partial frame left by the previous chunk.
            used = std::min(size, frame - pending_.size());
            pending_.insert(pending_.end(), data, data + used);
            if (pending_.size() == frame) {
                push_frame(event, pending_.data());
                pending_.clear();
            }
        }
        for (; used + frame <= size; used += frame) {
            push_frame(event, data + used);
        }
        pending_.insert(pending_.end(), data + used, data + size);
        debug::timing_log_scalar(chunk_timing_key_, debug::elapsed_ms(started));
        return event;
    }

    runtime::TaskResult finalize() override {
        require_prepared("finalize()");
        if (task_.mode != runtime::RunMode::Streaming) {
            fail(impl_, "finalize called on non-streaming session");
        }
        runtime::TaskResult result;
        result.speech_segments = streamed_segments_;
        if (const auto last = segmenter_.finish()) {
            result.speech_segments.push_back(
                make_segment(stream_origin_ + last->start_frame * kFrameSize, stream_origin_ + received_, last->confidence));
        }
        return result;
    }

private:
    void require_prepared(const char * operation) const {
        if (!prepared_) {
            fail(impl_, std::string(operation) + " called before prepare()");
        }
    }

    void reset_stream() {
        detector_.reset();
        segmenter_ = typename Net::Segmenter(stream_config_);
        pending_.clear();
        pending_.reserve(kFrameSize);
        streamed_segments_.clear();
        stream_started_ = false;
        stream_origin_ = 0;
        received_ = 0;
    }

    void push_frame(runtime::StreamEvent & event, const float * samples) {
        const float score = detector_.predict(samples);
        const auto update = segmenter_.push(score);
        if (update.started_frame) {
            event.voice_activity.push_back({
                runtime::VoiceActivityEvent::Kind::SpeechStart,
                stream_origin_ + *update.started_frame * kFrameSize,
                score,
                std::nullopt,
            });
        }
        if (update.finished) {
            const auto segment = make_segment(
                stream_origin_ + update.finished->start_frame * kFrameSize,
                stream_origin_ + update.finished->end_frame * kFrameSize,
                update.finished->confidence);
            streamed_segments_.push_back(segment);
            event.voice_activity.push_back({
                runtime::VoiceActivityEvent::Kind::SpeechEnd,
                segment.span.end_sample,
                score,
                segment,
            });
        }
    }

    const EarshotImplementation & impl_;
    const std::string timing_prefix_;
    const std::string chunk_timing_key_ = timing_prefix_ + ".streaming.chunk_ms";
    runtime::TaskSpec task_;
    int threads_ = 1;
    EarshotSegmenterConfig default_config_;
    EarshotSegmenterConfig stream_config_;
    EarshotIsa isa_;  // resolved per session from <family>.exec_plan
    std::shared_ptr<const typename Net::Weights> weights_;
    typename Net::Detector detector_;
    typename Net::Segmenter segmenter_;
    std::vector<float> pending_;
    std::vector<runtime::SpeechSegment> streamed_segments_;
    bool prepared_ = false;
    bool stream_started_ = false;
    int64_t stream_origin_ = 0;
    int64_t received_ = 0;
};

template <class Net>
class EarshotVADLoadedModel final : public runtime::ILoadedVoiceModel {
public:
    EarshotVADLoadedModel(const EarshotImplementation & impl, std::shared_ptr<const typename Net::Weights> weights)
        : impl_(impl),
          metadata_(earshot_metadata(impl)),
          capabilities_(earshot_capabilities()),
          weights_(std::move(weights)) {}

    const runtime::ModelMetadata & metadata() const noexcept override { return metadata_; }
    const runtime::CapabilitySet & capabilities() const noexcept override { return capabilities_; }

    std::unique_ptr<runtime::IVoiceTaskSession> create_task_session(
        const runtime::TaskSpec & task,
        const runtime::SessionOptions & options) const override {
        return std::make_unique<EarshotVADSession<Net>>(impl_, task, options, weights_);
    }

private:
    const EarshotImplementation & impl_;
    runtime::ModelMetadata metadata_;
    runtime::CapabilitySet capabilities_;
    std::shared_ptr<const typename Net::Weights> weights_;
};

template <class Net>
std::unique_ptr<runtime::ILoadedVoiceModel> load_model(
    const EarshotImplementation & impl, const std::filesystem::path & checkpoint_path) {
    return std::make_unique<EarshotVADLoadedModel<Net>>(impl, Net::load(checkpoint_path));
}

// Implementation registrations
const EarshotImplementation kEarshotImplementation{
    kFamily, "earshot", "Earshot VAD (native C++ port), 16 kHz, 16 ms frames.", load_model<Earshot1>};
const EarshotImplementation kEarshot2Implementation{
    v2::kFamily, "earshot2", "Earshot 2 VAD (native C++ port of Earshot 2.0.0), 16 kHz, 16 ms frames.",
    load_model<Earshot2>};

const runtime::ModelRouteEntry<std::string_view, EarshotImplementation> entries[] = {
    {"earshot_vad", &kEarshotImplementation},
    {"earshot2_vad", &kEarshot2Implementation},
};
const runtime::ModelRouteTable<std::string_view, EarshotImplementation> table("Earshot implementation family", entries);

std::vector<runtime::NamedAsset> discover_weight_assets(
    const EarshotImplementation & impl, const runtime::ModelLoadRequest & request) {
    if (engine::io::is_existing_file(request.model_path)) {
        return {{"default", std::filesystem::weakly_canonical(request.model_path)}};
    }
    return runtime::discover_named_assets(
        std::filesystem::weakly_canonical(request.model_path), {impl.family.weight_file});
}

class EarshotVADLoader final : public runtime::IVoiceModelLoader {
public:
    explicit EarshotVADLoader(const EarshotImplementation & impl) : impl_(impl) {}

    std::string family() const override { return impl_.family.name; }
    std::vector<std::string> family_aliases() const override { return {impl_.alias}; }
    runtime::CapabilitySet advertised_capabilities() const override { return earshot_capabilities(); }

    bool can_load(const runtime::ModelLoadRequest & request) const override {
        if (request.family_hint.has_value() && *request.family_hint != family() && *request.family_hint != impl_.alias) {
            return false;
        }
        try {
            const auto assets = resolve_earshot_assets(impl_.family, request.model_path);
            // Without a family hint, only claim files carrying this family's weight name.
            return request.family_hint.has_value() || assets.checkpoint_path.filename() == impl_.family.weight_file;
        } catch (...) {
            return false;
        }
    }

    runtime::ModelInspection inspect(const runtime::ModelLoadRequest & request) const override {
        require_no_config(request);
        const auto assets = resolve_earshot_assets(impl_.family, request.model_path);
        runtime::ModelInspection inspection;
        inspection.model_root = assets.model_root;
        inspection.metadata = earshot_metadata(impl_);
        inspection.capabilities = earshot_capabilities();
        inspection.discovered_weights = discover_weight_assets(impl_, request);
        return inspection;
    }

    std::unique_ptr<runtime::ILoadedVoiceModel> load(const runtime::ModelLoadRequest & request) const override {
        require_no_config(request);
        const auto weights = discover_weight_assets(impl_, request);
        const auto * selected = runtime::select_named_asset(weights, request.weight_id, "weight");
        const auto assets = resolve_earshot_assets(impl_.family, selected != nullptr ? selected->path : request.model_path);
        return impl_.load(impl_, assets.checkpoint_path);
    }

private:
    void require_no_config(const runtime::ModelLoadRequest & request) const {
        if (request.config_id.has_value()) {
            fail(impl_, "does not expose selectable config assets");
        }
    }

    const EarshotImplementation & impl_;
};

}  // namespace

const EarshotImplementation & implementation_for_family(std::string_view family) {
    return table.require(family);
}

std::unique_ptr<runtime::ILoadedVoiceModel> load_earshot_vad_model(const runtime::ModelLoadRequest & request) {
    return EarshotVADLoader(implementation_for_family("earshot_vad")).load(request);
}

std::shared_ptr<runtime::IVoiceModelLoader> make_earshot_vad_loader() {
    return std::make_shared<EarshotVADLoader>(implementation_for_family("earshot_vad"));
}

std::shared_ptr<runtime::IVoiceModelLoader> make_earshot2_vad_loader() {
    return std::make_shared<EarshotVADLoader>(implementation_for_family("earshot2_vad"));
}

}  // namespace engine::community_models::earshot_vad
