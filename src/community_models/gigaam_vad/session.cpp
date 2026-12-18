#include "engine/community_models/gigaam_vad/session.h"

#include "engine/models/gigaam_asr/model.h"
#include "engine/community_models/gigaam_vad/segments.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace engine::community_models::gigaam_vad {
namespace {

namespace gigaam_asr = engine::models::gigaam_asr;
using gigaam_asr::GigaAMAssets;

// GigaAM's VAD (vad.safetensors in the GigaAM-v4 and Multilingual-v2 repositories): the v3 rotary Conformer, 128 wide
// and 5 layers deep, with a one-class head that scores speech every 40 ms. Like modeling_gigaam.speech_probabilities
// it runs on independent windows of the checkpoint's length (10 s); the model is not a streaming one.
class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    Session(const runtime::SessionOptions & options, std::shared_ptr<const GigaAMAssets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), assets_(std::move(assets)), contract_(std::move(contract)) {
        weights_ = gigaam_asr::load_gigaam_weights(*assets_, execution_context(), assets::TensorStorageType::Native);
        runtime_ = std::make_unique<gigaam_asr::GigaAMRuntime>(*assets_, *weights_, execution_context());
    }

    std::string family() const override { return "gigaam_vad"; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::Vad; }
    runtime::RunMode run_mode() const override { return runtime::RunMode::Offline; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "GigaAM VAD");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("GigaAM VAD run");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "GigaAM VAD");
        if (!request.audio_input) {
            throw engine::runtime::InvalidRequestError("GigaAM VAD requires audio_input");
        }
        const auto started = std::chrono::steady_clock::now();
        const auto & audio = *request.audio_input;
        if (audio.sample_rate <= 0 || audio.channels <= 0) {
            throw engine::runtime::InvalidRequestError("GigaAM VAD requires a positive sample rate and channel count");
        }
        const auto options = parse_options(request.options);
        const bool longform = runtime::find_option(request.options, {"segmentation"}).value_or("speech") == "longform";
        const auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
            audio.samples, audio.sample_rate, audio.channels, 16000);
        const auto probs = speech_probabilities(mono);
        const double step = step_sec();
        const double duration = static_cast<double>(mono.size()) / 16000.0;
        const auto spans = longform ? longform_segments(probs, step, duration, options)
                                    : speech_timestamps(probs, step, duration, options);
        const auto frames = static_cast<int64_t>(audio.samples.size() / static_cast<size_t>(audio.channels));
        runtime::TaskResult result;
        for (const auto & [begin, end] : spans) {
            runtime::SpeechSegment segment;
            segment.span.start_sample = std::clamp<int64_t>(
                static_cast<int64_t>(std::nearbyint(begin * audio.sample_rate)), 0, frames);
            segment.span.end_sample = std::clamp<int64_t>(
                static_cast<int64_t>(std::nearbyint(end * audio.sample_rate)), segment.span.start_sample, frames);
            // Mean speech probability of the frames inside the segment.
            const auto first = std::min(probs.size(), static_cast<size_t>(std::max(0.0, std::ceil(begin / step - 1e-9))));
            const auto last = std::min(probs.size(), static_cast<size_t>(std::max(0.0, std::ceil(end / step - 1e-9))));
            double sum = 0.0;
            for (size_t i = first; i < last; ++i) sum += probs[i];
            segment.confidence = last > first ? static_cast<float>(sum / static_cast<double>(last - first)) : 0.0f;
            result.speech_segments.push_back(std::move(segment));
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return result;
    }

private:
    double step_sec() const {
        return 4.0 * static_cast<double>(assets_->frontend->config().hop_length) / 16000.0;
    }

    // Speech probability every step_sec() of 16 kHz mono audio, on independent windows of the checkpoint's length.
    std::vector<float> speech_probabilities(const std::vector<float> & mono) {
        const auto & stft = assets_->frontend->config();
        if (static_cast<int64_t>(mono.size()) < stft.n_fft) {
            return {};
        }
        const auto mel = assets_->frontend->extract(mono, static_cast<size_t>(options().backend.threads));
        const int64_t mels = mel.shape.at(1), frames = mel.shape.at(2);
        const int64_t window = 4 * static_cast<int64_t>(std::llround(assets_->vad_window_sec / step_sec()));
        std::vector<float> probs;
        for (int64_t start = 0; start < frames; start += window) {
            const int64_t count = std::min(window, frames - start);
            audio::AudioTensor part;
            part.shape = {1, mels, count};
            part.values.resize(static_cast<size_t>(mels * count));
            for (int64_t m = 0; m < mels; ++m) {
                std::copy_n(mel.values.begin() + static_cast<std::ptrdiff_t>(m * frames + start), count,
                    part.values.begin() + static_cast<std::ptrdiff_t>(m * count));
            }
            for (const float logit : runtime_->speech_logits(part)) {
                probs.push_back(1.0f / (1.0f + std::exp(-logit)));
            }
        }
        return probs;
    }

    SegmentOptions parse_options(const std::unordered_map<std::string, std::string> & values) const {
        SegmentOptions o;
        o.threshold = runtime::parse_finite_float_option(values, {"threshold"}).value_or(o.threshold);
        o.neg_threshold = runtime::parse_finite_float_option(values, {"neg_threshold"}).value_or(o.neg_threshold);
        o.min_speech = runtime::parse_int_option(values, {"min_speech_duration_ms"}).value_or(100) / 1000.0;
        o.min_silence = runtime::parse_int_option(values, {"min_silence_duration_ms"}).value_or(100) / 1000.0;
        o.limit = runtime::parse_finite_float_option(values, {"max_segment_duration_sec"}).value_or(30.0f);
        const auto segmentation = runtime::find_option(values, {"segmentation"}).value_or("speech");
        if (segmentation != "speech" && segmentation != "longform") {
            throw engine::runtime::InvalidRequestError("GigaAM VAD segmentation must be speech or longform");
        }
        if (o.threshold < 0.0f || o.threshold > 1.0f || o.neg_threshold < 0.0f || o.neg_threshold > o.threshold) {
            throw engine::runtime::InvalidRequestError("GigaAM VAD needs 0 <= neg_threshold <= threshold <= 1");
        }
        if (o.min_speech < 0.0 || o.min_silence < 0.0) {
            throw engine::runtime::InvalidRequestError("GigaAM VAD minimum durations must be non-negative");
        }
        if (o.limit < 1.0) {
            throw engine::runtime::InvalidRequestError("GigaAM VAD max_segment_duration_sec must be at least 1");
        }
        return o;
    }

    std::shared_ptr<const GigaAMAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<gigaam_asr::GigaAMWeights> weights_;
    std::unique_ptr<gigaam_asr::GigaAMRuntime> runtime_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_gigaam_vad_loader() {
    runtime::SpecBackedVoiceModelConfig<GigaAMAssets> config;
    config.family = "gigaam_vad";
    config.load_assets = gigaam_asr::load_gigaam_vad_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const GigaAMAssets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        if (task.task != runtime::VoiceTaskKind::Vad || task.mode != runtime::RunMode::Offline) {
            throw std::runtime_error(
                "GigaAM VAD supports offline VAD only; streaming endpoints need a streaming VAD such as Silero");
        }
        runtime::validate_spec_backed_session_options(options, *contract, "gigaam_vad", "GigaAM VAD");
        return std::make_unique<Session>(options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::gigaam_vad
