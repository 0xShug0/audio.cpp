#include "engine/models/magenta_realtime_3/session.h"

#include "engine/models/magenta_realtime_3/assets.h"
#include "engine/models/magenta_realtime_3/runtime.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/streaming_resampler.h"
#include "engine/framework/codecs/spectrostream_codec_runtime.h"
#include "engine/framework/conditioners/musiccoca_runtime.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::magenta_realtime_3 {
namespace {
constexpr const char * kFamily = "magenta_realtime_3";
constexpr size_t kFrameSamples = 1920;

class MagentaSession final : public runtime::RuntimeSessionBase,
                             public runtime::IOfflineVoiceTaskSession,
                             public runtime::IStreamingVoiceTaskSession {
public:
    MagentaSession(runtime::TaskSpec task, runtime::SessionOptions options,
                   std::shared_ptr<const MagentaAssets> assets,
                   std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, kFamily, "Magenta RealTime 3");
        if (task.task != runtime::VoiceTaskKind::AudioGeneration)
            throw std::runtime_error("Magenta RealTime 3 supports the gen route");
        storage_ = engine::assets::parse_tensor_storage_type(runtime::find_option(options.options,
            {"magenta_realtime_3.weight_type"}).value_or("native"));
    }

    std::string family() const override { return kFamily; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }

    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Magenta RealTime 3");
        if (active_) throw std::runtime_error("Cannot prepare Magenta RealTime 3 during an active stream");
        prepared_audio_ = request.audio.has_value();
        if (!musiccoca_) musiccoca_ = std::make_unique<conditioners::MusicCoCaRuntime>(execution_context(),
            assets_->resources.open_tensor_source("musiccoca"), assets_->resources.parse_json("musiccoca_config"),
            assets_->resources.require_file("musiccoca_tokenizer"));
        if (!decoder_) decoder_ = std::make_unique<AccompanimentRuntime>(execution_context(), assets_, storage_);
        if (!codec_) codec_ = std::make_unique<codecs::SpectroStreamCodecRuntime>(execution_context(), assets_->weights);
        assets_->weights->release_storage();
        mark_prepared();
    }

    runtime::StreamingPolicy streaming_policy() const override {
        return {prepared_audio_ ? runtime::StreamingInputKind::AudioChunks : runtime::StreamingInputKind::None,
                runtime::StreamingOutputKind::PullEvents, 3840, 0.04};
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        if (task_.mode != runtime::RunMode::Offline) throw std::runtime_error("Magenta run requires offline mode");
        begin(request);
        runtime::AudioBuffer output{48000, 2, {}};
        try {
            if (request.audio_input) {
                const auto & input = *request.audio_input;
                validate_audio(input.sample_rate, input.channels, input.samples);
                // Feed bounded blocks through the same stateful path used by live input.
                const size_t block = kFrameSamples * static_cast<size_t>(input.channels);
                for (size_t offset = 0; offset < input.samples.size(); offset += block) {
                    const size_t end = std::min(input.samples.size(), offset + block);
                    auto audio = ingest(input.sample_rate, input.channels,
                        {input.samples.begin() + static_cast<std::ptrdiff_t>(offset),
                         input.samples.begin() + static_cast<std::ptrdiff_t>(end)});
                    output.samples.insert(output.samples.end(), audio.samples.begin(), audio.samples.end());
                }
                auto tail = flush_input();
                output.samples.insert(output.samples.end(), tail.samples.begin(), tail.samples.end());
            } else {
                while (masked_frames_ > 0) {
                    std::array<int32_t, 8> masked;
                    masked.fill(-1);
                    auto frame = render(masked);
                    output.samples.insert(output.samples.end(), frame.samples.begin(), frame.samples.end());
                    --masked_frames_;
                }
            }
            log_finished();
            reset();
        } catch (...) { reset(); throw; }
        runtime::TaskResult result;
        result.audio_output = std::move(output);
        return result;
    }

    void start_stream(const runtime::TaskRequest & request) override {
        if (task_.mode != runtime::RunMode::Streaming) throw std::runtime_error("Magenta start_stream requires streaming mode");
        begin(request);
        // The application feeds audio_input through process_audio_chunk; never retain or replay it here.
        live_audio_ = prepared_audio_ || request.audio_input.has_value();
        if (live_audio_) masked_frames_ = 0;
    }

    void set_stream_event_sink(runtime::StreamEventCallback sink) override { sink_ = std::move(sink); }

    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk & chunk) override {
        if (!active_ || !live_audio_) throw std::runtime_error("Magenta audio chunks require an active audio-input stream");
        runtime::StreamEvent event;
        try {
            auto audio = ingest(chunk.sample_rate, chunk.channels, chunk.samples);
            if (!audio.samples.empty()) {
                runtime::append_audio_buffer(streaming_output_, audio);
                event.audio_output = std::move(audio);
            }
        } catch (...) { reset(); throw; }
        // Returned events are dispatched by the framework; do not also invoke the sink.
        return event;
    }

    std::optional<runtime::StreamEvent> next_stream_event() override {
        if (!active_ || live_audio_ || masked_frames_ == 0) return std::nullopt;
        std::array<int32_t, 8> masked;
        masked.fill(-1);
        runtime::StreamEvent event;
        event.audio_output = render(masked);
        runtime::append_audio_buffer(streaming_output_, *event.audio_output);
        --masked_frames_;
        return event;
    }

    runtime::TaskResult finalize() override {
        if (!active_) throw std::runtime_error("Magenta stream has not started or has already finished");
        if (!live_audio_ && masked_frames_ != 0)
            throw std::runtime_error("Drain Magenta masked generation events before finalizing");
        runtime::TaskResult result;
        try {
            auto tail = flush_input();
            if (!tail.samples.empty()) runtime::append_audio_buffer(streaming_output_, tail);
            runtime::StreamEvent event;
            if (!tail.samples.empty()) event.audio_output = std::move(tail);
            event.is_final = true;
            if (sink_) sink_(event);
            result.audio_output = std::move(streaming_output_);
            log_finished();
            reset();
        } catch (...) { reset(); throw; }
        return result;
    }

    void reset() override {
        active_ = false;
        live_audio_ = false;
        encoder_primed_ = false;
        first_output_ = true;
        source_rate_ = source_channels_ = 0;
        masked_frames_ = 0;
        generated_frames_ = 0;
        streaming_output_ = {};
        left_resampler_.reset();
        right_resampler_.reset();
        if (codec_) codec_->reset();
    }

private:
    void begin(const runtime::TaskRequest & request) {
        require_prepared("Magenta RealTime 3 generation");
        if (active_) throw std::runtime_error("Reset or finish the active Magenta stream before starting another request");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Magenta RealTime 3");
        reset();
        wall_start_ = std::chrono::steady_clock::now();
        SamplingOptions sampling;
        sampling.temperature = runtime::parse_finite_float_option(request.options, {"temperature"}).value_or(1.0F);
        sampling.top_k = runtime::parse_int_option(request.options, {"top_k"}).value_or(30);
        sampling.seed = runtime::parse_u32_option(request.options, {"seed"}).value_or(0);
        if (sampling.temperature < 0 || sampling.top_k < 0 || sampling.top_k > 1024)
            throw engine::runtime::InvalidRequestError("Magenta temperature must be nonnegative and top_k must be in [0,1024]");
        const double scales[] = {
            runtime::parse_finite_float_option(request.options, {"guidance_scale"}).value_or(1.4F),
            runtime::parse_finite_float_option(request.options, {"audio_guidance_scale"}).value_or(0.6F),
            runtime::parse_finite_float_option(request.options, {"role_guidance_scale"}).value_or(3.6F)};
        if (scales[0] < -1 || scales[0] > 4 || scales[1] < 0 || scales[1] > 2 || scales[2] < -1 || scales[2] > 4)
            throw engine::runtime::InvalidRequestError("Magenta guidance out of range: style/role [-1,4], audio [0,2]");
        const std::array<std::string, 8> roles = {"masked", "bass", "drums", "other", "bass+drums",
                                                "bass+other", "drums+other", "bass+drums+other"};
        const auto role = runtime::find_option(request.options, {"target_role"}).value_or("masked");
        const auto found = std::find(roles.begin(), roles.end(), role);
        if (found == roles.end()) throw engine::runtime::InvalidRequestError("Invalid Magenta target_role: " + role);
        controls_ = {static_cast<int32_t>(found - roles.begin()) - 1,
                     static_cast<int32_t>(std::nearbyint((scales[0] + 1) / 0.2)),
                     static_cast<int32_t>(std::nearbyint(scales[1] / 0.1)),
                     static_cast<int32_t>(std::nearbyint((scales[2] + 1) / 0.2))};
        const int levels = runtime::parse_int_option(request.options, {"style_rvq_levels"}).value_or(6);
        if (levels < 0 || levels > 12) throw engine::runtime::InvalidRequestError("Magenta style_rvq_levels must be in [0,12]");
        style_.fill(-1);
        std::vector<float> embedding;
        if (request.voice && request.voice->speaker && request.voice->speaker->audio) {
            const auto & reference = *request.voice->speaker->audio;
            validate_audio(reference.sample_rate, reference.channels, reference.samples);
            if (reference.samples.empty()) throw engine::runtime::InvalidRequestError("Magenta audio style reference is empty");
            embedding = musiccoca_->embed_audio(audio::convert_interleaved_audio_to_mono_torchaudio_sinc_hann_resampled(
                reference.samples, reference.sample_rate, reference.channels, 16000));
        } else if (request.text_input && !request.text_input->text.empty()) {
            embedding = musiccoca_->embed_text(request.text_input->text);
            const auto mapper = runtime::find_option(request.options, {"use_mapper"});
            if (!mapper || runtime::parse_bool_option(*mapper, "use_mapper")) embedding = musiccoca_->map_text(embedding, sampling.seed);
        }
        if (!embedding.empty()) {
            float squared_norm = 0.0F;
            for (float value : embedding) squared_norm += value * value;
            const float norm = std::sqrt(squared_norm);
            if (norm > 0.0F) for (auto & value : embedding) value /= norm;
            style_ = musiccoca_->quantize(embedding);
        }
        std::fill(style_.begin() + levels, style_.end(), -1);
        debug::trace_log_i32("magenta_realtime_3.style_codes", {12}, {style_.begin(), style_.end()});
        if (request.audio_input || (task_.mode == runtime::RunMode::Streaming && prepared_audio_)) {
            if (runtime::find_option(request.options, {"duration_sec"}))
                throw engine::runtime::InvalidRequestError("Magenta duration_sec is only valid with masked audio input");
        } else {
            const float seconds = runtime::parse_positive_finite_float_option(request.options, {"duration_sec"}).value_or(10.0F);
            const double frames = std::ceil(static_cast<double>(seconds * 25.0F));
            if (seconds < 0.04F || frames >= static_cast<double>(std::numeric_limits<int64_t>::max()))
                throw engine::runtime::InvalidRequestError("Magenta duration_sec is outside the supported frame range");
            masked_frames_ = static_cast<int64_t>(frames);
        }
        decoder_->reset(sampling);
        active_ = true;
    }

    static void validate_audio(int rate, int channels, const std::vector<float> & samples) {
        if (rate <= 0 || (channels != 1 && channels != 2))
            throw std::runtime_error("Magenta input requires a positive sample rate and mono or stereo audio");
        if (samples.size() % static_cast<size_t>(channels) != 0)
            throw std::runtime_error("Magenta audio sample count must be divisible by channels");
        for (const float value : samples) if (!std::isfinite(value))
            throw std::runtime_error("Magenta audio contains non-finite samples");
    }

    runtime::AudioBuffer ingest(int rate, int channels, const std::vector<float> & samples) {
        validate_audio(rate, channels, samples);
        if (source_rate_ == 0) {
            source_rate_ = rate;
            source_channels_ = channels;
            if (rate != 48000) {
                left_resampler_ = std::make_unique<audio::StreamingSoxrResampler>(rate, 48000);
                right_resampler_ = std::make_unique<audio::StreamingSoxrResampler>(rate, 48000);
            }
        } else if (source_rate_ != rate || source_channels_ != channels) {
            throw std::runtime_error("Magenta live input format cannot change within a stream");
        }
        runtime::AudioBuffer out{48000, 2, {}};
        const size_t source_frames = samples.size() / static_cast<size_t>(channels);
        const size_t source_block = std::max(size_t{1}, std::min(kFrameSamples, static_cast<size_t>(rate) / 25));
        for (size_t offset = 0; offset < source_frames; offset += source_block) {
            const size_t count = std::min(source_block, source_frames - offset);
            std::vector<float> left(count), right(count);
            for (size_t i = 0; i < count; ++i) {
                const size_t index = (offset + i) * static_cast<size_t>(channels);
                left[i] = samples[index];
                right[i] = samples[index + static_cast<size_t>(channels - 1)];
            }
            if (left_resampler_) {
                left = left_resampler_->process(left);
                right = right_resampler_->process(right);
            }
            auto block = encode_channels(left, right);
            out.samples.insert(out.samples.end(), block.samples.begin(), block.samples.end());
        }
        return out;
    }

    runtime::AudioBuffer encode_channels(const std::vector<float> & left, const std::vector<float> & right) {
        if (left.size() != right.size()) throw std::runtime_error("Magenta stereo resampler channel lengths differ");
        runtime::AudioBuffer out{48000, 2, {}};
        // Keep encode calls bounded even for extreme input/output rate ratios.
        for (size_t offset = 0; offset < left.size(); offset += kFrameSamples) {
            const size_t count = std::min(kFrameSamples, left.size() - offset);
            std::vector<float> stereo(count * 2);
            for (size_t i = 0; i < count; ++i) {
                stereo[2 * i] = left[offset + i];
                stereo[2 * i + 1] = right[offset + i];
            }
            for (const auto & codes : codec_->encode(stereo)) {
                // Matches upstream _encode_stream: discard encoder priming, no invented delay/flush.
                if (!encoder_primed_) { encoder_primed_ = true; continue; }
                auto frame = render(codes);
                out.samples.insert(out.samples.end(), frame.samples.begin(), frame.samples.end());
            }
        }
        return out;
    }

    runtime::AudioBuffer flush_input() {
        if (!left_resampler_) return {48000, 2, {}};
        auto left = left_resampler_->process({}, true);
        auto right = right_resampler_->process({}, true);
        // Incomplete codec frames are discarded at end, exactly as the upstream waveform API.
        return encode_channels(left, right);
    }

    runtime::AudioBuffer render(const std::array<int32_t, 8> & input) {
        const auto codes = decoder_->step(style_, input, controls_);
        auto decoded = codec_->decode({codes});
        for (auto & value : decoded) {
            const float limited = std::clamp(value * 0.5F, -1.0F, 1.0F);
            value = std::nearbyint(32767.5F * limited - 0.5F) / 32768.0F;
        }
        ++generated_frames_;
        if (first_output_) {
            debug::timing_log_scalar("session.ttfa_ms", debug::elapsed_ms(wall_start_));
            first_output_ = false;
        }
        return {48000, 2, std::move(decoded)};
    }

    void log_finished() const {
        debug::timing_log_scalar("audio.duration_sec", static_cast<double>(generated_frames_) / 25.0);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(wall_start_));
    }

    runtime::TaskSpec task_;
    std::shared_ptr<const MagentaAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    engine::assets::TensorStorageType storage_ = engine::assets::TensorStorageType::Native;
    std::unique_ptr<conditioners::MusicCoCaRuntime> musiccoca_;
    std::unique_ptr<AccompanimentRuntime> decoder_;
    std::unique_ptr<codecs::SpectroStreamCodecRuntime> codec_;
    std::unique_ptr<audio::StreamingSoxrResampler> left_resampler_, right_resampler_;
    std::array<int32_t, 12> style_{};
    std::array<int32_t, 4> controls_{};
    runtime::StreamEventCallback sink_;
    runtime::AudioBuffer streaming_output_;
    std::chrono::steady_clock::time_point wall_start_;
    int source_rate_ = 0, source_channels_ = 0;
    int64_t masked_frames_ = 0, generated_frames_ = 0;
    bool prepared_audio_ = false, active_ = false, live_audio_ = false;
    bool encoder_primed_ = false, first_output_ = true;
};
}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_magenta_realtime_3_loader() {
    runtime::SpecBackedVoiceModelConfig<MagentaAssets> config;
    config.family = kFamily;
    config.load_assets = load_magenta_realtime_3_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const MagentaAssets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<MagentaSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
}  // namespace engine::models::magenta_realtime_3
