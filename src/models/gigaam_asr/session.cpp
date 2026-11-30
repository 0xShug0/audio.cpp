#include "engine/models/gigaam_asr/model.h"

#include "engine/framework/audio/chunking.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/io/text.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/streaming_asr_session.h"

#include <algorithm>
#include <cmath>
#include <future>
#include <numeric>
#include <stdexcept>

namespace engine::models::gigaam_asr {
namespace {

class GigaAMSession final : public runtime::RuntimeSessionBase,
                            public runtime::IOfflineVoiceTaskSession,
                            public runtime::StreamingAsrSessionBase {
public:
    GigaAMSession(const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                  std::shared_ptr<const GigaAMAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), mode_(task.mode), assets_(std::move(assets)), contract_(std::move(contract)) {
        auto validation_options = options;
        validation_options.options.erase("gigaam_asr.vad_model_path");
        runtime::validate_spec_backed_session_options(validation_options, *contract_, "gigaam_asr", "GigaAM ASR");
        if (task.task != runtime::VoiceTaskKind::Asr ||
            (task.mode != runtime::RunMode::Offline && task.mode != runtime::RunMode::Streaming)) {
            throw std::runtime_error("GigaAM requires an offline or streaming ASR session");
        }
        if (task.mode == runtime::RunMode::Streaming) {
            // Streaming: GigaAM-v4 dual-mode checkpoints; the default future context is the largest one, like
            // modeling_gigaam.GigaAMStreaming.
            if (assets_->stream_contexts.empty()) {
                throw std::runtime_error("GigaAM streaming requires a GigaAM-v4 checkpoint with streaming contexts");
            }
            int64_t ms = 0;
            for (const auto & c : assets_->stream_contexts) ms = std::max(ms, c.future_context_ms);
            if (const auto option = runtime::find_option(options.options, {"gigaam_asr.future_context_ms", "future_context_ms"})) {
                ms = std::stoll(*option);
            }
            stream_context_ = assets_->stream_context(ms);
        }
        const auto type = assets::parse_tensor_storage_type(
            runtime::find_option(options.options, {"gigaam_asr.weight_type", "weight_type"}).value_or("native"));
        const auto head = runtime::find_option(options.options, {"gigaam_asr.head", "head"}).value_or("e2e");
        head_ = assets_->head_index(head);
        weights_ = load_gigaam_weights(*assets_, execution_context(), type, head_);
        runtime_ = std::make_unique<GigaAMRuntime>(*assets_, *weights_, execution_context());
    }

    std::string family() const override { return "gigaam_asr"; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::Asr; }
    runtime::RunMode run_mode() const override { return mode_; }
    runtime::StreamingPolicy streaming_policy() const override {
        runtime::StreamingPolicy policy;
        policy.input = runtime::StreamingInputKind::AudioChunks;
        policy.output = runtime::StreamingOutputKind::FinalResult;
        // One chunk of future context per packet: each packet completes one encoder chunk.
        policy.preferred_audio_chunk_samples = stream_context_.future_context_ms * 16;
        policy.preferred_audio_chunk_seconds = static_cast<double>(stream_context_.future_context_ms) / 1000.0;
        return policy;
    }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, *contract_, "GigaAM ASR");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("GigaAM run");
        if (mode_ != runtime::RunMode::Offline) {
            throw std::runtime_error("GigaAM run() requires an offline session; stream with process_audio_chunk");
        }
        runtime::validate_spec_backed_request_options(request.options, *contract_, "GigaAM ASR");
        if (!request.audio_input) {
            throw std::runtime_error("GigaAM requires audio input");
        }
        const auto start = std::chrono::steady_clock::now();
        const auto & audio_input = *request.audio_input;
        const bool timestamps = runtime::parse_bool_option(
            runtime::find_option(request.options, {"return_timestamps"}).value_or("false"), "return_timestamps");
        const auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
            audio_input.samples, audio_input.sample_rate, audio_input.channels, 16000);
        const auto mode = audio::parse_audio_chunk_mode(request.options);
        const float seconds = audio::parse_audio_chunk_seconds_override(request.options).value_or(25.0f);
        if (!std::isfinite(seconds) || seconds < 0.02f || seconds > 25.0f) {
            throw std::runtime_error("GigaAM audio_chunk_duration_sec must be between 0.02 and 25");
        }
        const auto chunk_samples = static_cast<int64_t>(seconds * 16000);
        std::vector<runtime::TimeSpan> chunks;
        if (mode == audio::AudioChunkMode::Auto || mode == audio::AudioChunkMode::QuietEnergy) {
            chunks = audio::plan_quiet_energy_audio_chunks(
                mono, {chunk_samples, std::min<int64_t>(80000, chunk_samples / 2), 1600});
        } else if (mode == audio::AudioChunkMode::Vad) {
            const auto spans = audio::plan_vad_audio_chunks(audio_input, vad_session(),
                                                            {static_cast<int64_t>(seconds * audio_input.sample_rate),
                                                             audio_input.sample_rate / 2, audio_input.sample_rate / 4});
            const double ratio = 16000.0 / audio_input.sample_rate;
            for (const auto & span : spans) {
                chunks.push_back({std::llround(span.start_sample * ratio), std::llround(span.end_sample * ratio)});
            }
        } else if (mode == audio::AudioChunkMode::Fixed || mode == audio::AudioChunkMode::None) {
            const int64_t size =
                mode == audio::AudioChunkMode::None ? static_cast<int64_t>(mono.size()) : chunk_samples;
            for (const auto & c : audio::plan_audio_chunks(static_cast<int64_t>(mono.size()), {size, size})) {
                chunks.push_back({c.copy_start_sample, c.copy_start_sample + c.valid_samples});
            }
        } else {
            throw std::runtime_error("GigaAM supports auto, fixed, quiet_energy, vad, and none audio chunking");
        }
        // Keep a sub-window tail attached to its preceding chunk rather than discarding audio.
        if (chunks.size() > 1 && chunks.back().end_sample - chunks.back().start_sample < 320 &&
            chunks[chunks.size() - 2].end_sample == chunks.back().start_sample) {
            chunks[chunks.size() - 2].end_sample = chunks.back().end_sample;
            chunks.pop_back();
        }
        runtime::TaskResult result;
        result.text_output = runtime::Transcript{"", ""};
        debug::trace_log_scalar("gigaam_asr.audio_chunk_count", static_cast<int64_t>(chunks.size()));
        const auto extract_chunk = [&](size_t index) {
            const auto & span = chunks[index];
            const std::vector<float> samples(mono.begin() + span.start_sample, mono.begin() + span.end_sample);
            const auto frontend_start = std::chrono::steady_clock::now();
            auto features = assets_->frontend->extract(samples, static_cast<size_t>(options().backend.threads));
            return std::make_pair(std::move(features), debug::elapsed_ms(frontend_start));
        };
        std::future<std::pair<audio::AudioTensor, double>> pending;
        const bool prefetch = execution_context().backend_type() != core::BackendType::Cpu;
        double frontend_ms = 0.0;
        double encoder_ms = 0.0;
        double inference_ms = 0.0;
        for (size_t index = 0; index < chunks.size(); ++index) {
            const auto & span = chunks[index];
            auto prepared = pending.valid() ? pending.get() : extract_chunk(index);
            // Keep at most one next-chunk frontend result while the GPU runs.
            if (prefetch && index + 1 < chunks.size()) {
                pending = std::async(std::launch::async, extract_chunk, index + 1);
            }
            frontend_ms += prepared.second;
            const auto & features = prepared.first;
            const auto decoded = runtime_->transcribe(features, timestamps);
            encoder_ms += decoded.encoder_ms;
            inference_ms += decoded.inference_ms;
            const auto text = assets_->decode(decoded.ids, head_);
            if (!result.text_output->text.empty() && !text.empty()) {
                result.text_output->text += ' ';
            }
            result.text_output->text += text;
            const double sample_ratio = static_cast<double>(audio_input.sample_rate) / 16000.0;
            if (chunks.size() > 1 || mode == audio::AudioChunkMode::Vad) {
                result.speech_segments.push_back(
                    {{std::llround(span.start_sample * sample_ratio), std::llround(span.end_sample * sample_ratio)},
                     0.0f,
                     text});
            }
            if (timestamps) {
                // Match upstream frames_to_words: token emission frames, not
                // forced alignment.
                std::string word;
                bool has_word_tokens = false;
                int64_t first_frame = 0, last_frame = 0;
                const double frame_samples =
                    static_cast<double>(span.end_sample - span.start_sample) / decoded.encoder_frames;
                const auto commit_word = [&] {
                    auto trimmed = io::trim_ascii_whitespace(word);
                    if (!trimmed.empty()) {
                        result.word_timestamps.push_back(
                            {{std::llround((span.start_sample + first_frame * frame_samples) * sample_ratio),
                              std::llround((span.start_sample + (last_frame + 1) * frame_samples) * sample_ratio)},
                             std::move(trimmed),
                             0.0f});
                    }
                    word.clear();
                    has_word_tokens = false;
                };
                for (size_t i = 0; i < decoded.ids.size(); ++i) {
                    const auto id = static_cast<size_t>(decoded.ids[i]);
                    const auto & pieces = assets_->pieces_for(head_);
                    auto piece = pieces.empty() ? assets_->characters.at(id) : pieces.at(id).text;
                    if (piece.compare(0, 3, "\xE2\x96\x81") == 0) {
                        commit_word();
                        piece.erase(0, 3);
                    } else if (piece == " ") {
                        commit_word();
                        continue;
                    }
                    if (!has_word_tokens)
                        first_frame = decoded.frames[i];
                    has_word_tokens = true;
                    word += piece;
                    last_frame = decoded.frames[i];
                }
                commit_word();
            }
        }
        debug::timing_log_scalar("gigaam_asr.frontend_ms", frontend_ms);
        debug::timing_log_scalar("gigaam_asr.encoder_ms", encoder_ms);
        debug::timing_log_scalar("gigaam_asr.inference_ms", inference_ms);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start));
        return result;
    }

protected:
    // Streaming (modeling_gigaam.GigaAMStreaming): 16 kHz audio -> log-mel frames as soon as a full STFT window is
    // available -> one encoder chunk per 4 * chunk mel frames -> greedy RNN-T with a state kept across chunks.
    void begin_stream(const runtime::TaskRequest & request) override {
        require_prepared("GigaAM start_stream");
        runtime::validate_spec_backed_request_options(request.options, *contract_, "GigaAM ASR");
        runtime_->stream_begin(stream_context_.encoder);
    }

    void reset_stream_state() override {
        stream_samples_.clear();
        stream_mel_.clear();
        stream_ids_.clear();
        stream_chunk_ms_.clear();
        stream_received_ = 0;
        stream_frontend_ms_ = 0.0;
    }

    void consume_audio(const runtime::AudioChunk & chunk) override {
        if (chunk.sample_rate != 16000 || chunk.channels <= 0 ||
            chunk.samples.size() % static_cast<size_t>(chunk.channels) != 0) {
            throw std::runtime_error("GigaAM streaming requires 16 kHz audio");
        }
        const auto mono = chunk.channels == 1 ? chunk.samples
            : audio::mixdown_interleaved_to_mono_average(chunk.samples, chunk.channels);
        stream_samples_.insert(stream_samples_.end(), mono.begin(), mono.end());
        stream_received_ += static_cast<int64_t>(mono.size());
        stream_features();
        if (stream_encode(false)) {
            publish_transcript({assets_->decode(stream_ids_, head_), ""});
        }
    }

    void complete_stream(runtime::TaskResult & result) override {
        stream_features();
        stream_encode(true);
        runtime::AsrStreamMetadata metadata;
        metadata.is_final = true;
        publish_transcript({assets_->decode(stream_ids_, head_), ""}, {}, std::move(metadata));
        (void)result;
        auto times = stream_chunk_ms_;
        std::sort(times.begin(), times.end());
        const auto quantile = [&](double q) {
            return times.empty() ? 0.0 : times[std::min(times.size() - 1, static_cast<size_t>(q * times.size()))];
        };
        debug::timing_log_scalar("gigaam_asr.stream.future_context_ms", stream_context_.future_context_ms);
        debug::timing_log_scalar("gigaam_asr.stream.chunks", static_cast<int64_t>(times.size()));
        debug::timing_log_scalar("gigaam_asr.stream.frontend_ms", stream_frontend_ms_);
        debug::timing_log_scalar("gigaam_asr.stream.chunk_ms_total", std::accumulate(times.begin(), times.end(), 0.0));
        debug::timing_log_scalar("gigaam_asr.stream.chunk_ms_p50", quantile(0.5));
        debug::timing_log_scalar("gigaam_asr.stream.chunk_ms_p95", quantile(0.95));
        debug::timing_log_scalar("gigaam_asr.stream.chunk_ms_max", times.empty() ? 0.0 : times.back());
        debug::timing_log_scalar("gigaam_asr.stream.audio_ms", static_cast<double>(stream_received_) / 16.0);
    }

private:
    // Mel frames for every complete STFT window (center = false); keep the samples of the next window.
    void stream_features() {
        const auto & stft = assets_->frontend->config();
        const auto available = static_cast<int64_t>(stream_samples_.size());
        if (available < stft.n_fft) {
            return;
        }
        const int64_t frames = (available - stft.n_fft) / stft.hop_length + 1;
        const auto started = std::chrono::steady_clock::now();
        const std::vector<float> window(stream_samples_.begin(),
            stream_samples_.begin() + (frames - 1) * stft.hop_length + stft.n_fft);
        const auto mel = assets_->frontend->extract(window, 1);
        const int64_t mels = mel.shape.at(1);
        const size_t base = stream_mel_.size();
        stream_mel_.resize(base + static_cast<size_t>(frames * mels));
        for (int64_t t = 0; t < frames; ++t) {
            for (int64_t m = 0; m < mels; ++m) {
                stream_mel_[base + static_cast<size_t>(t * mels + m)] = mel.values[static_cast<size_t>(m * frames + t)];
            }
        }
        stream_samples_.erase(stream_samples_.begin(), stream_samples_.begin() + frames * stft.hop_length);
        stream_frontend_ms_ += debug::elapsed_ms(started);
    }

    // Runs every complete chunk, and on `final` the rest. Returns whether new encoder frames were decoded.
    bool stream_encode(bool final) {
        const int64_t mels = assets_->zapformer_encoder.features;
        const int64_t size = 4 * stream_context_.encoder.chunk;
        bool decoded = false;
        size_t offset = 0;
        while (true) {
            const int64_t pending = static_cast<int64_t>(stream_mel_.size() - offset) / mels;
            if (pending == 0 || (pending < size && !final)) {
                break;
            }
            const int64_t frames = std::min(pending, size);
            const auto result = runtime_->stream_chunk(stream_mel_.data() + offset, frames);
            stream_chunk_ms_.push_back(result.inference_ms);
            debug::trace_log_scalar("gigaam_asr.stream.chunk_ms", result.inference_ms);
            stream_ids_.insert(stream_ids_.end(), result.ids.begin(), result.ids.end());
            offset += static_cast<size_t>(frames * mels);
            decoded = true;
        }
        stream_mel_.erase(stream_mel_.begin(), stream_mel_.begin() + static_cast<std::ptrdiff_t>(offset));
        return decoded;
    }

public:

private:
    runtime::IOfflineVoiceTaskSession & vad_session() {
        if (!vad_session_) {
            const auto path = runtime::find_option(options().options, {"gigaam_asr.vad_model_path", "vad_model_path"});
            if (!path || path->empty()) {
                throw std::runtime_error("GigaAM audio_chunk_mode=vad requires gigaam_asr.vad_model_path");
            }
            auto model = runtime::make_default_registry().load(std::filesystem::path(*path));
            auto session = model->create_task_session({runtime::VoiceTaskKind::Vad, runtime::RunMode::Offline},
                                                      {options().backend, {}});
            auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(session.get());
            if (!offline) {
                throw std::runtime_error("GigaAM VAD model must provide an offline VAD session");
            }
            vad_model_ = std::move(model);
            session.release();
            vad_session_.reset(offline);
        }
        return *vad_session_;
    }

    runtime::RunMode mode_;
    std::shared_ptr<const GigaAMAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    size_t head_ = 0;
    GigaAMAssets::StreamContext stream_context_;
    std::vector<float> stream_samples_, stream_mel_;
    std::vector<int32_t> stream_ids_;
    std::vector<double> stream_chunk_ms_;
    int64_t stream_received_ = 0;
    double stream_frontend_ms_ = 0.0;
    std::unique_ptr<GigaAMWeights> weights_;
    std::unique_ptr<GigaAMRuntime> runtime_;
    std::unique_ptr<runtime::ILoadedVoiceModel> vad_model_;
    std::unique_ptr<runtime::IOfflineVoiceTaskSession> vad_session_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_gigaam_asr_loader() {
    runtime::SpecBackedVoiceModelConfig<GigaAMAssets> config;
    config.family = "gigaam_asr";
    config.load_assets = load_gigaam_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const GigaAMAssets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<GigaAMSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::gigaam_asr
