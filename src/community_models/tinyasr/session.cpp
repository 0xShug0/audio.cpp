#include "engine/community_models/tinyasr/session.h"

#include "assets.h"
#include "decoder.h"
#include "encoder.h"
#include "pipeline.h"
#include "segmentation.h"
#include "text.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/text.h"
#include "engine/framework/modules/speech_encoders/zipformer_encoder_runtime.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/text/language.h"
#include "engine/models/silero_vad/runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::community_models::tinyasr {
namespace {

constexpr int kSampleRate = 16000;
constexpr int64_t kSamplesPerFeature = 160;
constexpr int64_t kSamplesPerFrame = 640;
constexpr int64_t kDefaultBeams = 4;
constexpr int64_t kMaxBeams = 16;

models::silero_vad::SileroVADConfig vad_config(const Config & model) {
    // The first frame below the lower threshold ends a speech region; pauses are judged by SpanPlanner.
    models::silero_vad::SileroVADConfig config;
    config.threshold = model.vad_on;
    config.neg_threshold = model.vad_off;
    config.min_speech_duration_ms = 0;
    config.min_silence_duration_ms = 0;
    config.speech_pad_ms = 0;
    return config;
}

// Checks the session options before any weights are loaded.
kernels::Isa encoder_kernels(const runtime::SessionOptions & options, const model_spec::ModelContract & contract,
                             const core::ExecutionContext & execution) {
    runtime::validate_spec_backed_session_options(options, contract, "tinyasr", "TinyASR");
    return kernels::select(runtime::find_option(options.options, {"tinyasr.encoder_kernels"}).value_or("auto"), execution);
}

bool cpu_repack(const runtime::SessionOptions & options) {
    return runtime::parse_bool_option(runtime::find_option(options.options, {"tinyasr.cpu_repack"}).value_or("true"),
                                      "tinyasr.cpu_repack");
}

bool pipeline(const runtime::SessionOptions & options, const core::ExecutionContext & execution) {
    const auto policy = runtime::find_option(options.options, {"tinyasr.pipeline"}).value_or("auto");
    if (policy != "auto" && policy != "off") {
        throw std::invalid_argument("tinyasr.pipeline=" + policy + " is not auto or off");
    }
    // With fewer threads the encoder misses the one of the decoder more than it gains.
    return policy == "auto" && execution.backend_type() == core::BackendType::Cpu && execution.config().threads >= 4;
}

class TinyAsrSession final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    TinyAsrSession(runtime::TaskSpec task, const runtime::SessionOptions & options, std::shared_ptr<const Assets> assets,
                   std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)),
          // The VAD and the decoder take one 32 ms or 40 ms step per graph: threads cost more than they save.
          cpu_({core::BackendType::Cpu, 0, 1}), pipeline_(pipeline(options, execution_context())),
          encoder_(*assets_, execution_context(), encoder_kernels(options, *contract_, execution_context()),
                   cpu_repack(options)),
          decoder_(*assets_, cpu_),
          vad_(std::make_shared<models::silero_vad::SileroWeights>(
                   models::silero_vad::SileroWeights{assets_->vad_weights}),
               cpu_, assets::TensorStorageType::F32) {
        if (task.task != runtime::VoiceTaskKind::Asr || task.mode != runtime::RunMode::Offline) {
            throw runtime::InvalidRequestError("TinyASR supports offline speech recognition");
        }
        assets_->weights->release_storage();
    }

    std::string family() const override { return "tinyasr"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }

    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, *contract_, "TinyASR");
        mark_prepared();
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("TinyASR run");
        runtime::validate_spec_backed_request_options(request.options, *contract_, "TinyASR");
        const auto wall_start = std::chrono::steady_clock::now();
        const int64_t language = request_language(request);
        const int64_t beams =
            runtime::parse_i64_option(request.options, {"num_beams"}).value_or(kDefaultBeams);
        if (beams < 1 || beams > kMaxBeams) {
            throw runtime::InvalidRequestError("TinyASR num_beams must be from 1 to 16");
        }
        const bool timestamps = runtime::parse_bool_option(
            runtime::find_option(request.options, {"return_timestamps"}).value_or("false"), "return_timestamps");
        if (!request.audio_input || request.audio_input->samples.empty() || request.audio_input->sample_rate <= 0 ||
            request.audio_input->channels <= 0) {
            throw runtime::InvalidRequestError("TinyASR requires non-empty audio input");
        }
        const auto & audio = *request.audio_input;
        check_samples(audio.samples);
        const runtime::AudioBuffer mono_audio{
            kSampleRate, 1,
            audio::convert_interleaved_audio_to_mono_linear_resampled(audio.samples, audio.sample_rate, audio.channels,
                                                                      kSampleRate)};
        const auto & mono = mono_audio.samples;
        const double ratio = static_cast<double>(audio.sample_rate) / kSampleRate;
        const auto input_span = [&](int64_t start, int64_t end) {
            return runtime::TimeSpan{std::llround(start * ratio), std::llround(end * ratio)};
        };

        std::vector<runtime::TimeSpan> speech;
        for (const auto & region : vad_.run_offline(mono_audio, vad_config(assets_->config)).speech_segments) {
            speech.push_back(region.span);
        }
        const double vad_ms = debug::elapsed_ms(wall_start);

        runtime::TaskResult result;
        result.text_output = runtime::Transcript{"", assets_->config.languages[static_cast<size_t>(language)]};
        double encoder_ms = 0.0;
        double decoder_ms = 0.0;
        int64_t passes = 0;
        // Tokens of the current utterance with their 16 kHz sample spans. A forced cut at the length limit does not end
        // the utterance: the predictor state and these lists carry over to the next span.
        std::vector<int32_t> tokens;
        std::vector<runtime::TimeSpan> token_spans;
        std::optional<int64_t> utterance_start;
        decoder_.drop_state();
        const auto encode = [&](const runtime::TimeSpan & span, bool alone) {
            const auto start = std::chrono::steady_clock::now();
            encoder_.set_threads(execution_context().config().threads - (alone ? 0 : 1));
            auto encoded = encoder_.run(features(mono, span), language);
            encoder_ms += debug::elapsed_ms(start);
            ++passes;
            return encoded;
        };
        const auto decode = [&](const EncoderOutput & encoded) {
            const auto start = std::chrono::steady_clock::now();
            auto decoded = decoder_.decode(encoded, language, beams);
            decoder_ms += debug::elapsed_ms(start);
            return decoded;
        };
        const auto finish = [&](const Span & planned, const DecodedSegment & decoded) {
            const auto & [span, end] = planned;
            if (end == SpanEnd::Pause && decoded.end_of_utterance <= 0.0F) {
                return false;
            }
            utterance_start = utterance_start.value_or(span.start_sample);
            tokens.insert(tokens.end(), decoded.tokens.begin(), decoded.tokens.end());
            for (size_t i = 0; i < decoded.tokens.size(); ++i) {
                const int64_t first = span.start_sample + decoded.frames[i] * kSamplesPerFrame;
                const int64_t length = std::max(decoded.durations[i], 1) * kSamplesPerFrame;
                token_spans.push_back({std::min(first, span.end_sample), std::min(first + length, span.end_sample)});
            }
            if (end == SpanEnd::Limit) {
                decoder_.keep_state();
                return true;
            }
            const auto text = finish_segment(decode_tokens(assets_->tokens, tokens), decoder_.has_end_of_utterance());
            if (!text.empty()) {
                auto & transcript = result.text_output->text;
                transcript += (transcript.empty() ? "" : " ") + text;
                result.speech_segments.push_back({input_span(*utterance_start, span.end_sample), 0.0F, text});
                if (timestamps) {
                    for (auto & word : split_words(assets_->tokens, tokens)) {
                        result.word_timestamps.push_back({input_span(token_spans[word.first_token].start_sample,
                                                                     token_spans[word.last_token].end_sample),
                                                          std::move(word.text)});
                    }
                }
            }
            tokens.clear();
            token_spans.clear();
            utterance_start.reset();
            decoder_.drop_state();
            return true;
        };
        // With one or two beams the decoder is so quick that the encoder can lose more by its thread than that saves.
        process_spans(SpanPlanner(mono, speech, decoder_.has_end_of_utterance()), pipeline_ && beams > 2, encode, decode,
                      finish);
        debug::timing_log_scalar("tinyasr.vad_ms", vad_ms);
        debug::timing_log_scalar("tinyasr.encoder_ms", encoder_ms);
        debug::timing_log_scalar("tinyasr.decoder_ms", decoder_ms);
        debug::trace_log_scalar("tinyasr.encoder_passes", passes);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(wall_start));
        return result;
    }

private:
    int64_t request_language(const runtime::TaskRequest & request) const {
        std::string requested = request.text_input ? request.text_input->language : std::string();
        requested = runtime::find_option(request.options, {"language"}).value_or(requested);
        // Some packs have regional variants such as ar-EG. Otherwise the region does not matter, and uz stands for the
        // first uz-... of the pack.
        const auto find = [&](std::string_view wanted, bool base) {
            const auto & known = assets_->config.languages;
            const auto found = std::find_if(known.begin(), known.end(), [&](const std::string & language) {
                const std::string_view key = base ? text::base_language(language) : std::string_view(language);
                return io::lowercase_ascii(std::string(key)) == io::lowercase_ascii(std::string(wanted));
            });
            return found == known.end() ? int64_t{-1} : static_cast<int64_t>(found - known.begin());
        };
        int64_t index = find(requested, false);
        if (index < 0) {
            index = find(text::base_language(requested), true);
        }
        if (index < 0) {
            std::string known;
            for (const auto & language : assets_->config.languages) {
                known += (known.empty() ? "" : ", ") + language;
            }
            throw runtime::InvalidRequestError("TinyASR does not detect the language: set language to one of " + known +
                                               " (got \"" + requested + "\")");
        }
        return index;
    }

    static std::vector<float> features(const std::vector<float> & mono, const runtime::TimeSpan & span) {
        std::vector<float> samples(mono.begin() + span.start_sample, mono.begin() + span.end_sample);
        // Recordings shorter than a quarter of a second are padded with silence.
        samples.resize(std::max<size_t>(samples.size(), Encoder::kMinFeatureFrames * kSamplesPerFeature), 0.0F);
        return modules::zipformer_fbank({kSampleRate, 1, std::move(samples)}).values;
    }

    runtime::TaskSpec task_;
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    core::ExecutionContext cpu_;
    const bool pipeline_;  // decode next to the encoder pass of the following span
    Encoder encoder_;
    Decoder decoder_;
    models::silero_vad::SileroRuntime vad_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_tinyasr_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "tinyasr";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const Assets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<TinyAsrSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::tinyasr
