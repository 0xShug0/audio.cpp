#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/audio/chunking.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/text.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace engine::models::cohere_asr2 {
namespace {
class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    Session(const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const Assets> assets, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task.task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "cohere_asr2", "Cohere Transcribe 2.0");
        if ((task.task != runtime::VoiceTaskKind::Asr && task.task != runtime::VoiceTaskKind::Alignment) || task.mode != runtime::RunMode::Offline)
            throw std::runtime_error("Cohere Transcribe 2.0 supports offline ASR and forced alignment");
        weights_ = load_weights(*assets_, execution_context());
        pipeline_ = std::make_unique<Pipeline>(*assets_, *weights_, execution_context());
    }
    std::string family() const override { return "cohere_asr2"; }
    runtime::VoiceTaskKind task_kind() const override { return task_; }
    runtime::RunMode run_mode() const override { return runtime::RunMode::Offline; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, *contract_, "Cohere Transcribe 2.0");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        const auto start = std::chrono::steady_clock::now();
        require_prepared("Cohere Transcribe 2.0 run");
        runtime::validate_spec_backed_request_options(request.options, *contract_, "Cohere Transcribe 2.0");
        if (!request.audio_input) throw std::runtime_error("Cohere Transcribe 2.0 requires audio input");
        const bool forced = task_ == runtime::VoiceTaskKind::Alignment;
        if (forced && (!request.text_input || request.text_input->text.empty()))
            throw std::runtime_error("Cohere forced alignment requires transcript text");
        const bool timestamps = forced || runtime::parse_bool_option(
            runtime::find_option(request.options, {"return_timestamps"}).value_or("false"), "return_timestamps");
        if (timestamps && !alignment_) alignment_ = std::make_unique<AlignmentProcessor>(*assets_);
        const auto language = runtime::find_option(request.options, {"language"}).value_or(
            forced ? request.text_input->language : "");
        const auto & supported_languages = contract_->capabilities.languages;
        if (!language.empty() && language != "auto" &&
            std::find(supported_languages.begin(), supported_languages.end(), language) == supported_languages.end())
            throw std::runtime_error("Unsupported Cohere Transcribe 2.0 language: " + language);
        const auto mode = runtime::find_option(request.options, {"transcript_mode"}).value_or("verbatim");
        const auto prompt = assets_->prompt(language, mode);
        const auto & source = *request.audio_input;
        const auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(source.samples, source.sample_rate, source.channels, 16000);
        const auto chunk_mode = audio::parse_audio_chunk_mode(request.options);
        const float seconds = audio::parse_audio_chunk_seconds_override(request.options).value_or(35.0f);
        const int64_t chunk_samples = static_cast<int64_t>(seconds * 16000);
        std::vector<runtime::TimeSpan> chunks;
        if (chunk_mode == audio::AudioChunkMode::Auto || chunk_mode == audio::AudioChunkMode::QuietEnergy)
            chunks = audio::plan_quiet_energy_audio_chunks(mono, {chunk_samples, std::min<int64_t>(80000, chunk_samples / 2), 1600});
        else if (chunk_mode == audio::AudioChunkMode::Fixed || chunk_mode == audio::AudioChunkMode::None) {
            const int64_t size = chunk_mode == audio::AudioChunkMode::None ? static_cast<int64_t>(mono.size()) : chunk_samples;
            for (const auto & c : audio::plan_audio_chunks(static_cast<int64_t>(mono.size()), {size, size}))
                chunks.push_back({c.copy_start_sample, c.copy_start_sample + c.valid_samples});
        } else throw std::runtime_error("Cohere Transcribe 2.0 supports auto, quiet_energy, fixed and none audio chunking");
        if (chunks.size() > 1 && chunks.back().end_sample - chunks.back().start_sample < 320) {
            auto & tail = chunks.back();
            auto & previous = chunks[chunks.size() - 2];
            const int64_t transfer = 320 - (tail.end_sample - tail.start_sample);
            if (previous.end_sample - previous.start_sample - transfer < 320)
                throw std::runtime_error("Cohere Transcribe 2.0 chunks must contain at least 20 ms of audio");
            tail.start_sample -= transfer;
            previous.end_sample -= transfer;
        }
        const auto num_beams = runtime::parse_i64_option(request.options, {"num_beams"}).value_or(1);
        const auto length_penalty = runtime::parse_finite_float_option(request.options, {"length_penalty"}).value_or(1.0f);
        const auto max_tokens = runtime::parse_i64_option(request.options, {"max_tokens"}).value_or(512);
        runtime::TaskResult result;
        result.text_output = runtime::Transcript{"", language == "auto" ? "" : language};
        std::vector<AlignmentLogits> alignment_chunks;
        std::vector<int64_t> mel_chunk_starts;
        int64_t mel_samples = 0;
        for (const auto & chunk : chunks) {
            mel_chunk_starts.push_back(mel_samples);
            mel_samples += (chunk.end_sample - chunk.start_sample) / 160 * 160;
        }
        const auto source_position = [&](int64_t sample) {
            if (forced) {
                const size_t index = static_cast<size_t>(std::upper_bound(mel_chunk_starts.begin(), mel_chunk_starts.end(), sample) - mel_chunk_starts.begin() - 1);
                sample += chunks[index].start_sample - mel_chunk_starts[index];
            }
            return std::min<int64_t>(source.samples.size() / source.channels,
                std::llround(static_cast<double>(sample) * source.sample_rate / 16000));
        };
        std::string alignment_error;
        io::json::Value::Array unaligned_words;
        const auto append_words = [&](AlignedWords aligned, int64_t offset) {
            if (!aligned.error.empty()) {
                debug::log_message(debug::LogLevel::Warning, "cohere_asr2.alignment", aligned.error);
                if (!alignment_error.empty()) alignment_error += "; ";
                alignment_error += aligned.error;
            }
            for (const auto & word : aligned.unaligned) {
                unaligned_words.push_back(io::json::Value::make_object({
                    {"text", io::json::Value::make_string(word)},
                    {"index", io::json::Value::make_number(static_cast<double>(result.word_timestamps.size() + aligned.words.size() + unaligned_words.size()))}}));
            }
            for (auto & word : aligned.words) {
                word.span.start_sample = source_position(word.span.start_sample + offset);
                word.span.end_sample = source_position(word.span.end_sample + offset);
                result.word_timestamps.push_back(std::move(word));
            }
        };
        for (const auto & chunk : chunks) {
            const std::vector<float> samples(mono.begin() + chunk.start_sample, mono.begin() + chunk.end_sample);
            if (forced) {
                alignment_chunks.push_back(pipeline_->alignment_logits(samples));
                continue;
            }
            AlignmentLogits alignment_logits;
            const auto ids = pipeline_->transcribe(samples, prompt, max_tokens, timestamps ? &alignment_logits : nullptr, num_beams, length_penalty);
            std::vector<int32_t> text_ids;
            const auto & vocab = assets_->tokenizer->id_to_token();
            std::string chunk_language = language;
            for (auto id : ids) {
                const auto & piece = vocab.at(static_cast<size_t>(id));
                if (piece.rfind("<|", 0) != 0) { text_ids.push_back(id); continue; }
                if ((language.empty() || language == "auto") && piece.size() >= 4) {
                    const auto code = piece.substr(2, piece.size() - 4);
                    const auto & supported = contract_->capabilities.languages;
                    if (std::find(supported.begin(), supported.end(), code) != supported.end()) {
                        chunk_language = code;
                        if (result.text_output->language.empty()) result.text_output->language = code;
                    }
                }
            }
            const auto text = io::trim_ascii_whitespace(assets_->tokenizer->decode_ids(text_ids));
            if (!result.text_output->text.empty() && !text.empty() && chunk_language != "zh" && chunk_language != "ja") result.text_output->text += ' ';
            result.text_output->text += text;
            if (timestamps) {
                alignment_chunks.clear();
                alignment_chunks.push_back(std::move(alignment_logits));
                append_words(alignment_->align(text, chunk_language, alignment_chunks), chunk.start_sample);
            }
        }
        if (forced) {
            result.text_output = runtime::Transcript{request.text_input->text, language};
            append_words(alignment_->align(request.text_input->text, language, alignment_chunks), 0);
        }
        if (!alignment_error.empty()) {
            result.custom_schema_output = runtime::CustomSchemaOutput{"cohere_asr2.alignment.v1", io::json::Value::make_object({
                {"alignment_error", io::json::Value::make_string(alignment_error)},
                {"unaligned_words", io::json::Value::make_array(std::move(unaligned_words))}})};
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start));
        return result;
    }
private:
    runtime::VoiceTaskKind task_;
    std::unique_ptr<AlignmentProcessor> alignment_;
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<Pipeline> pipeline_;
};
}  // namespace
std::shared_ptr<runtime::IVoiceModelLoader> make_cohere_asr2_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "cohere_asr2";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const Assets> a, std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(a), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
}  // namespace engine::models::cohere_asr2
