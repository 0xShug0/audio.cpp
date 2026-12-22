#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/text/language.h"
#include "engine/framework/audio/chunking.h"
#include "engine/framework/assets/bundled_assets.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/text.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/streaming_asr_session.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <map>

namespace engine::models::cohere_asr2 {
namespace {
class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession, public runtime::IBatchedOfflineVoiceTaskSession, public runtime::StreamingAsrSessionBase {
public:
    Session(const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const Assets> assets, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task.task), mode_(task.mode), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "cohere_asr2", "Cohere Transcribe 2.0");
        if ((task.task != runtime::VoiceTaskKind::Asr && task.task != runtime::VoiceTaskKind::Alignment) ||
            (task.mode != runtime::RunMode::Offline && task.mode != runtime::RunMode::Streaming) ||
            (task.task == runtime::VoiceTaskKind::Alignment && task.mode != runtime::RunMode::Offline))
            throw std::runtime_error("Cohere Transcribe 2.0 supports offline or streaming ASR and offline forced alignment");
        weights_ = load_weights(*assets_, execution_context());
        pipeline_ = std::make_unique<Pipeline>(*assets_, *weights_, execution_context());
    }
    std::string family() const override { return "cohere_asr2"; }
    runtime::VoiceTaskKind task_kind() const override { return task_; }
    runtime::RunMode run_mode() const override { return mode_; }
    runtime::StreamingPolicy streaming_policy() const override {
        runtime::StreamingPolicy policy;
        policy.input = runtime::StreamingInputKind::AudioChunks;
        policy.preferred_audio_chunk_seconds = 0.02;
        return policy;
    }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, *contract_, "Cohere Transcribe 2.0");
        mark_prepared();
    }
    struct Request {
        Session & session;
        const runtime::TaskRequest & request;
        bool forced, timestamps;
        std::string language;
        std::vector<int32_t> prompt;
        std::vector<float> mono;
        std::vector<runtime::TimeSpan> chunks;
        int64_t num_beams, max_tokens, source_frames, mel_samples = 0;
        float length_penalty;
        std::shared_ptr<const HotwordAutomaton> hotwords;
        runtime::TaskResult result;
        std::vector<AlignmentLogits> alignment_chunks;
        std::vector<int64_t> mel_chunk_starts;
        std::string alignment_error;
        io::json::Value::Array unaligned_words;

        Request(Session & owner, const runtime::TaskRequest & input) : session(owner), request(input) {
            runtime::validate_spec_backed_request_options(request.options, *session.contract_, "Cohere Transcribe 2.0");
            if (!request.audio_input) throw std::runtime_error("Cohere Transcribe 2.0 requires audio input");
            forced = session.task_ == runtime::VoiceTaskKind::Alignment;
            if (forced && (!request.text_input || request.text_input->text.empty()))
                throw std::runtime_error("Cohere forced alignment requires transcript text");
            timestamps = forced || runtime::parse_bool_option(
                runtime::find_option(request.options, {"return_timestamps"}).value_or("false"), "return_timestamps");
            if (timestamps && !session.alignment_) session.alignment_ = std::make_unique<AlignmentProcessor>(*session.assets_, session.execution_context().config().threads);
            language = runtime::find_option(request.options, {"language"}).value_or(
                forced ? request.text_input->language : "");
            const auto & supported_languages = session.contract_->capabilities.languages;
            if (!language.empty() && language != "auto" &&
                text::language_index(supported_languages, language) < 0)
                throw std::runtime_error("Unsupported Cohere Transcribe 2.0 language: " + language);
            const auto mode = runtime::find_option(request.options, {"transcript_mode"}).value_or("verbatim");
            prompt = session.assets_->prompt(language, mode);
            const auto & source = *request.audio_input;
            mono = audio::convert_interleaved_audio_to_mono_linear_resampled(source.samples, source.sample_rate, source.channels, 16000);
            const auto chunk_mode = audio::parse_audio_chunk_mode(request.options);
            const float seconds = audio::parse_audio_chunk_seconds_override(request.options).value_or(35.0f);
            const int64_t chunk_samples = static_cast<int64_t>(seconds * 16000);
            if (chunk_mode == audio::AudioChunkMode::Auto || chunk_mode == audio::AudioChunkMode::QuietEnergy)
                chunks = audio::plan_quiet_energy_audio_chunks(mono, {chunk_samples, std::min<int64_t>(80000, chunk_samples / 2), 1600});
            else if (chunk_mode == audio::AudioChunkMode::Vad)
                chunks = audio::plan_vad_audio_chunks(runtime::AudioBuffer{16000, 1, mono}, session.vad_session(),
                    {chunk_samples, 8000, 4000});
            else if (chunk_mode == audio::AudioChunkMode::Fixed || chunk_mode == audio::AudioChunkMode::None) {
                const int64_t size = chunk_mode == audio::AudioChunkMode::None ? static_cast<int64_t>(mono.size()) : chunk_samples;
                for (const auto & c : audio::plan_audio_chunks(static_cast<int64_t>(mono.size()), {size, size}))
                    chunks.push_back({c.copy_start_sample, c.copy_start_sample + c.valid_samples});
            } else throw std::runtime_error("Cohere Transcribe 2.0 supports auto, quiet_energy, vad, fixed and none audio chunking");
            if (chunks.size() > 1 && chunks.back().end_sample - chunks.back().start_sample < 320) {
                auto & tail = chunks.back();
                auto & previous = chunks[chunks.size() - 2];
                const int64_t transfer = 320 - (tail.end_sample - tail.start_sample);
                if (previous.end_sample - previous.start_sample - transfer < 320)
                    throw std::runtime_error("Cohere Transcribe 2.0 chunks must contain at least 20 ms of audio");
                tail.start_sample -= transfer;
                previous.end_sample -= transfer;
            }
            num_beams = runtime::parse_i64_option(request.options, {"num_beams"}).value_or(1);
            length_penalty = runtime::parse_finite_float_option(request.options, {"length_penalty"}).value_or(1.0f);
            max_tokens = runtime::parse_i64_option(request.options, {"max_tokens"}).value_or(512);
            const float hotwords_score = runtime::parse_finite_float_option(request.options, {"hotwords_score"}).value_or(3.0f);
            if (!std::isfinite(hotwords_score) || hotwords_score < 0 || hotwords_score > 10)
                throw runtime::InvalidRequestError("Cohere Transcribe 2.0 hotwords_score must be between 0 and 10");
            if (!forced) {
                // Explicit hotwords (including an empty list) take precedence over
                // recognition-context text from the multipart/live prompt field.
                // Prompt text is best-effort: bracket-led prose such as
                // "[Music] A quiet conversation" stays uninterpreted instead of
                // failing JSON parsing, as it did before hotwords existed.
                std::optional<std::string> hotwords_text;
                bool from_prompt = false;
                if (const auto it = request.options.find("hotwords"); it != request.options.end())
                    hotwords_text = it->second;
                const auto array = request.option_arrays.find("hotwords");
                if (!hotwords_text && array == request.option_arrays.end() && request.text_input) {
                    hotwords_text = request.text_input->text;
                    from_prompt = true;
                }
                if ((hotwords_text || array != request.option_arrays.end()) && hotwords_score > 0) {
                    std::vector<std::string> terms;
                    if (hotwords_text)
                        terms = from_prompt ? parse_cohere_prompt_hotwords(*hotwords_text)
                                            : parse_cohere_hotwords(*hotwords_text);
                    else {
                        io::json::Value::Array entries;
                        for (const auto & word : array->second) entries.push_back(io::json::Value::make_string(word));
                        terms = parse_cohere_hotwords(io::json::stringify(io::json::Value::make_array(std::move(entries))));
                    }
                    if (!terms.empty()) {
                        auto policy = session.hotword_policy(terms, hotwords_score);
                        if (!policy->empty()) hotwords = std::move(policy);
                    }
                }
            }
            result.text_output = runtime::Transcript{"", language == "auto" ? "" : language};
            for (const auto & chunk : chunks) {
                mel_chunk_starts.push_back(mel_samples);
                mel_samples += (chunk.end_sample - chunk.start_sample) / 160 * 160;
            }
            source_frames = static_cast<int64_t>(source.samples.size() / source.channels);
        }
        int64_t to_source_sample(int64_t sample) const {
            return std::min<int64_t>(source_frames, std::llround(static_cast<double>(sample) * request.audio_input->sample_rate / 16000.0));
        }
        int64_t source_position(int64_t sample) const {
            if (forced) {
                const size_t index = static_cast<size_t>(std::upper_bound(mel_chunk_starts.begin(), mel_chunk_starts.end(), sample) - mel_chunk_starts.begin() - 1);
                sample += chunks[index].start_sample - mel_chunk_starts[index];
            }
            return to_source_sample(sample);
        }
        void append_words(AlignedWords aligned, int64_t offset) {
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
        }
        Pipeline::BatchItem item(size_t index) const {
            const auto & chunk = chunks[index];
            return {std::vector<float>(mono.begin() + chunk.start_sample, mono.begin() + chunk.end_sample),
                prompt, max_tokens, length_penalty, timestamps, hotwords};
        }
        void accept(size_t chunk_index, const std::vector<int32_t> & ids, AlignmentLogits logits) {
            const auto & chunk = chunks[chunk_index];
            if (forced) alignment_chunks.push_back(std::move(logits));
            else {
                std::vector<int32_t> text_ids;
                const auto & vocab = session.assets_->tokenizer->id_to_token();
                std::string chunk_language = language;
                for (auto id : ids) {
                    const auto & piece = vocab.at(static_cast<size_t>(id));
                    if (piece.rfind("<|", 0) != 0) { text_ids.push_back(id); continue; }
                    if ((language.empty() || language == "auto") && piece.size() >= 4) {
                        const auto code = piece.substr(2, piece.size() - 4);
                        if (text::language_index(session.contract_->capabilities.languages, code) >= 0) {
                            chunk_language = code;
                            if (result.text_output->language.empty()) result.text_output->language = code;
                        }
                    }
                }
                const auto text = io::trim_ascii_whitespace(session.assets_->tokenizer->decode_ids(text_ids));
                if (!result.text_output->text.empty() && !text.empty() && chunk_language != "zh" && chunk_language != "ja") result.text_output->text += ' ';
                result.text_output->text += text;
                if (timestamps) {
                    alignment_chunks.clear();
                    alignment_chunks.push_back(std::move(logits));
                    append_words(session.alignment_->align(text, chunk_language, alignment_chunks), chunk.start_sample);
                }
            }
            debug::log_asr_chunk_progress("cohere_asr2", chunk_index, chunks.size(),
                to_source_sample(chunk.start_sample), to_source_sample(chunk.end_sample), source_frames, request.audio_input->sample_rate);
        }
        runtime::TaskResult finish() {
            if (forced) {
                result.text_output = runtime::Transcript{request.text_input->text, language};
                append_words(session.alignment_->align(request.text_input->text, language, alignment_chunks), 0);
            }
            if (!alignment_error.empty()) {
                result.custom_schema_output = runtime::CustomSchemaOutput{"cohere_asr2.alignment.v1", io::json::Value::make_object({
                    {"alignment_error", io::json::Value::make_string(alignment_error)},
                    {"unaligned_words", io::json::Value::make_array(std::move(unaligned_words))}})};
            }
            return std::move(result);
        }
    };
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        const auto start = std::chrono::steady_clock::now();
        require_prepared("Cohere Transcribe 2.0 run");
        Request state(*this, request);
        for (size_t chunk = 0; chunk < state.chunks.size(); ++chunk) {
            auto item = state.item(chunk);
            AlignmentLogits alignment;
            std::vector<int32_t> ids;
            if (state.forced) alignment = pipeline_->alignment_logits(item.samples);
            else ids = pipeline_->transcribe(item.samples, item.prompt, item.max_tokens,
                item.timestamps ? &alignment : nullptr, state.num_beams, item.length_penalty, item.hotwords.get());
            state.accept(chunk, ids, std::move(alignment));
        }
        auto result = state.finish();
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start));
        return result;
    }
    std::vector<runtime::TaskResult> run_batch(const std::vector<runtime::TaskRequest> & requests) override {
        std::vector<runtime::TaskResult> results(requests.size());
        run_batch(requests, [&](size_t row, runtime::TaskResult result) { results[row] = std::move(result); });
        return results;
    }
    void run_batch(const std::vector<runtime::TaskRequest> & requests, const ResultCallback & on_result) override {
        const auto start = std::chrono::steady_clock::now();
        require_prepared("Cohere Transcribe 2.0 run_batch");
        if (mode_ != runtime::RunMode::Offline) throw std::runtime_error("Cohere native batching requires offline mode");
        if (requests.empty()) throw std::runtime_error("Cohere native batch must not be empty");
        if (requests.size() == 1) { on_result(0, run(requests.front())); return; }
        std::vector<std::unique_ptr<Request>> states;
        size_t rounds = 0;
        for (const auto & request : requests) {
            states.push_back(std::make_unique<Request>(*this, request));
            rounds = std::max(rounds, states.back()->chunks.size());
        }
        for (size_t row = 0; row < states.size(); ++row)
            if (states[row]->chunks.empty()) on_result(row, states[row]->finish());
        for (size_t round = 0; round < rounds; ++round) {
            // Beam counts define different decoder graph shapes, not different request semantics.
            std::map<int64_t, std::vector<size_t>> groups;
            for (size_t row = 0; row < states.size(); ++row)
                if (round < states[row]->chunks.size()) groups[states[row]->forced ? 1 : states[row]->num_beams].push_back(row);
            for (const auto & group : groups) {
                std::vector<Pipeline::BatchItem> items;
                for (auto row : group.second) items.push_back(states[row]->item(round));
                const auto accept = [&](size_t index, std::vector<int32_t> ids, AlignmentLogits alignment) {
                    const auto row = group.second[index];
                    states[row]->accept(round, ids, std::move(alignment));
                    if (round + 1 == states[row]->chunks.size()) on_result(row, states[row]->finish());
                };
                if (task_ == runtime::VoiceTaskKind::Alignment) {
                    auto alignment = pipeline_->alignment_batch(items);
                    for (size_t row = 0; row < items.size(); ++row) accept(row, {}, std::move(alignment[row]));
                } else pipeline_->transcribe_batch(items, group.first, accept);
            }
        }
        debug::trace_log_scalar("cohere_asr2.batch.requests", static_cast<int64_t>(requests.size()));
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start));
    }
private:
    // One-entry automaton cache: streaming snapshots and chunk windows of a
    // stream reuse the same terms, so rebuilding (and re-segmenting against
    // the vocabulary) per snapshot is avoided. Vocabulary indexing itself is
    // cached per loaded model in Assets.
    std::shared_ptr<const HotwordAutomaton> hotword_policy(const std::vector<std::string> & terms, float score) {
        if (cached_hotwords_ && cached_hotword_score_ == score && cached_hotword_terms_ == terms)
            return cached_hotwords_;
        auto policy = std::make_shared<HotwordAutomaton>(terms, assets_->hotword_vocabulary_index(), score);
        cached_hotwords_ = policy;
        cached_hotword_terms_ = terms;
        cached_hotword_score_ = score;
        return policy;
    }
    runtime::IOfflineVoiceTaskSession & vad_session() {
        if (!vad_session_) {
            runtime::ModelLoadRequest load;
            const auto path = runtime::find_option(options().options, {"cohere_asr2.vad_model_path"});
            load.model_path = path ? std::filesystem::path(*path) : assets::resolve_bundled_asset(
                std::filesystem::path("assets") / "framework" / "models" / "silero_vad");
            vad_model_ = runtime::load_vad_model(load);
            auto session = vad_model_->create_task_session(
                {runtime::VoiceTaskKind::Vad, runtime::RunMode::Offline}, {options().backend, {}});
            auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(session.get());
            if (!offline) throw std::runtime_error("Cohere VAD chunking requires an offline VAD session");
            session.release();
            vad_session_.reset(offline);
        }
        return *vad_session_;
    }
    void begin_stream(const runtime::TaskRequest & request) override {
        require_prepared("Cohere Transcribe 2.0 start_stream");
        runtime::validate_spec_backed_request_options(request.options, *contract_, "Cohere Transcribe 2.0");
        stream_request_.options = request.options;
        stream_request_.option_arrays = request.option_arrays;
        stream_request_.text_input = request.text_input;
        const auto chunk_mode = audio::parse_audio_chunk_mode(request.options);
        if (chunk_mode == audio::AudioChunkMode::None)
            throw std::runtime_error("Cohere live ASR requires audio chunking; use auto, quiet_energy, vad or fixed");
        stream_seconds_ = audio::parse_audio_chunk_seconds_override(request.options).value_or(35.0f);
        partial_seconds_ = runtime::parse_finite_float_option(request.options, {"streaming_partial_interval_sec"}).value_or(0.0f);
        if (partial_seconds_ < 0 || partial_seconds_ > 5 || (partial_seconds_ > 0 && partial_seconds_ < 0.02f))
            throw runtime::InvalidRequestError("Cohere streaming partial interval must be zero or 0.02 to 5 seconds");
    }
    void reset_stream_state() override {
        stream_request_ = {};
        stream_audio_ = {};
        stream_offset_ = 0;
        received_samples_ = 0;
        committed_word_count_ = 0;
        stream_alignment_error_.clear();
        stream_unaligned_words_.clear();
    }
    void consume_audio(const runtime::AudioChunk & chunk) override {
        if (chunk.sample_rate <= 0 || chunk.channels <= 0 || chunk.samples.size() % chunk.channels != 0)
            throw std::runtime_error("Cohere live ASR requires valid interleaved audio");
        if (stream_audio_.sample_rate == 0) {
            stream_audio_.sample_rate = chunk.sample_rate;
            stream_audio_.channels = chunk.channels;
        } else if (stream_audio_.sample_rate != chunk.sample_rate || stream_audio_.channels != chunk.channels) {
            throw std::runtime_error("Cohere live ASR audio format must remain constant within a stream");
        }
        stream_audio_.samples.insert(stream_audio_.samples.end(), chunk.samples.begin(), chunk.samples.end());
        drain_stream(false);
        if (partial_seconds_ > 0) {
            const int64_t period = std::llround(partial_seconds_ * chunk.sample_rate);
            if (period == 0)
                throw runtime::InvalidRequestError("Cohere streaming partial interval is shorter than one source sample");
            const auto previous_samples = received_samples_;
            received_samples_ += static_cast<int64_t>(chunk.samples.size() / chunk.channels);
            if (received_samples_ / period != previous_samples / period) {
                if (stream_audio_.samples.size() / chunk.channels >= static_cast<size_t>((chunk.sample_rate + 49) / 50)) {
                    auto request = stream_request_;
                    request.options["audio_chunk_mode"] = "none";
                    request.options["return_timestamps"] = "false";
                    request.audio_input = stream_audio_;
                    auto provisional = std::move(*run(request).text_output);
                    const auto & committed = committed_transcript();
                    if (!committed.text.empty() && !provisional.text.empty() && provisional.language != "zh" && provisional.language != "ja")
                        provisional.text.insert(provisional.text.begin(), ' ');
                    provisional.text.insert(0, committed.text);
                    publish_hypothesis(std::move(provisional));
                }
            }
        }
    }
    void complete_stream(runtime::TaskResult & result) override {
        drain_stream(true);
        if (!stream_alignment_error_.empty())
            result.custom_schema_output = runtime::CustomSchemaOutput{"cohere_asr2.alignment.v1", io::json::Value::make_object({
                {"alignment_error", io::json::Value::make_string(stream_alignment_error_)},
                {"unaligned_words", io::json::Value::make_array(stream_unaligned_words_)}})};
    }
    void drain_stream(bool final) {
        if (stream_audio_.sample_rate == 0) return;
        const auto rate = stream_audio_.sample_rate;
        const auto channels = stream_audio_.channels;
        const int64_t limit = std::llround(stream_seconds_ * rate);
        const int64_t minimum = (rate + 49) / 50;
        while (!stream_audio_.samples.empty()) {
            const int64_t frames = stream_audio_.samples.size() / channels;
            // Retain 20 ms so finalization never creates an undecodable short tail.
            if (!final && frames < limit + minimum) return;
            int64_t count = std::min(limit, frames);
            if (frames > count && frames - count < minimum) count = frames - minimum;
            if (count < minimum)
                throw std::runtime_error("Cohere live ASR requires at least 20 ms of audio");
            const auto chunk_mode = audio::parse_audio_chunk_mode(stream_request_.options);
            if (frames > limit && (chunk_mode == audio::AudioChunkMode::Auto || chunk_mode == audio::AudioChunkMode::QuietEnergy)) {
                const auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
                    std::vector<float>(stream_audio_.samples.begin(), stream_audio_.samples.begin() + (count + minimum) * channels), rate, channels, 16000);
                const int64_t size = static_cast<int64_t>(stream_seconds_ * 16000);
                const auto plan = audio::plan_quiet_energy_audio_chunks(mono,
                    {size, std::min<int64_t>(80000, size / 2), 1600});
                count = std::llround(static_cast<double>(plan.front().end_sample) * rate / 16000);
            }
            if (chunk_mode == audio::AudioChunkMode::Vad) {
                const auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
                    std::vector<float>(stream_audio_.samples.begin(), stream_audio_.samples.begin() + count * channels), rate, channels, 16000);
                const auto spans = audio::plan_vad_audio_chunks(runtime::AudioBuffer{16000, 1, mono},
                    vad_session(), {static_cast<int64_t>(mono.size()), 8000, 4000});
                if (spans.empty()) {
                    stream_offset_ += count;
                    stream_audio_.samples.erase(stream_audio_.samples.begin(), stream_audio_.samples.begin() + count * channels);
                    continue;
                }
                // Preserve the prefix: this window may start halfway through speech.
                count = std::llround(static_cast<double>(spans.front().end_sample) * rate / 16000);
            }
            // Model/source sample-clock round trips can overshoot by one source frame.
            // Bound the final cut before enforcing the minimum remainder.
            count = std::min<int64_t>({count, frames, limit});
            if (frames > count && frames - count < minimum)
                count = frames <= limit ? frames : frames - minimum;
            auto request = stream_request_;
            request.options["audio_chunk_mode"] = "none";
            request.audio_input = audio::slice_audio_buffer(stream_audio_, {0, count});
            auto decoded = run(request);
            if (decoded.custom_schema_output) {
                const auto & data = decoded.custom_schema_output->data;
                if (!stream_alignment_error_.empty()) stream_alignment_error_ += "; ";
                stream_alignment_error_ += data.require("alignment_error").as_string();
                const auto & unaligned = data.require("unaligned_words").as_array();
                const auto index_offset = committed_word_count_ + stream_unaligned_words_.size();
                for (const auto & word : unaligned) {
                    auto entry = word.as_object();
                    entry["index"] = io::json::Value::make_number(word.require("index").as_i64() + index_offset);
                    stream_unaligned_words_.push_back(io::json::Value::make_object(std::move(entry)));
                }
            }
            auto segment = std::move(*decoded.text_output);
            const auto & previous = committed_transcript();
            if (!previous.text.empty() && !segment.text.empty() && segment.language != "zh" && segment.language != "ja")
                segment.text.insert(segment.text.begin(), ' ');
            for (auto & word : decoded.word_timestamps) {
                word.span.start_sample += stream_offset_;
                word.span.end_sample += stream_offset_;
            }
            committed_word_count_ += decoded.word_timestamps.size();
            append_transcript(std::move(segment), std::move(decoded.word_timestamps));
            stream_offset_ += count;
            stream_audio_.samples.erase(stream_audio_.samples.begin(), stream_audio_.samples.begin() + count * channels);
        }
    }
    runtime::VoiceTaskKind task_;
    runtime::RunMode mode_;
    runtime::TaskRequest stream_request_;
    runtime::AudioBuffer stream_audio_;
    int64_t stream_offset_ = 0;
    size_t committed_word_count_ = 0;
    float stream_seconds_ = 35;
    float partial_seconds_ = 0;
    int64_t received_samples_ = 0;
    std::string stream_alignment_error_;
    io::json::Value::Array stream_unaligned_words_;
    std::unique_ptr<runtime::ILoadedVoiceModel> vad_model_;
    std::unique_ptr<runtime::IOfflineVoiceTaskSession> vad_session_;
    std::unique_ptr<AlignmentProcessor> alignment_;
    std::shared_ptr<const HotwordAutomaton> cached_hotwords_;
    std::vector<std::string> cached_hotword_terms_;
    float cached_hotword_score_ = -1.0f;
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
    config.refine_capabilities = [](const Assets &, runtime::CapabilitySet & capabilities) {
        for (auto & task : capabilities.supported_tasks)
            if (task.task == runtime::VoiceTaskKind::Alignment) task.modes = {runtime::RunMode::Offline};
    };
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const Assets> a, std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(a), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
}  // namespace engine::models::cohere_asr2
