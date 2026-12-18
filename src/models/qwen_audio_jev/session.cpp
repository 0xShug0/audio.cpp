#include "engine/models/qwen_audio_jev/session.h"

#include "engine/models/qwen_audio_jev/assets.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/dsp.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "cJSON.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <set>
#include <stdexcept>

namespace engine::models::qwen_audio_jev {
namespace {

namespace json = io::json;
constexpr const char * kFamily = "qwen_audio_jev";

struct Question {
    std::string id;
    std::string type;
    std::string text;
    std::vector<std::string> criteria;
    std::string criteria_json;
    std::vector<std::string> audio_roles;
    std::vector<double> score_values;
};

Question parse_question(const runtime::TaskRequest & request, bool streaming = false) {
    Question question;
    question.id = runtime::find_option(request.options, {"question_id"}).value_or("q1");
    if (question.id.find_first_not_of(" \t\r\n") == std::string::npos) {
        throw engine::runtime::InvalidRequestError("Jev question_id must be nonempty");
    }
    const auto option = runtime::find_option(request.options, {"question"});
    question.text = request.text_input ? request.text_input->text : option.value_or("");
    if (option && request.text_input && *option != question.text) {
        throw engine::runtime::InvalidRequestError("Jev text_input and question option disagree");
    }
    if (question.text.empty()) throw engine::runtime::InvalidRequestError("Qwen-Audio-Jev requires text_input or a question option");
    if (question.text.find("<decide>") != std::string::npos ||
        question.text.find("<decide_streaming>") != std::string::npos) {
        throw std::runtime_error("Jev question must not contain reserved decision markers");
    }
    question.type = runtime::find_option(request.options, {"decision_type"}).value_or("noul");
    const auto criteria = runtime::find_option(request.options, {"criteria"});
    if (question.type == "noul") {
        question.criteria_json = "{\"true\":\"The proposition in the question is true.\","
            "\"false\":\"The proposition in the question is false.\"}";
        if (streaming) {
            question.criteria_json = "{\"true\":\"The proposition is supported by the audio.\","
                "\"false\":\"The proposition is not supported by the audio.\"}";
        }
        if (criteria) {
            const auto value = json::parse(*criteria);
            if (value.is_array()) {
                const auto & bounds = value.as_array();
                if (bounds.size() != 2 || bounds[0].as_number() != 0 || bounds[1].as_number() != 1) {
                    throw std::runtime_error("Jev Noul criteria must be [0,1] or true/false descriptions");
                }
            } else {
                if (value.as_object().size() != 2 || json::require_string(value, "true").empty() ||
                    json::require_string(value, "false").empty()) {
                    throw std::runtime_error("Jev Noul requires true and false descriptions");
                }
                std::unique_ptr<cJSON, decltype(&cJSON_Delete)> ordered(cJSON_Parse(criteria->c_str()), &cJSON_Delete);
                if (!ordered) throw std::runtime_error("Cannot parse Jev criteria");
                question.criteria_json = "{";
                for (const auto * item = ordered->child; item; item = item->next) {
                    if (item != ordered->child) question.criteria_json += ',';
                    question.criteria_json += json::stringify_string(item->string) + ":" +
                        json::stringify_string(value.require(item->string).as_string());
                }
                question.criteria_json += '}';
            }
        }
    } else if (question.type == "choice" || question.type == "score") {
        if (!criteria) throw std::runtime_error("Jev choice/score requires criteria JSON");
        const auto value = json::parse(*criteria);
        if (question.type == "choice" && value.is_object()) {
            if (value.as_object().size() < 2 || value.as_object().size() > 64) {
                throw std::runtime_error("Jev Choice requires 2 to 64 options");
            }
            // Like D1-Omni, retain source object order: it defines both the prompt
            // and the association between output logits and option names.
            std::unique_ptr<cJSON, decltype(&cJSON_Delete)> ordered(cJSON_Parse(criteria->c_str()), &cJSON_Delete);
            if (!ordered) throw std::runtime_error("Cannot parse Jev criteria");
            question.criteria_json = "{";
            for (const auto * item = ordered->child; item; item = item->next) {
                const std::string label(item->string);
                const auto & description = value.require(label);
                if (label.find_first_not_of(" \t\r\n") == std::string::npos ||
                    (!description.is_null() && description.as_string().find_first_not_of(" \t\r\n") == std::string::npos)) {
                    throw std::runtime_error("Jev Choice names and descriptions must be nonempty");
                }
                if (item != ordered->child) question.criteria_json += ',';
                question.criteria_json += json::stringify_string(label) + ":" +
                    (description.is_null() ? "null" : json::stringify_string(description.as_string()));
                question.criteria.push_back(label);
            }
            question.criteria_json += '}';
        } else {
            const auto & array = value.as_array();
            const size_t maximum = question.type == "choice" ? 64 : 10;
            if (array.size() < 2 || array.size() > maximum) {
                throw std::runtime_error("Jev criteria count is outside the decision head's range");
            }
            std::set<std::string> seen;
            for (const auto & item : array) {
                const auto & label = item.as_string();
                if (label.empty() || !seen.insert(label).second) {
                    throw std::runtime_error("Jev criteria must be distinct nonempty strings");
                }
                question.criteria.push_back(label);
            }
            if (question.type == "score") {
                question.criteria_json = json::stringify(value);
                if (streaming) {
                    question.criteria_json = "{";
                    for (size_t i = 0; i < question.criteria.size(); ++i) {
                        if (i) question.criteria_json += ',';
                        question.criteria_json += json::stringify_string(std::to_string(i)) + ":" +
                            json::stringify_string(question.criteria[i]);
                    }
                    question.criteria_json += '}';
                }
            } else {
                question.criteria_json = "{";
                for (const auto & label : question.criteria) {
                    if (question.criteria_json.size() > 1) question.criteria_json += ',';
                    const auto quoted = json::stringify_string(label);
                    question.criteria_json += quoted + ":" + quoted;
                }
                question.criteria_json += '}';
            }
        }
    } else {
        throw std::runtime_error("Jev decision_type must be choice, noul or score");
    }
    if (const auto roles = runtime::find_option(request.options, {"audio_roles"})) {
        const auto value = json::parse(*roles);
        for (const auto & role : value.as_array()) {
            const auto & name = role.as_string();
            if (name != "input" && name != "reference" && name != "comparison") {
                throw engine::runtime::InvalidRequestError("Jev audio roles must be input, reference or comparison");
            }
            question.audio_roles.push_back(name);
        }
        if (question.audio_roles.empty() || question.audio_roles.size() > 2) {
            throw std::runtime_error("Jev audio_roles must describe one or two recordings");
        }
    }
    if (const auto mapping = runtime::find_option(request.options, {"score_values"})) {
        const auto value = json::parse(*mapping);
        if (question.type != "score" || value.as_array().size() != question.criteria.size()) {
            throw engine::runtime::InvalidRequestError("Jev score_values requires one number per Score level");
        }
        for (const auto & item : value.as_array()) {
            const auto number = item.as_number();
            if (!std::isfinite(number) || (!question.score_values.empty() && number <= question.score_values.back())) {
                throw engine::runtime::InvalidRequestError("Jev score_values must be finite and strictly increasing");
            }
            question.score_values.push_back(number);
        }
    }
    return question;
}

std::string question_prompt(const Question & question, size_t recordings) {
    if (!question.audio_roles.empty() && question.audio_roles.size() != recordings) {
        throw engine::runtime::InvalidRequestError("Jev audio_roles must match the recording count");
    }
    // Field order is part of the trained text input, not general JSON output.
    std::string prompt = "<|im_start|>system\nYou are an audio decision model. Base each answer on the supplied audio.\n\n"
        "{\"state\":{\"audio\":[";
    for (size_t i = 0; i < recordings; ++i) {
        if (i) prompt += ',';
        const auto role = question.audio_roles.empty() ? "input" : question.audio_roles[i];
        prompt += "{\"id\":\"audio_" + std::to_string(i) + "\",\"role\":" + json::stringify_string(role) + "}";
    }
    prompt += "]},\"model\":\"qwen-audio-jev\",\"questions\":{" + json::stringify_string(question.id) + ":{\"type\":" +
        json::stringify_string(question.type) + ",\"instructions\":" + json::stringify_string(question.text) +
        ",\"criteria\":" + question.criteria_json + "}}}<|im_end|>\n<|im_start|>user\n";
    if (prompt.find("<decide>") != std::string::npos || prompt.find("<decide_streaming>") != std::string::npos) {
        throw engine::runtime::InvalidRequestError("Jev question and criteria must not contain reserved decision markers");
    }
    return prompt;
}

json::Value decision_answer(const Question & question, const DecisionLogits & logits) {
    json::Value::Object answer{{"type", json::Value::make_string(question.type)}};
    if (question.type == "noul") {
        answer.emplace("noul", json::Value::make_number(1.0 / (1.0 + std::exp(-static_cast<double>(logits.noul)))));
    } else {
        const auto & values = question.type == "choice" ? logits.choice : logits.score;
        const auto count = question.criteria.size();
        const auto maximum = *std::max_element(values.begin(), values.begin() + static_cast<ptrdiff_t>(count));
        std::vector<double> probabilities(count);
        double total = 0.0;
        for (size_t i = 0; i < count; ++i) total += probabilities[i] = std::exp(static_cast<double>(values[i] - maximum));
        json::Value::Object distribution, legend;
        double expected = 0.0;
        size_t best = 0;
        for (size_t i = 0; i < count; ++i) {
            probabilities[i] /= total;
            const auto key = question.type == "choice" ? question.criteria[i] : std::to_string(i);
            distribution.emplace(key, json::Value::make_number(probabilities[i]));
            legend.emplace(std::to_string(i), json::Value::make_string(question.criteria[i]));
            expected += static_cast<double>(i) * probabilities[i];
            if (probabilities[i] > probabilities[best]) best = i;
        }
        answer.emplace("probabilities", json::Value::make_object(std::move(distribution)));
        if (question.type == "choice") answer.emplace("choice", json::Value::make_string(question.criteria[best]));
        else {
            answer.emplace("score", json::Value::make_number(expected));
            answer.emplace("legend", json::Value::make_object(std::move(legend)));
            if (!question.score_values.empty()) {
                double mapped = 0.0;
                json::Value::Object values;
                for (size_t i = 0; i < count; ++i) {
                    mapped += probabilities[i] * question.score_values[i];
                    values.emplace(std::to_string(i), json::Value::make_number(question.score_values[i]));
                }
                answer.emplace("mapped_score", json::Value::make_number(mapped));
                answer.emplace("score_mapping", json::Value::make_object({
                    {"values", json::Value::make_object(std::move(values))},
                    {"formula", json::Value::make_string("mapped_score = sum(probabilities[i] * values[i])")}}));
            }
        }
    }
    return json::Value::make_object(std::move(answer));
}

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession,
                      public runtime::IStreamingVoiceTaskSession {
public:
    Session(const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const Assets> assets, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)),
          config_([&] {
              runtime::validate_spec_backed_session_options(options, *contract_, kFamily, "Qwen-Audio-Jev");
              auto value = assets_->config;
              value.text.decode_cache_steps = runtime::parse_int_option(options.options,
                  {"qwen_audio_jev.context_size"}).value_or(2048);
              if (value.text.decode_cache_steps < 256 || value.text.decode_cache_steps > 8192) {
                  throw engine::runtime::InvalidRequestError("Jev context_size must be between 256 and 8192 tokens");
              }
              return value;
          }()),
          frontend_({16000, 400, 160, assets_->config.audio.mel_bins, audio::STFTFamily::PeriodicF32}),
          pipeline_(assets_->resources.open_tensor_source("weights"), config_,
              execution_context(), runtime::parse_tensor_storage_option(options.options,
                  "qwen_audio_jev.weight_type", "qwen_audio_jev.weight_type", assets::TensorStorageType::Native,
                  {assets::TensorStorageType::Native, assets::TensorStorageType::F32, assets::TensorStorageType::F16,
                   assets::TensorStorageType::BF16, assets::TensorStorageType::Q8_0})) {}

    std::string family() const override { return kFamily; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Qwen-Audio-Jev");
        mark_prepared();
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("Jev run");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Qwen-Audio-Jev");
        if (!request.audio_input) throw engine::runtime::InvalidRequestError("Qwen-Audio-Jev requires audio_input");
        const auto started = std::chrono::steady_clock::now();
        const auto question = parse_question(request);
        std::vector<const runtime::AudioBuffer *> recordings{&*request.audio_input};
        if (request.voice && request.voice->speaker && request.voice->speaker->audio) {
            recordings.push_back(&*request.voice->speaker->audio);
        }
        auto tokens = assets_->tokenizer->encode(question_prompt(question, recordings.size()), true);
        std::vector<AudioSpan> spans;
        for (const auto * recording : recordings) {
            const auto start = assets_->tokenizer->encode("<|audio_start|>", true);
            tokens.insert(tokens.end(), start.begin(), start.end());
            auto mono = audio::convert_interleaved_audio_to_mono_torchaudio_sinc_hann_resampled(
                recording->samples, recording->sample_rate, recording->channels, 16000);
            const auto features = frontend_.compute(mono, static_cast<size_t>(options().backend.threads));
            AudioSpan span;
            span.begin = static_cast<int64_t>(tokens.size());
            span.features.resize(features.values.size());
            for (int64_t frame = 0; frame < features.frames; ++frame) {
                for (int64_t mel = 0; mel < features.mel_bins; ++mel) {
                    span.features[static_cast<size_t>(frame * features.mel_bins + mel)] =
                        features.values[static_cast<size_t>(mel * features.frames + frame)];
                }
            }
            int64_t count = 0;
            const auto rate = 4 * assets_->config.audio.downsample;
            for (int64_t offset = 0; offset < features.frames; offset += assets_->config.window_frames) {
                count += (std::min(assets_->config.window_frames, features.frames - offset) + rate - 1) / rate;
            }
            tokens.insert(tokens.end(), static_cast<size_t>(count), 0);
            spans.push_back(std::move(span));
            const auto end = assets_->tokenizer->encode("<|audio_end|>", true);
            tokens.insert(tokens.end(), end.begin(), end.end());
        }
        const auto marker = assets_->tokenizer->encode("<decide>", true);
        if (marker.size() != 1) throw std::runtime_error("Jev tokenizer must contain a trained <decide> token");
        tokens.insert(tokens.end(), marker.begin(), marker.end());
        if (tokens.size() > static_cast<size_t>(config_.text.decode_cache_steps)) {
            throw engine::runtime::InvalidRequestError("Jev audio and question exceed context_size");
        }
        debug::trace_log_i32("qwen_audio_jev.input_ids", {static_cast<int64_t>(tokens.size())}, tokens);
        const auto logits = pipeline_.decide(tokens, spans);
        auto answer = decision_answer(question, logits);
        runtime::TaskResult result;
        result.custom_schema_output = runtime::CustomSchemaOutput{"qwen_audio_jev.decision.v1",
            json::Value::make_object({{"model", json::Value::make_string("qwen-audio-3.1-jev-tiny")},
                {"answers", json::Value::make_object({{question.id, std::move(answer)}})}})};
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return result;
    }

    runtime::StreamingPolicy streaming_policy() const override {
        runtime::StreamingPolicy policy;
        policy.input = runtime::StreamingInputKind::AudioChunks;
        policy.output = runtime::StreamingOutputKind::FinalResult;
        policy.preferred_audio_chunk_samples = 2560;
        return policy;
    }

    void start_stream(const runtime::TaskRequest & request) override {
        require_prepared("Jev start_stream");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Qwen-Audio-Jev");
        if (request.voice && request.voice->speaker && request.voice->speaker->audio) {
            throw engine::runtime::InvalidRequestError("Jev streaming accepts one audio stream, without a second reference");
        }
        reset();
        stream_started_ = std::chrono::steady_clock::now();
        stream_question_ = parse_question(request, true);
        pad_final_ = runtime::parse_bool_option(
            runtime::find_option(request.options, {"pad_final_chunk"}).value_or("false"), "pad_final_chunk");
        auto prefix = assets_->tokenizer->encode(question_prompt(stream_question_, 1) + "<|audio_start|>", true);
        const auto marker = assets_->tokenizer->encode("<decide_streaming>", true);
        if (marker.size() != 1) throw std::runtime_error("Jev tokenizer must contain a trained <decide_streaming> token");
        prefix_size_ = static_cast<int64_t>(prefix.size());
        pipeline_.start_stream(prefix, marker.front());
        stream_active_ = true;
    }

    void reset() override {
        pipeline_.reset_stream();
        pending_.clear();
        stream_steps_.clear();
        completed_chunks_ = 0;
        received_samples_ = 0;
        stream_active_ = false;
    }

    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk & chunk) override {
        if (!stream_active_) throw std::runtime_error("Jev streaming has not been started");
        if (chunk.sample_rate != 16000 || chunk.channels != 1) {
            throw std::runtime_error("Jev streaming requires mono 16 kHz audio chunks");
        }
        if (!std::all_of(chunk.samples.begin(), chunk.samples.end(), [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error("Jev streaming audio contains non-finite samples");
        }
        const auto new_chunks = (pending_.size() + chunk.samples.size()) / 2560;
        if (prefix_size_ + 2 * (completed_chunks_ + static_cast<int64_t>(new_chunks)) > config_.text.decode_cache_steps) {
            throw std::runtime_error("Jev streaming context is full; start a new stream or increase context_size");
        }
        pending_.insert(pending_.end(), chunk.samples.begin(), chunk.samples.end());
        received_samples_ += static_cast<int64_t>(chunk.samples.size());
        runtime::StreamEvent event;
        size_t offset = 0;
        while (pending_.size() - offset >= 2560) {
            const std::vector<float> window(pending_.begin() + static_cast<ptrdiff_t>(offset),
                pending_.begin() + static_cast<ptrdiff_t>(offset + 2560));
            const auto mel = frontend_.compute(window, static_cast<size_t>(options().backend.threads));
            std::vector<float> features(mel.values.size());
            for (int64_t frame = 0; frame < mel.frames; ++frame) {
                for (int64_t bin = 0; bin < mel.mel_bins; ++bin) {
                    features[static_cast<size_t>(frame * mel.mel_bins + bin)] =
                        mel.values[static_cast<size_t>(bin * mel.frames + frame)];
                }
            }
            const auto logits = pipeline_.stream_chunk(features);
            ++completed_chunks_;
            const int64_t end_sample = completed_chunks_ * 2560;
            auto step = json::Value::make_object({
                {"step", json::Value::make_number(static_cast<double>(completed_chunks_))},
                {"end_sample", json::Value::make_number(static_cast<double>(end_sample))},
                {"time_seconds", json::Value::make_number(static_cast<double>(end_sample) / 16000.0)},
                {"response", json::Value::make_object({
                    {"model", json::Value::make_string("qwen-audio-3.1-jev-tiny")},
                    {"answers", json::Value::make_object({{stream_question_.id, decision_answer(stream_question_, logits)}})}})}});
            event.output_artifacts.push_back(runtime::make_text_artifact(runtime::ArtifactKind::Custom,
                "qwen_audio_jev.decision", json::stringify(step), {{"schema", "qwen_audio_jev.stream_step.v1"}}));
            stream_steps_.push_back(std::move(step));
            offset += 2560;
        }
        pending_.erase(pending_.begin(), pending_.begin() + static_cast<ptrdiff_t>(offset));
        return event;
    }

    runtime::TaskResult finalize() override {
        if (!stream_active_) throw std::runtime_error("Jev streaming has not been started");
        runtime::TaskResult result;
        if (!pending_.empty()) {
            if (!pad_final_) throw std::runtime_error("Jev has a partial 160 ms chunk; enable pad_final_chunk or supply the remaining samples");
            const int64_t valid_samples = received_samples_;
            const size_t padding = 2560 - pending_.size();
            runtime::AudioChunk tail;
            tail.sample_rate = 16000;
            tail.samples.resize(padding, 0.0F);
            process_audio_chunk(tail);
            auto fields = stream_steps_.back().as_object();
            fields["end_sample"] = json::Value::make_number(static_cast<double>(valid_samples));
            fields["time_seconds"] = json::Value::make_number(static_cast<double>(valid_samples) / 16000.0);
            fields["padded_samples"] = json::Value::make_number(static_cast<double>(padding));
            stream_steps_.back() = json::Value::make_object(std::move(fields));
            result.output_artifacts.push_back(runtime::make_text_artifact(runtime::ArtifactKind::Custom,
                "qwen_audio_jev.decision", json::stringify(stream_steps_.back()),
                {{"schema", "qwen_audio_jev.stream_step.v1"}}));
            received_samples_ = valid_samples;
        }
        result.custom_schema_output = runtime::CustomSchemaOutput{"qwen_audio_jev.streaming.v1",
            json::Value::make_object({{"model", json::Value::make_string("qwen-audio-3.1-jev-tiny")},
                {"sample_rate", json::Value::make_number(16000)},
                {"samples", json::Value::make_number(static_cast<double>(received_samples_))},
                {"steps", json::Value::make_array(std::move(stream_steps_))}})};
        pipeline_.reset_stream();
        stream_active_ = false;
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(stream_started_));
        return result;
    }

private:
    runtime::TaskSpec task_;
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    ModelConfig config_;
    audio::WhisperLogMelExtractor frontend_;
    Pipeline pipeline_;
    Question stream_question_;
    std::vector<float> pending_;
    json::Value::Array stream_steps_;
    int64_t prefix_size_ = 0;
    int64_t completed_chunks_ = 0;
    int64_t received_samples_ = 0;
    bool stream_active_ = false;
    bool pad_final_ = false;
    std::chrono::steady_clock::time_point stream_started_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_qwen_audio_jev_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = kFamily;
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
        std::shared_ptr<const Assets> assets, std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::qwen_audio_jev
