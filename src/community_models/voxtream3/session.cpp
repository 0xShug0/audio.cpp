#include "engine/community_models/voxtream3/session.h"
#include "engine/community_models/voxtream3/generation.h"

#include "engine/framework/model_spec/package.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/streaming_tts_session.h"
#include "engine/framework/runtime/text_streaming_session.h"

#include <cmath>
#include <limits>

namespace engine::community_models::voxtream3 {
namespace {

// Native requests carry typed lists. CLI and live append options carry JSON.
std::string supplied_phonemes(const std::unordered_map<std::string, std::string> & options,
    const std::unordered_map<std::string, std::vector<std::string>> & arrays = {}) {
    const auto list = arrays.find("phonemes");
    const auto json = options.find("phonemes");
    if (list == arrays.end() && json == options.end()) return {};
    if (list != arrays.end() && json != options.end())
        throw runtime::InvalidRequestError("VoXtream3 phonemes supplied twice");
    std::string result;
    const auto append = [&](const std::string & chunk) {
        auto phones = text::normalization::prepare_text(chunk, {text::normalization::UnicodeForm::Preserve});
        if (phones.empty()) throw runtime::InvalidRequestError("VoXtream3 phonemes entries must not be empty");
        if (!result.empty()) result += ' ';
        result += phones;
    };
    if (list != arrays.end()) {
        for (const auto & chunk : list->second) append(chunk);
    } else {
        io::json::Value values;
        try {
            values = io::json::parse(json->second);
        } catch (const std::runtime_error &) {
            throw runtime::InvalidRequestError("VoXtream3 phonemes must be a JSON array of strings");
        }
        if (!values.is_array()) throw runtime::InvalidRequestError("VoXtream3 phonemes must be a JSON array of strings");
        for (const auto & entry : values.as_array()) {
            if (!entry.is_string()) throw runtime::InvalidRequestError("VoXtream3 phonemes entries must be strings");
            append(entry.as_string());
        }
    }
    if (result.empty()) throw runtime::InvalidRequestError("VoXtream3 phonemes must contain at least one entry");
    return result;
}

struct VoxtreamAssets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> weights;
    io::json::Value vocabulary;
    std::vector<std::string> languages;
};

std::shared_ptr<const VoxtreamAssets> load_assets(const std::filesystem::path & path) {
    auto result = std::make_shared<VoxtreamAssets>();
    result->resources = model_spec::load_resource_bundle_for_family(path, "voxtream3");
    result->weights = result->resources.open_tensor_source("model_weights");
    const auto config = result->resources.parse_json("config");
    if (io::json::require_string(config, "dep_former_head") != "mog" ||
        io::json::require_i64(config, "mog_ar_levels") != 3 ||
        io::json::require_i64(config, "mog_input_codebooks") != 28 ||
        io::json::require_i64(config, "num_codebooks") != 32) {
        throw std::runtime_error("VoXtream3 requires the three-level continuous MoG checkpoint");
    }
    result->languages = io::json::require_string_array(config, "languages");
    result->vocabulary = result->resources.parse_json("phoneme_vocab");
    return result;
}

class VoxtreamSession final : public runtime::RuntimeSessionBase,
                              public runtime::IOfflineVoiceTaskSession,
                              public runtime::StreamingTtsSessionBase,
                              public runtime::ITextStreamingVoiceTaskSession {
public:
    VoxtreamSession(runtime::TaskSpec task, const runtime::SessionOptions & options,
        std::shared_ptr<const VoxtreamAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "voxtream3", "VoXtream3");
        const auto storage = assets::parse_tensor_storage_type(
            runtime::find_option(options.options, {"voxtream3.weight_type"}).value_or("native"));
        const auto slots = runtime::parse_i64_option(options.options, {"voxtream3.voice_cache_slots"}).value_or(4);
        if (slots < 0) throw std::runtime_error("VoXtream3 voice_cache_slots must be non-negative");
        generator_ = std::make_unique<GeneratorRuntime>(execution_context(), assets_->weights, assets_->vocabulary,
            assets_->languages, assets_->resources.require_file("espeak_phontab").parent_path(),
            storage, static_cast<size_t>(slots));
    }

    std::string family() const override { return "voxtream3"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }

    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "VoXtream3");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        if (task_.mode != runtime::RunMode::Offline) throw std::runtime_error("VoXtream3 run requires an offline session");
        return synthesize(request, false);
    }

    void start_text_stream(const runtime::TaskRequest & request) override {
        require_prepared("VoXtream3 text streaming");
        if (task_.mode != runtime::RunMode::Streaming) throw std::runtime_error("VoXtream3 text streaming requires a streaming session");
        const auto parsed = parse_request(request);
        text_stream_begin_ = std::chrono::steady_clock::now();
        reset_text_stream();
        generator_->begin(*parsed.reference, parsed.language, parsed.options);
        text_stream_active_ = true;
        if (!parsed.phonemes.empty() || (request.text_input && !request.text_input->text.empty()))
            generator_->append_text(request.text_input ? request.text_input->text : "", parsed.language, false, parsed.phonemes);
    }

    void append_text(const runtime::Transcript & chunk,
        const std::unordered_map<std::string, std::string> & options, bool final) override {
        if (!text_stream_active_ || text_stream_final_) throw std::runtime_error("VoXtream3 text stream is not accepting input");
        for (const auto & [key, value] : options) {
            if (key == "phonemes") continue;
            if (key != "speaking_rate") throw runtime::InvalidRequestError("VoXtream3 live controls support speaking_rate and phonemes only");
            generator_->update_speaking_rate(runtime::parse_finite_float_option(options, {key}).value());
            (void)value;
        }
        generator_->append_text(chunk.text, chunk.language, final, supplied_phonemes(options));
        text_stream_final_ = final;
    }

    std::optional<runtime::StreamEvent> next_text_stream_event() override {
        if (!text_stream_active_) throw std::runtime_error("VoXtream3 text stream has not started");
        auto frame = generator_->next();
        if (!frame) return std::nullopt;
        text_stream_audio_.samples.insert(text_stream_audio_.samples.end(), frame->begin(), frame->end());
        runtime::StreamEvent event;
        event.audio_output = runtime::AudioBuffer{24000, 1, std::move(*frame)};
        return event;
    }

    runtime::TaskResult finish_text_stream() override {
        if (!text_stream_active_ || !text_stream_final_ || !generator_->completed())
            throw std::runtime_error("VoXtream3 text stream must receive final input and drain before finishing");
        runtime::TaskResult result;
        result.audio_output = std::move(text_stream_audio_);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(text_stream_begin_));
        reset_text_stream();
        return result;
    }

    void reset_text_stream() override {
        text_stream_active_ = text_stream_final_ = false;
        text_stream_audio_ = {24000, 1, {}};
        if (generator_) generator_->reset();
    }

private:
    runtime::TaskResult generate_stream(const runtime::TaskRequest & request) override { return synthesize(request, true); }
    void reset_stream_state() override { reset_text_stream(); }

    struct ParsedRequest {
        GenerationOptions options;
        const runtime::AudioBuffer * reference;
        std::string language;
        std::string phonemes;
    };

    ParsedRequest parse_request(const runtime::TaskRequest & request) const {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "VoXtream3");
        const runtime::AudioBuffer * reference = request.voice && request.voice->speaker && request.voice->speaker->audio
            ? &*request.voice->speaker->audio : request.audio_input ? &*request.audio_input : nullptr;
        if (!reference) throw runtime::InvalidRequestError("VoXtream3 requires a 1–30 second reference voice recording");
        GenerationOptions options;
        options.seed = runtime::parse_u32_option(request.options, {"seed"}).value_or(static_cast<uint32_t>(runtime::random_u64_seed()));
        options.temperature = runtime::parse_finite_float_option(request.options, {"temperature"}).value_or(0.9F);
        options.top_k = runtime::parse_i64_option(request.options, {"top_k"}).value_or(50);
        options.top_p = runtime::parse_finite_float_option(request.options, {"top_p"}).value_or(0.9F);
        options.guidance = runtime::parse_finite_float_option(request.options, {"guidance_scale"}).value_or(2);
        options.acoustic_guidance = runtime::parse_finite_float_option(request.options, {"acoustic_guidance_scale"}).value_or(2);
        options.mog_guidance = runtime::parse_finite_float_option(request.options, {"mog_guidance_scale"}).value_or(2);
        options.speaking_rate = runtime::parse_finite_float_option(request.options, {"speaking_rate"}).value_or(0);
        options.duration_sec = runtime::parse_finite_float_option(request.options, {"duration_sec"}).value_or(300);
        options.normalize_reference = runtime::parse_bool_option(
            runtime::find_option(request.options, {"normalize_reference"}).value_or("true"), "normalize_reference");
        if (options.temperature < 0 || options.top_k < 1 || options.top_p <= 0 || options.top_p > 1 ||
            options.guidance < 0 || options.acoustic_guidance < 0 || options.mog_guidance < 0 ||
            options.speaking_rate < 0 || options.duration_sec <= 0 || options.duration_sec > 300) {
            throw runtime::InvalidRequestError("VoXtream3 sampling, guidance, rate, or duration option is out of range");
        }
        const auto language = runtime::find_option(request.options, {"language"}).value_or(request.text_input ? request.text_input->language : "en");
        return {options, reference, language, supplied_phonemes(request.options, request.option_arrays)};
    }

    runtime::TaskResult synthesize(const runtime::TaskRequest & request, bool streaming) {
        require_prepared("VoXtream3 synthesis");
        const auto begin = std::chrono::steady_clock::now();
        if (!request.text_input || request.text_input->text.empty()) throw runtime::InvalidRequestError("VoXtream3 requires non-empty text");
        const auto parsed = parse_request(request);
        const auto options = parsed.options;
        const auto * reference = parsed.reference;
        const auto & language = parsed.language;
        runtime::AudioBuffer audio{24000, 1, {}};
        const auto emit = [&](const std::vector<float> & samples) {
            audio.samples.insert(audio.samples.end(), samples.begin(), samples.end());
            if (streaming && stream_event_sink()) {
                runtime::StreamEvent event;
                event.audio_output = runtime::AudioBuffer{24000, 1, samples};
                stream_event_sink()(event);
            }
        };
        // Upstream redraws a wholly silent opening before publishing any audio.
        // After three failed draws it repeats the original seed without trimming.
        for (int attempt = 0; attempt < 4; ++attempt) {
            auto attempt_options = options;
            if (attempt < 3) attempt_options.seed += static_cast<uint32_t>(1000003 * attempt);
            generator_->begin(*reference, language, attempt_options);
            generator_->append_text(request.text_input->text, language, true, parsed.phonemes);
            bool started = attempt == 3;
            size_t silent_frames = 0;
            std::vector<float> lead_in;
            while (!generator_->completed()) {
                auto frame = generator_->next();
                if (!frame) break;
                double power = 0; for (float value : *frame) power += static_cast<double>(value) * value;
                const bool speech = power / frame->size() > 1e-5;
                if (started) emit(*frame);
                else if (speech) {
                    started = true;
                    if (!lead_in.empty()) emit(lead_in);
                    emit(*frame);
                } else if (silent_frames++ < 12) lead_in = std::move(*frame);
                else break;
            }
            if (started) break;
            debug::log_message(debug::LogLevel::Warning, "VoXtream3 silent opening; redrawing before publishing audio");
        }
        if (audio.samples.empty()) throw std::runtime_error("VoXtream3 generated no audio");
        debug::trace_log_scalar("voxtream3.seed", options.seed);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(begin));
        runtime::TaskResult result;
        result.audio_output = std::move(audio);
        return result;
    }

    runtime::TaskSpec task_;
    std::shared_ptr<const VoxtreamAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<GeneratorRuntime> generator_;
    bool text_stream_active_ = false, text_stream_final_ = false;
    runtime::AudioBuffer text_stream_audio_{24000, 1, {}};
    std::chrono::steady_clock::time_point text_stream_begin_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_voxtream3_loader() {
    runtime::SpecBackedVoiceModelConfig<VoxtreamAssets> config;
    config.family = "voxtream3";
    config.load_assets = load_assets;
    config.create_session = [](const auto & task, const auto & options, auto assets, auto contract) {
        return std::make_unique<VoxtreamSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::voxtream3
