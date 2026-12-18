#include "engine/community_models/kitten_tts/session.h"
#include "engine/framework/io/text.h"
#include "engine/framework/audio/chunking.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/text/chunking.h"

#include "engine/community_models/kitten_tts/decoder.h"
#include "engine/community_models/kitten_tts/frontend.h"
#include "engine/community_models/kitten_tts/predictor.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <cmath>
#include <numeric>

namespace engine::models::kitten_tts {

namespace {
using engine::debug::measure_ms;
constexpr int64_t kDefaultTextChunkSize = 400;
constexpr const char *kFamily = "kitten_tts";
constexpr const char *kModelName = "Kitten TTS";

std::vector<std::string> supplied_phonemes(
    const std::unordered_map<std::string, std::string> & options,
    const std::unordered_map<std::string, std::vector<std::string>> & arrays) {
    const auto it = arrays.find("phonemes");
    const auto scalar = options.find("phonemes");
    if (it != arrays.end() && scalar != options.end()) throw engine::runtime::InvalidRequestError("Kitten phonemes was supplied twice");
    std::vector<std::string> chunks;
    if (it != arrays.end()) chunks = it->second;
    else if (scalar != options.end()) {
        // CLI/server option maps transport JSON arrays as strings; the native
        // C++/C API has typed option_arrays. Both represent the same contract.
        const auto values = engine::io::json::parse(scalar->second);
        for (const auto & value : values.as_array()) chunks.push_back(value.as_string());
    } else return chunks;
    if (chunks.empty()) throw engine::runtime::InvalidRequestError("Kitten phonemes must contain at least one chunk");
    for (const auto & chunk : chunks) {
        if (engine::io::trim_ascii_whitespace(chunk).empty()) throw engine::runtime::InvalidRequestError("Kitten phoneme chunks must not be empty");
    }
    return chunks;
}

std::filesystem::path session_path(const runtime::SessionOptions &options, const char *key) {
    const auto found = options.options.find(key);
    return found == options.options.end() ? std::filesystem::path{} : std::filesystem::path(found->second);
}

std::string request_cache_key(const runtime::Transcript &text, const KittenFrontendSessionState &state) {
    return state.voice_id + ":" + state.language_code + ":" + std::to_string(state.speaking_rate) + ":" +
           std::to_string(text.text.size()) + ":" + text.text;
}

std::optional<runtime::VoiceCondition> voice_with_request_options(
    const std::optional<runtime::VoiceCondition> &voice,
    const std::unordered_map<std::string, std::string> &options) {
    const auto rate = runtime::parse_positive_finite_float_option(options, {"speed"});
    const auto voice_id = runtime::find_option(options, {"voice_id"});
    const auto language = runtime::find_option(options, {"language"});
    if (!rate.has_value() && !voice_id.has_value() && !language.has_value()) {
        return voice;
    }
    auto resolved = voice.value_or(runtime::VoiceCondition{});
    if (language && (!resolved.style || !resolved.style->language)) {
        if (!resolved.style) resolved.style = runtime::StyleCondition{};
        resolved.style->language = *language;
    }
    if (voice_id.has_value() && (!resolved.speaker.has_value() || !resolved.speaker->cached_voice_id.has_value())) {
        if (!resolved.speaker.has_value()) resolved.speaker = runtime::VoiceReference{};
        resolved.speaker->cached_voice_id = *voice_id;
    }
    if (rate.has_value() && (!resolved.style.has_value() || !resolved.style->speaking_rate.has_value())) {
        if (!resolved.style.has_value()) resolved.style = runtime::StyleCondition{};
        resolved.style->speaking_rate = *rate;
    }
    return resolved;
}

} // namespace

KittenTTSSession::KittenTTSSession(runtime::TaskSpec task, runtime::SessionOptions options,
                                   std::shared_ptr<const KittenAssets> assets,
                                   std::shared_ptr<const engine::model_spec::ModelContract> contract)
    : RuntimeSessionBase(options), task_(std::move(task)), assets_(std::move(assets)), contract_(std::move(contract)) {
    if (!assets_ || !assets_->model_weights) {
        throw std::runtime_error("Kitten TTS session requires loaded assets");
    }
    if (contract_ == nullptr) {
        throw std::runtime_error("Kitten TTS session requires a model contract");
    }
    runtime::validate_spec_backed_session_options(RuntimeSessionBase::options(), *contract_, kFamily, kModelName);
    if (task_.task != runtime::VoiceTaskKind::Tts) {
        throw std::runtime_error("Kitten TTS only supports tts tasks");
    }
    if (task_.mode != runtime::RunMode::Offline) {
        throw std::runtime_error("Kitten TTS only supports offline sessions");
    }
    phonemizer_ = std::make_unique<engine::audio::EspeakPhonemizer>(
        session_path(options, "kitten_tts.espeak_library_path"), session_path(options, "kitten_tts.espeak_data_path"),
        std::vector<std::string>{"en-us"});
    const auto &session_options = RuntimeSessionBase::options().options;
    using T = engine::assets::TensorStorageType;
    matmul_weight_storage_type_ =
        runtime::parse_tensor_storage_option(session_options, "kitten_tts.weight_type", matmul_weight_storage_type_,
                                             {T::Native, T::F32, T::F16, T::BF16, T::Q8_0});
    conv_weight_storage_type_ = runtime::parse_tensor_storage_option(
        session_options, "kitten_tts.conv_weight_type", conv_weight_storage_type_, {T::Native, T::F32, T::F16});
    weights_ =
        load_kitten_backend_weights(*assets_, execution_context().backend(), execution_context().backend_type(),
                                    matmul_weight_storage_type_, conv_weight_storage_type_, weight_context_bytes_);
    const auto graph_capacity_mode = runtime::resolve_graph_capacity_mode(
        RuntimeSessionBase::options(), runtime::GraphCapacityMode::Grow, {"kitten_tts.graph_capacity_mode"});
    if (graph_capacity_mode == runtime::GraphCapacityMode::Unsupported) {
        throw engine::runtime::InvalidRequestError("Kitten TTS graph_capacity_mode=unsupported is not implemented");
    }
    graph_capacity_controller_ = runtime::GraphCapacityController(graph_capacity_mode);
    fixed_token_capacity_ = runtime::parse_positive_i64_option(session_options, {"kitten_tts.max_input_tokens"},
                                                               std::min<int64_t>(512, weights_->context_length));
    pre_tail_token_capacity_ = runtime::parse_i64_option(session_options, {"kitten_tts.pre_tail_tokens"}).value_or(0);
    if (pre_tail_token_capacity_ < 0) {
        throw engine::runtime::InvalidRequestError("kitten_tts.pre_tail_tokens must be non-negative");
    }
    rng_seed_ = runtime::random_u64_seed();
    if (fixed_token_capacity_ > weights_->context_length) {
        throw engine::runtime::InvalidRequestError("Kitten fixed token capacity exceeds model context length");
    }
    if (pre_tail_token_capacity_ > 0 && pre_tail_token_capacity_ < fixed_token_capacity_) {
        throw engine::runtime::InvalidRequestError("Kitten pre-tail token capacity must be at least max_input_tokens");
    }
    if (pre_tail_token_capacity_ > weights_->context_length) {
        throw engine::runtime::InvalidRequestError("Kitten pre-tail token capacity exceeds model context length");
    }
}

KittenTTSSession::~KittenTTSSession() = default;

const engine::audio::EspeakPhonemizer & KittenTTSSession::phonemizer_for(const std::string & language) {
    if (assets_->route->variant == KittenVariant::Mini08 || language == "en") return *phonemizer_;
    auto & entry = language_phonemizers_[language];
    if (!entry) {
        const auto espeak_voice = language == "pt" ? "pt-br" : language;
        entry = std::make_unique<engine::audio::EspeakPhonemizer>(
            session_path(options(), "kitten_tts.espeak_library_path"),
            session_path(options(), "kitten_tts.espeak_data_path"), std::vector<std::string>{espeak_voice});
    }
    return *entry;
}

std::string KittenTTSSession::family() const { return kFamily; }

runtime::VoiceTaskKind KittenTTSSession::task_kind() const { return task_.task; }

runtime::RunMode KittenTTSSession::run_mode() const { return task_.mode; }

runtime::MappedGraphCapacityAdapter KittenTTSSession::make_graph_capacity_adapter() {
    return runtime::MappedGraphCapacityAdapter(
        fixed_token_capacity_, fixed_token_capacity_,
        [this](int64_t request_size) {
            if (request_size <= 0) {
                throw std::runtime_error("Kitten graph capacity request size must be positive");
            }
            if (request_size > weights_->context_length) {
                throw engine::runtime::InvalidRequestError("Kitten request exceeds model context length");
            }
            return request_size;
        },
        [this]() { return prepared_graph_capacities(); },
        [this](int64_t capacity) { prepare_graph_capacity(capacity); });
}

std::vector<int64_t> KittenTTSSession::prepared_graph_capacities() const {
    std::vector<int64_t> capacities;
    if (prepared_predictor_ && prepared_session_capacity_ > 0) {
        capacities.push_back(prepared_session_capacity_);
    }
    return capacities;
}

KittenTTSSession::DecoderCapacityContract
KittenTTSSession::make_decoder_capacity_contract(int64_t decoder_frame_capacity) const {
    if (decoder_frame_capacity <= 0) {
        throw std::runtime_error("Kitten decoder frame capacity must be positive");
    }
    DecoderCapacityContract contract = {};
    contract.decoder_frame_capacity = decoder_frame_capacity;
    contract.conditioning_sample_capacity = contract.decoder_frame_capacity * 300;
    const int64_t pad = weights_->decoder.generator.gen_istft_n_fft / 2;
    contract.conditioning_frame_capacity =
        1 + (contract.conditioning_sample_capacity + 2 * pad - weights_->decoder.generator.gen_istft_n_fft) /
                weights_->decoder.generator.gen_istft_hop_size;
    if (contract.conditioning_sample_capacity <= 0 || contract.conditioning_frame_capacity <= 0) {
        throw std::runtime_error("Kitten decoder capacity contract overflowed");
    }
    return contract;
}

void KittenTTSSession::prepare_graph_capacity(int64_t capacity) {
    if (capacity <= 0) {
        throw std::runtime_error("Kitten graph capacity must be positive");
    }
    if (capacity > weights_->context_length) {
        throw std::runtime_error("Kitten graph capacity exceeds model context length");
    }
    if (prepared_predictor_ && prepared_session_capacity_ >= capacity) {
        return;
    }
    const int threads = std::max(1, execution_context().config().threads);
    const bool use_device_backend = !execution_context().uses_host_graph_plan();
    ggml_backend_t backend = execution_context().backend();
    const int64_t plbert_fixed_token_capacity = capacity;
    const int64_t predictor_pre_tail_capacity = pre_tail_token_capacity_ > 0 ? pre_tail_token_capacity_ : capacity;
    prepared_predictor_.reset();
    prepared_session_capacity_ = 0;
    double build_ms = 0.0;
    KittenPredictorGraphConfig predictor_graph_config;
    predictor_graph_config.duration_graph_bytes = predictor_duration_graph_bytes_;
    predictor_graph_config.text_graph_bytes = predictor_text_graph_bytes_;
    predictor_graph_config.tail_graph_bytes = predictor_tail_graph_bytes_;
    build_ms = measure_ms([&]() {
        prepared_predictor_ = std::make_unique<KittenPredictorRuntime>(
            weights_, backend, threads, use_device_backend, plbert_fixed_token_capacity, predictor_pre_tail_capacity,
            predictor_graph_config);
    });
    prepared_session_capacity_ = capacity;
    engine::debug::timing_log_scalar("kitten.prepare.predictor.graph.build_ms", build_ms);
}

void KittenTTSSession::prepare_decoder_graph_capacity(int64_t capacity) {
    if (capacity <= 0) {
        throw std::runtime_error("Kitten decoder graph capacity must be positive");
    }
    if (prepared_decoder_ && prepared_decoder_capacity_ == capacity) {
        return;
    }
    const int threads = std::max(1, execution_context().config().threads);
    const bool use_device_backend = !execution_context().uses_host_graph_plan();
    ggml_backend_t backend = execution_context().backend();
    const DecoderCapacityContract contract = make_decoder_capacity_contract(capacity);
    double build_ms = 0.0;
    KittenStyleTTS2DecoderCapacityContract decoder_contract;
    decoder_contract.decoder_frames = contract.decoder_frame_capacity;
    decoder_contract.conditioning_frames = contract.conditioning_frame_capacity;
    if (prepared_decoder_) {
        build_ms = measure_ms([&]() { prepared_decoder_->prepare(decoder_contract); });
    } else {
        build_ms = measure_ms([&]() {
            prepared_decoder_ = std::make_unique<KittenStyleTTS2DecoderRuntime>(weights_, backend, threads, use_device_backend,
                                                                       rng_seed_, decoder_contract);
        });
    }
    prepared_decoder_capacity_ = capacity;
    prepared_decoder_context_ = contract;
    engine::debug::timing_log_scalar("kitten.prepare.decoder_runtime_build_ms", build_ms);
}

void KittenTTSSession::prepare(const runtime::SessionPreparationRequest &request) {
    // Published GGUF contracts may predate the option-map voice selector.
    auto validation_options = request.options;
    validation_options.erase("voice_id");
    runtime::validate_spec_backed_request_options(validation_options, request.option_arrays, *contract_, kModelName);
    const auto voice = voice_with_request_options(request.voice, request.options);
    auto adapter = make_graph_capacity_adapter();
    int64_t request_size = 0;
    if (request.text.has_value()) {
        const int64_t text_chunk_size =
            engine::text::parse_text_chunk_size_override(request.options).value_or(kDefaultTextChunkSize);
        const auto chunk_mode = engine::text::parse_text_chunk_mode_override(request.options)
                                    .value_or(engine::text::TextChunkMode::Default);
        const auto phoneme_chunks = supplied_phonemes(request.options, request.option_arrays);
        const auto text_chunks = !phoneme_chunks.empty() ? std::vector<std::string>(phoneme_chunks.size(), request.text->text) :
            engine::text::split_text_chunks(request.text->text, text_chunk_size, chunk_mode);
        size_t chunk_index = 0;
        for (const auto &chunk : text_chunks) {
            const auto phonemes = phoneme_chunks.empty() ? std::nullopt : std::optional<std::string_view>(phoneme_chunks[chunk_index++]);
            runtime::SessionPreparationRequest chunk_request = request;
            chunk_request.text = runtime::Transcript{chunk, request.text->language};
            const auto frontend_state =
                resolve_kitten_frontend_session_state(chunk_request.text, voice, *assets_);
            const auto input = build_kitten_synthesis_input(*chunk_request.text, frontend_state, *assets_,
                phonemizer_for(frontend_state.language_code), phonemes);
            request_size = std::max(request_size, static_cast<int64_t>(input.input_ids.size()));
        }
    }
    if (request_size > 0) {
        graph_capacity_controller_.ensure_prepared(adapter, request_size);
    }
    mark_prepared();
}

runtime::TaskResult KittenTTSSession::run(const runtime::TaskRequest &request) {
    require_prepared("Kitten TTS run()");
    if (!request.text_input.has_value()) {
        throw engine::runtime::InvalidRequestError("Kitten TTS run requires text_input");
    }
    auto validation_options = request.options;
    validation_options.erase("voice_id");
    runtime::validate_spec_backed_request_options(validation_options, request.option_arrays, *contract_, kModelName);
    const auto voice = voice_with_request_options(request.voice, request.options);

    rng_seed_ = runtime::parse_u64_option(request.options, {"seed"}).value_or(runtime::random_u64_seed());
    if (prepared_decoder_) prepared_decoder_->set_seed(rng_seed_);
    engine::debug::trace_log_scalar("kitten.generation.seed", rng_seed_);

    const int64_t text_chunk_size =
        engine::text::parse_text_chunk_size_override(request.options).value_or(kDefaultTextChunkSize);
    const auto chunk_mode =
        engine::text::parse_text_chunk_mode_override(request.options).value_or(engine::text::TextChunkMode::Default);
    const auto phoneme_chunks = supplied_phonemes(request.options, request.option_arrays);
    const auto text_chunk_requests = !phoneme_chunks.empty() ? std::vector<runtime::TaskRequest>(phoneme_chunks.size(), request) :
        runtime::chunk_text_request(request, text_chunk_size, chunk_mode);
    engine::debug::trace_log_scalar("kitten.text_chunk_size", text_chunk_size);
    engine::debug::trace_log_scalar("kitten.text_chunk_mode", engine::text::text_chunk_mode_name(chunk_mode));
    engine::debug::trace_log_scalar("kitten.text_chunk_count", static_cast<int64_t>(text_chunk_requests.size()));
    double frontend_ms = 0.0;
    double inference_ms = 0.0;
    double predictor_ms = 0.0;
    double decoder_ms = 0.0;
    runtime::AudioBuffer merged_audio;
    size_t chunk_index = 0;
    for (const auto &chunk_request : text_chunk_requests) {
        const auto phonemes = phoneme_chunks.empty() ? std::nullopt : std::optional<std::string_view>(phoneme_chunks[chunk_index++]);
        const auto frontend_state =
            resolve_kitten_frontend_session_state(chunk_request.text_input, voice, *assets_);
        const std::string cache_key = request_cache_key(*chunk_request.text_input, frontend_state) +
            (phonemes ? "\nphonemes:" + std::string(*phonemes) : "");
        KittenSynthesisInput input;
        frontend_ms += measure_ms([&]() {
            if (!cache_key.empty() && cached_input_ && cache_key == cached_request_key_) {
                input = *cached_input_;
                return;
            }
            input = build_kitten_synthesis_input(*chunk_request.text_input, frontend_state, *assets_,
                phonemizer_for(frontend_state.language_code), phonemes);
            if (!cache_key.empty()) {
                cached_request_key_ = cache_key;
                cached_input_ = std::make_unique<KittenSynthesisInput>(input);
            }
        });

        const auto inference_started = std::chrono::steady_clock::now();
        auto adapter = make_graph_capacity_adapter();
        const int64_t request_size = static_cast<int64_t>(input.input_ids.size());
        graph_capacity_controller_.ensure_prepared(adapter, request_size);
        const int64_t selected_capacity = graph_capacity_controller_.select_capacity_for_run(adapter, request_size);
        if (!prepared_predictor_ || prepared_session_capacity_ != selected_capacity) {
            throw std::runtime_error("Kitten selected graph capacity was not prepared");
        }

        PredictorOutputs predictor;
        predictor_ms += measure_ms(
            [&]() { predictor = prepared_predictor_->predict(input.input_ids, input.style, input.speaking_rate); });
        const int64_t decoder_request_size = predictor.decoder_x_cols;
        if (predictor.decoder_x_on_backend && predictor.borrowed_decoder_x_tensor == nullptr) {
            throw std::runtime_error("Kitten predictor reported backend decoder "
                                     "features without a tensor");
        }
        if (decoder_request_size <= 0) {
            throw std::runtime_error("Kitten predictor produced invalid decoder request size");
        }
        if (static_cast<int64_t>(predictor.f0_curve.size()) != decoder_request_size) {
            throw std::runtime_error("Kitten predictor decoder and f0 frame counts diverged");
        }
        if (!prepared_decoder_ || prepared_decoder_capacity_ != decoder_request_size) {
            prepare_decoder_graph_capacity(decoder_request_size);
        }
        if (!prepared_decoder_ || prepared_decoder_context_.decoder_frame_capacity <= 0 ||
            decoder_request_size != prepared_decoder_context_.decoder_frame_capacity) {
            throw std::runtime_error("Kitten decoder runtime was not prepared");
        }
        std::vector<float> audio;
        decoder_ms += measure_ms([&]() { audio = prepared_decoder_->decode(predictor, input.style); });
        if (assets_->route->variant == KittenVariant::Mini2) {
            const int64_t duration = std::accumulate(predictor.durations.begin(), predictor.durations.end(), int64_t{0});
            if (duration <= 0) throw std::runtime_error("Kitten predictor returned no duration frames");
            const int64_t samples_per_frame = std::max<int64_t>(1, std::llround(static_cast<double>(audio.size()) / duration));
            const int64_t lead = merged_audio.samples.empty() ? 0 : std::max<int64_t>(0, predictor.durations.front() - 1) * samples_per_frame;
            const int64_t tail = std::max<int64_t>(0, predictor.durations.back() - 1) * samples_per_frame;
            for (auto & sample : audio) sample = std::clamp(sample, -1.0f, 1.0f);
            if (lead + tail + samples_per_frame < static_cast<int64_t>(audio.size())) {
                audio = std::vector<float>(audio.begin() + lead, audio.end() - tail);
            }
            const size_t fade = std::min<size_t>(120, audio.size() / 8);
            if (fade > 1) {
                const auto window = engine::audio::make_linear_fade_window(static_cast<int64_t>(2 * fade), static_cast<int64_t>(fade));
                for (size_t i = 0; i < fade; ++i) {
                    audio[i] *= window[i];
                    audio[audio.size() - fade + i] *= window[fade + i];
                }
            }
            if (!merged_audio.samples.empty()) merged_audio.samples.insert(merged_audio.samples.end(), 3600, 0.0f);
        } else {
            if (audio.size() <= 5000) {
                throw std::runtime_error("Kitten decoder output is too short for reference tail trim");
            }
            audio.resize(audio.size() - 5000);
        }
        const auto inference_ended = std::chrono::steady_clock::now();
        inference_ms += std::chrono::duration<double, std::milli>(inference_ended - inference_started).count();
        runtime::append_audio_buffer(merged_audio, runtime::AudioBuffer{24000, 1, std::move(audio)});
    }

    runtime::TaskResult result;
    result.audio_output = std::move(merged_audio);
    const double wall_ms = frontend_ms + inference_ms;
    engine::debug::timing_log_scalar("kitten.frontend_ms", frontend_ms);
    engine::debug::timing_log_scalar("kitten.inference_ms", inference_ms);
    engine::debug::timing_log_scalar("kitten.predictor_ms", predictor_ms);
    engine::debug::timing_log_scalar("kitten.decoder_ms", decoder_ms);
    engine::debug::timing_log_scalar("session.wall_ms", wall_ms);
    return result;
}

std::shared_ptr<runtime::IVoiceModelLoader> make_kitten_tts_loader() {
    runtime::SpecBackedVoiceModelConfig<KittenAssets> config;
    config.family = kFamily;
    config.load_assets = [](const std::filesystem::path &model_path) { return load_kitten_assets(model_path); };
    config.create_session = [](const runtime::TaskSpec &task, const runtime::SessionOptions &options,
                               std::shared_ptr<const KittenAssets> assets,
                               std::shared_ptr<const engine::model_spec::ModelContract> contract) {
        return std::make_unique<KittenTTSSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

} // namespace engine::models::kitten_tts
