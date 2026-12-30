#include "engine/community_models/parakeet_tdt/session.h"
#include "engine/community_models/parakeet_tdt/routing.h"
#include "engine/community_models/parakeet_tdt/word_timestamps.h"

#include "engine/framework/assets/bundled_assets.h"
#include "engine/framework/audio/chunking.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::community_models::parakeet_tdt {
namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t kDefaultWeightContextBytes = 8ull * 1024ull * 1024ull;
constexpr size_t kDefaultEncoderGraphArenaBytes = 32ull * 1024ull * 1024ull;
constexpr size_t kDefaultDecoderGraphArenaBytes = 32ull * 1024ull * 1024ull;
constexpr float kDefaultCenterDurationSec = 2.0f;
constexpr float kDefaultLeftContextSec = 10.0f;
constexpr float kDefaultRightContextSec = 2.0f;
constexpr float kDefaultAudioChunkThresholdSec = 30.0f;
constexpr float kDefaultVadChunkDurationSec = 30.0f;
constexpr float kMinimumPositiveDurationSec = 0.001f;
// vad_speech_recovery: the decoder can fall silent inside a VAD chunk and stay silent for a sentence or more. Speech of
// at least kMissedSpeechSec without a word is cut at its pauses and decoded once more, unless a part is shorter than
// kMinRetrySec or fills more than kMaxRetryShare of its chunk.
constexpr double kMissedSpeechSec = 2.0;
constexpr double kRetryPauseSec = 0.5;
constexpr double kRetryPaddingSec = 0.1;
constexpr double kMinRetrySec = 1.0;
constexpr double kMaxRetryShare = 0.9;

std::shared_ptr<const ParakeetTDTAssets> require_assets(std::shared_ptr<const ParakeetTDTAssets> assets) {
    if (assets == nullptr) {
        throw std::runtime_error("Parakeet TDT session requires assets");
    }
    return assets;
}

std::shared_ptr<const engine::model_spec::ModelContract> require_contract(
    std::shared_ptr<const engine::model_spec::ModelContract> contract) {
    if (contract == nullptr) {
        throw std::runtime_error("Parakeet TDT session requires a model contract");
    }
    return contract;
}

void validate_session_option_keys(
    const runtime::SessionOptions & options,
    const engine::model_spec::ModelContract & contract) {
    auto validation_options = options;
    // Older standalone GGUF packages embed a v1 contract that predates native
    // Parakeet VAD wiring. Keep those packages usable while validating the
    // option against current local specs.
    const std::string vad_key = contract.metadata.family + ".vad_model_path";
    if (contract.session_option_keys.find(vad_key) ==
        contract.session_option_keys.end()) {
        validation_options.options.erase(vad_key);
    }
    // Validated by the offline session; older embedded GGUF specs lack this key.
    validation_options.options.erase(contract.metadata.family + ".long_form_strategy");
    const std::string family_prefix = contract.metadata.family + ".";
    for (const auto & [key, _] : validation_options.options) {
        if (key.rfind(family_prefix, 0) == 0 &&
            contract.session_option_keys.find(key) == contract.session_option_keys.end()) {
            throw std::runtime_error("unknown Parakeet TDT session option: " + key);
        }
    }
}

std::unordered_map<std::string, std::string> normalize_request_options(
    std::unordered_map<std::string, std::string> options,
    const engine::model_spec::ModelContract & contract) {
    options = runtime::apply_option_v1_compatibility(
        std::move(options),
        {
            {"audio_chunk_seconds", "audio_chunk_duration_sec"},
            {"audio_chunk_duration_seconds", "audio_chunk_duration_sec"},
            {"audio_chunk_duration", "audio_chunk_duration_sec"},
        },
        "Parakeet TDT",
        "request");
    auto validation_options = options;
    // Older standalone GGUF packages embed a v1 contract that predates native
    // Parakeet VAD request controls. Keep those packages usable while still
    // rejecting unrelated unknown request options.
    if (contract.request_option_keys.find("audio_chunk_mode") ==
        contract.request_option_keys.end()) {
        validation_options.erase("audio_chunk_mode");
    }
    if (contract.request_option_keys.find("audio_chunk_duration_sec") ==
        contract.request_option_keys.end()) {
        validation_options.erase("audio_chunk_duration_sec");
    }
    if (contract.metadata.family == "parakeet_tdt") {
        for (const auto * key : {"vad_speech_recovery", "word_end_strategy"}) {
            if (contract.request_option_keys.find(key) == contract.request_option_keys.end()) {
                validation_options.erase(key);
            }
        }
    }
    if (const auto value = runtime::find_option(options, {"vad_speech_recovery"})) {
        (void)runtime::parse_bool_option(*value, "vad_speech_recovery");
    }
    // The CLI injects this for --words-out; Parakeet already produces timestamps.
    if (const auto value = runtime::find_option(options, {"return_timestamps"})) {
        (void)runtime::parse_bool_option(*value, "return_timestamps");
    }
    if (contract.request_option_keys.find("return_timestamps") == contract.request_option_keys.end()) {
        validation_options.erase("return_timestamps");
    }
    runtime::validate_spec_backed_request_options(
        validation_options,
        contract,
        "Parakeet TDT");
    return options;
}

bool use_flash_attention(const runtime::SessionOptions & options, const std::string & prefix) {
    const auto value =
        runtime::find_option(options.options, {prefix + "perf_mode"}).value_or("off");
    if (value == "off") {
        return false;
    }
    if (value == "flash_attention") {
        return true;
    }
    throw std::runtime_error(
        prefix + "perf_mode must be 'off' or 'flash_attention'");
}

engine::assets::TensorStorageType option_weight_type(
    const runtime::SessionOptions & options,
    const std::string & key,
    engine::assets::TensorStorageType fallback) {
    const auto it = options.options.find(key);
    if (it == options.options.end()) { return fallback; }
    return engine::assets::parse_tensor_storage_type(it->second);
}

void validate_matmul_weight_storage(engine::assets::TensorStorageType storage_type, std::string_view option_name) {
    if (storage_type == engine::assets::TensorStorageType::Native ||
        storage_type == engine::assets::TensorStorageType::F32 ||
        storage_type == engine::assets::TensorStorageType::F16 ||
        storage_type == engine::assets::TensorStorageType::BF16 ||
        storage_type == engine::assets::TensorStorageType::Q8_0) { return; }
    throw std::runtime_error(std::string(option_name) + " supports only native, f32, f16, bf16, and q8_0");
}

void validate_conv_weight_storage(engine::assets::TensorStorageType storage_type, std::string_view option_name) {
    if (storage_type == engine::assets::TensorStorageType::Native ||
        storage_type == engine::assets::TensorStorageType::F32 ||
        storage_type == engine::assets::TensorStorageType::F16) { return; }
    throw std::runtime_error(std::string(option_name) + " supports only native, f32, and f16");
}

int64_t frontend_frames_for_samples(
    int64_t interleaved_samples,
    int channels,
    int source_sample_rate,
    const ParakeetFrontendConfig & config) {
    if (interleaved_samples <= 0 || channels <= 0 || source_sample_rate <= 0) { return 0; }
    const int64_t source_frames = interleaved_samples / channels;
    const double resampled =
        static_cast<double>(source_frames) * static_cast<double>(config.sample_rate) / static_cast<double>(source_sample_rate);
    const int64_t samples = static_cast<int64_t>(std::ceil(resampled));
    return samples / config.hop_length + 1;
}

float duration_option(
    const runtime::SessionOptions& options,
    std::string_view key,
    float fallback,
    float minimum) {
    const float value = runtime::parse_finite_float_option(options.options, {key}).value_or(fallback);
    if (value < minimum) {
        throw std::runtime_error(
            std::string(key) + " must be at least " + std::to_string(minimum));
    }
    return value;
}

void validate_duration_contract_options(const runtime::SessionOptions& options, const std::string & prefix) {
    (void)duration_option(
        options,
        prefix + "audio_chunk_duration_sec",
        kDefaultCenterDurationSec,
        kMinimumPositiveDurationSec);
    (void)duration_option(
        options,
        prefix + "left_context_sec",
        kDefaultLeftContextSec,
        0.f);
    (void)duration_option(
        options,
        prefix + "right_context_sec",
        kDefaultRightContextSec,
        0.f);
    (void)duration_option(
        options,
        prefix + "audio_chunk_threshold_sec",
        kDefaultAudioChunkThresholdSec,
        kMinimumPositiveDurationSec);
}

std::string offline_mode_option(const runtime::SessionOptions& options, const std::string & prefix) {
    const auto value =
        runtime::find_option(options.options, {prefix + "offline_mode"})
            .value_or("full_context");
    if (value != "full_context" && value != "long_form" && value != "auto") {
        throw std::runtime_error(
            prefix + "offline_mode must be 'full_context', 'long_form', or 'auto'");
    }
    return value;
}

std::string streaming_attention_mode_option(const runtime::SessionOptions& options, const std::string & prefix) {
    const auto value =
        runtime::find_option(options.options, {prefix + "streaming_attention_mode"})
            .value_or("full_context");
    if (value != "full_context") {
        throw std::runtime_error(
            prefix + "streaming_attention_mode currently supports only 'full_context'");
    }
    return value;
}

std::filesystem::path default_vad_model_path() {
    return engine::assets::resolve_bundled_asset(std::filesystem::path("assets") / "framework" / "models" / "silero_vad");
}

void validate_enum_contract_options(const runtime::SessionOptions& options, const std::string & prefix) {
    (void)offline_mode_option(options, prefix);
    (void)streaming_attention_mode_option(options, prefix);
}

int64_t seconds_to_samples(float seconds, int sample_rate) {
    return static_cast<int64_t>(std::llround(
        static_cast<double>(seconds) * static_cast<double>(sample_rate)));
}

float resolve_vad_chunk_seconds(
    const std::unordered_map<std::string, std::string> & request_options,
    const std::unordered_map<std::string, std::string> & session_options,
    int sample_rate) {
    auto duration = engine::audio::parse_audio_chunk_seconds_override(request_options);
    if (!duration) {
        duration = engine::audio::parse_audio_chunk_seconds_override(session_options);
    }
    const float seconds = duration.value_or(kDefaultVadChunkDurationSec);
    if (!std::isfinite(seconds) || seconds < kMinimumPositiveDurationSec) {
        throw runtime::InvalidRequestError("Parakeet TDT audio_chunk_duration_sec must be finite and at least 0.001");
    }
    if (static_cast<double>(seconds) * sample_rate >= static_cast<double>(std::numeric_limits<int64_t>::max())) {
        throw runtime::InvalidRequestError("Parakeet TDT audio_chunk_duration_sec is too large");
    }
    return seconds;
}

}  // namespace

ParakeetTDTSessionBase::ParakeetTDTSessionBase(
    runtime::TaskSpec task,
    runtime::SessionOptions options,
    std::shared_ptr<const ParakeetTDTAssets> assets,
    std::shared_ptr<const engine::model_spec::ModelContract> contract)
    : RuntimeSessionBase(options),
      task_(task),
      assets_(require_assets(std::move(assets))),
      contract_(require_contract(std::move(contract))),
      option_prefix_(contract_->metadata.family + "."),
      weight_context_bytes_(runtime::parse_size_mb_option(options.options, {option_prefix_ + "weight_context_mb"}, kDefaultWeightContextBytes)),
      encoder_graph_arena_bytes_(runtime::parse_size_mb_option(options.options, {option_prefix_ + "encoder_graph_arena_mb"}, kDefaultEncoderGraphArenaBytes)),
      decoder_graph_arena_bytes_(runtime::parse_size_mb_option(options.options, {option_prefix_ + "decoder_graph_arena_mb"}, kDefaultDecoderGraphArenaBytes)),
      matmul_weight_storage_type_(option_weight_type(
          options,
          option_prefix_ + "matmul_weight_type",
          option_weight_type(options, option_prefix_ + "weight_type", engine::assets::TensorStorageType::Native))),
      conv_weight_storage_type_(option_weight_type(options, option_prefix_ + "conv_weight_type", engine::assets::TensorStorageType::Native)),
      encoder_flash_attention_(use_flash_attention(options, option_prefix_)),
      frontend_(assets_) {
    if (task_.task != runtime::VoiceTaskKind::Asr) {
        throw std::runtime_error("Parakeet TDT only supports VoiceTaskKind::Asr");
    }
    if (task_.mode != runtime::RunMode::Offline &&
        task_.mode != runtime::RunMode::Streaming) {
        throw std::runtime_error("Parakeet TDT supports offline and buffered-streaming sessions");
    }
    validate_matmul_weight_storage(matmul_weight_storage_type_, option_prefix_ + "weight_type");
    validate_conv_weight_storage(conv_weight_storage_type_, option_prefix_ + "conv_weight_type");
    validate_session_option_keys(options, *contract_);
    validate_duration_contract_options(options, option_prefix_);
    validate_enum_contract_options(options, option_prefix_);
    weights_ = load_parakeet_weights(
        *assets_,
        execution_context().backend(),
        execution_context().backend_type(),
        matmul_weight_storage_type_,
        conv_weight_storage_type_,
        weight_context_bytes_);
    encoder_ = std::make_unique<ParakeetFastConformerEncoderRuntime>(
        assets_,
        weights_,
        execution_context(),
        encoder_graph_arena_bytes_,
        encoder_flash_attention_);
    decoder_ = std::make_unique<ParakeetTDTDecoderRuntime>(
        assets_,
        weights_,
        execution_context(),
        decoder_graph_arena_bytes_);
}

ParakeetTDTSessionBase::~ParakeetTDTSessionBase() = default;

std::string ParakeetTDTSessionBase::family_impl() const { return contract_->metadata.family; }
runtime::VoiceTaskKind ParakeetTDTSessionBase::task_kind_impl() const { return task_.task; }
runtime::RunMode ParakeetTDTSessionBase::run_mode_impl() const { return task_.mode; }

ParakeetDecodeOptions ParakeetTDTSessionBase::decode_options_for_request(const runtime::TaskRequest & request) const try {
    ParakeetDecodeOptions opts;
    if (const auto value = runtime::parse_i64_option(request.options, {"max_tokens"})) {
        if (*value < 0) { throw runtime::InvalidRequestError("Parakeet TDT max_tokens must be non-negative"); }
        opts.max_tokens = *value;
    }
    if (const auto value = runtime::find_option(request.options, {"keep_language_tags"})) {
        opts.keep_language_tags = runtime::parse_bool_option(*value, "keep_language_tags");
    }
    if (const auto value = runtime::find_option(request.options, {"word_end_strategy"})) {
        opts.word_end = parse_word_end_strategy(*value);
    }
    if (assets_->hotwords) {
        opts.hotwords = assets_->hotwords->prepare(request);
    } else if (request.options.count("hotwords") || request.option_arrays.count("hotwords")) {
        throw runtime::InvalidRequestError("This package does not support hotwords");
    }
    return opts;
} catch (const std::runtime_error & error) {
    if (assets_->impl->invalid_request_errors)
        throw runtime::InvalidRequestError(error.what());
    throw;
}

ParakeetTDTOfflineSession::ParakeetTDTOfflineSession(
    runtime::TaskSpec task,
    runtime::SessionOptions options,
    std::shared_ptr<const ParakeetTDTAssets> assets,
    std::shared_ptr<const engine::model_spec::ModelContract> contract)
    : ParakeetTDTSessionBase(
          task,
          std::move(options),
          std::move(assets),
          std::move(contract)) {
    offline_mode_ = offline_mode_option(this->options(), option_prefix_);
    const auto strategy = runtime::find_option(
        this->options().options, {option_prefix_ + "long_form_strategy"}).value_or("stateful");
    if (strategy == "stateless") {
        long_form_strategy_ = LongFormStrategy::Stateless;
    } else if (strategy != "stateful") {
        throw std::runtime_error(option_prefix_ + "long_form_strategy must be 'stateful' or 'stateless'");
    }
    const int sample_rate = assets_->config.frontend.sample_rate;
    center_samples_ = seconds_to_samples(
        duration_option(
            this->options(),
            option_prefix_ + "audio_chunk_duration_sec",
            kDefaultCenterDurationSec,
            kMinimumPositiveDurationSec),
        sample_rate);
    left_context_samples_ = seconds_to_samples(
        duration_option(
            this->options(),
            option_prefix_ + "left_context_sec",
            kDefaultLeftContextSec,
            0.f),
        sample_rate);
    right_context_samples_ = seconds_to_samples(
        duration_option(
            this->options(),
            option_prefix_ + "right_context_sec",
            kDefaultRightContextSec,
            0.f),
        sample_rate);
    auto_full_context_max_samples_ = seconds_to_samples(
        duration_option(
            this->options(),
            option_prefix_ + "audio_chunk_threshold_sec",
            kDefaultAudioChunkThresholdSec,
            kMinimumPositiveDurationSec),
        sample_rate);
    vad_model_path_ =
        runtime::find_option(this->options().options, {option_prefix_ + "vad_model_path"})
            .value_or(default_vad_model_path().string());
}

std::string ParakeetTDTOfflineSession::family() const { return family_impl(); }
runtime::VoiceTaskKind ParakeetTDTOfflineSession::task_kind() const { return task_kind_impl(); }
runtime::RunMode ParakeetTDTOfflineSession::run_mode() const { return run_mode_impl(); }

void ParakeetTDTOfflineSession::prepare(const runtime::SessionPreparationRequest & request) {
    const auto prepare_start = Clock::now();
    if (!request.audio.has_value()) {
        throw std::runtime_error("Parakeet TDT prepare() requires an audio contract");
    }
    int64_t capacity_samples = request.audio->max_input_samples;
    int capacity_channels = request.audio->channels;
    int capacity_sample_rate = request.audio->sample_rate;

    // Mirror the dispatch in run(). vad and fixed take a bounded-window path
    // whatever offline_mode says, so sizing the graph from offline_mode alone
    // leaves prepare() and run() disagreeing: a long clip with
    // audio_chunk_mode=vad gets a graph built for the whole recording and
    // fails the encoder's relative-position ceiling before a chunk is cut.
    const auto chunk_mode = engine::audio::parse_audio_chunk_mode(request.options);
    const bool bounded_windows =
        chunk_mode == engine::audio::AudioChunkMode::Vad ||
        chunk_mode == engine::audio::AudioChunkMode::Fixed ||
        // run() rejects quiet_energy outright. Size it bounded so prepare() does
        // not pre-empt that with a ceiling error about input run() never encodes.
        chunk_mode == engine::audio::AudioChunkMode::QuietEnergy ||
        (chunk_mode == engine::audio::AudioChunkMode::Auto &&
         (offline_mode_ == "long_form" ||
          (offline_mode_ == "auto" &&
           // Compare durations at a common rate, matching run() after resampling.
           static_cast<double>(request.audio->max_input_samples / std::max(request.audio->channels, 1)) *
                   assets_->config.frontend.sample_rate >
               static_cast<double>(auto_full_context_max_samples_) * request.audio->sample_rate)));

    if (bounded_windows) {
        capacity_samples =
            left_context_samples_ + center_samples_ + right_context_samples_;
        capacity_channels = 1;
        capacity_sample_rate = assets_->config.frontend.sample_rate;

        // A vad window is capped at audio_chunk_duration_sec (default 30 s),
        // which is free to exceed the 14 s long-form context window.
        if (chunk_mode == engine::audio::AudioChunkMode::Vad) {
            const float chunk_seconds =
                resolve_vad_chunk_seconds(request.options, this->options().options, capacity_sample_rate);
            // The duration is a ceiling on a span, not a promise of one:
            // spans are cut from the recording, so none can be longer than
            // the recording is. Sizing from the configured duration alone
            // built a 600-second graph for a 10-second clip and failed the
            // encoder's relative-position ceiling on input that fits
            // comfortably.
            double window_seconds = static_cast<double>(chunk_seconds);
            if (request.audio->sample_rate > 0) {
                const double input_seconds =
                    static_cast<double>(request.audio->max_input_samples /
                                        std::max(request.audio->channels, 1)) /
                    static_cast<double>(request.audio->sample_rate);
                if (input_seconds > 0.0) {
                    window_seconds = std::min(window_seconds, input_seconds);
                }
            }
            capacity_samples = std::max(
                capacity_samples,
                seconds_to_samples(static_cast<float>(window_seconds), capacity_sample_rate));
        }
    }
    int64_t frames = frontend_frames_for_samples(
        capacity_samples,
        capacity_channels,
        capacity_sample_rate,
        assets_->config.frontend);

    // On a bounded path, never ask for more than the encoder can represent.
    // prepare_capacity() builds the relative positional encoding eagerly, so
    // over-sizing throws here while under-sizing only grows the graph at run
    // time. A recording longer than the ceiling but shorter than the configured
    // chunk duration -- 420 seconds with a 600-second limit -- is still cut
    // into spans that fit; failing in prepare() would reject input run()
    // handles. Full-context sizing is deliberately left alone: there the whole
    // recording really is encoded in one pass, and the early, clear error is
    // the right one.
    if (bounded_windows && assets_->config.encoder.max_position_embeddings > 0) {
        frames = std::min(frames, assets_->config.encoder.max_position_embeddings);
    }

    if (frames > 0) {
        encoder_->prepare_capacity(frames, assets_->config.frontend.feature_size);
    }
    decoder_->prepare();
    mark_prepared();
    debug::timing_log_scalar(option_prefix_ + "prepare_ms", engine::debug::elapsed_ms(prepare_start, Clock::now()));
}

runtime::TaskResult ParakeetTDTOfflineSession::run(const runtime::TaskRequest & request) {
    require_prepared("Parakeet TDT run()");
    auto normalized_request = request;
    normalized_request.options = normalize_request_options(request.options, *contract_);
    if (!normalized_request.audio_input.has_value()) {
        throw std::runtime_error("Parakeet TDT run() requires audio_input");
    }
    if (normalized_request.audio_input->sample_rate <= 0 ||
        normalized_request.audio_input->channels <= 0 ||
        normalized_request.audio_input->samples.size() %
                static_cast<size_t>(normalized_request.audio_input->channels) !=
            0) {
        throw std::runtime_error("Parakeet TDT run() received an invalid audio layout");
    }
    const auto wall_start = Clock::now();
    auto decode_options = decode_options_for_request(normalized_request);
    const int64_t source_frames =
        static_cast<int64_t>(normalized_request.audio_input->samples.size()) /
        std::max(normalized_request.audio_input->channels, 1);
    const int64_t target_samples = static_cast<int64_t>(std::ceil(
        static_cast<double>(source_frames) *
        static_cast<double>(assets_->config.frontend.sample_rate) /
        static_cast<double>(normalized_request.audio_input->sample_rate)));
    decode_options.audio_end_sample = target_samples;
    const auto chunk_mode = engine::audio::parse_audio_chunk_mode(normalized_request.options);
    if (chunk_mode == engine::audio::AudioChunkMode::QuietEnergy) {
        throw runtime::InvalidRequestError("Parakeet TDT supports audio_chunk_mode=auto, fixed, vad, or none");
    }
    runtime::TaskResult result;
    const bool use_long_form =
        chunk_mode == engine::audio::AudioChunkMode::Fixed ||
        (chunk_mode == engine::audio::AudioChunkMode::Auto &&
         (offline_mode_ == "long_form" ||
          (offline_mode_ == "auto" && target_samples > auto_full_context_max_samples_)));
    if (chunk_mode == engine::audio::AudioChunkMode::Vad) {
        result = run_vad_chunks(*normalized_request.audio_input, normalized_request.options, decode_options);
    } else if (use_long_form) {
        auto & audio = *normalized_request.audio_input;
        const int sample_rate = assets_->config.frontend.sample_rate;
        if (audio.sample_rate != sample_rate || audio.channels != 1) {
            audio.samples = engine::audio::convert_interleaved_audio_to_mono_linear_resampled(
                audio.samples, audio.sample_rate, audio.channels, sample_rate);
            audio.sample_rate = sample_rate;
            audio.channels = 1;
        }
        result = long_form_strategy_ == LongFormStrategy::Stateless
            ? run_independent_windows(audio, decode_options)
            : run_long_form(audio, decode_options);
    } else {
        const auto frontend = frontend_.extract(*normalized_request.audio_input, true);
        const auto encoded = encoder_->encode(frontend);
        auto decoded = decoder_->decode(encoded, decode_options);
        result.text_output = runtime::Transcript{decoded.text, ""};
        result.word_timestamps = std::move(decoded.word_timestamps);
    }
    // VAD mode has done this for each chunk.
    if (decode_options.word_end == ParakeetWordEnd::TokenDuration && chunk_mode != engine::audio::AudioChunkMode::Vad) {
        separate_words(
            result.word_timestamps,
            assets_->config.frontend.hop_length * assets_->config.encoder.subsampling_factor,
            target_samples);
    }
    // Internal decoding and chunk joins use frontend samples. Public spans use
    // the original request's clock, including after long-form normalization.
    if (request.audio_input->sample_rate != assets_->config.frontend.sample_rate) {
        const double scale = static_cast<double>(request.audio_input->sample_rate) /
            assets_->config.frontend.sample_rate;
        for (auto & word : result.word_timestamps) {
            word.span.start_sample = std::llround(word.span.start_sample * scale);
            word.span.end_sample = std::llround(word.span.end_sample * scale);
        }
    }
    debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start, Clock::now()));
    return result;
}

runtime::TaskResult ParakeetTDTOfflineSession::run_long_form(
    const runtime::AudioBuffer& audio,
    const ParakeetDecodeOptions& options) {
    if (audio.sample_rate != assets_->config.frontend.sample_rate ||
        audio.channels != 1) {
        throw std::runtime_error(
            "Parakeet TDT long-form mode requires mono 16 kHz audio");
    }
    if (audio.samples.empty()) {
        throw std::runtime_error("Parakeet TDT long-form mode requires non-empty audio");
    }

    decoder_->reset_state();
    std::vector<int32_t> token_ids;
    std::vector<int32_t> token_frame_indices;
    std::vector<int32_t> token_durations;
    int64_t center_start = 0;
    const int64_t total_samples = static_cast<int64_t>(audio.samples.size());
    const int64_t samples_per_frame =
        assets_->config.frontend.hop_length * assets_->config.encoder.subsampling_factor;

    while (center_start < total_samples) {
        const int64_t center_end =
            std::min(center_start + center_samples_, total_samples);
        const int64_t window_start =
            std::max<int64_t>(0, center_start - left_context_samples_);
        const int64_t window_end =
            std::min(total_samples, center_end + right_context_samples_);

        runtime::AudioBuffer window;
        window.sample_rate = audio.sample_rate;
        window.channels = 1;
        window.samples.assign(
            audio.samples.begin() + static_cast<std::ptrdiff_t>(window_start),
            audio.samples.begin() + static_cast<std::ptrdiff_t>(window_end));
        const auto features = frontend_.extract(window, true);
        const auto encoded = encoder_->encode(features);
        const int64_t local_start_frame =
            (center_start - window_start) / samples_per_frame;
        const int64_t local_end_frame = std::min<int64_t>(
            encoded.valid_frames,
            (center_end - window_start + samples_per_frame - 1) / samples_per_frame);
        const int64_t center_frames =
            std::max<int64_t>(0, local_end_frame - local_start_frame);
        if (center_frames > 0) {
            ParakeetEncodedAudio center_encoded;
            center_encoded.frames = center_frames;
            center_encoded.valid_frames = center_frames;
            center_encoded.hidden_size = encoded.hidden_size;
            const auto first = encoded.values.begin() +
                static_cast<std::ptrdiff_t>(local_start_frame * encoded.hidden_size);
            const auto last = first +
                static_cast<std::ptrdiff_t>(center_frames * encoded.hidden_size);
            center_encoded.values.assign(first, last);

            auto decode_options = options;
            if (decode_options.max_tokens > 0) {
                decode_options.max_tokens = std::max<int64_t>(
                    0,
                    decode_options.max_tokens - static_cast<int64_t>(token_ids.size()));
            }
            if (decode_options.max_tokens != 0 || options.max_tokens == 0) {
                auto decoded = decoder_->decode_incremental(
                    center_encoded,
                    decode_options,
                    // Timestamp against the source clock, not the number of overlapping frames decoded.
                    window_start / samples_per_frame + local_start_frame);
                token_ids.insert(
                    token_ids.end(),
                    decoded.token_ids.begin(),
                    decoded.token_ids.end());
                token_frame_indices.insert(
                    token_frame_indices.end(),
                    decoded.token_frame_indices.begin(),
                    decoded.token_frame_indices.end());
                token_durations.insert(
                    token_durations.end(),
                    decoded.durations.begin(),
                    decoded.durations.end());
            }
        }
        center_start = center_end;
    }

    const int64_t audio_end_frame =
        (total_samples + samples_per_frame - 1) / samples_per_frame;
    auto decoded = decoder_->format_tokens(
        std::move(token_ids),
        std::move(token_frame_indices),
        std::move(token_durations),
        options,
        audio_end_frame);
    runtime::TaskResult result;
    result.text_output = runtime::Transcript{decoded.text, ""};
    result.word_timestamps = std::move(decoded.word_timestamps);
    return result;
}

runtime::TaskResult ParakeetTDTOfflineSession::run_independent_windows(
    const runtime::AudioBuffer& audio,
    const ParakeetDecodeOptions& options) {
    if (audio.sample_rate != assets_->config.frontend.sample_rate ||
        audio.channels != 1) {
        throw std::runtime_error(
            "Parakeet TDT long-form mode requires mono 16 kHz audio");
    }
    if (audio.samples.empty()) {
        throw std::runtime_error("Parakeet TDT long-form mode requires non-empty audio");
    }

    const int64_t total_samples = static_cast<int64_t>(audio.samples.size());
    const int64_t samples_per_frame =
        assets_->config.frontend.hop_length * assets_->config.encoder.subsampling_factor;
    std::vector<int32_t> token_ids;
    std::vector<int32_t> token_frame_indices;
    std::vector<int32_t> token_durations;
    int64_t center_start = 0;

    while (center_start < total_samples) {
        // NeMo joins a tail shorter than two encoder frames to the last chunk.
        const int64_t center_end = total_samples - (center_start + center_samples_) < 2 * samples_per_frame
            ? total_samples : center_start + center_samples_;
        const int64_t window_start =
            std::max<int64_t>(0, center_start - left_context_samples_);
        const int64_t window_end =
            std::min(total_samples, center_end + right_context_samples_);
        auto window = engine::audio::slice_audio_buffer(audio, {window_start, window_end});
        const auto features = frontend_.extract(window, true);
        const auto encoded = encoder_->encode(features);

        // Offline long-form is not incremental streaming. Decode all context
        // with a fresh predictor, then retain words by their timestamp midpoint.
        auto decode_options = options;
        decode_options.max_tokens = 0;  // Context warm-up must not consume the output budget.
        decode_options.audio_end_sample = window_end - window_start;
        decode_options.word_end = ParakeetWordEnd::TokenDuration;
        const auto decoded = decoder_->decode(encoded, decode_options);
        size_t word_begin = 0;
        for (size_t i = 0; i < decoded.word_timestamps.size(); ++i) {
            const auto & span = decoded.word_timestamps[i].span;
            const int64_t midpoint2 = 2 * window_start + span.start_sample + span.end_sample;
            const size_t word_end = decoded.word_token_ends.at(i);
            if (midpoint2 >= 2 * center_start &&
                (center_end == total_samples || midpoint2 < 2 * center_end)) {
                for (size_t token = word_begin; token < word_end; ++token) {
                    if (options.max_tokens > 0 &&
                        static_cast<int64_t>(token_ids.size()) >= options.max_tokens) break;
                    token_ids.push_back(decoded.token_ids[token]);
                    token_frame_indices.push_back(static_cast<int32_t>(
                        window_start / samples_per_frame + decoded.token_frame_indices[token]));
                    token_durations.push_back(decoded.durations[token]);
                }
            }
            word_begin = word_end;
        }
        if (options.max_tokens > 0 &&
            static_cast<int64_t>(token_ids.size()) >= options.max_tokens) break;
        center_start = center_end;
    }

    const int64_t audio_end_frame =
        (total_samples + samples_per_frame - 1) / samples_per_frame;
    auto output_options = options;
    output_options.word_end = ParakeetWordEnd::TokenDuration;
    auto decoded = decoder_->format_tokens(
        std::move(token_ids),
        std::move(token_frame_indices),
        std::move(token_durations),
        output_options,
        audio_end_frame);
    runtime::TaskResult result;
    result.text_output = runtime::Transcript{decoded.text, ""};
    result.word_timestamps = std::move(decoded.word_timestamps);
    return result;
}

runtime::TaskResult ParakeetTDTOfflineSession::run_vad_chunks(
    const runtime::AudioBuffer& audio,
    const std::unordered_map<std::string, std::string> & request_options,
    const ParakeetDecodeOptions& decode_options) {
    if (audio.sample_rate <= 0 || audio.channels <= 0 ||
        audio.samples.size() % static_cast<size_t>(audio.channels) != 0) {
        throw std::runtime_error("Parakeet TDT VAD mode received an invalid audio layout");
    }
    const float chunk_seconds =
        resolve_vad_chunk_seconds(request_options, this->options().options, audio.sample_rate);
    const auto vad_options = engine::audio::VadAudioChunkOptions{
        seconds_to_samples(chunk_seconds, audio.sample_rate),
        static_cast<int64_t>(std::llround(0.5 * static_cast<double>(audio.sample_rate))),
        static_cast<int64_t>(std::llround(0.25 * static_cast<double>(audio.sample_rate))),
    };
    if (vad_options.max_chunk_samples <= 0) {
        throw runtime::InvalidRequestError("Parakeet TDT audio_chunk_duration_sec produced an empty chunk");
    }
    const auto recovery_option = runtime::find_option(request_options, {"vad_speech_recovery"});
    const bool recover = recovery_option && runtime::parse_bool_option(*recovery_option, "vad_speech_recovery");
    std::vector<runtime::SpeechSegment> speech;
    const auto spans = engine::audio::plan_vad_audio_chunks(
        audio, vad_session(), vad_options, recover ? &speech : nullptr);
    if (spans.empty()) {
        runtime::TaskResult empty;
        empty.text_output = runtime::Transcript{"", ""};
        return empty;
    }

    std::sort(speech.begin(), speech.end(), [](const auto & a, const auto & b) {
        return a.span.start_sample < b.span.start_sample;
    });

    const int word_sample_rate = assets_->config.frontend.sample_rate;
    const int64_t samples_per_frame =
        assets_->config.frontend.hop_length * assets_->config.encoder.subsampling_factor;
    int64_t token_count = 0;
    const auto within_token_limit = [&]() {
        return decode_options.max_tokens <= 0 || token_count < decode_options.max_tokens;
    };

    struct DecodedSpan {
        std::string text;
        std::vector<runtime::WordTimestamp> words;  // from the start of the recording, at word_sample_rate
        std::vector<int32_t> token_frames;
    };
    const auto decode_span = [&](const runtime::TimeSpan & span) {
        DecodedSpan out;
        auto window = engine::audio::slice_audio_buffer(audio, span);
        const auto original_window_samples = static_cast<int64_t>(window.samples.size());
        const auto prefix_samples = assets_->impl->input_prefix_samples;
        if (prefix_samples > 0) {
            // Each VAD span is decoded independently. Supply the publisher's
            // prefix to each span, even when VAD removed the recording prefix.
            window.samples.insert(window.samples.begin(), prefix_samples, 0.f);
        }
        const auto features = frontend_.extract(window, true);
        const auto encoded = encoder_->encode(features);
        if (encoded.valid_frames <= 0) {
            return out;
        }
        auto item_decode_options = decode_options;
        // A word that lasts until the next one would hide the speech the decoder missed.
        if (recover) item_decode_options.word_end = ParakeetWordEnd::TokenDuration;
        item_decode_options.audio_end_sample = static_cast<int64_t>(std::ceil(
            static_cast<double>(window.samples.size() / std::max(window.channels, 1)) *
            word_sample_rate / window.sample_rate));
        if (item_decode_options.max_tokens > 0) {
            item_decode_options.max_tokens -= token_count;
        }
        auto decoded = decoder_->decode(encoded, item_decode_options);
        if (assets_->impl->window_timestamps)
            assets_->impl->window_timestamps(decoded.word_timestamps, original_window_samples);
        // The merge below drops words without a length. The gaps are measured between words, so keep them all.
        if (item_decode_options.word_end == ParakeetWordEnd::TokenDuration) {
            separate_words(
                decoded.word_timestamps,
                samples_per_frame,
                (span.end_sample - span.start_sample) * word_sample_rate / audio.sample_rate);
        }
        out.text = std::move(decoded.text);
        out.token_frames = std::move(decoded.token_frame_indices);
        engine::audio::append_chunk_word_timestamps(
            out.words,
            decoded.word_timestamps,
            span,
            span,
            audio.sample_rate,
            word_sample_rate);
        return out;
    };

    const auto seconds = [&](double value) {
        return static_cast<int64_t>(std::llround(value * static_cast<double>(audio.sample_rate)));
    };
    const auto find_missed = [&](const DecodedSpan & decoded, const runtime::TimeSpan & span) {
        auto words = decoded.words;
        const double scale = static_cast<double>(audio.sample_rate) / word_sample_rate;
        for (auto & word : words) {
            word.span.start_sample = std::llround(word.span.start_sample * scale);
            word.span.end_sample = std::llround(word.span.end_sample * scale);
        }
        return find_missed_speech(words, speech, span, seconds(kMissedSpeechSec));
    };

    runtime::TaskResult result;
    std::string text;
    int64_t retries = 0;
    int64_t retried_samples = 0;
    int64_t rejected_retries = 0;
    int64_t recovered_words = 0;
    for (const auto& span : spans) {
        if (!within_token_limit()) {
            break;
        }
        auto decoded = decode_span(span);
        token_count += static_cast<int64_t>(decoded.token_frames.size());
        const auto missed = recover ? find_missed(decoded, span) : std::vector<MissedSpeech>{};
        const auto max_retry_samples =
            static_cast<int64_t>(kMaxRetryShare * static_cast<double>(span.end_sample - span.start_sample));
        // From the last gap to the first, so that earlier positions stay valid.
        for (auto item = missed.rbegin(); item != missed.rend(); ++item) {
            DecodedSpan found;
            for (const auto & part_span : plan_missed_speech_retries(
                     *item, seconds(kRetryPauseSec), seconds(kRetryPaddingSec), seconds(kMinRetrySec),
                     max_retry_samples)) {
                if (!within_token_limit()) {
                    break;
                }
                auto part = decode_span(part_span);
                ++retries;
                retried_samples += part_span.end_sample - part_span.start_sample;
                if (!is_reliable_retry(part.words.size(), part.token_frames)) {
                    ++rejected_retries;
                    continue;
                }
                token_count += static_cast<int64_t>(part.token_frames.size());
                found.text += part.text + ' ';
                found.words.insert(
                    found.words.end(),
                    std::make_move_iterator(part.words.begin()),
                    std::make_move_iterator(part.words.end()));
            }
            if (found.text.empty()) {
                continue;
            }
            recovered_words += static_cast<int64_t>(found.words.size());
            const size_t position = word_text_position(decoded.text, decoded.words, item->next_word);
            if (position == decoded.text.size()) {
                found.text.pop_back();
                if (position > 0) found.text.insert(0, 1, ' ');
            }
            decoded.text.insert(position, found.text);
            decoded.words.insert(
                decoded.words.begin() + static_cast<std::ptrdiff_t>(item->next_word),
                std::make_move_iterator(found.words.begin()),
                std::make_move_iterator(found.words.end()));
        }
        if (!decoded.text.empty()) {
            if (!text.empty()) {
                text.push_back(' ');
            }
            text += decoded.text;
        }
        result.word_timestamps.insert(
            result.word_timestamps.end(),
            std::make_move_iterator(decoded.words.begin()),
            std::make_move_iterator(decoded.words.end()));
    }
    if (recover) {
        debug::trace_log_scalar("parakeet_tdt.vad.recovery_retries", retries);
        debug::trace_log_scalar(
            "parakeet_tdt.vad.recovery_retried_sec", static_cast<double>(retried_samples) / audio.sample_rate);
        debug::trace_log_scalar("parakeet_tdt.vad.recovery_rejected", rejected_retries);
        debug::trace_log_scalar("parakeet_tdt.vad.recovered_words", recovered_words);
    }

    result.text_output = runtime::Transcript{std::move(text), ""};
    return result;
}

runtime::IOfflineVoiceTaskSession& ParakeetTDTOfflineSession::vad_session() {
    if (vad_session_ == nullptr) {
        runtime::ModelLoadRequest load_request;
        load_request.model_path = vad_model_path_;
        vad_model_ = runtime::load_vad_model(load_request);
        auto session = vad_model_->create_task_session(
            runtime::TaskSpec{runtime::VoiceTaskKind::Vad, runtime::RunMode::Offline},
            runtime::SessionOptions{options().backend, {}});
        auto* offline = dynamic_cast<runtime::IOfflineVoiceTaskSession*>(session.get());
        if (offline == nullptr) {
            throw std::runtime_error("Parakeet TDT internal VAD session does not support offline execution");
        }
        session.release();
        vad_session_.reset(offline);
    }
    return *vad_session_;
}

ParakeetTDTStreamingSession::ParakeetTDTStreamingSession(
    runtime::TaskSpec task,
    runtime::SessionOptions options,
    std::shared_ptr<const ParakeetTDTAssets> assets,
    std::shared_ptr<const engine::model_spec::ModelContract> contract)
    : ParakeetTDTSessionBase(
          task,
          std::move(options),
          std::move(assets),
          std::move(contract)) {
    if (assets_->impl->window_frontend) {
        window_frontend_ = assets_->impl->window_frontend(assets_);
    }
    const int sample_rate = assets_->config.frontend.sample_rate;
    center_samples_ = seconds_to_samples(
        duration_option(
            this->options(),
            option_prefix_ + "audio_chunk_duration_sec",
            kDefaultCenterDurationSec,
            kMinimumPositiveDurationSec),
        sample_rate);
    left_context_samples_ = seconds_to_samples(
        duration_option(
            this->options(),
            option_prefix_ + "left_context_sec",
            kDefaultLeftContextSec,
            0.f),
        sample_rate);
    right_context_samples_ = seconds_to_samples(
        duration_option(
            this->options(),
            option_prefix_ + "right_context_sec",
            kDefaultRightContextSec,
            0.f),
        sample_rate);
}

ParakeetTDTStreamingSession::~ParakeetTDTStreamingSession() = default;

std::string ParakeetTDTStreamingSession::family() const { return family_impl(); }
runtime::VoiceTaskKind ParakeetTDTStreamingSession::task_kind() const { return task_kind_impl(); }
runtime::RunMode ParakeetTDTStreamingSession::run_mode() const { return run_mode_impl(); }

void ParakeetTDTStreamingSession::prepare(
    const runtime::SessionPreparationRequest& request) {
    const auto prepare_start = Clock::now();
    if (!request.audio.has_value()) {
        throw std::runtime_error("Parakeet TDT buffered streaming prepare() requires an audio contract");
    }
    if (request.audio->sample_rate != assets_->config.frontend.sample_rate ||
        request.audio->channels != 1) {
        throw std::runtime_error(
            "Parakeet TDT buffered streaming requires mono 16 kHz audio");
    }
    const int64_t capacity_samples =
        left_context_samples_ + center_samples_ + right_context_samples_;
    const int64_t capacity_frames = frontend_frames_for_samples(
        capacity_samples,
        1,
        assets_->config.frontend.sample_rate,
        assets_->config.frontend);
    encoder_->prepare_capacity(capacity_frames, assets_->config.frontend.feature_size);
    decoder_->prepare();
    mark_prepared();
    reset();
    debug::timing_log_scalar(
        option_prefix_ + "prepare_ms",
        engine::debug::elapsed_ms(prepare_start, Clock::now()));
}

runtime::StreamingPolicy ParakeetTDTStreamingSession::streaming_policy() const {
    runtime::StreamingPolicy policy;
    policy.input = runtime::StreamingInputKind::AudioChunks;
    policy.output = runtime::StreamingOutputKind::FinalResult;
    policy.preferred_audio_chunk_samples = center_samples_;
    policy.preferred_audio_chunk_seconds =
        static_cast<double>(center_samples_) /
        static_cast<double>(assets_->config.frontend.sample_rate);
    return policy;
}

void ParakeetTDTStreamingSession::begin_stream(const runtime::TaskRequest& request) {
    auto normalized_request = request;
    normalized_request.options = normalize_request_options(request.options, *contract_);
    streaming_decode_options_ = decode_options_for_request(normalized_request);
}

void ParakeetTDTStreamingSession::reset_stream_state() {
    require_prepared("Parakeet TDT buffered streaming reset()");
    if (task_.mode != runtime::RunMode::Streaming) {
        throw std::runtime_error("Parakeet TDT reset() requires a streaming session");
    }
    streaming_audio_ = runtime::AudioBuffer{
        static_cast<int>(assets_->config.frontend.sample_rate),
        1,
        {},
    };
    streaming_decode_options_ = {};
    next_center_start_sample_ = 0;
    buffer_start_sample_ = 0;
    received_samples_ = 0;
    token_ids_.clear();
    token_frame_indices_.clear();
    token_durations_.clear();
    if (window_frontend_) window_frontend_->reset();
    decoder_->reset_state();
}

ParakeetDecodedText ParakeetTDTStreamingSession::merged_decode() const {
    const int64_t samples_per_frame =
        assets_->config.frontend.hop_length * assets_->config.encoder.subsampling_factor;
    const int64_t audio_end_frame =
        (received_samples_ + samples_per_frame - 1) /
        samples_per_frame;
    auto decoded = decoder_->format_tokens(
        token_ids_,
        token_frame_indices_,
        token_durations_,
        streaming_decode_options_,
        audio_end_frame);
    if (streaming_decode_options_.word_end == ParakeetWordEnd::TokenDuration) {
        separate_words(decoded.word_timestamps, samples_per_frame, received_samples_);
    }
    return decoded;
}

bool ParakeetTDTStreamingSession::process_center_window(
    int64_t center_end_sample,
    bool flush_tail) {
    if (next_center_start_sample_ >= received_samples_) {
        return false;
    }
    const int64_t center_end = std::min(center_end_sample, received_samples_);
    const int64_t window_start =
        std::max<int64_t>(0, next_center_start_sample_ - left_context_samples_);
    const int64_t requested_window_end = center_end + right_context_samples_;
    const int64_t window_end = std::min(received_samples_, requested_window_end);
    if (!flush_tail && window_end < requested_window_end) {
        return false;
    }

    runtime::AudioBuffer window;
    window.sample_rate = streaming_audio_.sample_rate;
    window.channels = 1;
    window.samples.assign(
        streaming_audio_.samples.begin() +
            static_cast<std::ptrdiff_t>(window_start - buffer_start_sample_),
        streaming_audio_.samples.begin() +
            static_cast<std::ptrdiff_t>(window_end - buffer_start_sample_));

    const auto features = window_frontend_ ? window_frontend_->extract(window, window_start) : frontend_.extract(window, true);
    const auto encoded = encoder_->encode(features);
    const int64_t samples_per_frame =
        assets_->config.frontend.hop_length * assets_->config.encoder.subsampling_factor;
    const int64_t local_start_frame =
        (next_center_start_sample_ - window_start) / samples_per_frame;
    const int64_t local_end_frame = std::min<int64_t>(
        encoded.valid_frames,
        (center_end - window_start + samples_per_frame - 1) / samples_per_frame);
    const int64_t center_frames = std::max<int64_t>(0, local_end_frame - local_start_frame);
    if (center_frames > 0) {
        ParakeetEncodedAudio center_encoded;
        center_encoded.frames = center_frames;
        center_encoded.valid_frames = center_frames;
        center_encoded.hidden_size = encoded.hidden_size;
        const auto first = encoded.values.begin() +
            static_cast<std::ptrdiff_t>(local_start_frame * encoded.hidden_size);
        const auto last = first +
            static_cast<std::ptrdiff_t>(center_frames * encoded.hidden_size);
        center_encoded.values.assign(first, last);

        auto decode_options = streaming_decode_options_;
        if (decode_options.max_tokens > 0) {
            decode_options.max_tokens = std::max<int64_t>(
                0,
                decode_options.max_tokens - static_cast<int64_t>(token_ids_.size()));
        }
        if (decode_options.max_tokens != 0 || streaming_decode_options_.max_tokens == 0) {
            auto decoded = decoder_->decode_incremental(
                center_encoded,
                decode_options,
                window_start / samples_per_frame + local_start_frame);
            token_ids_.insert(
                token_ids_.end(),
                decoded.token_ids.begin(),
                decoded.token_ids.end());
            token_frame_indices_.insert(
                token_frame_indices_.end(),
                decoded.token_frame_indices.begin(),
                decoded.token_frame_indices.end());
            token_durations_.insert(
                token_durations_.end(),
                decoded.durations.begin(),
                decoded.durations.end());
        }
    }
    next_center_start_sample_ = center_end;
    return true;
}

ParakeetDecodedText ParakeetTDTStreamingSession::process_ready_windows(bool flush_tail) {
    bool changed = false;
    while (next_center_start_sample_ < received_samples_) {
        const int64_t center_end = std::min(
            next_center_start_sample_ + center_samples_,
            received_samples_);
        if (!flush_tail &&
            received_samples_ < center_end + right_context_samples_) {
            break;
        }
        if (!process_center_window(center_end, flush_tail)) {
            break;
        }
        changed = true;
    }

    const int64_t keep_from =
        std::max<int64_t>(0, next_center_start_sample_ - left_context_samples_);
    if (keep_from > buffer_start_sample_) {
        const int64_t discard = keep_from - buffer_start_sample_;
        streaming_audio_.samples.erase(
            streaming_audio_.samples.begin(),
            streaming_audio_.samples.begin() + static_cast<std::ptrdiff_t>(discard));
        buffer_start_sample_ = keep_from;
    }

    ParakeetDecodedText decoded;
    if (changed || flush_tail) decoded = merged_decode();
    if (changed && !token_ids_.empty()) {
        auto words = decoded.word_timestamps;
        // The last word has no following word boundary yet, so it remains
        // provisional and is withheld from the finalized timestamp list.
        if (!words.empty()) {
            words.pop_back();
        }
        publish_transcript({decoded.text, ""}, std::move(words));
    }
    return decoded;
}

void ParakeetTDTStreamingSession::consume_audio(
    const runtime::AudioChunk& chunk) {
    require_prepared("Parakeet TDT buffered streaming process_audio_chunk()");
    if (chunk.sample_rate != assets_->config.frontend.sample_rate ||
        chunk.channels != 1) {
        throw std::runtime_error(
            "Parakeet TDT buffered streaming requires mono 16 kHz audio");
    }
    if (chunk.start_sample != received_samples_) {
        throw std::runtime_error(
            "Parakeet TDT buffered streaming chunks must be contiguous");
    }
    streaming_audio_.samples.insert(
        streaming_audio_.samples.end(),
        chunk.samples.begin(),
        chunk.samples.end());
    received_samples_ += static_cast<int64_t>(chunk.samples.size());
    process_ready_windows(false);
}

void ParakeetTDTStreamingSession::complete_stream(runtime::TaskResult & result) {
    require_prepared("Parakeet TDT buffered streaming finalize()");
    if (received_samples_ == 0) {
        throw std::runtime_error(
            "Parakeet TDT buffered streaming finalize() requires streamed audio");
    }
    auto decoded = process_ready_windows(true);
    result.text_output = runtime::Transcript{std::move(decoded.text), ""};
    result.word_timestamps = std::move(decoded.word_timestamps);
}


}  // namespace engine::community_models::parakeet_tdt
