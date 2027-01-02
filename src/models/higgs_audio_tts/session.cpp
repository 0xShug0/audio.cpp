#include "engine/models/higgs_audio_tts/session.h"

#include "engine/framework/core/attention_fallback.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/text/chunking.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace engine::models::higgs_audio_tts {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int64_t kDefaultTextChunkSize = 1024;
constexpr int64_t kDefaultReferenceCacheSlots = 1;
constexpr int64_t kDefaultBatchLanes = 4;
constexpr int64_t kMaxBatchLanes = 64;

void validate_matmul_weight_storage(assets::TensorStorageType storage_type, const char * option_name) {
    if (storage_type == assets::TensorStorageType::Native ||
        storage_type == assets::TensorStorageType::F32 ||
        storage_type == assets::TensorStorageType::F16 ||
        storage_type == assets::TensorStorageType::BF16 ||
        storage_type == assets::TensorStorageType::Q8_0) {
        return;
    }
    throw std::runtime_error(std::string(option_name) + " currently supports only native, f32, f16, bf16, and q8_0");
}

uint64_t fnv1a_mix(uint64_t hash, const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

uint64_t hash_audio_samples(const runtime::AudioBuffer & audio) {
    uint64_t hash = 1469598103934665603ull;
    for (const float sample : audio.samples) {
        uint32_t bits = 0;
        std::memcpy(&bits, &sample, sizeof(bits));
        hash = fnv1a_mix(hash, &bits, sizeof(bits));
    }
    return hash;
}

core::AttentionPreference resolve_attention_preference(const runtime::SessionOptions & options) {
    if (const auto value = runtime::find_option(options.options, {"higgs_audio_tts.attention"})) {
        return core::parse_attention_preference(*value, "higgs_audio_tts.attention");
    }
    return core::AttentionPreference::Auto;
}

void trace_attention_preference(core::AttentionPreference preference) {
    const char * name = "auto";
    if (preference == core::AttentionPreference::Flash) {
        name = "flash";
    } else if (preference == core::AttentionPreference::Eager) {
        name = "eager";
    }
    debug::trace_log_scalar("higgs_audio_tts.attention.preference", std::string_view(name));
}

std::size_t resolve_reference_cache_slots(const runtime::SessionOptions & options) {
    const int64_t slots = runtime::parse_i64_option(
        options.options,
        {"higgs_audio_tts.reference_cache_slots", "reference_cache_slots"})
        .value_or(kDefaultReferenceCacheSlots);
    if (slots < 0) {
        throw std::runtime_error("higgs_audio_tts.reference_cache_slots must be non-negative");
    }
    if (static_cast<std::uint64_t>(slots) > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("higgs_audio_tts.reference_cache_slots is too large");
    }
    return static_cast<std::size_t>(slots);
}

const runtime::AudioBuffer * find_reference_audio(const runtime::TaskRequest & request) {
    if (request.voice.has_value()
        && request.voice->speaker.has_value()
        && request.voice->speaker->audio.has_value()) {
        return &*request.voice->speaker->audio;
    }
    if (request.audio_input.has_value()) {
        return &*request.audio_input;
    }
    return nullptr;
}

HiggsGenerationOptions generation_options_from_request(
    const runtime::TaskRequest & request,
    const HiggsConfig & config) {
    HiggsGenerationOptions options;
    options.max_tokens = 2048;
    options.temperature = 0.8F;
    options.top_p = 0.8F;
    options.top_k = 30;
    options.repetition_penalty = 1.1F;
    if (const auto value = runtime::parse_int_option(request.options, {"max_tokens"})) {
        if (*value < 0) {
            throw runtime::InvalidRequestError("Higgs TTS max_tokens must be non-negative");
        }
        if (*value > 0) {
            options.max_tokens = *value;
        }
    }
    if (const auto value = runtime::find_option(request.options, {"allow_incomplete_generation"})) {
        options.allow_incomplete_generation = runtime::parse_bool_option(*value, "allow_incomplete_generation");
    }
    if (const auto value = runtime::find_option(request.options, {"retry_on_token_limit"})) {
        options.retry_on_token_limit = runtime::parse_bool_option(*value, "retry_on_token_limit");
    }
    if (const auto value = runtime::parse_float_option(request.options, {"temperature"})) {
        options.temperature = *value;
    }
    if (const auto value = runtime::parse_float_option(request.options, {"top_p"})) {
        options.top_p = *value;
    }
    if (const auto value = runtime::parse_int_option(request.options, {"top_k"})) {
        options.top_k = *value;
    }
    if (const auto value = runtime::find_option(request.options, {"filter_nan_logits"})) {
        options.filter_nan_logits = runtime::parse_bool_option(*value, "filter_nan_logits");
    }
    if (const auto value = runtime::parse_finite_float_option(request.options, {"repetition_penalty"})) {
        options.repetition_penalty = *value;
    }
    if (const auto value = runtime::parse_u64_option(request.options, {"seed"})) {
        options.seed = *value;
    }
    if (options.max_tokens > config.text.max_position_embeddings) {
        throw runtime::InvalidRequestError("Higgs TTS max_tokens exceeds model max_position_embeddings");
    }
    if (!(options.repetition_penalty > 0.0F) || !std::isfinite(options.repetition_penalty)) {
        throw runtime::InvalidRequestError("Higgs TTS repetition_penalty must be finite and positive");
    }
    return options;
}

}  // namespace

HiggsTTSSession::HiggsTTSSession(
    runtime::TaskSpec task,
    runtime::SessionOptions options,
    std::shared_ptr<const HiggsAssets> assets)
    : RuntimeSessionBase(options),
      task_(task),
      assets_(std::move(assets)),
      reference_cache_(resolve_reference_cache_slots(this->options())) {
    if (assets_ == nullptr) {
        throw std::runtime_error("Higgs TTS session requires assets");
    }
    if (task_.mode != runtime::RunMode::Offline && task_.mode != runtime::RunMode::Streaming) {
        throw std::runtime_error("Higgs TTS supports offline and streaming sessions");
    }
    if (task_.task != runtime::VoiceTaskKind::Tts &&
        task_.task != runtime::VoiceTaskKind::VoiceCloning) {
        throw std::runtime_error("Higgs TTS supports Tts and VoiceCloning tasks");
    }
    ar_weight_context_bytes_ = runtime::parse_size_mb_option(
        options.options, {"higgs_audio_tts.ar_weight_context_mb"}, ar_weight_context_bytes_);
    codec_weight_context_bytes_ = runtime::parse_size_mb_option(
        options.options, {"higgs_audio_tts.codec_weight_context_mb"}, codec_weight_context_bytes_);
    ar_decode_graph_arena_bytes_ = runtime::parse_size_mb_option(
        options.options, {"higgs_audio_tts.ar_decode_graph_arena_mb"}, ar_decode_graph_arena_bytes_);
    codec_decode_graph_arena_bytes_ = runtime::parse_size_mb_option(
        options.options, {"higgs_audio_tts.codec_decode_graph_arena_mb"}, codec_decode_graph_arena_bytes_);
    codec_encode_graph_arena_bytes_ = runtime::parse_size_mb_option(
        options.options, {"higgs_audio_tts.codec_encode_graph_arena_mb"}, codec_encode_graph_arena_bytes_);

    if (const auto it = options.options.find("higgs_audio_tts.weight_type"); it != options.options.end()) {
        const auto storage_type = assets::parse_tensor_storage_type(it->second);
        validate_matmul_weight_storage(storage_type, "higgs_audio_tts.weight_type");
        ar_weight_storage_type_ = storage_type;
        codec_weight_storage_type_ = storage_type;
    }
    if (const auto it = options.options.find("higgs_audio_tts.ar_weight_type"); it != options.options.end()) {
        ar_weight_storage_type_ = assets::parse_tensor_storage_type(it->second);
        validate_matmul_weight_storage(ar_weight_storage_type_, "higgs_audio_tts.ar_weight_type");
    }
    if (const auto it = options.options.find("higgs_audio_tts.codec_weight_type"); it != options.options.end()) {
        codec_weight_storage_type_ = assets::parse_tensor_storage_type(it->second);
        validate_matmul_weight_storage(codec_weight_storage_type_, "higgs_audio_tts.codec_weight_type");
    }
    for (const auto & [key, _] : options.options) {
        if (key.rfind("higgs_audio_tts.", 0) == 0 &&
            key != "higgs_audio_tts.ar_weight_context_mb" &&
            key != "higgs_audio_tts.codec_weight_context_mb" &&
            key != "higgs_audio_tts.ar_decode_graph_arena_mb" &&
            key != "higgs_audio_tts.codec_decode_graph_arena_mb" &&
            key != "higgs_audio_tts.codec_encode_graph_arena_mb" &&
            key != "higgs_audio_tts.reference_cache_slots" &&
            key != "higgs_audio_tts.batch_lanes" &&
            key != "higgs_audio_tts.attention" &&
            key != "higgs_audio_tts.reference_prefill_mode" &&
            key != "higgs_audio_tts.weight_type" &&
            key != "higgs_audio_tts.ar_weight_type" &&
            key != "higgs_audio_tts.codec_weight_type") {
            throw std::runtime_error("unknown Higgs TTS session option: " + key);
        }
    }

    batch_lanes_ = runtime::parse_i64_option(options.options, {"higgs_audio_tts.batch_lanes"})
        .value_or(kDefaultBatchLanes);
    if (batch_lanes_ < 1 || batch_lanes_ > kMaxBatchLanes) {
        throw std::runtime_error("higgs_audio_tts.batch_lanes must be from 1 to 64");
    }
    const auto attention_preference = resolve_attention_preference(options);
    const auto reference_prefill_mode =
        runtime::find_option(options.options, {"higgs_audio_tts.reference_prefill_mode"}).value_or("auto");
    if (reference_prefill_mode != "auto" && reference_prefill_mode != "exact" &&
        reference_prefill_mode != "full") {
        throw std::runtime_error("higgs_audio_tts.reference_prefill_mode must be auto, exact, or full");
    }
    trace_attention_preference(attention_preference);
    ar_ = std::make_shared<HiggsQwen3ARRuntime>(
        assets_,
        execution_context(),
        ar_weight_context_bytes_,
        ar_weight_storage_type_,
        attention_preference,
        reference_prefill_mode == "exact");
    codec_ = std::make_shared<HiggsCodecRuntime>(
        assets_,
        execution_context(),
        codec_weight_context_bytes_,
        codec_decode_graph_arena_bytes_,
        codec_encode_graph_arena_bytes_,
        codec_weight_storage_type_);
    generator_ = std::make_unique<HiggsGenerator>(
        assets_,
        ar_,
        codec_,
        ar_decode_graph_arena_bytes_,
        reference_prefill_mode != "full");
}

std::string HiggsTTSSession::family() const {
    return "higgs_audio_tts";
}

runtime::VoiceTaskKind HiggsTTSSession::task_kind() const {
    return task_.task;
}

runtime::RunMode HiggsTTSSession::run_mode() const {
    return task_.mode;
}

void HiggsTTSSession::prepare(const runtime::SessionPreparationRequest & request) {
    if (request.text.has_value()) {
        runtime::TaskRequest task_request;
        task_request.text_input = request.text;
        task_request.voice = request.voice;
        task_request.options = request.options;
        const auto generation_request = make_generation_request(task_request);
        generator_->prepare(generation_request);
    }
    mark_prepared();
}

runtime::TaskResult HiggsTTSSession::run(const runtime::TaskRequest & request) {
    return synthesize(request, false);
}

std::vector<runtime::TaskResult> HiggsTTSSession::run_batch(const std::vector<runtime::TaskRequest> & requests) {
    std::vector<runtime::TaskResult> results(requests.size());
    run_batch(requests, [&](size_t index, runtime::TaskResult result) { results[index] = std::move(result); });
    return results;
}

void HiggsTTSSession::run_batch(
    const std::vector<runtime::TaskRequest> & requests,
    const ResultCallback & on_result) {
    require_prepared("Higgs TTS run_batch()");
    if (task_.mode != runtime::RunMode::Offline) {
        throw std::runtime_error("Higgs TTS batching requires an offline session");
    }
    const auto wall_start = Clock::now();

    // Chunks of a request that brings its own reference do not depend on each other, so each is a batch item.
    struct Pending {
        std::vector<runtime::AudioBuffer> chunks;
        size_t missing = 0;
    };
    std::vector<Pending> pending(requests.size());
    std::vector<HiggsGenerationRequest> items;
    std::vector<std::pair<size_t, size_t>> item_chunks;
    std::vector<size_t> sequential;
    for (size_t index = 0; index < requests.size(); ++index) {
        const auto & request = requests[index];
        const auto chunk_requests = runtime::chunk_text_request(
            request,
            engine::text::parse_text_chunk_size_override(request.options).value_or(kDefaultTextChunkSize),
            engine::text::parse_text_chunk_mode_override(request.options)
                .value_or(engine::text::TextChunkMode::Default));
        if (requests.size() == 1 || (chunk_requests.size() > 1 && find_reference_audio(request) == nullptr)) {
            sequential.push_back(index);
            continue;
        }
        pending[index].chunks.resize(chunk_requests.size());
        pending[index].missing = chunk_requests.size();
        for (size_t chunk = 0; chunk < chunk_requests.size(); ++chunk) {
            items.push_back(make_generation_request(chunk_requests[chunk]));
            item_chunks.emplace_back(index, chunk);
        }
    }
    generator_->generate_batch(items, batch_lanes_, [&](size_t item, HiggsGenerationResult result) {
        const auto [index, chunk] = item_chunks[item];
        auto & request = pending[index];
        request.chunks[chunk] = runtime::AudioBuffer{
            result.audio.sample_rate, result.audio.channels, std::move(result.audio.values)};
        if (--request.missing > 0) {
            return;
        }
        runtime::TaskResult out;
        out.audio_output.emplace();
        for (const auto & audio : request.chunks) {
            runtime::append_audio_buffer(*out.audio_output, audio);
        }
        request.chunks.clear();
        on_result(index, std::move(out));
    });
    // Without a reference, later chunks follow the voice of the first one.
    for (const size_t index : sequential) {
        on_result(index, synthesize(requests[index], false));
    }
    debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start, Clock::now()));
}

runtime::TaskResult HiggsTTSSession::generate_stream(const runtime::TaskRequest & request) {
    return synthesize(request, true);
}

void HiggsTTSSession::reset_stream_state() {
    stream_audio_.reset();
}

runtime::TaskResult HiggsTTSSession::synthesize(const runtime::TaskRequest & request, bool streaming) {
    require_prepared("Higgs TTS run");
    const auto wall_start = Clock::now();
    runtime::StreamingAudioConfig stream_config;
    if (streaming) {
        const auto frames = runtime::parse_i64_option(request.options, {"stream_frames_per_event"}).value_or(32);
        if (frames <= 0) {
            throw runtime::InvalidRequestError("Higgs TTS stream_frames_per_event must be positive");
        }
        stream_config.frames_per_chunk = static_cast<size_t>(frames);
        stream_config.frame_width = static_cast<size_t>(assets_->config.audio.num_codebooks);
        stream_config.left_context_frames = HiggsCodecRuntime::streaming_context_frames;
        stream_config.right_context_frames = HiggsCodecRuntime::streaming_context_frames;
        stream_config.policy = runtime::parse_streaming_audio_chunk_policy(
            runtime::find_option(request.options, {"stream_chunk_policy"}).value_or("grow"));
    }
    const int64_t text_chunk_size =
        engine::text::parse_text_chunk_size_override(request.options).value_or(kDefaultTextChunkSize);
    const auto text_chunk_mode =
        engine::text::parse_text_chunk_mode_override(request.options).value_or(engine::text::TextChunkMode::Default);
    const auto chunk_requests = runtime::chunk_text_request(request, text_chunk_size, text_chunk_mode);
    const std::string reference_text = runtime::find_option(request.options, {"reference_text"}).value_or("");
    const auto * reference_audio = find_reference_audio(request);
    const HiggsCodecEncodeOutput * reference_codes =
        reference_audio != nullptr ? &resolve_reference_codes(*reference_audio, reference_text) : nullptr;
    debug::trace_log_scalar("higgs_audio_tts.text_chunk_size", text_chunk_size);
    debug::trace_log_scalar("higgs_audio_tts.text_chunk_mode", engine::text::text_chunk_mode_name(text_chunk_mode));
    debug::trace_log_scalar("higgs_audio_tts.text_chunk_count", static_cast<int64_t>(chunk_requests.size()));

    runtime::AudioBuffer merged_audio;
    std::optional<HiggsCodecEncodeOutput> generated_reference;
    for (const auto & chunk_request : chunk_requests) {
        auto generation_request = make_generation_request(chunk_request, reference_codes);
        if (generated_reference.has_value()) {
            generation_request.reference_text = chunk_requests.front().text_input->text;
            generator_->prepare(generation_request);
        }
        HiggsGenerationResult result;
        if (streaming) {
            bool generation_complete = false;
            stream_audio_.begin(stream_config,
                [this, &stream_config, &generation_complete](const runtime::StreamingAudioWindow<int32_t> & window) {
                    return codec_->decode_streaming_window(
                        window, stream_config.frames_per_chunk, generation_complete);
                }, stream_event_sink());
            result = generator_->generate(generation_request, &stream_audio_);
            generation_complete = true;
            runtime::append_audio_buffer(merged_audio, stream_audio_.finish());
            debug::timing_log_scalar("higgs_audio_tts.generator.codec_decode_ms", stream_audio_.decode_ms());
        } else {
            result = generator_->generate(generation_request);
            runtime::append_audio_buffer(merged_audio, runtime::AudioBuffer{
                result.audio.sample_rate,
                result.audio.channels,
                std::move(result.audio.values),
            });
        }
        // Anchor later unconditioned chunks to the first generated voice.
        if (reference_codes == nullptr && chunk_requests.size() > 1) {
            generated_reference = HiggsCodecEncodeOutput{
                std::move(result.raw_codes), result.raw_frames, assets_->config.audio.num_codebooks};
            reference_codes = &*generated_reference;
        }
    }

    runtime::TaskResult out;
    out.audio_output = std::move(merged_audio);
    debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start, Clock::now()));
    return out;
}

const HiggsCodecEncodeOutput & HiggsTTSSession::resolve_reference_codes(
    const runtime::AudioBuffer & audio,
    const std::string & reference_text) {
    const uint64_t sample_count = static_cast<uint64_t>(audio.samples.size());
    const uint64_t sample_hash = hash_audio_samples(audio);
    ReferenceCacheKey key;
    key.reference_text = reference_text;
    key.sample_rate = audio.sample_rate;
    key.channels = audio.channels;
    key.sample_count = sample_count;
    key.sample_hash = sample_hash;
    debug::trace_log_scalar("higgs_audio_tts.reference_audio.sample_rate", audio.sample_rate);
    debug::trace_log_scalar("higgs_audio_tts.reference_audio.channels", audio.channels);
    debug::trace_log_f32("higgs_audio_tts.reference_audio.samples",
                         {static_cast<int64_t>(audio.samples.size())},
                         audio.samples);
    debug::trace_log_scalar("higgs_audio_tts.reference_cache.capacity", static_cast<int64_t>(reference_cache_.capacity()));
    debug::trace_log_scalar("higgs_audio_tts.reference_cache.size", static_cast<int64_t>(reference_cache_.size()));
    if (const auto * cached = reference_cache_.find(key)) {
        debug::trace_log_scalar("higgs_audio_tts.reference_cache.hit", 1);
        return cached->codes;
    }
    debug::trace_log_scalar("higgs_audio_tts.reference_cache.hit", 0);

    const auto encode_start = Clock::now();
    ReferenceCacheEntry entry;
    entry.codes = codec_->encode_reference(audio);
    codec_->release_encode_graph();
    debug::trace_log_scalar("higgs_audio_tts.reference_codes.frames", entry.codes.frames);
    debug::trace_log_scalar("higgs_audio_tts.reference_codes.codebooks", entry.codes.codebooks);
    debug::trace_log_i32("higgs_audio_tts.reference_codes.values",
                         {entry.codes.frames, entry.codes.codebooks},
                         entry.codes.codes);
    if (reference_cache_.capacity() == 0) {
        uncached_reference_ = std::move(entry);
        debug::timing_log_scalar("higgs_audio_tts.codec.encode_reference_ms", engine::debug::elapsed_ms(encode_start));
        return uncached_reference_->codes;
    }
    reference_cache_.put(key, std::move(entry));
    debug::timing_log_scalar("higgs_audio_tts.codec.encode_reference_ms", engine::debug::elapsed_ms(encode_start));
    return reference_cache_.find(key)->codes;
}

HiggsGenerationRequest HiggsTTSSession::make_generation_request(
    const runtime::TaskRequest & request,
    const HiggsCodecEncodeOutput * resolved_reference_codes) {
    if (!request.text_input.has_value()) {
        throw std::runtime_error("Higgs TTS requires text input");
    }
    const std::string reference_text = runtime::find_option(request.options, {"reference_text"}).value_or("");

    HiggsGenerationRequest out;
    out.text = request.text_input->text;
    out.reference_text = reference_text;
    out.options = generation_options_from_request(request, assets_->config);
    if (resolved_reference_codes != nullptr) {
        out.reference_codes = resolved_reference_codes->codes;
        out.reference_frames = resolved_reference_codes->frames;
        out.reference_codebooks = resolved_reference_codes->codebooks;
    } else if (const auto * reference_audio = find_reference_audio(request)) {
        const auto & reference_codes = resolve_reference_codes(*reference_audio, reference_text);
        out.reference_codes = reference_codes.codes;
        out.reference_frames = reference_codes.frames;
        out.reference_codebooks = reference_codes.codebooks;
    }
    return out;
}

}  // namespace engine::models::higgs_audio_tts
