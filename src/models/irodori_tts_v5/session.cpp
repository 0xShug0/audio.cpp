#include "engine/models/irodori_tts_v5/session.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/loudness.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/codecs/semantic_dac_vae_runtime.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/binary.h"
#include "engine/framework/io/safetensors.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/sampling/torch_cpu_random.h"
#include "engine/framework/sampling/torch_random.h"
#include "engine/framework/text/chunking.h"
#include "engine/framework/tokenizers/hf_unigram.h"
#include "engine/models/irodori_tts_v5/condition_encoder.h"
#include "engine/models/irodori_tts_v5/dit.h"
#include "engine/models/irodori_tts_v5/duration.h"
#include "engine/models/irodori_tts_v5/schedule.h"
#include "engine/models/irodori_tts_v5/text.h"

#include <ggml.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace engine::models::irodori_tts_v5 {
namespace {

using Clock = std::chrono::steady_clock;
using Options = std::unordered_map<std::string, std::string>;

constexpr const char * kFamily = "irodori_tts_v5";
// Reference and continuation audio are normalized to this loudness before
// encoding, as Python's DACVAE codec does.
constexpr float kReferenceLoudness = -16.0F;
// Frames (one second) of history decoded in front of a continuation as codec context.
constexpr int64_t kContinuationContextFrames = 25;

[[noreturn]] void invalid(const std::string & message) {
    throw runtime::InvalidRequestError("Irodori-TTS v5 " + message);
}

std::shared_ptr<const IrodoriV5Assets> require_assets(std::shared_ptr<const IrodoriV5Assets> assets) {
    if (assets == nullptr) {
        throw std::runtime_error("Irodori-TTS v5 session requires assets");
    }
    return assets;
}

std::shared_ptr<const engine::model_spec::ModelContract> require_contract(
    std::shared_ptr<const engine::model_spec::ModelContract> contract) {
    if (contract == nullptr) {
        throw std::runtime_error("Irodori-TTS v5 session requires a model contract");
    }
    return contract;
}

runtime::SessionOptions require_supported_session_options(
    runtime::SessionOptions options, const std::shared_ptr<const engine::model_spec::ModelContract> & contract) {
    runtime::validate_spec_backed_session_options(options, *require_contract(contract), kFamily, "Irodori-TTS v5");
    return options;
}

Options normalize_request_options(Options options) {
    return runtime::apply_option_v1_compatibility(std::move(options),
                                                  {
                                                      {"caption", "instruct"},
                                                      {"instruction", "instruct"},
                                                      {"duration_seconds", "duration_sec"},
                                                      {"min_seconds", "min_duration_sec"},
                                                      {"max_seconds", "max_duration_sec"},
                                                      {"speaker_embedding_path", "speaker_embedding_file"},
                                                      {"max_ref_sec", "reference_duration_sec"},
                                                  },
                                                  "Irodori-TTS v5", "request");
}

// Python keeps these in double precision.
std::optional<double> parse_double(const Options & options, std::string_view key) {
    try {
        if (!runtime::parse_float_option(options, {key})) {
            return std::nullopt;
        }
    } catch (const std::runtime_error & error) {
        throw runtime::InvalidRequestError(error.what());
    }
    return std::stod(*runtime::find_option(options, {key}));
}

std::string option_string(const Options & options, std::string_view key) {
    return runtime::find_option(options, {key}).value_or(std::string());
}

bool has_text(const std::string & text) {
    return !strip_python_whitespace(text).empty();
}

// Speaker Inversion embeddings are written by Irodori-TTS training as
// `*.speaker.safetensors` holding one tensor, `speaker_embedding`, of shape
// [tokens, speaker_dim] (or [1, tokens, speaker_dim]). Like the Python
// runtime, the tokens become the speaker condition as they are.
IrodoriV5States load_speaker_embedding(const std::filesystem::path & path, int64_t speaker_dim) {
    constexpr const char * kTensorName = "speaker_embedding";
    const auto index = io::load_safetensors_index(path);
    const auto found = index.tensors.find(kTensorName);
    if (found == index.tensors.end()) {
        throw std::runtime_error("Irodori-TTS speaker embedding has no speaker_embedding tensor: " + path.string());
    }
    const auto & info = found->second;
    auto shape = info.shape;
    if (shape.size() == 3 && shape.front() == 1) {
        shape.erase(shape.begin());
    }
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] != speaker_dim) {
        throw std::runtime_error("Irodori-TTS speaker embedding must have shape [tokens, " +
                                 std::to_string(speaker_dim) + "]: " + path.string());
    }
    size_t element_bytes = 0;
    if (info.dtype == "F32") {
        element_bytes = sizeof(float);
    } else if (info.dtype == "F16" || info.dtype == "BF16") {
        element_bytes = sizeof(uint16_t);
    } else {
        throw std::runtime_error("Irodori-TTS speaker embedding dtype must be F32, F16 or BF16, got " + info.dtype +
                                 ": " + path.string());
    }
    // Compare by division so that a huge token count in the header cannot
    // overflow into a matching byte size.
    const size_t byte_size = info.data_end - info.data_begin;
    const size_t row_bytes = static_cast<size_t>(shape[1]) * element_bytes;
    const size_t count = byte_size / element_bytes;
    const auto bytes = io::read_binary_file(path);
    if (info.data_end < info.data_begin || byte_size % row_bytes != 0 ||
        byte_size / row_bytes != static_cast<size_t>(shape[0]) || index.header_bytes > bytes.size() ||
        info.data_end > bytes.size() - index.header_bytes) {
        throw std::runtime_error("Irodori-TTS speaker embedding data does not match its header: " + path.string());
    }
    const std::byte * data = bytes.data() + index.header_bytes + info.data_begin;
    IrodoriV5States out;
    out.values.resize(count);
    if (info.dtype == "F32") {
        std::memcpy(out.values.data(), data, byte_size);
    } else if (info.dtype == "F16") {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(data), out.values.data(),
                              static_cast<int64_t>(count));
    } else {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(data), out.values.data(),
                              static_cast<int64_t>(count));
    }
    out.tokens = shape[0];
    out.dim = speaker_dim;
    return out;
}

// The request's Speaker Inversion embedding, if any: the speaker_embedding_file
// option, or a cached voice id naming <model dir>/embeddings/<id>.safetensors
// (the layout GET /v1/audio/voices lists). A voice id without such a file is
// ignored, so clients that always send an OpenAI voice name keep working.
std::optional<std::filesystem::path> resolve_speaker_embedding_path(const runtime::TaskRequest & request,
                                                                    const std::filesystem::path & model_dir) {
    if (const auto value = runtime::find_option(request.options, {"speaker_embedding_file"})) {
        const std::filesystem::path path(*value);
        if (!std::filesystem::is_regular_file(path)) {
            invalid("speaker_embedding_file does not exist: " + *value);
        }
        return path;
    }
    if (!request.voice.has_value() || !request.voice->speaker.has_value() ||
        !request.voice->speaker->cached_voice_id.has_value()) {
        return std::nullopt;
    }
    const std::string & voice_id = *request.voice->speaker->cached_voice_id;
    if (voice_id.empty() || voice_id == "." || voice_id == ".." || voice_id.find_first_of("/\\:") != std::string::npos) {
        return std::nullopt;
    }
    auto path = model_dir / "embeddings" / (voice_id + ".safetensors");
    if (!std::filesystem::is_regular_file(path)) {
        return std::nullopt;
    }
    return path;
}

std::optional<runtime::AudioBuffer> reference_audio(const runtime::TaskRequest & request) {
    if (request.voice && request.voice->speaker && request.voice->speaker->audio) {
        return *request.voice->speaker->audio;
    }
    if (request.audio_input) {
        return *request.audio_input;
    }
    return std::nullopt;
}

// Python cuts a single reference waveform to int(max_ref_seconds * sample_rate)
// samples before encoding it.
runtime::AudioBuffer trim_reference(runtime::AudioBuffer audio, double max_ref_seconds) {
    if (max_ref_seconds <= 0.0 || audio.channels <= 0 || audio.sample_rate <= 0) {
        return audio;
    }
    const auto channels = static_cast<size_t>(audio.channels);
    const size_t max_samples =
        std::max<size_t>(1, static_cast<size_t>(max_ref_seconds * static_cast<double>(audio.sample_rate)));
    if (audio.samples.size() / channels > max_samples) {
        audio.samples.resize(max_samples * channels);
    }
    return audio;
}

// First frame of the first window of window_size frames (the latent followed by
// zeros) whose standard deviation is below std_threshold and whose mean is within
// mean_threshold of zero: where the generated speech ends. frames if none.
int64_t find_flattening_point(const std::vector<float> & latent, int64_t frames, int64_t dim, int64_t window_size,
                              float std_threshold, float mean_threshold) {
    if (frames <= 0 || window_size <= 0) {
        return std::max<int64_t>(0, frames);
    }
    for (int64_t i = 0; i < frames; ++i) {
        double sum = 0.0;
        double sum_sq = 0.0;
        int64_t count = 0;
        for (int64_t w = 0; w < window_size; ++w) {
            const int64_t frame = i + w;
            for (int64_t d = 0; d < dim; ++d) {
                const float value = frame < frames ? latent[static_cast<size_t>(frame * dim + d)] : 0.0F;
                sum += value;
                sum_sq += static_cast<double>(value) * value;
                ++count;
            }
        }
        const double mean = sum / static_cast<double>(count);
        const double variance = std::max(0.0, sum_sq / static_cast<double>(count) - mean * mean);
        if (std::sqrt(variance) < std_threshold && std::abs(mean) < mean_threshold) {
            return i;
        }
    }
    return frames;
}

// The initial latent. The Python runtime draws it with a generator on the
// model device, so the values follow the backend: torch's CPU generator on the
// CPU, the framework's reproduction of the torch CUDA generator otherwise.
std::vector<float> initial_noise(size_t count, uint32_t seed, core::BackendType backend_type) {
    if (backend_type == core::BackendType::Cpu) {
        return sampling::generate_torch_cpu_randn(count, seed);
    }
    return sampling::generate_torch_cuda_randn(count, seed, sampling::TorchRandnPrecision::Float32);
}

// Everything of a request that is settled before any model work.
struct Plan {
    // The new text, normalized and not stripped.
    std::string text;
    // The transcript of the continuation audio, normalized; empty without one.
    std::string original_text;
    std::optional<std::filesystem::path> continuation_audio;
    std::string voice_caption;
    std::string style_caption;
    std::optional<runtime::AudioBuffer> reference;
    double max_ref_seconds = 0.0;
    bool uses_speaker = false;
    IrodoriV5Guidance guidance;
    int64_t num_steps = 40;
    std::string t_schedule_mode = "linear";
    float sway_coeff = -1.0F;
    IrodoriV5LengthBounds bounds;
    uint32_t seed = 0;
    bool trim_tail = true;
};

}  // namespace

class IrodoriV5Session::Impl {
public:
    Impl(const runtime::SessionOptions & options, std::shared_ptr<const IrodoriV5Assets> assets,
         core::ExecutionContext & execution_context)
        : assets_(std::move(assets)), config_(assets_->config), backend_type_(execution_context.backend_type()),
          tokenizer_(tokenizers::load_huggingface_unigram_tokenizer(assets_->resources.require_file("tokenizer_json")),
                     assets_->config) {
        const auto & values = options.options;
        size_t condition_arena = runtime::parse_size_mb_option(values, {"irodori_tts_v5.condition_graph_arena_mb"},
                                                               256ull * 1024ull * 1024ull);
        size_t sampler_arena =
            runtime::parse_size_mb_option(values, {"irodori_tts_v5.rf_graph_arena_mb"}, 768ull * 1024ull * 1024ull);
        size_t codec_arena =
            runtime::parse_size_mb_option(values, {"irodori_tts_v5.codec_graph_arena_mb"}, 512ull * 1024ull * 1024ull);
        size_t condition_weights = runtime::parse_size_mb_option(
            values, {"irodori_tts_v5.condition_weight_context_mb"}, 32ull * 1024ull * 1024ull);
        size_t sampler_weights =
            runtime::parse_size_mb_option(values, {"irodori_tts_v5.rf_weight_context_mb"}, 32ull * 1024ull * 1024ull);
        size_t codec_weights = runtime::parse_size_mb_option(values, {"irodori_tts_v5.codec_weight_context_mb"},
                                                             32ull * 1024ull * 1024ull);
        const auto weight_type = runtime::parse_tensor_storage_option(
            values, "irodori_tts_v5.weight_type", assets::TensorStorageType::Native,
            {assets::TensorStorageType::Native, assets::TensorStorageType::F32, assets::TensorStorageType::F16,
             assets::TensorStorageType::BF16, assets::TensorStorageType::Q8_0});
        const auto codec_weight_type = runtime::parse_tensor_storage_option(
            values, "irodori_tts_v5.codec_weight_type", assets::TensorStorageType::Native,
            {assets::TensorStorageType::Native, assets::TensorStorageType::F32, assets::TensorStorageType::F16,
             assets::TensorStorageType::Q8_0});
        if (const auto value = runtime::find_option(values, {"irodori_tts_v5.mem_saver"})) {
            mem_saver_ = runtime::parse_bool_option(*value, "irodori_tts_v5.mem_saver");
        }
        core::ExecutionContext * codec_execution = &execution_context;
        const auto codec_backend = runtime::find_option(values, {"irodori_tts_v5.codec_backend"}).value_or("same");
        if (codec_backend == "cpu") {
            auto codec_config = options.backend;
            codec_config.type = core::BackendType::Cpu;
            codec_config.device = 0;
            codec_execution_ = std::make_unique<core::ExecutionContext>(codec_config);
            codec_execution = codec_execution_.get();
        } else if (codec_backend != "same") {
            throw std::runtime_error("Invalid irodori_tts_v5.codec_backend: " + codec_backend);
        }
        encoder_ = std::make_unique<IrodoriV5ConditionEncoder>(assets_, execution_context, condition_arena,
                                                               condition_weights, weight_type);
        if (config_.use_duration_predictor) {
            duration_ = std::make_unique<IrodoriV5DurationPredictor>(assets_, execution_context, condition_arena,
                                                                     condition_weights, weight_type);
        }
        sampler_ = std::make_unique<IrodoriV5Sampler>(assets_, execution_context, sampler_arena, sampler_weights,
                                                      weight_type, mem_saver_);
        codec_ = std::make_unique<codecs::SemanticDacVaeRuntime>(
            assets_->codec_weights, *codec_execution, assets_->codec,
            codecs::SemanticDacVaeRuntimeOptions{codec_arena, codec_weights, codec_weight_type});
        codec_->set_decode_chunking(
            runtime::parse_i64_option(values, {"irodori_tts_v5.codec_decode_chunk_steps"}).value_or(0),
            runtime::parse_i64_option(values, {"irodori_tts_v5.codec_decode_overlap_steps"}).value_or(16));
        codec_->set_encode_chunking(
            runtime::parse_i64_option(values, {"irodori_tts_v5.codec_encode_chunk_steps"}).value_or(0),
            runtime::parse_i64_option(values, {"irodori_tts_v5.codec_encode_overlap_steps"}).value_or(16));
        assets_->model_weights->release_storage();
        assets_->codec_weights->release_storage();
        debug::trace_log_scalar("irodori_tts_v5.model_root", assets_->resources.model_root().string());
        debug::trace_log_scalar("irodori_tts_v5.meanflow", config_.meanflow);
        debug::trace_log_scalar("irodori_tts_v5.codec.backend", std::string_view(codec_backend));
    }

    runtime::AudioBuffer synthesize(const runtime::TaskRequest & request,
                                    const std::function<void(const runtime::AudioBuffer &)> & on_audio,
                                    int64_t stream_frames) {
        const auto wall_start = Clock::now();
        IrodoriV5States speaker_embedding;
        if (const auto path = resolve_speaker_embedding_path(request, assets_->model_dir)) {
            speaker_embedding = load_speaker_embedding(*path, config_.speaker_dim);
            debug::trace_log_scalar("irodori_tts_v5.speaker_embedding.tokens", speaker_embedding.tokens);
        }
        Plan plan = make_plan(request, speaker_embedding.tokens > 0);
        std::vector<runtime::TaskRequest> chunks = {request};
        // Python generates a request in one pass of up to the clip length; chunk
        // only on request.
        if (const auto size = engine::text::parse_text_chunk_size_override(request.options)) {
            const auto mode = engine::text::parse_text_chunk_mode_override(request.options)
                                  .value_or(engine::text::TextChunkMode::Endline);
            chunks = runtime::chunk_text_request(request, *size, mode);
            if (chunks.size() > 1 && plan.continuation_audio) {
                invalid("continuation cannot be combined with text chunking");
            }
        }

        const auto reference_start = Clock::now();
        IrodoriV5States speaker = speaker_embedding;
        if (speaker.tokens == 0 && plan.reference) {
            speaker = encode_reference(*plan.reference, plan.max_ref_seconds);
        }
        IrodoriV5States voice;
        if (has_text(plan.voice_caption)) {
            voice = encoder_->encode_caption(
                encode_limited("Voice: " + plan.voice_caption, config_.max_voice_len, "voice caption"), false);
        }
        IrodoriV5States style;
        if (has_text(plan.style_caption)) {
            style = encoder_->encode_caption(
                encode_limited("Style: " + plan.style_caption, config_.max_style_len, "style caption"), true);
        }
        std::vector<float> history;
        int64_t history_frames = 0;
        if (plan.continuation_audio) {
            history = encode_continuation(*plan.continuation_audio, history_frames);
            // History and target share the clip, so keep room for some history.
            plan.bounds.max_seconds =
                std::min(plan.bounds.max_seconds, frames_to_seconds(config_.max_clip_frames - config_.min_frames));
        }
        debug::timing_log_scalar("irodori_tts_v5.prepare_reference_ms", debug::elapsed_ms(reference_start));

        runtime::AudioBuffer merged;
        for (size_t index = 0; index < chunks.size(); ++index) {
            if (chunks.size() > 1) {
                plan.text = normalize_v5_text(chunks[index].text_input->text);
                if (!has_text(plan.text)) {
                    continue;
                }
            }
            runtime::append_audio_buffer(
                merged, synthesize_text(plan, speaker, voice, style, history, history_frames, on_audio, stream_frames));
        }
        debug::trace_log_scalar("irodori_tts_v5.text_chunk_count", static_cast<int64_t>(chunks.size()));
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(wall_start));
        return merged;
    }

private:
    double frames_to_seconds(int64_t frames) const {
        return static_cast<double>(frames) * static_cast<double>(assets_->codec.hop_length) /
               static_cast<double>(assets_->codec.sample_rate);
    }

    std::vector<int32_t> encode_limited(const std::string & text, int64_t limit, const char * name) const {
        auto ids = tokenizer_.encode(text);
        if (ids.empty() || static_cast<int64_t>(ids.size()) > limit) {
            invalid(std::string(name) + " has " + std::to_string(ids.size()) + " tokens outside [1, " +
                    std::to_string(limit) + "]; it is not truncated");
        }
        return ids;
    }

    Plan make_plan(const runtime::TaskRequest & request, bool has_speaker_embedding) const {
        if (!request.text_input) {
            invalid("requires text input");
        }
        const Options & options = request.options;
        if (const auto value = runtime::find_option(options, {"language"}); value && *value != "ja") {
            invalid("language must be ja");
        }
        Plan plan;
        plan.text = normalize_v5_text(request.text_input->text);
        if (!has_text(plan.text)) {
            invalid("text became empty after normalization");
        }
        plan.voice_caption = option_string(options, "instruct");
        plan.style_caption = option_string(options, "style_instruct");

        // Speaker: reference audio or a Speaker Inversion embedding, or none.
        plan.reference = reference_audio(request);
        if (plan.reference && has_speaker_embedding) {
            invalid("speaker embedding cannot be combined with reference audio");
        }
        if (const auto value = runtime::find_option(options, {"no_ref"})) {
            const bool no_ref = runtime::parse_bool_option(*value, "no_ref");
            if (!no_ref && !plan.reference && !has_speaker_embedding) {
                invalid("reference mode requires reference audio");
            }
            if (no_ref && has_speaker_embedding) {
                invalid("speaker embedding cannot be combined with no_ref=true");
            }
            if (no_ref && plan.reference) {
                invalid("reference audio cannot be combined with no_ref=true");
            }
        }
        plan.uses_speaker = plan.reference.has_value() || has_speaker_embedding;
        if (plan.uses_speaker && has_text(plan.voice_caption)) {
            invalid("voice caption (instruct) cannot be combined with a speaker reference "
                    "(reference audio or a speaker embedding); choose one");
        }
        if (has_text(plan.voice_caption) && !config_.supports_voice_caption) {
            invalid("MeanFlow checkpoint was distilled without voice captions; use a speaker reference or none");
        }
        plan.max_ref_seconds = config_.ref_max_seconds;
        if (const auto value = parse_double(options, "reference_duration_sec")) {
            if (!std::isfinite(*value) || *value < 0.0) {
                invalid("reference_duration_sec must be finite and non-negative");
            }
            plan.max_ref_seconds = *value;
        }

        // Continuation of preceding audio.
        const std::string continuation_text = option_string(options, "continuation_text");
        if (const auto value = runtime::find_option(options, {"continuation_audio"}); value && !value->empty()) {
            plan.continuation_audio = std::filesystem::path(*value);
            if (!std::filesystem::is_regular_file(*plan.continuation_audio)) {
                invalid("continuation_audio does not exist: " + *value);
            }
        }
        if (plan.continuation_audio.has_value() != has_text(continuation_text)) {
            invalid("continuation requires both continuation_audio and continuation_text");
        }
        if (plan.continuation_audio) {
            plan.original_text = normalize_v5_text(continuation_text);
        }

        // Sampling.
        plan.num_steps = config_.default_inference_steps();
        if (const auto value = runtime::parse_int_option(options, {"num_inference_steps"})) {
            if (*value <= 0) {
                invalid("num_inference_steps must be positive");
            }
            plan.num_steps = *value;
        }
        if (const auto value = runtime::find_option(options, {"t_schedule_mode"})) {
            plan.t_schedule_mode = *value;
        }
        if (const auto value = parse_double(options, "sway_coeff")) {
            plan.sway_coeff = static_cast<float>(*value);
        }
        if (!config_.meanflow) {
            // Rejects unknown modes and coefficients before any model work.
            make_irodori_rf_schedule(plan.num_steps, plan.t_schedule_mode, plan.sway_coeff);
        }
        plan.guidance = make_guidance(options, plan.uses_speaker);
        if (const auto value = runtime::parse_u32_option(options, {"seed"})) {
            plan.seed = *value;
        } else {
            plan.seed = runtime::random_u32_seed();
        }
        if (const auto value = runtime::find_option(options, {"trim_tail"})) {
            plan.trim_tail = runtime::parse_bool_option(*value, "trim_tail");
        }

        // Length: the clip length bounds a request, which is generated in one pass.
        const double clip_seconds = frames_to_seconds(config_.max_clip_frames);
        if (const auto value = parse_double(options, "duration_sec"); value && *value > 0.0) {
            if (!std::isfinite(*value)) {
                invalid("duration_sec must be finite");
            }
            plan.bounds.manual_seconds = *value;
        }
        if (!plan.bounds.manual_seconds && !config_.use_duration_predictor) {
            invalid("checkpoint has no Duration Predictor; set duration_sec");
        }
        if (const auto value = parse_double(options, "duration_scale")) {
            plan.bounds.duration_scale = *value;
        }
        if (!std::isfinite(plan.bounds.duration_scale) || plan.bounds.duration_scale <= 0.0) {
            invalid("duration_scale must be positive");
        }
        if (const auto value = parse_double(options, "min_duration_sec")) {
            plan.bounds.min_seconds = *value;
        }
        plan.bounds.max_seconds =
            std::min(parse_double(options, "max_duration_sec").value_or(clip_seconds), clip_seconds);
        if (!std::isfinite(plan.bounds.min_seconds) || plan.bounds.min_seconds <= 0.0) {
            invalid("min_duration_sec must be positive");
        }
        if (std::isnan(plan.bounds.max_seconds) || plan.bounds.max_seconds < plan.bounds.min_seconds) {
            invalid("max_duration_sec must be at least min_duration_sec");
        }
        return plan;
    }

    IrodoriV5Guidance make_guidance(const Options & options, bool uses_speaker) const {
        IrodoriV5Guidance guidance;
        const std::pair<const char *, double *> scales[] = {
            {"text_guidance_scale", &guidance.text_scale},
            {"speaker_guidance_scale", &guidance.speaker_scale},
            {"caption_guidance_scale", &guidance.voice_scale},
            {"style_guidance_scale", &guidance.style_scale},
            {"tag_guidance_scale", &guidance.tag_scale},
        };
        for (const auto & [key, scale] : scales) {
            if (const auto value = parse_double(options, key)) {
                *scale = *value;
            }
        }
        if (const auto value = parse_double(options, "guidance_scale")) {
            // A nonpositive scale disables every branch; for the tags that is scale 0,
            // the lowest tag_guidance_scale accepts.
            for (const auto & [key, scale] : scales) {
                (void)key;
                *scale = scale == &guidance.tag_scale ? std::max(0.0, *value) : *value;
            }
        }
        const std::pair<const char *, double *> windows[] = {
            {"guidance_min_t", &guidance.min_t},
            {"guidance_max_t", &guidance.max_t},
            {"caption_guidance_min_t", &guidance.min_t_voice},
            {"style_guidance_min_t", &guidance.min_t_style},
            {"tag_guidance_min_t", &guidance.min_t_tag},
        };
        for (const auto & [key, bound] : windows) {
            if (const auto value = parse_double(options, key)) {
                if (!std::isfinite(*value)) {
                    invalid(std::string(key) + " must be finite");
                }
                *bound = *value;
            }
        }
        if (!std::isfinite(guidance.tag_scale) || guidance.tag_scale < 0.0) {
            invalid("tag_guidance_scale must be finite and nonnegative");
        }
        std::string mode = "independent";
        if (const auto value = runtime::find_option(options, {"guidance_mode"})) {
            mode = *value;
            std::transform(mode.begin(), mode.end(), mode.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        }
        if (config_.meanflow) {
            // Guidance is distilled into a MeanFlow checkpoint.
            guidance.text_scale = 0.0;
            guidance.speaker_scale = 0.0;
            return guidance;
        }
        if (mode != "independent" && mode != "alternating") {
            invalid("guidance_mode must be independent or alternating");
        }
        guidance.alternating = mode == "alternating";
        if (!uses_speaker) {
            guidance.speaker_scale = 0.0;
        }
        return guidance;
    }

    // Mono at the codec rate, loudness-normalized as Python's DACVAE codec
    // prepares audio, then encoded.
    std::vector<float> encode_audio(const runtime::AudioBuffer & audio, int64_t & frames) {
        const int sample_rate = assets_->codec.sample_rate;
        auto mono = engine::audio::mixdown_interleaved_to_mono_average(audio.samples, audio.channels);
        if (audio.sample_rate != sample_rate) {
            engine::audio::TorchaudioSincHannResampleOptions options;
            options.kernel_mode = engine::audio::TorchaudioSincHannKernelMode::Float32ComputationStoredAsFloat32;
            options.accumulation = engine::audio::TorchaudioSincHannAccumulation::Float32;
            mono = engine::audio::resample_mono_torchaudio_sinc_hann(mono, audio.sample_rate, sample_rate, options);
        }
        // The codec reflect-pads the clip to a whole hop, which needs more samples
        // than the padding adds.
        const auto length = static_cast<int64_t>(mono.size());
        const int64_t hop = assets_->codec.hop_length;
        if (length == 0 || (length % hop != 0 && hop - length % hop >= length)) {
            invalid("audio is too short to encode: " + std::to_string(length) + " samples at " +
                    std::to_string(sample_rate) + " Hz");
        }
        engine::audio::audiotools_normalize_loudness(mono, sample_rate, kReferenceLoudness);
        auto latent = codec_->encode(std::move(mono), frames);
        if (mem_saver_) {
            codec_->release_runtime_graphs();
        }
        return latent;
    }

    IrodoriV5States encode_reference(const runtime::AudioBuffer & audio, double max_ref_seconds) {
        const auto trimmed = trim_reference(audio, max_ref_seconds);
        int64_t frames = 0;
        auto latent = encode_audio(trimmed, frames);
        if (max_ref_seconds > 0.0) {
            const auto max_frames = std::max<int64_t>(
                1, static_cast<int64_t>(std::ceil(max_ref_seconds * static_cast<double>(assets_->codec.sample_rate) /
                                                  static_cast<double>(assets_->codec.hop_length))));
            if (frames > max_frames) {
                latent.resize(static_cast<size_t>(max_frames * config_.latent_dim));
                frames = max_frames;
            }
        }
        if (frames <= 0) {
            invalid("reference audio produced an empty latent");
        }
        return encoder_->encode_speaker(latent, frames);
    }

    // The most recent max_prefix_frames frames of the continuation audio.
    std::vector<float> encode_continuation(const std::filesystem::path & path, int64_t & frames) {
        const auto wav = engine::audio::read_wav_f32(path);
        runtime::AudioBuffer audio{wav.sample_rate, wav.channels, wav.samples};
        int64_t total = 0;
        auto latent = encode_audio(audio, total);
        if (total <= 0) {
            invalid("continuation audio is empty");
        }
        frames = std::min(total, config_.max_prefix_frames);
        latent.erase(latent.begin(), latent.begin() + static_cast<std::ptrdiff_t>((total - frames) * config_.latent_dim));
        return latent;
    }

    runtime::AudioBuffer synthesize_text(const Plan & plan, const IrodoriV5States & speaker,
                                         const IrodoriV5States & voice, const IrodoriV5States & style,
                                         const std::vector<float> & history, int64_t history_frames,
                                         const std::function<void(const runtime::AudioBuffer &)> & on_audio,
                                         int64_t stream_frames) {
        const int64_t latent_dim = config_.latent_dim;
        const int64_t hop = assets_->codec.hop_length;
        const int64_t sample_rate = assets_->codec.sample_rate;
        // The model is conditioned on the continuation transcript followed by the
        // new text; the duration covers the new text only.
        const std::string new_text = strip_python_whitespace(plan.text);
        const std::string conditioning = strip_python_whitespace(plan.original_text + plan.text);

        const auto condition_start = Clock::now();
        IrodoriV5Conditions conditions;
        const auto text_ids = encode_limited(conditioning, config_.max_text_len, "text");
        conditions.text = encoder_->encode_text(text_ids);
        std::vector<int32_t> new_ids = text_ids;
        IrodoriV5States new_states = conditions.text;
        if (conditioning != new_text) {
            new_ids = encode_limited(new_text, config_.max_text_len, "text");
            new_states = encoder_->encode_text(new_ids);
        }
        if (!config_.meanflow && plan.guidance.needs_tag_branch()) {
            if (const auto untagged = v5_tag_dropout_text(conditioning)) {
                conditions.untagged_text =
                    encoder_->encode_text(encode_limited(*untagged, config_.max_text_len, "untagged text"));
            }
        }
        conditions.speaker = speaker;
        conditions.voice = voice;
        conditions.style = style;
        const double condition_ms = debug::elapsed_ms(condition_start);

        const auto duration_start = Clock::now();
        const double predicted =
            plan.bounds.manual_seconds
                ? 0.0
                : static_cast<double>(duration_->predict_frames(new_ids, new_states, speaker, voice, style));
        const auto length = resolve_irodori_v5_length(plan.bounds, predicted, sample_rate, hop);
        const double duration_ms = debug::elapsed_ms(duration_start);
        if (length.frames > config_.max_clip_frames) {
            invalid("target of " + std::to_string(length.frames) + " frames exceeds the one-pass limit of " +
                    std::to_string(config_.max_clip_frames));
        }

        // History and target together stay within the clip: a longer target sees
        // less history. The target follows the history that is kept.
        if (history_frames > 0) {
            const int64_t kept =
                std::min(history_frames, std::max<int64_t>(0, config_.max_clip_frames - length.frames));
            if (kept > 0) {
                const std::vector<float> cropped(history.end() - static_cast<std::ptrdiff_t>(kept * latent_dim),
                                                 history.end());
                conditions.prefix = encoder_->encode_prefix(cropped, kept);
            }
            conditions.target_start = kept;
        }

        const auto sample_start = Clock::now();
        IrodoriV5SampleRequest sample_request;
        sample_request.conditions = &conditions;
        sample_request.guidance = plan.guidance;
        sample_request.frames = length.frames;
        sample_request.num_steps = plan.num_steps;
        sample_request.t_schedule_mode = plan.t_schedule_mode;
        sample_request.sway_coeff = plan.sway_coeff;
        sample_request.initial_noise =
            initial_noise(static_cast<size_t>(length.frames * latent_dim), plan.seed, backend_type_);
        IrodoriV5SampleTiming timing;
        const auto latent = sampler_->sample(sample_request, &timing);
        const double sample_ms = debug::elapsed_ms(sample_start);

        int64_t kept_samples = length.samples;
        if (plan.trim_tail) {
            const int64_t flat = find_flattening_point(latent, length.frames, latent_dim, 20, 0.05F, 0.1F);
            if (flat * hop > 0) {
                kept_samples = std::min(kept_samples, flat * hop);
            }
        }

        const auto decode_start = Clock::now();
        runtime::AudioBuffer audio;
        if (history_frames == 0) {
            audio = codec_->decode(latent, length.frames, kept_samples, on_audio, stream_frames);
        } else {
            // A continuation is decoded with the end of its history as left context,
            // which is then dropped, from the returned audio and from the streamed
            // chunks alike; the tail trim limit counts the context samples too.
            const int64_t context = std::min(history_frames, kContinuationContextFrames);
            std::vector<float> joined(history.end() - static_cast<std::ptrdiff_t>(context * latent_dim), history.end());
            joined.insert(joined.end(), latent.begin(), latent.end());
            int64_t context_left = context * hop;
            std::function<void(const runtime::AudioBuffer &)> publish_target;
            if (on_audio) {
                publish_target = [&](const runtime::AudioBuffer & chunk) {
                    const auto channels = static_cast<int64_t>(std::max(1, chunk.channels));
                    const int64_t chunk_frames = static_cast<int64_t>(chunk.samples.size()) / channels;
                    const int64_t skip = std::min(context_left, chunk_frames);
                    context_left -= skip;
                    if (skip == chunk_frames) {
                        return;
                    }
                    runtime::AudioBuffer target{chunk.sample_rate, chunk.channels,
                                                std::vector<float>(chunk.samples.begin() +
                                                                       static_cast<std::ptrdiff_t>(skip * channels),
                                                                   chunk.samples.end())};
                    on_audio(target);
                };
            }
            audio = codec_->decode(joined, context + length.frames, context * hop + kept_samples, publish_target,
                                   stream_frames);
            const auto channels = static_cast<size_t>(std::max(1, audio.channels));
            const size_t drop = std::min(audio.samples.size(), static_cast<size_t>(context * hop) * channels);
            audio.samples.erase(audio.samples.begin(), audio.samples.begin() + static_cast<std::ptrdiff_t>(drop));
        }
        if (mem_saver_) {
            codec_->release_runtime_graphs();
        }
        const double decode_ms = debug::elapsed_ms(decode_start);

        debug::trace_log_scalar("irodori_tts_v5.seed", static_cast<int64_t>(plan.seed));
        debug::trace_log_scalar("irodori_tts_v5.predicted_frames", predicted);
        debug::trace_log_scalar("irodori_tts_v5.target_frames", length.frames);
        debug::trace_log_scalar("irodori_tts_v5.target_samples", length.samples);
        debug::trace_log_scalar("irodori_tts_v5.target_start", conditions.target_start);
        debug::trace_log_scalar("irodori_tts_v5.tag_branch", conditions.untagged_text.tokens > 0);
        debug::trace_log_scalar("irodori_tts_v5.context_packs", timing.context_packs);
        debug::trace_log_scalar("irodori_tts_v5.step_graph_builds", timing.step_graph_builds);
        debug::timing_log_scalar("irodori_tts_v5.condition_ms", condition_ms);
        debug::timing_log_scalar("irodori_tts_v5.predict_duration_ms", duration_ms);
        debug::timing_log_scalar(config_.meanflow ? "irodori_tts_v5.sample_meanflow_ms" : "irodori_tts_v5.sample_rf_ms",
                                 sample_ms);
        debug::timing_log_scalar("irodori_tts_v5.codec_decode_ms", decode_ms);
        return audio;
    }

    std::shared_ptr<const IrodoriV5Assets> assets_;
    const IrodoriV5Config & config_;
    core::BackendType backend_type_;
    IrodoriV5Tokenizer tokenizer_;
    bool mem_saver_ = true;
    std::unique_ptr<core::ExecutionContext> codec_execution_;
    std::unique_ptr<IrodoriV5ConditionEncoder> encoder_;
    // Null for a checkpoint without a Duration Predictor.
    std::unique_ptr<IrodoriV5DurationPredictor> duration_;
    std::unique_ptr<IrodoriV5Sampler> sampler_;
    std::unique_ptr<codecs::SemanticDacVaeRuntime> codec_;
};

IrodoriV5Session::IrodoriV5Session(runtime::TaskSpec task, runtime::SessionOptions options,
                                   std::shared_ptr<const IrodoriV5Assets> assets,
                                   std::shared_ptr<const engine::model_spec::ModelContract> contract)
    : RuntimeSessionBase(require_supported_session_options(std::move(options), contract)), task_(task),
      contract_(require_contract(std::move(contract))) {
    if (task_.mode != runtime::RunMode::Offline && task_.mode != runtime::RunMode::Streaming) {
        throw std::runtime_error("Irodori-TTS v5 supports offline and streaming sessions");
    }
    if (task_.task != runtime::VoiceTaskKind::Tts && task_.task != runtime::VoiceTaskKind::VoiceCloning &&
        task_.task != runtime::VoiceTaskKind::VoiceDesign) {
        throw std::runtime_error("Irodori-TTS v5 supports only TTS, voice-cloning, and voice-design tasks");
    }
    impl_ = std::make_unique<Impl>(this->options(), require_assets(std::move(assets)), execution_context());
}

IrodoriV5Session::~IrodoriV5Session() = default;

std::string IrodoriV5Session::family() const {
    return kFamily;
}

runtime::VoiceTaskKind IrodoriV5Session::task_kind() const {
    return task_.task;
}

runtime::RunMode IrodoriV5Session::run_mode() const {
    return task_.mode;
}

void IrodoriV5Session::prepare(const runtime::SessionPreparationRequest & request) {
    (void)request;
    mark_prepared();
}

runtime::TaskResult IrodoriV5Session::run(const runtime::TaskRequest & request) {
    return synthesize(request, false);
}

runtime::TaskResult IrodoriV5Session::generate_stream(const runtime::TaskRequest & request) {
    return synthesize(request, true);
}

runtime::TaskResult IrodoriV5Session::synthesize(const runtime::TaskRequest & request, bool streaming) {
    require_prepared("Irodori-TTS v5 run");
    auto normalized = request;
    normalized.options = normalize_request_options(request.options);
    runtime::validate_spec_backed_request_options(normalized.options, *contract_, "Irodori-TTS v5");
    const int64_t stream_frames =
        streaming ? runtime::parse_int_option(normalized.options, {"stream_frames_per_event"}).value_or(12) : 0;
    if (streaming && stream_frames <= 0) {
        throw runtime::InvalidRequestError("Irodori-TTS v5 stream_frames_per_event must be positive");
    }
    const std::function<void(const runtime::AudioBuffer &)> publish =
        streaming ? std::function<void(const runtime::AudioBuffer &)>([&](const runtime::AudioBuffer & audio) {
            if (stream_event_sink()) {
                runtime::StreamEvent event;
                event.audio_output = audio;
                stream_event_sink()(event);
            }
        })
                  : std::function<void(const runtime::AudioBuffer &)>{};
    runtime::TaskResult result;
    result.audio_output = impl_->synthesize(normalized, publish, stream_frames);
    return result;
}

std::shared_ptr<runtime::IVoiceModelLoader> make_irodori_tts_v5_loader() {
    runtime::SpecBackedVoiceModelConfig<IrodoriV5Assets> config;
    config.family = kFamily;
    config.load_assets = load_irodori_tts_v5_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const IrodoriV5Assets> assets,
                               std::shared_ptr<const engine::model_spec::ModelContract> contract)
        -> std::unique_ptr<runtime::IVoiceTaskSession> {
        return std::make_unique<IrodoriV5Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::irodori_tts_v5
