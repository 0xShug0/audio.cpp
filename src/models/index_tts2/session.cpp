#include "engine/models/index_tts2/session.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/text.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/text/chunking.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace engine::models::index_tts2 {
namespace {

using Clock = std::chrono::steady_clock;
constexpr int64_t kSemanticDim = 1024;
constexpr int64_t kConditionDim = 512;
constexpr int64_t kGptDim = 1280;
constexpr int64_t kStyleDim = 192;
constexpr int64_t kEmotionCount = 8;
constexpr int64_t kDiffusionSteps = 25;
constexpr float kInferenceCfgRate = 0.7F;

void trim_tail_noise(IndexTTS2S2MelMel & mel) {
    constexpr int window = 40;
    if (mel.frames < window) {
        return;
    }

    // Upstream IndexTTS #809 compares the highest and lowest 40% of log-mel bins.
    float energy[window] = {};
    float contrast[window] = {};
    const int64_t bins = mel.channels * 2 / 5;
    for (int64_t c = 0; c < mel.channels; ++c) {
        const float * tail = mel.values.data() + (c + 1) * mel.frames - window;
        for (int i = 0; i < window; ++i) {
            energy[i] += tail[i];
            if (c < bins) {
                contrast[i] -= tail[i];
            } else if (c >= mel.channels - bins) {
                contrast[i] += tail[i];
            }
        }
    }

    // Compare sums against bin counts for a mean difference of one log unit.
    int end = window;
    while (end > 0 && contrast[end - 1] <= bins) {
        --end;
    }
    int start = end;
    while (start > 0 && contrast[start - 1] > bins) {
        --start;
    }
    if (window - end > 3 || end - start < 3 || start < 3) {
        return;
    }
    // Require a rise after a quiet gap to preserve continuous final fricatives.
    const double gap = std::accumulate(energy + start - 3, energy + start, 0.0) / 3;
    const double burst = std::accumulate(energy + start, energy + end, 0.0) / (end - start);
    if (burst - gap < mel.channels) {
        return;
    }

    // BigVGAN expects contiguous channel-major rows.
    const int64_t frames = mel.frames - std::min(window - start, 26);
    for (int64_t c = 1; c < mel.channels; ++c) {
        std::memmove(mel.values.data() + c * frames, mel.values.data() + c * mel.frames, frames * sizeof(float));
    }
    mel.values.resize(mel.channels * frames);
    mel.frames = frames;
}

std::shared_ptr<const IndexTTS2Assets> require_assets(std::shared_ptr<const IndexTTS2Assets> assets) {
    if (assets == nullptr) {
        throw std::runtime_error("IndexTTS2 session requires assets");
    }
    return assets;
}

bool is_v2_5_variant(const IndexTTS2Assets & assets) {
    return index_tts2_variant_from_version(assets.config.version) == IndexTTS2Variant::kV2_5;
}

void validate_matmul_weight_storage(engine::assets::TensorStorageType storage_type, const char * option_name) {
    if (storage_type == engine::assets::TensorStorageType::Native ||
        storage_type == engine::assets::TensorStorageType::F32 ||
        storage_type == engine::assets::TensorStorageType::F16 ||
        storage_type == engine::assets::TensorStorageType::BF16 ||
        storage_type == engine::assets::TensorStorageType::Q8_0) {
        return;
    }
    throw std::runtime_error(std::string(option_name) + " supports only native, f32, f16, bf16, and q8_0");
}

void validate_conv_weight_storage(engine::assets::TensorStorageType storage_type, const char * option_name) {
    if (storage_type == engine::assets::TensorStorageType::Native ||
        storage_type == engine::assets::TensorStorageType::F32 ||
        storage_type == engine::assets::TensorStorageType::F16) {
        return;
    }
    throw std::runtime_error(std::string(option_name) + " supports only native, f32, and f16");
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

IndexTTS2AudioIdentity audio_identity(const runtime::AudioBuffer & audio) {
    return {
        audio.sample_rate,
        audio.channels,
        static_cast<uint64_t>(audio.samples.size()),
        hash_audio_samples(audio),
    };
}

bool same_identity(const IndexTTS2AudioIdentity & lhs, const IndexTTS2AudioIdentity & rhs) {
    return lhs.sample_rate == rhs.sample_rate &&
        lhs.channels == rhs.channels &&
        lhs.sample_count == rhs.sample_count &&
        lhs.sample_hash == rhs.sample_hash;
}

std::size_t resolve_cache_slots(
    const runtime::SessionOptions & options,
    std::initializer_list<std::string_view> keys,
    const char * option_name) {
    constexpr int64_t kDefaultCacheSlots = 1;
    const int64_t slots = runtime::parse_i64_option(options.options, keys)
        .value_or(kDefaultCacheSlots);
    if (slots < 0) {
        throw std::runtime_error(std::string(option_name) + " must be non-negative");
    }
    if (static_cast<std::uint64_t>(slots) > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error(std::string(option_name) + " is too large");
    }
    return static_cast<std::size_t>(slots);
}

std::vector<float> channel_first_to_time_major(
    const std::vector<float> & values,
    int64_t channels,
    int64_t frames) {
    if (static_cast<int64_t>(values.size()) != channels * frames) {
        throw std::runtime_error("IndexTTS2 channel-first tensor size mismatch");
    }
    std::vector<float> out(static_cast<size_t>(frames * channels));
    for (int64_t frame = 0; frame < frames; ++frame) {
        for (int64_t channel = 0; channel < channels; ++channel) {
            out[static_cast<size_t>(frame * channels + channel)] =
                values[static_cast<size_t>(channel * frames + frame)];
        }
    }
    return out;
}

std::vector<float> add_latent_to_semantic(
    const IndexTTS2SemanticCodecOutput & semantic,
    const IndexTTS2S2MelSequence & latent) {
    if (semantic.frames != latent.frames || semantic.dims != latent.dims || semantic.dims != kSemanticDim) {
        throw std::runtime_error("IndexTTS2 semantic embedding and GPT latent shape mismatch");
    }
    if (static_cast<int64_t>(semantic.embedding_channel_first.size()) != semantic.dims * semantic.frames ||
        static_cast<int64_t>(latent.values.size()) != latent.frames * latent.dims) {
        throw std::runtime_error("IndexTTS2 semantic embedding and GPT latent value count mismatch");
    }
    std::vector<float> out(static_cast<size_t>(semantic.frames * semantic.dims));
    for (int64_t frame = 0; frame < semantic.frames; ++frame) {
        for (int64_t dim = 0; dim < semantic.dims; ++dim) {
            out[static_cast<size_t>(frame * semantic.dims + dim)] =
                semantic.embedding_channel_first[static_cast<size_t>(dim * semantic.frames + frame)] +
                latent.values[static_cast<size_t>(frame * latent.dims + dim)];
        }
    }
    return out;
}

std::vector<float> concat_conditions(
    const IndexTTS2S2MelSequence & prompt,
    const IndexTTS2S2MelSequence & generated) {
    if (prompt.dims != kConditionDim || generated.dims != kConditionDim) {
        throw std::runtime_error("IndexTTS2 condition dimension mismatch");
    }
    std::vector<float> out;
    out.reserve(prompt.values.size() + generated.values.size());
    out.insert(out.end(), prompt.values.begin(), prompt.values.end());
    out.insert(out.end(), generated.values.begin(), generated.values.end());
    return out;
}

void append_silence(runtime::AudioBuffer & audio, int ms) {
    if (ms <= 0 || audio.sample_rate <= 0 || audio.channels <= 0) {
        return;
    }
    const int64_t samples = static_cast<int64_t>(audio.sample_rate) * ms / 1000;
    audio.samples.insert(
        audio.samples.end(),
        static_cast<size_t>(samples * audio.channels),
        0.0F);
}

std::vector<float> scaled_emotion_weights(const std::vector<float> & values, float alpha) {
    if (static_cast<int64_t>(values.size()) != kEmotionCount) {
        throw std::runtime_error("IndexTTS2 emotion vector must contain exactly 8 values");
    }
    std::vector<float> out = values;
    const float scale = std::clamp(alpha, 0.0F, 1.0F);
    if (scale != 1.0F) {
        for (float & value : out) {
            value = static_cast<float>(static_cast<int>(value * scale * 10000.0F)) / 10000.0F;
        }
    }
    return out;
}

bool mem_saver_from_options(const runtime::SessionOptions & options) {
    if (const auto value = runtime::find_option(options.options, {"index_tts2.mem_saver", "mem_saver"})) {
        return runtime::parse_bool_option(*value, "index_tts2.mem_saver");
    }
    return false;
}

}  // namespace

IndexTTS2Session::IndexTTS2Session(
    runtime::TaskSpec task,
    runtime::SessionOptions options,
    std::shared_ptr<const IndexTTS2Assets> assets)
    : RuntimeSessionBase(options),
      task_(task),
      assets_(require_assets(std::move(assets))),
      tokenizer_(assets_),
      speaker_cache_(resolve_cache_slots(this->options(), {"index_tts2.speaker_cache_slots"}, "index_tts2.speaker_cache_slots")),
      emotion_cache_(resolve_cache_slots(this->options(), {"index_tts2.emotion_cache_slots"}, "index_tts2.emotion_cache_slots")),
      emotion_text_weights_cache_(resolve_cache_slots(this->options(), {"index_tts2.emotion_text_cache_slots"}, "index_tts2.emotion_text_cache_slots")) {
    gpt_graph_arena_bytes_ = runtime::parse_size_mb_option(
        options.options, {"index_tts2.gpt_graph_arena_mb"}, gpt_graph_arena_bytes_);
    s2mel_graph_arena_bytes_ = runtime::parse_size_mb_option(
        options.options, {"index_tts2.s2mel_graph_arena_mb"}, s2mel_graph_arena_bytes_);
    reference_graph_arena_bytes_ = runtime::parse_size_mb_option(
        options.options, {"index_tts2.reference_graph_arena_mb"}, reference_graph_arena_bytes_);
    emotion_text_prefill_graph_arena_bytes_ = runtime::parse_size_mb_option(
        options.options, {"index_tts2.emotion_text_prefill_graph_arena_mb"}, emotion_text_prefill_graph_arena_bytes_);
    emotion_text_decode_graph_arena_bytes_ = runtime::parse_size_mb_option(
        options.options, {"index_tts2.emotion_text_decode_graph_arena_mb"}, emotion_text_decode_graph_arena_bytes_);
    weight_context_bytes_ = runtime::parse_size_mb_option(
        options.options, {"index_tts2.weight_context_mb"}, weight_context_bytes_);
    if (const auto value = runtime::parse_int_option(
            options.options,
            {"index_tts2.emotion_text_max_tokens", "index_tts2.emotion_text_max_new_tokens"})) {
        if (*value <= 0) {
            throw std::runtime_error("index_tts2.emotion_text_max_tokens must be positive");
        }
        emotion_text_max_tokens_ = *value;
    }
    if (const auto it = options.options.find("index_tts2.weight_type"); it != options.options.end()) {
        matmul_weight_storage_type_ = engine::assets::parse_tensor_storage_type(it->second);
        validate_matmul_weight_storage(matmul_weight_storage_type_, "index_tts2.weight_type");
    }
    if (const auto it = options.options.find("index_tts2.conv_weight_type"); it != options.options.end()) {
        conv_weight_storage_type_ = engine::assets::parse_tensor_storage_type(it->second);
        validate_conv_weight_storage(conv_weight_storage_type_, "index_tts2.conv_weight_type");
    }
    // Derived conv weights (weight-norm recomputed at load) with Native storage are kept
    // as F32, doubling conv weight bandwidth; on HIP the conv/im2col paths support F16
    // and measure significantly faster with it, so make F16 the default there.
    if (conv_weight_storage_type_ == engine::assets::TensorStorageType::Native &&
        execution_context().backend_type() == engine::core::BackendType::Hip) {
        conv_weight_storage_type_ = engine::assets::TensorStorageType::F16;
    }
    mem_saver_ = mem_saver_from_options(options);
    for (const auto & [key, _] : options.options) {
        if (key.rfind("index_tts2.", 0) == 0 &&
            key != "index_tts2.gpt_graph_arena_mb" &&
            key != "index_tts2.s2mel_graph_arena_mb" &&
            key != "index_tts2.reference_graph_arena_mb" &&
            key != "index_tts2.emotion_text_prefill_graph_arena_mb" &&
            key != "index_tts2.emotion_text_decode_graph_arena_mb" &&
            key != "index_tts2.emotion_text_max_tokens" &&
            key != "index_tts2.emotion_text_max_new_tokens" &&
            key != "index_tts2.weight_context_mb" &&
            key != "index_tts2.weight_type" &&
            key != "index_tts2.conv_weight_type" &&
            key != "index_tts2.mem_saver" &&
            key != "index_tts2.speaker_cache_slots" &&
            key != "index_tts2.emotion_cache_slots" &&
            key != "index_tts2.emotion_text_cache_slots" &&
            key != "index_tts2.gpt.cuda_sampling_policy" &&
            key != "index_tts2.s2mel.cuda_sampling_policy") {
            throw std::runtime_error("unknown IndexTTS2 session option: " + key);
        }
    }
    if ((task_.mode != runtime::RunMode::Offline && task_.mode != runtime::RunMode::Streaming) ||
        (task_.task != runtime::VoiceTaskKind::Tts && task_.task != runtime::VoiceTaskKind::VoiceCloning)) {
        throw std::runtime_error("IndexTTS2 supports offline and segment-streaming TTS and voice-cloning sessions");
    }

    semantic_encoder_ = std::make_unique<IndexTTS2Wav2Vec2BertRuntime>(
        assets_,
        execution_context(),
        reference_graph_arena_bytes_,
        weight_context_bytes_,
        matmul_weight_storage_type_,
        conv_weight_storage_type_);
    semantic_codec_ = std::make_unique<IndexTTS2SemanticCodecRuntime>(
        assets_,
        execution_context(),
        reference_graph_arena_bytes_,
        weight_context_bytes_,
        matmul_weight_storage_type_,
        conv_weight_storage_type_);
    style_encoder_ = std::make_unique<engine::modules::CampplusEncoderRuntime>(
        *assets_->campplus_weights, execution_context(),
        engine::modules::CampplusEncoderConfig{assets_->config.s2mel.n_mels, assets_->config.s2mel.style_dim},
        engine::modules::CampplusEncoderOptions{conv_weight_storage_type_});
    gpt_ = std::make_unique<IndexTTS2GptRuntime>(
        assets_,
        execution_context(),
        gpt_graph_arena_bytes_,
        weight_context_bytes_,
        matmul_weight_storage_type_,
        conv_weight_storage_type_);
    s2mel_ = std::make_unique<IndexTTS2S2MelRuntime>(
        assets_,
        execution_context(),
        s2mel_graph_arena_bytes_,
        weight_context_bytes_,
        matmul_weight_storage_type_,
        conv_weight_storage_type_);
    vocoder_ = std::make_unique<IndexTTS2BigVganVocoder>(
        assets_,
        options.backend,
        conv_weight_storage_type_);
    int64_t matrix_rows = 0;
    for (const int64_t count : assets_->config.emo_num) {
        matrix_rows += count;
    }
    speaker_matrix_ = assets_->speaker_matrix->require_f32("tensor", {matrix_rows, kStyleDim});
    emotion_matrix_ = assets_->emotion_matrix->require_f32("tensor", {matrix_rows, kGptDim});
    assets_->speaker_matrix->release_storage();
    assets_->emotion_matrix->release_storage();
}

bool IndexTTS2Session::AudioIdentityEqual::operator()(
    const IndexTTS2AudioIdentity & lhs,
    const IndexTTS2AudioIdentity & rhs) const {
    return same_identity(lhs, rhs);
}

std::string IndexTTS2Session::family() const {
    return "index_tts2";
}

runtime::VoiceTaskKind IndexTTS2Session::task_kind() const {
    return task_.task;
}

runtime::RunMode IndexTTS2Session::run_mode() const {
    return task_.mode;
}

void IndexTTS2Session::prepare(const runtime::SessionPreparationRequest & request) {
    if (request.text.has_value() || runtime::find_option(request.options, {"text", "prompt"}).has_value()) {
        std::string text;
        if (request.text.has_value()) {
            text = request.text->text;
        } else if (const auto value = runtime::find_option(request.options, {"text", "prompt"})) {
            text = *value;
        }
        text = engine::io::trim_ascii_whitespace(text);
        if (text.empty()) {
            throw std::runtime_error("IndexTTS2 request requires text_input or text option");
        }
        IndexTTS2GenerationOptions generation;
        if (const auto value = runtime::parse_int_option(request.options, {"max_tokens"})) {
            if (*value <= 0) {
                throw runtime::InvalidRequestError("IndexTTS2 max_tokens must be positive");
            }
            generation.max_mel_tokens = *value;
        }
        if (const auto value = runtime::parse_int_option(request.options, {"num_beams"})) {
            if (*value <= 0) {
                throw runtime::InvalidRequestError("IndexTTS2 num_beams must be positive");
            }
            generation.num_beams = *value;
        }
        std::string language;
        if (is_v2_5_variant(*assets_)) {
            if (const auto value = runtime::find_option(request.options, {"language"})) {
                language = normalize_index_tts2_language(*value);
            }
        }
        const int text_chunk_tokens = runtime::parse_int_option(request.options, {"text_chunk_tokens"})
            .value_or(IndexTTS2Request{}.text_chunk_tokens);
        if (text_chunk_tokens <= 0 || text_chunk_tokens > 600) {
            throw runtime::InvalidRequestError("IndexTTS2 text_chunk_tokens must be between 1 and 600");
        }
        const auto normalization = runtime::find_option(request.options, {"text_normalization"});
        const bool text_normalization = normalization
            ? runtime::parse_bool_option(*normalization, "text_normalization")
            : IndexTTS2Request{}.text_normalization;
        const auto text_encoding = tokenizer_.encode_for_inference(
            text,
            text_chunk_tokens,
            language,
            text_normalization);
        for (const auto & segment : text_encoding.segment_token_ids) {
            const int64_t gpt_text_tokens = is_v2_5_variant(*assets_)
                ? static_cast<int64_t>(align_index_tts2_gpt_text_tokens(segment).size())
                : static_cast<int64_t>(segment.size());
            gpt_->prepare_generation(
                gpt_text_tokens,
                generation.max_mel_tokens,
                generation.num_beams);
        }
    }
    mark_prepared();
}

const IndexTTS2Session::SpeakerState & IndexTTS2Session::resolve_speaker_state(const runtime::AudioBuffer & audio) {
    const auto identity = audio_identity(audio);
    if (const auto * cached = speaker_cache_.find(identity)) {
        debug::trace_log_scalar("index_tts2.speaker_cache.hit", 1);
        debug::trace_log_scalar("index_tts2.speaker_cache.slots", static_cast<int64_t>(speaker_cache_.capacity()));
        debug::trace_log_scalar("index_tts2.speaker_cache.entries", static_cast<int64_t>(speaker_cache_.size()));
        debug::trace_log_scalar("index_tts2.speaker_cache.evicted", 0);
        return *cached;
    }
    const bool will_evict = speaker_cache_.capacity() > 0 && speaker_cache_.size() >= speaker_cache_.capacity();
    const auto start = Clock::now();
    const auto prepared = prepare_index_tts2_reference_audio(
        audio.samples,
        audio.sample_rate,
        audio.channels,
        assets_->config.s2mel,
        static_cast<size_t>(std::max(1, options().backend.threads)),
        true);
    semantic_encoder_->prepare(prepared.semantic_features.frames);
    auto semantic = semantic_encoder_->encode(prepared.semantic_features);
    IndexTTS2S2MelSequence prompt_condition;
    if (is_v2_5_variant(*assets_)) {
        // Official v2.5 regulates the raw (normalized) w2v-bert semantic
        // directly; the semantic codec is only used to decode generated codes.
        debug::trace_log_scalar("index_tts2.s2mel.reference_mel_frames", static_cast<double>(prepared.mel.frames));
        s2mel_->prepare_length_regulator(semantic.frames, prepared.mel.frames);
        prompt_condition = s2mel_->regulate_length(
            semantic.values,
            semantic.frames,
            prepared.mel.frames);
    } else {
        semantic_codec_->prepare_quantize(semantic.frames);
        auto reference_codes = semantic_codec_->quantize(semantic);
        const auto reference_content = channel_first_to_time_major(
            reference_codes.embedding_channel_first,
            reference_codes.dims,
            reference_codes.frames);
        debug::trace_log_scalar("index_tts2.s2mel.reference_mel_frames", static_cast<double>(prepared.mel.frames));
        s2mel_->prepare_length_regulator(reference_codes.frames, prepared.mel.frames);
        prompt_condition = s2mel_->regulate_length(
            reference_content,
            reference_codes.frames,
            prepared.mel.frames);
    }

    SpeakerState state;
    state.identity = identity;
    state.semantic = std::move(semantic);
    state.reference_mel = prepared.mel;
    state.style = style_encoder_->embed_from_features(
        prepared.campplus_fbank.values,
        prepared.campplus_fbank.frames,
        prepared.campplus_fbank.dims);
    state.prompt_condition = std::move(prompt_condition);
    if (speaker_cache_.capacity() == 0) {
        uncached_speaker_state_ = std::move(state);
    } else {
        speaker_cache_.put(identity, std::move(state));
    }
    if (mem_saver_) {
        semantic_encoder_->release_graph();
        semantic_codec_->release_graphs();
        s2mel_->release_pre_cfm_graphs();
        style_encoder_->release_runtime_graphs();
    }
    debug::trace_log_scalar("index_tts2.speaker_cache.hit", 0);
    debug::trace_log_scalar("index_tts2.speaker_cache.slots", static_cast<int64_t>(speaker_cache_.capacity()));
    debug::trace_log_scalar("index_tts2.speaker_cache.entries", static_cast<int64_t>(speaker_cache_.size()));
    debug::trace_log_scalar("index_tts2.speaker_cache.evicted", will_evict ? 1 : 0);
    debug::timing_log_scalar("index_tts2.speaker_state_ms", engine::debug::elapsed_ms(start));
    if (speaker_cache_.capacity() == 0) {
        return *uncached_speaker_state_;
    }
    const auto * cached = speaker_cache_.find(identity);
    if (cached == nullptr) {
        throw std::runtime_error("IndexTTS2 speaker cache insert failed");
    }
    return *cached;
}

const IndexTTS2Session::EmotionState & IndexTTS2Session::resolve_emotion_state(const runtime::AudioBuffer & audio) {
    const auto identity = audio_identity(audio);
    if (const auto * cached = emotion_cache_.find(identity)) {
        debug::trace_log_scalar("index_tts2.emotion_cache.hit", 1);
        debug::trace_log_scalar("index_tts2.emotion_cache.slots", static_cast<int64_t>(emotion_cache_.capacity()));
        debug::trace_log_scalar("index_tts2.emotion_cache.entries", static_cast<int64_t>(emotion_cache_.size()));
        debug::trace_log_scalar("index_tts2.emotion_cache.evicted", 0);
        return *cached;
    }
    const bool will_evict = emotion_cache_.capacity() > 0 && emotion_cache_.size() >= emotion_cache_.capacity();
    const auto start = Clock::now();
    const auto prepared = prepare_index_tts2_reference_audio(
        audio.samples,
        audio.sample_rate,
        audio.channels,
        assets_->config.s2mel,
        static_cast<size_t>(std::max(1, options().backend.threads)),
        false);
    semantic_encoder_->prepare(prepared.semantic_features.frames);
    EmotionState state;
    state.identity = identity;
    state.semantic = semantic_encoder_->encode(prepared.semantic_features);
    if (emotion_cache_.capacity() == 0) {
        uncached_emotion_state_ = std::move(state);
    } else {
        emotion_cache_.put(identity, std::move(state));
    }
    if (mem_saver_) {
        semantic_encoder_->release_graph();
    }
    debug::trace_log_scalar("index_tts2.emotion_cache.hit", 0);
    debug::trace_log_scalar("index_tts2.emotion_cache.slots", static_cast<int64_t>(emotion_cache_.capacity()));
    debug::trace_log_scalar("index_tts2.emotion_cache.entries", static_cast<int64_t>(emotion_cache_.size()));
    debug::trace_log_scalar("index_tts2.emotion_cache.evicted", will_evict ? 1 : 0);
    debug::timing_log_scalar("index_tts2.emotion_state_ms", engine::debug::elapsed_ms(start));
    if (emotion_cache_.capacity() == 0) {
        return *uncached_emotion_state_;
    }
    const auto * cached = emotion_cache_.find(identity);
    if (cached == nullptr) {
        throw std::runtime_error("IndexTTS2 emotion cache insert failed");
    }
    return *cached;
}

std::vector<float> IndexTTS2Session::explicit_emotion_matrix_vector(
    const std::vector<float> & emotion_weights,
    const engine::modules::CampplusEncoderOutputs & style,
    bool use_random,
    uint32_t seed) const {
    if (static_cast<int64_t>(emotion_weights.size()) != kEmotionCount ||
        style.embedding_size != kStyleDim ||
        static_cast<int64_t>(style.embedding.size()) != kStyleDim) {
        throw std::runtime_error("IndexTTS2 explicit emotion matrix input shape mismatch");
    }
    std::vector<float> out(static_cast<size_t>(kGptDim), 0.0F);
    int64_t row_offset = 0;
    std::mt19937 rng(seed);
    for (int64_t emotion = 0; emotion < kEmotionCount; ++emotion) {
        const int64_t rows = assets_->config.emo_num[static_cast<size_t>(emotion)];
        int64_t best_row = 0;
        if (rows <= 0) {
            throw std::runtime_error("IndexTTS2 emo_num contains non-positive group size");
        }
        if (use_random) {
            std::uniform_int_distribution<int64_t> distribution(0, rows - 1);
            best_row = distribution(rng);
        } else {
            float best_score = -std::numeric_limits<float>::infinity();
            for (int64_t row = 0; row < rows; ++row) {
                const float * matrix_row = speaker_matrix_.data() + static_cast<std::ptrdiff_t>((row_offset + row) * kStyleDim);
                float dot = 0.0F;
                float lhs_norm = 0.0F;
                float rhs_norm = 0.0F;
                for (int64_t dim = 0; dim < kStyleDim; ++dim) {
                    const float lhs = style.embedding[static_cast<size_t>(dim)];
                    const float rhs = matrix_row[dim];
                    dot += lhs * rhs;
                    lhs_norm += lhs * lhs;
                    rhs_norm += rhs * rhs;
                }
                const float score = dot / (std::sqrt(lhs_norm) * std::sqrt(rhs_norm) + 1.0e-12F);
                if (score > best_score) {
                    best_score = score;
                    best_row = row;
                }
            }
        }
        const float * emotion_row = emotion_matrix_.data() + static_cast<std::ptrdiff_t>((row_offset + best_row) * kGptDim);
        for (int64_t dim = 0; dim < kGptDim; ++dim) {
            out[static_cast<size_t>(dim)] += emotion_weights[static_cast<size_t>(emotion)] * emotion_row[dim];
        }
        row_offset += rows;
    }
    return out;
}

std::vector<float> IndexTTS2Session::resolve_emotion_vector(
    const IndexTTS2Request & request,
    const SpeakerState & speaker,
    const EmotionState & emotion) {
    std::vector<float> explicit_weights;
    if (request.use_emotion_text) {
        const auto emotion_text = request.emotion_text.value_or(request.text);
        if (const auto * cached = emotion_text_weights_cache_.find(emotion_text)) {
            debug::trace_log_scalar("index_tts2.qwen_emotion.text_cache.hit", 1);
            debug::trace_log_scalar("index_tts2.qwen_emotion.text_cache.slots", static_cast<int64_t>(emotion_text_weights_cache_.capacity()));
            debug::trace_log_scalar("index_tts2.qwen_emotion.text_cache.entries", static_cast<int64_t>(emotion_text_weights_cache_.size()));
            debug::trace_log_scalar("index_tts2.qwen_emotion.text_cache.evicted", 0);
            explicit_weights = *cached;
        } else {
            const bool will_evict =
                emotion_text_weights_cache_.capacity() > 0 &&
                emotion_text_weights_cache_.size() >= emotion_text_weights_cache_.capacity();
            if (!qwen_emotion_) {
                qwen_emotion_ = std::make_unique<IndexTTS2Qwen3EmotionRuntime>(
                    assets_, execution_context(), emotion_text_prefill_graph_arena_bytes_,
                    emotion_text_decode_graph_arena_bytes_, weight_context_bytes_, matmul_weight_storage_type_);
            }
            explicit_weights = qwen_emotion_->infer(emotion_text, emotion_text_max_tokens_).values;
            if (mem_saver_) {
                qwen_emotion_->release_graphs();
            }
            emotion_text_weights_cache_.put(emotion_text, explicit_weights);
            debug::trace_log_scalar("index_tts2.qwen_emotion.text_cache.hit", 0);
            debug::trace_log_scalar("index_tts2.qwen_emotion.text_cache.slots", static_cast<int64_t>(emotion_text_weights_cache_.capacity()));
            debug::trace_log_scalar("index_tts2.qwen_emotion.text_cache.entries", static_cast<int64_t>(emotion_text_weights_cache_.size()));
            debug::trace_log_scalar("index_tts2.qwen_emotion.text_cache.evicted", will_evict ? 1 : 0);
        }
    } else if (request.emotion_vector.has_value()) {
        explicit_weights = *request.emotion_vector;
    }

    if (explicit_weights.empty()) {
        return gpt_->merge_emotion_vector(
            speaker.semantic.values,
            speaker.semantic.frames,
            emotion.semantic.values,
            emotion.semantic.frames,
            request.emotion_alpha);
    }

    auto scaled_weights = scaled_emotion_weights(explicit_weights, request.emotion_alpha);
    auto matrix = explicit_emotion_matrix_vector(
        scaled_weights,
        speaker.style,
        request.use_random_emotion,
        request.generation.seed);
    const float weight_sum = std::accumulate(scaled_weights.begin(), scaled_weights.end(), 0.0F);
    if (weight_sum != 1.0F) {
        auto base = gpt_->merge_emotion_vector(
            speaker.semantic.values,
            speaker.semantic.frames,
            emotion.semantic.values,
            emotion.semantic.frames,
            1.0F);
        for (size_t i = 0; i < matrix.size(); ++i) {
            matrix[i] += (1.0F - weight_sum) * base[i];
        }
    }
    return matrix;
}

runtime::AudioBuffer IndexTTS2Session::synthesize_segment(
    const std::vector<int32_t> & text_tokens,
    int32_t lang_id,
    const SpeakerState & speaker,
    const EmotionState & emotion,
    const std::vector<float> & emotion_vector,
    const IndexTTS2GenerationOptions & options,
    uint32_t segment_seed) {
    const bool v2_5 = is_v2_5_variant(*assets_);
    IndexTTS2GptGenerationRequest generation;
    generation.text_tokens = text_tokens;
    if (v2_5) {
        generation.speaker_style = speaker.style.embedding;
        generation.lang_id = lang_id;
    } else {
        generation.speaker_semantic = speaker.semantic.values;
        generation.speaker_frames = speaker.semantic.frames;
    }
    generation.emotion_semantic = emotion.semantic.values;
    generation.emotion_frames = emotion.semantic.frames;
    generation.emotion_vector = emotion_vector;
    generation.top_p = options.top_p;
    generation.top_k = options.top_k;
    generation.temperature = options.temperature;
    generation.repetition_penalty = options.repetition_penalty;
    generation.do_sample = options.do_sample;
    generation.length_penalty = options.length_penalty;
    generation.num_beams = options.num_beams;
    generation.max_mel_tokens = options.max_mel_tokens;
    generation.seed = segment_seed;

    const auto gen_start = Clock::now();
    auto generated = gpt_->generate_speech(generation);
    if (mem_saver_) {
        gpt_->release_conditioning_graphs();
    }
    debug::timing_log_scalar("index_tts2.gpt.generate_ms", engine::debug::elapsed_ms(gen_start));
    if (generated.codes.empty()) {
        throw std::runtime_error("IndexTTS2 GPT generated no acoustic codes");
    }
    const int64_t code_frames = static_cast<int64_t>(generated.codes.size());

    const auto s2mel_start = Clock::now();
    semantic_codec_->prepare_codes(code_frames);
    auto semantic = semantic_codec_->codes_to_embedding(generated.codes, code_frames);
    if (mem_saver_) {
        semantic_codec_->release_graphs();
    }
    std::vector<float> content;
    int64_t content_frames = 0;
    if (v2_5) {
        // v2.5: the codec decode (with its 2x upsample) yields the S2Mel
        // content directly; there is no GPT latent projection in this variant.
        content = channel_first_to_time_major(
            semantic.embedding_channel_first,
            semantic.dims,
            semantic.frames);
        content_frames = semantic.frames;
    } else {
        const auto forward_start = Clock::now();
        auto latent = gpt_->forward_latent(
            generated.speech_conditioning_latent,
            text_tokens,
            generated.codes,
            emotion.semantic.values,
            emotion.semantic.frames,
            emotion_vector);
        debug::timing_log_scalar("index_tts2.gpt.forward_ms", engine::debug::elapsed_ms(forward_start));
        s2mel_->prepare_gpt_layer(latent.frames);
        auto projected = s2mel_->project_gpt_latent(latent.values, latent.frames);
        content = add_latent_to_semantic(semantic, projected);
        content_frames = code_frames;
    }
    const int64_t target_frames =
        static_cast<int64_t>(static_cast<float>(content_frames) * 1.72F * options.duration_factor);
    const int64_t total_frames = speaker.prompt_condition.frames + target_frames;
    s2mel_->prepare_length_regulator(content_frames, target_frames);
    auto generated_condition = s2mel_->regulate_length(content, content_frames, target_frames);
    auto condition = concat_conditions(speaker.prompt_condition, generated_condition);
    if (mem_saver_) {
        gpt_->release_generation_graphs();
        s2mel_->release_pre_cfm_graphs();
    }
    s2mel_->prepare_cfm(total_frames, kInferenceCfgRate > 0.0F);
    auto mel = s2mel_->infer_mel(
        condition,
        total_frames,
        speaker.reference_mel.values,
        speaker.reference_mel.frames,
        speaker.style.embedding,
        kDiffusionSteps,
        kInferenceCfgRate,
        segment_seed,
        generated.rng_offset_blocks);
    debug::timing_log_scalar("index_tts2.s2mel.total_ms", engine::debug::elapsed_ms(s2mel_start));
    if (mem_saver_) {
        s2mel_->release_cfm_graph();
    }

    const auto vocoder_start = Clock::now();
    if (options.trim_tail_noise) {
        trim_tail_noise(mel);
    }
    auto audio = vocoder_->synthesize(mel.values, mel.frames);
    debug::timing_log_scalar("index_tts2.vocoder_ms", engine::debug::elapsed_ms(vocoder_start));
    if (mem_saver_) {
        vocoder_->release_runtime_graph();
    }
    runtime::AudioBuffer out;
    out.sample_rate = audio.sample_rate;
    out.channels = 1;
    out.samples = std::move(audio.waveform);
    return out;
}

runtime::TaskResult IndexTTS2Session::run(const runtime::TaskRequest & request) {
    return synthesize(request, false);
}

runtime::TaskResult IndexTTS2Session::generate_stream(const runtime::TaskRequest & request) {
    return synthesize(request, true);
}

runtime::TaskResult IndexTTS2Session::synthesize(const runtime::TaskRequest & request, bool streaming) {
    require_prepared("IndexTTS2 run");
    const auto wall_start = Clock::now();
    auto parsed = parse_index_tts2_request(request);
    if (!parsed.speaker_audio.has_value()) {
        throw std::runtime_error("IndexTTS2 request requires speaker audio");
    }
    const runtime::AudioBuffer * emotion_audio = parsed.emotion_audio.has_value()
        ? &*parsed.emotion_audio
        : &*parsed.speaker_audio;
    if (parsed.emotion_vector.has_value() || parsed.use_emotion_text) {
        emotion_audio = &*parsed.speaker_audio;
    }

    const auto & speaker = resolve_speaker_state(*parsed.speaker_audio);
    const bool emotion_same_as_speaker = same_identity(audio_identity(*emotion_audio), speaker.identity);
    debug::trace_log_scalar("index_tts2.emotion_audio.same_as_speaker", emotion_same_as_speaker);
    const auto & emotion = resolve_emotion_state(*emotion_audio);
    const auto emotion_vector = resolve_emotion_vector(parsed, speaker, emotion);
    if (mem_saver_) {
        gpt_->release_conditioning_graphs();
    }
    const auto text_chunk_size = engine::text::parse_text_chunk_size_override(request.options);
    const auto text_chunk_mode = engine::text::parse_text_chunk_mode_override(request.options)
        .value_or(engine::text::TextChunkMode::Default);
    const std::vector<std::string> text_chunks = text_chunk_size.has_value()
        ? engine::text::split_text_chunks(parsed.text, *text_chunk_size, text_chunk_mode)
        : std::vector<std::string>{parsed.text};
    if (text_chunks.empty()) {
        throw std::runtime_error("IndexTTS2 text chunking produced no chunks");
    }

    const bool v2_5 = is_v2_5_variant(*assets_);
    std::vector<std::vector<int32_t>> segment_token_ids;
    std::vector<int32_t> segment_lang_ids;
    for (const auto & text_chunk : text_chunks) {
        const auto text_encoding = tokenizer_.encode_for_inference(
            text_chunk,
            parsed.text_chunk_tokens,
            parsed.language,
            parsed.text_normalization);
        const int32_t lang_id = v2_5 ? IndexTTS2TextTokenizer::lang_to_id(text_encoding.lang) : 0;
        for (const auto & ids : text_encoding.segment_token_ids) {
            segment_token_ids.push_back(ids);
            segment_lang_ids.push_back(lang_id);
        }
    }

    runtime::AudioBuffer merged;
    for (size_t i = 0; i < segment_token_ids.size(); ++i) {
        auto segment_audio = synthesize_segment(
            segment_token_ids[i],
            segment_lang_ids[i],
            speaker,
            emotion,
            emotion_vector,
            parsed.generation,
            parsed.generation.seed + static_cast<uint32_t>(i));
        runtime::AudioBuffer chunk;
        chunk.sample_rate = segment_audio.sample_rate;
        chunk.channels = segment_audio.channels;
        if (i > 0) {
            append_silence(chunk, parsed.interval_silence_ms);
        }
        runtime::append_audio_buffer(chunk, segment_audio);
        runtime::append_audio_buffer(merged, chunk);
        if (streaming && stream_event_sink()) {
            runtime::StreamEvent event;
            event.audio_output = std::move(chunk);
            stream_event_sink()(event);
        }
    }

    // Fade only the final 20 ms of offline mono audio to avoid an abrupt cutoff.
    if (!streaming) {
        const size_t n = std::min<size_t>(merged.samples.size(), merged.sample_rate / 50);
        for (size_t i = 0; i < n; ++i) {
            const double phase = 3.141592653589793 * i / std::max<size_t>(1, n - 1);
            merged.samples[merged.samples.size() - 1 - i] *= static_cast<float>(0.5 * (1.0 - std::cos(phase)));
        }
    }

    runtime::TaskResult result;
    result.audio_output = std::move(merged);
    debug::trace_log_scalar("index_tts2.path.use_emotion_text", parsed.use_emotion_text);
    debug::trace_log_scalar("index_tts2.path.has_emotion_vector", parsed.emotion_vector.has_value());
    debug::trace_log_scalar("index_tts2.path.has_emotion_audio", parsed.emotion_audio.has_value());
    if (text_chunk_size.has_value()) {
        debug::trace_log_scalar("index_tts2.text_chunk_size", *text_chunk_size);
        debug::trace_log_scalar("index_tts2.text_chunk_mode", engine::text::text_chunk_mode_name(text_chunk_mode));
    }
    debug::trace_log_scalar("index_tts2.text_chunk_count", static_cast<int64_t>(text_chunks.size()));
    debug::trace_log_scalar("index_tts2.text.segment_count", static_cast<int64_t>(segment_token_ids.size()));
    debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start));
    return result;
}

}  // namespace engine::models::index_tts2
