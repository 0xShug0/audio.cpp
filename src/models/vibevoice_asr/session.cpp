#include "engine/models/vibevoice_asr/session.h"

#include "engine/framework/assets/bundled_assets.h"
#include "engine/framework/audio/chunking.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/model_routing.h"
#include "engine/framework/runtime/partial_text.h"
#include "engine/framework/sampling/torch_random.h"
#include "engine/framework/runtime/registry.h"

#include <ggml.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::vibevoice_asr {
namespace {

using Clock = std::chrono::steady_clock;
constexpr size_t kDefaultTokenizerWeightContextBytes = 8ull * 1024ull * 1024ull;
constexpr size_t kDefaultConnectorWeightContextBytes = 8ull * 1024ull * 1024ull;
constexpr size_t kDefaultDecoderWeightContextBytes = 8ull * 1024ull * 1024ull;
constexpr double kDefaultAudioChunkSeconds = 20.0 * 60.0;
constexpr int64_t kStreamingDecoderInitialCacheSteps = 1024;

std::shared_ptr<const VibeVoiceASRAssets> require_assets(std::shared_ptr<const VibeVoiceASRAssets> assets) {
    if (assets == nullptr) {
        throw std::runtime_error("VibeVoice-ASR session requires assets");
    }
    return assets;
}

assets::TensorStorageType option_weight_type(
    const runtime::SessionOptions & options,
    std::initializer_list<const char *> keys,
    assets::TensorStorageType fallback) {
    for (const char * key : keys) {
        const auto it = options.options.find(key);
        if (it != options.options.end()) {
            return assets::parse_tensor_storage_type(it->second);
        }
    }
    return fallback;
}

void validate_weight_storage(assets::TensorStorageType storage_type, const char * option_name) {
    if (storage_type == assets::TensorStorageType::Native ||
        storage_type == assets::TensorStorageType::F32 ||
        storage_type == assets::TensorStorageType::F16 ||
        storage_type == assets::TensorStorageType::BF16 ||
        storage_type == assets::TensorStorageType::Q8_0) {
        return;
    }
    throw std::runtime_error(std::string(option_name) + " supports only native, f32, f16, bf16, and q8_0");
}

std::filesystem::path default_vad_model_path() {
    return engine::assets::resolve_bundled_asset(std::filesystem::path("assets") / "framework" / "models" / "silero_vad");
}

int64_t audio_frame_count(const runtime::AudioBuffer & audio) {
    if (audio.channels <= 0) {
        throw std::runtime_error("VibeVoice-ASR audio chunking requires positive audio channels");
    }
    if (audio.samples.size() % static_cast<size_t>(audio.channels) != 0) {
        throw std::runtime_error("VibeVoice-ASR audio samples must be divisible by channel count");
    }
    return static_cast<int64_t>(audio.samples.size() / static_cast<size_t>(audio.channels));
}

int64_t streaming_decoder_cache_capacity(int64_t max_position_embeddings, int64_t required_steps) {
    const int64_t requested = std::max<int64_t>(kStreamingDecoderInitialCacheSteps, required_steps);
    return max_position_embeddings > 0 ? std::min<int64_t>(max_position_embeddings, requested) : requested;
}

bool is_allowed_session_option(const std::string & key) {
    const std::vector<std::string> suffixes = {
        ".weight_type",
        ".tokenizer_weight_type",
        ".connector_weight_type",
        ".decoder_weight_type",
        ".tokenizer_weight_context_mb",
        ".connector_weight_context_mb",
        ".decoder_weight_context_mb",
        ".max_history_steps",
        ".vad_model_path",
    };
    for (const char * prefix_value : {"vibevoice_asr", "vibevoice_asr_streaming"}) {
        const std::string prefix(prefix_value);
        if (key.rfind(prefix + ".", 0) != 0) {
            continue;
        }
        const auto suffix = key.substr(prefix.size());
        return std::find(suffixes.begin(), suffixes.end(), suffix) != suffixes.end();
    }
    return false;
}

runtime::AudioBuffer pad_audio_tail(runtime::AudioBuffer audio, int64_t target_frames) {
    if (target_frames <= 0) {
        throw std::runtime_error("VibeVoice-ASR streaming target chunk size must be positive");
    }
    const int64_t frames = audio_frame_count(audio);
    if (frames >= target_frames) {
        return audio;
    }
    audio.samples.resize(static_cast<size_t>(target_frames * audio.channels), 0.0F);
    return audio;
}

void emit_transcript_delta(
    const runtime::StreamEventCallback & sink,
    const runtime::Transcript & transcript,
    runtime::PartialTextPublisher & partials) {
    if (!sink || transcript.text.empty()) {
        return;
    }
    std::string delta = partials.publish(transcript.text);
    if (delta.empty()) {
        return;
    }
    runtime::StreamEvent event;
    event.partial_text = runtime::Transcript{std::move(delta), transcript.language};
    sink(event);
}

std::string append_streaming_transcript(
    runtime::TaskResult & total,
    const runtime::Transcript & chunk) {
    if (!total.text_output.has_value()) {
        total.text_output = runtime::Transcript{"", chunk.language};
    }
    if (!chunk.language.empty()) {
        total.text_output->language = chunk.language;
    }
    if (chunk.text.empty()) {
        return "";
    }
    std::string delta;
    const bool needs_separator =
        !total.text_output->text.empty() &&
        std::isspace(static_cast<unsigned char>(total.text_output->text.back())) == 0 &&
        std::isspace(static_cast<unsigned char>(chunk.text.front())) == 0;
    if (needs_separator) {
        total.text_output->text.push_back(' ');
        delta.push_back(' ');
    }
    total.text_output->text += chunk.text;
    delta += chunk.text;
    return delta;
}

std::string decode_json_string_fragment(const std::string & value, size_t start, size_t * end) {
    std::string decoded;
    bool escaped = false;
    size_t i = start;
    for (; i < value.size(); ++i) {
        const char ch = value[i];
        if (escaped) {
            if (ch == 'n') {
                decoded.push_back('\n');
            } else if (ch == 'r') {
                decoded.push_back('\r');
            } else if (ch == 't') {
                decoded.push_back('\t');
            } else {
                decoded.push_back(ch);
            }
            escaped = false;
            continue;
        }
        if (ch == '\\') {
            escaped = true;
            continue;
        }
        if (ch == '"') {
            ++i;
            break;
        }
        decoded.push_back(ch);
    }
    *end = i;
    return decoded;
}

void append_streaming_json_content_for_key(
    const std::string & raw_text,
    const std::string & key,
    std::string & text) {
    const std::string quoted_key = "\"" + key + "\"";
    size_t search_pos = 0;
    while (true) {
        const size_t key_pos = raw_text.find(quoted_key, search_pos);
        if (key_pos == std::string::npos) {
            return;
        }
        size_t pos = key_pos + quoted_key.size();
        while (pos < raw_text.size() && std::isspace(static_cast<unsigned char>(raw_text[pos])) != 0) {
            ++pos;
        }
        if (pos >= raw_text.size() || raw_text[pos] != ':') {
            search_pos = key_pos + quoted_key.size();
            continue;
        }
        ++pos;
        while (pos < raw_text.size() && std::isspace(static_cast<unsigned char>(raw_text[pos])) != 0) {
            ++pos;
        }
        if (pos >= raw_text.size() || raw_text[pos] != '"') {
            search_pos = key_pos + quoted_key.size();
            continue;
        }
        size_t end = pos + 1;
        std::string fragment = decode_json_string_fragment(raw_text, pos + 1, &end);
        if (!fragment.empty()) {
            if (!text.empty()) {
                text.push_back(' ');
            }
            text += fragment;
        }
        search_pos = end;
    }
}

std::string streaming_transcript_from_vibevoice_raw(const std::string & raw_text) {
    std::string text;
    append_streaming_json_content_for_key(raw_text, "Content", text);
    append_streaming_json_content_for_key(raw_text, "text", text);
    return text;
}

float bf16_compare_value(float value) {
    return ggml_bf16_to_fp32(ggml_fp32_to_bf16(value));
}

int32_t argmax_token(const std::vector<float> & logits, bool compare_bf16) {
    if (logits.empty()) {
        throw std::runtime_error("VibeVoice-ASR decoder returned empty logits");
    }
    int32_t best = 0;
    float best_value = compare_bf16 ? bf16_compare_value(logits[0]) : logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        const float value = compare_bf16 ? bf16_compare_value(logits[i]) : logits[i];
        if (value > best_value) {
            best = static_cast<int32_t>(i);
            best_value = value;
        }
    }
    return best;
}

void apply_repetition_penalty(
    std::vector<float> & logits,
    const std::vector<int32_t> & prompt_ids,
    const std::vector<int32_t> & generated,
    float penalty,
    std::vector<uint8_t> & seen) {
    if (penalty == 1.0F) {
        return;
    }
    if (!(penalty > 0.0F) || !std::isfinite(penalty)) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR repetition_penalty must be finite and positive");
    }
    seen.assign(logits.size(), 0);
    auto visit = [&](int32_t token) {
        if (token < 0 || static_cast<size_t>(token) >= logits.size()) {
            return;
        }
        const size_t index = static_cast<size_t>(token);
        if (seen[index] != 0) {
            return;
        }
        seen[index] = 1;
        float & value = logits[index];
        value = value < 0.0F ? value * penalty : value / penalty;
    };
    for (const int32_t token : prompt_ids) {
        visit(token);
    }
    for (const int32_t token : generated) {
        visit(token);
    }
}

struct TokenLogProb {
    int32_t token = 0;
    double log_prob = -std::numeric_limits<double>::infinity();
};

std::vector<TokenLogProb> top_log_probs(
    const std::vector<float> & logits,
    int64_t count,
    bool compare_bf16) {
    if (logits.empty()) {
        throw std::runtime_error("VibeVoice-ASR decoder returned empty logits");
    }
    if (count <= 0) {
        throw std::runtime_error("VibeVoice-ASR top log-prob count must be positive");
    }
    const size_t keep = std::min<size_t>(logits.size(), static_cast<size_t>(count));
    double max_value = -std::numeric_limits<double>::infinity();
    for (float logit : logits) {
        const double value = compare_bf16 ? static_cast<double>(bf16_compare_value(logit)) : static_cast<double>(logit);
        if (value > max_value) {
            max_value = value;
        }
    }
    if (!std::isfinite(max_value)) {
        throw std::runtime_error("VibeVoice-ASR logits do not contain a finite value");
    }
    double sum = 0.0;
    std::vector<TokenLogProb> scores;
    scores.reserve(keep);
    auto better = [](const TokenLogProb & lhs, const TokenLogProb & rhs) {
        if (lhs.log_prob == rhs.log_prob) {
            return lhs.token < rhs.token;
        }
        return lhs.log_prob > rhs.log_prob;
    };
    for (size_t i = 0; i < logits.size(); ++i) {
        const float logit = logits[i];
        const double value = compare_bf16 ? static_cast<double>(bf16_compare_value(logit)) : static_cast<double>(logit);
        sum += std::exp(value - max_value);
        TokenLogProb candidate{static_cast<int32_t>(i), value};
        if (scores.size() < keep) {
            scores.push_back(candidate);
            if (scores.size() == keep) {
                std::sort(scores.begin(), scores.end(), better);
            }
        } else if (better(candidate, scores.back())) {
            scores.back() = candidate;
            for (size_t pos = scores.size() - 1; pos > 0 && better(scores[pos], scores[pos - 1]); --pos) {
                std::swap(scores[pos], scores[pos - 1]);
            }
        }
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        throw std::runtime_error("VibeVoice-ASR log-softmax normalization failed");
    }
    const double log_sum = max_value + std::log(sum);
    for (auto & score : scores) {
        score.log_prob -= log_sum;
    }
    std::sort(scores.begin(), scores.end(), better);
    return scores;
}

int32_t sample_token(
    const std::vector<float> & logits,
    float temperature,
    float top_p,
    int64_t top_k,
    uint64_t seed,
    uint64_t call_index,
    const sampling::TorchCudaSamplingPolicy & sampling_policy,
    std::mt19937 & rng,
    bool compare_bf16) {
    if (!(temperature > 0.0F) || !std::isfinite(temperature)) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR sampling temperature must be finite and positive");
    }
    if (!(top_p > 0.0F && top_p <= 1.0F) || !std::isfinite(top_p)) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR top_p must be finite and in (0, 1]");
    }
    if (top_k < 0) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR top_k must be non-negative");
    }
    std::vector<float> scores(logits.size(), -std::numeric_limits<float>::infinity());
    for (size_t i = 0; i < logits.size(); ++i) {
        const float value = compare_bf16 ? bf16_compare_value(logits[i]) : logits[i];
        if (std::isfinite(value)) {
            scores[i] = value / temperature;
        }
    }
    float max_score = -std::numeric_limits<float>::infinity();
    for (const float score : scores) {
        if (std::isfinite(score)) {
            max_score = std::max(max_score, score);
        }
    }
    if (!std::isfinite(max_score)) {
        throw std::runtime_error("VibeVoice-ASR sampling found no finite logits");
    }
    if (top_k > 0 && static_cast<size_t>(top_k) < scores.size()) {
        std::vector<size_t> indices(scores.size());
        std::iota(indices.begin(), indices.end(), 0);
        auto better_index = [&](size_t lhs, size_t rhs) {
            if (scores[lhs] == scores[rhs]) {
                return lhs < rhs;
            }
            return scores[lhs] > scores[rhs];
        };
        const size_t keep = static_cast<size_t>(top_k);
        std::nth_element(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(keep), indices.end(), better_index);
        std::vector<uint8_t> keep_mask(scores.size(), 0);
        for (size_t i = 0; i < keep; ++i) {
            keep_mask[indices[i]] = 1;
        }
        for (size_t i = 0; i < scores.size(); ++i) {
            if (keep_mask[i] == 0) {
                scores[i] = -std::numeric_limits<float>::infinity();
            }
        }
        max_score = -std::numeric_limits<float>::infinity();
        for (const float score : scores) {
            if (std::isfinite(score)) {
                max_score = std::max(max_score, score);
            }
        }
        if (!std::isfinite(max_score)) {
            throw std::runtime_error("VibeVoice-ASR top-k sampling kept no finite logits");
        }
    }
    double total = 0.0;
    for (const float score : scores) {
        if (std::isfinite(score)) {
            total += std::exp(static_cast<double>(score - max_score));
        }
    }
    if (!(total > 0.0) || !std::isfinite(total)) {
        throw std::runtime_error("VibeVoice-ASR sampling probability mass is invalid");
    }
    if (top_p < 1.0F) {
        struct SortedScore {
            size_t index = 0;
            float score = -std::numeric_limits<float>::infinity();
            double weight = 0.0;
        };
        std::vector<SortedScore> sorted;
        sorted.reserve(scores.size());
        for (size_t i = 0; i < scores.size(); ++i) {
            if (!std::isfinite(scores[i])) {
                continue;
            }
            sorted.push_back({i, scores[i], std::exp(static_cast<double>(scores[i] - max_score))});
        }
        std::sort(sorted.begin(), sorted.end(), [](const SortedScore & lhs, const SortedScore & rhs) {
            if (lhs.score == rhs.score) {
                return lhs.index < rhs.index;
            }
            return lhs.score < rhs.score;
        });
        double cumulative = 0.0;
        const double remove_mass = 1.0 - static_cast<double>(top_p);
        const size_t keep_from = sorted.empty() ? 0 : sorted.size() - 1;
        for (size_t i = 0; i < sorted.size(); ++i) {
            cumulative += sorted[i].weight / total;
            if (i < keep_from && cumulative <= remove_mass) {
                scores[sorted[i].index] = -std::numeric_limits<float>::infinity();
            }
        }
        max_score = -std::numeric_limits<float>::infinity();
        for (const float score : scores) {
            if (std::isfinite(score)) {
                max_score = std::max(max_score, score);
            }
        }
        if (!std::isfinite(max_score)) {
            throw std::runtime_error("VibeVoice-ASR top-p sampling kept no finite logits");
        }
    }
    double kept_total = 0.0;
    for (const float score : scores) {
        if (std::isfinite(score)) {
            kept_total += std::exp(static_cast<double>(score - max_score));
        }
    }
    if (!(kept_total > 0.0) || !std::isfinite(kept_total)) {
        throw std::runtime_error("VibeVoice-ASR sampling kept probability mass is invalid");
    }
    if (sampling_policy.cuda_fast_path) {
        double best_rank = -std::numeric_limits<double>::infinity();
        int32_t best_token = -1;
        for (size_t index = 0; index < scores.size(); ++index) {
            if (!std::isfinite(scores[index])) {
                continue;
            }
            const double probability = std::exp(static_cast<double>(scores[index] - max_score)) / kept_total;
            const float exponential = sampling::torch_cuda_tensor_iterator_exponential_element(
                seed,
                static_cast<uint64_t>(scores.size()),
                static_cast<uint64_t>(index),
                call_index,
                sampling_policy.multiprocessor_count,
                sampling_policy.max_threads_per_multiprocessor);
            const double rank = probability / static_cast<double>(exponential);
            if (rank > best_rank) {
                best_rank = rank;
                best_token = static_cast<int32_t>(index);
            }
        }
        if (best_token < 0) {
            throw std::runtime_error("VibeVoice-ASR CUDA sampler failed to select a token");
        }
        return best_token;
    }
    std::vector<double> weights;
    weights.reserve(scores.size());
    std::vector<int32_t> tokens;
    tokens.reserve(scores.size());
    for (size_t index = 0; index < scores.size(); ++index) {
        if (!std::isfinite(scores[index])) {
            continue;
        }
        tokens.push_back(static_cast<int32_t>(index));
        weights.push_back(std::exp(static_cast<double>(scores[index] - max_score)));
    }
    std::discrete_distribution<size_t> distribution(weights.begin(), weights.end());
    return tokens[distribution(rng)];
}

}  // namespace

// Implementation registrations

const VibeVoiceASRImplementation VibeVoiceASRImplementation::offline{
    "vibevoice_asr", false, 32768, &VibeVoiceASRSession::run_offline_request};
const VibeVoiceASRImplementation VibeVoiceASRImplementation::streaming_model{
    "vibevoice_asr_streaming", true, 256, &VibeVoiceASRSession::run_streaming_model};

namespace {
using Entry = runtime::ModelRouteEntry<std::string, VibeVoiceASRImplementation>;
const Entry entries[] = {
    {VibeVoiceASRImplementation::offline.family, &VibeVoiceASRImplementation::offline},
    {VibeVoiceASRImplementation::streaming_model.family, &VibeVoiceASRImplementation::streaming_model},
};
const runtime::ModelRouteTable<std::string, VibeVoiceASRImplementation> table(
    "VibeVoice-ASR", entries);
}  // namespace

const VibeVoiceASRImplementation & require_vibevoice_asr_implementation(const std::string & family) {
    return table.require(family);
}

VibeVoiceASRSession::VibeVoiceASRSession(
    runtime::TaskSpec task,
    runtime::SessionOptions options,
    std::shared_ptr<const VibeVoiceASRAssets> assets)
    : RuntimeSessionBase(options),
      task_(task),
      assets_(require_assets(std::move(assets))),
      tokenizer_weight_context_bytes_(runtime::parse_size_mb_option(options.options, {"vibevoice_asr_streaming.tokenizer_weight_context_mb", "vibevoice_asr.tokenizer_weight_context_mb"}, kDefaultTokenizerWeightContextBytes)),
      connector_weight_context_bytes_(runtime::parse_size_mb_option(options.options, {"vibevoice_asr_streaming.connector_weight_context_mb", "vibevoice_asr.connector_weight_context_mb"}, kDefaultConnectorWeightContextBytes)),
      decoder_weight_context_bytes_(runtime::parse_size_mb_option(options.options, {"vibevoice_asr_streaming.decoder_weight_context_mb", "vibevoice_asr.decoder_weight_context_mb"}, kDefaultDecoderWeightContextBytes)),
      max_history_steps_(runtime::parse_i64_option(options.options, {"vibevoice_asr_streaming.max_history_steps", "vibevoice_asr.max_history_steps"}).value_or(0)),
      tokenizer_weight_storage_type_(option_weight_type(
          options,
          {"vibevoice_asr_streaming.tokenizer_weight_type", "vibevoice_asr.tokenizer_weight_type"},
          option_weight_type(options, {"vibevoice_asr_streaming.weight_type", "vibevoice_asr.weight_type"}, assets::TensorStorageType::Native))),
      connector_weight_storage_type_(option_weight_type(
          options,
          {"vibevoice_asr_streaming.connector_weight_type", "vibevoice_asr.connector_weight_type"},
          option_weight_type(options, {"vibevoice_asr_streaming.weight_type", "vibevoice_asr.weight_type"}, assets::TensorStorageType::Native))),
      decoder_weight_storage_type_(option_weight_type(
          options,
          {"vibevoice_asr_streaming.decoder_weight_type", "vibevoice_asr.decoder_weight_type"},
          option_weight_type(options, {"vibevoice_asr_streaming.weight_type", "vibevoice_asr.weight_type"}, assets::TensorStorageType::Native))),
      greedy_compare_bf16_(
          decoder_weight_storage_type_ == assets::TensorStorageType::Native && options.backend.type == core::BackendType::Cuda),
      sampling_policy_(
          options.backend.type == core::BackendType::Cuda
              ? sampling::resolve_torch_cuda_sampling_policy(
                    options.backend.type,
                    options.backend.device,
                    "vibevoice_asr",
                    "VibeVoice-ASR",
                    sampling::TorchCudaSamplingPolicyFailureMode::StrictCuda)
              : sampling::TorchCudaSamplingPolicy{}),
      tokenizer_(assets_),
      frontend_(assets_),
      speech_encoder_(
          assets_,
          options.backend.type,
          options.backend.device,
          options.backend.threads,
          tokenizer_weight_context_bytes_,
          connector_weight_context_bytes_,
          tokenizer_weight_storage_type_,
          connector_weight_storage_type_),
      text_decoder_(
          assets_,
          options.backend.type,
          options.backend.device,
          options.backend.threads,
          decoder_weight_context_bytes_,
          128ull * 1024ull * 1024ull,
          decoder_weight_storage_type_,
          max_history_steps_),
      postprocessor_(tokenizer_),
      vad_model_path_(runtime::find_option(options.options, {"vibevoice_asr_streaming.vad_model_path", "vibevoice_asr.vad_model_path"}).value_or(default_vad_model_path().string())) {
    if (task_.task != runtime::VoiceTaskKind::Asr) {
        throw std::runtime_error("VibeVoice-ASR only supports the Asr task");
    }
    if (!assets_->impl->streaming && task_.mode != runtime::RunMode::Offline) {
        throw std::runtime_error("VibeVoice-ASR streaming sessions are not supported");
    }
    if (assets_->impl->streaming && task_.mode != runtime::RunMode::Offline && task_.mode != runtime::RunMode::Streaming) {
        throw std::runtime_error("VibeVoice-ASR streaming model supports offline and streaming ASR only");
    }
    validate_weight_storage(tokenizer_weight_storage_type_, "vibevoice_asr.tokenizer_weight_type");
    validate_weight_storage(connector_weight_storage_type_, "vibevoice_asr.connector_weight_type");
    validate_weight_storage(decoder_weight_storage_type_, "vibevoice_asr.decoder_weight_type");
    if (max_history_steps_ > assets_->config.decoder.max_position_embeddings) {
        throw std::runtime_error(
            "vibevoice_asr_streaming.max_history_steps exceeds the model position capacity");
    }
    for (const auto & [key, value] : options.options) {
        (void)value;
        if (!is_allowed_session_option(key) &&
            (key.rfind("vibevoice_asr.", 0) == 0 || key.rfind("vibevoice_asr_streaming.", 0) == 0)) {
            throw engine::runtime::InvalidRequestError("unknown VibeVoice-ASR session option: " + key);
        }
    }
    assets_->model_weights->release_storage();
}

VibeVoiceASRSession::~VibeVoiceASRSession() = default;

std::string VibeVoiceASRSession::family() const {
    return assets_->family();
}

runtime::VoiceTaskKind VibeVoiceASRSession::task_kind() const {
    return task_.task;
}

runtime::RunMode VibeVoiceASRSession::run_mode() const {
    return task_.mode;
}

void VibeVoiceASRSession::prepare(const runtime::SessionPreparationRequest & request) {
    if (!request.audio.has_value()) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR prepare() requires an audio contract");
    }
    mark_prepared();
    debug::trace_log_scalar("vibevoice_asr.prepare.max_input_samples", request.audio->max_input_samples);
}

runtime::TaskResult VibeVoiceASRSession::run(const runtime::TaskRequest & request) {
    require_prepared("VibeVoice-ASR run()");
    if (task_.mode != runtime::RunMode::Offline) {
        throw std::runtime_error("VibeVoice-ASR offline run called on non-offline session");
    }
    return (this->*assets_->impl->run)(request);
}

runtime::TaskResult VibeVoiceASRSession::run_offline_request(const runtime::TaskRequest & request) {
    const auto chunks = audio_chunk_plan(request);
    if (chunks.empty()) {
        if (request.audio_input.has_value() &&
            engine::audio::parse_audio_chunk_mode(request.options) == engine::audio::AudioChunkMode::Vad) {
            runtime::TaskResult empty;
            empty.text_output = runtime::Transcript{"", request.text_input.has_value() ? request.text_input->language : ""};
            return empty;
        }
        return run_single(make_request(request));
    }
    const auto & audio = *request.audio_input;
    if (chunks.size() == 1) {
        auto item_request = request;
        item_request.audio_input = engine::audio::slice_audio_buffer(audio, chunks.front().source_span);
        auto item = run_single(make_request(item_request));
        runtime::TaskResult adjusted;
        if (item.text_output.has_value()) {
            adjusted.text_output = std::move(item.text_output);
        }
        adjusted.output_artifacts = std::move(item.output_artifacts);
        engine::audio::append_chunk_speech_metadata(
            adjusted,
            item,
            chunks.front().source_span,
            chunks.front().keep_span,
            audio.sample_rate,
            audio.sample_rate);
        return adjusted;
    }
    runtime::TaskResult merged;
    std::ostringstream text;
    for (const auto & chunk : chunks) {
        auto item_request = request;
        item_request.audio_input = engine::audio::slice_audio_buffer(audio, chunk.source_span);
        auto item = run_single(make_request(item_request));
        if (item.text_output.has_value() && !item.text_output->text.empty()) {
            if (text.tellp() > 0) {
                text << ' ';
            }
            text << item.text_output->text;
            if (!merged.text_output.has_value()) {
                merged.text_output = runtime::Transcript{"", item.text_output->language};
            } else if (merged.text_output->language.empty()) {
                merged.text_output->language = item.text_output->language;
            }
        }
        engine::audio::append_chunk_speech_metadata(
            merged,
            item,
            chunk.source_span,
            chunk.keep_span,
            audio.sample_rate,
            audio.sample_rate);
    }
    if (merged.text_output.has_value()) {
        merged.text_output->text = text.str();
    }
    return merged;
}

runtime::StreamingPolicy VibeVoiceASRSession::streaming_policy() const {
    runtime::StreamingPolicy policy;
    policy.input = runtime::StreamingInputKind::AudioChunks;
    policy.output = runtime::StreamingOutputKind::FinalResult;
    policy.preferred_audio_chunk_seconds = 0.25;
    return policy;
}

void VibeVoiceASRSession::start_stream(const runtime::TaskRequest & request) {
    require_prepared("VibeVoice-ASR start_stream()");
    if (task_.mode != runtime::RunMode::Streaming) {
        throw std::runtime_error("VibeVoice-ASR start_stream called on non-streaming session");
    }
    reset();
    streaming_request_ = request;
    streaming_request_.audio_input = std::nullopt;
    streaming_result_ = runtime::TaskResult{};
    streaming_decoder_state_.reset();
    streaming_audio_buffer_ = runtime::AudioBuffer{};
    stream_started_ = true;
    streaming_chunks_processed_ = 0;
    streaming_decoder_steps_ = 0;
    streaming_history_steps_ = 0;
    streaming_buffer_start_sample_ = 0;
    streaming_rng_offset_ = 0;
}

void VibeVoiceASRSession::set_stream_event_sink(runtime::StreamEventCallback sink) {
    stream_event_sink_ = std::move(sink);
}

void VibeVoiceASRSession::reset() {
    require_prepared("VibeVoice-ASR reset()");
    if (task_.mode != runtime::RunMode::Streaming) {
        throw std::runtime_error("VibeVoice-ASR reset called on non-streaming session");
    }
    streaming_request_ = runtime::TaskRequest{};
    streaming_result_ = runtime::TaskResult{};
    streaming_decoder_state_.reset();
    streaming_audio_buffer_ = runtime::AudioBuffer{};
    stream_started_ = false;
    streaming_chunks_processed_ = 0;
    streaming_decoder_steps_ = 0;
    streaming_history_steps_ = 0;
    streaming_buffer_start_sample_ = 0;
    streaming_rng_offset_ = 0;
}

runtime::StreamEvent VibeVoiceASRSession::process_audio_chunk(const runtime::AudioChunk & chunk) {
    require_prepared("VibeVoice-ASR process_audio_chunk()");
    if (task_.mode != runtime::RunMode::Streaming) {
        throw std::runtime_error("VibeVoice-ASR process_audio_chunk called on non-streaming session");
    }
    if (!stream_started_) {
        throw std::runtime_error("VibeVoice-ASR process_audio_chunk requires start_stream");
    }
    runtime::AudioBuffer audio;
    audio.sample_rate = chunk.sample_rate;
    audio.channels = chunk.channels;
    audio.samples = chunk.samples;

    if (assets_->impl->streaming) {
        auto request = streaming_request_;
        request.audio_input = audio;
        auto asr_request = make_request(request);
        const auto normalized = frontend_.normalize(asr_request.audio);
        if (streaming_audio_buffer_.samples.empty()) {
            streaming_audio_buffer_.sample_rate = normalized.sample_rate;
            streaming_audio_buffer_.channels = normalized.channels;
            streaming_buffer_start_sample_ = chunk.start_sample;
        } else if (
            streaming_audio_buffer_.sample_rate != normalized.sample_rate ||
            streaming_audio_buffer_.channels != normalized.channels) {
            throw std::runtime_error("VibeVoice-ASR streaming audio format changed between chunks");
        }
        streaming_audio_buffer_.samples.insert(
            streaming_audio_buffer_.samples.end(),
            normalized.samples.begin(),
            normalized.samples.end());
        const int64_t base_samples = assets_->processor.chunk_frames * assets_->processor.speech_tok_compress_ratio;
        const int64_t lookahead_samples = assets_->processor.lookahead_frames * assets_->processor.speech_tok_compress_ratio;
        const int64_t target_samples = base_samples + lookahead_samples;
        if (audio_frame_count(streaming_audio_buffer_) < target_samples) {
            runtime::StreamEvent event;
            event.is_final = false;
            return event;
        }
        auto source = engine::audio::slice_audio_buffer(
            streaming_audio_buffer_,
            runtime::TimeSpan{0, target_samples});
        auto event = process_streaming_model_normalized_chunk(asr_request, source, streaming_buffer_start_sample_);
        streaming_audio_buffer_ = engine::audio::slice_audio_buffer(
            streaming_audio_buffer_,
            runtime::TimeSpan{base_samples, audio_frame_count(streaming_audio_buffer_)});
        streaming_buffer_start_sample_ += base_samples;
        return event;
    }

    auto request = streaming_request_;
    request.audio_input = std::move(audio);
    runtime::StreamEventCallback saved_sink;
    saved_sink.swap(stream_event_sink_);
    runtime::TaskResult result;
    try {
        result = run_single(make_request(request));
        saved_sink.swap(stream_event_sink_);
    } catch (...) {
        saved_sink.swap(stream_event_sink_);
        throw;
    }
    ++streaming_chunks_processed_;

    runtime::StreamEvent event;
    if (result.text_output.has_value()) {
        const std::string delta = append_streaming_transcript(streaming_result_, *result.text_output);
        if (!delta.empty()) {
            event.partial_text = runtime::Transcript{delta, streaming_result_.text_output->language};
        }
    }
    if (chunk.channels <= 0) {
        throw std::runtime_error("VibeVoice-ASR streamed audio chunk requires positive channels");
    }
    if (chunk.samples.size() % static_cast<size_t>(chunk.channels) != 0) {
        throw std::runtime_error("VibeVoice-ASR streamed audio samples must be divisible by channel count");
    }
    const runtime::TimeSpan streamed_span{
        chunk.start_sample,
        chunk.start_sample + static_cast<int64_t>(chunk.samples.size() / static_cast<size_t>(chunk.channels)),
    };
    engine::audio::append_chunk_speech_metadata(
        streaming_result_,
        result,
        streamed_span,
        streamed_span,
        chunk.sample_rate,
        assets_->processor.audio_processor.sample_rate);
    event.is_final = false;
    return event;
}

runtime::TaskResult VibeVoiceASRSession::finish_stream() {
    return finalize();
}

runtime::TaskResult VibeVoiceASRSession::finalize() {
    require_prepared("VibeVoice-ASR finalize()");
    if (task_.mode != runtime::RunMode::Streaming) {
        throw std::runtime_error("VibeVoice-ASR finalize called on non-streaming session");
    }
    if (!stream_started_) {
        throw std::runtime_error("VibeVoice-ASR finalize requires start_stream");
    }
    if (assets_->impl->streaming && !streaming_audio_buffer_.samples.empty()) {
        auto request = streaming_request_;
        request.audio_input = streaming_audio_buffer_;
        auto asr_request = make_request(request);
        asr_request.audio = streaming_audio_buffer_;
        const int64_t target_samples =
            (assets_->processor.chunk_frames + assets_->processor.lookahead_frames) *
            assets_->processor.speech_tok_compress_ratio;
        auto tail = pad_audio_tail(streaming_audio_buffer_, target_samples);
        auto event = process_streaming_model_normalized_chunk(asr_request, tail, streaming_buffer_start_sample_);
        if (stream_event_sink_ != nullptr && event.partial_text.has_value()) {
            stream_event_sink_(event);
        }
        streaming_audio_buffer_ = runtime::AudioBuffer{};
    }
    if (streaming_chunks_processed_ == 0) {
        throw std::runtime_error("VibeVoice-ASR finalize requires streamed audio");
    }
    if (!streaming_result_.text_output.has_value()) {
        streaming_result_.text_output = runtime::Transcript{};
    }
    streaming_decoder_state_.reset();
    streaming_audio_buffer_ = runtime::AudioBuffer{};
    return streaming_result_;
}

VibeVoiceASRRequest VibeVoiceASRSession::make_request(const runtime::TaskRequest & request) const {
    if (!request.audio_input.has_value()) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR run() requires audio_input");
    }
    VibeVoiceASRRequest out;
    out.audio = *request.audio_input;
    out.generation.max_new_tokens = assets_->impl->default_max_tokens;
    if (request.text_input.has_value()) {
        out.context = request.text_input->text;
        out.language = request.text_input->language;
    }
    if (const auto context = runtime::find_option(request.options, {"context", "context_info"})) {
        out.context = *context;
    }
    if (const auto language = runtime::find_option(request.options, {"language"})) {
        out.language = *language;
    }
    if (const auto value = runtime::parse_i64_option(request.options, {"max_tokens"})) {
        out.generation.max_new_tokens = *value;
    }
    if (const auto value = runtime::parse_u64_option(request.options, {"seed"})) {
        out.generation.seed = *value;
    }
    if (const auto value = runtime::parse_float_option(request.options, {"temperature"})) {
        out.generation.temperature = *value;
    }
    if (const auto value = runtime::parse_float_option(request.options, {"top_p"})) {
        out.generation.top_p = *value;
    }
    if (const auto value = runtime::parse_i64_option(request.options, {"top_k"})) {
        out.generation.top_k = *value;
    }
    if (const auto value = runtime::parse_float_option(request.options, {"repetition_penalty"})) {
        out.generation.repetition_penalty = *value;
    }
    if (const auto value = runtime::parse_int_option(request.options, {"num_beams"})) {
        out.generation.num_beams = *value;
    }
    if (out.generation.max_new_tokens <= 0) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR max_tokens must be positive");
    }
    if (out.generation.num_beams <= 0) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR num_beams must be positive");
    }
    if (!(out.generation.top_p > 0.0F && out.generation.top_p <= 1.0F) || !std::isfinite(out.generation.top_p)) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR top_p must be finite and in (0, 1]");
    }
    if (out.generation.top_k < 0) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR top_k must be non-negative");
    }
    if (!(out.generation.repetition_penalty > 0.0F) || !std::isfinite(out.generation.repetition_penalty)) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR repetition_penalty must be finite and positive");
    }
    if (out.generation.temperature < 0.0F || !std::isfinite(out.generation.temperature)) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR temperature must be finite and non-negative");
    }
    return out;
}

std::vector<VibeVoiceASRSession::AudioChunkPlan> VibeVoiceASRSession::audio_chunk_plan(
    const runtime::TaskRequest & request) {
    if (!request.audio_input.has_value()) {
        return {};
    }
    const auto mode = engine::audio::parse_audio_chunk_mode(request.options);
    if (mode == engine::audio::AudioChunkMode::None) {
        return {};
    }
    if (mode == engine::audio::AudioChunkMode::QuietEnergy) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR does not support audio_chunk_mode=quiet_energy");
    }

    const auto & audio = *request.audio_input;
    const int64_t frames = audio_frame_count(audio);
    if (mode == engine::audio::AudioChunkMode::Vad) {
        const auto seconds = engine::audio::parse_audio_chunk_seconds_override(request.options)
            .value_or(static_cast<float>(kDefaultAudioChunkSeconds));
        if (!(seconds > 0.0F)) {
            throw engine::runtime::InvalidRequestError("VibeVoice-ASR audio_chunk_duration_sec must be positive");
        }
        const auto options = engine::audio::VadAudioChunkOptions{
            static_cast<int64_t>(std::llround(static_cast<double>(seconds) * static_cast<double>(audio.sample_rate))),
            static_cast<int64_t>(std::llround(0.5 * static_cast<double>(audio.sample_rate))),
            static_cast<int64_t>(std::llround(0.25 * static_cast<double>(audio.sample_rate))),
        };
        if (options.max_chunk_samples <= 0) {
            throw std::runtime_error("VibeVoice-ASR audio_chunk_duration_sec produced an empty chunk");
        }
        const auto spans = engine::audio::plan_vad_audio_chunks(audio, vad_session(), options);
        std::vector<AudioChunkPlan> plan;
        plan.reserve(spans.size());
        for (const auto & span : spans) {
            plan.push_back(AudioChunkPlan{span, span});
        }
        return plan;
    }

    const auto seconds = engine::audio::parse_audio_chunk_seconds_override(request.options)
        .value_or(static_cast<float>(kDefaultAudioChunkSeconds));
    if (!(seconds > 0.0F)) {
        throw engine::runtime::InvalidRequestError("VibeVoice-ASR audio_chunk_duration_sec must be positive");
    }
    const int64_t samples = static_cast<int64_t>(
        std::llround(static_cast<double>(seconds) * static_cast<double>(audio.sample_rate)));
    if (samples <= 0) {
        throw std::runtime_error("VibeVoice-ASR audio_chunk_duration_sec produced an empty chunk");
    }
    const auto chunks = engine::audio::plan_audio_chunks(
        frames,
        engine::audio::AudioChunkSpec{
            samples,
            samples,
            engine::audio::AudioChunkPadMode::Zero,
            engine::audio::AudioChunkTailAlignment::Start,
            0,
        });
    std::vector<AudioChunkPlan> plan;
    plan.reserve(chunks.size());
    for (const auto & chunk : chunks) {
        const runtime::TimeSpan span{
            chunk.output_start_sample,
            chunk.output_start_sample + chunk.valid_samples,
        };
        plan.push_back(AudioChunkPlan{span, span});
    }
    return plan;
}

runtime::IOfflineVoiceTaskSession & VibeVoiceASRSession::vad_session() {
    if (vad_session_ == nullptr) {
        runtime::ModelLoadRequest load_request;
        load_request.model_path = vad_model_path_;
        vad_model_ = runtime::load_vad_model(load_request);
        auto session = vad_model_->create_task_session(
            runtime::TaskSpec{runtime::VoiceTaskKind::Vad, runtime::RunMode::Offline},
            runtime::SessionOptions{options().backend, {}});
        auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(session.get());
        if (offline == nullptr) {
            throw std::runtime_error("VibeVoice-ASR VAD helper did not create an offline session");
        }
        vad_session_.reset(offline);
        session.release();
    }
    return *vad_session_;
}

std::vector<VibeVoiceASRSession::AudioChunkPlan> VibeVoiceASRSession::streaming_audio_chunk_plan(
    const runtime::AudioBuffer & audio) const {
    const int64_t frames = audio_frame_count(audio);
    if (assets_->processor.chunk_frames <= 0 || assets_->processor.lookahead_frames < 0) {
        throw std::runtime_error("VibeVoice-ASR streaming checkpoint requires chunk_frames and lookahead_frames");
    }
    const int64_t base_samples = assets_->processor.chunk_frames * assets_->processor.speech_tok_compress_ratio;
    const int64_t lookahead_samples = assets_->processor.lookahead_frames * assets_->processor.speech_tok_compress_ratio;
    if (base_samples <= 0) {
        throw std::runtime_error("VibeVoice-ASR streaming chunk size is invalid");
    }
    std::vector<AudioChunkPlan> plan;
    for (int64_t start = 0; start < frames; start += base_samples) {
        const int64_t keep_end = std::min(frames, start + base_samples);
        const int64_t source_end = std::min(frames, start + base_samples + lookahead_samples);
        plan.push_back(AudioChunkPlan{{start, source_end}, {start, keep_end}});
    }
    return plan;
}

VibeVoiceASRSpeechFeatures VibeVoiceASRSession::encode_streaming_chunk(
    const runtime::AudioBuffer & audio,
    const VibeVoiceASRRequest & request) {
    const uint64_t rng_offset = streaming_rng_offset_;
    auto speech = speech_encoder_.encode(audio, request.generation.seed, rng_offset);
    streaming_rng_offset_ += speech.next_rng_index;
    return speech;
}

VibeVoiceDecoderResult VibeVoiceASRSession::append_stream_embedding(
    const std::vector<float> & embedding,
    VibeVoiceQwen2CachedState & state,
    int64_t & steps) {
    const int64_t cache_capacity = streaming_decoder_cache_capacity(
        assets_->config.decoder.max_position_embeddings,
        steps + 1);
    const auto result = text_decoder_.cached_step(embedding, state, cache_capacity);
    ++steps;
    return result;
}

VibeVoiceDecoderResult VibeVoiceASRSession::append_stream_suffix(
    const std::vector<float> & embeddings,
    int64_t steps_to_append,
    VibeVoiceQwen2CachedState & state,
    int64_t & steps) {
    if (steps_to_append <= 0) {
        throw std::runtime_error("VibeVoice-ASR streaming suffix requires positive steps");
    }
    const int64_t cache_capacity = streaming_decoder_cache_capacity(
        assets_->config.decoder.max_position_embeddings,
        steps + steps_to_append);
    const auto result = text_decoder_.cached_suffix(embeddings, steps_to_append, state, cache_capacity);
    steps += steps_to_append;
    return result;
}

void VibeVoiceASRSession::ensure_streaming_decoder_state(const VibeVoiceASRRequest & request) {
    if (streaming_decoder_state_ != nullptr) {
        return;
    }
    if (tokenizer_.text_chunk_end_id() < 0) {
        throw std::runtime_error("VibeVoice-ASR streaming checkpoint requires <|text_chunk_end|>");
    }
    const auto prompt_ids = tokenizer_.build_streaming_prompt(request.context);
    const auto prompt_embeddings = text_decoder_.embed_tokens(prompt_ids);
    streaming_history_steps_ = prompt_embeddings.steps;
    text_decoder_.set_pinned_prefix_steps(prompt_embeddings.steps);
    auto prefill = text_decoder_.prefill_embeddings(prompt_embeddings.values, streaming_history_steps_);
    streaming_decoder_state_ = std::make_unique<VibeVoiceQwen2CachedState>();
    text_decoder_.reset_cached_state(*streaming_decoder_state_, std::move(prefill.state));
    text_decoder_.prepare_cached_state(
        *streaming_decoder_state_,
        streaming_decoder_cache_capacity(assets_->config.decoder.max_position_embeddings, streaming_history_steps_ + 1));
    streaming_decoder_steps_ = streaming_history_steps_;
}

std::string VibeVoiceASRSession::generate_streaming_text_chunk(
    const VibeVoiceASRRequest & request,
    VibeVoiceDecoderResult next_logits,
    VibeVoiceQwen2CachedState & state,
    int64_t & steps) {
    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(std::min<int64_t>(request.generation.max_new_tokens, 256)));
    std::vector<uint8_t> seen;
    std::mt19937 rng(static_cast<uint32_t>(request.generation.seed));
    auto logits = std::move(next_logits.logits.values);
    for (int64_t step = 0; step < request.generation.max_new_tokens; ++step) {
        apply_repetition_penalty(
            logits,
            {},
            generated,
            request.generation.repetition_penalty,
            seen);
        const int32_t next = request.generation.temperature > 0.0F
            ? sample_token(
                  logits,
                  request.generation.temperature,
                  request.generation.top_p,
                  request.generation.top_k,
                  request.generation.seed,
                  static_cast<uint64_t>(step),
                  sampling_policy_,
                  rng,
                  greedy_compare_bf16_)
            : argmax_token(logits, false);
        if (next == tokenizer_.text_chunk_end_id() || next == tokenizer_.eos_id()) {
            break;
        }
        generated.push_back(next);
        const auto embedding = text_decoder_.embed_tokens({next});
        logits = append_stream_embedding(embedding.values, state, steps).logits.values;
        ++streaming_history_steps_;
    }
    const auto tce_embedding = text_decoder_.embed_tokens({tokenizer_.text_chunk_end_id()});
    append_stream_embedding(tce_embedding.values, state, steps);
    ++streaming_history_steps_;
    static const std::vector<std::string> special_tokens = {
        "<|text_chunk_end|>",
        "<|object_ref_start|>",
        "<|object_ref_end|>",
        "<|box_start|>",
        "<|speech_start|>",
        "<|speech_end|>",
        "<|speech_pad|>",
    };
    std::string text = tokenizer_.decode(generated, true);
    for (const auto & token : special_tokens) {
        size_t pos = 0;
        while ((pos = text.find(token, pos)) != std::string::npos) {
            text.erase(pos, token.size());
        }
    }
    return text;
}

runtime::StreamEvent VibeVoiceASRSession::process_streaming_model_normalized_chunk(
    const VibeVoiceASRRequest & asr_request,
    const runtime::AudioBuffer & normalized,
    int64_t start_sample) {
    ensure_streaming_decoder_state(asr_request);
    const auto speech = encode_streaming_chunk(normalized, asr_request);
    const auto & config = assets_->config.decoder;
    const auto start_embedding = text_decoder_.embed_tokens({tokenizer_.speech_start_id()});
    const auto end_embedding = text_decoder_.embed_tokens({tokenizer_.speech_end_id()});
    const int64_t suffix_steps = speech.frames + 2;
    std::vector<float> suffix(static_cast<size_t>(suffix_steps * config.hidden_size));
    auto suffix_it = suffix.begin();
    suffix_it = std::copy(start_embedding.values.begin(), start_embedding.values.end(), suffix_it);
    for (int64_t frame = 0; frame < speech.frames; ++frame) {
        const auto begin = speech.values.begin() + frame * config.hidden_size;
        suffix_it = std::copy(begin, begin + config.hidden_size, suffix_it);
    }
    std::copy(end_embedding.values.begin(), end_embedding.values.end(), suffix_it);
    auto next = append_stream_suffix(
        suffix,
        suffix_steps,
        *streaming_decoder_state_,
        streaming_decoder_steps_);
    streaming_history_steps_ += suffix_steps;
    const std::string text = generate_streaming_text_chunk(
        asr_request,
        std::move(next),
        *streaming_decoder_state_,
        streaming_decoder_steps_);
    ++streaming_chunks_processed_;

    runtime::StreamEvent event;
    const std::string delta = append_streaming_transcript(
        streaming_result_,
        runtime::Transcript{text, asr_request.language});
    if (!delta.empty()) {
        event.partial_text = runtime::Transcript{delta, asr_request.language};
    }
    const int64_t frames = audio_frame_count(normalized);
    const runtime::TimeSpan streamed_span{start_sample, start_sample + frames};
    runtime::TaskResult item;
    item.text_output = runtime::Transcript{text, asr_request.language};
    engine::audio::append_chunk_speech_metadata(
        streaming_result_,
        item,
        streamed_span,
        streamed_span,
        normalized.sample_rate,
        assets_->processor.audio_processor.sample_rate);
    event.is_final = false;
    return event;
}

runtime::TaskResult VibeVoiceASRSession::run_streaming_model(const runtime::TaskRequest & task_request) {
    const auto request = make_request(task_request);
    const auto wall_start = Clock::now();
    const auto frontend_start = Clock::now();
    const auto audio = frontend_.normalize(request.audio);
    const auto chunks = streaming_audio_chunk_plan(audio);
    const int64_t target_samples =
        (assets_->processor.chunk_frames + assets_->processor.lookahead_frames) *
        assets_->processor.speech_tok_compress_ratio;
    streaming_decoder_state_.reset();
    streaming_audio_buffer_ = runtime::AudioBuffer{};
    streaming_result_ = runtime::TaskResult{};
    streaming_decoder_steps_ = 0;
    streaming_history_steps_ = 0;
    streaming_buffer_start_sample_ = 0;
    streaming_rng_offset_ = 0;
    const auto frontend_end = Clock::now();

    const auto decoder_start = Clock::now();
    for (const auto & chunk : chunks) {
        auto chunk_audio = engine::audio::slice_audio_buffer(audio, chunk.source_span);
        chunk_audio = pad_audio_tail(std::move(chunk_audio), target_samples);
        auto item_request = request;
        item_request.audio = chunk_audio;
        process_streaming_model_normalized_chunk(item_request, chunk_audio, chunk.keep_span.start_sample);
    }
    const auto decoder_end = Clock::now();
    auto result = streaming_result_;
    if (result.text_output.has_value()) {
        for (const auto & segment : postprocessor_.decode_speaker_attributed_text(result.text_output->text)) {
            runtime::SpeakerTurn turn;
            turn.speaker_id = segment.speaker_id;
            turn.text = segment.text;
            result.speaker_turns.push_back(std::move(turn));
        }
    }
    streaming_decoder_state_.reset();
    streaming_audio_buffer_ = runtime::AudioBuffer{};
    debug::timing_log_scalar("vibevoice_asr_streaming.frontend_ms", engine::debug::elapsed_ms(frontend_start, frontend_end));
    debug::timing_log_scalar("vibevoice_asr_streaming.decode_ms", engine::debug::elapsed_ms(decoder_start, decoder_end));
    debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start, Clock::now()));
    debug::trace_log_scalar("vibevoice_asr_streaming.chunks", chunks.size());
    return result;
}

runtime::TaskResult VibeVoiceASRSession::run_single(const VibeVoiceASRRequest & request) {
    const auto wall_start = Clock::now();
    const auto frontend_start = Clock::now();
    const auto audio = frontend_.normalize(request.audio);
    const auto frontend_end = Clock::now();

    const auto speech_start = Clock::now();
    const auto speech = speech_encoder_.encode(audio, request.generation.seed);
    const auto speech_end = Clock::now();

    const auto prompt_start = Clock::now();
    auto prompt_request = request;
    prompt_request.audio = audio;
    const auto prompt = tokenizer_.build_prompt(prompt_request, speech.frames);
    const auto prompt_end = Clock::now();

    const auto decoder_start = Clock::now();
    // Single-shot prompts embed the whole input; nothing is pinned here.
    text_decoder_.set_pinned_prefix_steps(0);
    auto prefill = text_decoder_.prefill_prompt(prompt.input_ids, speech.values, prompt.speech_positions);
    const uint64_t rng_call_offset = (speech.next_rng_index + 3ull) / 4ull;
    runtime::PartialTextPublisher partials;
    std::function<void(const std::vector<int32_t> &)> token_callback;
    if (task_.mode == runtime::RunMode::Streaming && stream_event_sink_ != nullptr) {
        token_callback = [&](const std::vector<int32_t> & partial_tokens) {
            const std::string raw_text = tokenizer_.decode(partial_tokens, true);
            const std::string partial_text = streaming_transcript_from_vibevoice_raw(raw_text);
            emit_transcript_delta(
                stream_event_sink_,
                runtime::Transcript{partial_text, request.language},
                partials);
        };
    }
    auto generated = generate_tokens(request, prompt, std::move(prefill), rng_call_offset, token_callback);
    const auto decoder_end = Clock::now();

    const auto post_start = Clock::now();
    const auto decoded = postprocessor_.decode(VibeVoiceASRGeneratedTokens{std::move(generated), {}});
    if (task_.mode == runtime::RunMode::Streaming && stream_event_sink_ != nullptr) {
        emit_transcript_delta(
            stream_event_sink_,
            runtime::Transcript{decoded.text, request.language},
            partials);
    }
    const auto post_end = Clock::now();

    runtime::TaskResult result;
    result.text_output = runtime::Transcript{decoded.text, request.language};
    for (const auto & segment : decoded.segments) {
        runtime::SpeechSegment speech_segment;
        speech_segment.span.start_sample = static_cast<int64_t>(segment.start_time * request.audio.sample_rate);
        speech_segment.span.end_sample = static_cast<int64_t>(segment.end_time * request.audio.sample_rate);
        speech_segment.text = segment.text;
        result.speech_segments.push_back(speech_segment);
        runtime::SpeakerTurn turn;
        turn.span = speech_segment.span;
        turn.speaker_id = segment.speaker_id;
        turn.text = segment.text;
        result.speaker_turns.push_back(std::move(turn));
    }

    debug::timing_log_scalar("vibevoice_asr.frontend_ms", engine::debug::elapsed_ms(frontend_start, frontend_end));
    debug::timing_log_scalar("vibevoice_asr.speech_encoder_ms", engine::debug::elapsed_ms(speech_start, speech_end));
    debug::timing_log_scalar("vibevoice_asr.prompt_ms", engine::debug::elapsed_ms(prompt_start, prompt_end));
    debug::timing_log_scalar("vibevoice_asr.text_decoder_ms", engine::debug::elapsed_ms(decoder_start, decoder_end));
    debug::timing_log_scalar("vibevoice_asr.postprocess_ms", engine::debug::elapsed_ms(post_start, post_end));
    debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start, Clock::now()));
    debug::trace_log_scalar("vibevoice_asr.prompt_tokens", prompt.input_ids.size());
    debug::trace_log_scalar("vibevoice_asr.speech_tokens", speech.frames);
    return result;
}

std::vector<int32_t> VibeVoiceASRSession::generate_tokens(
    const VibeVoiceASRRequest & request,
    const VibeVoiceASRPrompt & prompt,
    VibeVoiceDecoderPrefillOutput prefill,
    uint64_t rng_call_offset,
    const std::function<void(const std::vector<int32_t> &)> & token_callback) {
    if (request.generation.num_beams > 1) {
        return generate_beam(request, prompt, std::move(prefill), token_callback);
    }
    return generate_greedy_or_sample(request, prompt, std::move(prefill), rng_call_offset, token_callback);
}

std::vector<int32_t> VibeVoiceASRSession::generate_greedy_or_sample(
    const VibeVoiceASRRequest & request,
    const VibeVoiceASRPrompt & prompt,
    VibeVoiceDecoderPrefillOutput prefill,
    uint64_t rng_call_offset,
    const std::function<void(const std::vector<int32_t> &)> & token_callback) {
    VibeVoiceQwen2CachedState state;
    text_decoder_.reset_cached_state(state, std::move(prefill.state));
    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(std::min<int64_t>(request.generation.max_new_tokens, 4096)));
    std::vector<uint8_t> seen;
    std::mt19937 rng(static_cast<uint32_t>(request.generation.seed));
    auto logits = std::move(prefill.result.logits.values);
    const int64_t prompt_tokens = static_cast<int64_t>(prompt.input_ids.size());
    for (int64_t step = 0; step < request.generation.max_new_tokens; ++step) {
        apply_repetition_penalty(
            logits,
            prompt.input_ids,
            generated,
            request.generation.repetition_penalty,
            seen);
        const int32_t next = request.generation.temperature > 0.0F
            ? sample_token(
                  logits,
                  request.generation.temperature,
                  request.generation.top_p,
                  request.generation.top_k,
                  request.generation.seed,
                  rng_call_offset + static_cast<uint64_t>(step),
                  sampling_policy_,
                  rng,
                  greedy_compare_bf16_)
            : argmax_token(logits, false);
        generated.push_back(next);
        if (token_callback) {
            token_callback(generated);
        }
        if (next == tokenizer_.eos_id()) {
            break;
        }
        const auto next_embedding = text_decoder_.embed_tokens({next});
        const int64_t cache_capacity = prompt_tokens + static_cast<int64_t>(generated.size()) + 1;
        const auto result = text_decoder_.cached_step(next_embedding.values, state, cache_capacity);
        logits = result.logits.values;
    }
    return generated;
}

std::vector<int32_t> VibeVoiceASRSession::generate_beam(
    const VibeVoiceASRRequest & request,
    const VibeVoiceASRPrompt & prompt,
    VibeVoiceDecoderPrefillOutput prefill,
    const std::function<void(const std::vector<int32_t> &)> & token_callback) {
    struct Beam {
        std::vector<int32_t> generated;
        std::unique_ptr<VibeVoiceQwen2CachedState> state;
        double score = 0.0;
        bool done = false;
    };
    struct Candidate {
        size_t parent = 0;
        int32_t token = 0;
        double score = 0.0;
        double rank_score = 0.0;
    };
    const int64_t beam_count = request.generation.num_beams;
    const int64_t prompt_tokens = static_cast<int64_t>(prompt.input_ids.size());
    std::vector<uint8_t> seen;
    auto first_logits = std::move(prefill.result.logits.values);
    std::vector<int32_t> empty_generated;
    apply_repetition_penalty(
        first_logits,
        prompt.input_ids,
        empty_generated,
        request.generation.repetition_penalty,
        seen);
    const auto first = top_log_probs(first_logits, beam_count, greedy_compare_bf16_);
    std::vector<Beam> beams;
    beams.reserve(static_cast<size_t>(beam_count));
    for (const auto & item : first) {
        Beam beam;
        beam.generated.push_back(item.token);
        beam.state = std::make_unique<VibeVoiceQwen2CachedState>();
        text_decoder_.reset_cached_state(*beam.state, prefill.state);
        beam.score = item.log_prob;
        beam.done = item.token == tokenizer_.eos_id();
        beams.push_back(std::move(beam));
    }
    auto better_candidate = [](const Candidate & lhs, const Candidate & rhs) {
        if (lhs.rank_score == rhs.rank_score) {
            return lhs.token < rhs.token;
        }
        return lhs.rank_score > rhs.rank_score;
    };
    auto best_beam = [](std::vector<Beam> & values) {
        return std::max_element(values.begin(), values.end(), [](const Beam & lhs, const Beam & rhs) {
            const double lhs_len = std::max<size_t>(lhs.generated.size(), 1);
            const double rhs_len = std::max<size_t>(rhs.generated.size(), 1);
            const double lhs_score = lhs.score / lhs_len;
            const double rhs_score = rhs.score / rhs_len;
            if (lhs_score == rhs_score) {
                return lhs.generated > rhs.generated;
            }
            return lhs_score < rhs_score;
        });
    };
    if (token_callback && !beams.empty()) {
        token_callback(best_beam(beams)->generated);
    }
    const int64_t per_beam_candidates = std::max<int64_t>(beam_count * 2, 1);
    for (int64_t step = 1; step < request.generation.max_new_tokens; ++step) {
        std::vector<size_t> active_indices;
        active_indices.reserve(beams.size());
        for (size_t i = 0; i < beams.size(); ++i) {
            if (!beams[i].done) {
                active_indices.push_back(i);
            }
        }
        if (active_indices.empty()) {
            break;
        }

        std::vector<Candidate> candidates;
        candidates.reserve(static_cast<size_t>(beam_count * per_beam_candidates + beam_count));
        for (size_t beam_index = 0; beam_index < beams.size(); ++beam_index) {
            const auto & beam = beams[beam_index];
            if (beam.done) {
                const double length = std::max<size_t>(beam.generated.size(), 1);
                candidates.push_back({beam_index, tokenizer_.eos_id(), beam.score, beam.score / length});
            }
        }
        for (size_t row = 0; row < active_indices.size(); ++row) {
            const auto parent_index = active_indices[row];
            if (beams[parent_index].state == nullptr) {
                throw std::runtime_error("VibeVoice-ASR beam state is missing");
            }
            const auto embedding = text_decoder_.embed_tokens({beams[parent_index].generated.back()});
            const int64_t cache_capacity = prompt_tokens +
                static_cast<int64_t>(beams[parent_index].generated.size()) + 1;
            auto result = text_decoder_.cached_step(embedding.values, *beams[parent_index].state, cache_capacity);
            auto logits = std::move(result.logits.values);
            apply_repetition_penalty(
                logits,
                prompt.input_ids,
                beams[parent_index].generated,
                request.generation.repetition_penalty,
                seen);
            for (const auto & item : top_log_probs(logits, per_beam_candidates, greedy_compare_bf16_)) {
                const double score = beams[parent_index].score + item.log_prob;
                const double length = static_cast<double>(beams[parent_index].generated.size() + 1);
                candidates.push_back({parent_index, item.token, score, score / length});
            }
        }
        if (candidates.empty()) {
            break;
        }
        const size_t keep = std::min<size_t>(candidates.size(), static_cast<size_t>(beam_count));
        if (keep < candidates.size()) {
            std::nth_element(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(keep), candidates.end(), better_candidate);
            candidates.resize(keep);
        }
        std::sort(candidates.begin(), candidates.end(), better_candidate);
        std::vector<size_t> parent_use_count(beams.size(), 0);
        for (auto & candidate : candidates) {
            ++parent_use_count[candidate.parent];
        }
        std::vector<std::vector<std::unique_ptr<VibeVoiceQwen2CachedState>>> cloned_parent_states(beams.size());
        for (size_t parent = 0; parent < beams.size(); ++parent) {
            if (parent_use_count[parent] > 1 && beams[parent].state != nullptr) {
                auto & clones = cloned_parent_states[parent];
                clones.reserve(parent_use_count[parent] - 1);
                for (size_t clone = 1; clone < parent_use_count[parent]; ++clone) {
                    auto state = std::make_unique<VibeVoiceQwen2CachedState>();
                    const int64_t cache_capacity = prompt_tokens +
                        static_cast<int64_t>(beams[parent].generated.size()) + 1;
                    text_decoder_.clone_cached_state(*beams[parent].state, *state, cache_capacity);
                    clones.push_back(std::move(state));
                }
            }
        }

        std::vector<uint8_t> parent_moved(beams.size(), 0);
        std::vector<size_t> parent_clone_index(beams.size(), 0);
        std::vector<Beam> next_beams;
        next_beams.reserve(keep);
        for (const auto & candidate : candidates) {
            auto & parent = beams[candidate.parent];
            Beam child;
            child.generated = parent.generated;
            if (!parent.done) {
                child.generated.push_back(candidate.token);
            }
            child.score = candidate.score;
            child.done = parent.done || candidate.token == tokenizer_.eos_id();
            if (!child.done) {
                if (parent_moved[candidate.parent] == 0) {
                    child.state = std::move(parent.state);
                    parent_moved[candidate.parent] = 1;
                } else if (
                    parent_clone_index[candidate.parent] <
                    cloned_parent_states[candidate.parent].size()) {
                    child.state = std::move(
                        cloned_parent_states[candidate.parent][parent_clone_index[candidate.parent]++]);
                } else {
                    throw std::runtime_error("VibeVoice-ASR beam parent state was already moved");
                }
            }
            next_beams.push_back(std::move(child));
        }
        beams = std::move(next_beams);
        if (token_callback && !beams.empty()) {
            token_callback(best_beam(beams)->generated);
        }
    }
    if (beams.empty()) {
        return {};
    }
    return best_beam(beams)->generated;
}

}  // namespace engine::models::vibevoice_asr
