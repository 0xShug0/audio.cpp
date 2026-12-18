#include "engine/community_models/haru/conversation.h"
#include "engine/framework/runtime/errors.h"

#include "engine/framework/text/codepoints.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace engine::community_models::haru {
namespace {

constexpr size_t reference_sample_rate = 24000;
constexpr size_t reference_samples_max = 180 * reference_sample_rate;
constexpr size_t reference_chunk_frames = 32;
constexpr size_t prefill_chunk = 512;
constexpr size_t dry_lookback = 1024;
constexpr size_t dry_match_limit = 32;

BackboneConfig require_backbone(const PackageAssets & package) {
    if (!package.backbone) throw std::invalid_argument("Haru backbone is unavailable for this package");
    return *package.backbone;
}

std::shared_ptr<tokenizers::LlamaBpeTokenizer> load_tokenizer(const PackageAssets & package) {
    tokenizers::LlamaBpeTokenizerSpec spec;
    spec.tokenizer_json_path = package.tokenizer;
    spec.tokenizer_config_path = package.tokenizer.parent_path() / "tokenizer_config.json";
    spec.pre_type = tokenizers::LlamaBpePreTokenizer::Qwen35;
    spec.honor_ignore_merges = true;
    return tokenizers::load_llama_bpe_tokenizer(spec);
}

std::vector<float> slice(const std::vector<float> & source, size_t start, size_t count) {
    return {source.begin() + start, source.begin() + start + count};
}

void prepare_reference(std::vector<float> & pcm) {
    constexpr size_t window = reference_sample_rate / 50;
    constexpr size_t margin = reference_sample_rate / 5;
    const double quiet_power = std::pow(10.0, -45.0 / 10.0);
    const auto windows = pcm.size() / window;
    size_t first = windows;
    size_t last = 0;
    for (size_t i = 0; i < windows; ++i) {
        const auto begin = pcm.begin() + i * window;
        const auto power = std::inner_product(begin, begin + window, begin, 0.0);
        if (power / window + 1e-12 > quiet_power) {
            first = std::min(first, i);
            last = i + 1;
        }
    }
    if (windows == 0) return;
    if (first == windows) {
        pcm.clear();
        return;
    }
    const size_t end = std::min(pcm.size(), last * window + margin);
    const size_t start = std::max(first * window, margin) - margin;
    const size_t kept = std::min(end - start, reference_samples_max);
    pcm.resize(end);
    pcm.erase(pcm.begin(), pcm.end() - kept);
}

}  // namespace

ConversationRuntime::ConversationRuntime(const PackageAssets & package, core::ExecutionContext & execution,
    assets::TensorStorageType backbone_storage, assets::TensorStorageType audio_storage,
    std::vector<size_t> cpu_expert_layers)
    : backbone_config_(require_backbone(package)), codec_config_(package.codec), projection_config_(package.projections),
      head_config_(package.head), backbone_(package, execution, backbone_storage, std::move(cpu_expert_layers)),
      codec_(package, execution, audio_storage),
      model_projection_(*package.weights, AudioStream::Model, package.projections, execution, audio_storage),
      user_projection_(*package.weights, AudioStream::User, package.projections, execution, audio_storage),
      head_(*package.weights, package.head, execution, audio_storage), tokenizer_(load_tokenizer(package)) {}

Conversation::Conversation(ConversationRuntime & model, ConversationOptions options)
    : model_(model), options_(std::move(options)), rng_(options_.seed) {
    if (!std::isfinite(options_.guidance_scale) || options_.guidance_scale < model_.head_config_.min_guidance ||
        options_.guidance_scale > model_.head_config_.max_guidance || !std::isfinite(options_.temperature) ||
        options_.temperature < 0 || !std::isfinite(options_.top_p) || options_.top_p <= 0 || options_.top_p > 1 ||
        options_.top_k < 0 || !std::isfinite(options_.eop_bias) || options_.max_frames <= 0 ||
        options_.max_frames > model_.backbone_config_.decoder.decode_cache_steps) {
        throw engine::runtime::InvalidRequestError("invalid Haru conversation sampling or frame options");
    }
    prepare_reference(options_.reference_mono_24k);
}

void Conversation::add_projection(float * target, AudioProjection & projection, const std::vector<float> & latent) {
    const auto values = projection.project(latent);
    for (size_t i = 0; i < values.size(); ++i) target[i] += values[i];
}

void Conversation::sample_latents(std::vector<float> & latents) {
    const float scale = normal_(rng_) * (model_.codec_config_.latent_std / 0.8F);
    for (auto & element : latents) element += scale * normal_(rng_);
}

std::vector<float> Conversation::prompt_embeddings() {
    const auto [pad, eop] = model_.backbone_config_.silence_token_ids;
    const auto width = static_cast<size_t>(model_.backbone_config_.decoder.hidden_size);
    const auto dim = static_cast<size_t>(model_.codec_config_.latent_dim);
    const auto hop = static_cast<size_t>(model_.codec_config_.frame_samples);
    std::vector<int32_t> tokens;
    if (!options_.system_prompt.empty()) {
        tokens = model_.tokenizer_->encode("<|im_start|>system\n" + options_.system_prompt + "<|im_end|>\n", true);
    }
    const auto card = tokens.size();
    const auto & reference = options_.reference_mono_24k;
    const auto ref_frames = reference.size() / hop + (reference.size() % hop != 0);
    tokens.insert(tokens.end(), ref_frames, pad);
    if (ref_frames != 0) tokens.back() = eop;
    if (options_.speak_first) tokens.insert(tokens.end(), {pad, eop});
    if (tokens.empty()) tokens.push_back(pad);
    const auto cache_steps = model_.backbone_config_.decoder.decode_cache_steps;
    if (tokens.size() > static_cast<size_t>(cache_steps - options_.max_frames + 1)) {
        throw std::invalid_argument("Haru prompt and requested frames exceed the decoder context");
    }

    auto result = model_.backbone_.token_embeddings(tokens);
    std::vector<float> ref_latents;
    CodecState reference_codec;
    for (size_t i = 0; i < reference.size();) {
        const auto count = std::min(hop * reference_chunk_frames, reference.size() - i);
        auto rows = model_.codec_.encode(slice(reference, i, count), reference_codec, i + count == reference.size());
        ref_latents.insert(ref_latents.end(), rows.begin(), rows.end());
        i += count;
    }
    if (!ref_latents.empty()) sample_latents(ref_latents);
    for (size_t i = 0; i < ref_frames; ++i) {
        add_projection(result.data() + (card + i) * width, model_.model_projection_, slice(ref_latents, i * dim, dim));
    }
    if (card + ref_frames < tokens.size()) {
        if (model_.silence_.empty()) {
            CodecState silence_codec;
            const auto means = model_.codec_.encode(std::vector<float>(16 * hop, 0.0F), silence_codec);
            model_.silence_ = slice(means, means.size() - dim, dim);
        }
        auto room = model_.silence_;
        if (reference.size() >= hop) {
            double quietest = std::numeric_limits<double>::infinity();
            size_t quietest_frame = 0;
            for (size_t i = 0; i < reference.size() / hop; ++i) {
                const auto start = reference.begin() + i * hop;
                const double energy = std::inner_product(start, start + hop, start, 0.0);
                if (energy < quietest) {
                    quietest = energy;
                    quietest_frame = i;
                }
            }
            room = slice(ref_latents, quietest_frame * dim, dim);
        }
        for (size_t i = card + ref_frames; i < tokens.size(); ++i) {
            add_projection(result.data() + i * width, model_.model_projection_, room);
            add_projection(result.data() + i * width, model_.user_projection_, model_.silence_);
        }
    }
    return result;
}

Frame Conversation::start() {
    if (decoder_) throw std::logic_error("Haru conversation has already started");
    auto embeddings = prompt_embeddings();
    const auto width = static_cast<size_t>(model_.backbone_config_.decoder.hidden_size);
    const auto prompt = embeddings.size() / width;
    decoder_ = model_.backbone_.create_session(static_cast<int64_t>(prompt) + options_.max_frames - 1);
    const auto first = std::min(prefill_chunk, prompt);
    auto prefill = decoder_->prefill_embeddings(slice(embeddings, 0, first * width), static_cast<int64_t>(first));
    auto hidden = slice(prefill.hidden, (first - 1) * width, width);
    for (size_t i = first; i < prompt; ++i) hidden = decoder_->run_embedding_step(slice(embeddings, i * width, width));
    return emit(hidden);
}

Frame Conversation::step(const std::vector<float> & mono_24k) {
    if (!decoder_ || index_ == 0 || index_ >= options_.max_frames) {
        throw std::logic_error("Haru conversation is not accepting input frames");
    }
    if (mono_24k.size() != static_cast<size_t>(model_.codec_config_.frame_samples)) {
        throw std::invalid_argument("Haru conversation needs one complete mono 24 kHz frame");
    }
    auto user_latent = model_.codec_.encode(mono_24k, live_codec_);
    sample_latents(user_latent);
    auto embedding = model_.backbone_.token_embeddings({previous_token_});
    add_projection(embedding.data(), model_.model_projection_, previous_latent_);
    add_projection(embedding.data(), model_.user_projection_, user_latent);
    return emit(decoder_->run_embedding_step(embedding));
}

void Conversation::apply_dry(std::vector<float> & logits) const {
    if (text_history_.size() < 2) return;
    const auto last = text_history_.size() - 1;
    const auto first = last - std::min(last, dry_lookback);
    std::unordered_map<int32_t, size_t> repeats;
    for (size_t i = first; i < last; ++i) {
        if (text_history_[i] != text_history_[last]) continue;
        size_t length = 1;
        while (length < dry_match_limit && length <= i && text_history_[i - length] == text_history_[last - length]) {
            ++length;
        }
        auto & best = repeats[text_history_[i + 1]];
        best = std::max(best, length);
    }
    for (const auto & [id, length] : repeats) {
        logits.at(static_cast<size_t>(id)) -= std::min(32.0F, 0.8F * std::pow(1.75F, static_cast<float>(length - 1)));
    }
}

std::string Conversation::text_delta(int32_t token) {
    const auto silence = model_.backbone_config_.silence_token_ids;
    if (token == silence[0] || token == silence[1]) {
        if (in_text_gap_) return {};
        in_text_gap_ = true;
        return " ";
    }
    in_text_gap_ = false;
    pending_text_ += model_.tokenizer_->decode({token}, false);
    return text::consume_utf8_prefix(pending_text_);
}

Frame Conversation::emit(const std::vector<float> & hidden) {
    const auto [pad, eop] = model_.backbone_config_.silence_token_ids;
    const auto eos = model_.backbone_config_.eos_token_id;
    auto logits = model_.backbone_.logits(hidden);
    apply_dry(logits);
    const auto silence = model_.backbone_.silence_logits(hidden);
    logits.at(static_cast<size_t>(pad)) = silence[0];
    logits.at(static_cast<size_t>(eop)) = silence[1] + options_.eop_bias;
    if (index_ == 0 && options_.speak_first) {
        const auto blocked = -std::numeric_limits<float>::infinity();
        logits.at(static_cast<size_t>(pad)) = logits.at(static_cast<size_t>(eop)) = blocked;
        if (eos) logits.at(static_cast<size_t>(*eos)) = blocked;
    }
    sampling::HfSamplingOptions sampling_options;
    sampling_options.do_sample = options_.temperature > 0;
    sampling_options.temperature = options_.temperature;
    sampling_options.top_k = options_.top_k;
    sampling_options.top_p = options_.top_p;
    const auto token = sampling::HfSampler{}.sample(logits, {}, sampling_options, sampler_, rng_, nullptr, "Haru text");
    std::vector<float> noise(static_cast<size_t>(model_.codec_config_.latent_dim));
    for (auto & element : noise) element = normal_(rng_);
    auto latent = model_.head_.sample(hidden, noise, options_.guidance_scale);
    const auto scale = model_.projection_config_.latent_scale;
    const auto bias = model_.projection_config_.latent_bias;
    for (auto & element : latent) element = element / scale - bias;
    auto pcm = model_.codec_.decode(latent, live_codec_);
    for (auto & element : pcm.samples) element = std::clamp(element, -1.0F, 1.0F);
    previous_token_ = token;
    previous_latent_ = std::move(latent);
    if (token != pad && token != eop && token != eos) {
        text_history_.push_back(token);
        if (text_history_.size() > dry_lookback + dry_match_limit + 1) text_history_.erase(text_history_.begin());
    }
    const auto frame = index_++;
    return {std::move(pcm), text_delta(token), token, frame, index_ >= options_.max_frames};
}

}  // namespace engine::community_models::haru
