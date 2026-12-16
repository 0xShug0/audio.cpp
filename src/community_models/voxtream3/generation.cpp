#include "engine/community_models/voxtream3/generation.h"
#include "engine/community_models/voxtream3/codec.h"
#include "engine/community_models/voxtream3/heads.h"
#include "engine/community_models/voxtream3/speaker.h"
#include "engine/community_models/voxtream3/llama3_decoder.h"

#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/loudness.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/cache_slots.h"
#include "engine/framework/sampling/hf_sampler.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>

namespace engine::community_models::voxtream3 {
namespace {
constexpr int64_t kHidden = 1024, kPhoneCache = 1024, kTemporalCache = 640, kTemporalWindow = 625;
constexpr int64_t kMutablePhones = 6 * 5;  // phone transformer layers × look-ahead per layer
constexpr float kMasked = -std::numeric_limits<float>::infinity();
struct VoiceIdentity {
    runtime::AudioBuffer audio;
    bool normalize;
};
struct VoiceEqual {
    bool operator()(const VoiceIdentity & a, const VoiceIdentity & b) const {
        return a.normalize == b.normalize && a.audio.sample_rate == b.audio.sample_rate &&
            a.audio.channels == b.audio.channels && a.audio.samples == b.audio.samples;
    }
};
struct EncodedVoice { std::vector<int32_t> codes; std::vector<float> embedding; };
}

struct GeneratorRuntime::Impl {
    HeadRuntime heads;
    Llama3DecoderRuntime phone, temporal, depth;
    CodecRuntime codec;
    SpeakerRuntime speaker;
    TextFrontend frontend;
    runtime::CacheSlots<VoiceIdentity, EncodedVoice, VoiceEqual> voices;
    GenerationOptions options;
    EncodedVoice voice;
    std::string language;
    int32_t language_id = 0, previous_language = 0;
    std::string previous_word;
    std::vector<PhoneRow> phones;
    std::vector<int32_t> languages;
    std::vector<float> phone_embeddings;
    std::vector<int64_t> phone_slots;
    std::vector<std::vector<float>> prompt_inputs;
    std::deque<std::vector<float>> recent_inputs;
    std::vector<float> speaker_projection, previous_audio_input, hidden;
    std::array<int64_t, 2> selected_phones{};
    int64_t prompt_frames = 0, last_step_phones = 0, local_end = 0, generated = 0;
    int64_t eos_frame = -1, onset_frame = -1, pointer = 0, stall_anchor = -1;
    int32_t previous_semantic = 0;
    int forced_steps = 0;
    bool active = false, final_text = false, done = false, prefilled = false, restart_pending = false;
    std::map<std::pair<int64_t, int64_t>, int> repeats;
    std::set<int64_t> restarted;
    std::array<float, 6> current_counts{1, 1, 1, 1, 1, 1}, target_counts{};
    std::deque<int32_t> rate_history;
    float semantic_guidance = 2, rate_weight = 0;
    sampling::HfSampler sampler;
    sampling::HfSamplerScratch sampler_scratch;
    std::mt19937 rng;
    const core::ExecutionContext & execution;
    std::optional<sampling::TorchCudaSamplingPolicy> sampling_policy;
    std::vector<int32_t> ranks;
    std::vector<float> sorted;

    Impl(core::ExecutionContext & e, std::shared_ptr<const assets::TensorSource> source,
        const io::json::Value & vocab, std::vector<std::string> langs, const assets::ResourceBundle & resources,
        assets::TensorStorageType storage, size_t cache_slots)
        : heads(e, *source, storage), phone(e, *source, storage, {"phone_former", 6, 8, 2, kPhoneCache, 64}),
          temporal(e, *source, storage, {"temp_former", 12, 16, 4, kTemporalCache, 32}),
          depth(e, *source, storage, {"dep_former", 2, 8, 2, 8, 2}), codec(e, source, storage),
          speaker(e, source), frontend(vocab, langs, resources), voices(cache_slots), execution(e) {}

    void reset() {
        active = false; done = false; final_text = false; prefilled = false; restart_pending = false;
        prompt_frames = last_step_phones = local_end = generated = 0;
        eos_frame = onset_frame = stall_anchor = -1; forced_steps = 0;
        previous_word.clear(); previous_language = 0;
        phones.clear(); languages.clear(); phone_embeddings.clear(); prompt_inputs.clear(); recent_inputs.clear();
        repeats.clear(); restarted.clear(); rate_history.clear(); current_counts.fill(1);
        phone_slots.assign(kPhoneCache, -1);
        phone.reset(); temporal.reset(); depth.reset(); codec.reset();
    }

    void set_rate(float rate) {
        const bool was_enabled = rate_weight > 0;
        options.speaking_rate = rate;
        semantic_guidance = options.guidance;
        rate_weight = 0;
        if (rate == 0) return;
        if (!std::isfinite(rate) || rate < 0) throw std::runtime_error("VoXtream3 speaking_rate must be finite and non-negative");
        if (rate < 2 || rate > 6) {
            debug::log_message(debug::LogLevel::Warning, "VoXtream3 speaking_rate is outside its calibrated 2–6 syllables/s range; clamping");
            rate = std::clamp(rate, 2.0F, 6.0F);
        }
        // Upstream speaking_rate.json, interpolated as normalized distributions,
        // then rescaled to the interpolated count total and rounded to integers.
        constexpr float table[5][6] = {{52,15,1,2,1,3}, {29,24,2,3,1,1}, {40,59,5,12,1,2},
                                      {27,69,6,30,2,7}, {24,83,6,41,1,15}};
        constexpr float guidance[] = {1.25F, 1.5F, 2, 2.5F, 3};
        const auto lower = static_cast<size_t>(std::min(3, static_cast<int>(std::floor(rate)) - 2));
        const auto upper = lower + 1;
        const float mix = rate - static_cast<float>(lower + 2);
        const auto a = std::accumulate(std::begin(table[lower]), std::end(table[lower]), 0.0F);
        const auto b = std::accumulate(std::begin(table[upper]), std::end(table[upper]), 0.0F);
        const auto total = a + mix * (b - a);
        for (size_t i = 0; i < 6; ++i) target_counts[i] = std::max(1.0F,
            std::nearbyint(total * (table[lower][i] / a + mix * (table[upper][i] / b - table[lower][i] / a))));
        semantic_guidance = guidance[lower] + mix * (guidance[upper] - guidance[lower]);
        rate_weight = 2;
        if (!was_enabled) { current_counts.fill(1); rate_history.clear(); }
    }

    void encode_phones(int64_t changed) {
        const auto total = static_cast<int64_t>(phones.size());
        phone_embeddings.resize(static_cast<size_t>(2 * total * kHidden));
        // Storage is row-major with the two CFG rows adjacent per phoneme. This
        // keeps old embeddings stable when an incremental text extends the stream.
        int64_t start = std::max<int64_t>(0, changed - kMutablePhones);
        while (start < total) {
            const auto end = std::min(total, start + 64);
            std::vector<PhoneRow> rows(64);
            std::vector<int32_t> lang(64, language_id), positions(64), slots(64);
            for (int64_t i = 0; i < 64; ++i) {
                const auto pos = start + i;
                positions[static_cast<size_t>(i)] = static_cast<int32_t>(pos);
                slots[static_cast<size_t>(i)] = static_cast<int32_t>(pos % kPhoneCache);
                if (pos < end) { rows[static_cast<size_t>(i)] = phones[static_cast<size_t>(pos)]; lang[static_cast<size_t>(i)] = languages[static_cast<size_t>(pos)]; }
                phone_slots[static_cast<size_t>(pos % kPhoneCache)] = pos < end ? pos : -1;
            }
            std::vector<float> mask(64 * kPhoneCache, kMasked);
            for (int64_t i = 0; i < 64; ++i) {
                const auto query = start + i;
                for (int64_t slot = 0; slot < kPhoneCache; ++slot) {
                    const auto key = phone_slots[static_cast<size_t>(slot)];
                    if (key >= std::max<int64_t>(0, query - 624) && key <= query + 5) mask[static_cast<size_t>(i * kPhoneCache + slot)] = 0;
                }
            }
            auto embeddings = heads.embed_phones(rows, lang);
            auto output = phone.run(embeddings, positions, slots, mask);
            for (int64_t i = 0; i < end - start; ++i) for (size_t batch = 0; batch < 2; ++batch)
                std::copy_n(output.begin() + (batch * 64 + static_cast<size_t>(i)) * kHidden, kHidden,
                    phone_embeddings.begin() + static_cast<size_t>(((start + i) * 2 + batch) * kHidden));
            if (end == total) break;
            start = end - kMutablePhones;
        }
    }

    std::vector<float> phone_pair(int64_t first, int64_t second) const {
        std::vector<float> result(2 * kHidden);
        for (size_t b = 0; b < 2; ++b) for (int64_t d = 0; d < kHidden; ++d)
            result[b * kHidden + d] = phone_embeddings[static_cast<size_t>((first * 2 + b) * kHidden + d)] +
                                      phone_embeddings[static_cast<size_t>((second * 2 + b) * kHidden + d)];
        return result;
    }

    std::vector<float> run_temporal_block(const std::vector<std::vector<float>> & inputs,
                                         int64_t start, int64_t count, int64_t global_offset) {
        const int64_t steps = count == 1 ? 1 : 32;
        std::vector<float> batch(static_cast<size_t>(2 * steps * kHidden), 0), mask(static_cast<size_t>(steps * kTemporalCache), kMasked);
        std::vector<int32_t> positions(static_cast<size_t>(steps)), slots(static_cast<size_t>(steps));
        for (int64_t t = 0; t < steps; ++t) {
            const auto position = start + t;
            positions[static_cast<size_t>(t)] = static_cast<int32_t>(position);
            slots[static_cast<size_t>(t)] = static_cast<int32_t>(position);
            if (t < count) for (size_t b = 0; b < 2; ++b) std::copy_n(
                inputs[static_cast<size_t>(t)].begin() + b * kHidden, kHidden,
                batch.begin() + (b * steps + t) * kHidden);
            for (int64_t k = 0; k <= std::min(position, start + count - 1); ++k) {
                const auto window_start = std::max(prompt_frames, position - (kTemporalWindow - prompt_frames - 1));
                if (k < prompt_frames || k >= window_start) mask[static_cast<size_t>(t * kTemporalCache + k)] =
                    k < prompt_frames && position + global_offset - prompt_frames >= 625 ? 1.0F : 0.0F;
            }
        }
        auto output = temporal.run(batch, positions, slots, mask);
        std::vector<float> last(2 * kHidden);
        for (size_t b = 0; b < 2; ++b) std::copy_n(output.begin() + (b * steps + count - 1) * kHidden,
                                                   kHidden, last.begin() + b * kHidden);
        local_end = start + count;
        return last;
    }

    void rebuild_temporal(bool keep_recent) {
        temporal.reset();
        auto inputs = prompt_inputs;
        if (keep_recent) inputs.insert(inputs.end(), recent_inputs.begin(), recent_inputs.end());
        const auto global_offset = prompt_frames - 1 + generated - static_cast<int64_t>(inputs.size());
        for (size_t start = 0; start < inputs.size(); start += 32) {
            const auto count = std::min<size_t>(32, inputs.size() - start);
            run_temporal_block(std::vector<std::vector<float>>(inputs.begin() + start, inputs.begin() + start + count),
                               static_cast<int64_t>(start), static_cast<int64_t>(count), global_offset);
        }
        restart_pending = false;
        debug::trace_log_scalar("voxtream3.temporal.rebuild_frames", static_cast<int64_t>(inputs.size()));
    }

    void prefill() {
        prompt_inputs.clear();
        for (int64_t frame = 0; frame < prompt_frames; ++frame) {
            std::vector<int32_t> codes(8, 2049);
            std::vector<float> tail(512, 0);
            std::array<int32_t, 2> special{1, 1};
            for (size_t b = 0; b < 2; ++b) {
                if (frame >= 1) codes[b * 4] = b == 0 ? voice.codes[static_cast<size_t>((frame - 1) * 32)] : 2048;
                if (frame >= 2) {
                    for (size_t q = 1; q < 4; ++q) codes[b * 4 + q] = b == 0 ?
                        voice.codes[static_cast<size_t>((frame - 2) * 32 + q)] : 2048;
                    special[b] = b == 0 ? -1 : 0;
                    if (b == 0) {
                        std::vector<int32_t> residual_codes(28);
                        std::copy_n(voice.codes.begin() + (frame - 2) * 32 + 4, 28, residual_codes.begin());
                        const auto latent = heads.acoustic_codes_latent(residual_codes, 3);
                        std::copy(latent.begin(), latent.end(), tail.begin());
                    }
                }
            }
            auto input = heads.audio_input(codes, tail, special);
            auto text = phone_pair(frame, frame);
            for (size_t i = 0; i < input.size(); ++i) input[i] += text[i];
            prompt_inputs.push_back(std::move(input));
        }
        for (size_t start = 0; start < prompt_inputs.size(); start += 32) {
            const auto count = std::min<size_t>(32, prompt_inputs.size() - start);
            hidden = run_temporal_block(std::vector<std::vector<float>>(prompt_inputs.begin() + start, prompt_inputs.begin() + start + count),
                                        static_cast<int64_t>(start), static_cast<int64_t>(count), 0);
        }
        prefilled = true;
    }

    int32_t draw(const std::vector<float> & scores, sampling::HfSamplingOptions params,
                 uint64_t draw_index, const char * name) {
        // Preserve the full-text seed sequence. Only an incremental CUDA stream
        // needs PyTorch's two rank-based random draws per generated frame.
        if (last_step_phones == 0 || !params.do_sample || execution.backend_type() != core::BackendType::Cuda)
            return sampler.sample(scores, {}, params, sampler_scratch, rng, nullptr, name);
        if (!sampling_policy)
            sampling_policy = sampling::resolve_torch_cuda_sampling_policy(
                execution.backend_type(), execution.config().device, "voxtream3", "VoXtream3");
        // Upstream draws on sorted ranks, with a compact population for top-k.
        const size_t count = params.top_k ? std::min<size_t>(params.top_k, scores.size()) : scores.size();
        ranks.resize(scores.size());
        std::iota(ranks.begin(), ranks.end(), 0);
        std::partial_sort(ranks.begin(), ranks.begin() + count, ranks.end(),
                          [&](int32_t i, int32_t j) { return scores[i] > scores[j]; });
        sorted.resize(count);
        for (size_t i = 0; i < count; ++i) sorted[i] = scores[ranks[i]];
        params.top_k = 0;
        sampling::HfTorchSamplingState state{&*sampling_policy, options.seed, draw_index};
        return ranks[sampler.sample(sorted, {}, params, sampler_scratch, rng, &state, name)];
    }

    std::pair<int32_t, int32_t> sample_semantic(const std::vector<float> & logits) {
        std::vector<float> states(6);
        const auto target_total = std::accumulate(target_counts.begin(), target_counts.end(), 0.0F);
        const auto current_total = std::accumulate(current_counts.begin(), current_counts.end(), 0.0F);
        for (size_t state = 0; state < 6; ++state) {
            const auto begin = logits.begin() + state * 2050;
            const auto maximum = *std::max_element(begin, begin + 2050);
            double sum = 0; for (auto it = begin; it != begin + 2050; ++it) sum += std::exp(*it - maximum);
            states[state] = maximum + static_cast<float>(std::log(sum));
            if (rate_weight) states[state] += rate_weight * (std::log(target_counts[state] / target_total) -
                                                                           std::log(current_counts[state] / current_total));
        }
        sampling::HfSamplingOptions state_options;
        state_options.temperature = options.temperature;
        state_options.do_sample = options.temperature > 0;
        state_options.top_p = options.top_p;
        const auto state = draw(states, state_options, generated * 2, "voxtream3.duration_state");
        current_counts[static_cast<size_t>(state)] += 1;
        rate_history.push_back(state);
        if (rate_history.size() > 25) { current_counts[static_cast<size_t>(rate_history.front())] -= 1; rate_history.pop_front(); }
        std::vector<float> audio(2050);
        for (size_t i = 0; i < audio.size(); ++i) audio[i] = semantic_guidance * logits[static_cast<size_t>(state) * 2050 + i] +
            (1 - semantic_guidance) * logits[12300 + static_cast<size_t>(state) * 2050 + i];
        sampling::HfSamplingOptions audio_options;
        audio_options.temperature = options.temperature; audio_options.do_sample = options.temperature > 0;
        audio_options.top_k = options.top_k;
        const auto token = draw(audio, audio_options, generated * 2 + 1, "voxtream3.semantic_token");
        return {token, state};
    }

    std::optional<std::vector<float>> next() {
        if (!active) throw std::runtime_error("VoXtream3 generation has not started");
        while (!done) {
            const auto total = static_cast<int64_t>(phones.size());
            // Upstream polls the text iterator before each frame. In the push API,
            // yield to the producer while appends can still change the current row.
            // Stable rows and final text can drain without waiting for more input.
            if (!final_text) {
                if (total - pointer < 3) return std::nullopt;
                if (total == last_step_phones && total - pointer <= kMutablePhones) return std::nullopt;
                last_step_phones = total;
            }
            if (!prefilled) prefill();
            else {
                auto input = phone_pair(selected_phones[0], selected_phones[1]);
                for (size_t i = 0; i < input.size(); ++i) input[i] += previous_audio_input[i];
                if (local_end >= kTemporalWindow || restart_pending) rebuild_temporal(!restart_pending);
                hidden = run_temporal_block({input}, local_end, 1, prompt_frames - 1 + generated - local_end);
                recent_inputs.push_back(input);
                const auto tail_limit = static_cast<size_t>(std::min<int64_t>(78, kTemporalWindow - prompt_frames - 1));
                while (recent_inputs.size() > tail_limit) recent_inputs.pop_front();
            }
            auto semantic = heads.semantic(hidden, speaker_projection);
            const auto [token, state] = sample_semantic(semantic.logits);
            depth.reset();
            std::vector<int32_t> frame{token};
            std::vector<int32_t> codes(8, 0); codes[0] = codes[4] = token;
            auto embedded = heads.embed_codes(codes);
            std::vector<float> depth_input(2 * 2 * kHidden);
            for (size_t b = 0; b < 2; ++b) {
                std::copy_n(semantic.depth_condition.begin() + b * kHidden, kHidden, depth_input.begin() + b * 2 * kHidden);
                std::copy_n(embedded.begin() + b * 4 * kHidden, kHidden, depth_input.begin() + (b * 2 + 1) * kHidden);
            }
            std::vector<float> depth_hidden;
            for (int level = 0; level < 3; ++level) {
                const int64_t steps = level == 0 ? 2 : 1;
                std::vector<int32_t> positions(static_cast<size_t>(steps));
                std::vector<float> mask(static_cast<size_t>(steps * 8), kMasked);
                for (int64_t t = 0; t < steps; ++t) {
                    positions[static_cast<size_t>(t)] = level == 0 ? static_cast<int32_t>(t) : level + 1;
                    for (int k = 0; k <= positions[static_cast<size_t>(t)]; ++k) mask[static_cast<size_t>(t * 8 + k)] = 0;
                }
                auto output = depth.run(depth_input, positions, positions, mask);
                depth_hidden.resize(2 * kHidden);
                for (size_t b = 0; b < 2; ++b) std::copy_n(output.begin() + (b * steps + steps - 1) * kHidden,
                                                                          kHidden, depth_hidden.begin() + b * kHidden);
                const auto logits = heads.depth_logits(depth_hidden, level);
                int32_t best = 0; float maximum = kMasked;
                for (int32_t i = 0; i < 2048; ++i) {
                    const float score = options.acoustic_guidance * logits[static_cast<size_t>(i)] +
                        (1 - options.acoustic_guidance) * logits[2050 + static_cast<size_t>(i)];
                    if (score > maximum) { maximum = score; best = i; }
                }
                frame.push_back(best);
                codes[static_cast<size_t>(level + 1)] = codes[static_cast<size_t>(level + 5)] = best;
                if (level < 2) {
                    embedded = heads.embed_codes(codes);
                    depth_input.resize(2 * kHidden);
                    for (size_t b = 0; b < 2; ++b) std::copy_n(embedded.begin() + (b * 4 + level + 1) * kHidden,
                                                                             kHidden, depth_input.begin() + b * kHidden);
                }
            }
            const auto prefix = heads.acoustic_codes_latent(std::vector<int32_t>(frame.begin() + 1, frame.end()));
            auto acoustic = heads.acoustic(depth_hidden, semantic.depth_condition, prefix, options.mog_guidance);
            std::vector<float> residual(512);
            std::copy(acoustic.residual.begin(), acoustic.residual.end(), residual.begin());
            std::copy(acoustic.residual.begin(), acoustic.residual.end(), residual.begin() + 256);
            previous_audio_input = heads.audio_input(codes, residual, {-1, -1});
            std::optional<std::vector<float>> audio;
            if (generated >= 1) {
                audio = codec.decode_frame(std::clamp(previous_semantic, 0, 2047), acoustic.latent);
                double power = 0; for (float v : *audio) power += static_cast<double>(v) * v;
                if (onset_frame < 0 && power / audio->size() > 1e-5) onset_frame = generated;
            }
            previous_semantic = token;
            if (eos_frame >= 0 && generated >= eos_frame) done = true;
            else {
                const auto shift = state / 2, count = state % 2 + 1;
                auto start = pointer + shift;
                auto key = std::make_pair(start, start + count);
                const auto found = repeats.find(key);
                bool kicked = false;
                if (found != repeats.end()) {
                    if (final_text && start >= total - 2 && found->second >= 4 && onset_frame >= 0 && generated - onset_frame >= 4) ++start;
                    else if (found->second > 25) { ++start; kicked = true; }
                    key = {start, start + count};
                }
                if (kicked) { if (forced_steps++ == 0) stall_anchor = pointer; }
                else if (shift > 0) { forced_steps = 0; stall_anchor = -1; }
                if (final_text && start >= total - 1) { selected_phones = {total - 1, total - 1}; eos_frame = generated; }
                else selected_phones = {std::min(start, total - 1), std::min(start + count - 1, total - 1)};
                pointer = selected_phones[1]; ++repeats[key];
                if (forced_steps >= 2 && !restarted.count(stall_anchor) && eos_frame < 0) {
                    restarted.insert(stall_anchor); selected_phones = {stall_anchor, stall_anchor}; pointer = stall_anchor;
                    repeats.clear(); forced_steps = 0; restart_pending = true; recent_inputs.clear();
                    debug::log_message(debug::LogLevel::Warning, "VoXtream3 restarted stalled acoustic context");
                }
            }
            ++generated;
            if (generated >= static_cast<int64_t>(options.duration_sec * 12.5) + 1) {
                done = true;
                if (eos_frame < 0) debug::log_message(debug::LogLevel::Warning, "VoXtream3 reached duration_sec before phoneme EOS");
            }
            if (audio) return audio;
        }
        return std::nullopt;
    }
};

GeneratorRuntime::GeneratorRuntime(core::ExecutionContext & e, std::shared_ptr<const assets::TensorSource> source,
    const io::json::Value & vocab, std::vector<std::string> languages, const assets::ResourceBundle & resources,
    assets::TensorStorageType storage, size_t cache_slots)
    : impl_(std::make_unique<Impl>(e, std::move(source), vocab, std::move(languages), resources, storage, cache_slots)) {}
GeneratorRuntime::~GeneratorRuntime() = default;
void GeneratorRuntime::reset() { impl_->reset(); }
bool GeneratorRuntime::completed() const { return impl_->done; }
void GeneratorRuntime::update_speaking_rate(float rate) { impl_->set_rate(rate); }

void GeneratorRuntime::begin(const runtime::AudioBuffer & reference, std::string language, GenerationOptions options) {
    auto & p = *impl_; p.reset(); p.options = options; p.language = std::move(language); p.rng.seed(options.seed);
    p.language_id = p.frontend.language_id(p.language);
    const VoiceIdentity identity{reference, options.normalize_reference};
    if (const auto * cached = p.voices.find(identity)) { p.voice = *cached; debug::trace_log_scalar("voxtream3.voice_cache.hit", true); }
    else {
        auto normalized = reference;
        if (options.normalize_reference) {
            normalized.samples = audio::convert_interleaved_audio_to_mono_torchaudio_sinc_hann_resampled(
                reference.samples, reference.sample_rate, reference.channels, 24000);
            normalized.sample_rate = 24000; normalized.channels = 1;
            audio::audiotools_normalize_loudness(normalized.samples, 24000, -23);
        }
        p.voice.embedding = p.speaker.encode(normalized);
        p.voice.codes = p.codec.encode_reference(normalized);
        if (p.voice.codes.empty() || p.voice.codes.size() % 32) throw std::runtime_error("VoXtream3 reference encoder did not return 32-codebook frames");
        p.voices.put(identity, p.voice); debug::trace_log_scalar("voxtream3.voice_cache.hit", false);
    }
    p.prompt_frames = static_cast<int64_t>(p.voice.codes.size() / 32) + 1;
    if (p.prompt_frames >= 500) throw std::runtime_error("VoXtream3 voice prompt exceeds the bounded temporal context");
    p.phones.assign(static_cast<size_t>(p.prompt_frames), PhoneRow{4, 0, 0, 0, 0, 0, 0});
    p.phones.front()[0] = 1;
    p.languages.assign(static_cast<size_t>(p.prompt_frames), p.language_id);
    p.encode_phones(0);
    p.selected_phones = {p.prompt_frames - 1, p.prompt_frames - 1}; p.pointer = p.prompt_frames - 1;
    p.speaker_projection = p.heads.project_speaker(p.voice.embedding);
    p.set_rate(options.speaking_rate); p.active = true;
}

void GeneratorRuntime::append_text(const std::string & text, const std::string & language, bool final,
                                   const std::string & phonemes) {
    auto & p = *impl_;
    if (!p.active || p.final_text || p.done) throw std::runtime_error("VoXtream3 cannot append text outside an active text stream");
    auto changed = static_cast<int64_t>(p.phones.size());
    bool updated = false;
    if (!text.empty() || !phonemes.empty()) {
        const auto & selected = language.empty() ? p.language : language;
        const auto id = p.frontend.language_id(selected);
        const auto rows = p.frontend.encode(phonemes.empty() ? text : phonemes, selected, !phonemes.empty(),
                                           !final || changed > p.prompt_frames,
                                           id == p.previous_language ? p.previous_word : std::string{});
        if (!final) {
            p.previous_language = id;
            p.previous_word = rows.last_word;
        }
        p.phones.insert(p.phones.end(), rows.phones.begin(), rows.phones.end());
        p.languages.insert(p.languages.end(), rows.languages.begin(), rows.languages.end());
        updated = !rows.phones.empty();
        if (rows.carry_punctuation && p.phones.back()[0] >= 5) {
            p.phones.back()[3] = rows.carry_punctuation;
            p.phones.back()[4] = 1;
            changed = static_cast<int64_t>(p.phones.size()) - 1;
            updated = true;
        }
    }
    if (p.phones.size() > 6000 + static_cast<size_t>(p.prompt_frames)) throw std::runtime_error("VoXtream3 text exceeds 6000 phoneme rows");
    if (final) { p.phones.push_back({2, 0, 0, 0, 0, 0, 0}); p.languages.push_back(p.language_id); p.final_text = true; }
    if (!updated && !final) return;
    p.encode_phones(changed);
}

std::optional<std::vector<float>> GeneratorRuntime::next() { return impl_->next(); }

}  // namespace engine::community_models::voxtream3
