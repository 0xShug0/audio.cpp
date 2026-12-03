#include "engine/community_models/libra_tts/loader.h"

#include "codec.h"
#include "english_pronunciation.h"
#include "japanese_readings.h"
#include "talker.h"

#include "engine/framework/io/text.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/streaming_audio.h"
#include "engine/framework/runtime/streaming_tts_session.h"
#include "engine/framework/text/chunking.h"
#include "engine/framework/tokenizers/llama_bpe.h"
#include "engine/framework/tokenizers/tekken_pre_tokenizer.h"

#include "unicode.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <set>

namespace engine::community_models::libra_tts {
namespace {

using io::json::Value;

constexpr int64_t kOfflineCodecFrames = 48;
constexpr int64_t kDefaultStreamingFrames = 12;
constexpr int kSampleRate = codecs::Qwen3SpeechTokenizerDecoderRuntime::kSampleRate;
constexpr size_t kUtterancePauseSamples = kSampleRate * 3 / 10;

struct Language {
    int32_t id = 0;
    float characters_per_second = 0;
};

struct ModelAssets {
    assets::ResourceBundle resources;
    TalkerConfig talker;
    CodecAssets codec;
    std::shared_ptr<const assets::TensorSource> weights;
    std::shared_ptr<const tokenizers::LlamaBpeTokenizer> tokenizer;
    std::unordered_map<std::string, Language> languages;
    std::unordered_map<std::string, int32_t> voices;
    std::unordered_map<std::string, std::string> language_names;
    std::unordered_map<std::string, std::string> styles;
    std::unordered_map<std::string, std::string> paces;
    std::set<int32_t> chinese_rare;
    EnglishPronunciation english_pronunciation;
    std::string default_voice;
    Sampling sampling;
    int64_t max_frames = 0;
    float frame_rate = 0;
    int32_t im_start = 0, im_end = 0, assistant = 0, newline = 0, text_bos = 0, text_eos = 0;
    int32_t codec_pad = 0, codec_bos = 0, think = 0, think_bos = 0, think_eos = 0;
};

modules::DecoderStackConfig stack_config(const Value & json) {
    modules::DecoderStackConfig config;
    config.layers = json.require("layers").as_i64();
    config.hidden_size = json.require("hidden").as_i64();
    config.num_attention_heads = json.require("heads").as_i64();
    config.num_key_value_heads = json.require("kv_heads").as_i64();
    config.head_dim = json.require("head_dim").as_i64();
    config.intermediate_size = json.require("intermediate").as_i64();
    config.rms_norm_eps = json.require("eps").as_f32();
    config.rope_theta = json.require("rope_theta").as_f32();
    if (config.layers <= 0 || config.hidden_size <= 0 || config.num_attention_heads <= 0 ||
        config.num_key_value_heads <= 0 || config.num_attention_heads % config.num_key_value_heads ||
        config.head_dim <= 0 || config.head_dim % 2 || config.intermediate_size <= 0 ||
        config.rms_norm_eps <= 0 || config.rope_theta <= 0) {
        throw std::runtime_error("Invalid Libra-TTS transformer configuration");
    }
    return config;
}

int32_t token_id(const Value & value) {
    const auto id = value.as_i64();
    if (id < 0 || id > std::numeric_limits<int32_t>::max()) throw std::runtime_error("Invalid Libra-TTS token ID");
    return static_cast<int32_t>(id);
}

void require_downloaded(const std::filesystem::path & path) {
    std::ifstream input(path, std::ios::binary);
    constexpr std::string_view header = "version https://git-lfs.github.com/spec/v1";
    std::string prefix(header.size(), '\0');
    if (input.read(prefix.data(), prefix.size()) && prefix == header) {
        throw std::runtime_error(path.string() + " is a Git LFS pointer. Populate the local Libra-TTS checkout with git lfs pull.");
    }
}

std::shared_ptr<const ModelAssets> load_assets(const std::filesystem::path & path) {
    auto m = std::make_shared<ModelAssets>();
    m->resources = model_spec::load_resource_bundle_for_family(path, "libra_tts");
    const auto & resources = m->resources;
    const auto config = resources.parse_json("config");
    if (config.require("model_type").as_string() != "libra-tts") {
        throw std::runtime_error("Libra-TTS requires a Libra config.json");
    }
    m->talker.talker = stack_config(config.require("talker"));
    m->talker.predictor = stack_config(config.require("predictor"));
    m->talker.vocabulary = config.require("talker").require("vocab").as_i64();
    m->talker.codebook_size = config.require("codebook_size").as_i64();
    m->talker.groups = config.require("num_code_groups").as_i64();
    m->max_frames = config.require("max_frames").as_i64();
    m->frame_rate = config.require("frame_rate").as_f32();
    const auto & suppressed = config.require("suppressed_code0").as_array();
    if (suppressed.size() != 2) throw std::runtime_error("Invalid Libra-TTS suppression range");
    m->talker.suppressed_begin = token_id(suppressed[0]);
    m->talker.suppressed_end = token_id(suppressed[1]);
    const auto & tokens = config.require("tokens");
    m->im_start = token_id(tokens.require("im_start"));
    m->im_end = token_id(tokens.require("im_end"));
    m->assistant = token_id(tokens.require("assistant"));
    m->newline = token_id(tokens.require("newline"));
    m->talker.pad = token_id(tokens.require("tts_pad"));
    m->text_bos = token_id(tokens.require("tts_bos"));
    m->text_eos = token_id(tokens.require("tts_eos"));
    const auto & ids = config.require("codec_ids");
    m->talker.eos = token_id(ids.require("eos"));
    m->codec_pad = token_id(ids.require("pad"));
    m->codec_bos = token_id(ids.require("bos"));
    m->think = token_id(ids.require("think"));
    m->think_bos = token_id(ids.require("think_bos"));
    m->think_eos = token_id(ids.require("think_eos"));
    if (m->talker.vocabulary <= m->talker.codebook_size || m->talker.vocabulary > std::numeric_limits<int32_t>::max() ||
        m->talker.groups != 16 || m->talker.codebook_size <= 0 || m->max_frames <= 0 || m->max_frames > 1200 ||
        m->frame_rate != 12.5F || config.require("sample_rate").as_i64() != 24000 ||
        config.require("predictor").require("vocab").as_i64() != m->talker.codebook_size ||
        m->talker.suppressed_begin != m->talker.codebook_size || m->talker.suppressed_end != m->talker.vocabulary ||
        m->talker.eos < m->talker.suppressed_begin || m->talker.eos >= m->talker.suppressed_end) {
        throw std::runtime_error("Invalid Libra-TTS audio model configuration");
    }
    for (const auto & [key, lang] : config.require("languages").as_object()) {
        const auto cps = lang.require("chars_per_second").as_f32();
        if (!std::isfinite(cps) || cps <= 0) throw std::runtime_error("Invalid Libra-TTS language speed");
        m->languages.emplace(key, Language{token_id(lang.require("id")), cps});
        m->language_names.emplace(lang.require("name").as_string(), key);
    }
    for (const auto & voice : config.require("voices").as_array())
        m->voices.emplace(voice.require("name").as_string(), token_id(voice.require("id")));
    m->default_voice = config.require("default_voice").as_string();
    const auto & sampling = config.require("sampling");
    m->sampling = {sampling.require("temperature").as_f32(), sampling.require("sub_temperature").as_f32(),
        sampling.require("repetition_penalty").as_f32(), sampling.require("top_k").as_i64(),
        sampling.require("sub_top_k").as_i64(), sampling.require("min_new_frames").as_i64()};
    if (const auto * styles = config.find("styles")) {
        for (const auto & [name, phrases] : styles->as_object()) {
            const auto & list = phrases.as_array();
            if (list.empty()) continue;
            m->styles.emplace(name, list.front().as_string());
            for (const auto & phrase : list) m->styles.emplace(phrase.as_string(), phrase.as_string());
        }
    }
    if (const auto * paces = config.find("paces")) {
        for (const auto & [name, phrase] : paces->as_object()) m->paces.emplace(name, phrase.as_string());
    }
    if (resources.has_file("zh_rare_tokens")) {
        const auto rare = resources.parse_json("zh_rare_tokens");
        for (const auto & id : rare.require("ids").as_array()) m->chinese_rare.insert(token_id(id));
    }
    m->english_pronunciation.load(
        resources.has_file("en_lexicon") ? resources.read_text("en_lexicon") : std::string{},
        resources.has_file("en_acronyms") ? resources.read_text("en_acronyms") : std::string{});
    const auto & tokenizer = resources.require_file("tokenizer");
    require_downloaded(tokenizer);
    for (const auto & name : {"model.safetensors", "codec.safetensors"}) {
        const auto file = resources.model_root() / name;
        if (std::filesystem::is_regular_file(file)) require_downloaded(file);
    }
    tokenizers::LlamaBpeTokenizerSpec tokenizer_spec{{}, {}, {}, tokenizer, tokenizers::LlamaBpePreTokenizer::Tekken};
    tokenizer_spec.pre_tokenize = tokenizers::split_tekken;
    m->tokenizer = tokenizers::load_llama_bpe_tokenizer(tokenizer_spec);
    m->weights = resources.open_tensor_source("model_weights", {true});
    m->codec = bind_codec(resources.open_tensor_source("codec_weights", {true}), config.require("codec"));
    if (m->codec.config.num_quantizers != m->talker.groups || m->codec.config.codebook_size != m->talker.codebook_size) {
        throw std::runtime_error("Libra-TTS model and codec codebooks differ");
    }
    return m;
}

bool han(uint32_t c) { return (c >= 0x3400 && c <= 0x9fff) || (c >= 0xf900 && c <= 0xfaff) || c == 0x3005; }

std::string detect_language(const std::vector<uint32_t> & chars) {
    const auto in = [&](uint32_t lo, uint32_t hi) {
        return std::any_of(chars.begin(), chars.end(), [=](uint32_t c) { return c >= lo && c <= hi; });
    };
    if (in(0x3040, 0x30ff) || in(0x31f0, 0x31ff)) return "ja";
    if (in(0xac00, 0xd7af) || in(0x1100, 0x11ff)) return "ko";
    if (std::any_of(chars.begin(), chars.end(), han)) return "zh";
    if (in(0x0900, 0x097f)) return "hi";
    if (in(0x0a00, 0x0a7f)) return "pa";
    if (in(0x0980, 0x09ff)) return "bn";
    constexpr std::u32string_view urdu = U"\u0679\u0688\u0691\u06ba\u06d2\u06d3\u06c1\u06be";
    if (std::any_of(chars.begin(), chars.end(), [&](uint32_t c) { return urdu.find(c) != urdu.npos; })) return "ur";
    if (in(0x0600, 0x06ff)) return "ar";
    if (in(0x0400, 0x04ff)) return "ru";
    return "en";
}

std::string normalize_nfc(const std::string & text) {
    utf8proc_uint8_t * output = nullptr;
    const auto size = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t *>(text.data()),
        static_cast<utf8proc_ssize_t>(text.size()), &output,
        static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
    const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> normalized(output, &std::free);
    if (size < 0) throw runtime::InvalidRequestError("Libra-TTS text normalization: " + std::string(utf8proc_errmsg(size)));
    return std::string(reinterpret_cast<const char *>(normalized.get()), static_cast<size_t>(size));
}

Prompt build_prompt(const ModelAssets & m, const std::string & text, const std::string & lang,
                    int32_t voice, const std::vector<int32_t> & style) {
    const auto & spoken_text = lang == "en" ? m.english_pronunciation.apply(text) : text;
    const auto tokens = m.tokenizer->encode("<|im_start|>assistant\n" + spoken_text +
        "<|im_end|>\n<|im_start|>assistant\n", true);
    const std::vector<int32_t> role{m.im_start, m.assistant, m.newline};
    const std::vector<int32_t> tail{m.im_end, m.newline, m.im_start, m.assistant, m.newline};
    if (tokens.size() < role.size() + tail.size() ||
        !std::equal(role.begin(), role.end(), tokens.begin()) ||
        !std::equal(tail.rbegin(), tail.rend(), tokens.rbegin())) {
        throw std::runtime_error("Libra-TTS tokenizer did not produce the expected assistant template");
    }
    Prompt prompt{style, std::vector<int32_t>(style.size(), -1)};
    prompt.text.insert(prompt.text.end(), role.begin(), role.end());
    prompt.codec.insert(prompt.codec.end(), role.size(), -1);
    prompt.text.insert(prompt.text.end(), 5, m.talker.pad);
    prompt.text.push_back(m.text_bos);
    prompt.codec.insert(prompt.codec.end(),
        {m.think, m.think_bos, m.languages.at(lang).id, m.think_eos, voice, m.codec_pad});
    const auto begin = tokens.begin() + role.size();
    const auto end = tokens.end() - tail.size();
    for (auto at = begin; at != end; ++at) {
        if (lang == "zh" && m.chinese_rare.count(*at)) {
            const auto pieces = unicode_cpts_from_utf8(m.tokenizer->decode({*at}));
            if (pieces.size() > 1 && std::all_of(pieces.begin(), pieces.end(), han)) {
                for (const auto cp : pieces) {
                    const auto ids = m.tokenizer->encode(unicode_cpt_to_utf8(cp), false);
                    prompt.text.insert(prompt.text.end(), ids.begin(), ids.end());
                }
                continue;
            }
        }
        prompt.text.push_back(*at);
    }
    prompt.text.push_back(m.text_eos);
    prompt.codec.resize(prompt.text.size(), m.codec_pad);
    prompt.text.push_back(m.talker.pad);
    prompt.codec.push_back(m.codec_bos);
    return prompt;
}

std::string lowercase_ascii(std::string value) {
    for (auto & c : value) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return value;
}

std::string selected_style(const ModelAssets & m, const runtime::TaskRequest & request,
                           const std::optional<runtime::VoiceCondition> & voice) {
    auto style = runtime::find_option(request.options, {"style", "instruct", "instruction"}).value_or("");
    if (style.empty() && voice && voice->style && voice->style->emotion) style = *voice->style->emotion;
    const auto pace = runtime::find_option(request.options, {"pace"}).value_or("");
    style = lowercase_ascii(io::trim_ascii_whitespace(std::move(style)));
    if (!style.empty()) {
        const auto found = m.styles.find(style);
        if (found == m.styles.end()) throw runtime::InvalidRequestError("Unknown Libra-TTS style " + style);
        style = found->second;
    }
    if (!pace.empty()) {
        const auto found = m.paces.find(pace);
        if (style.empty() || found == m.paces.end())
            throw runtime::InvalidRequestError("Libra-TTS pace must be slow or fast and requires a style");
        style += ", " + found->second;
    }
    return style;
}

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession,
                      public runtime::StreamingTtsSessionBase {
public:
    Session(runtime::RunMode mode, const runtime::SessionOptions & options, std::shared_ptr<const ModelAssets> model,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), mode_(mode), model_(std::move(model)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "libra_tts", "Libra-TTS");
        const auto weight = assets::parse_tensor_storage_type(
            runtime::find_option(options.options, {"libra_tts.weight_type", "weight_type"}).value_or("native"));
        const auto attention = core::parse_attention_preference(
            runtime::find_option(options.options, {"libra_tts.attention", "attention"}).value_or("auto"), "libra_tts.attention");
        talker_ = std::make_unique<Talker>(execution_context(), *model_->weights, model_->talker, weight, attention);
        const auto flash = core::resolve_flash_attention(execution_context().backend(), model_->codec.config.head_dim, attention);
        decoder_ = std::make_unique<codecs::Qwen3SpeechTokenizerDecoderRuntime>(model_->codec.source, model_->codec.config,
            execution_context(), 16 * 1024 * 1024, 4 * 1024 * 1024,
            assets::TensorStorageType::F32, assets::TensorStorageType::F32, flash, true);
    }

    std::string family() const override { return "libra_tts"; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::Tts; }
    runtime::RunMode run_mode() const override { return mode_; }

    void prepare(const runtime::SessionPreparationRequest & request) override {
        voice_ = request.voice;
        mark_prepared();
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        if (mode_ != runtime::RunMode::Offline) {
            throw runtime::InvalidRequestError("Libra-TTS run requires an offline session");
        }
        return synthesize(request, false);
    }

private:
    runtime::TaskResult generate_stream(const runtime::TaskRequest & request) override {
        return synthesize(request, true);
    }

    void reset_stream_state() override {
        stream_audio_.reset();
        decoder_->reset_stream();
    }

    runtime::AudioBuffer generate_audio(
        const Prompt & prompt, int64_t frames, uint32_t seed, const Sampling & sampling,
        const runtime::StreamingAudioConfig & config, const runtime::StreamEventCallback & sink,
        bool gap_pending) {
        runtime::StreamEventCallback publish;
        if (sink) {
            publish = [&sink, gap_pending](const runtime::StreamEvent & event) mutable {
                if (gap_pending) {
                    runtime::StreamEvent gap;
                    gap.audio_output = runtime::AudioBuffer{kSampleRate, 1, std::vector<float>(kUtterancePauseSamples)};
                    sink(gap);
                    gap_pending = false;
                }
                sink(event);
            };
        }
        stream_audio_.begin(config,
            [this, capacity = static_cast<int64_t>(config.frames_per_chunk)](
                const runtime::StreamingAudioWindow<int32_t> & window) {
                const auto count = static_cast<int64_t>(window.new_frames);
                auto padded = count;
                // Only pad the flushed tail. Padded frames must never become
                // history for a later window in this utterance.
                if (window.final) {
                    padded = 1;
                    while (padded < count) padded *= 2;
                    padded = std::min(padded, capacity);
                }
                codecs::Qwen3SpeechCodes input{
                    {window.data, window.data + window.new_frames * window.frame_width},
                    padded, static_cast<int64_t>(window.frame_width)};
                input.codes.resize(padded * input.code_groups);
                auto audio = decoder_->decode_stream_chunk(input, 0, capacity);
                audio.samples.resize(count * codecs::Qwen3SpeechTokenizerDecoderRuntime::kSamplesPerFrame);
                return audio;
            }, std::move(publish), {}, [this] { decoder_->reset_stream(); });
        try {
            talker_->generate(prompt, frames, seed, sampling,
                [this](const std::vector<int32_t> & frame) { stream_audio_.push(frame); });
            auto audio = stream_audio_.finish();
            if (audio.samples.empty()) throw std::runtime_error("Libra-TTS generated no codec frames");
            return audio;
        } catch (...) {
            reset_stream_state();
            throw;
        }
    }

    runtime::TaskResult synthesize(const runtime::TaskRequest & request, bool streaming) {
        require_prepared("Libra-TTS run");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Libra-TTS");
        if (!request.text_input || io::trim_ascii_whitespace(request.text_input->text).empty())
            throw runtime::InvalidRequestError("Libra-TTS requires text input");

        const auto & m = *model_;
        const auto & voice = request.voice ? request.voice : voice_;
        auto voice_name = runtime::find_option(request.options, {"voice_id"}).value_or(m.default_voice);
        if (voice && voice->speaker) {
            if (voice->speaker->audio) throw runtime::InvalidRequestError("Libra-TTS requires a built-in voice preset");
            if (voice->speaker->cached_voice_id) voice_name = *voice->speaker->cached_voice_id;
        }
        voice_name = lowercase_ascii(std::move(voice_name));
        if (voice_name.empty() || voice_name == "default") voice_name = m.default_voice;
        const auto speaker = m.voices.find(voice_name);
        if (speaker == m.voices.end()) throw runtime::InvalidRequestError("Unknown Libra-TTS voice " + voice_name);

        auto language = runtime::find_option(request.options, {"language"}).value_or(request.text_input->language);
        if (voice && voice->style && voice->style->language) language = *voice->style->language;
        language = lowercase_ascii(std::move(language));
        if (const auto found = m.language_names.find(language); found != m.language_names.end()) language = found->second;
        const bool detect = language.empty() || language == "auto";
        if (!detect && !m.languages.count(language)) throw runtime::InvalidRequestError("Unknown Libra-TTS language " + language);

        const auto style = selected_style(m, request, voice);
        const auto style_tokens = style.empty() ? std::vector<int32_t>{} :
            m.tokenizer->encode("<|im_start|>user\n" + style + "<|im_end|>\n", true);
        const auto integer = [&](const char * key, int64_t fallback) {
            return runtime::parse_i64_option(request.options, {key}).value_or(fallback);
        };
        const auto real = [&](const char * key, float fallback) {
            return runtime::parse_finite_float_option(request.options, {key}).value_or(fallback);
        };
        Sampling sampling = m.sampling;
        sampling.temperature = real("temperature", sampling.temperature);
        sampling.sub_temperature = real("subtalker_temperature", sampling.sub_temperature);
        sampling.repetition_penalty = real("repetition_penalty", sampling.repetition_penalty);
        sampling.top_k = integer("top_k", sampling.top_k);
        sampling.sub_top_k = integer("subtalker_top_k", sampling.sub_top_k);
        const auto max_frames = integer("max_tokens", m.max_frames);
        const auto seed = integer("seed", 0);
        if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.sub_temperature) ||
            !std::isfinite(sampling.repetition_penalty) || sampling.temperature <= 0 ||
            sampling.sub_temperature <= 0 || sampling.repetition_penalty <= 0 || sampling.top_k < 0 ||
            sampling.sub_top_k < 0 || sampling.min_frames < 1 || max_frames < 1 || max_frames > m.max_frames ||
            seed < 0 || seed > std::numeric_limits<uint32_t>::max()) {
            throw runtime::InvalidRequestError("Libra-TTS sampling options are out of range");
        }

        runtime::StreamingAudioConfig codec_chunks;
        codec_chunks.frame_width = static_cast<size_t>(m.talker.groups);
        codec_chunks.frames_per_chunk = kOfflineCodecFrames;
        codec_chunks.policy = runtime::StreamingAudioChunkPolicy::Fixed;
        if (streaming) {
            const auto stream_frames = integer("stream_frames_per_event", kDefaultStreamingFrames);
            if (stream_frames < 1 || stream_frames > kOfflineCodecFrames) {
                throw runtime::InvalidRequestError("Libra-TTS stream_frames_per_event must be between 1 and 48");
            }
            codec_chunks.frames_per_chunk = static_cast<size_t>(stream_frames);
            codec_chunks.policy = runtime::parse_streaming_audio_chunk_policy(
                runtime::find_option(request.options, {"stream_chunk_policy"}).value_or("grow"));
        }

        const auto chunk_size = text::parse_text_chunk_size_override(request.options);
        const auto mode = text::parse_text_chunk_mode_override(request.options).value_or(text::TextChunkMode::TagAware);
        const auto budget = chunk_size.value_or(detect ? 120 :
            static_cast<int64_t>(std::clamp(m.languages.at(language).characters_per_second * 20, 20.0F, 300.0F)));
        const auto chunks = text::split_text_chunks(normalize_nfc(request.text_input->text), budget, mode);
        runtime::AudioBuffer audio{kSampleRate, 1, {}};
        const runtime::StreamEventCallback sink = streaming ? stream_event_sink() : runtime::StreamEventCallback{};
        size_t index = 0;
        for (const auto & text : chunks) {
            const auto chars = unicode_cpts_from_utf8(text);
            const auto lg = detect ? detect_language(chars) : language;
            if (!m.languages.count(lg)) throw runtime::InvalidRequestError("Libra-TTS checkpoint lacks detected language " + lg);
            const auto & lang = m.languages.at(lg);
            const auto estimate = chars.size() / static_cast<double>(lang.characters_per_second) * m.frame_rate;
            const auto frames = static_cast<int64_t>(std::min<double>(max_frames, estimate * 2.5 + 75));
            const uint32_t chunk_seed = (static_cast<uint32_t>(seed) * 1000003u + 7919u * index++) & 0x7fffffffu;
            const bool needs_gap = !audio.samples.empty();
            std::string readings;
            if (lg == "ja") {
                if (!japanese_readings_) japanese_readings_.emplace();
                readings = japanese_readings_->apply(text);
            }
            auto utterance = generate_audio(build_prompt(m, lg == "ja" ? readings : text, lg, speaker->second, style_tokens),
                frames, chunk_seed, sampling, codec_chunks, sink, needs_gap);
            if (needs_gap) audio.samples.insert(audio.samples.end(), kUtterancePauseSamples, 0.0F);
            runtime::append_audio_buffer(audio, utterance);
        }
        if (audio.samples.empty()) throw runtime::InvalidRequestError("Libra-TTS requires nonempty text");
        runtime::TaskResult result;
        result.audio_output = std::move(audio);
        return result;
    }

    runtime::RunMode mode_;
    std::shared_ptr<const ModelAssets> model_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::optional<runtime::VoiceCondition> voice_;
    std::unique_ptr<Talker> talker_;
    std::optional<JapaneseReadings> japanese_readings_;
    std::unique_ptr<codecs::Qwen3SpeechTokenizerDecoderRuntime> decoder_;
    runtime::StreamingAudioController<int32_t> stream_audio_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_libra_tts_loader() {
    runtime::SpecBackedVoiceModelConfig<ModelAssets> config;
    config.family = "libra_tts";
    config.aliases = {"libra-tts"};
    config.load_assets = load_assets;
    config.create_session = [](const auto & task, const auto & options, auto assets, auto contract) {
        if (task.task != runtime::VoiceTaskKind::Tts ||
            (task.mode != runtime::RunMode::Offline && task.mode != runtime::RunMode::Streaming)) {
            throw runtime::InvalidRequestError("Libra-TTS supports offline and streaming TTS");
        }
        return std::make_unique<Session>(task.mode, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::libra_tts
