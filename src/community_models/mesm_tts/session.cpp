#include "engine/community_models/mesm_tts/session.h"

#include "engine/community_models/mesm_tts/assets.h"
#include "engine/community_models/mesm_tts/decoder.h"
#include "engine/community_models/mesm_tts/frontend.h"
#include "engine/community_models/mesm_tts/text_side.h"
#include "engine/community_models/mesm_tts/vocoder.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/language.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/options.h"

#include "engine/framework/audio/chunking.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <utility>

namespace engine::community_models::mesm_tts {
namespace {

bool english(const std::string & value) {
    static const text::LanguageMap languages = {"en", "en-US", "en-GB"};
    return value.empty() || languages.find(value).has_value();
}

std::filesystem::path environment_path(const char * name) {
    const auto * value = std::getenv(name);
    return value && *value ? std::filesystem::u8path(value) : std::filesystem::path{};
}

// The vocabulary's punctuation marks; espeak-ng keeps them inline so the model
// sees the same clause punctuation it was trained with.
constexpr audio::EspeakOptions kMesmEspeakOptions{
    u8";:,.!?\"()—…“”", audio::EspeakIpa::Tied, true, U'^', audio::EspeakSpacing::Preserve, u8""};

// Pinned tts.py _edges: 10 ms frames within 35 dB of the loudest frame.
constexpr size_t kFrame = 240;

std::pair<size_t, size_t> speech_edges(const float * samples, size_t count) {
    std::vector<float> power(count / kFrame);
    for (auto & value : power) {
        for (size_t i = 0; i < kFrame; ++i) value += samples[i] * samples[i];
        value = value / kFrame + 1e-12F;
        samples += kFrame;
    }
    const float threshold = *std::max_element(power.begin(), power.end()) * 0.000316227766F;
    const auto speech = [threshold](float value) { return value > threshold; };
    return {kFrame * (std::find_if(power.begin(), power.end(), speech) - power.begin()),
            kFrame * (std::find_if(power.rbegin(), power.rend(), speech).base() - power.begin())};
}

void trim_sentence(std::vector<float> & part, const ModelAssets & assets, bool first, bool last) {
    static const auto fade = audio::make_linear_fade_window(2 * kFrame, kFrame);
    if (!first) {
        const auto lead = static_cast<size_t>(std::round(assets.lead_keep_s * assets.sample_rate));
        const auto start = speech_edges(part.data(), part.size()).first;
        if (start > lead) {
            part.erase(part.begin(), part.begin() + (start - lead));
            for (size_t i = 0; i < kFrame; ++i) part[i] *= fade[i];
        }
    }
    if (!last) {
        const auto end = speech_edges(part.data(), part.size()).second;
        const auto keep = static_cast<size_t>((part.size() - end) * assets.gap_scale);
        if (end + keep < part.size()) {
            part.resize(end + keep);
            for (size_t i = 0; i < kFrame; ++i) part[part.size() - 1 - i] *= fade[i];
        }
    }
}

// gain_db first, then the upstream soft knee: above |0.9| the waveform bends
// toward 1.0 via 0.9 + 0.1*tanh((|y|-0.9)/0.1), preserving the sign.
void apply_level_rule(std::vector<float> & waveform, float gain_db) {
    const float gain = std::pow(10.0F, gain_db / 20.0F);
    for (auto & sample : waveform) {
        const float y = sample * gain;
        const float magnitude = std::fabs(y);
        sample = magnitude > 0.9F ? std::copysign(0.9F + 0.1F * std::tanh((magnitude - 0.9F) / 0.1F), y) : y;
    }
}

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
  public:
    Session(runtime::TaskSpec task, const runtime::SessionOptions & options,
            std::shared_ptr<const ModelAssets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "mesm_tts", "mesm-tts");
        // The text side, decoder and vocoder are backend-agnostic ggml graphs;
        // the espeak-ng frontend runs on the CPU regardless of backend.
        text_side_ = std::make_unique<TextSide>(*assets_, execution_context());
        decoder_ = std::make_unique<Decoder>(*assets_, execution_context());
        vocoder_ = std::make_unique<Vocoder>(*assets_, execution_context());
        phonemizer_ = std::make_unique<audio::EspeakPhonemizer>(
            environment_path("AUDIOCPP_ESPEAK_LIBRARY"), environment_path("AUDIOCPP_ESPEAK_DATA"),
            std::vector<std::string>{"en-us"});
    }
    std::string family() const override { return "mesm_tts"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        prepared_voice_ = request.voice;
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        const auto wall_start = std::chrono::steady_clock::now();
        require_prepared("mesm_tts run");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "mesm_tts");
        for (const auto & option : request.option_arrays)
            if (option.first != "phonemes")
                throw runtime::InvalidRequestError("mesm_tts only accepts phonemes as a list option");
        const auto supplied = request.option_arrays.find("phonemes");
        const auto serialized = request.options.find("phonemes");
        std::vector<std::string> sentences;
        if (supplied != request.option_arrays.end()) {
            if (serialized != request.options.end())
                throw runtime::InvalidRequestError("mesm_tts phonemes was supplied twice");
            sentences = supplied->second;
        } else if (serialized != request.options.end()) {
            // CLI/server transport list options as JSON; C++/C callers use option_arrays.
            try {
                const auto values = io::json::parse(serialized->second);
                for (const auto & value : values.as_array()) sentences.push_back(value.as_string());
            } catch (const std::exception &) {
                throw runtime::InvalidRequestError("mesm_tts phonemes must be a JSON string_list");
            }
        }
        const bool explicit_phones = supplied != request.option_arrays.end() || serialized != request.options.end();
        if (explicit_phones && sentences.empty())
            throw runtime::InvalidRequestError("mesm_tts phonemes requires at least one sentence");
        if (request.audio_input)
            throw runtime::InvalidRequestError("mesm_tts does not accept audio input");
        if (!english(runtime::find_option(request.options, {"language"}).value_or("en")))
            throw runtime::InvalidRequestError("mesm_tts currently supports English only");
        // Raw text goes through the reference frontend: sentence splitting,
        // espeak-ng IPA folded into the misaki alphabet, and 500-codepoint
        // chunks that fit the 512-position text side (two pads reserved).
        if (sentences.empty()) {
            if (!request.text_input || request.text_input->text.empty())
                throw runtime::InvalidRequestError("mesm_tts requires text or prephonemized 'phonemes'");
            for (const auto & sentence : split_sentences(request.text_input->text)) {
                const auto folded = fold_espeak_to_mesm(phonemizer_->phonemize(sentence, kMesmEspeakOptions));
                for (auto & chunk : chunk_phonemes(folded, 500)) sentences.push_back(std::move(chunk));
            }
        }
        if (sentences.empty())
            throw runtime::InvalidRequestError("mesm_tts input produced no synthesizable phonemes");
        const float speed = runtime::parse_float_option(request.options, {"speed"}).value_or(1.0F);
        if (!std::isfinite(speed) || speed <= 0.0F)
            throw runtime::InvalidRequestError("mesm_tts speed must be finite and positive");
        const uint32_t seed = runtime::parse_u32_option(request.options, {"seed"}).value_or(runtime::random_u32_seed());

        std::mt19937 rng(seed);
        std::vector<std::vector<int32_t>> inputs;
        for (const auto & sentence : sentences) {
            try {
                inputs.push_back(phoneme_ids(sentence, *assets_));
            } catch (const std::length_error & error) {
                throw runtime::InvalidRequestError(error.what());
            } catch (const std::invalid_argument &) {
                if (explicit_phones)
                    throw runtime::InvalidRequestError("mesm_tts phoneme entry contains no known symbols");
            }
        }
        std::vector<float> waveform;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto & ids = inputs[i];
            auto text = text_side_->run(TextSideInput{ids, speed});
            auto decoded = decoder_->run({std::move(text.features), std::move(text.hidden),
                std::move(text.hidden_pre), std::move(text.durations), std::move(text.frame_index),
                std::move(text.timing), text.frames});
            auto sentence_waveform = vocoder_->run(std::move(decoded), rng).waveform;
            if (assets_->gap_scale != 1.0 && inputs.size() > 1)
                trim_sentence(sentence_waveform, *assets_, i == 0, i + 1 == inputs.size());
            waveform.insert(waveform.end(), sentence_waveform.begin(), sentence_waveform.end());
        }
        if (waveform.empty())
            throw runtime::InvalidRequestError("mesm_tts input produced no synthesizable phonemes");
        apply_level_rule(waveform, assets_->gain_db);
        runtime::TaskResult result;
        result.audio_output =
            runtime::AudioBuffer{static_cast<int>(assets_->sample_rate), 1, std::move(waveform)};
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start));
        return result;
    }

  private:
    runtime::TaskSpec task_;
    std::shared_ptr<const ModelAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::optional<runtime::VoiceCondition> prepared_voice_;
    std::unique_ptr<TextSide> text_side_;
    std::unique_ptr<Decoder> decoder_;
    std::unique_ptr<Vocoder> vocoder_;
    std::unique_ptr<audio::EspeakPhonemizer> phonemizer_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_mesm_tts_loader() {
    runtime::SpecBackedVoiceModelConfig<ModelAssets> config;
    config.family = "mesm_tts";
    config.load_assets = load_assets;
    config.create_session = [](const auto & task, const auto & options, auto assets, auto contract) {
        if (task.task != runtime::VoiceTaskKind::Tts || task.mode != runtime::RunMode::Offline)
            throw runtime::InvalidRequestError("mesm_tts currently supports offline TTS only");
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::mesm_tts