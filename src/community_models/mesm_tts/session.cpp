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

// Offline TTS session: prephonemized sentences through the text side, decoder
// trunk and the harmonic/noise vocoder. One waveform per sentence, concatenated
// in order; the vocoder noise draws from a seeded RNG.
//
// The Phonon voices share the frontend/tokenizer but differ at the decoder and
// vocoder boundary (the carved program takes head + head_scalar + energy + trunk
// and four Gaussian noise streams instead of head + f0 + one uniform noise), and
// the upstream package specifies a per-voice gain plus a soft-knee level rule.
// The inter-sentence join rule is deliberately NOT applied yet: the upstream
// reference (web/pv/flow.mjs) is unavailable and its silence threshold cannot
// be reconstructed, so Phonon sentences concatenate exactly as Heart's.
namespace {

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

}  // namespace
class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
  public:
    Session(runtime::TaskSpec task, const runtime::SessionOptions & options,
            std::shared_ptr<const ModelAssets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "mesm_tts", "mesm-tts");
        // The text side, decoder and vocoder are backend-agnostic ggml graphs;
        // the espeak-ng frontend runs on the CPU regardless of backend.
        text_side_ = std::make_unique<TextSide>(*assets_->weights, execution_context(), false);
        decoder_ = std::make_unique<Decoder>(*assets_->weights, execution_context(), false);
        vocoder_ = std::make_unique<Vocoder>(*assets_->weights, execution_context());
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
        if (request.audio_input)
            throw runtime::InvalidRequestError("mesm_tts does not accept audio input");
        if (!english(runtime::find_option(request.options, {"language"}).value_or("en")))
            throw runtime::InvalidRequestError("mesm_tts currently supports English only");
        // Raw text goes through the reference frontend: sentence splitting,
        // espeak-ng IPA folded into the misaki alphabet, and 510-codepoint
        // chunks that fit the 512-position text side (two pads reserved).
        if (sentences.empty()) {
            if (!request.text_input || request.text_input->text.empty())
                throw runtime::InvalidRequestError("mesm_tts requires text or prephonemized 'phonemes'");
            for (const auto & sentence : split_sentences(request.text_input->text)) {
                const auto folded = fold_espeak_to_mesm(phonemizer_->phonemize(sentence, kMesmEspeakOptions));
                for (auto & chunk : chunk_phonemes(folded, 510)) sentences.push_back(std::move(chunk));
            }
        }
        if (sentences.empty())
            throw runtime::InvalidRequestError("mesm_tts input produced no synthesizable phonemes");
        const float speed = runtime::parse_float_option(request.options, {"speed"}).value_or(1.0F);
        if (!std::isfinite(speed) || speed <= 0.0F)
            throw runtime::InvalidRequestError("mesm_tts speed must be finite and positive");
        const uint32_t seed = runtime::parse_u32_option(request.options, {"seed"}).value_or(runtime::random_u32_seed());

        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> noise_dist(0.0F, 1.0F);
        std::normal_distribution<float> gaussian_dist(0.0F, 1.0F);
        auto draw_gaussian = [&](size_t count) {
            std::vector<float> values(count);
            for (auto & sample : values) sample = gaussian_dist(rng);
            return values;
        };
        std::vector<float> waveform;
        for (const auto & sentence : sentences) {
            std::vector<int32_t> ids;
            try {
                ids = phoneme_ids(sentence, *assets_);
            } catch (const std::invalid_argument &) {
                continue;  // A chunk with no vocabulary symbols adds nothing.
            }
            const TextSideResult text = text_side_->run(TextSideInput{ids, speed});
            std::vector<float> sentence_waveform;
            if (assets_->phonon) {
                // Phonon: the content path consumes the token-level features and
                // the regulator's frame index + timing channels; the carved
                // vocoder takes the trunk boundary plus four Gaussian streams.
                const DecoderResult decoded = decoder_->run(DecoderInput{
                    text.features, text.hidden, text.hidden_pre, {}, text.frame_index, text.timing,
                    text.frames});
                const int64_t frames = decoded.frames;
                const int64_t stft = 4 * frames + 1;
                VocoderInput vocoder_input;
                vocoder_input.frames = frames;
                vocoder_input.tensors = {
                    VocoderTensor{"head", std::move(decoded.head)},
                    VocoderTensor{"head_scalar", std::move(decoded.head_scalar)},
                    VocoderTensor{"energy", std::move(decoded.energy)},
                    VocoderTensor{"trunk", std::move(decoded.trunk)},
                    VocoderTensor{"noise_content", draw_gaussian(static_cast<size_t>(2) * 2 * 38 * (8 * frames + 1))},
                    VocoderTensor{"noise_sample", draw_gaussian(static_cast<size_t>(600) * frames)},
                    VocoderTensor{"noise_band76", draw_gaussian(static_cast<size_t>(2) * 76 * stft)},
                    VocoderTensor{"noise_band75", draw_gaussian(static_cast<size_t>(2) * 75 * stft)},
                };
                const VocoderResult vocoded = vocoder_->run(std::move(vocoder_input));
                sentence_waveform = std::move(vocoded.waveform);
                apply_level_rule(sentence_waveform, assets_->gain_db);
            } else {
                const DecoderResult decoded = decoder_->run(DecoderInput{
                    text.features, text.hidden, text.hidden_pre, text.durations, {}, {}, text.frames});
                const int64_t frames = decoded.frames;
                std::vector<float> noise(static_cast<size_t>(2) * 75 * (4 * frames + 1));
                for (auto & sample : noise) sample = noise_dist(rng);
                VocoderInput vocoder_input;
                vocoder_input.frames = frames;
                vocoder_input.tensors = {
                    VocoderTensor{"head", std::move(decoded.head)},
                    VocoderTensor{"f0", std::move(decoded.f0)},
                    VocoderTensor{"noise", std::move(noise)},
                };
                const VocoderResult vocoded = vocoder_->run(std::move(vocoder_input));
                sentence_waveform = std::move(vocoded.waveform);
            }
            waveform.insert(waveform.end(), sentence_waveform.begin(), sentence_waveform.end());
        }
        if (waveform.empty())
            throw runtime::InvalidRequestError("mesm_tts input produced no synthesizable phonemes");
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