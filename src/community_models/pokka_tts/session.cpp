#include "engine/community_models/pokka_tts/session.h"

#include "engine/community_models/pokka_tts/pipeline.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/text/chunking.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <deque>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace engine::community_models::pokka_tts {
namespace {

constexpr const char * kFamily = "pokka_tts";
constexpr const char * kModelName = "Pokka TTS";
constexpr int64_t kDefaultChunkSize = 240;

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    Session(const runtime::TaskSpec & task, const runtime::SessionOptions & options,
            std::shared_ptr<const PokkaAssets> assets, std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, kFamily, kModelName);
        pipeline_ = std::make_unique<Pipeline>(assets_, execution_context(),
            assets::parse_tensor_storage_type(
                runtime::find_option(options.options, {"pokka_tts.weight_type"}).value_or("native")));
    }

    std::string family() const override { return kFamily; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest &) override { mark_prepared(); }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("pokka_tts run");
        const auto started = std::chrono::steady_clock::now();
        try {
            runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, kModelName);
        } catch (const std::runtime_error & error) {
            throw runtime::InvalidRequestError(error.what());
        }
        if (!request.text_input || request.text_input->text.empty())
            throw runtime::InvalidRequestError("pokka_tts requires text input");
        if (request.audio_input || (request.voice && request.voice->speaker && request.voice->speaker->audio))
            throw runtime::InvalidRequestError("pokka_tts does not support voice cloning yet; use a built-in voice_id");

        const auto & defaults = assets_->defaults;
        std::string language = runtime::find_option(request.options, {"language"}).value_or("");
        if (language.empty()) language = request.text_input->language;
        if (language.empty()) language = "en";
        std::string key = language;
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        std::replace(key.begin(), key.end(), '_', '-');
        // An explicit variety adds its token, as upstream's --variety does.
        std::string variety;
        if (key == "en-us") variety = "en-US";
        else if (key == "en-gb") variety = "en-GB";
        else if (key == "en-au") variety = "en-AU";
        else if (key != "en")
            throw runtime::InvalidRequestError("pokka_tts supports language en, en-US, en-GB or en-AU; got '" + language + "'");
        std::string voice_id;
        if (request.voice && request.voice->speaker && request.voice->speaker->cached_voice_id)
            voice_id = *request.voice->speaker->cached_voice_id;
        else if (const auto value = runtime::find_option(request.options, {"voice_id"}))
            voice_id = *value;
        if (voice_id.empty()) {
            const auto found = assets_->default_voice_by_variety.find(variety);
            voice_id = found != assets_->default_voice_by_variety.end() ? found->second : assets_->default_voice;
        }
        const auto & voice = conditioning(voice_id);

        GenerationOptions options;
        options.temperature = runtime::parse_finite_float_option(request.options, {"temperature"}).value_or(defaults.temperature);
        options.eos_threshold = runtime::parse_finite_float_option(request.options, {"eos_threshold"}).value_or(defaults.eos_threshold);
        options.min_frames_before_eos = defaults.min_steps_before_eos;
        options.frames_after_eos = runtime::parse_i64_option(request.options, {"frames_after_eos"}).value_or(defaults.steps_after_eos);
        options.max_frames = runtime::parse_i64_option(request.options, {"max_frames"}).value_or(0);
        const uint32_t seed = runtime::parse_u32_option(request.options, {"seed"}).value_or(defaults.seed);
        if (options.temperature < 0.0F || options.frames_after_eos < 0 || options.max_frames < 0)
            throw runtime::InvalidRequestError("pokka_tts requires temperature >= 0, frames_after_eos >= 0 and max_frames >= 0");

        const int64_t chunk_size = text::parse_text_chunk_size_override(request.options).value_or(kDefaultChunkSize);
        const auto chunk_mode = text::parse_text_chunk_mode_override(request.options).value_or(text::TextChunkMode::Default);
        const auto chunks = encode_chunks(request.text_input->text, variety, chunk_size, chunk_mode);
        if (chunks.empty()) throw runtime::InvalidRequestError("pokka_tts input produced no tokens");

        const auto rate = static_cast<int>(assets_->vocos.sample_rate);
        const auto pause = static_cast<size_t>(std::lround(defaults.chunk_pause_seconds * static_cast<float>(rate)));
        std::vector<float> waveform;
        for (size_t i = 0; i < chunks.size(); ++i) {
            const auto audio = pipeline_->synthesize(chunks[i], voice, options, seed + static_cast<uint32_t>(i));
            waveform.insert(waveform.end(), audio.begin(), audio.end());
            if (i + 1 < chunks.size()) waveform.insert(waveform.end(), pause, 0.0F);
        }
        runtime::TaskResult result;
        result.audio_output = runtime::AudioBuffer{rate, 1, std::move(waveform)};
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return result;
    }

private:
    // Speaker prefix rows, prepared on first use and kept for later chunks and requests.
    const VoiceConditioning & conditioning(const std::string & voice_id) {
        if (const auto found = voices_.find(voice_id); found != voices_.end()) return found->second;
        std::vector<float> latents;
        try {
            latents = assets_->voice_latents(voice_id);
        } catch (const std::invalid_argument & error) {
            throw runtime::InvalidRequestError(error.what());
        }
        return voices_.emplace(voice_id, pipeline_->flow_lm().prepare_voice(latents)).first->second;
    }

    // Framework chunks, re-split until each encodes within upstream's 280-token chunk budget.
    std::vector<std::vector<int32_t>> encode_chunks(const std::string & text, const std::string & variety,
                                                    int64_t chunk_size, text::TextChunkMode mode) const {
        const auto & frontend = pipeline_->frontend();
        const auto limit = static_cast<size_t>(assets_->defaults.max_tokens_per_chunk);
        std::deque<std::pair<std::string, int64_t>> pending;
        for (auto & chunk : text::split_text_chunks(text, chunk_size, mode)) pending.emplace_back(std::move(chunk), chunk_size);
        std::vector<std::vector<int32_t>> out;
        while (!pending.empty()) {
            auto [chunk, budget] = std::move(pending.front());
            pending.pop_front();
            auto tokens = frontend.encode(frontend.normalize(chunk), variety);
            if (tokens.size() <= 1 + (variety.empty() ? 0 : 1)) continue;
            if (tokens.size() > limit && budget > 16) {
                auto parts = text::split_text_chunks(chunk, budget / 2, mode);
                if (parts.size() > 1) {
                    for (auto it = parts.rbegin(); it != parts.rend(); ++it) pending.emplace_front(std::move(*it), budget / 2);
                    continue;
                }
            }
            out.push_back(std::move(tokens));
        }
        return out;
    }

    runtime::TaskSpec task_;
    std::shared_ptr<const PokkaAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<Pipeline> pipeline_;
    std::unordered_map<std::string, VoiceConditioning> voices_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_pokka_tts_loader() {
    runtime::SpecBackedVoiceModelConfig<PokkaAssets> config;
    config.family = kFamily;
    config.load_assets = load_pokka_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const PokkaAssets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        if (task.task != runtime::VoiceTaskKind::Tts || task.mode != runtime::RunMode::Offline)
            throw runtime::InvalidRequestError("pokka_tts supports offline TTS only");
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::pokka_tts
