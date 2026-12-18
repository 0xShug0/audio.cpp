#include "engine/community_models/gigaedge_tts/session.h"

#include "engine/community_models/gigaedge_tts/acoustic.h"
#include "engine/community_models/gigaedge_tts/assets.h"
#include "engine/community_models/gigaedge_tts/frontend.h"
#include "engine/community_models/gigaedge_tts/sdk/acoustic/prosody.h"
#include "engine/community_models/gigaedge_tts/sdk/acoustic/voice_config.h"
#include "engine/community_models/gigaedge_tts/sdk/utf8.h"
#include "engine/community_models/gigaedge_tts/text_models.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/streaming_tts_session.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace engine::models::gigaedge_tts {
namespace {

namespace vits = sdk::vits;
constexpr const char * kFamily = "gigaedge_tts";
constexpr size_t kMaxSymbols = 800;
constexpr int64_t kSilenceChunkMs = 200;

struct Request {
    int64_t speaker = 0;
    float speed = 1.0F;
    float gain_db = 0.0F;
    float noise_scale = 0.0F;
    float noise_scale_w = 0.0F;
    uint32_t seed = 1234;
};

std::string session_option(const runtime::SessionOptions & options, const std::string & key) {
    for (const auto & name : {std::string(kFamily) + "." + key, key}) {
        const auto found = options.options.find(name);
        if (found != options.options.end()) {
            return found->second;
        }
    }
    return {};
}

class GigaEdgeTtsSession final : public runtime::RuntimeSessionBase,
                                 public runtime::IOfflineVoiceTaskSession,
                                 public runtime::StreamingTtsSessionBase {
public:
    GigaEdgeTtsSession(runtime::TaskSpec task, const runtime::SessionOptions & options,
                       std::shared_ptr<const GigaEdgeTtsAssets> assets,
                       std::shared_ptr<const engine::model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        if (task_.task != runtime::VoiceTaskKind::Tts) {
            throw std::runtime_error("GigaEdge TTS only supports TTS");
        }
        // GGUFs converted before conv1d_direct became a session option embed a contract without it; the session parses
        // its value below.
        auto validation_options = options;
        if (contract_->session_option_keys.count("gigaedge_tts.conv1d_direct") == 0) {
            validation_options.options.erase("gigaedge_tts.conv1d_direct");
        }
        runtime::validate_spec_backed_session_options(validation_options, *contract_, kFamily, "GigaEdge TTS");
        auto conv1d_direct = modules::conv1d_direct::Policy::Auto;
        if (const auto value = session_option(options, "conv1d_direct"); !value.empty()) {
            try {
                conv1d_direct = modules::conv1d_direct::parse_policy(value);
            } catch (const std::invalid_argument &) {
                throw engine::runtime::InvalidRequestError("gigaedge_tts.conv1d_direct must be auto, off, scalar, avx2 or avx512 (got '" +
                                         value + "')");
            }
        }
        acoustic_ = std::make_unique<GigaEdgeAcoustic>(assets_, options.backend, conv1d_direct);
        text_models_ = std::make_unique<GigaEdgeTextModels>(assets_, options.backend);
        const auto homographs = session_option(options, "homographs");
        frontend_options_.homograph_models = homographs.empty() || homographs == "model";
        frontend_options_.text_data_path = session_option(options, "text_data_path");
        frontend_options_.models = text_models_->files();
        frontend_options_.make_model = [models = text_models_.get()](const std::string & name) {
            return models->make(name);
        };
    }

    std::string family() const override { return kFamily; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest &) override { mark_prepared(); }

    runtime::TaskResult run(const runtime::TaskRequest & request) override { return synthesize(request, false); }

private:
    runtime::TaskResult generate_stream(const runtime::TaskRequest & request) override {
        return synthesize(request, true);
    }
    void reset_stream_state() override { acoustic_->reset(); }

    Request parse(const runtime::TaskRequest & request) const {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "GigaEdge TTS");
        Request out;
        const auto & voice = assets_->voice;
        out.noise_scale = voice.noise_scale;
        out.noise_scale_w = voice.noise_scale_w;
        auto voice_id = runtime::find_option(request.options, {"voice_id"}).value_or(assets_->default_voice);
        if (request.voice && request.voice->speaker && request.voice->speaker->cached_voice_id &&
            !request.voice->speaker->cached_voice_id->empty()) {
            voice_id = *request.voice->speaker->cached_voice_id;
        }
        const auto found = std::find_if(assets_->voices.begin(), assets_->voices.end(),
                                        [&](const auto & item) { return item.first == voice_id; });
        if (found == assets_->voices.end()) {
            throw runtime::InvalidRequestError("GigaEdge TTS: unknown voice " + voice_id + " (voice_1, voice_2)");
        }
        out.speaker = found->second;
        if (const auto value = runtime::parse_positive_finite_float_option(request.options, {"speed"})) {
            out.speed = *value;
        }
        if (request.voice && request.voice->style && request.voice->style->speaking_rate) {
            out.speed = *request.voice->style->speaking_rate;
        }
        if (out.speed < 0.25F || out.speed > 4.0F) {
            throw runtime::InvalidRequestError("GigaEdge TTS speed must be in [0.25, 4]");
        }
        if (const auto value = runtime::parse_finite_float_option(request.options, {"gain_db"})) {
            out.gain_db = *value;
        }
        if (const auto value = runtime::parse_finite_float_option(request.options, {"noise_scale"})) {
            out.noise_scale = *value;
        }
        if (const auto value = runtime::parse_finite_float_option(request.options, {"noise_scale_w"})) {
            out.noise_scale_w = *value;
        }
        if (const auto value = runtime::parse_u32_option(request.options, {"seed"})) {
            out.seed = *value;
        }
        return out;
    }

    const GigaEdgeFrontend & frontend(float speed, int sentence_pause_ms) {
        if (!frontend_ || frontend_speed_ != speed || frontend_pause_ != sentence_pause_ms) {
            auto options = frontend_options_;
            options.speed = speed;
            options.sentence_pause_ms = sentence_pause_ms;
            frontend_ = std::make_unique<GigaEdgeFrontend>(*assets_, options);
            frontend_speed_ = speed;
            frontend_pause_ = sentence_pause_ms;
            debug::trace_log_scalar("gigaedge_tts.share_alike_dictionaries", frontend_->has_share_alike_dictionaries());
            if (debug::trace_log_enabled()) {
                frontend_->set_homograph_log([](const std::string & line) {
                    debug::trace_log_scalar("gigaedge_tts.homograph", line);
                });
            }
        }
        return *frontend_;
    }

    runtime::TaskResult synthesize(const runtime::TaskRequest & request, bool streaming) {
        require_prepared("GigaEdge TTS run");
        if (!request.text_input || request.text_input->text.empty()) {
            throw runtime::InvalidRequestError("GigaEdge TTS requires text input");
        }
        const auto start = std::chrono::steady_clock::now();
        const auto options = parse(request);
        int sentence_pause_ms = 500;
        if (const auto value = runtime::parse_i64_option(request.options, {"sentence_pause_ms"})) {
            sentence_pause_ms = static_cast<int>(std::clamp<int64_t>(*value, 0, 5000));
        }
        const auto & front = frontend(options.speed, sentence_pause_ms);
        const auto & voice = front.voice();
        const int64_t rate = voice.sample_rate;
        const float gain = std::pow(10.0F, (voice.gain_db - 20.0F + options.gain_db) / 20.0F);
        const float letter_scale = voice.length_scale / options.speed;
        const float other_scale = 1.0F / options.speed;

        runtime::AudioBuffer merged{static_cast<int>(rate), 1, {}};
        auto emit = [&](std::vector<float> samples) {
            if (samples.empty()) {
                return;
            }
            if (streaming && stream_event_sink()) {
                runtime::StreamEvent event;
                event.audio_output = runtime::AudioBuffer{static_cast<int>(rate), 1, samples};
                stream_event_sink()(event);
            }
            merged.samples.insert(merged.samples.end(), samples.begin(), samples.end());
        };
        const auto normalize_start = std::chrono::steady_clock::now();
        const auto sentences = front.normalize(request.text_input->text);
        debug::timing_log_scalar("gigaedge_tts.normalize_ms", debug::elapsed_ms(normalize_start));
        int pause_ms = 0;
        uint32_t seed = options.seed;
        double frontend_ms = 0, bert_ms = 0, text_ms = 0, prior_ms = 0, wave_ms = 0;
        auto lap = [](std::chrono::steady_clock::time_point & from) {
            const auto now = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(now - from).count();
            from = now;
            return ms;
        };
        for (const auto & sentence : sentences) {
            auto at = std::chrono::steady_clock::now();
            const auto prepared = front.prepare(sentence.text);
            if (debug::trace_log_enabled()) {
                debug::trace_log_scalar("gigaedge_tts.normalized", sentence.text);
                debug::trace_log_scalar("gigaedge_tts.stressed", prepared.stressed);
            }
            auto symbols = vits::EncodeText(prepared.sentence.marked, voice, kMaxSymbols);
            bool letters = false;
            for (size_t i = voice.blank_intersperse ? 1 : 0; i < symbols.size(); i += voice.blank_intersperse ? 2 : 1) {
                letters = letters || vits::IsLetter(voice.alphabet[static_cast<size_t>(symbols[i])]);
            }
            if (!letters) {
                continue;
            }
            const auto tokens = front.wordpiece().Tokenize(prepared.sentence.plain);
            if (tokens.empty()) {
                continue;
            }
            std::vector<int32_t> ids;
            for (const auto & token : tokens) {
                ids.push_back(static_cast<int32_t>(token.id));
            }
            const auto T = static_cast<int64_t>(ids.size());
            frontend_ms += lap(at);
            const auto bert = acoustic_->bert(ids);
            const auto paused = prepared.sentence.words.size() < 2
                ? prepared.sentence
                : front.add_pauses(prepared.sentence, tokens, acoustic_->pause_logits(bert, T));
            bert_ms += lap(at);
            symbols = vits::EncodeText(paused.marked, voice, kMaxSymbols);
            if (debug::trace_log_enabled()) {
                debug::trace_log_scalar("gigaedge_tts.marked", paused.marked);
            }
            std::vector<int32_t> symbol_ids(symbols.begin(), symbols.end());
            const auto text = acoustic_->text_qf0(symbol_ids, bert, T, options.speaker);
            const auto labels64 = vits::MakeProsodyLabels(paused, tokens, text.qf0.data(),
                                                          {1, static_cast<int>(T), 6, 5}, voice, front.question_rules());
            std::vector<int32_t> labels(labels64.begin(), labels64.end());
            text_ms += lap(at);
            std::vector<float> length_scale;
            length_scale.reserve(symbols.size());
            for (const auto id : symbols) {
                length_scale.push_back(vits::IsLetter(voice.alphabet[static_cast<size_t>(id)]) ? letter_scale
                                                                                                : other_scale);
            }
            const auto prior = acoustic_->full_text(text.text_emb, labels, bert, T, options.speaker, length_scale,
                                                    options.noise_scale_w, seed++);
            prior_ms += lap(at);
            acoustic_->start(prior, options.speaker, options.noise_scale, seed++, gain);
            if (acoustic_->finished()) {
                continue;
            }
            auto first = acoustic_->next_chunk();
            for (int64_t left = pause_ms * rate / 1000; left > 0;) {
                const auto count = std::min<int64_t>(left, kSilenceChunkMs * rate / 1000);
                emit(std::vector<float>(static_cast<size_t>(count), 0.0F));
                left -= count;
            }
            pause_ms = sentence.pause_after_ms;
            emit(std::move(first));
            while (!acoustic_->finished()) {
                emit(acoustic_->next_chunk());
            }
            wave_ms += lap(at);
        }
        debug::timing_log_scalar("gigaedge_tts.frontend_ms", frontend_ms);
        debug::timing_log_scalar("gigaedge_tts.bert_pause_ms", bert_ms);
        debug::timing_log_scalar("gigaedge_tts.text_encoder_ms", text_ms);
        debug::timing_log_scalar("gigaedge_tts.prior_ms", prior_ms);
        debug::timing_log_scalar("gigaedge_tts.flow_decoder_ms", wave_ms);
        if (merged.samples.empty()) {
            throw runtime::InvalidRequestError("GigaEdge TTS: the text has nothing to speak");
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start));
        runtime::TaskResult result;
        result.audio_output = std::move(merged);
        return result;
    }

    runtime::TaskSpec task_;
    std::shared_ptr<const GigaEdgeTtsAssets> assets_;
    std::shared_ptr<const engine::model_spec::ModelContract> contract_;
    std::unique_ptr<GigaEdgeAcoustic> acoustic_;
    std::unique_ptr<GigaEdgeTextModels> text_models_;
    FrontendOptions frontend_options_;
    std::unique_ptr<GigaEdgeFrontend> frontend_;
    float frontend_speed_ = 0.0F;
    int frontend_pause_ = -1;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_gigaedge_tts_loader() {
    runtime::SpecBackedVoiceModelConfig<GigaEdgeTtsAssets> config;
    config.family = kFamily;
    config.load_assets = load_gigaedge_tts_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const GigaEdgeTtsAssets> assets,
                               std::shared_ptr<const engine::model_spec::ModelContract> contract) {
        return std::make_unique<GigaEdgeTtsSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::gigaedge_tts
