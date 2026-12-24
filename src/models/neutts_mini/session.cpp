#include "engine/models/neutts_mini/session.h"
#include "engine/models/neutts_mini/generator.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/runtime/cache_slots.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/streaming_tts_session.h"
#include "engine/framework/text/chunking.h"
#include "engine/framework/text/language.h"
#include <cmath>

namespace engine::models::neutts_mini {

namespace {
class Session final : public runtime::RuntimeSessionBase,
                      public runtime::IOfflineVoiceTaskSession,
                      public runtime::StreamingTtsSessionBase {
public:
    Session(runtime::TaskSpec task, const runtime::SessionOptions & options, std::shared_ptr<const Model> model,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), model_(std::move(model)), contract_(std::move(contract)),
          generator_(execution_context(), *model_->backbone, *model_->space),
          decoder_(execution_context(), *model_->decoder, *model_->space) {
        runtime::validate_spec_backed_session_options(options, *contract_, family(), "NeuTTS Mini");
        const auto slots = runtime::parse_i64_option(options.options, {"neutts_mini.voice_cache_slots"}).value_or(4);
        if (slots < 0)
            throw std::runtime_error("NeuTTS Mini voice_cache_slots must be non-negative");
        voices_.set_capacity(slots);
    }

    std::string family() const override { return "neutts_mini"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }

    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_,
                                                      "NeuTTS Mini");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        if (task_.mode != runtime::RunMode::Offline)
            throw std::runtime_error("NeuTTS Mini run requires offline mode");
        return synthesize(request, {});
    }

private:
    void reset_stream_state() override { decoder_.reset(); }
    runtime::TaskResult generate_stream(const runtime::TaskRequest & request) override {
        return synthesize(request, stream_event_sink());
    }

    runtime::TaskResult synthesize(const runtime::TaskRequest & request, const runtime::StreamEventCallback & sink) {
        require_prepared("NeuTTS Mini synthesis");
        const auto begin = std::chrono::steady_clock::now();
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_,
                                                      "NeuTTS Mini");
        if (!request.text_input)
            throw runtime::InvalidRequestError("NeuTTS Mini requires text");
        auto language = text::language_key(
            runtime::find_option(request.options, {"language"}).value_or(request.text_input->language));
        auto id = runtime::find_option(request.options, {"voice_id"}).value_or("");
        if (request.voice && request.voice->speaker && request.voice->speaker->cached_voice_id)
            id = *request.voice->speaker->cached_voice_id;
        if (language == "auto")
            language.clear();
        const auto * recording = request.audio_input ? &*request.audio_input : nullptr;
        if (request.voice && request.voice->speaker && request.voice->speaker->audio)
            recording = &*request.voice->speaker->audio;
        Speaker cloned;
        const Speaker * selected_voice;
        if (recording) {
            if (language.empty())
                language = "en";
            cloned.language = language;
            cloned.transcript = pronunciation_.normalize(
                model_->resources, language, runtime::find_option(request.options, {"reference_text"}).value_or(""));
            const auto text = model_->vocabulary->reference(language, cloned.transcript);
            const auto mono = audio::convert_interleaved_audio_to_mono_torchaudio_sinc_hann_resampled(
                recording->samples, recording->sample_rate, recording->channels, 24000);
            if (!encoder_)
                encoder_ = std::make_unique<VoiceEncoder>(execution_context(),
                                                          *model_->resources.open_tensor_source("encoder"));
            cloned.prompt = generator_.align(text, encoder_->encode(prepare_reference(mono)));
            selected_voice = &cloned;
        } else {
            if (task_.task == runtime::VoiceTaskKind::VoiceCloning)
                throw runtime::InvalidRequestError("NeuTTS Mini cloning requires reference audio");
            if (id.empty()) {
                static const std::unordered_map<std::string, std::string> defaults{
                    {"en", "amelia"}, {"de", "jonas"}, {"es", "lucia"},  {"fr", "camille"}, {"ja", "haruka"},
                    {"zh", "wei"},    {"ko", "minji"}, {"it", "giulia"}, {"pt", "rafael"}};
                const auto selected = defaults.find(language.empty() ? "en" : language);
                if (selected == defaults.end())
                    throw runtime::InvalidRequestError("Unsupported NeuTTS Mini language");
                id = selected->second;
            }
            const auto speaker = model_->speakers.find(id);
            if (speaker == model_->speakers.end())
                throw runtime::InvalidRequestError("Unknown NeuTTS Mini voice " + id);
            selected_voice = &speaker->second;
        }
        const auto & voice = *selected_voice;
        if (language.empty())
            language = voice.language;
        const auto transcript = recording ? voice.transcript
                                          : pronunciation_.normalize(model_->resources, voice.language, voice.transcript);
        const auto size = text::parse_text_chunk_size_override(request.options).value_or(240);
        const auto mode = text::parse_text_chunk_mode_override(request.options).value_or(text::TextChunkMode::Default);
        const auto chunks = runtime::chunk_text_request(request, size, mode);
        const auto seed = runtime::parse_u32_option(request.options, {"seed"}).value_or(runtime::random_u64_seed());
        runtime::TaskResult result;
        result.audio_output = runtime::AudioBuffer{24000, 1, {}};
        // Cloned references can reuse addresses. Only frame-dependent state is shared.
        VoiceState fresh;
        auto * cached = voices_.find(voice.prompt.frames);
        debug::trace_log_scalar("neutts_mini.voice_cache.hit", cached != nullptr);
        if (!cached)
            fresh.conditioning = model_->space->encode(voice.prompt.frames);
        for (size_t i = 0; i < chunks.size(); ++i) {
            const auto target = pronunciation_.normalize(model_->resources, language, chunks[i].text_input->text);
            const auto prompt = model_->vocabulary->encode(language, transcript, target);
            render(prompt, voice.prompt, cached ? *cached : fresh, uint64_t(seed) + i, sink, result);
        }
        if (!cached && voices_.capacity())
            voices_.put(voice.prompt.frames, std::move(fresh));
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(begin));
        return result;
    }

    struct VoiceState {
        std::vector<float> conditioning;
        Decoder::History history;
    };

    void render(const Prompt & prompt, const VoicePrompt & voice, VoiceState & state, uint64_t seed,
                const runtime::StreamEventCallback & sink, runtime::TaskResult & result) {
        auto & samples = result.audio_output->samples;
        const int64_t origin = samples.size();
        decoder_.prime(voice.frames, state.history);
        std::vector<float> pending;
        pending.reserve(96 * Decoder::block_frames);
        // Match upstream: emit the first frame promptly, then grow decoder
        // chunks to amortize graph execution without changing causal state.
        int chunk_frames = sink ? 1 : Decoder::block_frames;
        int64_t trim = 0, decoded = 0;
        auto flush = [&] {
            if (pending.empty())
                return;
            const int frames = pending.size() / 96;
            std::vector<float> pcm(frames * 1920);
            decoder_.decode_generated(pending.data(), pcm.data(), frames);
            pending.clear();
            // Even the discarded lead-in must advance the causal decoder.
            const auto skip = std::clamp<int64_t>(trim - decoded, 0, pcm.size());
            decoded += pcm.size();
            samples.insert(samples.end(), pcm.begin() + skip, pcm.end());
            if (sink && skip < static_cast<int64_t>(pcm.size())) {
                runtime::StreamEvent event;
                pcm.erase(pcm.begin(), pcm.begin() + skip);
                event.audio_output = runtime::AudioBuffer{24000, 1, std::move(pcm)};
                sink(event);
            }
        };
        const auto times = generator_.generate(prompt, voice.events, state.conditioning, seed, [&](const float * frame, int leading_ticks) {
            trim = leading_ticks * 480;
            pending.insert(pending.end(), frame, frame + 96);
            if (sink && pending.size() == static_cast<size_t>(96 * chunk_frames)) {
                flush();
                if (samples.size() > static_cast<size_t>(origin))
                    chunk_frames = std::min(2 * chunk_frames, Decoder::block_frames);
            }
        });
        flush();
        if (times.size() != prompt.words.size() || samples.size() == static_cast<size_t>(origin))
            throw runtime::InvalidRequestError("NeuTTS Mini reached its frame limit. Reduce text_chunk_size.");
        const auto position = [&](double time) -> int64_t { return origin + std::llround(time * 24000) - trim; };
        for (size_t i = 0; i < times.size(); ++i)
            result.word_timestamps.push_back({{position(times[i].first), position(times[i].second)}, prompt.words[i]});
    }
    runtime::TaskSpec task_;
    std::shared_ptr<const Model> model_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    runtime::CacheSlots<std::vector<float>, VoiceState> voices_;
    Pronunciation pronunciation_;
    Generator generator_;
    Decoder decoder_;
    std::unique_ptr<VoiceEncoder> encoder_;
};
} // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_neutts_mini_loader() {
    runtime::SpecBackedVoiceModelConfig<Model> config;
    config.family = "neutts_mini";
    config.load_assets = [](const auto & path) { return std::make_shared<Model>(path); };
    config.create_session = [](const auto & task, const auto & options, auto model, auto contract) {
        return std::make_unique<Session>(task, options, std::move(model), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

} // namespace engine::models::neutts_mini
