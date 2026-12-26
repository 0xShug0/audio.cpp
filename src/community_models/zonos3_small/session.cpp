#include "engine/community_models/zonos3_small/session.h"

#include "engine/community_models/zonos3/shared/codec_decoder.h"
#include "engine/community_models/zonos3/shared/npy.h"
#include "engine/community_models/zonos3/shared/textnorm.h"
#include "engine/community_models/zonos3_small/backbone.h"
#include "engine/community_models/zonos3_small/prompt.h"
#include "engine/community_models/zonos3_small/refcomp.h"
#include "engine/community_models/zonos3_small/sampler.h"
#include "engine/community_models/zonos3_small/wave_encoder.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/moe_options.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/streaming_audio.h"
#include "engine/framework/text/chunking.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace engine::models::zonos3::small {
namespace {

namespace json = engine::io::json;

constexpr int kSampleRate = 44100;
constexpr int kFrameRate = 15;
constexpr double kReferenceMinSeconds = 1.0;
constexpr double kReferenceMaxSeconds = 240.0;
constexpr int kReferenceMaxFrames = static_cast<int>(kReferenceMaxSeconds) * kFrameRate;
constexpr double kTranscribeWindowSeconds = 300.0;
// Translation takes a clip in one prompt (Engine.translate); 600 s windows bound the wave encoder's memory.
constexpr double kTranslateWindowSeconds = 600.0;

using Options = std::unordered_map<std::string, std::string>;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point since) {
    return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}

// Parser exceptions are client errors.
template <typename Fn>
auto client(Fn && fn) -> decltype(fn()) {
    try {
        return fn();
    } catch (const runtime::InvalidRequestError &) {
        throw;
    } catch (const std::exception & error) {
        throw runtime::InvalidRequestError(error.what());
    }
}

bool bool_option(const Options & options, std::string_view key, bool fallback) {
    const auto value = runtime::find_option(options, {key});
    return value ? client([&] { return runtime::parse_bool_option(*value, key); }) : fallback;
}

float float_option(const Options & options, std::string_view key, float fallback, float min,
                   float max = std::numeric_limits<float>::infinity()) {
    const float value = client([&] { return runtime::parse_finite_float_option(options, {key}); }).value_or(fallback);
    if (value < min || value > max) {
        std::ostringstream bounds;
        bounds << "zonos3_small " << key << " must be ";
        if (std::isinf(max)) bounds << ">= " << min;
        else bounds << "between " << min << " and " << max;
        throw runtime::InvalidRequestError(bounds.str());
    }
    return value;
}

int int_option(const Options & options, std::string_view key, int fallback, int min, int max = std::numeric_limits<int>::max()) {
    const auto parsed = client([&] { return runtime::parse_int_option(options, {key}); });
    const int value = parsed.value_or(fallback);
    if (value < min || value > max) {
        throw runtime::InvalidRequestError("zonos3_small " + std::string(key) + " must be " +
                                           (max == std::numeric_limits<int>::max() ? ">= " + std::to_string(min)
                                               : "between " + std::to_string(min) + " and " + std::to_string(max)));
    }
    return value;
}

std::string string_option(const Options & options, std::string_view key) {
    return runtime::find_option(options, {key}).value_or("");
}

uint64_t fnv1a(uint64_t hash, const void * data, size_t bytes) {
    const auto * p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < bytes; ++i) {
        hash ^= p[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

// Mono 44.1 kHz audio.
std::vector<float> mono_44k(const runtime::AudioBuffer & audio, const char * what) {
    if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty()) {
        throw runtime::InvalidRequestError(std::string("zonos3_small ") + what + " is empty");
    }
    auto mono = audio.channels == 1 ? audio.samples : audio::mixdown_interleaved_to_mono_average(audio.samples, audio.channels);
    if (audio.sample_rate != kSampleRate) mono = audio::resample_mono_torchaudio_sinc_hann(mono, audio.sample_rate, kSampleRate);
    return mono;
}

// engine._split_windows: windows of at most `seconds`, each cut at the lowest-energy 0.5 s of its last 30 s.
std::vector<std::pair<size_t, size_t>> split_windows(const std::vector<float> & wave, double seconds) {
    const size_t n = wave.size();
    const auto window = static_cast<size_t>(seconds * kSampleRate);
    const size_t tail = 30 * kSampleRate;
    const size_t hop = kSampleRate / 2;
    std::vector<std::pair<size_t, size_t>> out;
    size_t a = 0;
    while (n - a > window) {
        const size_t lo = a + window - tail;
        size_t best = 0;
        double best_energy = std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < tail / hop; ++k) {
            double energy = 0.0;
            for (size_t i = 0; i < hop; ++i) {
                const double x = wave[lo + k * hop + i];
                energy += x * x;
            }
            if (energy < best_energy) {
                best_energy = energy;
                best = k;
            }
        }
        const size_t cut = lo + best * hop + hop / 2;
        out.emplace_back(a, cut);
        a = cut;
    }
    out.emplace_back(a, n);
    return out;
}

Sampling sampling_options(const Options & options, const Sampling & defaults) {
    Sampling s = defaults;
    s.temperature = float_option(options, "temperature", defaults.temperature, 0.0f);
    s.top_k = int_option(options, "top_k", defaults.top_k, 0);
    s.top_p = float_option(options, "top_p", defaults.top_p, 0.0f, 1.0f);
    s.repetition_penalty = float_option(options, "repetition_penalty", defaults.repetition_penalty, 1.0f);
    return s;
}

Head head_for(Mode mode) {
    switch (mode) {
    case Mode::Audio: return Head::Audio;
    case Mode::Text: return Head::Text;
    case Mode::Done: break;
    }
    return Head::None;
}

}  // namespace

// One prompt run through the backbone: prefill with the reference rows, then sample / feed until the program ends.
struct Session::Generation {
    std::string finish_reason;
    int prompt_rows = 0;
    int sampled_rows = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
};

Session::Session(runtime::TaskSpec task, const runtime::SessionOptions & options, std::shared_ptr<const Assets> assets,
                 std::shared_ptr<const engine::model_spec::ModelContract> contract)
    : runtime::RuntimeSessionBase(options),
      task_(task),
      assets_(std::move(assets)),
      contract_(std::move(contract)),
      tokenizer_(assets_->tokenizer_json) {
    if (task.task != runtime::VoiceTaskKind::Tts && task.task != runtime::VoiceTaskKind::VoiceCloning &&
        task.task != runtime::VoiceTaskKind::Asr) {
        throw std::runtime_error("ZONOS3-Small supports TTS, voice cloning and ASR");
    }
    if (task.task == runtime::VoiceTaskKind::Asr && task.mode == runtime::RunMode::Streaming) {
        throw std::runtime_error("ZONOS3-Small transcribes offline only");
    }
    const auto & session = options.options;
    const auto & hp = assets_->hparams;
    BackboneOptions backbone;
    backbone.moe = runtime::resolve_moe_options(session, "zonos3_small", backbone.moe,
                                                static_cast<size_t>(hp.n_layer - hp.moe_start_layer));
    if (const auto value = runtime::find_option(session, {"zonos3_small.reuse_prefill"})) {
        backbone.reuse_prefill = runtime::parse_bool_option(*value, "zonos3_small.reuse_prefill") &&
                                 task.task == runtime::VoiceTaskKind::VoiceCloning;
    }
    const auto slots = runtime::parse_i64_option(session, {"zonos3_small.voice_cache_slots"}).value_or(4);
    if (slots < 0) throw std::runtime_error("zonos3_small.voice_cache_slots must be >= 0");
    latents_cache_.set_capacity(static_cast<size_t>(slots));
    stream_chunk_frames_ = static_cast<int>(runtime::parse_positive_i64_option(session, {"zonos3_small.stream_chunk_frames"}, 16));
    if (stream_chunk_frames_ > 64) throw std::runtime_error("zonos3_small.stream_chunk_frames must be 1..64");
    // The wave encoder and the reference compressor run on the CPU unless the plan places them on the session backend.
    const auto session_backend = execution_context().backend_type();
    const auto plan = runtime::parse_exec_plan(session, "zonos3_small.exec_plan",
        {{"wave_encoder", "ggml", {{"ggml", {core::BackendType::Cpu, session_backend}, {}, {}, {}}}},
         {"refcomp", "ggml", {{"ggml", {core::BackendType::Cpu, session_backend}, {}, {}, {}}}}});
    auto placed = [&](const char * component) -> core::ExecutionContext & {
        if (plan.at(component).backend.value_or(core::BackendType::Cpu) == session_backend) return execution_context();
        if (!cpu_execution_) {
            core::BackendConfig cpu;
            cpu.type = core::BackendType::Cpu;
            cpu.threads = options.backend.threads;
            cpu_execution_ = std::make_unique<core::ExecutionContext>(cpu);
        }
        return *cpu_execution_;
    };
    wave_encoder_execution_ = &placed("wave_encoder");
    backbone_ = std::make_unique<Backbone>(assets_, execution_context(), backbone);
    refcomp_ = std::make_unique<Refcomp>(assets_->refcomp, assets_->refcomp_hparams, placed("refcomp"));
    if (task.task != runtime::VoiceTaskKind::Asr) {
        decoder_ = std::make_unique<Zonos3CodecDecoder>(assets_->decoder, execution_context());
    }
    if (task.task != runtime::VoiceTaskKind::Tts) {
        wave_encoder_ = std::make_unique<WaveEncoder>(assets_->wave_encoder, assets_->wave_encoder_hparams, *wave_encoder_execution_);
    }
}

Session::~Session() = default;
std::string Session::family() const { return "zonos3_small"; }
runtime::VoiceTaskKind Session::task_kind() const { return task_.task; }
runtime::RunMode Session::run_mode() const { return task_.mode; }

void Session::prepare(const runtime::SessionPreparationRequest & request) {
    std::unique_lock<std::mutex> execution(request_mutex_, std::try_to_lock);
    if (!execution.owns_lock()) throw std::runtime_error("overlapping requests on this model session are not supported");
    runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "ZONOS3-Small");
    defaults_ = {};
    defaults_.text_input = request.text;
    defaults_.voice = request.voice;
    defaults_.options = request.options;
    mark_prepared();
}

runtime::TaskResult Session::run(const runtime::TaskRequest & request) {
    if (task_.task == runtime::VoiceTaskKind::Asr) return transcribe(request);
    return synthesize(request, false);
}

runtime::TaskResult Session::generate_stream(const runtime::TaskRequest & request) {
    return synthesize(request, true);
}

runtime::TaskRequest Session::effective_request(const runtime::TaskRequest & request) const {
    runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "ZONOS3-Small");
    auto effective = defaults_;
    if (request.text_input) effective.text_input = request.text_input;
    if (request.audio_input) effective.audio_input = request.audio_input;
    if (request.voice) effective.voice = request.voice;
    for (const auto & option : request.options) effective.options[option.first] = option.second;
    return effective;
}

std::vector<float> Session::encode_audio(const std::vector<float> & mono) {
    uint64_t key = 1469598103934665603ull;
    key = fnv1a(key, &kSampleRate, sizeof(kSampleRate));
    key = fnv1a(key, mono.data(), mono.size() * sizeof(float));
    if (const auto * cached = latents_cache_.find(key)) return *cached;
    const auto started = Clock::now();
    if (!wave_encoder_) {
        wave_encoder_ = std::make_unique<WaveEncoder>(assets_->wave_encoder, assets_->wave_encoder_hparams, *wave_encoder_execution_);
    }
    auto latents = wave_encoder_->encode(mono);
    debug::timing_log_scalar("zonos3_small.encode_ms", elapsed_ms(started));
    latents_cache_.put(key, latents);
    return latents;
}

namespace {

// Runs `prompt` through the backbone; `on_frames` receives undelayed frames as they complete and `on_text` text deltas.
template <typename Generation>
Generation run_prompt(const Hparams & hp, Backbone & backbone, Refcomp & refcomp,
                      Prompt & prompt, const Sampling & audio_sampling, const Sampling & text_sampling,
                      uint32_t seed, const std::function<void(const std::vector<int32_t> &)> & on_frames,
                      const std::function<void(const std::string &)> & on_text) {
    Generation out;
    auto & program = *prompt.program;
    const auto rows = build_rows(prompt.ops);
    out.prompt_rows = rows.n;
    const int budget = std::min(program.max_rows, hp.n_ctx_train - rows.n);
    if (budget < 1) {
        throw runtime::InvalidRequestError("zonos3_small: the prompt has " + std::to_string(rows.n) + " rows; the model accepts " +
                                           std::to_string(hp.n_ctx_train));
    }
    const auto prefill_started = Clock::now();
    std::vector<float> overrides;
    std::vector<uint8_t> mask;
    if (!rows.ctx.empty()) {
        overrides.assign(static_cast<size_t>(rows.n) * static_cast<size_t>(hp.n_embd), 0.0f);
        mask.assign(static_cast<size_t>(rows.n), 0);
        for (const auto & segment : rows.ctx) {
            const auto encoded = refcomp.encode(segment.latents, segment.x);
            if (encoded.size() != static_cast<size_t>(segment.rows) * static_cast<size_t>(hp.n_embd)) {
                throw std::runtime_error("zonos3_small: reference rows do not match the prompt layout");
            }
            std::copy(encoded.begin(), encoded.end(), overrides.begin() + static_cast<std::ptrdiff_t>(segment.row) * hp.n_embd);
            std::fill(mask.begin() + segment.row, mask.begin() + segment.row + segment.rows, uint8_t{1});
        }
    }
    backbone.begin(rows.n + budget);
    std::vector<float> logits;
    backbone.feed(rows.tokens.data(), rows.n, overrides.empty() ? nullptr : overrides.data(),
                  mask.empty() ? nullptr : mask.data(), head_for(program.mode()), logits);
    out.prefill_ms = elapsed_ms(prefill_started);

    const auto decode_started = Clock::now();
    Uniforms uniforms(seed);
    AudioSampler sampler(audio_sampling);
    std::vector<int32_t> codes(kCodebooks);
    std::vector<int32_t> feed;
    for (;;) {
        const auto mode = program.mode();
        if (mode == Mode::Done) break;
        const auto draws = uniforms.next();
        ProgramEvents events;
        if (mode == Mode::Audio) {
            sampler.sample(logits.data(), draws.data(), program.audio_controls(), codes.data());
            sampler.push(codes.data());
            program.on_audio(codes.data(), events);
        } else {
            const auto controls = program.text_controls();
            program.on_text(sample_text(logits.data(), text_sampling, draws[kCodebooks], controls.mask, controls.force),
                            events);
        }
        ++out.sampled_rows;
        if (!events.frames.empty()) on_frames(events.frames);
        if (!events.text.empty()) on_text(events.text);
        if (events.finished) out.finish_reason = *events.finished;
        const auto next = program.mode();
        if (next == Mode::Done) break;
        if (backbone.position() + static_cast<int>(program.pending.size()) > rows.n + budget) {
            out.finish_reason = "length";
            break;
        }
        feed.clear();
        for (const auto & row : program.pending) feed.insert(feed.end(), row.begin(), row.end());
        const int n = static_cast<int>(program.pending.size());
        program.pending.clear();
        backbone.feed(feed.data(), n, nullptr, nullptr, head_for(next), logits);
    }
    if (out.finish_reason.empty()) out.finish_reason = "stop";
    out.decode_ms = elapsed_ms(decode_started);
    return out;
}

}  // namespace

runtime::TaskResult Session::synthesize(const runtime::TaskRequest & request, bool streaming) {
    std::unique_lock<std::mutex> execution(request_mutex_, std::try_to_lock);
    if (!execution.owns_lock()) throw std::runtime_error("overlapping requests on this model session are not supported");
    require_prepared("ZONOS3-Small generation");
    const auto started = Clock::now();
    const auto effective = effective_request(request);
    const auto & options = effective.options;
    const auto & hp = assets_->hparams;

    if (effective.voice && effective.voice->style) {
        const auto & style = *effective.voice->style;
        if (style.language || style.emotion || style.pitch_shift || style.energy_scale || style.speaking_rate ||
            !style.tags.empty()) {
            throw runtime::InvalidRequestError("zonos3_small has no style controls; describe the style with instructions");
        }
    }
    const auto language = runtime::find_option(options, {"language"}).value_or("auto");
    const bool normalize = language != "auto" && bool_option(options, "text_normalization", true);
    const std::string tn_language = normalize ? zonos3_language(language) : std::string();
    const auto audio_sampling = sampling_options(options, kAudioDefault);
    const uint32_t seed = client([&] { return runtime::parse_u32_option(options, {"seed"}); }).value_or(runtime::random_u32_seed());
    const auto max_frames_option = client([&] { return runtime::parse_int_option(options, {"max_tokens"}); });
    if (max_frames_option && (*max_frames_option < 1 || *max_frames_option > 9000)) {
        throw runtime::InvalidRequestError("zonos3_small max_tokens must be between 1 and 9000 frames for speech");
    }
    const float headroom_db = float_option(options, "headroom_db", decoder_->headroom_db(), 0.0f, 24.0f);
    const int chunk_size = int_option(options, "text_chunk_size", 1000, 1);
    const bool pauses = bool_option(options, "pauses", false);
    const bool encode_only = bool_option(options, "encode_reference_only", false);
    std::vector<std::string> instructions;
    if (const auto text = string_option(options, "instruction"); !text.empty()) instructions.push_back(text);

    // Voice: reference audio or its latents, with an optional transcript.
    const auto latents_file = runtime::find_option(options, {"reference_latents_file"});
    const bool has_audio = effective.voice && effective.voice->speaker && effective.voice->speaker->audio;
    if (effective.voice && effective.voice->speaker && effective.voice->speaker->cached_voice_id && !has_audio) {
        throw runtime::InvalidRequestError("zonos3_small has no built-in voices; pass --voice-ref or reference_latents_file");
    }
    if (has_audio && latents_file) {
        throw runtime::InvalidRequestError("zonos3_small: give one voice source: --voice-ref or reference_latents_file");
    }
    if (encode_only && !has_audio) throw runtime::InvalidRequestError("zonos3_small encode_reference_only needs --voice-ref");
    if (task_.task == runtime::VoiceTaskKind::VoiceCloning && !has_audio && !latents_file) {
        throw runtime::InvalidRequestError("zonos3_small clone requires --voice-ref or reference_latents_file");
    }
    const int dim = assets_->wave_encoder_hparams.latent_dim;
    std::vector<Reference> voices;
    std::optional<runtime::VoiceArtifact> voice_artifact;
    if (has_audio || latents_file) {
        Reference voice;
        if (latents_file) {
            voice.latents = client([&] { return read_reference_latents_npy(*latents_file, dim, kReferenceMaxFrames); });
        } else {
            auto mono = mono_44k(*effective.voice->speaker->audio, "reference audio");
            const double seconds = static_cast<double>(mono.size()) / kSampleRate;
            if (seconds < kReferenceMinSeconds) {
                throw runtime::InvalidRequestError("zonos3_small reference audio is " + std::to_string(seconds) +
                                                   " s; at least 1 s is needed");
            }
            mono.resize(std::min(mono.size(), static_cast<size_t>(kReferenceMaxSeconds * kSampleRate)));
            voice.latents = encode_audio(mono);
            voice_artifact = runtime::make_voice_artifact(runtime::ArtifactKind::PromptEmbedding,
                "zonos3_small_reference_latents", reference_latents_npy(voice.latents, dim),
                {{"family", "zonos3_small"}, {"mime", "application/x-npy"}, {"extension", ".npy"}});
        }
        voice.frames = static_cast<int>(voice.latents.size() / static_cast<size_t>(dim));
        voice.transcript = string_option(options, "reference_text");
        voices.push_back(std::move(voice));
    }
    if (encode_only) {
        runtime::TaskResult result;
        result.output_artifacts.push_back(std::move(*voice_artifact));
        return result;
    }

    if (!effective.text_input || effective.text_input->text.empty()) {
        throw runtime::InvalidRequestError("zonos3_small requires input text");
    }
    // engine._request_text: trained tag spellings, the language's spoken form, no sub-0.35 s pause tags, no enclosing
    // quotation mark.
    auto prepared = effective;
    auto spoken = normalize_tags(effective.text_input->text);
    if (normalize) {
        spoken = map_outside_special_surfaces(spoken, [&](const std::string & plain) {
            return zonos3_normalize_text(plain, tn_language, true);
        });
    }
    prepared.text_input->text = drop_enclosing_quote(drop_short_pauses(spoken));
    if (prepared.text_input->text.empty()) {
        throw runtime::InvalidRequestError("zonos3_small: the input has no text to speak once markup is removed");
    }
    // A dialogue stays one request: its speaker turns cannot be split at sentence boundaries.
    const auto mode = engine::text::parse_text_chunk_mode_override(options).value_or(engine::text::TextChunkMode::Default);
    const auto chunks = has_speaker_tags(prepared.text_input->text)
        ? std::vector<runtime::TaskRequest>{prepared}
        : runtime::chunk_text_request(prepared, chunk_size, mode);

    const float gain = static_cast<float>(std::pow(10.0, -headroom_db / 20.0));
    // Without a voice, later chunks clone the first chunk's speech (with its text as the transcript).
    const bool anchor_voice = chunks.size() > 1 && voices.empty();
    runtime::AudioBuffer merged{kSampleRate, 1, {}};
    int total_frames = 0;
    int produced = 0;
    std::string finish = "stop";
    double prefill_ms = 0.0, decode_ms = 0.0;
    for (size_t index = 0; index < chunks.size(); ++index) {
        const auto & text = chunks[index].text_input->text;
        if (text.empty()) continue;
        // Engine.speak: the frame budget of the span, or of all turns together in a paused dialogue.
        auto prompt = tts_prompt(tokenizer_, text, voices, instructions, pauses, {},
                                 max_frames_option.value_or(chunk_max_frames(text)), assets_->refcomp_hparams.x_tts);
        Zonos3DecoderStream decoder(*decoder_);
        runtime::StreamingAudioController<int32_t> controller;
        auto post = [&](std::vector<float> pcm) {
            for (auto & x : pcm) x *= gain;
            return pcm;
        };
        if (streaming) {
            controller.begin({runtime::StreamingAudioChunkPolicy::Grow, static_cast<size_t>(stream_chunk_frames_),
                              static_cast<size_t>(kCodebooks), 0, 0},
                             [&](const runtime::StreamingAudioWindow<int32_t> & window) {
                                 return runtime::AudioBuffer{kSampleRate, 1,
                                     post(decoder.decode(window.data, static_cast<int>(window.new_frames)))};
                             },
                             stream_event_sink(), {}, {},
                             [&] { return runtime::AudioBuffer{kSampleRate, 1, post(decoder.flush())}; });
        }
        std::vector<int32_t> frames;
        const auto generation = run_prompt<Generation>(hp, *backbone_, *refcomp_, prompt, audio_sampling, kTextDefault,
            seed + static_cast<uint32_t>(index),
            [&](const std::vector<int32_t> & complete) {
                frames.insert(frames.end(), complete.begin(), complete.end());
                if (streaming) controller.push(complete);
            },
            [](const std::string &) {});
        prefill_ms += generation.prefill_ms;
        decode_ms += generation.decode_ms;
        if (generation.finish_reason == "length") finish = "length";
        const int n = static_cast<int>(frames.size() / kCodebooks);
        const auto codec_started = Clock::now();
        runtime::AudioBuffer chunk_audio{kSampleRate, 1, {}};
        if (streaming) {
            chunk_audio = controller.finish();
        } else if (n > 0) {
            chunk_audio.samples = post(decoder.decode(frames.data(), n));
            const auto tail = post(decoder.flush());
            chunk_audio.samples.insert(chunk_audio.samples.end(), tail.begin(), tail.end());
        }
        debug::timing_log_scalar("zonos3_small.codec_finish_ms", elapsed_ms(codec_started));
        if (n == 0 || chunk_audio.samples.empty()) continue;
        if (anchor_voice && voices.empty()) {
            // The first chunk's speech becomes the voice of the next ones, read back through the wave encoder.
            const auto kept = std::min(chunk_audio.samples.size(), static_cast<size_t>(kReferenceMaxSeconds * kSampleRate));
            Reference anchor;
            anchor.latents = encode_audio(std::vector<float>(chunk_audio.samples.begin(),
                                                             chunk_audio.samples.begin() + static_cast<std::ptrdiff_t>(kept)));
            anchor.frames = static_cast<int>(anchor.latents.size() / static_cast<size_t>(dim));
            if (kept == chunk_audio.samples.size()) anchor.transcript = text;
            voices.push_back(std::move(anchor));
        }
        total_frames += n;
        ++produced;
        runtime::append_audio_buffer(merged, chunk_audio);
    }
    if (produced == 0) throw std::runtime_error("zonos3_small produced no audio");
    const double wall_ms = elapsed_ms(started);
    debug::timing_log_scalar("zonos3_small.prefill_ms", prefill_ms);
    debug::timing_log_scalar("zonos3_small.decode_ms", decode_ms);
    debug::timing_log_scalar("session.wall_ms", wall_ms);
    runtime::TaskResult result;
    result.audio_output = std::move(merged);
    if (voice_artifact) result.output_artifacts.push_back(std::move(*voice_artifact));
    result.custom_schema_output = runtime::CustomSchemaOutput{"zonos3_small_generation_v1", json::Value::make_object({
        {"frames", json::Value::make_number(total_frames)},
        {"chunks", json::Value::make_number(produced)},
        {"finish_reason", json::Value::make_string(finish)},
        {"prefill_ms", json::Value::make_number(prefill_ms)},
        {"decode_ms", json::Value::make_number(decode_ms)},
        {"wall_ms", json::Value::make_number(wall_ms)}})};
    return result;
}

runtime::TaskResult Session::transcribe(const runtime::TaskRequest & request) {
    std::unique_lock<std::mutex> execution(request_mutex_, std::try_to_lock);
    if (!execution.owns_lock()) throw std::runtime_error("overlapping requests on this model session are not supported");
    require_prepared("ZONOS3-Small transcription");
    const auto started = Clock::now();
    const auto effective = effective_request(request);
    const auto & options = effective.options;
    const auto & hp = assets_->hparams;
    if (!effective.audio_input) throw runtime::InvalidRequestError("zonos3_small asr requires input audio");
    const auto wave = mono_44k(*effective.audio_input, "input audio");
    const auto text_sampling = sampling_options(options, kTextDefault);
    const uint32_t seed = client([&] { return runtime::parse_u32_option(options, {"seed"}); }).value_or(runtime::random_u32_seed());
    const auto max_tokens_option = client([&] { return runtime::parse_int_option(options, {"max_tokens"}); });
    if (max_tokens_option && *max_tokens_option < 1) throw runtime::InvalidRequestError("zonos3_small max_tokens must be >= 1");
    const bool pauses = bool_option(options, "pauses", false);
    const bool speaker_labels = bool_option(options, "speaker_labels", false);
    const auto target_language = string_option(options, "target_language");
    std::vector<std::string> instructions;
    if (const auto text = string_option(options, "instruction"); !text.empty()) instructions.push_back(text);
    if (!target_language.empty() && (pauses || speaker_labels || !instructions.empty())) {
        throw runtime::InvalidRequestError(
            "zonos3_small target_language cannot be combined with pauses, speaker_labels or instruction");
    }
    // Fail on bad combinations or budgets before encoding any audio.
    if (target_language.empty()) (void) client([&] { return asr_instructions(tokenizer_, instructions, speaker_labels, "", pauses); });

    // The request text (the server's prompt / text field) is the speech just before the recording.
    std::string context = effective.text_input ? effective.text_input->text : std::string();
    std::string transcript;
    std::string finish = "stop";
    int windows = 0, tokens = 0;
    double encode_ms = 0.0, prefill_ms = 0.0, decode_ms = 0.0;
    for (const auto & [a, b] : split_windows(wave, target_language.empty() ? kTranscribeWindowSeconds : kTranslateWindowSeconds)) {
        const std::vector<float> window(wave.begin() + static_cast<std::ptrdiff_t>(a), wave.begin() + static_cast<std::ptrdiff_t>(b));
        const double seconds = static_cast<double>(window.size()) / kSampleRate;
        const int max_tokens = max_tokens_option.value_or(static_cast<int>(64 + 12 * seconds));
        const auto encode_started = Clock::now();
        ContextAudio audio;
        audio.latents = encode_audio(window);
        audio.frames = static_cast<int>(audio.latents.size() / static_cast<size_t>(assets_->wave_encoder_hparams.latent_dim));
        encode_ms += elapsed_ms(encode_started);
        const auto window_instructions = target_language.empty()
            ? asr_instructions(tokenizer_, instructions, speaker_labels, context, pauses)
            : std::vector<std::string>{translate_instruction(target_language)};
        auto prompt = asr_prompt(tokenizer_, audio, assets_->refcomp_hparams.x_user, window_instructions, pauses,
                                 max_tokens);
        std::string text;
        const auto generation = run_prompt<Generation>(hp, *backbone_, *refcomp_, prompt, kAudioDefault, text_sampling,
            seed + static_cast<uint32_t>(windows), [](const std::vector<int32_t> &) {},
            [&](const std::string & delta) { text += delta; });
        prefill_ms += generation.prefill_ms;
        decode_ms += generation.decode_ms;
        tokens += generation.sampled_rows;
        if (generation.finish_reason == "length") finish = "length";
        if (!text.empty()) {
            if (!transcript.empty()) transcript += " ";
            transcript += text;
            context = context.empty() ? text : context + " " + text;
        }
        ++windows;
    }
    const double wall_ms = elapsed_ms(started);
    debug::timing_log_scalar("zonos3_small.encode_ms", encode_ms);
    debug::timing_log_scalar("zonos3_small.prefill_ms", prefill_ms);
    debug::timing_log_scalar("zonos3_small.decode_ms", decode_ms);
    debug::timing_log_scalar("session.wall_ms", wall_ms);
    runtime::TaskResult result;
    result.text_output = runtime::Transcript{transcript, ""};
    result.custom_schema_output = runtime::CustomSchemaOutput{"zonos3_small_transcription_v1", json::Value::make_object({
        {"windows", json::Value::make_number(windows)},
        {"tokens", json::Value::make_number(tokens)},
        {"finish_reason", json::Value::make_string(finish)},
        {"encode_ms", json::Value::make_number(encode_ms)},
        {"prefill_ms", json::Value::make_number(prefill_ms)},
        {"decode_ms", json::Value::make_number(decode_ms)},
        {"wall_ms", json::Value::make_number(wall_ms)}})};
    return result;
}

}  // namespace engine::models::zonos3::small
