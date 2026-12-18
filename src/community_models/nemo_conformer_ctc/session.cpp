#include "engine/community_models/nemo_conformer_ctc/session.h"

#include "engine/framework/audio/chunking.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace engine::community_models::nemo_conformer_ctc {
namespace {

constexpr float kDefaultChunkSeconds = 30.0f;
// quiet_energy looks for a cut in the last few seconds of each chunk.
constexpr double kQuietSearchSeconds = 5.0;
constexpr double kQuietWindowSeconds = 0.1;
// Shorter pieces are joined to a neighbor: they give the frontend too few frames.
constexpr double kMinChunkSeconds = 0.5;

runtime::SessionOptions require_supported_session(
    const runtime::TaskSpec & task,
    runtime::SessionOptions options,
    const std::shared_ptr<const engine::model_spec::ModelContract> & contract) {
    if (task.task != runtime::VoiceTaskKind::Asr || task.mode != runtime::RunMode::Offline) {
        throw std::invalid_argument("NeMo Conformer-CTC supports offline ASR only");
    }
    if (!contract) {
        throw std::invalid_argument("NeMo Conformer-CTC requires a model specification");
    }
    runtime::validate_spec_backed_session_options(
        options, *contract, "nemo_conformer_ctc", "NeMo Conformer-CTC");
    return options;
}

}  // namespace

std::vector<runtime::TimeSpan> plan_nemo_conformer_ctc_chunks(
    const runtime::AudioBuffer & audio,
    const std::unordered_map<std::string, std::string> & options) {
    if (audio.sample_rate <= 0 || audio.channels <= 0 || audio.samples.empty()) {
        throw engine::runtime::InvalidRequestError("NeMo Conformer-CTC requires non-empty audio");
    }
    const auto mode = engine::audio::parse_audio_chunk_mode(options);
    if (mode == engine::audio::AudioChunkMode::Vad) {
        throw std::invalid_argument(
            "NeMo Conformer-CTC audio_chunk_mode must be auto, quiet_energy, silence, fixed, or none");
    }
    const double seconds = engine::audio::parse_audio_chunk_seconds_override(options)
        .value_or(kDefaultChunkSeconds);
    const int64_t frames = static_cast<int64_t>(audio.samples.size()) / audio.channels;
    const auto to_samples = [&](double value) {
        return std::max<int64_t>(1, std::llround(value * audio.sample_rate));
    };
    const int64_t window = to_samples(seconds);
    if (mode == engine::audio::AudioChunkMode::None || frames <= window) {
        return {{0, frames}};
    }

    std::vector<runtime::TimeSpan> spans;
    if (mode == engine::audio::AudioChunkMode::Fixed) {
        for (int64_t start = 0; start < frames; start += window) {
            spans.push_back({start, std::min(frames, start + window)});
        }
    } else {
        const auto mono = engine::audio::mixdown_interleaved_to_mono_average(
            audio.samples, audio.channels);
        if (mode == engine::audio::AudioChunkMode::Silence) {
            spans = engine::audio::plan_silence_audio_chunks(mono, {window, window});
        } else {
            spans = engine::audio::plan_quiet_energy_audio_chunks(
                mono,
                {window,
                 // Search no closer to the chunk start than the shortest allowed piece.
                 std::max<int64_t>(1, std::min(window - to_samples(kMinChunkSeconds),
                     to_samples(kQuietSearchSeconds))),
                 to_samples(kQuietWindowSeconds)});
        }
    }

    const int64_t shortest = to_samples(kMinChunkSeconds);
    std::vector<runtime::TimeSpan> joined;
    for (const auto & span : spans) {
        if (!joined.empty() &&
            (span.end_sample - span.start_sample < shortest ||
             joined.back().end_sample - joined.back().start_sample < shortest)) {
            joined.back().end_sample = span.end_sample;
        } else {
            joined.push_back(span);
        }
    }
    return joined;
}

NemoConformerCtcSession::NemoConformerCtcSession(
    runtime::TaskSpec task,
    runtime::SessionOptions options,
    std::shared_ptr<const NemoConformerCtcAssets> assets,
    std::shared_ptr<const engine::model_spec::ModelContract> contract)
    : RuntimeSessionBase(require_supported_session(task, std::move(options), contract)),
      task_(task),
      contract_(std::move(contract)),
      runtime_(std::move(assets), execution_context()) {}

std::string NemoConformerCtcSession::family() const {
    return "nemo_conformer_ctc";
}

runtime::VoiceTaskKind NemoConformerCtcSession::task_kind() const {
    return task_.task;
}

runtime::RunMode NemoConformerCtcSession::run_mode() const {
    return task_.mode;
}

void NemoConformerCtcSession::prepare(const runtime::SessionPreparationRequest & request) {
    runtime::validate_spec_backed_request_options(
        request.options, request.option_arrays, *contract_, "NeMo Conformer-CTC");
    mark_prepared();
}

runtime::TaskResult NemoConformerCtcSession::run(const runtime::TaskRequest & request) {
    const auto wall_start = std::chrono::steady_clock::now();
    require_prepared("NeMo Conformer-CTC run()");
    if (!request.audio_input.has_value()) {
        throw engine::runtime::InvalidRequestError("NeMo Conformer-CTC requires audio input");
    }
    runtime::validate_spec_backed_request_options(
        request.options, request.option_arrays, *contract_, "NeMo Conformer-CTC");

    const auto & audio = *request.audio_input;
    const auto spans = plan_nemo_conformer_ctc_chunks(audio, request.options);
    runtime::Transcript transcript;
    for (const auto & span : spans) {
        const auto chunk = spans.size() == 1
            ? runtime_.transcribe_audio(audio)
            : runtime_.transcribe_audio(engine::audio::slice_audio_buffer(audio, span));
        transcript.language = chunk.language;
        if (chunk.text.empty()) {
            continue;
        }
        if (!transcript.text.empty()) {
            transcript.text += ' ';
        }
        transcript.text += chunk.text;
    }
    engine::debug::timing_log_scalar(
        "nemo_conformer_ctc.chunks", static_cast<double>(spans.size()));
    runtime::TaskResult result;
    result.text_output = std::move(transcript);
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start));
    return result;
}

std::shared_ptr<runtime::IVoiceModelLoader> make_nemo_conformer_ctc_loader() {
    runtime::SpecBackedVoiceModelConfig<NemoConformerCtcAssets> config;
    config.family = "nemo_conformer_ctc";
    config.load_assets = [](const std::filesystem::path & path) {
        return load_nemo_conformer_ctc_assets(path);
    };
    config.create_session = [](const runtime::TaskSpec & task,
        const runtime::SessionOptions & options,
        std::shared_ptr<const NemoConformerCtcAssets> assets,
        std::shared_ptr<const engine::model_spec::ModelContract> contract) {
        return std::make_unique<NemoConformerCtcSession>(
            task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::nemo_conformer_ctc
