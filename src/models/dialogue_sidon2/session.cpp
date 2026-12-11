#include "engine/models/dialogue_sidon2/session.h"
#include "engine/models/dialogue_sidon2/runtime.h"
#include "engine/framework/audio/chunking.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace engine::models::dialogue_sidon2 {
namespace {
struct Assets { assets::ResourceBundle resources; Config config; };

// Upstream selects between the two permutations using zero-mean waveform correlation.
double similarity(const std::vector<float> & a, size_t offset, const std::vector<float> & b, size_t count) {
    const double ma = std::accumulate(a.begin() + offset, a.begin() + offset + count, 0.) / count;
    const double mb = std::accumulate(b.begin(), b.begin() + count, 0.) / count;
    double dot = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < count; ++i) {
        const double x = a[offset + i] - ma, y = b[i] - mb;
        dot += x * y; aa += x * x; bb += y * y;
    }
    const double norm = std::sqrt(aa * bb);
    return norm > 1e-8 ? dot / norm : 0.;
}

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    Session(const runtime::SessionOptions & options, std::shared_ptr<const Assets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), assets_(std::move(assets)), contract_(std::move(contract)),
          runtime_(assets_->resources.open_tensor_source("weights"), execution_context(), assets_->config) {}
    std::string family() const override { return "dialogue_sidon2"; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::SourceSeparation; }
    runtime::RunMode run_mode() const override { return runtime::RunMode::Offline; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "DialogueSidon2");
        if (!request.audio) throw runtime::InvalidRequestError("DialogueSidon2 requires input audio");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("DialogueSidon2 run");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "DialogueSidon2");
        const auto started = std::chrono::steady_clock::now();
        if (!request.audio_input) throw runtime::InvalidRequestError("DialogueSidon2 requires input audio");
        const auto & input = *request.audio_input;
        if (input.sample_rate <= 0 || input.channels <= 0 || input.samples.empty() || input.samples.size() % input.channels)
            throw runtime::InvalidRequestError("DialogueSidon2 requires non-empty complete audio frames");
        auto mono = audio::mixdown_interleaved_to_mono_average(input.samples, input.channels);
        float peak = 0;
        for (float v : mono) {
            if (!std::isfinite(v)) throw runtime::InvalidRequestError("DialogueSidon2 input contains non-finite audio");
            peak = std::max(peak, std::abs(v));
        }
        if (peak > 0) for (float & v : mono) v = v / peak * .9f;
        if (input.sample_rate != 24000) mono = audio::resample_mono_torchaudio_sinc_hann(mono, input.sample_rate, 24000);
        debug::timing_log_scalar("dialogue_sidon2.preprocess.ms", debug::elapsed_ms(started));
        const auto window_sec = runtime::parse_float_option(request.options, {"audio_chunk_duration_sec"}).value_or(30.f);
        const auto overlap_sec = runtime::parse_float_option(request.options, {"audio_chunk_overlap_sec"}).value_or(5.f);
        if (!std::isfinite(window_sec) || window_sec <= 0 || window_sec > 120 ||
            !std::isfinite(overlap_sec) || overlap_sec < 0 || overlap_sec >= window_sec)
            throw runtime::InvalidRequestError("DialogueSidon2 requires 0 < audio_chunk_duration_sec <= 120 and 0 <= audio_chunk_overlap_sec < audio_chunk_duration_sec");
        const size_t window = static_cast<size_t>(window_sec * 24000);
        const size_t overlap = static_cast<size_t>(overlap_sec * 24000);
        if (window == 0 || overlap >= window)
            throw runtime::InvalidRequestError("DialogueSidon2 window and overlap must remain valid at sample resolution");
        std::array<std::vector<float>, 2> output;
        if (mono.size() <= window) output = runtime_.separate(mono);
        else {
            const auto spans = audio::plan_audio_chunks(static_cast<int64_t>(mono.size()),
                {static_cast<int64_t>(window), static_cast<int64_t>(window - overlap)});
            size_t end = 0;
            for (const auto & span : spans) {
                const size_t start = std::min(static_cast<size_t>(span.output_start_sample), mono.size() - window);
                std::vector<float> chunk(mono.begin() + start, mono.begin() + start + window);
                float local_peak = 0;
                for (float v : chunk) local_peak = std::max(local_peak, std::abs(v));
                std::array<std::vector<float>, 2> current;
                if (local_peak == 0) for (auto & lane : current) lane.assign(window, 0.f);
                else {
                    for (float & v : chunk) v = v / local_peak * .9f;
                    current = runtime_.separate(chunk);
                    for (auto & lane : current) for (float & v : lane) v *= local_peak / .9f;
                }
                const auto stitch_started = std::chrono::steady_clock::now();
                const size_t shared = end - start;
                if (end == 0) output = std::move(current);
                else {
                    if (shared) {
                        const double direct = similarity(output[0], start, current[0], shared) + similarity(output[1], start, current[1], shared);
                        const double swapped = similarity(output[0], start, current[1], shared) + similarity(output[1], start, current[0], shared);
                        if (swapped > direct) std::swap(current[0], current[1]);
                    }
                    for (size_t speaker = 0; speaker < 2; ++speaker) {
                        for (size_t i = 0; i < shared; ++i) {
                            const float fade = shared == 1 ? 0.f : float(i) / float(shared - 1);
                            output[speaker][start + i] = output[speaker][start + i] * (1 - fade) + current[speaker][i] * fade;
                        }
                        output[speaker].insert(output[speaker].end(), current[speaker].begin() + shared, current[speaker].end());
                    }
                }
                debug::timing_log_scalar("dialogue_sidon2.stitch.ms", debug::elapsed_ms(stitch_started));
                end = start + window;
                if (end == mono.size()) break;
            }
        }
        runtime::TaskResult result;
        for (size_t i = 0; i < 2; ++i)
            result.named_audio_outputs.push_back({"speaker_" + std::to_string(i + 1),
                runtime::AudioBuffer{24000, 1, std::move(output[i])}, {}});
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return result;
    }
private:
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    Runtime runtime_;
};
}
std::shared_ptr<runtime::IVoiceModelLoader> make_dialogue_sidon2_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "dialogue_sidon2";
    config.load_assets = [](const std::filesystem::path & path) {
        auto assets = std::make_shared<Assets>();
        assets->resources = model_spec::load_resource_bundle_for_family(path, "dialogue_sidon2");
        assets->config = load_config(assets->resources);
        return assets;
    };
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const Assets> assets, std::shared_ptr<const model_spec::ModelContract> contract) {
        if (task.task != runtime::VoiceTaskKind::SourceSeparation || task.mode != runtime::RunMode::Offline)
            throw std::runtime_error("DialogueSidon2 supports offline two-speaker separation");
        runtime::validate_spec_backed_session_options(options, *contract, "dialogue_sidon2", "DialogueSidon2");
        return std::make_unique<Session>(options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
} // namespace engine::models::dialogue_sidon2
