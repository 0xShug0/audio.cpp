#include "engine/community_models/mt_sidon/session.h"
#include "engine/community_models/mt_sidon/activity.h"
#include "engine/community_models/mt_sidon/attention.h"
#include "engine/framework/io/json.h"
#include "engine/models/nemotron_3_diar/session.h"
#include "engine/framework/model_spec/package.h"
#include "engine/models/dialogue_sidon2/runtime.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <stdexcept>

namespace engine::community_models::mt_sidon {
namespace {
namespace dialogue_sidon2 = engine::models::dialogue_sidon2;
namespace nemotron_3_diar = engine::models::nemotron_3_diar;
struct Assets { assets::ResourceBundle resources; dialogue_sidon2::Config config; };

using Diarizer = nemotron_3_diar::Session;
std::unique_ptr<Diarizer> load_diarizer(const runtime::SessionOptions & options) {
    const auto path = runtime::find_option(options.options, {"mt_sidon.diarizer"});
    if (!path || path->empty()) throw runtime::InvalidRequestError("MT-Sidon requires mt_sidon.diarizer");
    model_spec::ScopedSpecOverride scope(std::nullopt, *path);
    auto assets = nemotron_3_diar::load_assets(*path, model_spec::default_package_spec_path("nemotron_3_diar"));
    if (assets->model_config.num_speakers != 8)
        throw std::runtime_error("MT-Sidon requires an eight-channel Sortformer");
    runtime::SessionOptions sub;
    sub.backend = options.backend;
    sub.options["nemotron_3_diar.pre_encode_block_frames"] = "1024";
    auto session = std::make_unique<Diarizer>(
        runtime::TaskSpec{runtime::VoiceTaskKind::Diarization, runtime::RunMode::Offline}, sub,
        std::move(assets), runtime::require_model_contract("nemotron_3_diar"));
    session->prepare({});
    return session;
}

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    Session(const runtime::SessionOptions & options, std::shared_ptr<const Assets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), assets_(std::move(assets)), contract_(std::move(contract)),
          diarizer_(load_diarizer(options)),
          runtime_(assets_->resources.open_tensor_source("weights"), execution_context(), assets_->config) {}
    std::string family() const override { return "mt_sidon"; }
    runtime::VoiceTaskKind task_kind() const override { return runtime::VoiceTaskKind::SourceSeparation; }
    runtime::RunMode run_mode() const override { return runtime::RunMode::Offline; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "MT-Sidon");
        if (!request.audio) throw runtime::InvalidRequestError("MT-Sidon requires input audio");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("MT-Sidon run");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "MT-Sidon");
        const auto started = std::chrono::steady_clock::now();
        if (!request.audio_input) throw runtime::InvalidRequestError("MT-Sidon requires input audio");
        const auto & input = *request.audio_input;
        if (input.sample_rate <= 0 || input.channels <= 0 || input.samples.empty() || input.samples.size() % input.channels)
            throw runtime::InvalidRequestError("MT-Sidon requires non-empty complete audio frames");
        auto mono = audio::mixdown_interleaved_to_mono_average(input.samples, input.channels);
        float peak = 0;
        for (float v : mono) {
            if (!std::isfinite(v)) throw runtime::InvalidRequestError("MT-Sidon input contains non-finite audio");
            peak = std::max(peak, std::abs(v));
        }
        if (peak > 0) for (float & v : mono) v = v / peak * .9f;
        if (input.sample_rate != 24000) mono = audio::resample_mono_torchaudio_sinc_hann(mono, input.sample_rate, 24000);
        debug::timing_log_scalar("mt_sidon.preprocess.ms", debug::elapsed_ms(started));
        const auto window_sec = runtime::parse_float_option(request.options, {"audio_chunk_duration_sec"}).value_or(30.f);
        const auto speakers = runtime::parse_int_option(request.options, {"speakers"}).value_or(0);
        if (!std::isfinite(window_sec) || window_sec < 1 || window_sec > 120 || speakers < 0 || speakers > 8)
            throw runtime::InvalidRequestError("MT-Sidon requires a 1-120 second window and 0-8 speakers");
        auto mono16 = audio::resample_mono_torchaudio_sinc_hann(mono, 24000, 16000);
        mono16.resize(std::max<size_t>(mono16.size(), 1280), 0.f);
        const auto diar_start = std::chrono::steady_clock::now();
        const Activity activity(diarizer_->speaker_probabilities({16000, 1, std::move(mono16)}), 8, speakers);
        debug::timing_log_scalar("mt_sidon.diarization.ms", debug::elapsed_ms(diar_start));
        std::vector<std::vector<float>> output(activity.size(), std::vector<float>(mono.size()));
        // Align every window to the global 20 ms clock. Channel IDs never reset.
        constexpr size_t hop = 480;
        const size_t window = static_cast<size_t>(window_sec * 50) * hop;
        const size_t overlap = std::min<size_t>(50, window / (4 * hop)) * hop;
        for (size_t start = 0; start < mono.size(); start += window - overlap) {
            const size_t count = std::min(window, mono.size() - start);
            auto input = dialogue_sidon2::extract_features({mono.begin() + start, mono.begin() + start + count},
                                                         execution_context().config().threads);
            for (size_t i = 0; i < output.size(); ++i) {
                input.activity = activity.window(i, start / hop, input.frames);
                const auto restored = runtime_.restore(input, count);
                for (size_t j = 0; j < count; ++j) {
                    const float weight = start && j < overlap ? float(j + 1) / float(overlap + 1) : 1.f;
                    auto & value = output[i][start + j];
                    value += weight * (restored[j] - value);
                }
            }
            if (start + count == mono.size()) break;
        }
        runtime::TaskResult result;
        for (size_t i = 0; i < output.size(); ++i)
            result.named_audio_outputs.push_back({"speaker_" + std::to_string(i + 1),
                runtime::AudioBuffer{24000, 1, std::move(output[i])}, {}});
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return result;
    }
private:
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<Diarizer> diarizer_;
    dialogue_sidon2::Runtime runtime_;
};
}
std::shared_ptr<runtime::IVoiceModelLoader> make_mt_sidon_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "mt_sidon";
    config.load_assets = [](const std::filesystem::path & path) {
        auto assets = std::make_shared<Assets>();
        assets->resources = model_spec::load_resource_bundle_for_family(path, "mt_sidon");
        auto source = assets->resources.open_tensor_source("weights");
        if (!source->has_tensor("kernels.target.0.weight") || !source->has_tensor("kernels.background.0.weight") ||
            !source->has_tensor("encoder.layers.23.ffn2.output_dense.weight"))
            throw std::runtime_error("Expected CSTR MT-Sidon GGUF");
        const auto cfg = assets->resources.parse_json("config");
        if (io::json::require_i64(cfg, "predictor.layers") != 24 ||
            io::json::require_i64(cfg, "decoder_hop") != 480 ||
            io::json::require_i64(cfg, "output_sample_rate") != 24000)
            throw std::runtime_error("Unsupported MT-Sidon configuration");
        assets->config.layers = 24;
        assets->config.activity_kernels = {"kernels.target", "kernels.background"};
        assets->config.cuda_attention = build_blocked_attention;
        return assets;
    };
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const Assets> assets, std::shared_ptr<const model_spec::ModelContract> contract) {
        if (task.task != runtime::VoiceTaskKind::SourceSeparation || task.mode != runtime::RunMode::Offline)
            throw std::runtime_error("MT-Sidon supports offline speaker separation");
        runtime::validate_spec_backed_session_options(options, *contract, "mt_sidon", "MT-Sidon");
        return std::make_unique<Session>(options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
} // namespace engine::community_models::mt_sidon
