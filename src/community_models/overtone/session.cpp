#include "engine/community_models/overtone/session.h"

#include "engine/community_models/overtone/config.h"
#include "engine/community_models/overtone/runtime.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace engine::models::overtone {
namespace {

constexpr int kSampleRate = 48000;

// The release configs, for a local safetensors checkpoint whose sibling JSON
// is not installed next to it; the converter and the safetensors package both
// ship one, and the release defaults match these.
constexpr const char * kBaseConfig = R"({"arch": "base"})";
constexpr const char * kSmallConfig = R"({"arch": "small"})";

// Stereo interleaved 48 kHz from whatever the request carries.
std::vector<float> to_stereo_48k(const runtime::AudioBuffer & audio) {
    if (audio.channels < 1 || audio.samples.empty() || audio.samples.size() % audio.channels != 0) {
        throw std::runtime_error("Overtone input audio shape mismatch");
    }
    auto planar = audio::deinterleave_to_planar_channels(audio.samples, audio.channels);
    int64_t frames = static_cast<int64_t>(audio.samples.size()) / audio.channels;
    if (audio.sample_rate != kSampleRate) {
        std::vector<float> resampled;
        for (int channel = 0; channel < audio.channels; ++channel) {
            const std::vector<float> lane(planar.begin() + channel * frames, planar.begin() + (channel + 1) * frames);
            auto out = audio::resample_mono_soxr_or_linear(lane, audio.sample_rate, kSampleRate, {});
            if (resampled.empty()) {
                resampled.resize(out.size() * audio.channels);
            }
            std::copy(out.begin(), out.end(), resampled.begin() + channel * out.size());
        }
        planar = std::move(resampled);
        frames = static_cast<int64_t>(planar.size()) / audio.channels;
    }
    if (audio.channels == 1) {
        return audio::duplicate_mono_to_interleaved_channels(planar, 2);
    }
    // Keep the first two channels of wider inputs.
    const int channels = std::min(audio.channels, 2);
    if (channels < audio.channels) {
        planar.resize(static_cast<size_t>(channels) * static_cast<size_t>(frames));
    }
    return audio::interleave_planar_channels(planar, channels, frames);
}

}  // namespace

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path) {
    auto assets = std::make_shared<Assets>();
    assets->resources = model_spec::load_resource_bundle(path, model_spec::default_spec_path("overtone"));
    if (path.extension() == ".safetensors") {
        assets->selected_file = std::filesystem::weakly_canonical(path);
    }
    return assets;
}

Checkpoint open_checkpoint(const Assets & assets) {
    const auto & resources = assets.resources;
    if (resources.has_tensor_source("weights")) {
        return {resources.read_text("config"), resources.open_tensor_source("weights")};
    }
    if (!assets.selected_file.empty()) {
        // A local overtone-base/-small.safetensors: its config comes from the
        // sibling JSON when installed, else the release defaults.
        const std::string name = assets.selected_file.filename().string();
        const bool small = name.find("small") != std::string::npos;
        std::string config_json = small ? kSmallConfig : kBaseConfig;
        const auto sidecar = assets::checkpoint_sidecar_config_path(assets.selected_file);
        if (std::filesystem::exists(sidecar)) {
            config_json = engine::io::read_text_file(sidecar);
        }
        return {config_json, assets::open_tensor_source(assets.selected_file)};
    }
    throw std::runtime_error("Overtone expects an overtone GGUF or a local overtone-base/-small.safetensors in " +
        resources.model_root().string());
}

namespace {

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    Session(runtime::TaskSpec task, runtime::SessionOptions options, std::shared_ptr<const Assets> assets,
        std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), contract_(std::move(contract)), assets_(std::move(assets)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "overtone", "Overtone");
        if (task.task != runtime::VoiceTaskKind::SpeechToSpeech || task.mode != runtime::RunMode::Offline) {
            throw std::runtime_error("Overtone supports only the offline s2s task");
        }
        const auto checkpoint = open_checkpoint(*assets_);
        const auto storage = runtime::parse_tensor_storage_option(options.options, "overtone.weight_type",
            assets::TensorStorageType::Native,
            {assets::TensorStorageType::Native, assets::TensorStorageType::F32, assets::TensorStorageType::F16,
                assets::TensorStorageType::BF16});
        model_ = std::make_unique<Model>(
            Model::load(checkpoint.config_json, *checkpoint.tensors, execution_context(), Options{storage}));
    }

    std::string family() const override { return "overtone"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest &) override { mark_prepared(); }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("Overtone run");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Overtone");
        if (!request.audio_input || request.audio_input->samples.empty()) {
            throw std::runtime_error("Overtone requires nonempty input audio");
        }
        const auto started = std::chrono::steady_clock::now();

        SampleRequest sampling;
        if (const auto steps = runtime::parse_int_option(request.options, {"steps"})) {
            if (*steps < 1 || *steps > 16) {
                throw std::runtime_error("Overtone steps must be within 1..16");
            }
            sampling.steps = *steps;
        }
        if (const auto solver = runtime::find_option(request.options, {"solver"})) {
            if (*solver != "euler" && *solver != "midpoint") {
                throw std::runtime_error("Overtone solver must be \"euler\" or \"midpoint\", got " + *solver);
            }
            sampling.solver = *solver;
        }
        if (const auto seed = runtime::parse_u64_option(request.options, {"seed"})) {
            sampling.seed = *seed;
        }
        if (const auto chunk = runtime::parse_finite_float_option(request.options, {"audio_chunk_duration_sec"})) {
            if (*chunk < 0.5 || *chunk > 30) {
                throw std::runtime_error("Overtone audio_chunk_duration_sec must be within 0.5..30");
            }
            sampling.chunk_seconds = *chunk;
        }
        if (const auto overlap =
                runtime::parse_finite_float_option(request.options, {"audio_chunk_overlap_sec"})) {
            if (*overlap < 0.0 || *overlap >= sampling.chunk_seconds) {
                throw std::runtime_error(
                    "Overtone audio_chunk_overlap_sec must be nonnegative and smaller than the chunk duration");
            }
            sampling.overlap_seconds = *overlap;
        }

        auto output = model_->enhance(to_stereo_48k(*request.audio_input), sampling);
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        runtime::TaskResult result;
        result.audio_output = runtime::AudioBuffer{kSampleRate, 2, std::move(output)};
        return result;
    }

private:
    runtime::TaskSpec task_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::shared_ptr<const Assets> assets_;
    std::unique_ptr<Model> model_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_overtone_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "overtone";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                                std::shared_ptr<const Assets> assets,
                                std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::overtone