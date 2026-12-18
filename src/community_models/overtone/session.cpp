#include "engine/community_models/overtone/session.h"

#include "engine/community_models/overtone/config.h"
#include "engine/community_models/overtone/runtime.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace engine::models::overtone {
namespace {

constexpr int kSampleRate = 48000;

// Stereo interleaved 48 kHz from whatever the request carries.
std::vector<float> to_stereo_48k(const runtime::AudioBuffer & audio) {
    if (audio.channels < 1 || audio.samples.empty() || audio.samples.size() % audio.channels != 0) {
        throw std::runtime_error("Overtone input audio shape mismatch");
    }
    // AudioBuffer has no channel mask. Assume standard 3.0, 4.0, 5.0, 5.1,
    // 6.1 and 7.1 order. Match PyAV's floating-point stereo mix, omitting LFE.
    const int channels = audio.channels;
    if (channels > 8) {
        throw std::runtime_error("Overtone supports up to 8 input channels");
    }
    int64_t frames = static_cast<int64_t>(audio.samples.size()) / channels;
    std::vector<float> stereo(static_cast<size_t>(2 * frames));
    constexpr float kMix = 0.7071067811865475F;
    for (int64_t i = 0; i < frames; ++i) {
        const float * in = audio.samples.data() + i * channels;
        for (int side = 0; side < 2; ++side) {
            float value = channels == 1 ? kMix * in[0] : in[side];
            if (channels >= 3) value += kMix * in[2];
            if (channels == 4) value += 0.5F * in[3];
            if (channels == 5) value += kMix * in[3 + side];
            if (channels == 6 || channels == 8) value += kMix * in[4 + side];
            if (channels == 7) {
                value += 0.5F * in[4];
                value += kMix * in[5 + side];
            }
            if (channels == 8) value += kMix * in[6 + side];
            stereo[2 * i + side] = value;
        }
    }
    if (audio.sample_rate != kSampleRate) {
        const auto planar = audio::deinterleave_to_planar_channels(stereo, 2);
        std::vector<float> resampled;
        for (int channel = 0; channel < 2; ++channel) {
            const std::vector<float> lane(planar.begin() + channel * frames, planar.begin() + (channel + 1) * frames);
            auto out = audio::resample_mono_soxr_or_linear(lane, audio.sample_rate, kSampleRate, {});
            resampled.insert(resampled.end(), out.begin(), out.end());
        }
        stereo = audio::interleave_planar_channels(resampled, 2, resampled.size() / 2);
    }
    for (auto & sample : stereo) sample = std::clamp(sample, -1.0F, 1.0F);
    return stereo;
}

}  // namespace

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path) {
    auto assets = std::make_shared<Assets>();
    assets->resources = model_spec::load_resource_bundle(path, model_spec::default_spec_path("overtone"));
    if (path.extension() == ".safetensors") {
        assets->selected_file = std::filesystem::absolute(path);
    }
    return assets;
}

Checkpoint open_checkpoint(const Assets & assets) {
    const auto & resources = assets.resources;
    if (resources.has_tensor_source("weights")) {
        return {resources.read_text("config"), resources.open_tensor_source("weights")};
    }
    if (!assets.selected_file.empty()) {
        auto config = assets.selected_file;
        config.replace_extension(".json");
        return {engine::io::read_text_file(config), assets::open_tensor_source(assets.selected_file)};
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
            throw engine::runtime::InvalidRequestError("Overtone requires nonempty input audio");
        }
        const auto started = std::chrono::steady_clock::now();

        SampleRequest sampling;
        if (const auto steps = runtime::parse_int_option(request.options, {"steps"})) {
            if (*steps < 1 || *steps > 16) {
                throw engine::runtime::InvalidRequestError("Overtone steps must be within 1..16");
            }
            sampling.steps = *steps;
        }
        if (const auto solver = runtime::find_option(request.options, {"solver"})) {
            if (*solver != "euler" && *solver != "midpoint") {
                throw engine::runtime::InvalidRequestError("Overtone solver must be \"euler\" or \"midpoint\", got " + *solver);
            }
            sampling.solver = *solver;
        }
        if (const auto seed = runtime::parse_u64_option(request.options, {"seed"})) {
            sampling.seed = *seed;
        }
        if (const auto chunk = runtime::parse_finite_float_option(request.options, {"audio_chunk_duration_sec"})) {
            if (*chunk < 0.5 || *chunk > 30) {
                throw engine::runtime::InvalidRequestError("Overtone audio_chunk_duration_sec must be within 0.5..30");
            }
            sampling.chunk_seconds = *chunk;
        }
        if (const auto overlap =
                runtime::parse_finite_float_option(request.options, {"audio_chunk_overlap_sec"})) {
            if (*overlap < 0.0 || *overlap >= sampling.chunk_seconds) {
                throw engine::runtime::InvalidRequestError(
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