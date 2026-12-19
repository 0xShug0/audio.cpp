#include "engine/community_models/deformer/session.h"

#include "engine/community_models/deformer/assets.h"
#include "engine/community_models/deformer/runtime.h"
#include "engine/framework/audio/chunking.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace engine::models::deformer {
namespace {

using Storage = assets::TensorStorageType;
constexpr double kPi = 3.14159265358979323846;

// Window starts of deformer.inference.Separator: regular hops, the last window flush with the end.
std::vector<int64_t> window_starts(int64_t samples, int64_t segment, int64_t hop) {
    std::vector<int64_t> starts;
    for (int64_t start = 0; start <= std::max<int64_t>(samples - segment, 0); start += hop) starts.push_back(start);
    if (starts.back() + segment < samples) starts.push_back(samples - segment);
    return starts;
}

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
public:
    Session(runtime::TaskSpec task, runtime::SessionOptions options, std::shared_ptr<const Assets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, "deformer", "DeFormer");
        if (task.task != runtime::VoiceTaskKind::SourceSeparation || task.mode != runtime::RunMode::Offline)
            throw std::runtime_error("DeFormer supports offline source separation");
        const auto storage = runtime::parse_tensor_storage_option(options.options, "deformer.weight_type", Storage::F32,
                                                                  {Storage::F32, Storage::F16});
        const auto start = std::chrono::steady_clock::now();
        runtime_ = std::make_unique<Runtime>(assets_, execution_context(), storage);
        debug::timing_log_scalar("deformer.session_init_ms", debug::elapsed_ms(start));
    }
    std::string family() const override { return "deformer"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        if (!request.audio || request.audio->sample_rate <= 0 || request.audio->channels < 1 || request.audio->channels > 2)
            throw std::runtime_error("DeFormer requires mono or stereo audio");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("DeFormer run");
        runtime::validate_spec_backed_request_options(request.options, *contract_, "DeFormer");
        if (!request.audio_input) throw std::runtime_error("DeFormer requires audio input");
        const auto start = std::chrono::steady_clock::now();
        const auto & input = *request.audio_input;
        const auto & c = assets_->config;
        if (input.sample_rate <= 0 || input.channels < 1 || input.channels > 2 || input.samples.empty() ||
            input.samples.size() % static_cast<size_t>(input.channels) != 0)
            throw std::runtime_error("Invalid DeFormer input audio");
        const float overlap = runtime::parse_finite_float_option(request.options, {"audio_chunk_overlap_sec"}).value_or(2.0F);
        const double segment_sec = static_cast<double>(c.segment_samples) / c.sample_rate;
        if (overlap < 0.0F || overlap >= segment_sec)
            throw std::runtime_error("DeFormer audio_chunk_overlap_sec must be in [0, 4)");

        // Bring the input to the model format: planar stereo at 44.1 kHz.
        const int64_t input_frames = static_cast<int64_t>(input.samples.size()) / input.channels;
        if (input.channels == 1)
            std::cerr << "[deformer] mono input duplicated to stereo; the model was trained on stereo\n";
        const auto stereo = input.channels == 1
            ? audio::duplicate_mono_to_interleaved_channels(input.samples, static_cast<int>(c.channels)) : input.samples;
        auto planar = audio::deinterleave_to_planar_channels(stereo, static_cast<int>(c.channels));
        const bool resample = input.sample_rate != c.sample_rate;
        if (resample) planar = resample_planar(planar, input_frames, input.sample_rate, c.sample_rate);
        const int64_t frames = static_cast<int64_t>(planar.size()) / c.channels;

        // Whole-song overlap-add with a Hann window floored at 1e-2, normalized by the realized weight sum.
        const int64_t segment = c.segment_samples;
        const int64_t padded = std::max(frames, segment);
        const int64_t hop = std::max<int64_t>(1, std::llround(static_cast<double>(segment) * (1.0 - overlap / segment_sec)));
        const auto starts = window_starts(padded, segment, hop);
        std::vector<float> weight(static_cast<size_t>(segment));
        for (int64_t i = 0; i < segment; ++i)
            weight[static_cast<size_t>(i)] = std::max(1e-2F, static_cast<float>(
                0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(segment))));
        const int64_t lanes = c.slots() * c.channels;
        std::vector<float> accum(static_cast<size_t>(lanes * padded), 0.0F), norm(static_cast<size_t>(padded), 0.0F);
        std::vector<float> chunk(static_cast<size_t>(c.channels * segment));
        for (size_t i = 0; i < starts.size(); ++i) {
            const auto offset = starts[i];
            std::fill(chunk.begin(), chunk.end(), 0.0F);
            for (int64_t ch = 0; ch < c.channels; ++ch) {
                const auto valid = std::min(segment, frames - offset);
                if (valid > 0)
                    std::copy_n(planar.begin() + ch * frames + offset, valid, chunk.begin() + ch * segment);
            }
            const auto separated = runtime_->separate_window(chunk);
            const audio::AudioChunkSpan span{static_cast<int64_t>(i), offset, segment, offset, 0};
            audio::overlap_add_planar_chunk(accum, norm, separated, lanes, padded, span, weight,
                                            audio::AudioChunkCounterMode::SharedAcrossLanes);
        }
        audio::normalize_overlap_added_planar(accum, norm, lanes, padded, audio::AudioChunkCounterMode::SharedAcrossLanes);
        debug::timing_log_scalar("deformer.windows", static_cast<double>(starts.size()));

        runtime::TaskResult result;
        for (int64_t k = 0; k < c.slots(); ++k) {
            std::vector<float> stem(static_cast<size_t>(c.channels * frames));
            for (int64_t ch = 0; ch < c.channels; ++ch)
                std::copy_n(accum.begin() + (k * c.channels + ch) * padded, frames, stem.begin() + ch * frames);
            int64_t stem_frames = frames;
            if (resample) {
                stem = resample_planar(stem, frames, c.sample_rate, input.sample_rate);
                stem_frames = static_cast<int64_t>(stem.size()) / c.channels;
            }
            const int64_t keep = std::min(stem_frames, input_frames);
            std::vector<float> trimmed(static_cast<size_t>(c.channels * input_frames), 0.0F);
            for (int64_t ch = 0; ch < c.channels; ++ch)
                std::copy_n(stem.begin() + ch * stem_frames, keep, trimmed.begin() + ch * input_frames);
            runtime::AudioBuffer buffer{input.sample_rate, static_cast<int>(c.channels),
                audio::interleave_planar_channels(trimmed, static_cast<int>(c.channels), input_frames)};
            result.named_audio_outputs.push_back({c.sources[static_cast<size_t>(k)], std::move(buffer), {}});
        }
        const double wall_ms = debug::elapsed_ms(start);
        debug::timing_log_scalar("session.wall_ms", wall_ms);
        debug::timing_log_scalar("deformer.rtf", wall_ms / 1000.0 / (static_cast<double>(input_frames) / input.sample_rate));
        return result;
    }

private:
    // torchaudio.functional.resample defaults (sinc_interp_hann, width 6, rolloff 0.99), per channel.
    std::vector<float> resample_planar(const std::vector<float> & planar, int64_t frames, int from, int to) const {
        std::vector<float> out;
        for (int64_t ch = 0; ch < assets_->config.channels; ++ch) {
            const std::vector<float> channel(planar.begin() + ch * frames, planar.begin() + (ch + 1) * frames);
            const auto resampled = audio::resample_mono_torchaudio_sinc_hann(channel, from, to);
            out.insert(out.end(), resampled.begin(), resampled.end());
        }
        return out;
    }

    runtime::TaskSpec task_;
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<Runtime> runtime_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_deformer_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "deformer";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const Assets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::deformer
