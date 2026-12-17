#include "engine/models/longcat_audiodit2/loader.h"
#include "engine/models/longcat_audiodit2/assets.h"
#include "engine/models/longcat_audiodit2/frontend.h"
#include "engine/models/longcat_audiodit2/denoiser.h"
#include "engine/framework/codecs/wav_vae_runtime.h"
#include "engine/framework/audio/resampling.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/sampling/torch_random.h"
#include "engine/framework/text/chunking.h"
#include <algorithm>
#include <cmath>
#include <chrono>
namespace engine::models::longcat_audiodit2 {
namespace {
class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
    runtime::TaskSpec task_;
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    assets::TensorStorageType storage_;
    std::unique_ptr<Frontend> frontend_;
    std::unique_ptr<Denoiser> denoiser_;
    std::unique_ptr<codecs::WavVaeRuntime> codec_;

  public:
    Session(runtime::TaskSpec task, const runtime::SessionOptions &options, std::shared_ptr<const Assets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)),
          storage_(assets::parse_tensor_storage_type(
              runtime::find_option(options.options, {"longcat_audiodit2.weight_type", "weight_type"}).value_or("native"))) {
        runtime::validate_spec_backed_session_options(options, *contract_, "longcat_audiodit2", "LongCat-AudioDiT2");
        if (task.mode != runtime::RunMode::Offline ||
            (task.task != runtime::VoiceTaskKind::Tts && task.task != runtime::VoiceTaskKind::VoiceCloning))
            throw runtime::InvalidRequestError("LongCat-AudioDiT2 supports offline TTS and voice cloning");
    }
    std::string family() const override { return "longcat_audiodit2"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest &) override {
        if (!frontend_) {
            auto &e = execution_context();
            auto frontend = std::make_unique<Frontend>(e, assets_, storage_);
            auto denoiser = std::make_unique<Denoiser>(e, assets_, storage_);
            codecs::WavVaeRuntimeOptions codec_options;
            codec_options.release_inactive_buffers = true;
            auto codec = std::make_unique<codecs::WavVaeRuntime>(assets_->weights, e, assets_->vae, codec_options);
            frontend_ = std::move(frontend);
            denoiser_ = std::move(denoiser);
            codec_ = std::move(codec);
        }
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest &request) override {
        require_prepared("LongCat-AudioDiT2 synthesis");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_,
                                                      "LongCat-AudioDiT2");
        if (!request.text_input || request.text_input->text.empty())
            throw runtime::InvalidRequestError("LongCat-AudioDiT2 requires text");
        const auto started = std::chrono::steady_clock::now();
        auto &e = execution_context();
        const auto seed = runtime::parse_u32_option(request.options, {"seed"}).value_or(1024);
        const auto policy = sampling::resolve_torch_cuda_sampling_policy(
            e.backend_type(), e.config().device, "longcat_audiodit2.rng", "LongCat-AudioDiT2",
            sampling::TorchCudaSamplingPolicyFailureMode::FallbackToDefault);
        uint64_t offset = 0;
        const auto noise = [&](size_t count) {
            auto values = sampling::generate_torch_cuda_tensor_iterator_randn(count, seed, offset, policy);
            offset += sampling::torch_cuda_tensor_iterator_offset_blocks(count, policy);
            return values;
        };
        const auto normalization = runtime::find_option(request.options, {"text_normalization"});
        const bool text_normalization = !normalization || runtime::parse_bool_option(*normalization, "text_normalization");
        const auto normalization_language = runtime::find_option(request.options, {"text_normalization_language"})
                                                .value_or("auto");
        const auto full_text = normalize_text(request.text_input->text, text_normalization, normalization_language);
        if (estimate_seconds(full_text) <= 0)
            throw runtime::InvalidRequestError("LongCat-AudioDiT2 requires non-whitespace text");
        auto reference_text = normalize_text(runtime::find_option(request.options, {"reference_text"}).value_or(""),
                                             text_normalization, normalization_language);
        if (text_normalization) {
            debug::trace_log_scalar("longcat_audiodit2.text.normalized", std::string_view(full_text));
            debug::trace_log_scalar("longcat_audiodit2.reference.normalized", std::string_view(reference_text));
        }
        const runtime::AudioBuffer *audio = nullptr;
        if (request.voice && request.voice->speaker && request.voice->speaker->audio)
            audio = &*request.voice->speaker->audio;
        if ((audio != nullptr) != !reference_text.empty())
            throw runtime::InvalidRequestError(
                "LongCat-AudioDiT2 voice cloning requires both voice-ref and reference_text");
        if (task_.task == runtime::VoiceTaskKind::VoiceCloning && !audio)
            throw runtime::InvalidRequestError("LongCat-AudioDiT2 voice cloning requires reference audio");
        std::vector<float> prompt;
        int64_t prompt_frames = 0;
        double reference_seconds = 0;
        if (audio) {
            if (audio->sample_rate <= 0 || audio->channels <= 0 || audio->samples.empty() ||
                audio->samples.size() % static_cast<size_t>(audio->channels))
                throw runtime::InvalidRequestError("LongCat-AudioDiT2 reference audio is invalid");
            if (audio->samples.size() / static_cast<size_t>(audio->channels) /
                    static_cast<double>(audio->sample_rate) >= assets_->max_duration)
                throw runtime::InvalidRequestError("LongCat reference exhausts the 60-second context");
            std::vector<float> mono(audio->samples.size() / static_cast<size_t>(audio->channels));
            for (size_t i = 0; i < mono.size(); ++i)
                for (int c = 0; c < audio->channels; ++c)
                    mono[i] += audio->samples[i * static_cast<size_t>(audio->channels) + static_cast<size_t>(c)] /
                               audio->channels;
            if (audio->sample_rate != assets_->sample_rate)
                mono = audio::resample_mono_torchaudio_sinc_hann(mono, audio->sample_rate, assets_->sample_rate,
                                                                 audio::torchaudio_sinc_hann_float32_options());
            float peak = 0;
            for (auto v : mono) {
                if (!std::isfinite(v))
                    throw runtime::InvalidRequestError("LongCat reference audio must be finite");
                peak = std::max(peak, std::abs(v));
            }
            for (auto &v : mono)
                v = std::clamp(v * (std::pow(10.f, -6.f / 20.f) / (peak + 1e-8f)), -1.f, 1.f);
            const size_t hop = static_cast<size_t>(assets_->hop);
            mono.resize(mono.size() + (hop - mono.size() % hop) % hop + 3 * hop, 0);
            const auto moments = codec_->encode_moments(mono);
            const auto total = static_cast<int64_t>(moments.size()) / (2 * assets_->latent);
            prompt_frames = total - 3;
            if (prompt_frames <= 0)
                throw runtime::InvalidRequestError("LongCat reference must contain at least one latent frame");
            reference_seconds = prompt_frames * static_cast<double>(assets_->hop) / assets_->sample_rate;
            const auto random = noise(static_cast<size_t>(assets_->latent * total));
            prompt.resize(static_cast<size_t>(prompt_frames * assets_->latent));
            const float scale =
                static_cast<float>(assets_->config.require("synthesis").require("vae").require("scale").as_number());
            for (int64_t c = 0; c < assets_->latent; ++c)
                for (int64_t t = 0; t < prompt_frames; ++t) {
                    const auto index = static_cast<size_t>(c * total + t);
                    const float parameter = moments[static_cast<size_t>((c + assets_->latent) * total + t)];
                    const float stdev = std::max(parameter, 0.f) + std::log1p(std::exp(-std::abs(parameter))) + 1e-4f;
                    prompt[static_cast<size_t>(t * assets_->latent + c)] =
                        (moments[index] + random[index] * stdev) / scale;
                }
        }
        if (reference_seconds >= assets_->max_duration)
            throw runtime::InvalidRequestError("LongCat reference exhausts the 60-second context");
        double duration_scale = 1;
        if (!prompt.empty()) {
            const double estimate = estimate_seconds(reference_text);
            if (estimate > 0)
                duration_scale = std::min(1.5, std::max(1., reference_seconds / estimate));
        }
        const auto safe_budget =
            static_cast<int64_t>((assets_->max_duration - reference_seconds) / (.21 * duration_scale));
        if (safe_budget < 1)
            throw runtime::InvalidRequestError("LongCat reference leaves no text context");
        const auto budget = std::min(safe_budget, text::parse_text_chunk_size_override(request.options).value_or(200));
        const auto chunks = text::split_text_chunks(
            full_text, budget,
            text::parse_text_chunk_mode_override(request.options).value_or(text::TextChunkMode::Default));
        runtime::TaskResult output;
        output.audio_output = runtime::AudioBuffer{assets_->sample_rate, 1, {}};
        debug::trace_log_scalar("longcat_audiodit2.text_chunk_count", static_cast<int64_t>(chunks.size()));
        for (const auto &text : chunks) {
            auto duration = std::min(estimate_seconds(text), assets_->max_duration - reference_seconds);
            duration *= duration_scale;
            const auto explicit_duration =
                runtime::parse_positive_finite_float_option(request.options, {"duration_sec"});
            if (explicit_duration)
                duration = *explicit_duration;
            if (duration > assets_->max_duration - reference_seconds)
                throw runtime::InvalidRequestError("LongCat duration_sec plus reference exceeds the 60-second context");
            const auto maximum = static_cast<int64_t>(assets_->max_duration * assets_->sample_rate / assets_->hop);
            const auto frames = std::min(
                maximum, std::max(int64_t{1}, static_cast<int64_t>(duration * assets_->sample_rate / assets_->hop)) +
                             prompt_frames);
            if (frames <= prompt_frames)
                throw runtime::InvalidRequestError("LongCat reference leaves no generation frames");
            std::string conditioning = text;
            if (audio) {
                const bool space =
                    !reference_text.empty() && std::string(",.?!").find(reference_text.back()) != std::string::npos;
                conditioning = reference_text + (space ? " " : "") + text;
            }
            const auto embedding = frontend_->encode(conditioning);
            std::vector<float> reference(static_cast<size_t>(frames * assets_->latent), 0);
            std::copy(prompt.begin(), prompt.end(), reference.begin());
            denoiser_->prepare(embedding, static_cast<int64_t>(frontend_->tokens().size()), reference, frames);
            auto result = reference;
            for (int64_t step = 0; step < assets_->steps; ++step) {
                const float time = static_cast<float>(step) / static_cast<float>(assets_->steps);
                const auto random = noise(result.size());
                std::vector<float> latent(result.size());
                for (size_t i = 0; i < latent.size(); ++i)
                    latent[i] = (1 - time) * random[i] + time * result[i];
                const auto velocity = denoiser_->predict(latent, time);
                for (size_t i = 0; i < result.size(); ++i)
                    result[i] = latent[i] + (1 - time) * velocity[i];
                std::copy(prompt.begin(), prompt.end(), result.begin());
            }
            const auto target_frames = frames - prompt_frames;
            std::vector<float> planar(static_cast<size_t>(target_frames * assets_->latent));
            for (int64_t t = 0; t < target_frames; ++t)
                for (int64_t c = 0; c < assets_->latent; ++c)
                    planar[static_cast<size_t>(c * target_frames + t)] =
                        result[static_cast<size_t>((t + prompt_frames) * assets_->latent + c)];
            runtime::append_audio_buffer(
                *output.audio_output,
                runtime::AudioBuffer{assets_->sample_rate, 1, codec_->decode(planar, target_frames)});
            debug::timing_log_scalar("longcat_audiodit2.seed", static_cast<int64_t>(seed));
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return output;
    }
};
} // namespace
std::shared_ptr<runtime::IVoiceModelLoader> make_longcat_audiodit2_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "longcat_audiodit2";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec &t, const runtime::SessionOptions &o,
                               std::shared_ptr<const Assets> a, std::shared_ptr<const model_spec::ModelContract> c) {
        return std::make_unique<Session>(t, o, std::move(a), std::move(c));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
} // namespace engine::models::longcat_audiodit2
