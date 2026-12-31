#include "engine/models/groovamusic/session.h"
#include "engine/models/groovamusic/producer.h"
#include "engine/models/groovamusic/vae.h"
#include "engine/framework/audio/waveform_ops.h"
#include "engine/framework/model_spec/package.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/streaming_tts_session.h"

namespace engine::models::groovamusic {

namespace {
Request parse_request(const runtime::TaskRequest & request, const Model & model,
                      const decltype(request.options) & opts) {
    using namespace runtime;

    Request r;
    const auto style = find_option(opts, {"style"}).value_or("");
    const auto lyrics = find_option(opts, {"lyrics"}).value_or(request.text_input ? request.text_input->text : "");
    if (style.empty())
        throw InvalidRequestError("GroovaMusic requires a style prompt");
    r.prompt = model.tokenizer->encode(style);
    r.prompt.insert(r.prompt.begin(), model.style_begin);
    r.prompt.push_back(model.style_end);
    const auto ids = model.tokenizer->encode(lyrics);
    if (ids.empty() || ids.front() != model.lyrics_begin)
        r.prompt.push_back(model.lyrics_begin);
    r.prompt.insert(r.prompt.end(), ids.begin(), ids.end());
    if (r.prompt.back() != model.lyrics_end)
        r.prompt.push_back(model.lyrics_end);
    r.seed = parse_u32_option(opts, {"seed"}).value_or(42);
    r.min_patches = parse_int_option(opts, {"min_patches"}).value_or(10);
    r.max_patches = parse_int_option(opts, {"max_patches"}).value_or(2500);
    r.steps = parse_int_option(opts, {"num_inference_steps"}).value_or(40);
    r.guidance = parse_finite_float_option(opts, {"guidance_scale"}).value_or(1.5f);
    const auto cot = find_option(opts, {"cot"}).value_or("off");
    const int limit = parse_int_option(opts, {"abc_max_tokens"}).value_or(3000);
    if (cot != "off" && cot != "full")
        throw InvalidRequestError("cot must be off or full");
    if (limit < 1 || limit > 8192)
        throw InvalidRequestError("abc_max_tokens must be in [1,8192]");
    r.abc_limit = cot == "full" ? limit : 0;
    r.temperature = parse_finite_float_option(opts, {"abc_temperature"}).value_or(0.8f);
    r.top_p = parse_finite_float_option(opts, {"abc_top_p"}).value_or(0.95f);
    r.switch_ratio = parse_finite_float_option(opts, {"apg_switch_ratio"}).value_or(0.5f);
    r.eta = parse_finite_float_option(opts, {"apg_eta"}).value_or(0);
    r.momentum = parse_finite_float_option(opts, {"apg_momentum"}).value_or(-0.5f);
    r.threshold = parse_finite_float_option(opts, {"apg_norm_threshold"}).value_or(0);
    r.zero_star = parse_bool_option(find_option(opts, {"use_cfg_zero_star"}).value_or("true"), "use_cfg_zero_star");
    if (r.steps < 1 || r.steps > 1000)
        throw InvalidRequestError("num_inference_steps must be in [1,1000]");
    if (r.guidance < 0 || r.threshold < 0 || r.switch_ratio < 0 || r.switch_ratio > 1)
        throw InvalidRequestError(
            "Expected nonnegative guidance_scale and apg_norm_threshold, apg_switch_ratio in [0,1]");
    if (r.temperature < 0 || r.top_p <= 0 || r.top_p > 1)
        throw InvalidRequestError("Expected nonnegative abc_temperature and abc_top_p in (0,1]");
    if (r.min_patches < 0 || r.max_patches <= r.min_patches ||
        static_cast<int64_t>(r.prompt.size()) + (r.abc_limit ? r.abc_limit + 2 : 0) + 1 + r.max_patches > model.context)
        throw InvalidRequestError("Invalid GroovaMusic request or prompt + ABC + patches exceed context");
    return r;
}

class Session final : public runtime::RuntimeSessionBase,
                      public runtime::IOfflineVoiceTaskSession,
                      public runtime::StreamingTtsSessionBase {
  public:
    Session(runtime::TaskSpec task, const runtime::SessionOptions & options, std::shared_ptr<const Model> model,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), model_(std::move(model)), contract_(std::move(contract)),
          tile_(runtime::parse_positive_i64_option(options.options, {"groovamusic.vae_tile_frames"}, 250)),
          overlap_(runtime::parse_i64_option(options.options, {"groovamusic.vae_tile_overlap_frames"}).value_or(50)) {
        runtime::validate_spec_backed_session_options(options, *contract_, family(), "GroovaMusic");
        if (tile_ > 750 || overlap_ < 0 || overlap_ > 250)
            throw runtime::InvalidRequestError(
                "Expected vae_tile_frames in [1,750] and vae_tile_overlap_frames in [0,250]");
        auto & e = execution_context();
        using B = core::BackendType;
        const auto b = e.backend_type();
        const int automatic = (b == B::Cuda || b == B::Hip || b == B::Vulkan) ? 256 : b == B::Metal ? 64 : 1;
        auto alignment =
            runtime::parse_positive_i64_option(options.options, {"groovamusic.kv_cache_alignment"}, automatic);
        if (alignment > model_->context)
            throw runtime::InvalidRequestError("kv_cache_alignment exceeds context");
        const auto attention = core::parse_attention_preference(
            runtime::find_option(options.options, {"groovamusic.attention"}).value_or("auto"), "attention");
        const auto plan = runtime::parse_exec_plan(options.options, "groovamusic.exec_plan",
                                                   {{"vae", "ggml", {{"ggml", {b, B::Cpu}, {}, {}, {}}}}});
        if (plan.at("vae").backend.value_or(b) != b)
            cpu_vae_ = std::make_unique<core::ExecutionContext>(core::BackendConfig{B::Cpu, 0, e.config().threads});
        using T = assets::TensorStorageType;
        const auto llm = runtime::parse_tensor_storage_option(
            options.options, "groovamusic.llm_weight_type", T::Native,
            {T::Native, T::F32, T::F16, T::BF16, T::Q8_0, T::Q4_0, T::Q4_K});
        const auto dit = runtime::parse_tensor_storage_option(
            options.options, "groovamusic.dit_weight_type", T::Native, {T::Native, T::F32, T::F16, T::Q8_0});
        auto decoder = model_->decoder;
        decoder.weight_storage_type = runtime::parse_tensor_storage_option(
            options.options, "groovamusic.vae_weight_type", T::Native, {T::Native, T::F32, T::F16});
        producer_ = std::make_unique<Producer>(e, *model_, alignment, attention, llm, dit);
        decoder_ = std::make_unique<MsVaeDecoder>(cpu_vae_ ? *cpu_vae_ : e, *model_->vae, "decoder", decoder);
    }
    std::string family() const override { return "groovamusic"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_,
                                                      "GroovaMusic");
        defaults_ = request.options;
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        if (run_mode() != runtime::RunMode::Offline)
            throw runtime::InvalidRequestError("Expected offline session");
        return synthesize(request, {});
    }

  private:
    void reset_stream_state() override {}
    runtime::TaskResult generate_stream(const runtime::TaskRequest & request) override {
        return synthesize(request, stream_event_sink());
    }
    runtime::TaskResult synthesize(const runtime::TaskRequest & request, const runtime::StreamEventCallback & sink) {
        require_prepared("GroovaMusic");
        const auto begin = std::chrono::steady_clock::now();
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_,
                                                      "GroovaMusic");
        auto opts = defaults_;
        for (const auto & [key, value] : request.options)
            opts[key] = value;
        const auto settings = parse_request(request, *model_, opts);
        const auto frames = runtime::parse_positive_i64_option(opts, {"stream_frames_per_event"}, 250);
        if (frames > 750)
            throw runtime::InvalidRequestError("stream_frames_per_event exceeds 750");
        auto policy = runtime::parse_streaming_audio_chunk_policy(
            runtime::find_option(opts, {"stream_chunk_policy"}).value_or("fixed"));
        const bool streaming = run_mode() == runtime::RunMode::Streaming;
        const auto count = streaming ? std::min(tile_, frames) : tile_;
        const auto context = static_cast<size_t>(overlap_);
        runtime::StreamingAudioController<float> audio;
        size_t received = 0;
        bool ended = false, last = false;
        runtime::StreamEventCallback publish;
        if (streaming)
            publish = [&](const runtime::StreamEvent & event) {
                if (!sink)
                    return;
                if (last) {
                    auto final = event;
                    final.is_final = true;
                    sink(final);
                } else
                    sink(event);
            };
        audio.begin(
            {streaming ? policy : runtime::StreamingAudioChunkPolicy::Fixed, size_t(count), 64, context, context},
            [&](const runtime::StreamingAudioWindow<float> & w) {
                auto pcm = decoder_->decode(w);
                audio::validate_finite_samples(pcm.samples, "GroovaMusic");
                if (streaming && w.first_frame == 0)
                    debug::timing_log_scalar("session.ttfa_ms", debug::elapsed_ms(begin));
                last = ended && w.first_frame + w.new_frames == received;
                return pcm;
            },
            publish);
        producer_->generate(settings, [&](const std::vector<float> & patch, bool final) {
            received += patch.size() / 64;
            ended = final;
            audio.push(patch);
        });
        runtime::TaskResult result;
        result.audio_output = audio.finish();
        debug::timing_log_scalar("groovamusic.vae_ms", audio.decode_ms());
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(begin));
        return result;
    }
    runtime::TaskSpec task_;
    std::shared_ptr<const Model> model_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    int64_t tile_, overlap_;
    decltype(runtime::TaskRequest::options) defaults_;
    std::unique_ptr<Producer> producer_;
    std::unique_ptr<core::ExecutionContext> cpu_vae_;
    std::unique_ptr<MsVaeDecoder> decoder_;
};
} // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_groovamusic_loader() {
    runtime::SpecBackedVoiceModelConfig<Model> config;
    config.family = "groovamusic";
    config.load_assets = [](const auto & path) { return std::make_shared<Model>(path); };
    config.create_session = [](const auto & task, const auto & options, auto model, auto contract) {
        return std::make_unique<Session>(task, options, std::move(model), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

} // namespace engine::models::groovamusic
