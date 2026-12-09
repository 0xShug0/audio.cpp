#include "engine/community_models/haru/session.h"

#include "engine/community_models/haru/conversation.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/audio/streaming_resampler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/moe_options.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine::community_models::haru {
namespace {

constexpr const char * family_name = "haru";
constexpr int sample_rate = 24000;

struct LoadedAssets {
    assets::ResourceBundle resources;
    PackageAssets package;
};

std::vector<size_t> resolve_cpu_expert_layers(const runtime::SessionOptions & options, const BackboneConfig & backbone) {
    const moe::EngineConfig defaults;
    auto config = runtime::resolve_moe_options(options.options, family_name, defaults,
        static_cast<size_t>(backbone.decoder.layers));
    const auto & placement = config.policies.placement;
    const auto & eviction = config.policies.eviction;
    const bool zero_cpu_share = options.options.count("moe_cpu_share") &&
        runtime::parse_finite_float_option(options.options, {"moe_cpu_share"}).value() == 0.0F;
    const bool default_placement = placement.name == defaults.policies.placement.name && placement.parameters.empty();
    if (config.residency != defaults.residency ||
        config.map_cpu_experts || config.pin_host_weights ||
        config.cache_slots != defaults.cache_slots || config.read_threads != defaults.read_threads ||
        (!default_placement && !zero_cpu_share) ||
        eviction.name != defaults.policies.eviction.name || !eviction.parameters.empty()) {
        throw runtime::InvalidRequestError(
            "Haru supports resident expert layers; disk staging and custom MoE policies are unsupported");
    }
    if (!backbone.iq_moe && !config.cpu_layers.empty()) {
        throw runtime::InvalidRequestError("Haru CPU expert placement requires an IQ 122B package");
    }
    return std::move(config.cpu_layers);
}

ConversationOptions generation_options(const runtime::TaskRequest & request) {
    ConversationOptions options;
    options.system_prompt = runtime::find_option(request.options, {"system_prompt"})
        .value_or(request.text_input ? request.text_input->text : "");
    const auto seed = runtime::parse_u32_option(request.options, {"seed"});
    options.seed = seed ? *seed : std::random_device{}();
    options.guidance_scale = runtime::parse_finite_float_option(request.options, {"guidance_scale"})
        .value_or(options.guidance_scale);
    options.temperature = runtime::parse_finite_float_option(request.options, {"temperature"})
        .value_or(options.temperature);
    options.top_p = runtime::parse_finite_float_option(request.options, {"top_p"}).value_or(options.top_p);
    options.top_k = runtime::parse_i64_option(request.options, {"top_k"}).value_or(options.top_k);
    options.max_frames = runtime::parse_i64_option(request.options, {"max_frames"}).value_or(options.max_frames);
    options.eop_bias = runtime::parse_finite_float_option(request.options, {"eop_bias"}).value_or(options.eop_bias);
    if (const auto value = runtime::find_option(request.options, {"speak_first"})) {
        options.speak_first = runtime::parse_bool_option(*value, "speak_first");
    }
    if (request.voice && request.voice->speaker) {
        const auto & speaker = *request.voice->speaker;
        if (speaker.audio) {
            const auto & clip = *speaker.audio;
            options.reference_mono_24k = audio::convert_interleaved_audio_to_mono_linear_resampled(
                clip.samples, clip.sample_rate, clip.channels, sample_rate);
        } else if (speaker.cached_voice_id) {
            throw runtime::InvalidRequestError("Haru speaker reference requires audio");
        }
    }
    return options;
}

runtime::StreamEvent event_for(Frame frame) {
    runtime::StreamEvent event;
    event.audio_output = std::move(frame.audio);
    if (!frame.text.empty()) event.partial_text = runtime::Transcript{std::move(frame.text), ""};
    event.is_final = frame.done;
    return event;
}

void append_output(runtime::StreamEvent & output, const runtime::StreamEvent & chunk) {
    if (chunk.audio_output) {
        if (output.audio_output) runtime::append_audio_buffer(*output.audio_output, *chunk.audio_output);
        else output.audio_output = chunk.audio_output;
    }
    if (chunk.partial_text) {
        if (output.partial_text) output.partial_text->text += chunk.partial_text->text;
        else output.partial_text = chunk.partial_text;
    }
    output.is_final = output.is_final || chunk.is_final;
}

runtime::TaskResult collect_result(runtime::StreamEvent output) {
    runtime::TaskResult result;
    result.audio_output = std::move(output.audio_output);
    result.text_output = std::move(output.partial_text).value_or(runtime::Transcript{});
    return result;
}

class HaruSession final : public runtime::RuntimeSessionBase,
                          public runtime::IOfflineVoiceTaskSession,
                          public runtime::IStreamingVoiceTaskSession {
public:
    HaruSession(runtime::TaskSpec task, runtime::SessionOptions options,
        std::shared_ptr<const LoadedAssets> loaded, std::shared_ptr<const model_spec::ModelContract> contract)
        : runtime::RuntimeSessionBase(options), task_(task), assets_(std::move(loaded)), contract_(std::move(contract)) {
        if (!assets_ || !contract_) throw std::invalid_argument("Haru session requires model assets and spec");
        if (task_.task != runtime::VoiceTaskKind::SpeechToSpeech) {
            throw runtime::InvalidRequestError("Haru requires a speech-to-speech task");
        }
        runtime::validate_spec_backed_session_options(options, *contract_, family_name, "Haru");
        cpu_expert_layers_ = resolve_cpu_expert_layers(options, *assets_->package.backbone);
        using assets::TensorStorageType;
        const auto storage = assets_->package.backbone->iq_moe ? TensorStorageType::Native : TensorStorageType::F32;
        storage_ = runtime::parse_tensor_storage_option(options.options, "haru.weight_type", storage,
            {TensorStorageType::F32, TensorStorageType::F16, TensorStorageType::Native});
    }

    std::string family() const override { return family_name; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }

    void prepare(const runtime::SessionPreparationRequest &) override {
        if (!model_) {
            model_ = std::make_unique<ConversationRuntime>(assets_->package, execution_context(), storage_,
                assets::TensorStorageType::F32, cpu_expert_layers_);
        }
        mark_prepared();
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        if (!request.audio_input) throw runtime::InvalidRequestError("Haru requires audio_input");
        const auto & input = *request.audio_input;
        if (input.sample_rate <= 0 || input.channels <= 0 || input.samples.empty() ||
            input.samples.size() % static_cast<size_t>(input.channels) != 0) {
            throw runtime::InvalidRequestError("Haru requires nonempty audio with a valid format");
        }
        auto options = request_options(request);
        const auto mono = audio::convert_interleaved_audio_to_mono_linear_resampled(
            input.samples, input.sample_rate, input.channels, sample_rate);
        Conversation conversation(*model_, std::move(options));
        auto output = event_for(conversation.start());
        const auto hop = frame_samples();
        // The opening frame counts toward the recording's rounded-up duration.
        for (size_t offset = 0; !output.is_final && mono.size() - offset > hop; offset += hop) {
            const auto first = mono.begin() + offset;
            append_output(output, event_for(conversation.step({first, first + hop})));
        }
        return collect_result(std::move(output));
    }

    runtime::StreamingPolicy streaming_policy() const override {
        const auto hop = assets_->package.codec.frame_samples;
        return {runtime::StreamingInputKind::AudioChunks, runtime::StreamingOutputKind::FinalResult,
            hop, static_cast<double>(hop) / sample_rate};
    }

    void set_stream_event_sink(runtime::StreamEventCallback sink) override { sink_ = std::move(sink); }

    void start_stream(const runtime::TaskRequest & request) override {
        if (run_mode() != runtime::RunMode::Streaming) {
            throw runtime::InvalidRequestError("Haru streaming requires a streaming session");
        }
        reset();
        auto options = request_options(request);
        auto conversation = std::make_unique<Conversation>(*model_, std::move(options));
        auto opening = event_for(conversation->start());
        if (sink_) sink_(opening);
        else opening_ = opening;
        output_ = std::move(opening);
        conversation_ = std::move(conversation);
    }

    std::optional<runtime::StreamEvent> next_stream_event() override {
        return std::exchange(opening_, std::nullopt);
    }

    runtime::StreamEvent process_audio_chunk(const runtime::AudioChunk & chunk) override {
        require_stream();
        if (chunk.sample_rate <= 0 || chunk.channels <= 0 ||
            chunk.samples.size() % static_cast<size_t>(chunk.channels) != 0) {
            throw runtime::InvalidRequestError("Haru input requires complete PCM samples");
        }
        if (!resampler_) {
            input_rate_ = chunk.sample_rate;
            input_channels_ = chunk.channels;
            resampler_.emplace(input_rate_, sample_rate);
        } else if (chunk.sample_rate != input_rate_ || chunk.channels != input_channels_) {
            throw runtime::InvalidRequestError("Haru input format changed during streaming");
        }
        auto event = output_.is_final ? runtime::StreamEvent{} :
            consume(resampler_->process(audio::mixdown_interleaved_to_mono_average(chunk.samples, chunk.channels)));
        if (!opening_) return event;
        auto opening = std::exchange(opening_, std::nullopt);
        append_output(*opening, event);
        return std::move(*opening);
    }

    runtime::TaskResult finalize() override {
        require_stream();
        runtime::StreamEvent tail;
        if (resampler_ && !output_.is_final) tail = consume(resampler_->process({}, true));
        auto result = collect_result(std::move(output_));
        reset();
        if (sink_ && tail.audio_output) sink_(tail);
        return result;
    }

    void reset() override {
        conversation_.reset();
        resampler_.reset();
        pending_.clear();
        opening_.reset();
        output_ = {};
    }

private:
    size_t frame_samples() const { return static_cast<size_t>(assets_->package.codec.frame_samples); }

    ConversationOptions request_options(const runtime::TaskRequest & request) const {
        require_prepared("Haru conversation");
        runtime::validate_spec_backed_request_options(request.options, *contract_, "Haru");
        return generation_options(request);
    }

    void require_stream() const {
        if (!conversation_) throw std::logic_error("Haru stream has not started");
    }

    runtime::StreamEvent consume(const std::vector<float> & samples) {
        pending_.insert(pending_.end(), samples.begin(), samples.end());
        const auto hop = frame_samples();
        runtime::StreamEvent output;
        size_t consumed = 0;
        while (!output.is_final && pending_.size() - consumed >= hop) {
            const auto first = pending_.begin() + consumed;
            append_output(output, event_for(conversation_->step({first, first + hop})));
            consumed += hop;
        }
        pending_.erase(pending_.begin(), output.is_final ? pending_.end() : pending_.begin() + consumed);
        append_output(output_, output);
        return output;
    }

    runtime::TaskSpec task_;
    std::shared_ptr<const LoadedAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    assets::TensorStorageType storage_;
    std::vector<size_t> cpu_expert_layers_;
    std::unique_ptr<ConversationRuntime> model_;
    std::unique_ptr<Conversation> conversation_;
    runtime::StreamEventCallback sink_;
    std::optional<audio::StreamingLinearResampler> resampler_;
    int input_rate_ = 0;
    int input_channels_ = 0;
    std::vector<float> pending_;
    std::optional<runtime::StreamEvent> opening_;
    runtime::StreamEvent output_;
};

}  // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_haru_loader() {
    runtime::SpecBackedVoiceModelConfig<LoadedAssets> config;
    config.family = family_name;
    config.load_assets = [](const std::filesystem::path & path) {
        auto resources = model_spec::load_resource_bundle_for_family(path, family_name);
        auto package = load_package(resources);
        if (!package.backbone) throw std::invalid_argument("Haru runtime requires a supported 4B or IQ 122B package");
        return std::make_shared<const LoadedAssets>(LoadedAssets{std::move(resources), std::move(package)});
    };
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                                std::shared_ptr<const LoadedAssets> assets,
                                std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<HaruSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::community_models::haru
