#include "engine/community_models/haru/session.h"

#include "engine/community_models/haru/conversation.h"
#include "engine/framework/audio/conversion.h"
#include "engine/framework/chat/session.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/moe_options.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <memory>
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

class HaruSession final : public runtime::RuntimeSessionBase, public chat::TaskSession {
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
        storage_ = runtime::parse_tensor_storage_option(options.options, "haru.weight_type", TensorStorageType::Native,
            {TensorStorageType::F32, TensorStorageType::F16, TensorStorageType::Native});
        const auto hop = assets_->package.codec.frame_samples;
        bind_chat("Haru", [this, hop](const runtime::TaskRequest & request, chat::HistoryMode) {
            require_prepared("Haru conversation");
            runtime::validate_spec_backed_request_options(request.options, *contract_, "Haru");
            chat::UserTurn turn;
            turn.output_sample_rate = sample_rate;
            turn.duplex = [this, hop, options = generation_options(request)]() mutable {
                auto conversation = std::make_shared<Conversation>(*model_, std::move(options));
                chat::DuplexPcmSource source;
                source.input_rate = sample_rate;
                source.frame_samples = hop;
                source.start = [conversation] { return event_for(conversation->start()); };
                source.advance = [conversation](std::vector<float> frame) {
                    return event_for(conversation->step(std::move(frame)));
                };
                return std::make_unique<chat::Duplex>(std::move(source));
            };
            return turn;
        }, {runtime::StreamingInputKind::AudioChunks, runtime::StreamingOutputKind::FinalResult,
            hop, static_cast<double>(hop) / sample_rate});
    }

    ~HaruSession() override { reset(); }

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

private:
    runtime::TaskSpec task_;
    std::shared_ptr<const LoadedAssets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    assets::TensorStorageType storage_;
    std::vector<size_t> cpu_expert_layers_;
    std::unique_ptr<ConversationRuntime> model_;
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
