#include "engine/community_models/zonos3_small/loader.h"

#include "engine/community_models/zonos3_small/session.h"
#include "engine/framework/runtime/spec_backed_model.h"

#include <stdexcept>
#include <utility>

namespace engine::models::zonos3 {

std::shared_ptr<runtime::IVoiceModelLoader> make_zonos3_small_loader() {
    runtime::SpecBackedVoiceModelConfig<small::Assets> config;
    config.family = "zonos3_small";
    config.load_assets = small::load_assets;
    // Speech streams; transcription is offline only.
    config.refine_capabilities = [](const small::Assets &, runtime::CapabilitySet & capabilities) {
        for (auto & task : capabilities.supported_tasks) {
            if (task.task == runtime::VoiceTaskKind::Asr) task.modes = {runtime::RunMode::Offline};
        }
    };
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const small::Assets> assets,
                               std::shared_ptr<const engine::model_spec::ModelContract> contract)
        -> std::unique_ptr<runtime::IVoiceTaskSession> {
        // Published GGUFs embed a contract that predates this option. Session validates its value.
        if (options.options.count("zonos3_small.reuse_prefill") &&
            !contract->session_option_keys.count("zonos3_small.reuse_prefill")) {
            auto validation = options;
            validation.options.erase("zonos3_small.reuse_prefill");
            runtime::validate_spec_backed_session_options(validation, *contract, "zonos3_small", "ZONOS3-Small");
        } else {
            runtime::validate_spec_backed_session_options(options, *contract, "zonos3_small", "ZONOS3-Small");
        }
        return std::make_unique<small::Session>(task, options, std::move(assets), std::move(contract));
    };
    // The package directory holds several GGUFs, so the model path names the backbone; its companions resolve next
    // to it.
    config.package_load = [](const assets::ModelPackage & package) {
        for (const auto & file : package.files) {
            const auto name = file.filename().string();
            if (name.rfind("backbone-", 0) == 0 && file.extension() == ".gguf") {
                return runtime::PackageLoadTarget{"zonos3_small", package.root / file, {}, {}};
            }
        }
        throw std::runtime_error("ZONOS3-Small package has no backbone-*.gguf");
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::zonos3
