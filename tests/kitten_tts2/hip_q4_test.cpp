#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/runtime/registry.h"
#include "test_assert.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>

int main(int argc, char ** argv) {
    using namespace engine;
    using test::require;
    try {
        require(argc == 2, "usage: kitten_tts2_hip_q4_test MODEL.gguf");
        if (!std::filesystem::exists(argv[1])) {
            std::cout << "SKIP: missing Kitten TTS 2 Q4_0 GGUF: " << argv[1] << '\n';
            return 77;
        }
        const auto devices = core::list_backend_devices();
        if (std::none_of(devices.begin(), devices.end(), [](const auto & d) { return d.backend_option == "hip"; })) {
            std::cout << "SKIP: no HIP device\n";
            return 77;
        }

        // This prompt triggered overflow at layer 27 on the first single-token decode on gfx1150.
        constexpr auto down = "language_model/model.layers.27.mlp.down_proj.weight";
        using Type = assets::TensorStorageType;
        require(assets::resolve_tensor_storage_type(*assets::open_tensor_source(argv[1]), down, Type::Native) == Type::Q4_0,
            "expected a Kitten TTS 2 GGUF with Q4_0 down projections");

        runtime::ModelLoadRequest load;
        load.model_path = argv[1];
        load.family_hint = "kitten_tts2";
        auto registry = runtime::make_default_registry();
        auto model = registry.load(load);
        runtime::TaskRequest request;
        request.text_input = runtime::Transcript{"Hello there. This is a test of Kitten speech.", "en"};
        request.options = {{"voice_id", "Bruno"}, {"seed", "1234"}, {"max_tokens", "32"}};
        for (const auto * type : {"native", "q4_0"}) {
            std::cout << "kitten_tts2.weight_type=" << type << '\n';
            runtime::SessionOptions options;
            options.backend.type = core::BackendType::Hip;
            options.options["kitten_tts2.weight_type"] = type;
            auto session = model->create_task_session({runtime::VoiceTaskKind::Tts, runtime::RunMode::Offline}, options);
            session->prepare(runtime::build_preparation_request(request));
            auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(session.get());
            require(offline != nullptr, "expected an offline TTS session");
            const auto result = offline->run(request);
            require(result.audio_output && result.audio_output->samples.size() >= 2400, "missing or short audio");
            const auto & samples = result.audio_output->samples;
            double energy = 0;
            for (double sample : samples) energy += sample * sample;
            require(std::isfinite(energy), "non-finite audio");
            require(energy / samples.size() >= 1e-8, "silent audio");
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
