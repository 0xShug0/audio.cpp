// VoxCPM2 step-input test (model test: needs a VoxCPM2 checkpoint). Exits non-zero when a check fails.
//
// The generator uploads the DiT estimator's conditioning (mu, cond) once per patch and runs the nine CFM steps of
// the patch on it, and with voxcpm2.mem_saver (the default) its graphs come from the shared graph allocator. These
// checks catch an input whose memory the allocator hands to another tensor between computes, which would change
// every estimator call after the first:
//   - mem_saver: a request with voxcpm2.mem_saver=true (graph-allocated inputs) gives the same samples, bit for
//     bit, as with voxcpm2.mem_saver=false (inputs in their own buffer).
//   - repeat: the same request again in the mem_saver session gives the same samples (graphs are rebuilt per
//     request).
//   - repeat without mem_saver: the retained prefill graph preserves its position IDs across requests.
//
// Usage (one command; the CPU backend needs no GPU):
//   voxcpm2_step_inputs_test --model models/VoxCPM2-GGUF/voxcpm2-q8_0.gguf [--backend cpu|cuda] [--device 0]
//     [--threads 8]

#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

namespace rt = engine::runtime;

std::optional<std::string> find_arg(int argc, char ** argv, const std::string & name) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return std::string(argv[i + 1]);
        }
    }
    return std::nullopt;
}

engine::core::BackendType parse_backend(const std::string & value) {
    if (value == "cpu") return engine::core::BackendType::Cpu;
    if (value == "cuda") return engine::core::BackendType::Cuda;
    throw std::runtime_error("voxcpm2_step_inputs_test: --backend must be cpu or cuda");
}

int failures = 0;

void check(bool ok, const std::string & what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << "\n";
    if (!ok) ++failures;
}

bool identical(const rt::TaskResult & lhs, const rt::TaskResult & rhs) {
    return lhs.audio_output.has_value() && rhs.audio_output.has_value() &&
        !lhs.audio_output->samples.empty() && lhs.audio_output->samples == rhs.audio_output->samples;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const auto model_path = find_arg(argc, argv, "--model");
        if (!model_path) {
            std::cerr << "usage: voxcpm2_step_inputs_test --model <gguf|dir> [--backend cpu|cuda] [--device 0]"
                         " [--threads 8]\n";
            return 2;
        }
        rt::ModelLoadRequest load_request;
        load_request.model_path = *model_path;
        load_request.family_hint = "voxcpm2";
        auto registry = std::make_unique<rt::ModelRegistry>(rt::make_default_registry());
        auto model = registry->load(load_request);

        // Public-domain text (Melville), a few patches long.
        rt::TaskRequest request;
        request.text_input = rt::Transcript{"Call me Ishmael. Some years ago, never mind how long precisely.", ""};
        request.options["seed"] = "7";

        const auto run_with = [&](const std::string & mem_saver, int requests) {
            rt::SessionOptions session_options;
            session_options.backend.type = parse_backend(find_arg(argc, argv, "--backend").value_or("cpu"));
            session_options.backend.device = std::stoi(find_arg(argc, argv, "--device").value_or("0"));
            session_options.backend.threads = std::stoi(find_arg(argc, argv, "--threads").value_or("8"));
            session_options.options["voxcpm2.mem_saver"] = mem_saver;
            auto session = model->create_task_session(rt::TaskSpec{rt::VoiceTaskKind::Tts, rt::RunMode::Offline},
                                                      session_options);
            auto * offline = dynamic_cast<rt::IOfflineVoiceTaskSession *>(session.get());
            if (offline == nullptr) {
                throw std::runtime_error("VoxCPM2 session must implement run()");
            }
            session->prepare(rt::build_preparation_request(request));
            std::vector<rt::TaskResult> results;
            for (int i = 0; i < requests; ++i) {
                results.push_back(offline->run(request));
            }
            return results;
        };

        const auto saver = run_with("true", 2);
        const auto full = run_with("false", 2);
        std::cout << "  samples: " << (saver[0].audio_output ? saver[0].audio_output->samples.size() : 0) << "\n";
        check(identical(saver[0], full[0]), "mem_saver: mem_saver=true equals mem_saver=false");
        check(identical(saver[1], saver[0]), "repeat: the same request again in the mem_saver session");
        check(identical(full[1], full[0]), "repeat: the same request again without mem_saver");
    } catch (const std::exception & error) {
        std::cerr << "voxcpm2_step_inputs_test: " << error.what() << "\n";
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
