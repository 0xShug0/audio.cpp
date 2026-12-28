// Greedy-parity probe for MusicGen Small.
//
// Loads a converted GGUF, runs one greedy (temperature=0) text-to-music request,
// and writes the first prediction's combined logits plus the decoded waveform as
// raw F32 for tests/musicgen/compare.py. Greedy decoding is the only mode in which
// two implementations can be compared token for token; sampled takes differ by RNG
// stream even when both implementations are correct.

#include "engine/community_models/musicgen/pipeline.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/debug/profiler.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void write_f32(const std::string & path, const std::vector<float> & values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(reinterpret_cast<const char *>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
}

} // namespace

int main(int argc, char ** argv) {
    try {
        engine::core::BackendConfig config;
        config.type = engine::core::BackendType::Cpu;
        config.threads = 8;
        std::string model_path, prompt = "drum and bass", out_prefix = "musicgen_parity";
        float duration_sec = 2.0f;
        float guidance_scale = 3.0f;
        int repeats = 1;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            auto value = [&]() -> std::string {
                if (++i >= argc) throw std::runtime_error("Missing argument for " + flag);
                return argv[i];
            };
            if (flag == "--model") model_path = value();
            else if (flag == "--prompt") prompt = value();
            else if (flag == "--duration-sec") duration_sec = std::stof(value());
            else if (flag == "--guidance-scale") guidance_scale = std::stof(value());
            else if (flag == "--backend") {
                const std::string backend = value();
                if (backend == "cuda") config.type = engine::core::BackendType::Cuda;
                else if (backend == "vulkan") config.type = engine::core::BackendType::Vulkan;
                else if (backend != "cpu") throw std::runtime_error("Unknown backend");
            } else if (flag == "--threads") config.threads = std::stoi(value());
            else if (flag == "--repeat") repeats = std::stoi(value());
            else if (flag == "--out-prefix") out_prefix = value();
            else if (flag == "--log") engine::debug::configure_logging({true, value()});
            else throw std::runtime_error("Unknown argument: " + flag);
        }
        if (model_path.empty()) throw std::runtime_error("--model is required");

        const auto started = std::chrono::steady_clock::now();
        engine::core::ExecutionContext execution(config);
        const auto assets = engine::community_models::musicgen::load_musicgen_assets(model_path);
        engine::community_models::musicgen::MusicGenPipeline pipeline(assets, execution,
            engine::assets::TensorStorageType::Native);
        engine::community_models::musicgen::GenerationOptions options;
        options.duration_sec = duration_sec;
        options.guidance_scale = guidance_scale;
        options.temperature = 0.0f; // greedy: the parity configuration
        options.top_k = 0;
        options.seed = 42;
        engine::community_models::musicgen::GenerationInfo info;
        engine::runtime::AudioBuffer audio;
        for (int repeat = 0; repeat < repeats; ++repeat) {
            // Alternate duration on repeats to exercise graph rebuild + cache reset.
            // Fresh info per repeat so the written logits always describe the
            // same request as the written audio (the last repeat).
            if (repeat > 0) options.duration_sec = duration_sec * (1 + repeat);
            engine::community_models::musicgen::GenerationInfo current;
            audio = pipeline.generate(prompt, options, current);
            info = std::move(current);
            std::cout << "repeat=" << repeat << " samples=" << audio.samples.size() << '\n';
        }
        write_f32(out_prefix + "_first_logits.f32", info.first_logits);
        write_f32(out_prefix + "_audio.f32", audio.samples);
        std::cout << "samples=" << audio.samples.size()
                  << " sample_rate=" << audio.sample_rate
                  << " first_logits=" << info.first_logits.size() << '\n';
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
