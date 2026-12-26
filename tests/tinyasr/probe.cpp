// Writes the intermediate tensors of one audio span for comparison with a reference implementation.

#include "../../src/community_models/tinyasr/decoder.h"
#include "../../src/community_models/tinyasr/encoder.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/modules/speech_encoders/zipformer_encoder_runtime.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace ta = engine::community_models::tinyasr;

namespace {

void append(const std::filesystem::path & path, const std::vector<float> & values) {
    std::ofstream output(path, std::ios::binary | std::ios::app);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.write(reinterpret_cast<const char *>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(float)));
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 9 || argc > 11) {
        std::cerr << "usage: tinyasr_probe model.gguf 16k.wav first_sample end_sample language_index "
                     "cpu|cuda|vulkan|metal threads new_output_dir [encoder_kernels [cpu_repack]]\n";
        return 2;
    }
    try {
        const std::filesystem::path directory = argv[8];
        if (!std::filesystem::create_directory(directory)) {
            throw std::invalid_argument("output directory exists");
        }
        engine::core::BackendConfig config;
        const std::string backend = argv[6];
        if (backend == "cuda") config.type = engine::core::BackendType::Cuda;
        else if (backend == "vulkan") config.type = engine::core::BackendType::Vulkan;
        else if (backend == "metal") config.type = engine::core::BackendType::Metal;
        else if (backend != "cpu") throw std::invalid_argument("unsupported backend");
        config.threads = std::stoi(argv[7]);
        engine::core::ExecutionContext execution(config);
        const engine::core::ExecutionContext cpu({engine::core::BackendType::Cpu, 0, 1});
        const auto assets = ta::load_assets(argv[1]);
        ta::Encoder encoder(*assets, execution, ta::kernels::select(argc > 9 ? argv[9] : "auto", execution),
                            argc < 11 || engine::runtime::parse_bool_option(argv[10], "cpu_repack"));
        ta::Decoder decoder(*assets, cpu);

        const auto wav = engine::audio::read_wav_f32(std::filesystem::path(argv[2]));
        const auto first = std::stoll(argv[3]);
        const auto end = std::stoll(argv[4]);
        if (wav.sample_rate != 16000 || wav.channels != 1 || first < 0 || end <= first ||
            end > static_cast<long long>(wav.samples.size())) {
            throw std::invalid_argument("expected a span of a 16 kHz mono recording");
        }
        const auto features = engine::modules::zipformer_fbank(
            {16000, 1, {wav.samples.begin() + first, wav.samples.begin() + end}});
        append(directory / "fbank.f32", features.values);
        const auto language = std::stoll(argv[5]);
        const auto encoded = encoder.run(features.values, language);
        append(directory / "encoder.f32", encoded.values);
        decoder.observe([&](const char * name, const std::vector<float> & values) {
            append(directory / (std::string(name) + ".f32"), values);
        });
        const auto decoded = decoder.decode(encoded, language);
        append(directory / "end_of_utterance.f32", {decoded.end_of_utterance});
        for (const auto token : decoded.tokens) {
            std::cout << token << ' ';
        }
        std::cout << '\n';
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
