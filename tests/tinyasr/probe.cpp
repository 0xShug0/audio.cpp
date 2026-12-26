// Recognizes one span of a recording without the VAD: greedy token ids, then the end-of-utterance score.

#include "../../src/community_models/tinyasr/decoder.h"
#include "../../src/community_models/tinyasr/encoder.h"
#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/modules/speech_encoders/zipformer_encoder_runtime.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace ta = engine::community_models::tinyasr;

int main(int argc, char ** argv) {
    if (argc < 8 || argc > 10) {
        std::cerr << "usage: tinyasr_probe model.gguf 16k.wav first_sample end_sample language_index "
                     "cpu|cuda|vulkan|metal threads [encoder_kernels [cpu_repack]]\n";
        return 2;
    }
    try {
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
        ta::Encoder encoder(*assets, execution, ta::kernels::select(argc > 8 ? argv[8] : "auto", execution),
                            argc < 10 || engine::runtime::parse_bool_option(argv[9], "cpu_repack"));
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
        const auto language = std::stoll(argv[5]);
        const auto decoded = decoder.decode(encoder.run(features.values, language), language);
        for (const auto token : decoded.tokens) {
            std::cout << token << ' ';
        }
        std::cout << '\n' << decoded.end_of_utterance << '\n';
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
