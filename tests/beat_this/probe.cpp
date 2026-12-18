#include "../../src/community_models/beat_this/network.h"
#include "../../src/community_models/beat_this/processing.h"
#include "engine/framework/audio/wav_reader.h"

#include <fstream>
#include <iostream>

int main(int argc, char ** argv) {
    namespace bt = engine::community_models::beat_this;
    if (argc != 5) {
        std::cerr << "usage: beat_this_probe model.gguf input.wav cpu|cuda|vulkan logits.f32\n";
        return 2;
    }
    try {
        engine::core::BackendConfig config;
        config.threads = 8;
        const std::string backend = argv[3];
        if (backend == "cuda") config.type = engine::core::BackendType::Cuda;
        else if (backend == "vulkan") config.type = engine::core::BackendType::Vulkan;
        else if (backend != "cpu") throw std::invalid_argument("Unsupported backend");
        engine::core::ExecutionContext context(config);
        const auto model = bt::load_assets(argv[1]);
        bt::Network network(*model, context);
        const auto wav = engine::audio::read_wav_f32(std::filesystem::path(argv[2]));
        const auto mel = bt::log_mel(wav.samples, wav.sample_rate, wav.channels, config.threads);
        const auto logits = bt::track(mel, [&](const auto & chunk) { return network.predict(chunk); });
        std::ofstream output(argv[4], std::ios::binary);
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.write(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(float));
        output.close();
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
