#include "engine/framework/modules/speaker_encoders/campplus_encoder_runtime.h"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc, char ** argv) try {
    if (argc != 2) {
        std::cerr
            << "usage: campplus_shared_default_probe "
               "<campplus.safetensors>\n";
        return 2;
    }

    constexpr int64_t kFrames = 250;
    constexpr int64_t kDims = 80;
    std::vector<float> features(
        static_cast<size_t>(kFrames * kDims));
    for (size_t index = 0; index < features.size(); ++index) {
        features[index] =
            std::sin(static_cast<float>(index + 1) * 0.013F) *
            0.5F;
    }

    engine::core::ExecutionContext execution({engine::core::BackendType::Cpu, 0, 8});
    engine::modules::CampplusEncoderRuntime encoder(*engine::assets::open_tensor_source(argv[1]), execution);
    const auto output =
        encoder.embed_from_features(features, kFrames, kDims);

    std::cout << std::setprecision(9);
    std::cout << "{\"embedding\":[";
    for (size_t index = 0;
         index < output.embedding.size();
         ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        std::cout << output.embedding[index];
    }
    std::cout << "]}\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr
        << "campplus_shared_default_probe failed: "
        << error.what() << '\n';
    return 1;
}
