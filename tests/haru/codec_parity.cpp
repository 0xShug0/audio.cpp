#include "engine/community_models/haru/assets.h"
#include "engine/community_models/haru/codec.h"
#include "engine/framework/core/execution_context.h"
#include "engine/framework/io/json.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

namespace haru = engine::community_models::haru;
namespace json = engine::io::json;

std::vector<float> row(const json::Value & value) {
    std::vector<float> result;
    for (const auto & item : value.as_array()) result.push_back(item.as_f32());
    return result;
}

std::vector<float> slice(const std::vector<float> & values, size_t start, size_t width) {
    if (start > values.size() || width > values.size() - start) throw std::runtime_error("invalid Haru codec fixture");
    return {values.begin() + start, values.begin() + start + width};
}

bool compare(const std::vector<float> & actual, const std::vector<float> & expected, std::string_view label) {
    if (actual.size() != expected.size() || actual.empty()) throw std::runtime_error("Haru codec result size differs");
    double absolute = 0.0;
    double squared_error = 0.0;
    double reference_energy = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double error = static_cast<double>(actual[i]) - expected[i];
        if (!std::isfinite(error)) throw std::runtime_error("nonfinite Haru codec result");
        absolute = std::max(absolute, std::abs(error));
        squared_error += error * error;
        reference_energy += static_cast<double>(expected[i]) * expected[i];
    }
    const double relative = std::sqrt(squared_error / std::max(reference_energy, 1.0e-20));
    std::cout << label << " max_abs " << absolute << " relative_l2 " << relative << '\n';
    return absolute <= 0.002 && relative <= 0.002;
}

struct Case {
    explicit Case(const json::Value & fixture)
        : waveform(row(fixture.require("pcm_in"))), expected_means(row(fixture.require("means"))),
          latents(row(fixture.require("latents"))), expected_pcm(row(fixture.require("pcm_out"))) {}

    std::vector<float> waveform, expected_means, latents, expected_pcm, first_means, first_pcm;
    haru::CodecState state;
};

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 4 || (argc == 4 && std::string_view(argv[3]) != "--cuda")) {
        std::cerr << "Usage: haru_codec_parity PACKAGE ORACLE [--cuda]\n";
        return 2;
    }
    try {
        const auto package = haru::load_package(std::filesystem::u8path(argv[1]));
        const auto oracle = json::parse_file(std::filesystem::u8path(argv[2]));
        const auto & examples = oracle.require("examples").as_array();
        if (examples.size() != 2) throw std::runtime_error("two Haru codec examples expected");
        const auto hop = static_cast<size_t>(package.codec.frame_samples);
        const auto dim = static_cast<size_t>(package.codec.latent_dim);
        engine::core::ExecutionContext execution({argc == 4 ? engine::core::BackendType::Cuda :
            engine::core::BackendType::Cpu, 0, 8});
        haru::Codec codec(package, execution, engine::assets::TensorStorageType::F32);
        Case cases[] = {Case(examples[0]), Case(examples[1])};
        bool passed = true;
        for (size_t i = 0; i < 2; ++i) {
            for (auto & test : cases) {
                const auto means = codec.encode(slice(test.waveform, i * hop, hop), test.state);
                const auto pcm = codec.decode(slice(test.latents, i * dim, dim), test.state);
                if (pcm.channels != 1 || pcm.sample_rate != 24000) throw std::runtime_error("wrong Haru PCM format");
                const auto matches_means = compare(means, slice(test.expected_means, i * dim, dim), "streamed means");
                const auto matches_pcm = compare(pcm.samples, slice(test.expected_pcm, i * hop, hop), "streamed PCM");
                passed = passed && matches_means && matches_pcm;
                if (i == 0) {
                    test.first_means = means;
                    test.first_pcm = pcm.samples;
                }
            }
        }
        for (auto & test : cases) {
            test.state = {};
            const auto whole_encode = codec.encode(test.waveform, test.state, true);
            const auto whole_decode = codec.decode(test.latents, test.state);
            const auto matches_means = compare(whole_encode, test.expected_means, "complete means");
            const auto matches_pcm = compare(whole_decode.samples, test.expected_pcm, "complete PCM");
            test.state = {};
            const auto reset_means = codec.encode(slice(test.waveform, 0, hop), test.state);
            const auto reset_pcm = codec.decode(slice(test.latents, 0, dim), test.state);
            passed = passed && matches_means && matches_pcm &&
                reset_means == test.first_means && reset_pcm.samples == test.first_pcm;
        }
        haru::CodecState final;
        const auto partial = codec.encode(row(oracle.require("partial_pcm")), final, true);
        const auto matches_partial = compare(partial, row(oracle.require("partial_means")), "partial final means");
        return passed && matches_partial ? 0 : 1;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
