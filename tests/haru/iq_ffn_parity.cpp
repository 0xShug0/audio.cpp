#include "engine/community_models/haru/assets.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/io/json.h"
#include "iq_backbone.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

std::vector<float> row(const engine::io::json::Value & value) {
    std::vector<float> output;
    for (const auto & item : value.as_array()) output.push_back(item.as_f32());
    return output;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 4 || (argc == 4 && std::string_view(argv[3]) != "--cuda")) {
        std::cerr << "Usage: haru_iq_ffn_parity PACKAGE ORACLE [--cuda]\n";
        return 2;
    }
    try {
        namespace haru = engine::community_models::haru;
        namespace core = engine::core;
        const auto package = haru::load_package(std::filesystem::u8path(argv[1]));
        if (!package.backbone || !package.backbone->iq_moe) throw std::invalid_argument("Haru 122B IQ package expected");
        const auto oracle = engine::io::json::parse_file(std::filesystem::u8path(argv[2]));
        core::ExecutionContext execution({argc == 4 ? core::BackendType::Cuda : core::BackendType::Cpu, 0, 8});
        auto config = package.backbone->decoder;
        config.layers = 1;
        haru::bind_iq_experts(package, *package.backbone->iq_moe, config, execution);
        core::BackendWeightStore input_store(execution.backend(), execution.backend_type(), "haru.iq.oracles", 1 << 20);
        std::vector<float> inputs, expected;
        for (const auto & example : oracle.as_array()) {
            const auto x = row(example.require("input"));
            const auto y = row(example.require("output"));
            if (x.size() != static_cast<size_t>(config.hidden_size) || x.size() != y.size()) {
                throw std::runtime_error("invalid Haru IQ oracle width");
            }
            inputs.insert(inputs.end(), x.begin(), x.end());
            expected.insert(expected.end(), y.begin(), y.end());
        }
        const auto steps = static_cast<int64_t>(oracle.as_array().size());
        const auto X = input_store.make_f32(core::TensorShape::from_dims({1, steps, config.hidden_size}), inputs);
        input_store.upload();
        core::PreparedGraph graph(execution, {"haru.iq.ffn", 2 << 20, 256});
        auto & ctx = graph.build_context();
        const auto result = config.feed_forward_override(ctx, 0, X);
        ggml_set_output(result.tensor);
        ggml_build_forward_expand(graph.graph(), result.tensor);
        graph.allocate();
        graph.compute();
        const auto observed = core::read_tensor_f32(result.tensor);
        if (observed.size() != expected.size() || observed.empty()) throw std::runtime_error("wrong Haru FFN output shape");
        double error = 0.0;
        double energy = 0.0;
        for (size_t i = 0; i < expected.size(); ++i) {
            const auto delta = static_cast<double>(observed[i]) - expected[i];
            if (!std::isfinite(delta)) throw std::runtime_error("nonfinite Haru FFN output");
            error += delta * delta;
            energy += static_cast<double>(expected[i]) * expected[i];
        }
        const auto relative = std::sqrt(error / energy);
        std::cout << "Haru IQ layer 0 expert and shared FFN relative_l2 " << relative << '\n';
        return relative <= 0.035 ? 0 : 1;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
