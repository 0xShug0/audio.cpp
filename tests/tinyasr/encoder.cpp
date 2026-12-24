// A small TinyASR encoder with random weights: one graph for changing lengths, and the CPU kernels against the graph.

#include "../../src/community_models/tinyasr/encoder.h"
#include "memory_weights.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace core = engine::core;
namespace ta = engine::community_models::tinyasr;

namespace {

void check(bool condition, const std::string & what) {
    if (!condition) throw std::runtime_error("TinyASR encoder mismatch: " + what);
}

class Weights {
public:
    void add(const std::string & name, const std::vector<int64_t> & shape, float scale) {
        size_t count = 1;
        for (const auto dim : shape) count *= static_cast<size_t>(dim);
        std::vector<float> values(count);
        std::normal_distribution<float> normal(0.0F, scale);
        for (auto & value : values) value = normal(generator_);
        weights->add(name, shape, std::move(values));
    }
    // Any layout [out, in...]; the outputs keep the size of the inputs.
    void add_layer(const std::string & name, const std::vector<int64_t> & shape) {
        int64_t inputs = 1;
        for (size_t i = 1; i < shape.size(); ++i) inputs *= shape[i];
        add(name + ".weight", shape, 1.0F / std::sqrt(static_cast<float>(inputs)));
        add(name + ".bias", {shape[0]}, 0.1F);
    }

    std::shared_ptr<ta::MemoryWeights> weights = std::make_shared<ta::MemoryWeights>();

private:
    std::mt19937 generator_{7};
};

ta::Assets small_model() {
    ta::Assets model;
    auto & config = model.config;
    config.languages = {"en", "ru"};
    config.joiner_dim = 24;
    config.pos_dim = 48;
    config.num_encoder_layers = {1, 2, 1};
    config.downsampling_factors = {1, 2, 4};
    config.encoder_dims = {32, 40, 24};
    config.num_heads = {4, 4, 2};
    config.query_head_dims = {8, 8, 8};
    config.value_head_dims = {6, 6, 6};
    config.pos_head_dims = {4, 4, 4};
    config.cnn_module_kernels = {31, 15, 15};

    Weights w;
    w.add_layer("encoder_embed.conv.0", {8, 1, 3, 3});
    w.add_layer("encoder_embed.conv.4", {32, 8, 3, 3});
    w.add_layer("encoder_embed.conv.7", {128, 32, 3, 3});
    w.add_layer("encoder_embed.convnext.depthwise_conv", {128, 1, 7, 7});
    w.add_layer("encoder_embed.convnext.pointwise_conv1", {384, 128});
    w.add_layer("encoder_embed.convnext.pointwise_conv2", {128, 384});
    w.add_layer("encoder_embed.out", {config.encoder_dims[0], 128 * 19});
    w.add("encoder_embed.out_norm.log_scale", {1}, 0.3F);
    w.add("encoder_embed.out_norm.bias", {config.encoder_dims[0]}, 0.1F);
    for (size_t stack = 0; stack < config.encoder_dims.size(); ++stack) {
        const auto prefix = "encoder." + std::to_string(stack);
        const int64_t dim = config.encoder_dims[stack], heads = config.num_heads[stack];
        if (config.downsampling_factors[stack] > 1) {
            w.add(prefix + ".downsample.bias", {config.downsampling_factors[stack]}, 0.3F);
            w.add(prefix + ".out_combiner.bypass_scale", {dim}, 0.5F);
        }
        for (int64_t i = 0; i < config.num_encoder_layers[stack]; ++i) {
            const auto layer = prefix + ".layer." + std::to_string(i);
            w.add(layer + ".bypass.bypass_scale", {dim}, 0.5F);
            w.add(layer + ".bypass_mid.bypass_scale", {dim}, 0.5F);
            w.add_layer(layer + ".self_attn_weights.in_proj",
                        {heads * (2 * config.query_head_dims[stack] + config.pos_head_dims[stack]), dim});
            w.add(layer + ".self_attn_weights.linear_pos.weight", {heads * config.pos_head_dims[stack], config.pos_dim}, 0.1F);
            const int64_t hidden = 3 * dim / 4;
            w.add_layer(layer + ".nonlin_attention.in_proj", {3 * hidden, dim});
            w.add_layer(layer + ".nonlin_attention.out_proj", {dim, hidden});
            for (const std::string suffix : {"1", "2"}) {
                w.add_layer(layer + ".self_attn" + suffix + ".in_proj", {heads * config.value_head_dims[stack], dim});
                w.add_layer(layer + ".self_attn" + suffix + ".out_proj", {dim, heads * config.value_head_dims[stack]});
                const auto module = layer + ".conv_module" + suffix;
                const int64_t kernel = config.cnn_module_kernels[stack];
                w.add_layer(module + ".in_proj", {2 * dim, dim});
                w.add_layer(module + ".causal_conv", {dim, 1, kernel / 2 + 1});
                w.add_layer(module + ".chunkwise_conv", {dim, 1, kernel});
                w.add(module + ".chunkwise_conv_scale", {2, dim, kernel}, 0.3F);
                w.add_layer(module + ".out_proj", {dim, dim});
            }
            for (const std::string suffix : {"1", "2", "3"}) {
                w.add_layer(layer + ".feed_forward" + suffix + ".in_proj", {2 * dim, dim});
                w.add_layer(layer + ".feed_forward" + suffix + ".out_proj", {dim, 2 * dim});
            }
            w.add(layer + ".norm.log_scale", {1}, 0.3F);
            w.add(layer + ".norm.bias", {dim}, 0.1F);
        }
    }
    w.add("encoder.downsample_output.bias", {2}, 0.3F);
    w.add_layer("joiner.encoder_proj", {config.joiner_dim, config.encoder_dim()});
    w.add("lang_embed.weight", {2, config.encoder_dims[0]}, 0.5F);
    model.weights = w.weights;
    return model;
}

std::vector<float> run(ta::Encoder & encoder, int64_t frames) {
    std::mt19937 generator(static_cast<uint32_t>(frames));
    std::normal_distribution<float> normal(0.0F, 3.0F);
    std::vector<float> features(static_cast<size_t>(frames * 80));
    for (auto & value : features) value = normal(generator);
    auto output = encoder.run(features, frames % 2);
    check(output.frames > 0 && output.values.size() == static_cast<size_t>(output.frames * 40) &&
              output.projected.size() == static_cast<size_t>(output.frames * 24),
          "output size");
    output.values.insert(output.values.end(), output.projected.begin(), output.projected.end());
    for (const float value : output.values) check(std::isfinite(value), "non-finite output");
    return output.values;
}

bool same(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// The length returns after others and repeats; every output must be that of an encoder that has seen no other length.
void test_changing_lengths(const ta::Assets & model, ta::kernels::Isa isa, const std::string & name) {
    core::ExecutionContext execution({core::BackendType::Cpu, 0, 3});
    ta::Encoder encoder(model, execution, isa);
    for (const int64_t frames : {200, 25, 200, 200, 611, 26, 200, 25}) {
        ta::Encoder fresh(model, execution, isa);
        check(same(run(encoder, frames), run(fresh, frames)), name + ", " + std::to_string(frames) + " frames");
    }
}

// The kernels give the bits of the graph for a whole encoder. With Apple's Accelerate the means differ, see
// encoder_kernels.cpp.
void test_kernels(const ta::Assets & model) {
#ifndef __APPLE__
    for (const int threads : {1, 8}) {
        core::ExecutionContext execution({core::BackendType::Cpu, 0, threads});
        ta::Encoder graph(model, execution, ta::kernels::Isa::Off), kernels(model, execution, ta::kernels::Isa::Exact);
        for (int64_t frames = 25; frames < 60; ++frames) {
            check(same(run(kernels, frames), run(graph, frames)), "kernels with " + std::to_string(frames) + " frames");
        }
        check(same(run(kernels, 611), run(graph, 611)), "kernels with 611 frames");
    }
#else
    (void) model;
#endif
}

}  // namespace

int main() {
    try {
        const auto model = small_model();
        test_changing_lengths(model, ta::kernels::Isa::Off, "graph");
        test_changing_lengths(model, ta::kernels::Isa::Exact, "kernels");
        test_kernels(model);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
