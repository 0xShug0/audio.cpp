#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/speech_encoders/whisper_embedding.h"
#include "engine/models/crisperwhisper/model.h"

#include "test_assert.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using engine::core::AttentionPreference;
using engine::core::BackendType;
using engine::core::TensorShape;
using engine::core::TensorValue;
using engine::models::crisperwhisper::encoder_uses_flash_attention;
using engine::modules::WhisperEmbeddingConfig;
using engine::modules::WhisperEmbeddingModule;
using engine::modules::WhisperEmbeddingWeights;
using engine::test::require;

namespace {

// A small Whisper encoder with the real head width (64), two layers and a 64-frame context.
WhisperEmbeddingConfig tiny_config() {
    WhisperEmbeddingConfig config;
    config.n_mels = 16;
    config.n_audio_ctx = 64;
    config.n_audio_state = 128;
    config.n_audio_head = 2;
    config.n_audio_layer = 2;
    return config;
}

std::vector<float> patterned(int64_t count, float phase, float scale) {
    std::vector<float> values(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        const auto x = static_cast<float>(i);
        values[static_cast<size_t>(i)] = scale * (std::sin(phase + 0.37F * x) + 0.5F * std::cos(1.3F * phase + 0.011F * x));
    }
    return values;
}

std::vector<float> run_encoder(BackendType backend_type, bool flash) {
    const auto config = tiny_config();
    const int64_t d = config.n_audio_state;
    auto * backend = engine::core::init_backend({backend_type, 0, 4});
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend_owner(backend, ggml_backend_free);

    float phase = 0.1F;
    engine::core::BackendWeightStore store(backend, backend_type, "whisper_encoder_test", 1024 * 1024);
    const auto tensor = [&](std::initializer_list<int64_t> dims, float scale) {
        const auto shape = TensorShape::from_dims(dims);
        phase += 0.7F;
        return store.make_f32(shape, patterned(shape.num_elements(), phase, scale));
    };
    const auto ones_like = [&](int64_t n) {
        return store.make_f32(TensorShape::from_dims({n}), std::vector<float>(static_cast<size_t>(n), 1.0F));
    };
    WhisperEmbeddingWeights w;
    w.conv1 = {tensor({d, config.n_mels, 3}, 0.2F), tensor({d}, 0.05F)};
    w.conv2 = {tensor({d, d, 3}, 0.05F), tensor({d}, 0.05F)};
    w.positional_embedding = tensor({config.n_audio_ctx, d}, 0.1F);
    w.final_norm = {ones_like(d), tensor({d}, 0.01F)};
    for (int64_t i = 0; i < config.n_audio_layer; ++i) {
        engine::modules::WhisperEncoderLayerWeights layer;
        layer.attention_norm = {ones_like(d), tensor({d}, 0.01F)};
        // Large enough Q/K weights that the softmax is far from uniform.
        layer.attention = {{tensor({d, d}, 0.3F), tensor({d}, 0.05F)}, {tensor({d, d}, 0.3F), std::nullopt},
                           {tensor({d, d}, 0.1F), tensor({d}, 0.05F)}, {tensor({d, d}, 0.1F), tensor({d}, 0.05F)}};
        layer.mlp_norm = {ones_like(d), tensor({d}, 0.01F)};
        layer.mlp = {tensor({4 * d, d}, 0.1F), tensor({4 * d}, 0.05F), tensor({d, 4 * d}, 0.05F), tensor({d}, 0.05F)};
        w.layers.push_back(std::move(layer));
    }
    store.upload();

    std::unique_ptr<ggml_context, decltype(&ggml_free)> graph_ctx(
        ggml_init({64 * 1024 * 1024, nullptr, true}), ggml_free);
    require(graph_ctx != nullptr, "graph context");
    engine::core::ModuleBuildContext ctx{};
    ctx.ggml = graph_ctx.get();
    ctx.backend_type = backend_type;
    ctx.module_instance_name = "whisper_encoder_test";
    auto input = engine::core::make_tensor(ctx, GGML_TYPE_F32,
        TensorShape::from_dims({1, config.n_mels, 2 * config.n_audio_ctx}));
    ggml_set_input(input.tensor);
    auto module_config = config;
    module_config.use_flash_attention = flash;
    auto output = WhisperEmbeddingModule(module_config).build(ctx, input, w);
    ggml_set_output(output.tensor);
    auto * graph = ggml_new_graph_custom(graph_ctx.get(), 4096, false);
    ggml_build_forward_expand(graph, output.tensor);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free);
    require(ggml_gallocr_alloc_graph(allocator.get(), graph), "graph allocation");
    engine::core::write_tensor_f32(input, patterned(input.shape.num_elements(), 0.3F, 1.0F));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph compute");
    std::vector<float> values;
    engine::core::read_tensor_f32_into(output.tensor, values);
    return values;
}

bool backend_available(BackendType backend_type) {
    try {
        ggml_backend_free(engine::core::init_backend({backend_type, 0, 1}));
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

}  // namespace

int main() {
    const auto config = tiny_config();

    // eager never takes flash attention, flash always does, auto takes it on the CPU backend.
    auto * cpu = engine::core::init_backend({BackendType::Cpu, 0, 1});
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu_owner(cpu, ggml_backend_free);
    require(!encoder_uses_flash_attention(cpu, config, AttentionPreference::Eager), "eager on CPU");
    require(encoder_uses_flash_attention(cpu, config, AttentionPreference::Flash), "flash on CPU");
    require(encoder_uses_flash_attention(cpu, config, AttentionPreference::Auto), "auto on CPU");

    // Approximate erf GELU only on the CPU backend, which has the kernel.
    require(engine::models::crisperwhisper::encoder_gelu(BackendType::Cpu) ==
            engine::modules::GeluApproximation::ApproxErf, "CPU encoder GELU");
    for (const auto backend : {BackendType::Cuda, BackendType::Hip, BackendType::Metal, BackendType::Vulkan,
             BackendType::WebGPU}) {
        require(engine::models::crisperwhisper::encoder_gelu(backend) == engine::modules::GeluApproximation::ExactErf,
            "GPU encoder GELU");
    }
    {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> probe(
            ggml_init({4 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
        auto * x = ggml_new_tensor_2d(probe.get(), GGML_TYPE_F32, config.n_audio_state, config.n_audio_ctx);
        require(ggml_backend_supports_op(cpu, ggml_gelu_erf_approx(probe.get(), x)), "CPU runs GELU_ERF_APPROX");
    }

    // Flash and explicit attention compute the same encoder output up to float rounding, on every backend present.
    for (const auto backend : {BackendType::Cpu, BackendType::Cuda, BackendType::Metal, BackendType::Vulkan}) {
        if (backend != BackendType::Cpu && !backend_available(backend)) {
            continue;
        }
        const auto explicit_out = run_encoder(backend, false);
        const auto flash_out = run_encoder(backend, true);
        require(explicit_out.size() == flash_out.size() &&
                    explicit_out.size() == static_cast<size_t>(config.n_audio_ctx * config.n_audio_state),
            "encoder output size");
        double max_abs = 0.0, dot = 0.0, a2 = 0.0, b2 = 0.0;
        for (size_t i = 0; i < explicit_out.size(); ++i) {
            const double a = explicit_out[i], b = flash_out[i];
            require(std::isfinite(a) && std::isfinite(b), "finite output");
            max_abs = std::max(max_abs, std::fabs(a - b));
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
        }
        const double cosine = dot / std::sqrt(std::max(1.0e-30, a2 * b2));
        std::ostringstream summary;
        summary << "backend=" << static_cast<int>(backend) << " max_abs=" << max_abs << " cosine=" << cosine;
        std::cout << summary.str() << "\n";
        // The output is layer-normalized (values of order 1). CPU F32 differs in the last bits; GPU flash kernels
        // round K/V to F16, so the bound is loose enough for that and still far below a real layout bug.
        require(max_abs < 5.0e-2 && cosine > 0.9999, "flash vs explicit encoder output: " + summary.str());
    }
    return 0;
}
