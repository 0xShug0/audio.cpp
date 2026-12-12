#include "app/cli/args.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/text_encoders/modernbert_runtime.h"
#include "engine/framework/debug/profiler.h"
#include "engine/models/irodori_tts/assets.h"
#include "tests/codecs/lifecycle.h"

#include <chrono>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace engine;

struct Input {
    std::vector<int32_t> ids;
    std::vector<uint8_t> mask;
};

int main(int argc, char **argv) {
    const auto started = std::chrono::steady_clock::now();
    try {
        using minitts::cli::find_arg;
        if (!minitts::cli::has_arg(argc, argv, "--log")) throw std::invalid_argument("--log required");
        debug::configure_logging({true, find_arg(argc, argv, "--log-file").value()});
        const auto assets = models::irodori_tts::load_irodori_tts_assets(find_arg(argc, argv, "--model").value());
        const auto &c = assets->config;
        if (!c.use_pretrained_text_encoder() || c.use_t5gemma2_text_encoder())
            throw std::invalid_argument("supply a ModernBERT checkpoint");
        modules::ModernBertEncoderConfig config;
        config.hidden_size = c.pretrained_text_dim;
        config.layers = c.pretrained_text_layers;
        config.attention_heads = c.pretrained_text_heads;
        config.intermediate_size = c.pretrained_text_intermediate_dim;
        config.vocab_size = c.text_vocab_size;
        config.norm_eps = c.norm_eps;
        config.full_rope_theta = c.pretrained_text_full_rope_theta;
        config.sliding_rope_theta = c.pretrained_text_sliding_rope_theta;
        config.sliding_window = c.pretrained_text_sliding_window;
        for (const auto &kind : c.pretrained_text_layer_types)
            config.layer_attention.push_back(kind == "sliding_attention"
                ? modules::ModernBertAttentionKind::Sliding : modules::ModernBertAttentionKind::Full);
        core::ExecutionContext execution(minitts::cli::parse_backend_config_from_cli(argc, argv, 8));
        auto store = std::make_shared<core::BackendWeightStore>(execution.backend(), execution.backend_type(),
            "modernbert_encoder.weights", 32ull * 1024ull * 1024ull);
        auto encoder = modules::load_modernbert_encoder_weights(*store, *assets->model_weights,
            "pretrained_text_backbone.backbone", config, assets::TensorStorageType::Native);
        store->upload();
        const auto make = [&] {
            return std::make_unique<modules::ModernBertEncoderRuntime>(execution, config,
                modules::ModernBertEncoderRuntimeWeights{store, encoder});
        };
        const auto encode = [&](auto &runtime, const Input &input) {
            const auto output = runtime.encode(input.ids, input.mask);
            if (output.size() != input.ids.size() * static_cast<size_t>(config.hidden_size) ||
                !std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("ModernBERT output shape/nonfinite failure");
            for (size_t row = 0; row < input.mask.size(); ++row)
                if (!input.mask[row])
                    for (int64_t channel = 0; channel < config.hidden_size; ++channel)
                        if (output[row * static_cast<size_t>(config.hidden_size) + static_cast<size_t>(channel)] != 0)
                            throw std::runtime_error("ModernBERT masked row is not zero");
            return output;
        };
        // Exceed the local-attention radius so both full and sliding masks matter.
        const size_t length = static_cast<size_t>(config.sliding_window + 17);
        Input a{std::vector<int32_t>(length), std::vector<uint8_t>(length, 1)};
        for (size_t i = 0; i < length; ++i) a.ids[i] = static_cast<int32_t>(i % 100 + 10);
        std::fill(a.mask.end() - 3, a.mask.end(), 0);
        auto b = a;
        std::reverse(b.ids.begin(), b.ids.end());
        Input csmall{{a.ids.begin(), a.ids.begin() + 7}, std::vector<uint8_t>(7, 1)};
        check_runtime_lifecycle(make, encode, a, b, csmall, [](auto &runtime) { runtime.release_graphs(); });

        auto fresh = make(), reused = make();
        const auto expected_a = encode(*fresh, a);
        encode(*reused, a);
        auto changed_mask = a;
        for (size_t i = 1; i < length; i += 3) changed_mask.mask[i] = 0;
        if (encode(*reused, changed_mask) != encode(*fresh, changed_mask) || encode(*reused, a) != expected_a)
            throw std::runtime_error("ModernBERT mask-only refill changed output");
        auto all_masked = a;
        std::fill(all_masked.mask.begin(), all_masked.mask.end(), 0);
        encode(*reused, all_masked);
        Input one{{a.ids[0]}, {1}};
        if (encode(*reused, one) != encode(*fresh, one) || encode(*reused, a) != expected_a)
            throw std::runtime_error("ModernBERT singleton return changed output");
        try { reused->encode({-1}); throw std::runtime_error("invalid token accepted"); }
        catch (const std::invalid_argument &) {}
        try { reused->encode(a.ids, {1}); throw std::runtime_error("invalid mask accepted"); }
        catch (const std::invalid_argument &) {}
        if (encode(*reused, a) != expected_a) throw std::runtime_error("invalid-input retry corrupted graph");
        reused->release_graphs(); reused->release_graphs();
        if (encode(*reused, a) != expected_a) throw std::runtime_error("double release corrupted graph");
        std::cout << "mask_only_all_masked_singleton_invalid_retry_double_release exact=1\n";
        // Homogeneous attention layouts must not allocate/write unused mask inputs.
        for (const auto kind : {modules::ModernBertAttentionKind::Full, modules::ModernBertAttentionKind::Sliding}) {
            auto homogeneous = config;
            std::fill(homogeneous.layer_attention.begin(), homogeneous.layer_attention.end(), kind);
            modules::ModernBertEncoderRuntime first(execution, homogeneous, {store, encoder});
            modules::ModernBertEncoderRuntime second(execution, homogeneous, {store, encoder});
            const auto expected = encode(first, a);
            encode(second, b);
            if (encode(second, a) != expected) throw std::runtime_error("ModernBERT homogeneous mask refill failed");
        }
        fresh.reset(); reused.reset();
        auto owned = make();
        encoder = {}; store.reset();
        if (encode(*owned, a) != expected_a) throw std::runtime_error("ModernBERT weight ownership failed");
        std::cout << "full_only_local_only_owned_weights exact=1\n";
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
