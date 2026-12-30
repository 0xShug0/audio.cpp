#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/models/nemotron_3_diar/assets.h"
#include "engine/models/nemotron_3_diar/encoder.h"

#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace core = engine::core;
using namespace engine::models::nemotron_3_diar;

struct ContextDeleter {
    void operator()(ggml_context * ctx) const noexcept { ggml_free(ctx); }
};

using Context = std::unique_ptr<ggml_context, ContextDeleter>;

struct TempDirGuard {
    std::filesystem::path path;
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

std::vector<float> pseudo_random(size_t count, uint64_t seed, float scale) {
    std::vector<float> out(count);
    uint64_t state = seed;
    for (auto & value : out) {
        state += 0x9e3779b97f4a7c15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        value = (static_cast<float>(z >> 40) / static_cast<float>(1ull << 23) - 1.0f) * scale;
    }
    return out;
}

void add_f32_tensor(
    ggml_context * ctx,
    gguf_context * gguf,
    const std::string & name,
    const std::vector<int64_t> & shape,
    uint64_t & seed) {
    ggml_tensor * tensor = nullptr;
    if (shape.size() == 1) {
        tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, shape[0]);
    } else if (shape.size() == 2) {
        tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shape[1], shape[0]);
    } else {
        throw std::runtime_error("unexpected f32 tensor rank for " + name);
    }
    const auto values = pseudo_random(static_cast<size_t>(ggml_nelements(tensor)), seed++, 0.2f);
    std::copy(values.begin(), values.end(), static_cast<float *>(tensor->data));
    ggml_set_name(tensor, name.c_str());
    gguf_add_tensor(gguf, tensor);
}

void add_q8_tensor(
    ggml_context * ctx,
    gguf_context * gguf,
    const std::string & name,
    int64_t rows,
    int64_t cols,
    uint64_t & seed) {
    auto * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, cols, rows);
    const auto values = pseudo_random(static_cast<size_t>(rows * cols), seed++, 0.35f);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, values.data(), tensor->data, 0, rows, cols, nullptr);
    ggml_set_name(tensor, name.c_str());
    gguf_add_tensor(gguf, tensor);
}

void add_norm(ggml_context * ctx, gguf_context * gguf, const std::string & prefix, int64_t width, uint64_t & seed) {
    add_f32_tensor(ctx, gguf, prefix + ".weight", {width}, seed);
    add_f32_tensor(ctx, gguf, prefix + ".bias", {width}, seed);
}

void add_linear(
    ggml_context * ctx,
    gguf_context * gguf,
    const std::string & prefix,
    int64_t out_features,
    int64_t in_features,
    bool use_bias,
    uint64_t & seed) {
    add_q8_tensor(ctx, gguf, prefix + ".weight", out_features, in_features, seed);
    if (use_bias) add_f32_tensor(ctx, gguf, prefix + ".bias", {out_features}, seed);
}

ModelConfig make_config() {
    ModelConfig config;
    config.num_speakers = 8;
    config.high_resolution = true;
    config.output_subsampling_factor = 1;
    config.encoder.feature_size = 16;
    config.encoder.hidden_size = 64;
    config.encoder.intermediate_size = 128;
    config.encoder.heads = 2;
    config.encoder.layers = 2;
    config.encoder.subsampling_factor = 2;
    config.encoder.rope_theta = 10000.0F;
    config.encoder.layer_norm_eps = 1.0e-5F;
    config.head.hidden_size = 32;
    config.head.upsample_factor = 2;
    config.head.upsample_kernel_size = 3;
    return config;
}

void write_synthetic_gguf(const std::filesystem::path & path, const ModelConfig & config) {
    Context ctx(ggml_init({16ull * 1024ull * 1024ull, nullptr, false}));
    require(ctx != nullptr, "allocate synthetic ggml context");
    std::unique_ptr<gguf_context, void (*)(gguf_context *)> gguf(gguf_init_empty(), gguf_free);
    require(gguf != nullptr, "allocate synthetic gguf context");
    uint64_t seed = 17;
    const int64_t hidden = config.encoder.hidden_size;
    const int64_t intermediate = config.encoder.intermediate_size;
    const int64_t stacked = config.encoder.feature_size * config.encoder.subsampling_factor;
    add_linear(ctx.get(), gguf.get(), "encoder.pre_encode.proj", hidden, stacked, false, seed);
    add_norm(ctx.get(), gguf.get(), "encoder.embed_norm", hidden, seed);
    for (int64_t i = 0; i < config.encoder.layers; ++i) {
        const std::string p = "encoder.layers." + std::to_string(i);
        add_norm(ctx.get(), gguf.get(), p + ".norm1", hidden, seed);
        add_linear(ctx.get(), gguf.get(), p + ".attn.w_qkv", 3 * hidden, hidden, false, seed);
        add_linear(ctx.get(), gguf.get(), p + ".attn.out_proj", hidden, hidden, true, seed);
        add_norm(ctx.get(), gguf.get(), p + ".norm2", hidden, seed);
        add_linear(ctx.get(), gguf.get(), p + ".ffn.net.0", intermediate, hidden, true, seed);
        add_linear(ctx.get(), gguf.get(), p + ".ffn.net.3", hidden, intermediate, true, seed);
    }
    add_norm(ctx.get(), gguf.get(), "encoder.final_norm", hidden, seed);
    add_linear(ctx.get(), gguf.get(), "sortformer_modules.encoder_proj", config.head.hidden_size, hidden, true, seed);
    // Use F32 for the 3D conv kernel because kernel width 3 is not Q8_0 block-aligned.
    const int64_t conv_out = config.head.hidden_size * config.head.upsample_factor;
    auto * conv_w = ggml_new_tensor_3d(
        ctx.get(), GGML_TYPE_F32, config.head.upsample_kernel_size, config.head.hidden_size, conv_out);
    const auto conv_vals = pseudo_random(static_cast<size_t>(ggml_nelements(conv_w)), seed++, 0.1f);
    std::copy(conv_vals.begin(), conv_vals.end(), static_cast<float *>(conv_w->data));
    ggml_set_name(conv_w, "sortformer_modules.subpixel_upsample.weight");
    gguf_add_tensor(gguf.get(), conv_w);
    add_f32_tensor(ctx.get(), gguf.get(), "sortformer_modules.subpixel_upsample.bias", {conv_out}, seed);
    add_linear(ctx.get(), gguf.get(), "sortformer_modules.first_hidden_to_hidden",
        config.head.hidden_size, config.head.hidden_size, true, seed);
    add_linear(ctx.get(), gguf.get(), "sortformer_modules.single_hidden_to_spks",
        config.num_speakers, config.head.hidden_size, true, seed);
    require(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "write synthetic gguf");
}

ggml_backend_buffer_type_t expected_buft(
    ggml_backend_t backend,
    const std::vector<ggml_backend_buffer_type_t> & extra,
    ggml_type type,
    int64_t in_features,
    int64_t out_features) {
    for (auto * buft : extra) {
        if (std::string(ggml_backend_buft_name(buft)) == "AMX") return nullptr;
    }
    for (auto * buft : extra) {
        if (core::buffer_type_supports_matmul_weight(backend, buft, type, in_features, out_features)) {
            return buft;
        }
    }
    return nullptr;
}

void check_tensor_buft(
    const ggml_tensor * tensor,
    ggml_backend_buffer_type_t expected,
    ggml_backend_buffer_type_t plain,
    const std::string & label) {
    require(tensor != nullptr && tensor->buffer != nullptr, label + " has buffer");
    const auto actual = ggml_backend_buffer_get_type(tensor->buffer);
    require(actual == (expected != nullptr ? expected : plain), label + " buffer type mismatch");
}

std::vector<float> run_pre_encode(
    const core::ExecutionContext & execution,
    const Assets & assets,
    const ModelWeights & weights,
    const std::vector<float> & stacked,
    int64_t batch,
    int64_t frames) {
    std::unique_ptr<PreEncodeGraph> graph;
    ensure_pre_encode_graph(graph, execution, assets, weights, 64ull * 1024ull * 1024ull, batch, frames);
    core::write_tensor_f32(graph->input, stacked);
    core::set_backend_threads(execution.backend(), 2);
    require(core::compute_backend_graph(execution.backend(), graph->graph, graph->plan) == GGML_STATUS_SUCCESS,
        "pre_encode compute");
    std::vector<float> out;
    core::read_tensor_f32_into(graph->output.tensor, out);
    return out;
}

std::vector<float> run_encoder(
    const core::ExecutionContext & execution,
    const Assets & assets,
    const ModelWeights & weights,
    const std::vector<float> & embeddings,
    int64_t batch,
    int64_t frames,
    const std::vector<int64_t> & lengths,
    bool flash) {
    std::unique_ptr<Nemotron3DiarTransformerEncoderGraph> graph;
    ensure_encoder_graph(graph, execution, assets, weights, 64ull * 1024ull * 1024ull, batch, frames, flash);
    core::write_tensor_f32(graph->runtime->input(), embeddings);
    core::write_tensor_f16(graph->runtime->attention_mask(), attention_mask(lengths, frames));
    core::write_tensor_f32(graph->frame_mask, frame_mask(lengths, frames));
    graph->runtime->run();
    std::vector<float> out;
    core::read_tensor_f32_into(graph->runtime->output().tensor, out);
    return out;
}

void check_close(const std::vector<float> & a, const std::vector<float> & b, float tol, const std::string & label) {
    require(a.size() == b.size(), label + " size mismatch");
    float max_diff = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), label + " non-finite value");
        max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
    }
    if (max_diff > tol) {
        throw std::runtime_error(label + " max_diff=" + std::to_string(max_diff) + " > " + std::to_string(tol));
    }
}

}  // namespace

int main() {
    try {
        TempDirGuard guard{std::filesystem::temp_directory_path() / "audiocpp_nemotron_3_diar_cpu_repack_test"};
        std::filesystem::remove_all(guard.path);
        std::filesystem::create_directories(guard.path);
        const auto gguf_path = guard.path / "synthetic.gguf";

        Assets assets;
        assets.model_config = make_config();
        write_synthetic_gguf(gguf_path, assets.model_config);
        assets.model_weights = engine::assets::open_tensor_source(gguf_path);

        core::BackendConfig backend_cfg;
        backend_cfg.type = core::BackendType::Cpu;
        backend_cfg.threads = 2;
        core::ExecutionContext execution(backend_cfg);
        auto * backend = execution.backend();
        const auto plain_buft = ggml_backend_get_default_buffer_type(backend);
        const auto extra_bufts = core::cpu_extra_buffer_types(backend);
        const auto & cfg = assets.model_config;
        const int64_t hidden = cfg.encoder.hidden_size;
        const int64_t intermediate = cfg.encoder.intermediate_size;
        const int64_t stacked = cfg.encoder.feature_size * cfg.encoder.subsampling_factor;

        const auto plain_weights = load_weights(
            assets, execution,
            engine::assets::TensorStorageType::Native, 2ull * 1024ull * 1024ull, false);
        require(plain_weights->store->extra_buffers().empty(), "cpu_repack=false must leave extra buffers empty");
        check_tensor_buft(plain_weights->pre_encode.weight.tensor, nullptr, plain_buft, "plain pre_encode");
        check_tensor_buft(plain_weights->encoder.layers[0].qkv.weight.tensor, nullptr, plain_buft, "plain qkv");
        check_tensor_buft(plain_weights->subpixel_upsample.weight.tensor, nullptr, plain_buft, "plain subpixel");

        const auto packed_weights = load_weights(
            assets, execution,
            engine::assets::TensorStorageType::Native, 2ull * 1024ull * 1024ull, true);
        const auto pre_exp = expected_buft(backend, extra_bufts, GGML_TYPE_Q8_0, stacked, hidden);
        const auto qkv_exp = expected_buft(backend, extra_bufts, GGML_TYPE_Q8_0, hidden, 3 * hidden);
        const auto out_exp = expected_buft(backend, extra_bufts, GGML_TYPE_Q8_0, hidden, hidden);
        const auto ffn_in_exp = expected_buft(backend, extra_bufts, GGML_TYPE_Q8_0, hidden, intermediate);
        const auto ffn_out_exp = expected_buft(backend, extra_bufts, GGML_TYPE_Q8_0, intermediate, hidden);
        const auto proj_exp = expected_buft(backend, extra_bufts, GGML_TYPE_Q8_0, hidden, cfg.head.hidden_size);
        const auto head_exp = expected_buft(backend, extra_bufts, GGML_TYPE_Q8_0, cfg.head.hidden_size, cfg.head.hidden_size);
        const auto spk_exp = expected_buft(backend, extra_bufts, GGML_TYPE_Q8_0, cfg.head.hidden_size, cfg.num_speakers);

        check_tensor_buft(packed_weights->pre_encode.weight.tensor, pre_exp, plain_buft, "packed pre_encode");
        check_tensor_buft(packed_weights->encoder.layers[0].qkv.weight.tensor, qkv_exp, plain_buft, "packed qkv");
        check_tensor_buft(packed_weights->encoder.layers[0].attention_output.weight.tensor, out_exp, plain_buft, "packed out");
        check_tensor_buft(packed_weights->encoder.layers[0].ffn_in.weight.tensor, ffn_in_exp, plain_buft, "packed ffn_in");
        check_tensor_buft(packed_weights->encoder.layers[0].ffn_out.weight.tensor, ffn_out_exp, plain_buft, "packed ffn_out");
        check_tensor_buft(packed_weights->encoder_projection.weight.tensor, proj_exp, plain_buft, "packed encoder_proj");
        check_tensor_buft(packed_weights->head_hidden.weight.tensor, head_exp, plain_buft, "packed head_hidden");
        check_tensor_buft(packed_weights->speaker_head.weight.tensor, spk_exp, plain_buft, "packed speaker_head");
        check_tensor_buft(packed_weights->subpixel_upsample.weight.tensor, nullptr, plain_buft, "subpixel stays plain");
        check_tensor_buft(packed_weights->encoder.input_norm.weight->tensor, nullptr, plain_buft, "norm stays plain");
        check_tensor_buft(packed_weights->speaker_head.bias->tensor, nullptr, plain_buft, "bias stays plain");

        const bool any_extra = pre_exp || qkv_exp || out_exp || ffn_in_exp || ffn_out_exp || proj_exp || head_exp || spk_exp;
        require(packed_weights->store->extra_buffers().empty() == !any_extra, "extra buffers presence matches probe");

        const auto f32_weights = load_weights(
            assets, execution,
            engine::assets::TensorStorageType::F32, 2ull * 1024ull * 1024ull, true);
        const auto f32_exp = expected_buft(backend, extra_bufts, GGML_TYPE_F32, hidden, 3 * hidden);
        check_tensor_buft(f32_weights->encoder.layers[0].qkv.weight.tensor, f32_exp, plain_buft, "f32 qkv");

        const int64_t batch = 2;
        const int64_t frames = 9;
        const auto features = pseudo_random(static_cast<size_t>(batch * frames * stacked), 123, 0.5f);
        const auto pre_plain = run_pre_encode(execution, assets, *plain_weights, features, batch, frames);
        const auto pre_packed = run_pre_encode(execution, assets, *packed_weights, features, batch, frames);
        check_close(pre_packed, pre_plain, 1.0e-4f, "pre_encode");

        const std::vector<int64_t> lengths = {9, 6};
        for (bool flash : {false, true}) {
            const auto enc_plain = run_encoder(execution, assets, *plain_weights, pre_plain, batch, frames, lengths, flash);
            const auto enc_packed = run_encoder(execution, assets, *packed_weights, pre_packed, batch, frames, lengths, flash);
            check_close(enc_packed, enc_plain, 5.0e-3f, std::string("encoder flash=") + (flash ? "1" : "0"));
        }

        std::unique_ptr<Nemotron3DiarTransformerEncoderGraph> reused;
        ensure_encoder_graph(reused, execution, assets, *packed_weights, 64ull * 1024ull * 1024ull, 1, 7, false);
        const auto single_a = pseudo_random(static_cast<size_t>(7 * hidden), 201, 0.5f);
        const auto single_b = pseudo_random(static_cast<size_t>(7 * hidden), 202, 0.5f);
        auto run_once = [&](const std::vector<float> & in, int64_t len) {
            core::write_tensor_f32(reused->runtime->input(), in);
            core::write_tensor_f16(reused->runtime->attention_mask(), attention_mask({len}, 7));
            core::write_tensor_f32(reused->frame_mask, frame_mask({len}, 7));
            reused->runtime->run();
            std::vector<float> out;
            core::read_tensor_f32_into(reused->runtime->output().tensor, out);
            return out;
        };
        const auto out_a1 = run_once(single_a, 7);
        const auto out_b = run_once(single_b, 5);
        const auto out_a2 = run_once(single_a, 7);
        require(out_a1 == out_a2, "reused graph A-B-A changed output");
        require(out_a1 != out_b, "reused graph produced constant output");

        std::cout << "nemotron_3_diar_cpu_repack_test: PASS (extra buffers="
                  << packed_weights->store->extra_buffers().size() << ")\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "nemotron_3_diar_cpu_repack_test: FAIL: " << error.what() << "\n";
        return 1;
    }
}
