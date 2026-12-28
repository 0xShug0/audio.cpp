#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/models/qwen3_asr/assets.h"
#include "engine/models/qwen3_asr/thinker.h"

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

constexpr int64_t kDecHidden = 64;
constexpr int64_t kDecInter = 128;
constexpr int64_t kDecHeads = 4;
constexpr int64_t kDecKvHeads = 2;
constexpr int64_t kDecHeadDim = 16;
constexpr int64_t kVocab = 128;

struct CtxDeleter {
    void operator()(ggml_context * ctx) const noexcept { if (ctx) ggml_free(ctx); }
};

void check(bool ok, const std::string & msg) {
    if (!ok) throw std::runtime_error(msg);
}

std::vector<float> pseudo_rand(size_t n, uint64_t seed, float scale = 0.25f) {
    std::vector<float> out(n);
    uint64_t s = seed;
    for (auto & v : out) {
        s += 0x9e3779b97f4a7c15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        v = (static_cast<float>(z >> 40) / static_cast<float>(1ull << 23) - 1.0f) * scale;
    }
    return out;
}

void add_f32(ggml_context * ctx, gguf_context * gguf, const std::string & name,
             const std::vector<int64_t> & shape, uint64_t & seed, float scale = 0.25f) {
    int64_t ne[4] = {1, 1, 1, 1};
    size_t n = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        ne[i] = shape[shape.size() - 1 - i];
        n *= static_cast<size_t>(shape[i]);
    }
    auto * t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(shape.size()), ne);
    auto vals = pseudo_rand(n, seed++, scale);
    std::copy(vals.begin(), vals.end(), static_cast<float *>(t->data));
    ggml_set_name(t, name.c_str());
    gguf_add_tensor(gguf, t);
}

void add_q8(ggml_context * ctx, gguf_context * gguf, const std::string & name,
            int64_t rows, int64_t cols, uint64_t & seed, float scale = 0.25f) {
    auto * t = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, cols, rows);
    auto vals = pseudo_rand(static_cast<size_t>(rows * cols), seed++, scale);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, vals.data(), t->data, 0, rows, cols, nullptr);
    ggml_set_name(t, name.c_str());
    gguf_add_tensor(gguf, t);
}

void write_synthetic_gguf(const std::filesystem::path & path) {
    std::unique_ptr<ggml_context, CtxDeleter> ctx(ggml_init({16ull * 1024ull * 1024ull, nullptr, false}));
    std::unique_ptr<gguf_context, void (*)(gguf_context *)> gguf(gguf_init_empty(), gguf_free);
    uint64_t seed = 100;

    const std::string tp = "thinker.model";
    add_f32(ctx.get(), gguf.get(), tp + ".embed_tokens.weight", {kVocab, kDecHidden}, seed);
    {
        const std::string lp = tp + ".layers.0";
        add_f32(ctx.get(), gguf.get(), lp + ".input_layernorm.weight", {kDecHidden}, seed, 0.5f);
        add_q8(ctx.get(), gguf.get(), lp + ".self_attn.q_proj.weight", kDecHeads * kDecHeadDim, kDecHidden, seed);
        add_q8(ctx.get(), gguf.get(), lp + ".self_attn.k_proj.weight", kDecKvHeads * kDecHeadDim, kDecHidden, seed);
        add_q8(ctx.get(), gguf.get(), lp + ".self_attn.v_proj.weight", kDecKvHeads * kDecHeadDim, kDecHidden, seed);
        add_q8(ctx.get(), gguf.get(), lp + ".self_attn.o_proj.weight", kDecHidden, kDecHeads * kDecHeadDim, seed);
        add_f32(ctx.get(), gguf.get(), lp + ".self_attn.q_norm.weight", {kDecHeadDim}, seed, 0.5f);
        add_f32(ctx.get(), gguf.get(), lp + ".self_attn.k_norm.weight", {kDecHeadDim}, seed, 0.5f);
        add_f32(ctx.get(), gguf.get(), lp + ".post_attention_layernorm.weight", {kDecHidden}, seed, 0.5f);
        add_q8(ctx.get(), gguf.get(), lp + ".mlp.gate_proj.weight", kDecInter, kDecHidden, seed);
        add_q8(ctx.get(), gguf.get(), lp + ".mlp.up_proj.weight", kDecInter, kDecHidden, seed);
        add_q8(ctx.get(), gguf.get(), lp + ".mlp.down_proj.weight", kDecHidden, kDecInter, seed);
    }
    add_f32(ctx.get(), gguf.get(), tp + ".norm.weight", {kDecHidden}, seed, 0.5f);
    add_q8(ctx.get(), gguf.get(), "thinker.lm_head.weight", kVocab, kDecHidden, seed);

    check(gguf_write_to_file(gguf.get(), path.string().c_str(), false), "write gguf");
}

}  // namespace

int main() {
    try {
        const auto dir = std::filesystem::temp_directory_path() / "audiocpp_qwen3_repack_test";
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        const auto path = dir / "synthetic.gguf";
        write_synthetic_gguf(path);

        auto assets = std::make_shared<engine::models::qwen3_asr::Qwen3ASRAssets>();
        assets->model_weights = engine::assets::open_tensor_source(path);
        auto & tc = assets->config.text_decoder;
        tc.vocab_size = kVocab;
        tc.output_size = kVocab;
        tc.hidden_size = kDecHidden;
        tc.intermediate_size = kDecInter;
        tc.num_hidden_layers = 1;
        tc.num_attention_heads = kDecHeads;
        tc.num_key_value_heads = kDecKvHeads;
        tc.head_dim = kDecHeadDim;
        tc.max_position_embeddings = 128;
        tc.eos_token_ids = {127};

        engine::core::ExecutionContext exec({engine::core::BackendType::Cpu, 0, 2});
        engine::models::qwen3_asr::Qwen3ASRPrompt prompt;
        prompt.input_ids = {1, 2, 3, 4, 5, 6, 7, 8};
        prompt.audio_token_positions = {2, 3, 4, 5};
        engine::models::qwen3_asr::Qwen3ASRAudioEmbeddings embeddings;
        embeddings.tokens = 4;
        embeddings.hidden_size = kDecHidden;
        embeddings.values = pseudo_rand(4 * kDecHidden, 777);

        for (bool packed : {false, true}) {
            engine::models::qwen3_asr::Qwen3ASRPerfSettings p_plain;
            p_plain.packed_projections = packed;
            p_plain.cpu_repack = false;
            engine::models::qwen3_asr::Qwen3ASRPerfSettings p_repack = p_plain;
            p_repack.cpu_repack = true;

            engine::models::qwen3_asr::Qwen3ASRThinkerRuntime t_plain(
                assets, exec, 16ull << 20, 16ull << 20, 4ull << 20, engine::assets::TensorStorageType::Native, p_plain);
            engine::models::qwen3_asr::Qwen3ASRThinkerRuntime t_repack(
                assets, exec, 16ull << 20, 16ull << 20, 4ull << 20, engine::assets::TensorStorageType::Native, p_repack);

            engine::models::qwen3_asr::Qwen3ASRGenerationOptions gen;
            gen.max_new_tokens = 8;
            const auto out_plain = t_plain.generate(prompt, embeddings, gen);
            const auto out_repack = t_repack.generate(prompt, embeddings, gen);
            check(out_plain.token_ids == out_repack.token_ids,
                  std::string("thinker generate mismatch packed=") + (packed ? "1" : "0"));

            const auto cls_plain = t_plain.classify_prompt(prompt, embeddings);
            const auto cls_repack = t_repack.classify_prompt(prompt, embeddings);
            check(cls_plain == cls_repack,
                  std::string("thinker classify mismatch packed=") + (packed ? "1" : "0"));
            std::cout << "thinker packed=" << packed << ": PASS\n";
        }

        std::filesystem::remove_all(dir);
        std::cout << "qwen3_asr_cpu_repack_test: PASS\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "qwen3_asr_cpu_repack_test: FAIL: " << e.what() << "\n";
        return 1;
    }
}
