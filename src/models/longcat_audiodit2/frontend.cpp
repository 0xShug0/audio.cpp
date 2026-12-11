#include "engine/models/longcat_audiodit2/frontend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/text_encoders/t5_encoder_runtime.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/tokenizers/sentencepiece.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/TN/languages.h"
#include "unicode.h"
#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace engine::models::longcat_audiodit2 {
std::string normalize_text(const std::string &text, bool text_normalization, std::string_view language) {
    std::string expanded;
    const auto *input = &text;
    if (text_normalization && !text.empty()) {
        namespace tn = engine::text::normalization;
        if (language.empty() || language == "auto") {
            const auto points = unicode_cpts_from_utf8(text);
            language = std::any_of(points.begin(), points.end(), [](uint32_t cp) {
                return cp >= 0x4e00 && cp <= 0x9fff;
            }) ? "zh" : "en";
        }
        if (language == "zh") {
            static const tn::Frontend chinese(tn::chinese());
            expanded = chinese.normalize(text);
        } else if (language == "en") {
            static const tn::Frontend english(tn::english());
            expanded = english.normalize(text);
        } else {
            throw runtime::InvalidRequestError("LongCat text_normalization_language must be auto, en or zh");
        }
        input = &expanded;
    }
    std::string out;
    bool space = false;
    for (auto cp : unicode_cpts_from_utf8(*input)) {
        cp = unicode_tolower(cp);
        if (cp == '"' || cp == 0x201c || cp == 0x201d || cp == 0x2018 || cp == 0x2019 ||
            unicode_cpt_flags_from_cpt(cp).is_whitespace) {
            if (!space)
                out += ' ';
            space = true;
        } else {
            out += unicode_cpt_to_utf8(cp);
            space = false;
        }
    }
    return out;
}
double estimate_seconds(const std::string &text) {
    int64_t chinese = 0, letters = 0, other = 0;
    for (const auto cp : unicode_cpts_from_utf8(text)) {
        if (unicode_cpt_flags_from_cpt(cp).is_whitespace)
            continue;
        if (cp >= 0x4e00 && cp <= 0x9fff)
            ++chinese;
        else if (unicode_cpt_flags_from_cpt(cp).is_letter)
            ++letters;
        else
            ++other;
    }
    if (chinese > letters)
        chinese += other;
    else
        letters += other;
    return chinese * .21 + letters * .082;
}
class Frontend::Impl {
  public:
    core::ExecutionContext &execution;
    std::shared_ptr<const Assets> assets;
    std::shared_ptr<core::BackendWeightStore> store;
    modules::T5BaseEncoderWeights weights;
    std::unique_ptr<modules::T5EncoderRuntime> runtime;
    std::vector<tokenizers::SentencePiecePiece> pieces;
    std::vector<int32_t> ids;
    std::unique_ptr<core::PreparedGraph> graph;
    core::TensorValue input_ids, input_hidden, output;
    int64_t length = 0;
    Impl(core::ExecutionContext &e, std::shared_ptr<const Assets> a, assets::TensorStorageType storage)
        : execution(e), assets(std::move(a)),
          store(std::make_shared<core::BackendWeightStore>(e.backend(), e.backend_type(),
                                                           "longcat_audiodit2.text.weights", 4 * 1024 * 1024)),
          pieces(tokenizers::load_sentencepiece_model(assets->resources.require_file("tokenizer"))) {
        const auto &source = *assets->weights;
        const auto load = [&](const std::string &name) {
            const auto full = "text_encoder." + name;
            return store->load_tensor(source, full, storage, source.require_metadata(full).shape);
        };
        const auto linear = [&](const std::string &name) {
            const auto full = "text_encoder." + name;
            const auto shape = source.require_metadata(full + ".weight").shape;
            return modules::binding::linear_from_source(*store, source, full, storage, shape[0], shape[1], false);
        };
        weights.embed_tokens = load("shared.weight");
        weights.final_layer_norm = load("encoder.final_layer_norm.weight");
        for (int64_t i = 0; i < assets->text.layers; ++i) {
            const auto p = "encoder.block." + std::to_string(i);
            modules::T5BaseEncoderLayerWeights w;
            w.self_attention_layer_norm = load(p + ".layer.0.layer_norm.weight");
            w.ffn_layer_norm = load(p + ".layer.1.layer_norm.weight");
            w.q_proj = linear(p + ".layer.0.SelfAttention.q");
            w.k_proj = linear(p + ".layer.0.SelfAttention.k");
            w.v_proj = linear(p + ".layer.0.SelfAttention.v");
            w.o_proj = linear(p + ".layer.0.SelfAttention.o");
            w.gate_proj = linear(p + ".layer.1.DenseReluDense.wi_0");
            w.wi_proj = linear(p + ".layer.1.DenseReluDense.wi_1");
            w.wo_proj = linear(p + ".layer.1.DenseReluDense.wo");
            w.relative_attention_bias = load(p + ".layer.0.SelfAttention.relative_attention_bias.weight");
            weights.layers.push_back(std::move(w));
        }
        store->upload();
        auto config = assets->text;
        config.flash_attention = e.backend_type() != core::BackendType::Cpu;
        modules::T5EncoderRuntimeConfig policy;
        policy.label = "longcat_audiodit2.text";
        auto owner = store;
        auto binding = weights;
        runtime = std::make_unique<modules::T5EncoderRuntime>(
            e, config,
            [owner, binding] {
                return modules::T5EncoderRuntimeWeights{owner, binding, std::nullopt};
            },
            policy);
    }
    std::vector<float> encode(const std::string &text) {
        const auto started = std::chrono::steady_clock::now();
        ids = tokenizers::tokenize_sentencepiece(pieces, text);
        ids.push_back(1);
        debug::trace_log_i32("longcat_audiodit2.text.tokens", {static_cast<int64_t>(ids.size())}, ids);
        const auto hidden = runtime->encode(ids);
        if (!graph || length != static_cast<int64_t>(ids.size())) {
            graph.reset();
            length = static_cast<int64_t>(ids.size());
            graph = std::make_unique<core::PreparedGraph>(
                execution, core::PreparedGraphConfig{"longcat_audiodit2.text.output", 2 * 1024 * 1024, 1024});
            auto &ctx = graph->build_context();
            input_ids = core::make_tensor(ctx, GGML_TYPE_I32, core::TensorShape::from_dims({1, length}));
            input_hidden = core::make_tensor(ctx, GGML_TYPE_F32,
                                             core::TensorShape::from_dims({1, length, assets->text.hidden_size}));
            ggml_set_input(input_ids.tensor);
            ggml_set_input(input_hidden.tensor);
            const auto embedding = modules::EmbeddingModule({assets->text.vocab_size, assets->text.hidden_size})
                                       .build(ctx, input_ids, weights.embed_tokens);
            modules::LayerNormModule norm({assets->text.hidden_size, 1e-6f, false, false});
            output = modules::AddModule().build(ctx, norm.build(ctx, input_hidden, {}), norm.build(ctx, embedding, {}));
            ggml_set_output(output.tensor);
            ggml_build_forward_expand(graph->graph(), output.tensor);
            graph->allocate();
        }
        core::write_tensor_i32(input_ids, ids);
        core::write_tensor_f32(input_hidden, hidden);
        graph->compute();
        auto result = core::read_tensor_f32(output.tensor);
        debug::timing_log_scalar("longcat_audiodit2.text.total_ms", debug::elapsed_ms(started));
        return result;
    }
};
Frontend::Frontend(core::ExecutionContext &e, std::shared_ptr<const Assets> a, assets::TensorStorageType s)
    : impl_(std::make_unique<Impl>(e, std::move(a), s)) {}
Frontend::~Frontend() = default;
std::vector<float> Frontend::encode(const std::string &text) { return impl_->encode(text); }
const std::vector<int32_t> &Frontend::tokens() const { return impl_->ids; }
} // namespace engine::models::longcat_audiodit2
