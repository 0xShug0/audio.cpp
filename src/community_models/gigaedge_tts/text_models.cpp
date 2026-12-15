#include "engine/community_models/gigaedge_tts/text_models.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/runtime/cache_slots.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <unordered_map>

namespace engine::models::gigaedge_tts {
namespace {

constexpr size_t kWeightArenaBytes = 4ULL * 1024ULL * 1024ULL;
constexpr size_t kGraphArenaBytes = 16ULL * 1024ULL * 1024ULL;
constexpr size_t kIoArenaBytes = 256ULL * 1024ULL;
// Graphs kept over all the models, the least recently used evicted: one graph and its buffers per input length
// otherwise grow with every new word or row length of a long session.
constexpr size_t kCachedGraphs = 16;

struct ContextDeleter {
    void operator()(ggml_context * context) const noexcept {
        if (context != nullptr) {
            ggml_free(context);
        }
    }
};

// One graph of a text model for one input length.
struct Graph {
    ~Graph() {
        core::free_backend_graph_plan(backend, plan);
        core::release_backend_graph_resources(backend, graph);
        if (allocator != nullptr) {
            ggml_gallocr_free(allocator);
        }
        if (io_buffer != nullptr) {
            ggml_backend_buffer_free(io_buffer);
        }
    }
    ggml_backend_t backend = nullptr;
    std::unique_ptr<ggml_context, ContextDeleter> io;
    std::unique_ptr<ggml_context, ContextDeleter> nodes;
    ggml_backend_buffer_t io_buffer = nullptr;
    ggml_gallocr_t allocator = nullptr;
    ggml_backend_graph_plan_t plan = nullptr;
    ggml_cgraph * graph = nullptr;
    std::vector<ggml_tensor *> inputs;
    ggml_tensor * output = nullptr;
};

enum class Kind { Stress, Pairs, Marked };

struct ModelSpec {
    Kind kind;
    std::string prefix;
    int64_t layers;
    int64_t hidden;
    int64_t heads;
};

}  // namespace

struct GigaEdgeTextModels::State {
    std::shared_ptr<const GigaEdgeTtsAssets> assets;
    ggml_backend_t backend = nullptr;
    core::BackendType backend_type = core::BackendType::Cpu;
    std::shared_ptr<core::BackendWeightStore> store;
    std::unordered_map<std::string, ggml_tensor *> weights;
    std::map<std::string, ModelSpec> models; // by package file name
    runtime::CacheSlots<std::pair<std::string, int64_t>, std::unique_ptr<Graph>> graphs{kCachedGraphs};
    // Host parts of the marked-word model: the palette-coded table and the classifier head.
    std::vector<int8_t> codes;
    std::vector<float> palette;
    std::vector<float> clf0_w, clf0_b, clf3_w, clf3_b;
    std::vector<float> rope_positions; // [positions][16] of the stress model: sin half, cos half

    ~State() {
        graphs.clear();
        store.reset();
        if (backend != nullptr) {
            core::cancel_unregister_backend(backend);
            ggml_backend_free(backend);
        }
    }

    ggml_tensor * w(const std::string & name) const {
        const auto found = weights.find(name);
        if (found == weights.end()) {
            throw std::runtime_error("GigaEdge TTS missing text model tensor: " + name);
        }
        return found->second;
    }

    ggml_tensor * linear(ggml_context * g, ggml_tensor * x, const std::string & name) const {
        return ggml_add(g, ggml_mul_mat(g, w(name + ".weight"), x), w(name + ".bias"));
    }

    ggml_tensor * norm(ggml_context * g, ggml_tensor * x, const std::string & name) const {
        return ggml_add(g, ggml_mul(g, ggml_norm(g, x, 1.0e-12F), w(name + ".weight")), w(name + ".bias"));
    }

    // Self-attention of x [C, T] without a mask; `rope` turns q and k [d, T, h] before the scores.
    ggml_tensor * attention(ggml_context * g, ggml_tensor * x, const std::string & q, const std::string & k,
                            const std::string & v, int64_t heads,
                            const std::function<ggml_tensor *(ggml_tensor *)> & rope) const {
        const int64_t C = x->ne[0];
        const int64_t T = x->ne[1];
        const int64_t d = C / heads;
        auto * q4 = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, linear(g, x, q), d, heads, T), 0, 2, 1, 3));
        auto * k4 = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, linear(g, x, k), d, heads, T), 0, 2, 1, 3));
        auto * vt = ggml_cont(g, ggml_permute(g, ggml_reshape_3d(g, linear(g, x, v), d, heads, T), 1, 2, 0, 3));
        if (rope) {
            q4 = rope(q4);
            k4 = rope(k4);
        }
        auto * scores = ggml_scale(g, ggml_mul_mat(g, k4, q4), 1.0F / std::sqrt(static_cast<float>(d)));
        auto * out = ggml_mul_mat(g, vt, ggml_soft_max(g, scores));
        return ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, out, 0, 2, 1, 3)), C, T);
    }

    // A new graph for the cache: evicts before it allocates, so that the cache never holds more buffers than its
    // capacity.
    std::unique_ptr<Graph> new_graph() {
        graphs.set_capacity(kCachedGraphs - 1);
        graphs.set_capacity(kCachedGraphs);
        auto out = std::make_unique<Graph>();
        out->backend = backend;
        out->io.reset(ggml_init({kIoArenaBytes, nullptr, true}));
        out->nodes.reset(ggml_init({kGraphArenaBytes, nullptr, true}));
        return out;
    }

    Graph & keep(const ModelSpec & spec, int64_t T, std::unique_ptr<Graph> graph) {
        auto & out = *graph;
        graphs.put({spec.prefix, T}, std::move(graph));
        return out;
    }

    void finish(Graph & graph, ggml_tensor * output) const {
        graph.output = ggml_cont(graph.nodes.get(), output);
        ggml_set_output(graph.output);
        graph.graph = ggml_new_graph_custom(graph.nodes.get(), 8192, false);
        ggml_build_forward_expand(graph.graph, graph.output);
        graph.io_buffer = ggml_backend_alloc_ctx_tensors(graph.io.get(), backend);
        graph.allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (graph.io_buffer == nullptr || graph.allocator == nullptr ||
            !ggml_gallocr_reserve(graph.allocator, graph.graph) || !ggml_gallocr_alloc_graph(graph.allocator, graph.graph)) {
            throw std::runtime_error("GigaEdge TTS failed to allocate a text model graph");
        }
        graph.plan = core::create_backend_graph_plan_if_host(backend, graph.graph);
    }

    static ggml_tensor * input(Graph & graph, ggml_type type, int64_t ne0, int64_t ne1 = 1) {
        auto * tensor = ggml_new_tensor_2d(graph.io.get(), type, ne0, ne1);
        ggml_set_input(tensor);
        graph.inputs.push_back(tensor);
        return tensor;
    }

    // The stress model (RoFormer): token logits [3, T]. Inputs: ids, cos, sin [16, T], the rotation matrix [16, 16].
    Graph & stress_graph(const ModelSpec & spec, int64_t T) {
        if (auto * cached = graphs.find({spec.prefix, T})) {
            return **cached;
        }
        auto graph = new_graph();
        auto * g = graph->nodes.get();
        const auto & p = spec.prefix;
        auto * ids = input(*graph, GGML_TYPE_I32, T);
        auto * cos = input(*graph, GGML_TYPE_F32, 16, T);
        auto * sin = input(*graph, GGML_TYPE_F32, 16, T);
        auto * rotate = input(*graph, GGML_TYPE_F32, 16, 16);
        auto * type = w(p + ".roformer.embeddings.token_type_embeddings.weight");
        auto * x = ggml_add(g, ggml_get_rows(g, w(p + ".roformer.embeddings.word_embeddings.weight"), ids),
                            ggml_view_1d(g, type, spec.hidden, 0));
        x = norm(g, x, p + ".roformer.embeddings.LayerNorm");
        const auto rope = [&](ggml_tensor * t) {
            return ggml_add(g, ggml_mul(g, t, cos), ggml_mul(g, ggml_mul_mat(g, rotate, t), sin));
        };
        for (int64_t layer = 0; layer < spec.layers; ++layer) {
            const auto l = p + ".roformer.encoder.layer." + std::to_string(layer) + ".";
            auto * a = attention(g, x, l + "attention.self.query", l + "attention.self.key", l + "attention.self.value",
                                 spec.heads, rope);
            x = norm(g, ggml_add(g, linear(g, a, l + "attention.output.dense"), x), l + "attention.output.LayerNorm");
            auto * f = ggml_gelu_erf(g, linear(g, x, l + "intermediate.dense"));
            x = norm(g, ggml_add(g, linear(g, f, l + "output.dense"), x), l + "output.LayerNorm");
        }
        finish(*graph, linear(g, x, p + ".classifier"));
        return keep(spec, T, std::move(graph));
    }

    // The model of pairs (DistilBERT): the logits [2] of the first token of one row of T tokens.
    Graph & pairs_graph(const ModelSpec & spec, int64_t T) {
        if (auto * cached = graphs.find({spec.prefix, T})) {
            return **cached;
        }
        auto graph = new_graph();
        auto * g = graph->nodes.get();
        const auto p = spec.prefix + ".distilbert.";
        auto * ids = input(*graph, GGML_TYPE_I32, T);
        auto * pos = w(p + "embeddings.position_embeddings.weight");
        auto * x = ggml_add(g, ggml_get_rows(g, w(p + "embeddings.word_embeddings.weight"), ids),
                            ggml_view_2d(g, pos, spec.hidden, T, pos->nb[1], 0));
        x = norm(g, x, p + "embeddings.LayerNorm");
        for (int64_t layer = 0; layer < spec.layers; ++layer) {
            const auto l = p + "transformer.layer." + std::to_string(layer) + ".";
            auto * a = attention(g, x, l + "attention.q_lin", l + "attention.k_lin", l + "attention.v_lin", spec.heads,
                                 nullptr);
            x = norm(g, ggml_add(g, linear(g, a, l + "attention.out_lin"), x), l + "sa_layer_norm");
            auto * f = linear(g, ggml_gelu_erf(g, linear(g, x, l + "ffn.lin1")), l + "ffn.lin2");
            x = norm(g, ggml_add(g, f, x), l + "output_layer_norm");
        }
        auto * first = ggml_view_2d(g, x, spec.hidden, 1, x->nb[1], 0);
        auto * h = ggml_relu(g, linear(g, first, spec.prefix + ".pre_classifier"));
        finish(*graph, linear(g, h, spec.prefix + ".classifier"));
        return keep(spec, T, std::move(graph));
    }

    // The model of a marked word (Silero BERT): hidden states [312, T] of one padded row; embeddings come in.
    Graph & marked_graph(const ModelSpec & spec, int64_t T) {
        if (auto * cached = graphs.find({spec.prefix, T})) {
            return **cached;
        }
        auto graph = new_graph();
        auto * g = graph->nodes.get();
        const auto p = spec.prefix + ".bert.";
        auto * x = input(*graph, GGML_TYPE_F32, spec.hidden, T);
        auto * pos = w(p + "embeddings.position_embeddings.weight");
        auto * type = w(p + "embeddings.token_type_embeddings.weight");
        x = ggml_add(g, ggml_add(g, x, ggml_view_1d(g, type, spec.hidden, 0)),
                     ggml_view_2d(g, pos, spec.hidden, T, pos->nb[1], 0));
        x = norm(g, x, p + "embeddings.LayerNorm");
        for (int64_t layer = 0; layer < spec.layers; ++layer) {
            const auto l = p + "encoder.layer." + std::to_string(layer) + ".";
            auto * a = attention(g, x, l + "attention.self.query", l + "attention.self.key", l + "attention.self.value",
                                 spec.heads, nullptr);
            x = norm(g, ggml_add(g, linear(g, a, l + "attention.output.dense"), x), l + "attention.output.LayerNorm");
            auto * f = ggml_gelu_erf(g, linear(g, x, l + "intermediate.dense"));
            x = norm(g, ggml_add(g, linear(g, f, l + "output.dense"), x), l + "output.LayerNorm");
        }
        finish(*graph, x);
        return keep(spec, T, std::move(graph));
    }

    static void compute(Graph & graph) {
        const auto status =
            core::compute_backend_graph(graph.backend, graph.graph, graph.plan, "GigaEdge TTS text model");
        ggml_backend_synchronize(graph.backend);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("GigaEdge TTS text model compute failed");
        }
    }

    static std::vector<float> read(const ggml_tensor * tensor) {
        std::vector<float> out(static_cast<size_t>(ggml_nelements(tensor)));
        ggml_backend_tensor_get(tensor, out.data(), 0, out.size() * sizeof(float));
        return out;
    }

    static std::vector<int32_t> ids_of(const int64_t * data, size_t count) {
        std::vector<int32_t> out(count);
        for (size_t i = 0; i < count; ++i) {
            out[i] = static_cast<int32_t>(data[i]);
        }
        return out;
    }

    void run_stress(const ModelSpec & spec, sdk::Interpreter & model) {
        auto ids_tensor = model.Input("input_ids");
        const auto & shape = ids_tensor->GetShape();
        const int64_t rows = shape.at(0);
        const int64_t T = shape.at(1);
        if (T * 16 > static_cast<int64_t>(rope_positions.size())) {
            throw std::runtime_error("GigaEdge TTS stress model: the word is longer than the positions");
        }
        auto logits = model.Output("logits");
        logits->Resize({static_cast<int>(rows), static_cast<int>(T), 3});
        auto & graph = stress_graph(spec, T);
        std::vector<float> cos(static_cast<size_t>(16 * T));
        std::vector<float> sin(static_cast<size_t>(16 * T));
        for (int64_t t = 0; t < T; ++t) {
            const float * row = rope_positions.data() + t * 16;
            for (int64_t i = 0; i < 8; ++i) {
                sin[static_cast<size_t>(t * 16 + 2 * i)] = sin[static_cast<size_t>(t * 16 + 2 * i + 1)] = row[i];
                cos[static_cast<size_t>(t * 16 + 2 * i)] = cos[static_cast<size_t>(t * 16 + 2 * i + 1)] = row[8 + i];
            }
        }
        std::vector<float> rotate(16 * 16, 0.0F);
        for (int64_t i = 0; i < 8; ++i) {
            rotate[static_cast<size_t>((2 * i) * 16 + 2 * i + 1)] = -1.0F; // out[2i] = -q[2i + 1]
            rotate[static_cast<size_t>((2 * i + 1) * 16 + 2 * i)] = 1.0F;  // out[2i + 1] = q[2i]
        }
        for (int64_t r = 0; r < rows; ++r) {
            const auto ids = ids_of(ids_tensor->Int64Data() + r * T, static_cast<size_t>(T));
            ggml_backend_tensor_set(graph.inputs[0], ids.data(), 0, ids.size() * sizeof(int32_t));
            ggml_backend_tensor_set(graph.inputs[1], cos.data(), 0, cos.size() * sizeof(float));
            ggml_backend_tensor_set(graph.inputs[2], sin.data(), 0, sin.size() * sizeof(float));
            ggml_backend_tensor_set(graph.inputs[3], rotate.data(), 0, rotate.size() * sizeof(float));
            compute(graph);
            const auto out = read(graph.output); // [T][3]
            std::copy(out.begin(), out.end(), logits->FloatData() + r * T * 3);
        }
    }

    void run_pairs(const ModelSpec & spec, sdk::Interpreter & model) {
        auto ids_tensor = model.Input("input_ids");
        auto mask = model.Input("attention_mask");
        const auto & shape = ids_tensor->GetShape();
        const int64_t rows = shape.at(0);
        const int64_t T = shape.at(1);
        auto logits = model.Output("logits");
        logits->Resize({static_cast<int>(rows), 2});
        for (int64_t r = 0; r < rows; ++r) {
            // Padding keys are masked: the first token sees the row without them.
            int64_t length = 0;
            for (int64_t t = 0; t < T; ++t) {
                length = mask->Int64Data()[r * T + t] != 0 ? t + 1 : length;
            }
            length = std::max<int64_t>(length, 1);
            auto & graph = pairs_graph(spec, length);
            const auto ids = ids_of(ids_tensor->Int64Data() + r * T, static_cast<size_t>(length));
            ggml_backend_tensor_set(graph.inputs[0], ids.data(), 0, ids.size() * sizeof(int32_t));
            compute(graph);
            const auto out = read(graph.output);
            logits->FloatData()[r * 2] = out[0];
            logits->FloatData()[r * 2 + 1] = out[1];
        }
    }

    void run_marked(const ModelSpec & spec, sdk::Interpreter & model) {
        auto ids_tensor = model.Input("input_ids");
        auto starts = model.Input("homo_start_ids");
        auto ends = model.Input("homo_end_ids");
        const auto & shape = ids_tensor->GetShape();
        const int64_t rows = shape.at(0);
        const int64_t T = shape.at(1);
        const int64_t H = spec.hidden;
        auto logits = model.Output("logits");
        logits->Resize({static_cast<int>(rows), 1});
        auto & graph = marked_graph(spec, T);
        const int64_t table_rows = static_cast<int64_t>(codes.size()) / H;
        std::vector<float> embedded(static_cast<size_t>(H * T));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t t = 0; t < T; ++t) {
                const int64_t id = ids_tensor->Int64Data()[r * T + t];
                if (id < 0 || id >= table_rows) {
                    throw std::runtime_error("GigaEdge TTS homograph model: token id out of the table");
                }
                for (int64_t c = 0; c < H; ++c) {
                    const int code = static_cast<int>(codes[static_cast<size_t>(id * H + c)]) + 128;
                    embedded[static_cast<size_t>(t * H + c)] = palette.at(static_cast<size_t>(code));
                }
            }
            ggml_backend_tensor_set(graph.inputs[0], embedded.data(), 0, embedded.size() * sizeof(float));
            compute(graph);
            const auto hidden = read(graph.output); // [T][H]
            const int64_t start = starts->Int64Data()[r];
            const int64_t end = ends->Int64Data()[r];
            if (start < 0 || start >= T || end > T) {
                throw std::runtime_error("GigaEdge TTS homograph model: marker out of the row");
            }
            // The head: the start marker and the mean of the word between the markers.
            std::vector<float> features(static_cast<size_t>(2 * H), 0.0F);
            std::copy_n(hidden.data() + start * H, H, features.data());
            const int64_t count = end - (start + 1);
            for (int64_t t = start + 1; t < end; ++t) {
                for (int64_t c = 0; c < H; ++c) {
                    features[static_cast<size_t>(H + c)] += hidden[static_cast<size_t>(t * H + c)];
                }
            }
            for (int64_t c = 0; c < H; ++c) {
                auto & value = features[static_cast<size_t>(H + c)];
                value = count > 0 ? value / static_cast<float>(count) : std::nanf("");
            }
            const int64_t hidden_out = static_cast<int64_t>(clf0_b.size());
            double logit = clf3_b.at(0);
            for (int64_t o = 0; o < hidden_out; ++o) {
                double sum = clf0_b[static_cast<size_t>(o)];
                for (int64_t k = 0; k < 2 * H; ++k) {
                    sum += static_cast<double>(clf0_w[static_cast<size_t>(o * 2 * H + k)]) *
                        features[static_cast<size_t>(k)];
                }
                logit += static_cast<double>(clf3_w[static_cast<size_t>(o)]) * std::max(0.0, sum);
            }
            logits->FloatData()[r] = static_cast<float>(logit);
        }
    }
};

GigaEdgeTextModels::GigaEdgeTextModels(std::shared_ptr<const GigaEdgeTtsAssets> assets, core::BackendConfig backend)
    : state_(std::make_unique<State>()) {
    auto & s = *state_;
    s.assets = std::move(assets);
    const auto & source = *s.assets->weights;
    if (source.has_tensor("ts.classifier.weight")) {
        s.models["stress.onnx"] = {Kind::Stress, "ts", 4, 128, 8};
    }
    if (source.has_tensor("th2.classifier.weight")) {
        s.models["homographs2.onnx"] = {Kind::Pairs, "th2", 3, 264, 12};
    }
    if (source.has_tensor("th.embedding_codes")) {
        s.models["homographs.onnx"] = {Kind::Marked, "th", 3, 312, 12};
    }
    if (s.models.empty()) {
        return;
    }
    backend.threads = std::max(1, backend.threads);
    s.backend = core::init_backend(backend);
    s.backend_type = core::backend_type(s.backend);
    core::set_backend_threads(s.backend, backend.threads);
    s.store = std::make_shared<core::BackendWeightStore>(s.backend, s.backend_type, "gigaedge_tts.text_weights",
                                                         kWeightArenaBytes);
    for (const auto & tensor : source.tensors()) {
        const bool text = tensor.name.rfind("ts.", 0) == 0 || tensor.name.rfind("th.", 0) == 0 ||
            tensor.name.rfind("th2.", 0) == 0;
        if (!text || tensor.name == "th.embedding_codes" || tensor.name == "th.embedding_palette" ||
            tensor.name.rfind("th.homo_clf.", 0) == 0 || tensor.name == "ts.roformer.encoder.embed_positions.weight") {
            continue;
        }
        s.weights.emplace(tensor.name, s.store->load_tensor(source, tensor.name, assets::TensorStorageType::Native,
                                                            tensor.shape)
                                           .tensor);
    }
    s.store->upload();
    if (s.models.count("stress.onnx")) {
        s.rope_positions = source.require_f32("ts.roformer.encoder.embed_positions.weight");
    }
    if (s.models.count("homographs.onnx")) {
        const auto raw = source.optional_tensor_data("th.embedding_codes");
        if (!raw) {
            throw std::runtime_error("GigaEdge TTS: th.embedding_codes is missing");
        }
        s.codes.resize(raw->bytes.size());
        std::memcpy(s.codes.data(), raw->bytes.data(), raw->bytes.size());
        s.palette = source.require_f32("th.embedding_palette");
        s.clf0_w = source.require_f32("th.homo_clf.0.weight");
        s.clf0_b = source.require_f32("th.homo_clf.0.bias");
        s.clf3_w = source.require_f32("th.homo_clf.3.weight");
        s.clf3_b = source.require_f32("th.homo_clf.3.bias");
    }
}

GigaEdgeTextModels::~GigaEdgeTextModels() = default;

std::vector<std::string> GigaEdgeTextModels::files() const {
    std::vector<std::string> out;
    for (const auto & item : state_->models) {
        out.push_back(item.first);
    }
    return out;
}

sdk::InterpreterPtr GigaEdgeTextModels::make(const std::string & file) const {
    const auto found = state_->models.find(file);
    if (found == state_->models.end()) {
        return nullptr;
    }
    const auto spec = found->second;
    using DT = sdk::Tensor::DataType;
    auto i64 = [](const char * name, std::vector<int> shape) {
        return std::make_shared<sdk::Tensor>(name, DT::INT64, std::move(shape));
    };
    auto f32 = [](const char * name, std::vector<int> shape) {
        return std::make_shared<sdk::Tensor>(name, DT::FLOAT32, std::move(shape));
    };
    State * state = state_.get();
    switch (spec.kind) {
    case Kind::Stress:
        return std::make_shared<sdk::Interpreter>(
            std::vector<sdk::TensorPtr>{i64("input_ids", {1, 1}), i64("attention_mask", {1, 1}),
                                        i64("token_type_ids", {1, 1})},
            std::vector<sdk::TensorPtr>{f32("logits", {1, 1, 3})},
            [state, spec](sdk::Interpreter & model) { state->run_stress(spec, model); });
    case Kind::Pairs:
        return std::make_shared<sdk::Interpreter>(
            std::vector<sdk::TensorPtr>{i64("input_ids", {1, 1}), i64("attention_mask", {1, 1})},
            std::vector<sdk::TensorPtr>{f32("logits", {1, 2})},
            [state, spec](sdk::Interpreter & model) { state->run_pairs(spec, model); });
    case Kind::Marked:
        return std::make_shared<sdk::Interpreter>(
            std::vector<sdk::TensorPtr>{i64("input_ids", {1, 1}), i64("homo_start_ids", {1}),
                                        i64("homo_end_ids", {1})},
            std::vector<sdk::TensorPtr>{f32("logits", {1, 1})},
            [state, spec](sdk::Interpreter & model) { state->run_marked(spec, model); });
    }
    return nullptr;
}

}  // namespace engine::models::gigaedge_tts
