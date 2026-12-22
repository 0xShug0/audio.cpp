#include "engine/models/qwen3_forced_aligner/nagisa_segmenter.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/io/json.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/recurrent_modules.h"
#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace engine::models::qwen3_forced_aligner {

struct NagisaSegmenter::Impl {
    core::ExecutionContext execution{{core::BackendType::Cpu, 0, 1}};
    core::BackendWeightStore store{execution.backend(), core::BackendType::Cpu, "qwen3_forced_aligner.nagisa.weights", 1024 * 1024};
    std::array<std::unordered_map<std::string, int64_t>, 3> vocab;
    std::array<assets::TensorDataF32, 4> embeddings;
    std::vector<float> transitions;
    modules::BidirectionalLSTMWeights lstm;
    modules::LinearWeights projection;
    core::TensorValue zero;
    int64_t window = 0, hidden = 0, input_width = 0, graph_length = 0;
    std::unique_ptr<core::PreparedGraph> graph;
    ggml_tensor * input = nullptr;
    ggml_tensor * output = nullptr;

    explicit Impl(const assets::ResourceBundle & resources) {
        if (!resources.has_file("nagisa_config") || !resources.has_tensor_source("nagisa_weights")) {
            throw std::runtime_error("Japanese alignment tokenizer assets are missing (nagisa.json and Nagisa weights). Download the updated Qwen3-ForcedAligner-0.6B GGUF from audio-cpp/audio.cpp-gguf, or repack your GGUF with the tokenizer assets as described in docs/models/qwen3_forced_aligner.md");
        }
        const auto config = resources.parse_json("nagisa_config");
        window = config.require("window_size").as_i64();
        hidden = config.require("hidden_size").as_i64();
        if (window <= 0 || window % 2 == 0 || hidden <= 0) {
            throw std::runtime_error("Invalid Nagisa segmenter dimensions");
        }
        const auto source = resources.open_tensor_source("nagisa_weights");
        const std::array<std::string, 4> names{"unigram", "bigram", "word", "chartype"};
        for (size_t i = 0; i < names.size(); ++i) {
            embeddings[i] = source->require_f32_tensor(names[i]);
            if (embeddings[i].shape.rank != 2) throw std::runtime_error("Nagisa embedding must be a matrix");
            if (i < vocab.size()) {
                for (const auto & item : config.require(names[i]).as_object()) {
                    const auto id = item.second.as_i64();
                    if (id < 0 || id >= embeddings[i].shape.dims[0]) throw std::runtime_error("Nagisa vocabulary ID outside embedding table");
                    vocab[i].emplace(item.first, id);
                }
            }
        }
        if (embeddings[3].shape.dims[0] != 7) throw std::runtime_error("Nagisa requires seven character types");
        input_width = window * (embeddings[0].shape.dims[1] + embeddings[1].shape.dims[1] + embeddings[3].shape.dims[1]) + 2 * embeddings[2].shape.dims[1];
        for (int direction = 0; direction < 2; ++direction) {
            const std::string prefix = direction == 0 ? "forward." : "reverse.";
            auto & weights = direction == 0 ? lstm.forward : lstm.reverse;
            weights.weight_ih = store.load_f32_tensor(*source, prefix + "weight_ih", {4 * hidden, input_width});
            weights.weight_hh = store.load_f32_tensor(*source, prefix + "weight_hh", {4 * hidden, hidden});
            weights.bias_ih = store.load_f32_tensor(*source, prefix + "bias_ih", {4 * hidden});
            weights.bias_hh = store.load_f32_tensor(*source, prefix + "bias_hh", {4 * hidden});
        }
        projection = {store.load_f32_tensor(*source, "projection.weight", {6, 2 * hidden}),
                      store.load_f32_tensor(*source, "projection.bias", {6})};
        transitions = source->require_f32("transitions", {6, 6});
        zero = store.make_f32(core::TensorShape::from_dims({1, hidden}), std::vector<float>(hidden, 0.0F));
        store.upload();
    }

    struct Sentence {
        std::vector<std::string_view> surface;
        std::vector<std::string> lower;
        std::vector<int64_t> types;
    };

    // Surface views borrow the normalized string for the duration of segment().
    static Sentence prepare_sentence(const std::string & normalized) {
        Sentence sentence;
        const auto chars = text::codepoint_spans(normalized);
        sentence.surface.reserve(chars.size());
        sentence.lower.reserve(chars.size());
        sentence.types.reserve(chars.size());
        for (const auto & character : chars) {
            auto cp = character.codepoint;
            auto symbol = character.text;
            if (cp == 0x0130) {
                symbol = "I";
                cp = U'I';
            } else if (cp == U' ') {
                symbol = "\u3000";
                cp = 0x3000;
            }
            sentence.surface.push_back(symbol);
            const auto folded = static_cast<char32_t>(utf8proc_tolower(cp));
            if (folded == cp) sentence.lower.emplace_back(symbol);
            else sentence.lower.push_back(text::utf32_to_utf8({&folded, 1}));
            // The checkpoint uses narrower Katakana and Kanji intervals than Unicode blocks.
            sentence.types.push_back(text::hiragana_block.contains(folded) ? 0 :
                folded >= 0x30a1 && folded <= 0x30fa ? 1 :
                folded >= 0x4e00 && folded <= 0x9fa5 ? 2 :
                text::ascii_lower.contains(folded) ? 3 : text::is_ascii_digit(folded) ? 4 : 5);
        }
        return sentence;
    }

    std::vector<float> build_features(const Sentence & sentence) const {
        const auto & lower = sentence.lower;
        const auto length = static_cast<int64_t>(lower.size());
        // Overlapping windows reuse the same unigram and bigram IDs.
        std::vector<std::array<int64_t, 3>> ids(length);
        const auto lookup = [&](size_t table, const std::string & key) {
            const auto it = vocab[table].find(key);
            return it == vocab[table].end() ? vocab[table].at("oov") : it->second;
        };
        for (int64_t i = 0; i < length; ++i) {
            ids[i] = {lookup(0, lower[i]), lookup(1, lower[i] + (i + 1 == length ? "<E>" : lower[i + 1])),
                      sentence.types[i]};
        }
        std::vector<float> features(static_cast<size_t>(length * input_width), 0.0F);
        for (int64_t i = 0; i < length; ++i) {
            auto dst = features.begin() + i * input_width;
            constexpr std::array<size_t, 3> tables{0, 1, 3};
            for (size_t column = 0; column < tables.size(); ++column) {
                const auto table = tables[column];
                const auto width = embeddings[table].shape.dims[1];
                const auto pad = table == 3 ? 6 : 1;
                for (int64_t j = i - window / 2; j <= i + window / 2; ++j) {
                    const auto id = j >= 0 && j < length ? ids[j][column] : pad;
                    std::copy_n(embeddings[table].values.begin() + id * width, width, dst);
                    dst += width;
                }
            }
            const auto width = embeddings[2].shape.dims[1];
            for (const bool ending : {false, true}) {
                std::string word;
                bool found_word = false;
                for (int64_t n = 0; n < 8; ++n) {
                    const auto j = ending ? i - n : i + n;
                    if (j < 0 || j >= length) break;
                    if (ending) word.insert(0, lower[j]);
                    else word += lower[j];
                    const auto found = vocab[2].find(word);
                    if (found == vocab[2].end()) continue;
                    found_word = true;
                    for (int64_t k = 0; k < width; ++k) dst[k] += embeddings[2].values[found->second * width + k];
                }
                if (!found_word) std::copy_n(embeddings[2].values.begin() + vocab[2].at("oov") * width, width, dst);
                dst += width;
            }
        }
        return features;
    }

    std::vector<float> infer(const std::vector<float> & features, int64_t length) {
        if (graph_length != length) {
            graph.reset();
            graph_length = 0;
            const size_t nodes = static_cast<size_t>(length) * 128 + 1024;
            const size_t bytes = ggml_graph_overhead_custom(nodes, false) + 3 * nodes * ggml_tensor_overhead();
            graph = std::make_unique<core::PreparedGraph>(execution, core::PreparedGraphConfig{"qwen3_forced_aligner.nagisa", bytes, nodes});
            auto & ctx = graph->build_context();
            input = ggml_new_tensor_2d(ctx.ggml, GGML_TYPE_F32, input_width, length);
            ggml_set_input(input);
            const auto x = core::wrap_tensor(input, core::TensorShape::from_dims({length, input_width}), GGML_TYPE_F32);
            modules::LSTMSequenceConfig recurrent{input_width, hidden};
            recurrent.assembly = modules::LSTMSequenceAssembly::DirectWrite;
            const auto h = modules::BidirectionalLSTMModule(recurrent).build(ctx, x, zero, zero, zero, zero, lstm);
            output = modules::LinearModule({2 * hidden, 6, true}).build(ctx, h.sequence, projection).tensor;
            ggml_set_output(output);
            ggml_build_forward_expand(graph->graph(), output);
            debug::timing_log_context_reservation("qwen3_forced_aligner.nagisa.graph", ctx.ggml);
            graph->allocate();
            graph_length = length;
        }
        ggml_backend_tensor_set(input, features.data(), 0, features.size() * sizeof(float));
        graph->compute();
        std::vector<float> logits(static_cast<size_t>(length * 6));
        ggml_backend_tensor_get(output, logits.data(), 0, logits.size() * sizeof(float));
        return logits;
    }

    std::vector<std::string> decode_words(const std::vector<std::string_view> & surface,
                                          const std::vector<float> & logits) const {
        const auto length = static_cast<int64_t>(surface.size());
        // Upstream np_viterbi uses float64 scores, next/previous transition
        // indexing, start=4, end=5, and the first index on ties.
        std::array<double, 6> scores;
        scores.fill(-1e10);
        scores[4] = 0.0;
        std::vector<std::array<int, 6>> backpointers(length);
        for (int64_t i = 0; i < length; ++i) {
            std::array<double, 6> next;
            for (int tag = 0; tag < 6; ++tag) {
                int best = 0;
                for (int prev = 1; prev < 6; ++prev) {
                    if (scores[prev] + transitions[tag * 6 + prev] > scores[best] + transitions[tag * 6 + best]) best = prev;
                }
                backpointers[i][tag] = best;
                next[tag] = scores[best] + transitions[tag * 6 + best] + logits[i * 6 + tag];
            }
            scores = next;
        }
        int best = 0;
        for (int tag = 1; tag < 6; ++tag) if (scores[tag] + transitions[5 * 6 + tag] > scores[best] + transitions[5 * 6 + best]) best = tag;
        std::vector<int> tags(length);
        for (int64_t i = length; i-- > 0;) { tags[i] = best; best = backpointers[i][best]; }
        std::vector<std::string> words;
        std::string pending;
        for (int64_t i = 0; i < length; ++i) {
            if (tags[i] == 3 && !pending.empty()) { words.push_back(std::move(pending)); pending.clear(); }
            pending += surface[i];
            if (tags[i] == 2 || tags[i] == 3) { words.push_back(std::move(pending)); pending.clear(); }
        }
        if (!pending.empty()) words.push_back(std::move(pending));
        return words;
    }

    std::vector<std::string> segment(const std::string & text) {
        const auto start = std::chrono::steady_clock::now();
        namespace prep = engine::text::normalization;
        const auto stripped = std::string_view(text).substr(0, prep::trimmed_end(text));
        const auto normalized = prep::normalize_unicode(stripped, prep::UnicodeForm::NFKC);
        const auto sentence = prepare_sentence(normalized);
        if (sentence.surface.empty()) return {};
        const auto logits = infer(build_features(sentence), static_cast<int64_t>(sentence.surface.size()));
        auto words = decode_words(sentence.surface, logits);
        debug::timing_log_scalar("qwen3_forced_aligner.nagisa.wall_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        return words;
    }
};

NagisaSegmenter::NagisaSegmenter(const assets::ResourceBundle & resources) : impl_(std::make_unique<Impl>(resources)) {}
NagisaSegmenter::~NagisaSegmenter() = default;
std::vector<std::string> NagisaSegmenter::segment(const std::string & text) { return impl_->segment(text); }

}  // namespace engine::models::qwen3_forced_aligner
