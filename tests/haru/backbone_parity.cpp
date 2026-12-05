#include "engine/community_models/haru/assets.h"
#include "engine/community_models/haru/backbone.h"
#include "engine/framework/io/json.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {

namespace haru = engine::community_models::haru;
namespace json = engine::io::json;
using Session = engine::modules::Qwen35DecoderRuntime::DecodeSession;

std::vector<float> row(const json::Value & value) {
    const auto & entries = value.as_array();
    std::vector<float> result;
    result.reserve(entries.size());
    for (const auto & entry : entries) result.push_back(entry.as_f32());
    return result;
}

struct Error {
    double max_abs = 0.0;
    double squared_error = 0.0;
    double reference_energy = 0.0;

    template <typename Row>
    void compare(const Row & actual, const std::vector<float> & expected) {
        if (actual.size() != expected.size()) throw std::runtime_error("Haru oracle row width differs");
        for (size_t i = 0; i < expected.size(); ++i) {
            const double delta = static_cast<double>(actual[i]) - expected[i];
            if (!std::isfinite(delta)) throw std::runtime_error("nonfinite Haru output");
            max_abs = std::max(max_abs, std::abs(delta));
            squared_error += delta * delta;
            reference_energy += static_cast<double>(expected[i]) * expected[i];
        }
    }

    double relative_l2() const {
        return std::sqrt(squared_error / std::max(reference_energy, 1.0e-20));
    }
};

struct Case {
    const json::Value & fixture;
    size_t prefill;
    size_t count;
    std::vector<float> inputs;
    std::vector<float> last_hidden;
    Error prompt_error;
    Error step_error;
    Error silence_error;
    size_t prompt_silence_order_differences = 0;
    size_t emitted_silence_order_differences = 0;
    std::unique_ptr<Session> session;

    Case(const json::Value & value, haru::Backbone & backbone, size_t width,
        haru::AudioProjection & model, haru::AudioProjection & user)
        : fixture(value), prefill(static_cast<size_t>(json::require_i64(value, "prefill_steps"))),
          count(value.require("tokens").as_array().size()) {
        if (prefill < 2 || prefill >= count || count > 512) throw std::runtime_error("invalid Haru oracle length");
        const auto ids = json::require_i64_array(fixture, "tokens");
        std::vector<int32_t> tokens;
        tokens.reserve(ids.size());
        for (const auto id : ids) {
            if (id < 0 || id > std::numeric_limits<int32_t>::max()) {
                throw std::runtime_error("invalid Haru oracle token ID");
            }
            tokens.push_back(static_cast<int32_t>(id));
        }
        inputs = backbone.token_embeddings(tokens);
        if (inputs.size() != count * width) throw std::runtime_error("invalid Haru token embeddings");
        Error first;
        first.compare(std::vector<float>(inputs.begin(), inputs.begin() + width), row(fixture.require("first_embedding")));
        if (first.max_abs > 1.0e-4) throw std::runtime_error("Haru first token embedding differs");
        const auto & model_rows = fixture.require("model_latents").as_array();
        const auto & user_rows = fixture.require("user_latents").as_array();
        if (model_rows.size() != count - prefill + 2 || model_rows.size() != user_rows.size()) {
            throw std::runtime_error("Haru oracle lacks audio latents");
        }
        for (size_t i = 0; i < model_rows.size(); ++i) {
            const auto model_frame = model.project(row(model_rows[i]));
            const auto user_frame = user.project(row(user_rows[i]));
            auto embedding = inputs.begin() + (prefill - 2 + i) * width;
            for (size_t j = 0; j < width; ++j) {
                embedding[j] += model_frame[j];
                embedding[j] += user_frame[j];
            }
        }
        session = backbone.create_session(static_cast<int64_t>(count));
    }

    void compare_frame(haru::Backbone & backbone, Error & error, size_t frame, const std::vector<float> & hidden) {
        error.compare(hidden, row(fixture.require("hidden").as_array().at(frame)));
        const auto actual = backbone.silence_logits(hidden);
        const auto expected = row(fixture.require("silence_logits").as_array().at(frame));
        silence_error.compare(actual, expected);
        if ((actual[0] > actual[1]) != (expected[0] > expected[1])) {
            // The prompt only emits from its last hidden frame.
            if (frame + 1 < prefill) {
                ++prompt_silence_order_differences;
            } else {
                ++emitted_silence_order_differences;
            }
            std::cout << "prefill " << prefill << " frame " << frame
                      << " PAD_minus_EOP " << actual[0] - actual[1]
                      << " oracle " << expected[0] - expected[1] << '\n';
        }
    }
};

}  // namespace

int main(int argc, char ** argv) {
    try {
        using engine::assets::TensorStorageType;
        auto backbone_storage = TensorStorageType::Native;
        auto projection_storage = TensorStorageType::Native;
        auto backend = engine::core::BackendType::Cpu;
        bool precision_set = false;
        if (argc < 3 || argc > 5) {
            std::cerr << "Usage: haru_backbone_parity PACKAGE ORACLE "
                         "[--f32|--f32-projectors|--f32-backbone|--f16-backbone] [--cuda]\n";
            return 2;
        }
        for (int i = 3; i < argc; ++i) {
            const std::string_view mode(argv[i]);
            if (mode == "--cuda" && backend == engine::core::BackendType::Cpu) {
                backend = engine::core::BackendType::Cuda;
                continue;
            }
            if (precision_set) throw std::invalid_argument("repeated Haru probe precision option");
            precision_set = true;
            if (mode == "--f32") {
                backbone_storage = projection_storage = TensorStorageType::F32;
            } else if (mode == "--f32-projectors") {
                projection_storage = TensorStorageType::F32;
            } else if (mode == "--f32-backbone") {
                backbone_storage = TensorStorageType::F32;
            } else if (mode == "--f16-backbone") {
                backbone_storage = TensorStorageType::F16;
                projection_storage = TensorStorageType::F32;
            } else {
                throw std::invalid_argument("unsupported Haru probe precision option");
            }
        }
        const auto package = haru::load_package(std::filesystem::u8path(argv[1]));
        if (!package.backbone) throw std::runtime_error("Haru 4B package expected");
        const auto width = static_cast<size_t>(package.backbone->decoder.hidden_size);
        const auto oracle = json::parse_file(std::filesystem::u8path(argv[2]));
        if (oracle.as_array().size() != 2) throw std::runtime_error("two Haru oracle sessions expected");
        engine::core::ExecutionContext execution({backend, 0, 8});
        haru::Backbone backbone(package, execution, backbone_storage);
        haru::AudioProjection model(*package.weights, haru::AudioStream::Model, package.projections, execution, projection_storage);
        haru::AudioProjection user(*package.weights, haru::AudioStream::User, package.projections, execution, projection_storage);
        Case first(oracle.as_array()[0], backbone, width, model, user);
        Case second(oracle.as_array()[1], backbone, width, model, user);
        std::array<Case *, 2> cases{&first, &second};

        std::vector<float> initial_first_prompt;
        for (auto * test : cases) {
            const auto split = test->inputs.begin() + test->prefill * width;
            const auto prompt = test->session->prefill_embeddings(
                std::vector<float>(test->inputs.begin(), split), static_cast<int64_t>(test->prefill));
            if (test == &first) initial_first_prompt = prompt.hidden;
            for (size_t i = 0; i < test->prefill; ++i) {
                const auto start = prompt.hidden.begin() + i * width;
                test->compare_frame(backbone, test->prompt_error, i, std::vector<float>(start, start + width));
            }
        }
        first.session->reset();
        if (first.session->valid_steps() != 0 || second.session->valid_steps() != static_cast<int64_t>(second.prefill)) {
            throw std::runtime_error("Haru decoder reset changed another session");
        }
        const std::vector<float> replay_input(first.inputs.begin(), first.inputs.begin() + first.prefill * width);
        const auto replay = first.session->prefill_embeddings(replay_input, static_cast<int64_t>(first.prefill));
        Error reset_error;
        reset_error.compare(replay.hidden, initial_first_prompt);
        for (size_t step = 0; step < std::max(first.count - first.prefill, second.count - second.prefill); ++step) {
            for (auto * test : cases) {
                const size_t frame = test->prefill + step;
                if (frame >= test->count) continue;
                if (test->session->valid_steps() != static_cast<int64_t>(frame)) {
                    throw std::runtime_error("Haru interleaved decoder state changed");
                }
                const auto start = test->inputs.begin() + frame * width;
                test->last_hidden = test->session->run_embedding_step(std::vector<float>(start, start + width));
                test->compare_frame(backbone, test->step_error, frame, test->last_hidden);
            }
        }

        double hidden_limit = 0.08;
        double logit_limit = 2.0;
        if (backbone_storage == TensorStorageType::F32 && projection_storage == TensorStorageType::F32) {
            hidden_limit = 5.0e-5;
            logit_limit = 0.005;
        } else if (backbone_storage != TensorStorageType::Native) {
            hidden_limit = 0.01;
            logit_limit = 0.2;
        }
        bool passed = reset_error.max_abs == 0;
        for (const auto * test : cases) {
            auto full_logits = backbone.logits(test->last_hidden);
            const auto top = json::require_i64_array(test->fixture, "top_tokens");
            std::vector<float> scores;
            for (const auto id : top) scores.push_back(full_logits.at(static_cast<size_t>(id)));
            Error text_error;
            text_error.compare(scores, row(test->fixture.require("top_logits")));
            const auto greedy = static_cast<int64_t>(std::distance(full_logits.begin(),
                std::max_element(full_logits.begin(), full_logits.end())));
            const auto silence = package.backbone->silence_token_ids;
            const auto oracle_text = std::find_if(top.begin(), top.end(), [&](int64_t id) {
                return id != silence[0] && id != silence[1];
            });
            if (oracle_text == top.end()) throw std::runtime_error("Haru oracle lacks a non-silence token");
            for (const auto id : silence) full_logits.at(static_cast<size_t>(id)) = -std::numeric_limits<float>::infinity();
            const auto text = static_cast<int64_t>(std::distance(full_logits.begin(),
                std::max_element(full_logits.begin(), full_logits.end())));
            std::cout << "prefill " << test->prefill << " hidden_rel_l2 " << test->prompt_error.relative_l2()
                      << " step_rel_l2 " << test->step_error.relative_l2()
                      << " silence_max_abs " << test->silence_error.max_abs
                      << " prompt_silence_order_differences " << test->prompt_silence_order_differences
                      << " emitted_silence_order_differences " << test->emitted_silence_order_differences
                      << " text_max_abs " << text_error.max_abs << " greedy " << greedy
                      << " oracle_greedy " << top.at(0) << " text_greedy " << text
                      << " oracle_text_greedy " << *oracle_text << '\n';
            passed = passed && test->prompt_error.relative_l2() <= hidden_limit &&
                test->step_error.relative_l2() <= hidden_limit && test->silence_error.max_abs <= logit_limit &&
                test->emitted_silence_order_differences == 0 && text_error.max_abs <= logit_limit &&
                greedy == top.at(0) && text == *oracle_text;
        }
        std::cout << "reset_rel_l2 " << reset_error.relative_l2() << '\n';
        return passed ? 0 : 1;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
