#include "decoder.h"

#include "text.h"

#include "engine/framework/decoders/tdt_decoder_runner.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/recurrent_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>

namespace engine::community_models::tinyasr {
namespace {

constexpr int64_t kContextGroups = 128;
constexpr int64_t kEndFrames = 50;  // two seconds
constexpr int64_t kEndHidden = 192;
constexpr int64_t kEndPredicted = 96;
constexpr int64_t kMaxSymbolsPerFrame = 10;
constexpr auto kNative = assets::TensorStorageType::Native;

core::TensorShape shape(std::initializer_list<int64_t> dims) {
    return core::TensorShape::from_dims(dims);
}

void write(const core::TensorValue & tensor, const float * values, size_t count) {
    ggml_backend_tensor_set(tensor.tensor, values, 0, count * sizeof(float));
}

void write(const core::TensorValue & tensor, const std::vector<float> & values) {
    write(tensor, values.data(), values.size());
}

void read(const core::TensorValue & tensor, std::vector<float> & values) {
    values.resize(static_cast<size_t>(ggml_nelements(tensor.tensor)));
    ggml_backend_tensor_get(tensor.tensor, values.data(), 0, values.size() * sizeof(float));
}

// A pack may leave the vocabulary block of a language empty: that language then uses the pieces of the first one.
bool has_tokens(const Assets & assets, size_t language) {
    const auto count = static_cast<std::ptrdiff_t>(assets.config.tokens_per_language);
    const auto begin = assets.tokens.begin() + static_cast<std::ptrdiff_t>(assets.config.shared_tokens) +
                       static_cast<std::ptrdiff_t>(language) * count;
    return std::any_of(begin, begin + count, [](const std::string & token) { return token != "<unused>"; });
}

uint64_t extend_hash(uint64_t hash, int32_t token) {
    hash = (hash ^ static_cast<uint64_t>(token)) * 0x9E3779B97F4A7C15ULL;
    return hash ^ (hash >> 32);
}

template <typename Range, typename Score>
double log_sum_exp(const Range & range, const Score & score) {
    double maximum = -std::numeric_limits<double>::infinity();
    for (const auto & item : range) {
        maximum = std::max(maximum, static_cast<double>(score(item)));
    }
    double sum = 0.0;
    for (const auto & item : range) {
        sum += std::exp(score(item) - maximum);
    }
    return maximum + std::log(sum);
}

}  // namespace

Decoder::Decoder(const Assets & assets, const core::ExecutionContext & cpu)
    : config_(assets.config),
      embedding_(assets.weights->require_f32(
          "decoder.embedding.weight", std::vector<int64_t>{config_.vocab_size, config_.decoder_dim})),
      context_kernel_(assets.weights->require_f32(
          "decoder.conv.weight",
          std::vector<int64_t>{config_.decoder_dim, config_.decoder_dim / kContextGroups, 2})),
      recurrent_(assets.weights->has_tensor("decoder.lstm.weight_ih_l0")),
      weights_(cpu.backend(), cpu.backend_type(), "tinyasr.decoder.weights", 256 * 1024),
      graph_(cpu, {"tinyasr.decoder", 1024 * 1024, 128}) {
    for (const auto & token : assets.tokens) {
        // The published recognizer never prints straight double quotes.
        banned_.push_back(token_text(token) == "\"");
    }
    // Without a duration layer the model is a plain transducer: a token stays at its frame, a blank leaves it.
    durations_ = {0};
    if (assets.weights->has_tensor("joiner.duration_linear.weight")) {
        durations_ = {0, 1, 2, 3, 4};
    }
    duration_scores_.assign(durations_.size(), 0.0F);
    if (assets.weights->has_tensor("lang_dec.weight")) {
        const auto table_shape = assets.weights->require_metadata("lang_dec.weight").shape;
        if (table_shape.size() != 2 || table_shape[0] < static_cast<int64_t>(config_.languages.size()) ||
            table_shape[1] != config_.decoder_dim) {
            throw std::runtime_error("TinyASR decoder language embedding has an unexpected shape");
        }
        language_embedding_ = assets.weights->require_f32("lang_dec.weight", table_shape);
    }
    build_predictor(assets);
    build_joiners(assets);
    has_end_ = assets.weights->has_tensor("eou_head.pos");
    if (has_end_) {
        build_end_of_utterance(assets);
    }
    weights_.upload();
    graph_.allocate();
}

core::TensorValue Decoder::input(std::initializer_list<int64_t> dims) {
    auto tensor = core::make_tensor(graph_.build_context(), GGML_TYPE_F32, shape(dims));
    ggml_set_input(tensor.tensor);
    return tensor;
}

void Decoder::output(core::PreparedGraph::GraphId graph, const core::TensorValue & tensor) {
    ggml_set_output(tensor.tensor);
    ggml_build_forward_expand(graph_.graph(graph), tensor.tensor);
}

void Decoder::build_predictor(const Assets & assets) {
    auto & ctx = graph_.build_context();
    const auto & source = *assets.weights;
    const int64_t dim = config_.decoder_dim;
    context_in_ = input({1, dim});
    predicted_out_ = context_in_;
    if (recurrent_) {
        build_recurrent_branch(source);
    }
    projected_out_ = modules::LinearModule({dim, config_.joiner_dim, true}).build(
        ctx, predicted_out_,
        modules::binding::linear_from_source(
            weights_, source, "joiner.decoder_proj", kNative, config_.joiner_dim, dim, true));
    for (const auto & tensor : {predicted_out_, projected_out_}) {
        output(0, tensor);
    }
}

void Decoder::build_recurrent_branch(const assets::TensorSource & source) {
    auto & ctx = graph_.build_context();
    const int64_t dim = config_.decoder_dim;
    embedded_in_ = input({1, dim});
    hidden_in_ = input({1, dim});
    cell_in_ = input({1, dim});
    const modules::LSTMCellWeights lstm{
        weights_.load_tensor(source, "decoder.lstm.weight_ih_l0", kNative, {4 * dim, dim}),
        weights_.load_tensor(source, "decoder.lstm.weight_hh_l0", kNative, {4 * dim, dim}),
        weights_.load_f32_tensor(source, "decoder.lstm.bias_ih_l0", {4 * dim}),
        weights_.load_f32_tensor(source, "decoder.lstm.bias_hh_l0", {4 * dim})};
    const auto next = modules::LSTMCellModule({dim, dim}).build(ctx, embedded_in_, hidden_in_, cell_in_, lstm);
    hidden_out_ = next.hidden;
    cell_out_ = next.cell;
    const auto branch = modules::LinearModule({dim, dim, false}).build(
        ctx, next.hidden, {weights_.load_tensor(source, "decoder.lstm_proj.weight", kNative, {dim, dim}), std::nullopt});
    const float gate = source.require_f32("decoder.lstm_gate_m.g", std::nullopt).at(0);
    predicted_out_ = modules::AddModule().build(
        ctx, context_in_, core::wrap_tensor(ggml_scale(ctx.ggml, branch.tensor, gate), branch.shape, GGML_TYPE_F32));
    for (const auto & tensor : {hidden_out_, cell_out_}) {
        output(0, tensor);
    }
}

void Decoder::build_joiners(const Assets & assets) {
    auto & ctx = graph_.build_context();
    const int64_t dim = config_.joiner_dim;
    const auto weights = [&](const std::string & name, int64_t out) {
        return modules::binding::linear_from_source(weights_, *assets.weights, name, kNative, out, dim, true);
    };
    const auto tokens = weights("joiner.output_linear", config_.vocab_size);
    std::optional<modules::LinearWeights> durations;
    if (durations_.size() > 1) {
        durations = weights("joiner.duration_linear", static_cast<int64_t>(durations_.size()));
    }
    for (size_t language = 0; language < config_.languages.size(); ++language) {
        // A language without pieces of its own uses those of the first one. English words may appear in the speech of
        // the other languages of a pack, so the English tokens stay allowed.
        const size_t own = has_tokens(assets, language) ? language : 0;
        std::vector<std::pair<int64_t, int64_t>> ranges{{0, config_.shared_tokens}};
        for (size_t index = 0; index < config_.languages.size(); ++index) {
            if (index != own && config_.languages[index] != "en") {
                continue;
            }
            const int64_t begin = config_.shared_tokens + static_cast<int64_t>(index) * config_.tokens_per_language;
            if (ranges.back().second != begin) {
                ranges.emplace_back(begin, begin);
            }
            ranges.back().second = begin + config_.tokens_per_language;
        }
        Joiner joiner;
        joiner.graph = graph_.add_graph("joiner_" + config_.languages[language]);
        joiner.encoder = input({1, dim});
        joiner.predictor = input({1, dim});
        const auto joined =
            modules::TanhModule().build(ctx, modules::AddModule().build(ctx, joiner.encoder, joiner.predictor));
        for (const auto & [begin, end] : ranges) {
            const int64_t count = end - begin;
            auto * weight = tokens.weight.tensor;
            auto * bias = tokens.bias->tensor;
            weight = ggml_view_2d(ctx.ggml, weight, dim, count, weight->nb[1], static_cast<size_t>(begin) * weight->nb[1]);
            bias = ggml_view_1d(ctx.ggml, bias, count, static_cast<size_t>(begin) * bias->nb[0]);
            const auto scores = modules::LinearModule({dim, count, true}).build(
                ctx, joined, {core::wrap_tensor(weight, shape({count, dim}), weight->type),
                              core::wrap_tensor(bias, shape({count}), bias->type)});
            output(joiner.graph, scores);
            joiner.tokens.emplace_back(begin, scores);
        }
        if (durations) {
            joiner.durations = modules::LinearModule({dim, static_cast<int64_t>(durations_.size()), true})
                                   .build(ctx, joined, *durations);
            output(joiner.graph, *joiner.durations);
        }
        joiners_.push_back(std::move(joiner));
    }
}

void Decoder::build_end_of_utterance(const Assets & assets) {
    end_ = graph_.add_graph("end_of_utterance");
    auto & ctx = graph_.build_context();
    const auto linear = [&](const core::TensorValue & x, const std::string & name, int64_t out) {
        const int64_t in = x.shape.last_dim();
        return modules::LinearModule({in, out, true}).build(
            ctx, x,
            modules::binding::linear_from_source(weights_, *assets.weights, "eou_head." + name, kNative, out, in,
                                                 true));
    };
    // Segments shorter than two seconds are padded in front; the mask keeps the padding out of the attention.
    end_frames_in_ = input({kEndFrames, config_.encoder_dim()});
    end_mask_in_ = input({1, kEndFrames});
    end_predicted_in_ = input({1, config_.decoder_dim});
    const auto position = weights_.load_f32_tensor(*assets.weights, "eou_head.pos", {kEndFrames, kEndHidden});
    const auto hidden = modules::ReluModule().build(ctx, linear(end_frames_in_, "e.0", kEndHidden));
    const auto frames = modules::AddModule().build(ctx, hidden, position);
    auto attention = core::reshape_tensor(ctx, linear(frames, "att", 1), shape({1, kEndFrames}));
    attention = modules::SoftmaxModule().build(ctx, modules::AddModule().build(ctx, attention, end_mask_in_));
    const auto pooled = modules::MatMulModule().build(ctx, attention, frames);
    const auto last = modules::SliceModule({0, kEndFrames - 1, 1}).build(ctx, frames);
    const auto predicted = modules::ReluModule().build(ctx, linear(end_predicted_in_, "d.0", kEndPredicted));
    auto x = modules::ConcatModule({1}).build(ctx, pooled, last);
    x = modules::ConcatModule({1}).build(ctx, x, predicted);
    end_out_ = linear(modules::ReluModule().build(ctx, linear(x, "out.0", kEndHidden)), "out.2", 1);
    output(end_, end_out_);
}

void Decoder::reset_state() {
    if (carried_) {
        state_ = *carried_;
        return;
    }
    const std::vector<float> zeros(static_cast<size_t>(config_.decoder_dim), 0.0F);
    state_ = {static_cast<int32_t>(config_.blank_id), zeros, zeros, {}, {}};
}

void Decoder::predict_start(int32_t blank_id) {
    if (!carried_) {
        predict_token(blank_id);
    }
}

void Decoder::predict_token(int32_t token_id) {
    const int64_t dim = config_.decoder_dim;
    const float * previous = embedding_.data() + state_.token * dim;
    const float * current = embedding_.data() + token_id * dim;
    // Grouped convolution over the last two token embeddings.
    const int64_t width = dim / kContextGroups;
    std::vector<float> context(static_cast<size_t>(dim));
    for (int64_t out = 0; out < dim; ++out) {
        const int64_t first = out / width * width;
        const float * kernel = context_kernel_.data() + out * width * 2;
        float sum = 0.0F;
        for (int64_t i = 0; i < width; ++i) {
            sum += previous[first + i] * kernel[2 * i] + current[first + i] * kernel[2 * i + 1];
        }
        context[static_cast<size_t>(out)] = std::max(sum, 0.0F);
    }
    if (!language_embedding_.empty()) {
        const float * language = language_embedding_.data() + language_ * dim;
        std::transform(context.begin(), context.end(), language, context.begin(), std::plus<>());
    }
    write(context_in_, context);
    if (recurrent_) {
        write(embedded_in_, current, static_cast<size_t>(dim));
        write(hidden_in_, state_.hidden);
        write(cell_in_, state_.cell);
    }
    graph_.compute();
    state_.token = token_id;
    if (recurrent_) {
        read(hidden_out_, state_.hidden);
        read(cell_out_, state_.cell);
    }
    read(predicted_out_, state_.predicted);
    read(projected_out_, state_.projected);
    if (observer_) {
        observer_("predictor", state_.predicted);
    }
}

void Decoder::joint(const float * encoder_frame, const std::vector<float> & predicted) {
    write(joiner_->encoder, encoder_frame, static_cast<size_t>(config_.joiner_dim));
    write(joiner_->predictor, predicted);
    graph_.compute(joiner_->graph);
    if (joiner_->durations) {
        read(*joiner_->durations, duration_scores_);
    }
    // The searches compare scores: with a NaN among them the beam never shrinks, and greedy decoding drops text.
    const auto finite = [](float score) { return std::isfinite(score); };
    bool valid = std::all_of(duration_scores_.begin(), duration_scores_.end(), finite);
    for (const auto & [begin, scores] : joiner_->tokens) {
        const auto first = token_scores_.begin() + static_cast<std::ptrdiff_t>(begin);
        const int64_t count = scores.shape.last_dim();
        ggml_backend_tensor_get(scores.tensor, &*first, 0, static_cast<size_t>(count) * sizeof(float));
        valid = valid && std::all_of(first, first + static_cast<std::ptrdiff_t>(count), finite);
    }
    if (!valid) {
        throw std::runtime_error("TinyASR decoder computed non-finite scores");
    }
    if (observer_) {
        observer_("joint", token_scores_);
    }
}

template <typename Function>
void Decoder::for_each_allowed(const Function & function) const {
    for (const auto & [begin, scores] : joiner_->tokens) {
        for (int64_t token = begin; token < begin + scores.shape.last_dim(); ++token) {
            if (!banned_[static_cast<size_t>(token)]) {
                function(static_cast<int32_t>(token));
            }
        }
    }
}

decoders::TdtJointStep Decoder::joint_step_argmax(const float * encoder_frame) {
    joint(encoder_frame, state_.projected);
    decoders::TdtJointStep step;
    step.label_score = -std::numeric_limits<float>::infinity();
    for_each_allowed([&](int32_t token) {
        const float score = token_scores_[static_cast<size_t>(token)];
        if (score > step.label_score) {
            step.label = token;
            step.label_score = score;
        }
    });
    step.duration_index = static_cast<int32_t>(std::max_element(duration_scores_.begin(), duration_scores_.end()) -
                                               duration_scores_.begin());
    return step;
}

decoders::TdtPredictorStateSnapshot Decoder::snapshot_state() const {
    throw std::logic_error("TinyASR beam search keeps its own states");
}

void Decoder::restore_state(const decoders::TdtPredictorStateSnapshot &) {
    throw std::logic_error("TinyASR beam search keeps its own states");
}

float Decoder::end_of_utterance(const EncoderOutput & encoded) {
    const int64_t dim = config_.encoder_dim();
    const int64_t used = std::min(encoded.frames, kEndFrames);
    std::vector<float> frames(static_cast<size_t>(kEndFrames * dim), 0.0F);
    std::copy_n(encoded.values.data() + (encoded.frames - used) * dim, used * dim,
                frames.data() + (kEndFrames - used) * dim);
    std::vector<float> mask(static_cast<size_t>(kEndFrames), 0.0F);
    std::fill_n(mask.begin(), kEndFrames - used, -std::numeric_limits<float>::infinity());
    write(end_frames_in_, frames);
    write(end_mask_in_, mask);
    write(end_predicted_in_, state_.predicted);
    graph_.compute(end_);
    std::vector<float> score;
    read(end_out_, score);
    if (!std::isfinite(score.at(0))) {
        throw std::runtime_error("TinyASR end-of-utterance head computed a non-finite score");
    }
    return score.at(0);
}

// Beam search over (token, duration) pairs. A token may skip frames, so hypotheses stand at different frames: the ones
// furthest behind are extended first, best one first, until `beams` hypotheses that have left the frame are better than
// the best one still at it. Hypotheses with the same tokens at the same frame are merged.
DecodedSegment Decoder::decode_beam(const EncoderOutput & encoded, int64_t beams) {
    struct Token {
        int32_t id, frame, duration;
        std::shared_ptr<const Token> previous;
    };
    // Predictor output after `token`, computed when it is first needed: hypotheses that differ only in the duration of
    // their last token share it.
    struct Prediction {
        std::shared_ptr<const Prediction> before;
        int32_t token = 0;
        std::optional<State> state;
    };
    struct Hypothesis {
        std::shared_ptr<const Token> last;
        uint64_t text_hash = 0;
        double score = 0.0;
        int64_t frame = 0;
        int64_t symbols = 0;  // tokens emitted without leaving this frame
        std::shared_ptr<Prediction> prediction;
    };
    // A hypothesis is only extended after its own prediction was computed, so `before` always holds a state.
    const auto predicted = [&](const Hypothesis & hypothesis) -> const State & {
        auto & prediction = *hypothesis.prediction;
        if (!prediction.state) {
            state_ = *prediction.before->state;
            predict_token(prediction.token);
            prediction.state = state_;
            prediction.before.reset();
        }
        return *prediction.state;
    };
    const auto better = [](const Hypothesis & a, const Hypothesis & b) { return a.score > b.score; };
    const auto merge = [&](std::vector<Hypothesis> & pool, Hypothesis candidate) {
        for (auto & other : pool) {
            if (other.frame == candidate.frame && other.text_hash == candidate.text_hash) {
                const double high = std::max(other.score, candidate.score);
                const double low = std::min(other.score, candidate.score);
                if (better(candidate, other)) {
                    other = std::move(candidate);
                }
                other.score = high + std::log1p(std::exp(low - high));
                return;
            }
        }
        pool.push_back(std::move(candidate));
    };

    const auto blank = static_cast<int32_t>(config_.blank_id);
    reset_state();
    predict_start(blank);
    std::vector<Hypothesis> beam(1);
    beam.front().prediction = std::make_shared<Prediction>(Prediction{nullptr, state_.token, state_});
    std::vector<std::pair<float, int32_t>> tokens;
    while (true) {
        int64_t frame = encoded.frames;
        for (const auto & hypothesis : beam) {
            frame = std::min(frame, hypothesis.frame);
        }
        if (frame == encoded.frames) {
            break;
        }
        const auto active_end = std::stable_partition(
            beam.begin(), beam.end(), [&](const Hypothesis & hypothesis) { return hypothesis.frame == frame; });
        std::vector<Hypothesis> active(std::make_move_iterator(beam.begin()), std::make_move_iterator(active_end));
        beam.erase(beam.begin(), active_end);
        while (!active.empty()) {
            const auto top = std::min_element(active.begin(), active.end(), better);
            Hypothesis hypothesis = std::move(*top);
            active.erase(top);
            const auto ahead = std::partition(beam.begin(), beam.end(),
                                              [&](const Hypothesis & other) { return better(other, hypothesis); });
            if (ahead - beam.begin() >= beams) {
                beam.erase(ahead, beam.end());
                break;
            }
            joint(encoded.projected.data() + frame * config_.joiner_dim, predicted(hypothesis).projected);
            tokens.clear();
            for_each_allowed([&](int32_t id) { tokens.emplace_back(token_scores_[static_cast<size_t>(id)], id); });
            const double token_total = log_sum_exp(tokens, [](const auto & token) { return token.first; });
            const double duration_total = log_sum_exp(duration_scores_, [](float score) { return score; });
            // One token more than the beam: a blank with duration 0 and one with duration 1 are the same hypothesis.
            const auto count = std::min(tokens.size(), static_cast<size_t>(beams + 1));
            const auto end = tokens.begin() + static_cast<std::ptrdiff_t>(count);
            std::partial_sort(tokens.begin(), end, tokens.end(), std::greater<>());
            for (auto token = tokens.begin(); token != end; ++token) {
                const auto prediction = token->second == blank ? hypothesis.prediction
                                                               : std::make_shared<Prediction>(Prediction{
                                                                     hypothesis.prediction, token->second, std::nullopt});
                for (size_t i = 0; i < durations_.size(); ++i) {
                    Hypothesis candidate = hypothesis;
                    candidate.score += token->first - token_total + duration_scores_[i] - duration_total;
                    int64_t step = durations_[i];
                    if (token->second == blank) {
                        step = std::max<int64_t>(step, 1);
                    } else {
                        candidate.last = std::make_shared<Token>(
                            Token{token->second, static_cast<int32_t>(frame), durations_[i], hypothesis.last});
                        candidate.text_hash = extend_hash(hypothesis.text_hash, token->second);
                        candidate.prediction = prediction;
                        if (step == 0 && hypothesis.symbols + 1 == kMaxSymbolsPerFrame) {
                            step = 1;
                        }
                    }
                    candidate.symbols = step == 0 ? hypothesis.symbols + 1 : 0;
                    candidate.frame = std::min(frame + step, encoded.frames);
                    merge(step == 0 ? active : beam, std::move(candidate));
                }
            }
        }
    }

    auto & best = *std::min_element(beam.begin(), beam.end(), better);
    state_ = predicted(best);
    DecodedSegment result;
    for (auto token = best.last.get(); token != nullptr; token = token->previous.get()) {
        result.tokens.push_back(token->id);
        result.frames.push_back(token->frame);
        result.durations.push_back(token->duration);
    }
    std::reverse(result.tokens.begin(), result.tokens.end());
    std::reverse(result.frames.begin(), result.frames.end());
    std::reverse(result.durations.begin(), result.durations.end());
    return result;
}

DecodedSegment Decoder::decode_greedy(const EncoderOutput & encoded) {
    auto result = decoders::run_tdt_decoder(decoders::TdtDecoderAlgorithm::GreedyDurationLoop, *this, encoded.projected,
                                            encoded.frames, config_.joiner_dim, static_cast<int32_t>(config_.blank_id),
                                            durations_, kMaxSymbolsPerFrame);
    return {std::move(result.token_ids), std::move(result.token_timestamps), std::move(result.token_durations)};
}

DecodedSegment Decoder::decode(const EncoderOutput & encoded, int64_t language, int64_t beams) {
    joiner_ = &joiners_.at(static_cast<size_t>(language));
    language_ = language;
    token_scores_.assign(static_cast<size_t>(config_.vocab_size), -std::numeric_limits<float>::infinity());
    auto result = beams > 1 ? decode_beam(encoded, beams) : decode_greedy(encoded);
    if (has_end_) {
        result.end_of_utterance = end_of_utterance(encoded);
    }
    return result;
}

}  // namespace engine::community_models::tinyasr
