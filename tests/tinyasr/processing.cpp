// Input check, text clean-up, segmentation and decoder searches of the TinyASR family; no checkpoint needed.

#include "engine/framework/decoders/word_timestamps.h"
#include "engine/community_models/tinyasr/decoder.h"
#include "engine/community_models/tinyasr/pipeline.h"
#include "engine/community_models/tinyasr/segmentation.h"
#include "engine/community_models/tinyasr/text.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/runtime/errors.h"
#include "memory_weights.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ta = engine::community_models::tinyasr;
using engine::runtime::TimeSpan;

namespace {

constexpr int64_t kSecond = 16000;

void check(bool condition, const std::string & what) {
    if (!condition) throw std::runtime_error("TinyASR mismatch: " + what);
}

void check_text(const std::string & input, const std::string & expected) {
    const auto actual = ta::finish_segment(input);
    check(actual == expected, "\"" + input + "\" -> \"" + actual + "\", expected \"" + expected + "\"");
}

struct Call {
    int64_t start, end;
    ta::SpanEnd kind;
};

std::vector<Call> segment(int64_t samples, const std::vector<TimeSpan> & speech, bool head_accepts,
                          std::vector<float> mono = {}, bool split_at_pauses = true) {
    std::vector<Call> calls;
    if (mono.empty()) mono.assign(static_cast<size_t>(samples), 0.1F);
    ta::SpanPlanner planner(mono, speech, split_at_pauses);
    while (const auto next = planner.next()) {
        const auto & span = next->samples;
        calls.push_back({span.start_sample, span.end_sample, next->end});
        check(span.start_sample >= 0 && span.start_sample < span.end_sample && span.end_sample <= samples, "span bounds");
        check(span.end_sample - span.start_sample <= 20 * kSecond, "segment limit");
        planner.report(head_accepts);
    }
    return calls;
}

void test_text() {
    check(ta::token_text("<dup:ru:,>") == ",", "language copy of a shared piece");
    check(ta::token_text("<dup:en::>") == ":", "language copy of a colon");
    check(ta::token_text("<blk>").empty() && ta::token_text("<reserved23>").empty(), "special tokens");
    check(ta::token_text("<dup:ru:<unk>>").empty() && ta::token_text("<dup:ru:<>") == "<", "copy of a special token");
    check(ta::token_text("<") == "<", "single bracket");
    const std::vector<std::string> vocabulary{"<blk>", "\xE2\x96\x81", "\xE2\x96\x81" "ab", "c", ",", "\xE2\x96\x81" "d", "今", "天"};
    check(ta::decode_tokens(vocabulary, {2, 3, 4, 5, 0}) == "abc, d", "token text");
    using namespace engine::decoders;
    const auto words_for = [&](const std::vector<int32_t> & ids) {
        std::vector<WordRange> words;
        group_word_pieces(ids.size(), [&](size_t i) { return WordPiece{ta::token_text(vocabulary.at(ids[i]))}; },
                          [&](WordRange && word) { words.push_back(std::move(word)); },
                          WordBoundary::SpacesAndUnspacedScripts, MarkerTiming::IncludeSentencePiece);
        return words;
    };
    const auto words = words_for({2, 3, 4, 1, 5});
    check(words.size() == 2 && words[0].text == "abc," && words[0].first == 0 && words[0].last == 2 &&
              words[1].text == "d" && words[1].last == 4, "words");
    const auto chinese = words_for({1, 6, 7, 4});
    check(chinese.size() == 2 && chinese[0].text == "今" && chinese[0].first == 0 &&
              chinese[0].last == 1 && chinese[1].text == "天," && chinese[1].first == 2 &&
              chinese[1].last == 3, "Chinese marker and punctuation timing");
    check(words_for({}).empty(), "no words");

    check_text("привет, мир", "Привет, мир.");
    check_text("ґанок", "Ґанок.");
    check_text("so \"it\" is,", "So it is.");
    check_text("«да» и «нет", "Да и нет.");
    check_text("«да»", "«да».");
    check_text("is it?", "Is it?");
    check_text("ну… - ", "Ну…");
    check_text(" ,.- ", "");
    check_text("", "");
    // Letters and digits of every script of the packs keep a text; marks and punctuation alone do not.
    check(ta::finish_segment("مرحبا", false) == "مرحبا" && ta::finish_segment("नमस्ते", false) == "नमस्ते" &&
              ta::finish_segment("សួស្តី", false) == "សួស្តី" && ta::finish_segment("你好", false) == "你好" &&
              ta::finish_segment("ətir", false) == "Ətir" && ta::finish_segment("۵", false) == "۵" &&
              ta::finish_segment("៥", false) == "៥",
          "scripts");
    check(ta::finish_segment("ْ", false).empty() && ta::finish_segment("।", false).empty() &&
              ta::finish_segment("。", false).empty(),
          "marks only");
    check(ta::finish_segment("да,", false) == "Да", "no full stop added");
}

void test_segmentation() {
    check(segment(kSecond, {}, true).empty(), "silence");
    // Start: one second before the speech on a 40 ms grid. End: 0.24 s after it.
    auto calls = segment(10 * kSecond, {{32000, 48128}}, true);
    check(calls.size() == 1 && calls[0].start == 16000 && calls[0].end == 48128 + 3840 && calls[0].kind == ta::SpanEnd::Final,
          "one region");
    calls = segment(20000, {{512, 20000}}, false);
    check(calls.size() == 1 && calls[0].start == 0 && calls[0].end == 20000, "clamped to the recording");

    const int64_t half = 15 * 512;
    // A pause below 0.48 s is not offered to the head; one of 0.48 s is.
    const std::vector<TimeSpan> close{{0, 16384}, {16384 + half - 512, 40960}};
    check(segment(5 * kSecond, close, true).size() == 1, "short pause");
    const std::vector<TimeSpan> apart{{0, 16384}, {16384 + half, 40960}};
    calls = segment(5 * kSecond, apart, true);
    check(calls.size() == 2 && calls[0].kind == ta::SpanEnd::Pause && calls[1].start == (16384 + half - 3200 + 320) / 640 * 640,
          "accepted pause");
    calls = segment(5 * kSecond, apart, false);
    check(calls.size() == 2 && calls[1].start == 0 && calls[1].kind == ta::SpanEnd::Final, "declined pause");
    // Three seconds of silence close the segment without the head.
    check(segment(5 * kSecond, apart, true, {}, false).size() == 1, "pause without the head");
    calls = segment(10 * kSecond, {{0, 16384}, {16384 + 94 * 512, 5 * kSecond}}, true, {}, false);
    check(calls.size() == 2, "long pause without the head");
    calls = segment(10 * kSecond, {{0, 16384}, {16384 + 94 * 512, 5 * kSecond}}, false);
    check(calls.size() == 2 && calls[0].kind == ta::SpanEnd::Final && calls[1].start > calls[0].end, "long pause");

    // Speech without an accepted pause: the limit closes at the longest pause of the second half of the window.
    std::vector<TimeSpan> many;
    for (int64_t second = 0; second < 60; second += 3) {
        many.push_back({second * kSecond, (second + 3) * kSecond - (second % 15 == 12 ? 1024 : 512)});
    }
    calls = segment(60 * kSecond, many, false);
    check(calls.size() == 4 && calls[0].end == 15 * kSecond && calls[1].start == 15 * kSecond && calls[3].end == 60 * kSecond &&
              calls[0].kind == ta::SpanEnd::Limit,
          "limit at a pause");
    // Continuous speech: cut at the quietest place, nothing lost and nothing repeated.
    std::vector<float> mono(static_cast<size_t>(65 * kSecond), 0.1F);
    std::fill_n(mono.begin() + 17 * kSecond, 1600, 0.0F);
    calls = segment(65 * kSecond, {{0, 65 * kSecond}}, false, mono);
    check(calls.size() >= 4 && calls[0].end == 17 * kSecond && calls.back().end == 65 * kSecond, "limit in speech");
    for (size_t i = 1; i < calls.size(); ++i) check(calls[i].start == calls[i - 1].end, "gap at the limit");

    // Every recording length and a few speech layouts terminate within the bounds checked by segment().
    for (int64_t samples = 1; samples < 30 * kSecond; samples = samples * 3 / 2 + 1) {
        for (const bool accepts : {false, true}) {
            segment(samples, {{0, samples}}, accepts);
            segment(samples, {{samples / 2, samples}}, accepts);
        }
    }
}

template <typename Error>
bool throws(const std::function<void()> & action) {
    try {
        action();
    } catch (const Error &) {
        return true;
    }
    return false;
}

constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
constexpr float kInfinity = std::numeric_limits<float>::infinity();

void test_samples() {
    ta::check_samples({});
    ta::check_samples({0.0F, -1.0F, 1000.0F});
    for (const float bad : {kNan, kInfinity, -kInfinity, 3.0e38F, -32768.0F}) {
        check(throws<engine::runtime::InvalidRequestError>([&] { ta::check_samples({0.0F, bad, 0.0F}); }), "bad sample");
    }
}

void test_pipeline_overlap_option() {
    using engine::core::BackendType;
    const engine::core::ExecutionContext three({BackendType::Cpu, 0, 3}), four({BackendType::Cpu, 0, 4});
    check(!ta::select_pipeline_overlap("auto", three) && ta::select_pipeline_overlap("auto", four), "overlap by threads");
    check(!ta::select_pipeline_overlap("off", four), "overlap turned off");
    check(throws<std::invalid_argument>([&] { ta::select_pipeline_overlap("on", four); }), "unknown overlap policy");
}

// Decoding next to the encoder gives the calls and results of the sequential order, for any answers of the head.
struct Injected : std::exception {};

// With `ahead` every decoder that runs next to the encoder waits for it and the encoder for the decoder, so they always
// overlap, whatever the scheduler does. A broken order ends in a failed check, at the latest after the time limit.
void test_pipeline() {
    constexpr auto kLimit = std::chrono::seconds(10);
    std::mt19937 generator(3);
    const auto random = [&](int64_t low, int64_t high) {
        return std::uniform_int_distribution<int64_t>(low, high)(generator);
    };
    const auto cancellation = std::make_shared<engine::core::RunCancellationState>();
    const auto scope = engine::core::enter_cancellable_run_scope(cancellation);
    int64_t overlaps = 0;
    for (int trial = 0; trial < 200; ++trial) {
        std::vector<TimeSpan> speech;
        int64_t end = 0;
        for (int64_t i = random(1, 12); i > 0; --i) {
            const int64_t start = end + 512 * (random(0, 9) == 0 ? random(94, 200) : random(1, 40));
            end = start + 512 * (random(0, 9) == 0 ? random(400, 1500) : random(1, 200));
            speech.push_back({start, end});
        }
        const std::vector<float> mono(static_cast<size_t>(end + random(0, 8000)), 0.1F);
        const int64_t answers = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 10 : 7;  // never, always or 7 of 10 times
        const int64_t salt = random(0, 1000);
        const auto run = [&](bool ahead, int64_t failing_encode, int64_t failing_decode) {
            std::vector<std::vector<int64_t>> result;
            const auto caller = std::this_thread::get_id();
            std::mutex mutex;
            std::condition_variable changed;
            int64_t encodes = 0, decodes = 0, met = 0;
            bool decoding = false;
            const auto encode = [&](const TimeSpan & span, bool alone) {
                std::unique_lock lock(mutex);
                check(std::this_thread::get_id() == caller, "encoder on another thread");
                if (alone) {
                    check(!decoding, "encoder told to be alone next to a decoder");
                } else {
                    check(changed.wait_for(lock, kLimit, [&] { return decoding; }), "no decoder next to the encoder");
                    ++met;
                    changed.notify_all();
                }
                if (++encodes == failing_encode) throw Injected();
                return std::vector<int64_t>{span.start_sample, span.end_sample};
            };
            const auto decode = [&](const std::vector<int64_t> & encoded) {
                std::unique_lock lock(mutex);
                check(!std::exchange(decoding, true), "two decoders at once");
                const bool failing = ++decodes == failing_decode;
                changed.notify_all();
                check(engine::core::current_run_cancellation_state() == cancellation, "decoder outside of the run");
                if (std::this_thread::get_id() != caller) {
                    check(ahead, "decoder on another thread");
                    check(changed.wait_for(lock, kLimit, [&, before = met] { return met > before; }),
                          "no encoder next to the decoder");
                }
                decoding = false;
                if (failing) throw Injected();
                return std::vector<int64_t>{encoded[0], encoded[1], (encoded[0] + 7 * encoded[1] + salt) / 512 % 10};
            };
            ta::process_spans(ta::SpanPlanner(mono, speech), ahead, encode, decode,
                              [&](const ta::Span & span, const std::vector<int64_t> & decoded) {
                                  const std::lock_guard lock(mutex);
                                  result.push_back(decoded);
                                  check(!decoding && decodes == static_cast<int64_t>(result.size()),
                                        "finish next to a decoder");
                                  check(span.samples.start_sample == decoded[0] &&
                                            span.samples.end_sample == decoded[1], "result of another span");
                                  result.back().push_back(static_cast<int64_t>(span.end));
                                  return decoded[2] < answers;
                              });
            overlaps += met;
            return result;
        };
        const auto expected = run(false, 0, 0);
        check(run(true, 0, 0) == expected, "pipeline");
        for (const bool ahead : {false, true}) {
            const auto failing = random(1, static_cast<int64_t>(expected.size()));
            check(throws<Injected>([&] { run(ahead, failing, 0); }), "error of the encoder");
            check(throws<Injected>([&] { run(ahead, 0, failing); }), "error of the decoder");
        }
    }
    check(overlaps > 0, "nothing ran ahead");
}

void test_decoder() {
    constexpr int64_t kDim = 128, kJoiner = 8, kEncoder = 16, kVocabulary = 8;
    ta::Assets model;
    model.config.languages = {"en"};
    model.config.vocab_size = kVocabulary;
    model.config.shared_tokens = model.config.tokens_per_language = kVocabulary / 2;
    model.config.decoder_dim = kDim;
    model.config.joiner_dim = kJoiner;
    model.config.encoder_dims = {kEncoder};
    model.tokens.assign(static_cast<size_t>(kVocabulary), "a");
    const auto weights = std::make_shared<ta::MemoryWeights>();
    weights->add("decoder.embedding.weight", {kVocabulary, kDim});
    weights->add("decoder.conv.weight", {kDim, 1, 2});
    for (const std::string suffix : {"ih_l0", "hh_l0"}) {
        weights->add("decoder.lstm.weight_" + suffix, {4 * kDim, kDim});
        weights->add("decoder.lstm.bias_" + suffix, {4 * kDim});
    }
    weights->add("decoder.lstm_proj.weight", {kDim, kDim});
    weights->add("decoder.lstm_gate_m.g", {1});
    weights->add_linear("joiner.decoder_proj", kJoiner, kDim);
    // Every frame prefers token 2 with duration 1.
    weights->add_linear("joiner.output_linear", kVocabulary, kJoiner, {0.0F, 0.0F, 9.0F});
    weights->add_linear("joiner.duration_linear", 5, kJoiner, {0.0F, 9.0F});
    weights->add_linear("eou_head.e.0", 192, kEncoder);
    weights->add("eou_head.pos", {50, 192});
    weights->add_linear("eou_head.att", 1, 192);
    weights->add_linear("eou_head.d.0", 96, kDim);
    weights->add_linear("eou_head.out.0", 192, 2 * 192 + 96);
    weights->add_linear("eou_head.out.2", 1, 192);
    model.weights = weights;

    const engine::core::ExecutionContext cpu({engine::core::BackendType::Cpu, 0, 1});
    ta::Decoder decoder(model, cpu);
    const ta::EncoderOutput good{3, std::vector<float>(3 * kEncoder), std::vector<float>(3 * kJoiner)};
    const std::vector<int32_t> expected{2, 2, 2};
    for (const int64_t beams : {1, 4}) {
        const auto name = " with " + std::to_string(beams) + " beams";
        check(decoder.decode(good, 0, beams).tokens == expected, "tokens" + name);
        // One bad value used to keep the beam search busy forever and to cut the greedy text short.
        auto bad = good;
        bad.projected[kJoiner] = kNan;
        check(throws<std::runtime_error>([&] { decoder.decode(bad, 0, beams); }), "non-finite scores" + name);
        check(decoder.decode(good, 0, beams).tokens == expected, "tokens after an error" + name);
    }
    weights->add_linear("eou_head.out.2", 1, 192, {kNan});
    ta::Decoder broken(model, cpu);
    check(throws<std::runtime_error>([&] { broken.decode(good, 0, 1); }), "non-finite end score");
}

}  // namespace

int main() {
    try {
        test_samples();
        test_decoder();
        test_text();
        test_segmentation();
        test_pipeline_overlap_option();
        test_pipeline();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
