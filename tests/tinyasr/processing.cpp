// Input check, text clean-up, segmentation and decoder searches of the TinyASR family; no checkpoint needed.

#include "../../src/community_models/tinyasr/decoder.h"
#include "../../src/community_models/tinyasr/segmentation.h"
#include "../../src/community_models/tinyasr/text.h"
#include "engine/framework/runtime/errors.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace assets = engine::assets;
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
                          std::vector<float> mono = {}) {
    std::vector<Call> calls;
    if (mono.empty()) mono.assign(static_cast<size_t>(samples), 0.1F);
    ta::segment_speech(mono, speech, [&](const TimeSpan & span, ta::SpanEnd kind) {
        calls.push_back({span.start_sample, span.end_sample, kind});
        check(span.start_sample >= 0 && span.start_sample < span.end_sample && span.end_sample <= samples, "span bounds");
        check(span.end_sample - span.start_sample <= 20 * kSecond, "segment limit");
        return head_accepts;
    });
    return calls;
}

void test_text() {
    check(ta::token_text("<dup:ru:,>") == ",", "language copy of a shared piece");
    check(ta::token_text("<dup:en::>") == ":", "language copy of a colon");
    check(ta::token_text("<blk>").empty() && ta::token_text("<reserved23>").empty(), "special tokens");
    check(ta::token_text("<dup:ru:<unk>>").empty() && ta::token_text("<dup:ru:<>") == "<", "copy of a special token");
    check(ta::token_text("<") == "<", "single bracket");
    const std::vector<std::string> vocabulary{"<blk>", "\xE2\x96\x81", "\xE2\x96\x81" "ab", "c", ",", "\xE2\x96\x81" "d"};
    check(ta::decode_tokens(vocabulary, {2, 3, 4, 5, 0}) == "abc, d", "token text");
    const auto words = ta::split_words(vocabulary, {2, 3, 4, 1, 5});
    check(words.size() == 2 && words[0].text == "abc," && words[0].first_token == 0 && words[0].last_token == 2 &&
              words[1].text == "d" && words[1].last_token == 4,
          "words");
    check(ta::split_words(vocabulary, {}).empty(), "no words");

    check_text("привет, мир", "Привет, мир.");
    check_text("ґанок", "Ґанок.");
    check_text("so \"it\" is,", "So it is.");
    check_text("«да» и «нет", "Да и нет.");
    check_text("«да»", "«да».");
    check_text("is it?", "Is it?");
    check_text("ну… - ", "Ну…");
    check_text(" ,.- ", "");
    check_text("", "");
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
    calls = segment(10 * kSecond, {{0, 16384}, {16384 + 94 * 512, 5 * kSecond}}, false);
    check(calls.size() == 2 && calls[0].kind == ta::SpanEnd::Final && calls[1].start > calls[0].end, "long pause");

    // Speech without an accepted pause: the limit closes at the longest pause of the second half of the window.
    std::vector<TimeSpan> many;
    for (int64_t second = 0; second < 60; second += 3) {
        many.push_back({second * kSecond, (second + 3) * kSecond - (second % 15 == 12 ? 1024 : 512)});
    }
    calls = segment(60 * kSecond, many, false);
    check(calls.size() == 4 && calls[0].end == 15 * kSecond && calls[3].end == 60 * kSecond &&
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

// F32 tensors held in memory; zeros unless values are given.
class MemoryWeights final : public assets::TensorSource {
public:
    void add(const std::string & name, const std::vector<int64_t> & shape, std::vector<float> values = {}) {
        size_t count = 1;
        for (const auto dim : shape) count *= static_cast<size_t>(dim);
        values.resize(count, 0.0F);
        tensors_[name] = {shape, std::move(values)};
    }
    void add_linear(const std::string & name, int64_t out, int64_t in, std::vector<float> bias = {}) {
        add(name + ".weight", {out, in});
        add(name + ".bias", {out}, std::move(bias));
    }
    const std::filesystem::path & source_path() const noexcept override { return path_; }
    bool has_tensor(std::string_view name) const noexcept override { return tensors_.count(std::string(name)) != 0; }
    assets::TensorMetadata require_metadata(std::string_view name) const override {
        return {std::string(name), "F32", tensors_.at(std::string(name)).first};
    }
    std::vector<assets::TensorMetadata> tensors() const override {
        std::vector<assets::TensorMetadata> result;
        for (const auto & entry : tensors_) result.push_back(require_metadata(entry.first));
        return result;
    }
    assets::RawTensorData require_tensor_data(std::string_view name) const override {
        const auto & values = tensors_.at(std::string(name)).second;
        assets::RawTensorData data{require_metadata(name), std::vector<std::byte>(values.size() * sizeof(float))};
        std::memcpy(data.bytes.data(), values.data(), data.bytes.size());
        return data;
    }
    std::vector<float> require_f32(std::string_view name, const std::optional<std::vector<int64_t>> & shape) const override {
        const auto & [actual, values] = tensors_.at(std::string(name));
        check(!shape || *shape == actual, "shape of " + std::string(name));
        return values;
    }
    std::optional<std::vector<float>> optional_f32(std::string_view name,
                                                   const std::optional<std::vector<int64_t>> & shape) const override {
        return has_tensor(name) ? std::optional(require_f32(name, shape)) : std::nullopt;
    }
    int64_t require_i64_scalar(std::string_view) const override { throw std::logic_error("no integer tensors"); }

private:
    std::filesystem::path path_;
    std::map<std::string, std::pair<std::vector<int64_t>, std::vector<float>>> tensors_;
};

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
    const auto weights = std::make_shared<MemoryWeights>();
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
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
