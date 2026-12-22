#include "engine/framework/decoders/hotword_decoder.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/session.h"
#include "test_assert.h"

#include <iostream>

using namespace engine;

int main() try {
    using test::require;
    const std::vector<std::string> vocab = {"<blank>", "▁a", "▁b", "▁c", "▁d", "▁ab", "bc", "c", "▁abc"};
    decoders::HotwordConfig config;
    config.input = decoders::HotwordConfig::Input::SlashSeparated;
    config.encoding = decoders::HotwordConfig::Encoding::ShortestPath;
    config.scoring = decoders::HotwordConfig::Scoring::RefundIncomplete;
    config.default_score = 1.5f;
    decoders::HotwordDecoder decoder(vocab, config, 0, {8});
    runtime::TaskRequest request;
    request.options["hotwords"] = " a b c / b d\r\nabc";
    const auto bias = decoder.prepare(request);
    require(bias && bias->terms() == 3, "slash and CRLF phrases");
    int32_t state = 0;
    require(bias->consume(state, 1) == 1.5f, "first token credit");
    const auto prefix = state;
    require(bias->consume(state, 0) == 0 && state == prefix, "blank retains credit");
    require(bias->consume(state, 2) == 1.5f, "second token credit");
    auto branch = state;
    require(bias->consume(state, 3) == 1.5f && state == 0, "full phrase resets");
    require(bias->consume(branch, 4) == 0 && branch == 0, "b d completes, refund a");
    state = prefix;
    require(bias->consume(state, 4) == -1.5f && state == 0, "refund failed prefix");
    require(bias->consume(state, 5) == 0, "shortest path tie prefers longer last piece");
    require(bias->consume(state, 1) == 1.5f && bias->consume(state, 6) == 1.5f && !state, "a + bc");
    request.options["hotwords"] = "a b c/b";
    const auto suffix = decoder.prepare(request);
    require(suffix && suffix->consume(state, 1) == 1.5f && suffix->consume(state, 2) == 0 && !state,
            "terminal suffix credits only b");
    request.options["hotwords"] = "missing";
    bool invalid = false;
    try { (void)decoder.prepare(request); }
    catch (const runtime::InvalidRequestError &) { invalid = true; }
    require(invalid, "unrepresentable phrase");
    request.options["hotwords"] = "a b c/b";
    require(decoder.prepare(request) == suffix, "failed request must not corrupt cache");
    request.options["hotwords_score"] = "3";
    const auto changed = decoder.prepare(request);
    require(changed && changed->consume(state, 1) == 3 && suffix->bonus(0,1) == 1.5f,
            "independent scores after cache eviction");
    std::cout << "PASS: hotword shortest path, failure links, refund and cache lifecycle\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
