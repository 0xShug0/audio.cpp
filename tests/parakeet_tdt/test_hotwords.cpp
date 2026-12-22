#include "engine/framework/decoders/hotword_decoder.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/session.h"
#include <iostream>
#include <stdexcept>

using namespace engine;
void check(bool value, const char * message) { if (!value) throw std::runtime_error(message); }

int main() {
    try {
        const std::vector<std::string> vocab = {"▁Ada", "▁Qu", "illon", "x", "<blank>", "▁École", "▁Москва"};
        decoders::HotwordDecoder decoder(vocab, {}, 4);
        runtime::TaskRequest request;
        request.options["hotwords"] = "Ada, Quillon, ada";
        const auto bias = decoder.prepare(request);
        check(bias && bias->terms() == 2, "deduplication");
        const auto & a = *bias;
        check(a.bonus(0, 0) == 2 && a.bonus(0, 1) == 2, "initial pieces");
        check(a.bonus(0, 2) == 0 && a.bonus(0, 4) == 0, "suffix and blank not boosted");
        auto state = a.step(0, 1);
        check(a.bonus(state, 2) == 2, "continuation");
        check(a.step(state, 4) == state, "blank preserves state");
        check(a.step(state, 3) == 0, "nonmatching token resets state");
        state = 0;
        float logits[] = {0, 1, 0, 2.5f, 1, 100};
        check(a.select(logits, 5, state) == 1, "bias changes token selection, excludes duration");
        float blank[] = {0, 1, 0, 2.5f, 4};
        check(a.select(blank, 5, state) == 4 && state == a.step(0,1), "blank can win midway");
        float suffix[] = {0, 0, 1, 2, 0};
        check(a.select(suffix, 5, state) == 2, "resume after blank");
        state = 0;
        float tie[] = {0, 0, 2, 2, 2, 100};
        check(a.select(tie, 5, state) == 0 && state == a.step(0, 0),
              "biased tie selects lowest token ID and advances its state");
        const auto previous = state;
        bool empty_rejected = false;
        try { (void)a.select(tie, 0, state); }
        catch (const std::runtime_error &) { empty_rejected = true; }
        check(empty_rejected && state == previous, "empty selection must not advance state");
        request.options["hotwords_score"] = "0";
        check(!decoder.prepare(request), "zero strength disables policy");
        request.options.erase("hotwords_score");
        for (const auto * input : {R"(["Ada Quillon",{"word":"unknown","spoken":["Quillon"]}])",
                                  "Ada Quillon\nQuillon"}) {
            request.options["hotwords"] = input;
            const auto phrases = decoder.prepare(request);
            check(phrases && phrases->bonus(phrases->step(0,0),1) == 2 && phrases->bonus(0,1) == 2,
                  "phrase boundaries and spoken aliases");
        }
        for (const auto * input : {"Ada, Qu\x80", "[\"Ada\",\"Qu\x80\"]", "[bad", R"([{"word":"Ada","spoken":3}])"}) {
            request.options["hotwords"] = input;
            bool invalid = false;
            try { (void)decoder.prepare(request); }
            catch (const runtime::InvalidRequestError &) { invalid = true; }
            check(invalid, "malformed explicit hotwords are client errors");
        }
        request.options.clear();
        request.text_input = runtime::Transcript{"[Music] A quiet conversation", "en"};
        check(!decoder.prepare(request), "prose is valid recognition context");
        request.options["hotwords"] = "école\x1fМосква, ÉCOLE Москва";
        const auto mixed = decoder.prepare(request);
        check(mixed && mixed->terms() == 1 && mixed->bonus(0,5) == 2 && mixed->bonus(mixed->step(0,5),6) == 2,
              "Unicode deduplication, separators and case variants");
        request.options["hotwords_score"] = "nan";
        bool rejected = false;
        try { (void)decoder.prepare(request); } catch (const runtime::InvalidRequestError &) { rejected = true; }
        check(rejected, "nonfinite strength rejected");
        std::cout << "PASS: hotword continuation, blank, selection, parsing and disabled policy\n";
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
