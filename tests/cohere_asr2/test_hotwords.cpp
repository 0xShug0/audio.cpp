#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/session.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace engine::models::cohere_asr2;
void check(bool value, const char * message) { if (!value) throw std::runtime_error(message); }
int main() {
    try {
        const std::vector<std::string> vocab = {
            "\xE2\x96\x81" "T", "a", "ils", "c", "ale",          // 0..4: Tailscale
            "\xE2\x96\x81" "G", "G", "U", "F",                    // 5..8: GGUF
            "\xE2\x96\x81" "Ada", "\xE2\x96\x81" "Claude",        // 9, 10
            "\xE2\x96\x81" "Code", "x", "<|en|>", "<0x47>",       // 11..14
            "\xE2\x96\x81" "ada", "\xE2\x96\x81" "the", "\xE2\x96\x81" "tents"}; // 15..17
        engine::decoders::HotwordDecoder decoder(vocab, kHotwords);
        const auto prepare = [&](const std::string & input, float score = 3, bool prompt = false) {
            engine::runtime::TaskRequest request;
            if (prompt) request.text_input = engine::runtime::Transcript{input, "en"};
            else request.options["hotwords"] = input;
            request.options["hotwords_score"] = std::to_string(score);
            return decoder.prepare(request);
        };
        const std::string terms = "Tailscale, GGUF, Ada, Claude, Claude Code, ada";
        const auto compiled = prepare(terms);
        check(compiled && compiled->terms() == 5, "deduplication");
        const auto & policy = *compiled;
        check(policy.bonus(0, 9) == 3 && policy.bonus(0, 15) == 3, "strong start tokens");
        check(policy.bonus(0, 0) == 0 && policy.bonus(0, 5) == 0, "weak one-letter starts get no start bonus");
        check(policy.bonus(0, 2) == 0, "continuation piece not boosted at root");
        std::vector<float> raw(vocab.size(), 0);
        std::vector<float> top(vocab.size(), -INFINITY);
        top[12] = 0;
        raw[9] = -0.5f;
        policy.restore_candidates(0, raw.data(), top);
        check(top[9] == -0.5f && top[10] == 0 && top[0] == -INFINITY && top[12] == 0 &&
              -1 + (top[9] - 2) + policy.bonus(0, 9) == -0.5f,
              "recover strong starts below raw top-k without renormalizing");
        const auto tailscale = policy.step(policy.step(policy.step(policy.step(0, 0), 1), 2), 3);
        check(policy.bonus(policy.step(0, 0), 1) == 6, "continuation after weak start");
        check(policy.bonus(tailscale, 4) == 6, "final continuation");
        check(policy.bonus(policy.step(0, 5), 6) == 6, "GGUF continuation");
        const auto claude = policy.step(0, 10);
        check(policy.bonus(claude, 11) == 6, "overlapping phrase continuation");
        check(policy.bonus(claude, 9) == 0, "depth-neutral token after a prefix earns no bonus");
        check(policy.step(policy.step(0, 0), 12) == 0, "nonmatching token resets state");
        check(policy.step(policy.step(0, 0), 13) == 0, "special token resets state");
        std::vector<float> scores(vocab.size(), 0);
        int32_t state = 0;
        check(policy.select(scores.data(), scores.size(), state) == 9 && state == policy.step(0, 9), "tie uses lowest ID");
        check(scores[9] == 3 && scores[10] == 3 && scores[0] == 0 && scores[2] == 0, "apply adds start bonuses only");

        // Overlapping terms must not sustain a repetition loop: completing
        // "the tents" re-enters the suffix term "tents the" through a failure
        // link at the same trie depth, so the alternating tokens earn no bonus.
        check(prepare(terms) == compiled, "repeat request reuses compiled bias");
        const auto other = prepare(R"(["the tents","tents the"])");
        check(other && other != compiled, "changed terms invalidate cache");
        const auto & overlapping = *other;
        const auto the_state = overlapping.step(0, 16);
        check(overlapping.bonus(0, 16) == 3 && overlapping.bonus(the_state, 17) == 6,
            "overlapping phrase start and continuation");
        const auto tents_state = overlapping.step(the_state, 17);
        check(overlapping.bonus(tents_state, 16) == 0, "completed phrase does not re-bias its suffix continuation");
        const auto cycle_state = overlapping.step(tents_state, 16);
        check(overlapping.bonus(cycle_state, 17) == 0, "alternating overlap gains no bonus on depth-neutral steps");
        top.assign(vocab.size(), -INFINITY);
        overlapping.restore_candidates(tents_state, raw.data(), top);
        check(top[16] == -INFINITY, "completed state offers no biased loop token");
        const auto indexed = prepare(terms, 4);
        check(indexed && indexed->bonus(0,9) == 4 && indexed->bonus(0,0) == 0 &&
              indexed->bonus(indexed->step(0,0),1) == 8 && policy.bonus(0,9) == 3,
              "new strength leaves existing active policy intact");
        check(!prepare(terms, 0), "zero score disables policy");
        check(!prepare("Zzzqqq"), "unsegmentable term produces no phrase");
        for (const float bad : {-1.0f, 11.0f, NAN}) {
            bool rejected = false;
            try { (void)prepare(terms, bad); } catch (const std::exception &) { rejected = true; }
            check(rejected, "invalid hotwords_score rejected");
        }

        for (const auto & input : {R"(["Claude Code","Ada"])", "Claude Code\nAda"}) {
            const auto phrases = prepare(input);
            check(phrases && phrases->terms() == 2 && phrases->bonus(phrases->step(0,10),11) == 6, "multiword terms");
        }
        check(!prepare("") && !prepare("[]"), "empty hotwords");
        for (const auto * input : {"Ada, Qu\x80", "[\"Ada\",\"Qu\x80\"]"}) {
            bool invalid = false;
            try { (void)prepare(input); }
            catch (const engine::runtime::InvalidRequestError &) { invalid = true; }
            check(invalid, "Malformed UTF-8 in hotwords is a client error");
        }
        for (const auto * input : {"[bad json", "[\"Ada\",]"}) {
            bool invalid = false;
            try { (void)prepare(input); }
            catch (const engine::runtime::InvalidRequestError &) { invalid = true; }
            check(invalid, "Malformed JSON hotwords is a client error");
        }
        bool too_long = false;
        try { (void)prepare(std::string(257, 'a')); } catch (const std::runtime_error &) { too_long = true; }
        check(too_long, "overlong term rejected");
        std::string many = "Ada,";
        for (int i = 0; i < 600; ++i) { if (i) many += ','; many += "t" + std::to_string(i); }
        check(prepare(many)->terms() == 512, "term cap");

        // Prompt (recognition-context) text is best-effort: bracket-led prose
        // and malformed values must not reject the request, while a JSON
        // string list or separated terms still parse as hotwords.
        check(!prepare("[Music] A quiet conversation",3,true), "bracket-led prose ignored");
        check(prepare(R"(["Ada","Claude"])",3,true)->terms() == 2, "prompt JSON list");
        check(prepare("Tailscale, GGUF",3,true)->terms() == 2, "prompt separated terms");
        check(!prepare("[\"Ada\",]",3,true), "malformed prompt JSON ignored");
        check(!prepare("Ada, Qu\x80",3,true), "malformed UTF-8 prompt ignored");
        engine::runtime::TaskRequest explicit_empty;
        explicit_empty.text_input = engine::runtime::Transcript{"Ada","en"};
        explicit_empty.option_arrays["hotwords"] = {};
        check(!decoder.prepare(explicit_empty), "empty array overrides prompt");

        // Exceeding the automaton state limit is caused by the hotwords
        // value, so it must surface as a client error, not an internal one.
        {
            const std::vector<std::string> words = {"Ada", "Claude", "Code", "Claude Code", "the", "tents"};
            std::vector<std::string> many_terms;
            for (size_t i = 0; i < 216; ++i) {
                std::string term = words[i % words.size()] + " " + words[(i / words.size()) % words.size()] +
                    " " + words[(i / (words.size() * words.size())) % words.size()];
                for (int repeat = 0; repeat < 40; ++repeat) term += " the";
                many_terms.push_back(std::move(term));
            }
            bool client_error = false;
            engine::runtime::TaskRequest request;
            request.option_arrays["hotwords"] = many_terms;
            try { (void)decoder.prepare(request); }
            catch (const engine::runtime::InvalidRequestError & e) { client_error = std::string(e.what()).find("8192 states") != std::string::npos; }
            check(client_error, "automaton state limit is a client error");
        }

        const std::vector<std::string> multilingual = {"▁École", "▁Москва", "<blank>"};
        engine::decoders::HotwordDecoder multilingual_decoder(multilingual, kHotwords);
        engine::runtime::TaskRequest request;
        request.options["hotwords"] = "école\x1fМосква, ÉCOLE Москва";
        const auto mixed = multilingual_decoder.prepare(request);
        check(mixed && mixed->terms() == 1 && mixed->bonus(0, 0) == 3 &&
              mixed->bonus(mixed->step(0, 0), 1) == 6, "Unicode deduplication and case variants");
        std::cout << "PASS: hotword parsing, weak starts, continuation, overlap and disabled policy\n";
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
