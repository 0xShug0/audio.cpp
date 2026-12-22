#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/runtime/errors.h"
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
            "\xE2\x96\x81" "ada"};                               // 15
        const auto terms = parse_cohere_hotwords("Tailscale, GGUF, Ada, Claude, Claude Code, ada");
        check(terms.size() == 5, "deduplication");
        const HotwordAutomaton policy(terms, vocab, 3);
        check(!policy.empty(), "policy built");
        check(policy.bonus(0, 9) == 3 && policy.bonus(0, 15) == 3, "strong start tokens");
        check(policy.bonus(0, 0) == 0 && policy.bonus(0, 5) == 0, "weak one-letter starts get no start bonus");
        check(policy.bonus(0, 2) == 0, "continuation piece not boosted at root");
        std::vector<int32_t> biased;
        policy.biased_tokens(0, biased);
        check(std::find(biased.begin(), biased.end(), 9) != biased.end() &&
              std::find(biased.begin(), biased.end(), 0) == biased.end(), "root biased tokens");
        const auto tailscale = policy.step(policy.step(policy.step(policy.step(0, 0), 1), 2), 3);
        check(policy.bonus(policy.step(0, 0), 1) == 6, "continuation after weak start");
        check(policy.bonus(tailscale, 4) == 6, "final continuation");
        check(policy.bonus(policy.step(0, 5), 6) == 6, "GGUF continuation");
        const auto claude = policy.step(0, 10);
        check(policy.bonus(claude, 11) == 6, "overlapping phrase continuation");
        check(policy.bonus(claude, 9) == 3, "root starts remain boosted after a prefix");
        check(policy.step(policy.step(0, 0), 12) == 0, "nonmatching token resets state");
        check(policy.step(policy.step(0, 0), 13) == 0, "special token resets state");
        std::vector<float> scores(vocab.size(), 0);
        policy.apply(0, scores.data(), scores.size());
        check(scores[9] == 3 && scores[10] == 3 && scores[0] == 0 && scores[2] == 0, "apply adds start bonuses only");

        const HotwordAutomaton disabled(terms, vocab, 0);
        check(disabled.empty() && disabled.bonus(0, 9) == 0, "zero score disables policy");
        check(HotwordAutomaton({std::string("Zzzqqq")}, vocab, 3).empty(), "unsegmentable term produces no phrase");
        for (const float bad : {-1.0f, 11.0f, NAN}) {
            bool rejected = false;
            try { (void)HotwordAutomaton(terms, vocab, bad); } catch (const std::exception &) { rejected = true; }
            check(rejected, "invalid hotwords_score rejected");
        }

        check(parse_cohere_hotwords("[\"Ada Lovelace\",\"CUDA\"]").size() == 2, "JSON phrases");
        const auto phrases = parse_cohere_hotwords("Ada Lovelace\nQuillon");
        check(phrases.size() == 2 && phrases[0] == "Ada Lovelace" && phrases[1] == "Quillon", "newline phrases");
        check(parse_cohere_hotwords("").empty() && parse_cohere_hotwords("[]").empty(), "empty hotwords");
        for (const auto * input : {"Ada, Qu\x80", "[\"Ada\",\"Qu\x80\"]"}) {
            bool invalid = false;
            try { (void)parse_cohere_hotwords(input); }
            catch (const engine::runtime::InvalidRequestError &) { invalid = true; }
            check(invalid, "Malformed UTF-8 in hotwords is a client error");
        }
        for (const auto * input : {"[bad json", "[\"Ada\",]"}) {
            bool invalid = false;
            try { (void)parse_cohere_hotwords(input); }
            catch (const engine::runtime::InvalidRequestError &) { invalid = true; }
            check(invalid, "Malformed JSON hotwords is a client error");
        }
        bool too_long = false;
        try { (void)parse_cohere_hotwords(std::string(257, 'a')); } catch (const std::runtime_error &) { too_long = true; }
        check(too_long, "overlong term rejected");
        std::string many;
        for (int i = 0; i < 600; ++i) { if (i) many += ','; many += "t" + std::to_string(i); }
        check(parse_cohere_hotwords(many).size() == 512, "term cap");

        const auto mixed_terms = parse_cohere_hotwords("école\x1fМосква, ÉCOLE Москва");
        check(mixed_terms.size() == 1 && mixed_terms.front() == "école Москва", "Unicode deduplication and separators");
        const HotwordAutomaton mixed(mixed_terms, {"\xE2\x96\x81" "École", "\xE2\x96\x81" "Москва", "<blank>"}, 3);
        check(mixed.bonus(0, 0) == 3 && mixed.bonus(mixed.step(0, 0), 1) == 6, "vocabulary case variants");
        std::cout << "PASS: hotword parsing, weak starts, continuation, overlap and disabled policy\n";
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
