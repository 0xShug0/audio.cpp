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
            "\xE2\x96\x81" "ada", "\xE2\x96\x81" "the", "\xE2\x96\x81" "tents"}; // 15..17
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
        check(policy.bonus(claude, 9) == 0, "depth-neutral token after a prefix earns no bonus");
        check(policy.step(policy.step(0, 0), 12) == 0, "nonmatching token resets state");
        check(policy.step(policy.step(0, 0), 13) == 0, "special token resets state");
        std::vector<float> scores(vocab.size(), 0);
        policy.apply(0, scores.data(), scores.size());
        check(scores[9] == 3 && scores[10] == 3 && scores[0] == 0 && scores[2] == 0, "apply adds start bonuses only");

        // Overlapping terms must not sustain a repetition loop: completing
        // "the tents" re-enters the suffix term "tents the" through a failure
        // link at the same trie depth, so the alternating tokens earn no bonus.
        const HotwordAutomaton overlapping(parse_cohere_hotwords("[\"the tents\",\"tents the\"]"), vocab, 3);
        const auto the_state = overlapping.step(0, 16);
        check(overlapping.bonus(0, 16) == 3 && overlapping.bonus(the_state, 17) == 6,
            "overlapping phrase start and continuation");
        const auto tents_state = overlapping.step(the_state, 17);
        check(overlapping.bonus(tents_state, 16) == 0, "completed phrase does not re-bias its suffix continuation");
        const auto cycle_state = overlapping.step(tents_state, 16);
        check(overlapping.bonus(cycle_state, 17) == 0, "alternating overlap gains no bonus on depth-neutral steps");
        std::vector<int32_t> cycle_biased;
        overlapping.biased_tokens(tents_state, cycle_biased);
        check(std::find(cycle_biased.begin(), cycle_biased.end(), 16) == cycle_biased.end(),
            "completed state offers no biased loop token");

        const HotwordAutomaton indexed(terms, build_cohere_hotword_vocabulary(vocab), 3);
        check(indexed.bonus(0, 9) == 3 && indexed.bonus(0, 0) == 0 &&
                  indexed.bonus(indexed.step(0, 0), 1) == 6,
            "cached vocabulary index builds the same policy");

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

        // Prompt (recognition-context) text is best-effort: bracket-led prose
        // and malformed values must not reject the request, while a JSON
        // string list or separated terms still parse as hotwords.
        check(parse_cohere_prompt_hotwords("[Music] A quiet conversation").empty(),
            "bracket-led prompt prose is ignored, not parsed as JSON");
        check(parse_cohere_prompt_hotwords("[\"Ada\", \"Quillon\"]").size() == 2, "prompt JSON list");
        check(parse_cohere_prompt_hotwords("Tailscale, GGUF").size() == 2, "prompt separated terms");
        check(parse_cohere_prompt_hotwords("[\"Ada\",]").empty(), "malformed prompt JSON list ignored");
        check(parse_cohere_prompt_hotwords("Ada, Qu\x80").empty(), "malformed UTF-8 prompt ignored");

        // Exceeding the automaton state limit is caused by the hotwords
        // value, so it must surface as a client error, not an internal one.
        {
            const std::vector<std::string> words = {"Ada", "Claude", "Code", "ada", "the", "tents"};
            std::vector<std::string> many_terms;
            for (size_t i = 0; i < 216; ++i) {
                std::string term = words[i % words.size()] + " " + words[(i / words.size()) % words.size()] +
                    " " + words[(i / (words.size() * words.size())) % words.size()];
                for (int repeat = 0; repeat < 40; ++repeat) term += " the";
                many_terms.push_back(std::move(term));
            }
            bool client_error = false;
            try { (void)HotwordAutomaton(many_terms, vocab, 3); }
            catch (const engine::runtime::InvalidRequestError &) { client_error = true; }
            check(client_error, "automaton state limit is a client error");
        }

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
