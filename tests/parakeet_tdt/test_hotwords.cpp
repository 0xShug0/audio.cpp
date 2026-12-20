#include "engine/community_models/parakeet_tdt/hotwords.h"
#include "engine/framework/runtime/errors.h"
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace engine::community_models::parakeet_tdt;
void check(bool value, const char * message) { if (!value) throw std::runtime_error(message); }
int main() {
    try {
        const std::vector<std::string> vocab = {"\xE2\x96\x81" "Ada", "\xE2\x96\x81" "Qu", "illon", "x", "<blank>"};
        auto words = parse_phonon_hotwords("Ada, Quillon, ada");
        check(words.size() == 2, "deduplication");
        PhononHotwordAutomaton a(words, vocab, 4, 2);
        check(a.bonus(0, 0) == 2 && a.bonus(0, 1) == 2, "initial pieces");
        check(a.bonus(0, 2) == 0 && a.bonus(0, 4) == 0, "suffix and blank not boosted");
        auto state = a.step(0, 1);
        check(a.bonus(state, 2) == 2, "continuation");
        check(a.step(state, 4) == state, "blank preserves state");
        check(a.step(state, 3) == 0, "nonmatching token resets state");
        check(a.select({0, 1, 0, 2.5f, 1}, 0) == 1, "bias changes token selection");
        check(a.select({0, 1, 0, 2.5f, 4}, 0) == 4, "blank can still win");
        PhononHotwordAutomaton disabled(words, vocab, 4, 0);
        check(disabled.empty(), "zero strength disables policy");
        check(parse_phonon_hotwords("[\"Ada Lovelace\",{\"word\":\"Quillon\",\"spoken\":[\"kwil on\"]}]")[0].word == "Ada Lovelace", "JSON phrases");
        check(parse_phonon_hotwords("Ada Lovelace\nQuillon")[0].word == "Ada Lovelace", "newline phrases");
        for (const auto * input : {"Ada, Qu\x80", "[\"Ada\",\"Qu\x80\"]"}) {
            bool invalid = false;
            try { (void)parse_phonon_hotwords(input); }
            catch (const engine::runtime::InvalidRequestError &) { invalid = true; }
            check(invalid, "Malformed UTF-8 in hotwords is a client error");
        }
        const auto terms = parse_phonon_hotwords("école\x1fМосква, ÉCOLE Москва");
        check(terms.size() == 1 && terms.front().word == "école Москва", "Unicode deduplication and separators");
        PhononHotwordAutomaton mixed(terms, {"▁École", "▁Москва", "<blank>"}, 2, 2);
        check(mixed.bonus(0, 0) == 2 && mixed.bonus(mixed.step(0, 0), 1) == 2, "vocabulary case variants");
        bool rejected = false;
        try { PhononHotwordAutomaton bad(words, vocab, 4, NAN); } catch (const std::exception &) { rejected = true; }
        check(rejected, "nonfinite strength rejected");
        std::cout << "PASS: hotword continuation, blank, selection, parsing and disabled policy\n";
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
