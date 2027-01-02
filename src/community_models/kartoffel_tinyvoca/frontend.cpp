#include "engine/community_models/kartoffel_tinyvoca/frontend.h"
#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/preparation.h"
#include <array>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace engine::community_models::kartoffel_tinyvoca {
namespace {

// Exact 73-symbol inventory from tiny_voca/text.py (SYMBOLS)
constexpr std::array<std::string_view, 73> kSymbols = {
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>",
    ",", ".", "?", "!", ";", ":", "\"", "'", "(", ")", "—", "…",
    "p", "b", "t", "d", "k", "ɡ",
    "f", "v", "s", "z", "ʃ", "ʒ", "ç", "x", "h",
    "pf", "ts", "tʃ", "dʒ",
    "m", "n", "ŋ",
    "l", "ʁ", "j", "w",
    "a", "ɛ", "ɪ", "ɔ", "ʊ", "ʏ", "œ",
    "aː", "eː", "ɛː", "iː", "oː", "uː", "yː", "øː",
    "e", "i", "o", "u", "y", "ø",
    "ə", "ɐ",
    "aɪ", "aʊ", "ɔɪ",
    "ɑ̃", "ɛ̃", "ɔ̃", "œ̃"
};

const std::unordered_map<std::string_view, int32_t> & symbol_to_id() {
    static const auto * map = []() {
        auto * m = new std::unordered_map<std::string_view, int32_t>();
        for (size_t i = 0; i < kSymbols.size(); ++i) {
            m->emplace(kSymbols[i], static_cast<int32_t>(i));
        }
        return m;
    }();
    return *map;
}

const std::unordered_map<std::string_view, std::vector<std::string_view>> & fallback_map() {
    static const auto * map = new std::unordered_map<std::string_view, std::vector<std::string_view>>{
        {"r", {"ʁ"}}, {"ɾ", {"ʁ"}}, {"ʀ", {"ʁ"}}, {"ɹ", {"ʁ"}}, {"ɻ", {"ʁ"}},
        {"ɑː", {"aː"}}, {"ɑ", {"a"}}, {"æ", {"ɛ"}}, {"ʌ", {"a"}}, {"ɒ", {"ɔ"}},
        {"ɜ", {"ɐ"}}, {"ɜː", {"øː"}}, {"ɚ", {"ɐ"}}, {"ɔø", {"ɔɪ"}}, {"ɔʏ", {"ɔɪ"}},
        {"eɪ", {"eː"}}, {"oʊ", {"oː"}}, {"ɔː", {"oː"}}, {"θ", {"s"}}, {"ð", {"z"}},
        {"χ", {"x"}}, {"n̩", {"ə", "n"}}, {"l̩", {"ə", "l"}}, {"m̩", {"ə", "m"}}
    };
    return *map;
}

} // namespace

bool is_phone_token(int32_t token_id) {
    // <unk> is 4, phones are 17..72
    return token_id == 4 || (token_id >= 17 && token_id < 73);
}

PhonemizedInput phonemize_german(const std::string & text) {
    const auto prepared = text::normalization::prepare_text(text);
    if (prepared.empty()) {
        throw std::invalid_argument("kartoffel_tinyvoca: empty text input");
    }

    audio::EspeakPhonemizer phonemizer({}, {}, {"de"});
    audio::EspeakOptions opts;
    const std::string ipa = phonemizer.phonemize(prepared, opts);

    const auto & s2id = symbol_to_id();
    const auto & fb = fallback_map();

    PhonemizedInput out;
    out.ids.push_back(1);    // <bos>
    out.stress.push_back(0);

    int32_t current_stress = 0;
    size_t i = 0;
    while (i < ipa.size()) {
        // Check whitespace -> <sp>
        if (ipa[i] == ' ' || ipa[i] == '\t' || ipa[i] == '\n' || ipa[i] == '_') {
            if (out.ids.back() != 3 && out.ids.back() != 1) {
                out.ids.push_back(3); // <sp>
                out.stress.push_back(0);
            }
            current_stress = 0;
            ++i;
            continue;
        }
        // Check primary stress ˈ (U+02C8: \xCB\x88) and secondary stress ˌ (U+02CC: \xCB\x8C)
        if (i + 1 < ipa.size() && static_cast<unsigned char>(ipa[i]) == 0xCB) {
            if (static_cast<unsigned char>(ipa[i + 1]) == 0x88) {
                current_stress = 1;
                i += 2;
                continue;
            }
            if (static_cast<unsigned char>(ipa[i + 1]) == 0x8C) {
                current_stress = 2;
                i += 2;
                continue;
            }
        }
        // Greedy longest match (up to 6 bytes for multi-byte IPA + length mark ː)
        bool matched = false;
        for (size_t len = std::min<size_t>(6, ipa.size() - i); len >= 1; --len) {
            std::string_view sub(ipa.data() + i, len);
            if (auto it = s2id.find(sub); it != s2id.end()) {
                out.ids.push_back(it->second);
                out.stress.push_back(current_stress);
                current_stress = 0;
                i += len;
                matched = true;
                break;
            }
            if (auto fit = fb.find(sub); fit != fb.end()) {
                for (auto sym : fit->second) {
                    out.ids.push_back(s2id.at(sym));
                    out.stress.push_back(current_stress);
                    current_stress = 0;
                }
                i += len;
                matched = true;
                break;
            }
        }
        if (!matched) {
            // Advance one UTF-8 codepoint
            unsigned char c = static_cast<unsigned char>(ipa[i]);
            size_t adv = 1;
            if ((c & 0xE0) == 0xC0) adv = 2;
            else if ((c & 0xF0) == 0xE0) adv = 3;
            else if ((c & 0xF8) == 0xF0) adv = 4;
            i += std::min(adv, ipa.size() - i);
        }
    }

    out.ids.push_back(2);    // <eos>
    out.stress.push_back(0);
    return out;
}

} // namespace engine::community_models::kartoffel_tinyvoca
