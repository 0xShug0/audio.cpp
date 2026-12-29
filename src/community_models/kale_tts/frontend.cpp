#include "engine/community_models/kale_tts/frontend.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/io/text.h"
#include "engine/framework/text/preparation.h"

#include <algorithm>
#include <string_view>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace engine::models::kale_tts {
namespace {

constexpr audio::EspeakOptions kWordIpa{{}, audio::EspeakIpa::Plain, false};
constexpr int32_t kSpaceId = 16;

// Technical terms are case-sensitive text substitutions before pronunciation.
void read_terms(const std::string & text, std::unordered_map<std::string, std::string> & out) {
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;
        std::string key = line.substr(0, tab);
        std::string value = line.substr(tab + 1);
        while (!value.empty() && (value.back() == '\r' || value.back() == ' ')) value.pop_back();
        if (key.empty() || value.empty() || key.find('#') != std::string::npos) continue;
        out[key] = value;
    }
}

bool is_word_char(char32_t c) {
    if (c < 128) return text::is_ascii_alnum(c);
    return text::is_unicode_letter(c) || text::is_unicode_number(c) || text::is_unicode_mark(c);
}

// Spoken forms from the release frontend, then exact whole-word technical terms.
std::string apply_terms(const std::string & input, const std::unordered_map<std::string, std::string> & terms) {
    namespace prep = text::normalization;
    // Kale replaces emoji with word boundaries before both G2P and Ettin.
    static const std::vector<text::CodepointReplacement> separators{
        {{0x1F000, 0x1FAFF}, " "}, {{0x2600, 0x27BF}, " "}, {{0x2190, 0x21FF}, " "},
        {{0x2B00, 0x2BFF}, " "}, {{0xFE0F, 0xFE0F}, " "}, {{0x200D, 0x200D}, " "},
        {{0x20E3, 0x20E3}, " "}, {{0xFEFF, 0xFEFF}, " "}};
    auto text = prep::prepare_text(text::replace_codepoints(input, separators),
        {prep::UnicodeForm::Preserve, prep::Whitespace::Collapse, prep::LetterCase::Preserve, prep::Quotes::Ascii});
    // Match the release dizione abbreviation rule: capitalized Dr before a
    // capitalized name is Doctor. A trailing address abbreviation remains Drive.
    for (size_t at = 0; at + 2 <= text.size(); ++at) {
        if (text.compare(at, 2, "Dr") != 0) continue;
        if (at && is_word_char(text::last_codepoint(std::string_view(text).substr(0, at)))) continue;
        size_t end = at + 2;
        if (end < text.size() && text[end] == '.') ++end;
        if (end == at + 2 && end < text.size() && is_word_char(text::first_codepoint(std::string_view(text).substr(end)))) continue;
        size_t next = end;
        while (next < text.size() && text[next] == ' ') ++next;
        if ((next < text.size() && text::ascii_upper.contains(text[next])) ||
            (next == text.size() && end > at + 2)) {
            text.replace(at, end - at, next == end && next < text.size() ? "Doctor " : "Doctor");
            at += 5;
        }
    }
    if (terms.empty()) return text;
    std::vector<std::pair<std::string, std::string>> sorted(terms.begin(), terms.end());
    std::sort(sorted.begin(), sorted.end(), [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        bool done = false;
        for (const auto & [written, spoken] : sorted) {
            if (written.front() != text[i] || text.compare(i, written.size(), written) != 0) continue;
            const bool start = i == 0 || !is_word_char(text::last_codepoint(std::string_view(text).substr(0, i)));
            if (written[0] != '.' && !start) continue;
            const size_t end = i + written.size();
            if (end < text.size() && is_word_char(text::first_codepoint(std::string_view(text).substr(end)))) continue;
            out += (written[0] == '.' && !start) ? " " + spoken : spoken;
            i = end;
            done = true;
            break;
        }
        if (!done) out += text[i++];
    }
    return out;
}

const std::set<std::string> & abbreviations() {
    static const std::set<std::string> value = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "no", "inc", "ltd", "co", "e.g", "i.e"};
    return value;
}

std::vector<std::string> split_sentences(const std::string & text) {
    std::vector<std::string> out;
    size_t begin = 0;
    for (size_t i = 0; i + 1 < text.size(); ++i) {
        const char c = text[i];
        if ((c != '.' && c != '!' && c != '?') || text[i + 1] != ' ') continue;
        if (c == '.') {
            size_t w = i;
            while (w > begin && text::is_ascii_alnum(text[w - 1])) --w;
            if (w == begin || !is_word_char(text::last_codepoint(std::string_view(text).substr(0, w)))) {
                const auto last = io::lowercase_ascii(std::string_view(text).substr(w, i - w));
                if (abbreviations().count(last) || (last.size() == 1 && text::is_ascii_alpha(last[0]))) continue;
            }
        }
        out.push_back(text.substr(begin, i + 1 - begin));
        begin = i + 2;
    }
    if (begin < text.size()) out.push_back(text.substr(begin));
    return out;
}

}  // namespace

std::vector<std::string> kokoro_native(const std::vector<std::string> & chars, bool british) {
    static const std::set<std::string> vowels = [] {
        std::set<std::string> v;
        for (const auto & c : engine::text::split_codepoints("aeiouɑɐɒæəɘɚɛɜɝɞɪɨʊʉʌɔøœɤɯʏyAIWOYᵊᵻ")) v.insert(c);
        return v;
    }();
    std::vector<std::pair<std::string, std::string>> pairs = {{"eɪ", "A"}, {"aɪ", "I"}, {"aʊ", "W"}, {"ɔɪ", "Y"}, {"tʃ", "ʧ"}, {"dʒ", "ʤ"}};
    pairs.emplace_back(british ? std::make_pair(std::string("əʊ"), std::string("Q")) : std::make_pair(std::string("oʊ"), std::string("O")));
    std::vector<std::string> out;
    for (size_t i = 0; i < chars.size();) {
        if (i + 1 < chars.size()) {
            const std::string two = chars[i] + chars[i + 1];
            const auto found = std::find_if(pairs.begin(), pairs.end(), [&](const auto & p) { return p.first == two; });
            if (found != pairs.end()) {
                out.push_back(found->second);
                i += 2;
                continue;
            }
        }
        const std::string & c = chars[i++];
        if (british) {
            out.push_back(c);
            continue;
        }
        if (c == "ː") continue;
        if (c == "ɚ") {
            out.insert(out.end(), {"ə", "ɹ"});
        } else if (c == "ɝ") {
            out.insert(out.end(), {"ɜ", "ɹ"});
        } else if (c == "ɾ") {
            out.push_back("T");
        } else {
            out.push_back(c);
        }
    }
    static const std::set<std::string> ends = {" ", ".", ",", "!", "?", ";", ":"};
    for (size_t k = 1; k + 1 < out.size(); ++k) {
        if (out[k] == "ə" && (out[k + 1] == "l" || out[k + 1] == "n" || out[k + 1] == "m") && (k + 2 == out.size() || ends.count(out[k + 2])) &&
            !vowels.count(out[k - 1]) && out[k - 1] != "ˈ" && out[k - 1] != "ˌ" && out[k - 1] != " ") {
            out[k] = "ᵊ";
        }
    }
    return out;
}

KaleFrontend::KaleFrontend(const KaleAssets & assets, std::filesystem::path espeak_library, std::filesystem::path espeak_data)
    : assets_(assets) {
    const auto & r = assets.resources;
    const auto load = [&](const std::string & prefix) {
        using Config = text::LexiconConfig;
        return text::PronunciationLexicon({text::LexiconFormat::IpaTsv, Config::Inflection::PossessiveBySound,
            Config::Keys::AsciiLower}, {r.read_text(prefix + "lexicon"), r.read_text(prefix + "override")});
    };
    words_us_ = load("words_");
    if (r.has_file("words_gb_lexicon")) words_gb_ = load("words_gb_");
    read_terms(r.read_text("words_terms"), terms_);
    if (assets.config.ettin) {
        ettin_ = std::make_unique<EttinTokenizer>(r.read_text("ettin_tokenizer"));
    }
    // eSpeak-ng reads only what the word lists don't have (numbers, rare words); load it when first needed.
    espeak_library_ = std::move(espeak_library);
    espeak_data_ = std::move(espeak_data);
}

KaleFrontend::~KaleFrontend() = default;

std::string KaleFrontend::fallback_ipa(const std::string & word, bool british) const {
    auto & espeak = british ? espeak_gb_ : espeak_us_;
    if (!espeak) {
        espeak = std::make_unique<engine::audio::EspeakPhonemizer>(espeak_library_, espeak_data_,
                                                                   british ? std::vector<std::string>{"en-gb", "en"} : std::vector<std::string>{"en-us"});
    }
    return espeak->phonemize(word, kWordIpa);
}

std::vector<int32_t> KaleFrontend::ids(const std::string & ipa, bool british) const {
    auto chars = text::split_codepoints(ipa);
    chars.erase(std::remove_if(chars.begin(), chars.end(), [&](const auto & c) {
        return !assets_.config.vocab.count(c) && c != "ɚ" && c != "ɝ" && c != "ɾ" && c != "ː";
    }), chars.end());
    if (assets_.config.kokoro_native) chars = kokoro_native(chars, british);
    std::vector<int32_t> out;
    out.reserve(chars.size());
    for (const auto & c : chars) {
        if (const auto found = assets_.config.vocab.find(c); found != assets_.config.vocab.end()) out.push_back(found->second);
    }
    return out;
}

std::vector<KaleFrontend::Sentence> KaleFrontend::sentences(const std::string & text, const std::string & accent) const {
    const bool british = accent == "en-gb";
    std::vector<Sentence> out;
    for (const std::string & raw : split_sentences(apply_terms(text, terms_))) {
        Sentence sentence;
        const auto & lexicon = british && words_gb_ ? *words_gb_ : words_us_;
        for (auto & word : lexicon.resolve(raw)) {
            if (word.kind == text::PronunciationSpan::Kind::Unresolved)
                word.value = fallback_ipa(word.value, british);
            word.value += word.punctuation;
            auto phones = ids(word.value, british);
            if (phones.empty()) continue;
            if (!sentence.text.empty()) sentence.text += ' ';
            sentence.text.append(raw, word.begin, word.end - word.begin);
            sentence.word_ids.push_back(std::move(phones));
        }
        for (size_t w = 0; w < sentence.word_ids.size(); ++w) {
            if (w) sentence.ids.push_back(kSpaceId);
            sentence.ids.insert(sentence.ids.end(), sentence.word_ids[w].begin(), sentence.word_ids[w].end());
        }
        if (!sentence.ids.empty()) out.push_back(std::move(sentence));
    }
    return out;
}

std::vector<std::string> KaleFrontend::sentence_texts(const std::string & text) const {
    return split_sentences(apply_terms(text, terms_));
}

std::vector<int32_t> KaleFrontend::phoneme_ids(const std::string & phonemes) const {
    std::vector<int32_t> out;
    for (const auto & c : engine::text::split_codepoints(phonemes)) {
        const auto found = assets_.config.vocab.find(c);
        if (found == assets_.config.vocab.end()) {
            throw std::runtime_error("kale-tts: phoneme '" + c + "' is not in the model's symbols (use Kokoro's own symbols)");
        }
        out.push_back(found->second);
    }
    return out;
}

}  // namespace engine::models::kale_tts
