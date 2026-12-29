#include "engine/community_models/pokka_tts/frontend.h"

#include "engine/framework/io/json.h"
#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/tokenizers/llama_bpe.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace engine::community_models::pokka_tts {
namespace {

namespace tn = text::normalization;

// One code point at text[pos]; a malformed byte stands for itself, as in upstream's
// byte-level scanner, so split_latin_items never throws.
char32_t code_point_at(std::string_view text, size_t pos, size_t & width) {
    char32_t cp = 0;
    width = text::try_decode_first(text.substr(pos), cp);
    if (width == 0) {
        width = 1;
        cp = static_cast<unsigned char>(text[pos]);
    }
    return cp;
}

// The regex letter class L: A-Za-zÀ-ÖØ-öø-ÿ.
bool is_latin_letter(char32_t c) {
    return text::is_ascii_alpha(c) || (c >= 0xC0 && c <= 0xD6) || (c >= 0xD8 && c <= 0xF6) || (c >= 0xF8 && c <= 0xFF);
}

// Upstream checks char::is_alphabetic on the first character before a lexicon
// lookup. Letter categories decide the same tokens: other alphabetic characters
// never start a lexicon entry, so they stay literal either way.
bool starts_alphabetic(std::string_view text) {
    char32_t cp = 0;
    return text::try_decode_first(text, cp) != 0 && text::is_unicode_letter(cp);
}

// Rust's str::to_lowercase for lexicon keys: simple per-character lowercase.
std::string lowercase(std::string_view text) {
    return tn::prepare_text(text, {tn::UnicodeForm::Preserve, tn::Whitespace::Preserve, tn::LetterCase::Lower});
}

bool ends_with(std::string_view text, std::string_view suffix) {
    return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

// Inline pronunciation `[word](/ipa/)`: returns {word, ipa} or empty views.
std::pair<std::string_view, std::string_view> split_inline_override(std::string_view item) {
    if (item.size() < 6 || item.front() != '[' || !ends_with(item, "/)")) return {};
    const auto rest = item.substr(1, item.size() - 3);
    const auto split = rest.rfind("](/");
    if (split == std::string_view::npos) return {};
    const auto word = rest.substr(0, split);
    const auto ipa = rest.substr(split + 3);
    if (word.empty() || ipa.empty() || word.find_first_of("[]") != std::string_view::npos ||
        ipa.find('/') != std::string_view::npos) {
        return {};
    }
    return {word, ipa};
}

// Upstream en_possessive_suffix: the 's sound after the stem's last phoneme.
const char * possessive_suffix(std::string_view ipa) {
    if (ipa.empty()) return "z";
    switch (text::last_codepoint(ipa)) {
        case U's': case U'z': case U'ʃ': case U'ʒ': case U'ʧ': case U'ʤ': return "ɪz";
        case U'p': case U't': case U'k': case U'f': case U'θ': return "s";
        default: return "z";
    }
}

// Literal text waiting to be BPE-encoded, with upstream's rule for a trailing space before phonemes.
class LiteralBuffer {
public:
    explicit LiteralBuffer(const EnglishFrontend & frontend) : frontend_(frontend) {}
    void push(std::string_view text) { buffer_.append(text); }
    void flush(std::vector<int32_t> & out) {
        if (buffer_.empty()) return;
        const auto ids = frontend_.encode_literal(buffer_);
        out.insert(out.end(), ids.begin(), ids.end());
        buffer_.clear();
    }
    void emit_phonemes(const std::vector<int32_t> & phonemes, const std::vector<int32_t> & space, std::vector<int32_t> & out) {
        if (buffer_ == " ") {
            buffer_.clear();
            out.insert(out.end(), space.begin(), space.end());
        } else if (!buffer_.empty() && buffer_.back() == ' ') {
            buffer_.pop_back();
            flush(out);
            out.insert(out.end(), space.begin(), space.end());
        } else {
            flush(out);
        }
        out.insert(out.end(), phonemes.begin(), phonemes.end());
    }

private:
    const EnglishFrontend & frontend_;
    std::string buffer_;
};

}  // namespace

std::vector<std::string_view> split_latin_items(std::string_view text) {
    std::vector<std::string_view> items;
    size_t pos = 0;
    const auto at = [&](size_t index, size_t & width) { return code_point_at(text, index, width); };
    while (pos < text.size()) {
        size_t length = 0;
        const char32_t c = at(pos, length);
        size_t end = 0;
        // 1. \[[^\[\]]+\]\(/[^/]+/\)
        if (c == U'[') {
            size_t i = pos + 1;
            while (i < text.size() && text[i] != '[' && text[i] != ']') ++i;
            if (i > pos + 1 && i + 2 < text.size() && text.compare(i, 3, "](/") == 0) {
                size_t j = i + 3;
                while (j < text.size() && text[j] != '/') ++j;
                if (j > i + 3 && j + 1 < text.size() && text[j + 1] == ')') end = j + 2;
            }
        }
        // 2. <[^>\s]{1,32}>
        if (end == 0 && c == U'<') {
            size_t i = pos + 1;
            int count = 0;
            while (i < text.size() && count < 32) {
                size_t l = 0;
                const char32_t d = at(i, l);
                if (d == U'>' || text::is_unicode_whitespace(d)) break;
                i += l;
                ++count;
            }
            if (count >= 1 && i < text.size() && text[i] == '>') end = i + 1;
        }
        // 3. [L]+(?:['-][L]+)*
        if (end == 0 && is_latin_letter(c)) {
            size_t i = pos;
            size_t l = 0;
            while (i < text.size() && is_latin_letter(at(i, l))) i += l;
            while (i + 1 < text.size() && (text[i] == '\'' || text[i] == '-')) {
                size_t j = i + 1;
                if (!is_latin_letter(at(j, l))) break;
                while (j < text.size() && is_latin_letter(at(j, l))) j += l;
                i = j;
            }
            end = i;
        }
        // 4. [^L\[<]+
        if (end == 0 && !is_latin_letter(c) && c != U'[' && c != U'<') {
            size_t i = pos;
            size_t l = 0;
            while (i < text.size()) {
                const char32_t d = at(i, l);
                if (is_latin_letter(d) || d == U'[' || d == U'<') break;
                i += l;
            }
            end = i;
        }
        // 5. any single character
        if (end == 0) end = pos + length;
        items.push_back(text.substr(pos, end - pos));
        pos = end;
    }
    return items;
}

// Stage 1: dictionary loading.

EnglishLexicon EnglishLexicon::parse(const io::json::Value & root) {
    EnglishLexicon out;
    for (const auto & [word, value] : root.as_object()) {
        if (value.is_string()) {
            if (word.find(' ') != std::string::npos) out.phrases[lowercase(word)] = value.as_string();
            out.ipa.emplace(word, value.as_string());
        } else if (value.is_object()) {
            bool valid = true;
            for (const auto & [tag, reading] : value.as_object()) valid = valid && (reading.is_string() || reading.is_null());
            if (valid) out.heteronyms.insert(word);
        }
    }
    if (out.ipa.empty()) throw std::runtime_error("pokka_tts lexicon is empty");
    return out;
}

EnglishLexicon EnglishLexicon::load(const std::filesystem::path & path) {
    try {
        return parse(io::json::parse_file(path));
    } catch (const std::exception & error) {
        throw std::runtime_error(std::string(error.what()) + ": " + path.string());
    }
}

// Stage 2: lexical resolution.

std::optional<std::string> EnglishLexicon::lookup(std::string_view word) const {
    std::string stem(word);
    std::string low = lowercase(word);
    std::vector<std::string_view> suffixes;
    std::optional<std::string> found;
    bool heteronym = false;
    while (true) {
        if (const auto hit = ipa.find(stem); hit != ipa.end()) {
            found = hit->second;
        } else if (heteronyms.count(stem) != 0) {
            heteronym = true;
        } else if (low != stem) {
            if (const auto hit_low = ipa.find(low); hit_low != ipa.end()) found = hit_low->second;
            else heteronym = heteronyms.count(low) != 0;
        }
        if (found || heteronym) break;
        std::string_view suffix;
        for (const std::string_view candidate : {"'s", "'ll", "'d", "'ve"}) {
            if (ends_with(low, candidate) && stem.size() > candidate.size()) {
                suffix = candidate;
                break;
            }
        }
        if (suffix.empty()) break;
        stem.resize(stem.size() - suffix.size());
        low.resize(low.size() - suffix.size());
        suffixes.push_back(suffix);
    }
    if (heteronym) return std::nullopt;
    if (!found) {
        // Hyphenated compound: every part must resolve.
        if (stem.find('-') == std::string::npos) return std::nullopt;
        std::string joined;
        size_t start = 0;
        while (true) {
            const auto dash = stem.find('-', start);
            const auto part = std::string_view(stem).substr(start, dash == std::string::npos ? std::string::npos : dash - start);
            const auto part_ipa = part.empty() ? std::nullopt : lookup(part);
            if (!part_ipa) return std::nullopt;
            joined += (joined.empty() ? "" : " ") + *part_ipa;
            if (dash == std::string::npos) break;
            start = dash + 1;
        }
        found = std::move(joined);
    }
    for (auto it = suffixes.rbegin(); it != suffixes.rend(); ++it) {
        if (*it == "'s") *found += possessive_suffix(*found);
        else if (*it == "'ll") *found += "l";
        else if (*it == "'d") *found += "d";
        else *found += "v";
    }
    return found;
}

std::vector<EnglishPiece> resolve_english(std::string_view normalized, const EnglishLexicon & lexicon,
                                          const EnglishPhones & phones) {
    std::vector<EnglishPiece> pieces;
    const auto literal = [&](std::string_view text) {
        if (!pieces.empty() && pieces.back().kind == EnglishPiece::Kind::Literal) pieces.back().text.append(text);
        else pieces.push_back({EnglishPiece::Kind::Literal, std::string(text)});
    };
    const auto items = split_latin_items(normalized);
    const size_t n = items.size();
    for (size_t i = 0; i < n;) {
        const auto item = items[i];
        if (const auto [word, raw_ipa] = split_inline_override(item); !word.empty()) {
            // An override whose IPA has no tokens falls back to its literal word.
            if (auto ipa = phones.canonicalize(raw_ipa)) pieces.push_back({EnglishPiece::Kind::Phonemes, std::move(*ipa)});
            else literal(word);
            ++i;
            continue;
        }
        if (!starts_alphabetic(item)) {
            literal(item);
            ++i;
            continue;
        }
        // Multi-word idioms: three words, then two, separated by single spaces.
        bool matched = false;
        for (const size_t words : {size_t{3}, size_t{2}}) {
            const size_t end = i + 2 * words - 1;
            if (end > n) continue;
            bool shape = true;
            std::string phrase;
            for (size_t j = i; j < end; ++j) {
                const bool gap = (j - i) % 2 == 1;
                shape = shape && (gap ? items[j] == " " : starts_alphabetic(items[j]));
                phrase.append(items[j]);
            }
            if (!shape) continue;
            if (const auto hit = lexicon.phrases.find(lowercase(phrase)); hit != lexicon.phrases.end()) {
                pieces.push_back({EnglishPiece::Kind::Phonemes, hit->second});
                i = end;
                matched = true;
                break;
            }
        }
        if (matched) continue;
        if (auto ipa = lexicon.lookup(item)) pieces.push_back({EnglishPiece::Kind::Phonemes, std::move(*ipa)});
        else literal(item);
        ++i;
    }
    return pieces;
}

// Stage 3: phoneme conversion.

EnglishPhones::EnglishPhones(const std::unordered_map<std::string, int32_t> & tokens) {
    for (const auto & [token, id] : tokens) {
        // "<en:X>" with one code point X.
        if (token.size() < 6 || token.compare(0, 4, "<en:") != 0 || token.back() != '>') continue;
        const auto symbol = std::string_view(token).substr(4, token.size() - 5);
        char32_t c = 0;
        if (text::try_decode_first(symbol, c) == symbol.size()) ids_[c] = id;
    }
    if (ids_.empty()) throw std::runtime_error("pokka_tts has no <en:X> phoneme tokens");
}

std::vector<int32_t> EnglishPhones::ids(std::string_view ipa, const std::vector<int32_t> & space) const {
    std::vector<int32_t> out;
    for (const char32_t c : text::utf8_to_utf32(ipa)) {
        if (c == U' ') {
            out.insert(out.end(), space.begin(), space.end());
        } else if (const auto found = ids_.find(c); found != ids_.end()) {
            out.push_back(found->second);
        }
    }
    return out;
}

std::optional<std::string> EnglishPhones::canonicalize(std::string_view raw) const {
    std::string trimmed(raw);
    const auto first = trimmed.find_first_not_of(" \t\r\n");
    const auto last = trimmed.find_last_not_of(" \t\r\n");
    trimmed = first == std::string::npos ? std::string{} : trimmed.substr(first, last - first + 1);
    while (!trimmed.empty() && (trimmed.front() == '/' || trimmed.front() == '[' || trimmed.front() == ']'))
        trimmed.erase(trimmed.begin());
    while (!trimmed.empty() && (trimmed.back() == '/' || trimmed.back() == '[' || trimmed.back() == ']'))
        trimmed.pop_back();
    trimmed.erase(std::remove_if(trimmed.begin(), trimmed.end(), [](char c) { return c == '.' || c == ' '; }),
                  trimmed.end());
    if (trimmed.empty()) return std::nullopt;
    // Diphthongs and affricates to misaki's single symbols, in upstream's order.
    static const std::array<std::pair<std::string_view, std::string_view>, 14> kSequences = {{
        {"tʃ", "ʧ"}, {"t\u0361ʃ", "ʧ"}, {"dʒ", "ʤ"}, {"d\u0361ʒ", "ʤ"}, {"eɪ", "A"}, {"aɪ", "I"}, {"oʊ", "O"},
        {"əʊ", "Q"}, {"aʊ", "W"}, {"ɔɪ", "Y"}, {"ɜr", "ɜɹ"}, {"ɜɹ", "ɜɹ"}, {"ɝ", "ɜɹ"}, {"ɚ", "əɹ"},
    }};
    for (const auto & [from, to] : kSequences) {
        for (size_t pos = trimmed.find(from); pos != std::string::npos; pos = trimmed.find(from, pos + to.size()))
            trimmed.replace(pos, from.size(), to);
    }
    // Then single symbols.
    static const std::vector<text::CodepointReplacement> kSymbols = [] {
        std::vector<text::CodepointReplacement> rules;
        for (const auto & [from, to] : std::initializer_list<std::pair<char32_t, std::u32string_view>>{
                 {U'r', U"ɹ"}, {U'g', U"ɡ"}, {U'ɫ', U"l"}, {U'ɨ', U"ᵻ"}, {U'e', U"ɛ"}, {U'o', U"ɔ"},
                 {U'ɐ', U"ʌ"}, {U'ʉ', U"u"}, {U'ɵ', U"ə"}}) {
            rules.emplace_back(text::CodepointRange{from, from}, text::utf32_to_utf8(to));
        }
        return rules;
    }();
    auto out = text::replace_codepoints(trimmed, kSymbols);
    for (const char32_t c : text::utf8_to_utf32(out)) {
        if (!contains(c)) return std::nullopt;
    }
    return out;
}

// Stage 4: token emission.

EnglishFrontend::EnglishFrontend(const PokkaAssets & assets)
    : us_(EnglishLexicon::load(assets.resources.require_file("lexicon_en_us"))),
      gb_(EnglishLexicon::load(assets.resources.require_file("lexicon_en_gb"))),
      phones_(assets.en_phone_tokens),
      lang_token_(assets.lang_en_token),
      variety_tokens_(assets.variety_tokens) {
    tokenizers::LlamaBpeTokenizerSpec spec;
    spec.tokenizer_json_path = assets.resources.require_file("tokenizer");
    spec.pre_type = tokenizers::LlamaBpePreTokenizer::Gpt2;
    tokenizer_ = tokenizers::load_llama_bpe_tokenizer(spec);
    space_ids_ = encode_literal(" ");
}

EnglishFrontend::~EnglishFrontend() = default;

std::string EnglishFrontend::normalize(std::string_view text) const {
    static const tn::Frontend frontend(tn::english());
    return tn::normalize_unicode(frontend.normalize(tn::normalize_unicode(text, tn::UnicodeForm::NFC)),
                                   tn::UnicodeForm::NFC);
}

std::vector<int32_t> EnglishFrontend::encode_literal(std::string_view text) const {
    if (text.empty()) return {};
    return tokenizer_->encode(tn::normalize_unicode(text, tn::UnicodeForm::NFC), false);
}

std::vector<int32_t> EnglishFrontend::encode(std::string_view normalized, const std::string & variety) const {
    std::vector<int32_t> out{lang_token_};
    if (!variety.empty()) {
        if (const auto found = variety_tokens_.find(variety); found != variety_tokens_.end()) out.push_back(found->second);
    }
    if (normalized.empty()) return out;
    // Upstream reads the UK lexicon for en-GB and en-AU.
    const auto & lexicon = variety == "en-GB" || variety == "en-AU" ? gb_ : us_;
    LiteralBuffer literal(*this);
    for (const auto & piece : resolve_english(normalized, lexicon, phones_)) {
        if (piece.kind == EnglishPiece::Kind::Literal) literal.push(piece.text);
        else literal.emit_phonemes(phones_.ids(piece.text, space_ids_), space_ids_, out);
    }
    literal.flush(out);
    return out;
}

}  // namespace engine::community_models::pokka_tts
