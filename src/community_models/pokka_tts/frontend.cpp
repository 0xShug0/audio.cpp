#include "engine/community_models/pokka_tts/frontend.h"

#include "engine/framework/io/json.h"
#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/tokenizers/llama_bpe.h"

#include <utf8proc.h>

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <utility>

namespace engine::community_models::pokka_tts {
namespace {

namespace tn = text::normalization;

// One UTF-8 code point at text[pos]; invalid bytes decode as themselves.
char32_t decode_at(std::string_view text, size_t pos, size_t & length) {
    const auto byte = static_cast<unsigned char>(text[pos]);
    int extra = byte < 0x80 ? 0 : (byte >> 5) == 0x6 ? 1 : (byte >> 4) == 0xE ? 2 : (byte >> 3) == 0x1E ? 3 : -1;
    if (extra < 0 || pos + static_cast<size_t>(extra) >= text.size() + (extra == 0 ? 1 : 0)) {
        length = 1;
        return byte;
    }
    char32_t cp = extra == 0 ? byte : byte & (0x3F >> extra);
    for (int i = 1; i <= extra; ++i) {
        const auto next = static_cast<unsigned char>(text[pos + static_cast<size_t>(i)]);
        if ((next & 0xC0) != 0x80) {
            length = 1;
            return byte;
        }
        cp = (cp << 6) | (next & 0x3F);
    }
    length = static_cast<size_t>(extra) + 1;
    return cp;
}

bool is_latin_letter(char32_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0xC0 && c <= 0xD6) ||
           (c >= 0xD8 && c <= 0xF6) || (c >= 0xF8 && c <= 0xFF);
}

// Rust's char::is_whitespace (Unicode White_Space).
bool is_space(char32_t c) {
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// Rust's char::is_alphabetic, approximated by the letter and letter-number categories.
bool is_alphabetic(char32_t c) {
    switch (utf8proc_category(static_cast<utf8proc_int32_t>(c))) {
        case UTF8PROC_CATEGORY_LU: case UTF8PROC_CATEGORY_LL: case UTF8PROC_CATEGORY_LT:
        case UTF8PROC_CATEGORY_LM: case UTF8PROC_CATEGORY_LO: case UTF8PROC_CATEGORY_NL:
            return true;
        default:
            return false;
    }
}

bool starts_alphabetic(std::string_view text) {
    if (text.empty()) return false;
    size_t length = 0;
    return is_alphabetic(decode_at(text, 0, length));
}

std::string lowercase(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (size_t pos = 0; pos < text.size();) {
        size_t length = 0;
        const auto cp = decode_at(text, pos, length);
        utf8proc_uint8_t buffer[4];
        const auto written = utf8proc_encode_char(utf8proc_tolower(static_cast<utf8proc_int32_t>(cp)), buffer);
        out.append(reinterpret_cast<const char *>(buffer), static_cast<size_t>(written));
        pos += length;
    }
    return out;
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
    size_t pos = 0, length = 0;
    char32_t last = 0;
    while (pos < ipa.size()) {
        last = decode_at(ipa, pos, length);
        pos += length;
    }
    switch (last) {
        case U's': case U'z': case U'ʃ': case U'ʒ': case U'ʧ': case U'ʤ': return "ɪz";
        case U'p': case U't': case U'k': case U'f': case U'θ': return "s";
        default: return "z";
    }
}

// Upstream canonicalize_en_ipa for inline overrides: standard IPA or misaki shorthand.
std::optional<std::u32string> canonicalize_ipa(std::string_view raw, const std::unordered_map<char32_t, int32_t> & phones) {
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
    static const std::array<std::pair<std::string_view, std::string_view>, 14> kReplacements = {{
        {"tʃ", "ʧ"}, {"t\u0361ʃ", "ʧ"}, {"dʒ", "ʤ"}, {"d\u0361ʒ", "ʤ"}, {"eɪ", "A"}, {"aɪ", "I"}, {"oʊ", "O"},
        {"əʊ", "Q"}, {"aʊ", "W"}, {"ɔɪ", "Y"}, {"ɜr", "ɜɹ"}, {"ɜɹ", "ɜɹ"}, {"ɝ", "ɜɹ"}, {"ɚ", "əɹ"},
    }};
    for (const auto & [from, to] : kReplacements) {
        for (size_t pos = trimmed.find(from); pos != std::string::npos; pos = trimmed.find(from, pos + to.size()))
            trimmed.replace(pos, from.size(), to);
    }
    std::u32string out;
    for (size_t pos = 0; pos < trimmed.size();) {
        size_t length = 0;
        char32_t c = decode_at(trimmed, pos, length);
        pos += length;
        switch (c) {
            case U'r': c = U'ɹ'; break;
            case U'g': c = U'ɡ'; break;
            case U'ɫ': c = U'l'; break;
            case U'ɨ': c = U'ᵻ'; break;
            case U'e': c = U'ɛ'; break;
            case U'o': c = U'ɔ'; break;
            case U'ɐ': c = U'ʌ'; break;
            case U'ʉ': c = U'u'; break;
            case U'ɵ': c = U'ə'; break;
            default: break;
        }
        if (phones.find(c) == phones.end()) return std::nullopt;
        out.push_back(c);
    }
    return out;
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
    const auto at = [&](size_t index, size_t & length) { return decode_at(text, index, length); };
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
                if (d == U'>' || is_space(d)) break;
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

EnglishLexicon EnglishLexicon::load(const std::filesystem::path & path) {
    EnglishLexicon out;
    const auto root = io::json::parse_file(path);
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
    if (out.ipa.empty()) throw std::runtime_error("pokka_tts lexicon is empty: " + path.string());
    return out;
}

EnglishFrontend::EnglishFrontend(const PokkaAssets & assets)
    : us_(EnglishLexicon::load(assets.resources.require_file("lexicon_en_us"))),
      gb_(EnglishLexicon::load(assets.resources.require_file("lexicon_en_gb"))),
      lang_token_(assets.lang_en_token),
      variety_tokens_(assets.variety_tokens) {
    tokenizers::LlamaBpeTokenizerSpec spec;
    spec.tokenizer_json_path = assets.resources.require_file("tokenizer");
    spec.pre_type = tokenizers::LlamaBpePreTokenizer::Gpt2;
    tokenizer_ = tokenizers::load_llama_bpe_tokenizer(spec);
    for (const auto & [token, id] : assets.en_phone_tokens) {
        // "<en:X>" with one code point X.
        if (token.size() < 6 || token.compare(0, 4, "<en:") != 0 || token.back() != '>') continue;
        const auto symbol = std::string_view(token).substr(4, token.size() - 5);
        size_t length = 0;
        const char32_t c = decode_at(symbol, 0, length);
        if (length == symbol.size()) phones_[c] = id;
    }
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

std::vector<int32_t> EnglishFrontend::phoneme_ids(std::string_view ipa) const {
    std::vector<int32_t> ids;
    for (size_t pos = 0; pos < ipa.size();) {
        size_t length = 0;
        const char32_t c = decode_at(ipa, pos, length);
        pos += length;
        if (c == U' ') {
            ids.insert(ids.end(), space_ids_.begin(), space_ids_.end());
        } else if (const auto found = phones_.find(c); found != phones_.end()) {
            ids.push_back(found->second);
        }
    }
    return ids;
}

bool EnglishFrontend::lookup(std::string_view word, const EnglishLexicon & lexicon, std::string & ipa) const {
    // Upstream en_entry: exact, then lowercase; peel 's / 'll / 'd / 've and retry.
    std::string stem(word);
    std::string low = lowercase(word);
    std::vector<std::string_view> suffixes;
    bool found = false;
    bool heteronym = false;
    while (true) {
        if (const auto hit = lexicon.ipa.find(stem); hit != lexicon.ipa.end()) {
            ipa = hit->second;
            found = true;
        } else if (lexicon.heteronyms.count(stem) != 0) {
            heteronym = true;
        } else if (low != stem) {
            if (const auto hit_low = lexicon.ipa.find(low); hit_low != lexicon.ipa.end()) {
                ipa = hit_low->second;
                found = true;
            } else if (lexicon.heteronyms.count(low) != 0) {
                heteronym = true;
            }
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
    // A heteronym needs a POS tag; without the tagger upstream keeps the word literal.
    if (heteronym) return false;
    if (!found) {
        // Hyphenated compound: every part must resolve.
        if (stem.find('-') == std::string::npos) return false;
        std::string joined;
        size_t start = 0;
        while (true) {
            const auto dash = stem.find('-', start);
            const auto part = std::string_view(stem).substr(start, dash == std::string::npos ? std::string::npos : dash - start);
            std::string part_ipa;
            if (part.empty() || !lookup(part, lexicon, part_ipa)) return false;
            joined += (joined.empty() ? "" : " ") + part_ipa;
            if (dash == std::string::npos) break;
            start = dash + 1;
        }
        ipa = std::move(joined);
    }
    for (auto it = suffixes.rbegin(); it != suffixes.rend(); ++it) {
        if (*it == "'s") ipa += possessive_suffix(ipa);
        else if (*it == "'ll") ipa += "l";
        else if (*it == "'d") ipa += "d";
        else ipa += "v";
    }
    return true;
}

std::vector<int32_t> EnglishFrontend::encode(std::string_view normalized, const std::string & variety) const {
    std::vector<int32_t> out{lang_token_};
    if (!variety.empty()) {
        if (const auto found = variety_tokens_.find(variety); found != variety_tokens_.end()) out.push_back(found->second);
    }
    if (normalized.empty()) return out;
    // Upstream reads the UK lexicon for en-GB and en-AU.
    const auto & lexicon = variety == "en-GB" || variety == "en-AU" ? gb_ : us_;
    const auto items = split_latin_items(normalized);
    const size_t n = items.size();
    LiteralBuffer literal(*this);
    for (size_t i = 0; i < n;) {
        const auto item = items[i];
        if (const auto [word, raw_ipa] = split_inline_override(item); !word.empty()) {
            if (const auto ipa = canonicalize_ipa(raw_ipa, phones_)) {
                std::vector<int32_t> ids;
                for (const char32_t c : *ipa) ids.push_back(phones_.at(c));
                if (!ids.empty()) {
                    literal.emit_phonemes(ids, space_ids_, out);
                    ++i;
                    continue;
                }
            }
            literal.push(word);
            ++i;
            continue;
        }
        if (!starts_alphabetic(item)) {
            literal.push(item);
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
                literal.emit_phonemes(phoneme_ids(hit->second), space_ids_, out);
                i = end;
                matched = true;
                break;
            }
        }
        if (matched) continue;
        std::string ipa;
        if (lookup(item, lexicon, ipa)) {
            literal.emit_phonemes(phoneme_ids(ipa), space_ids_, out);
        } else {
            literal.push(item);
        }
        ++i;
    }
    literal.flush(out);
    return out;
}

}  // namespace engine::community_models::pokka_tts
