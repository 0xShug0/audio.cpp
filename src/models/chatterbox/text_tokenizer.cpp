#include "engine/models/chatterbox/text_tokenizer.h"

#include "engine/framework/text/japanese_kanji_reader.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/unicode_normalization.h"
#include "unicode.h"
#include "utf8proc.h"
#include "engine/framework/io/text.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace engine::models::chatterbox {
struct MergePairHash {
    size_t operator()(const std::pair<std::string, std::string> & value) const noexcept {
        return std::hash<std::string>{}(value.first) ^ (std::hash<std::string>{}(value.second) << 1U);
    }
};

// Chinese glyph -> the string the reference's ChineseCangjieConverter._cangjie_encode
// returns for it: its Cangjie code, then its rank among the glyphs sharing that code
// when the rank is not zero.
using CangjieTable = std::unordered_map<uint32_t, std::string>;

// Loaded on first use; see ChatterboxMultilingualTextResources.
template <typename T>
struct LazyTextResource {
    std::filesystem::path path;
    std::mutex mutex;
    std::shared_ptr<const T> value;
};

struct ChatterboxEnglishTokenizerModel {
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::pair<std::string, std::string>, int32_t, MergePairHash> merge_ranks;
    std::vector<std::string> special_tokens;
    int32_t unk_id = -1;
    int32_t start_id = -1;
    int32_t stop_id = -1;
    mutable LazyTextResource<CangjieTable> cangjie;
    mutable LazyTextResource<engine::text::IpadicKanjiReader> japanese;
};

namespace {

void append_utf8_codepoint(std::string & out, uint32_t codepoint) {
    if (codepoint <= 0x7FU) {
        out.push_back(static_cast<char>(codepoint));
        return;
    }
    if (codepoint <= 0x7FFU) {
        out.push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
        return;
    }
    if (codepoint <= 0xFFFFU) {
        out.push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
        return;
    }
    if (codepoint <= 0x10FFFFU) {
        out.push_back(static_cast<char>(0xF0U | (codepoint >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
        return;
    }
    throw std::runtime_error("invalid unicode codepoint in chatterbox tokenizer");
}

std::vector<std::string> split_utf8_codepoints(const std::string & text) {
    std::vector<std::string> parts;
    for (size_t pos = 0; pos < text.size();) {
        const unsigned char lead = static_cast<unsigned char>(text[pos]);
        size_t width = 1;
        if ((lead & 0x80U) == 0) {
            width = 1;
        } else if ((lead & 0xE0U) == 0xC0U) {
            width = 2;
        } else if ((lead & 0xF0U) == 0xE0U) {
            width = 3;
        } else if ((lead & 0xF8U) == 0xF0U) {
            width = 4;
        } else {
            throw std::runtime_error("invalid utf-8 byte sequence in text tokenizer");
        }
        if (pos + width > text.size()) {
            throw std::runtime_error("truncated utf-8 byte sequence in text tokenizer");
        }
        parts.emplace_back(text.substr(pos, width));
        pos += width;
    }
    return parts;
}

std::pair<uint32_t, size_t> read_utf8_codepoint_at(const std::string & text, size_t pos) {
    if (pos >= text.size()) {
        throw std::runtime_error("invalid utf-8 offset in chatterbox tokenizer");
    }
    const unsigned char lead = static_cast<unsigned char>(text[pos]);
    if ((lead & 0x80U) == 0) {
        return {lead, 1};
    }
    if ((lead & 0xE0U) == 0xC0U) {
        if (pos + 2 > text.size()) {
            throw std::runtime_error("truncated utf-8 text in chatterbox tokenizer");
        }
        return {((lead & 0x1FU) << 6U) | (static_cast<unsigned char>(text[pos + 1]) & 0x3FU), 2};
    }
    if ((lead & 0xF0U) == 0xE0U) {
        if (pos + 3 > text.size()) {
            throw std::runtime_error("truncated utf-8 text in chatterbox tokenizer");
        }
        return {
            ((lead & 0x0FU) << 12U) |
                ((static_cast<unsigned char>(text[pos + 1]) & 0x3FU) << 6U) |
                (static_cast<unsigned char>(text[pos + 2]) & 0x3FU),
            3};
    }
    if ((lead & 0xF8U) == 0xF0U) {
        if (pos + 4 > text.size()) {
            throw std::runtime_error("truncated utf-8 text in chatterbox tokenizer");
        }
        return {
            ((lead & 0x07U) << 18U) |
                ((static_cast<unsigned char>(text[pos + 1]) & 0x3FU) << 12U) |
                ((static_cast<unsigned char>(text[pos + 2]) & 0x3FU) << 6U) |
                (static_cast<unsigned char>(text[pos + 3]) & 0x3FU),
            4};
    }
    throw std::runtime_error("invalid utf-8 text in chatterbox tokenizer");
}

std::vector<int32_t> bpe_encode_segment(
    const ChatterboxEnglishTokenizerModel & tokenizer,
    const std::string & segment) {
    auto symbols = split_utf8_codepoints(segment);
    if (symbols.empty()) {
        return {};
    }
    while (symbols.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_index = symbols.size();
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            const auto it = tokenizer.merge_ranks.find({symbols[i], symbols[i + 1]});
            if (it == tokenizer.merge_ranks.end()) {
                continue;
            }
            if (it->second < best_rank) {
                best_rank = it->second;
                best_index = i;
            }
        }
        if (best_index >= symbols.size()) {
            break;
        }
        std::vector<std::string> merged;
        merged.reserve(symbols.size() - 1);
        for (size_t i = 0; i < symbols.size();) {
            if (i == best_index) {
                merged.push_back(symbols[i] + symbols[i + 1]);
                i += 2;
            } else {
                merged.push_back(symbols[i]);
                ++i;
            }
        }
        symbols = std::move(merged);
    }

    std::vector<int32_t> ids;
    ids.reserve(symbols.size());
    for (const auto & symbol : symbols) {
        const auto it = tokenizer.vocab.find(symbol);
        ids.push_back(it != tokenizer.vocab.end() ? it->second : tokenizer.unk_id);
    }
    return ids;
}

bool starts_with_at(const std::string & text, size_t pos, const std::string & token) {
    return pos + token.size() <= text.size() && text.compare(pos, token.size(), token) == 0;
}

std::string replace_spaces_with_marker(const std::string & text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (char ch : text) {
        if (ch == ' ') {
            out += "[SPACE]";
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

std::string lower_and_normalize_nfkd(const std::string & text) {
    std::vector<uint32_t> codepoints;
    for (const uint32_t codepoint : unicode_cpts_from_utf8(text)) {
        // The reference lowercases with Python's str.lower(), which maps U+0130 (the
        // Turkish capital dotted I) to two codepoints: i and a combining dot above.
        // unicode_tolower() maps one codepoint to one, so it gives a plain i.
        if (codepoint == 0x130) {
            codepoints.push_back(0x69);
            codepoints.push_back(0x307);
            continue;
        }
        codepoints.push_back(unicode_tolower(codepoint));
    }
    codepoints = engine::text::normalize_nfkd_codepoints(codepoints);
    std::string out;
    for (const uint32_t codepoint : codepoints) {
        out += unicode_cpt_to_utf8(codepoint);
    }
    return out;
}

std::string trim_spaces(std::string value) {
    auto is_space = [](unsigned char ch) { return std::isspace(ch) != 0; };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), [&](char ch) { return !is_space(static_cast<unsigned char>(ch)); }));
    value.erase(std::find_if(value.rbegin(), value.rend(), [&](char ch) { return !is_space(static_cast<unsigned char>(ch)); }).base(), value.end());
    return value;
}

std::string decompose_korean_hangul(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    const std::string input(text);
    for (size_t pos = 0; pos < input.size();) {
        const auto [codepoint, width] = read_utf8_codepoint_at(input, pos);
        if (codepoint >= 0xAC00U && codepoint <= 0xD7AFU) {
            const uint32_t base = codepoint - 0xAC00U;
            append_utf8_codepoint(out, 0x1100U + base / (21U * 28U));
            append_utf8_codepoint(out, 0x1161U + (base % (21U * 28U)) / 28U);
            const uint32_t final = base % 28U;
            if (final > 0) {
                append_utf8_codepoint(out, 0x11A7U + final);
            }
        } else {
            out.append(input, pos, width);
        }
        pos += width;
    }
    return trim_spaces(std::move(out));
}

template <typename T, typename Load>
std::shared_ptr<const T> lazy_resource(LazyTextResource<T> & resource, Load load) {
    std::lock_guard<std::mutex> lock(resource.mutex);
    if (!resource.value && !resource.path.empty()) {
        resource.value = load(resource.path);
    }
    return resource.value;
}

// Cangjie5_TC.json is a list of "<glyph>\t<code>" strings. The reference builds its
// maps in file order: a glyph listed twice keeps its last code, and its rank is its
// first position in that code's list.
std::shared_ptr<const CangjieTable> load_cangjie_table(const std::filesystem::path & path) {
    const auto root = engine::io::json::parse_file(path);
    std::unordered_map<std::string, std::string> glyph_code;
    std::unordered_map<std::string, std::vector<std::string>> code_glyphs;
    for (const auto & item : root.as_array()) {
        const auto & entry = item.as_string();
        const auto tab = entry.find('\t');
        if (tab == std::string::npos) {
            throw std::runtime_error("invalid Cangjie mapping entry in " + path.string());
        }
        const auto end = entry.find('\t', tab + 1);
        std::string glyph = entry.substr(0, tab);
        std::string code = entry.substr(tab + 1, end == std::string::npos ? std::string::npos : end - tab - 1);
        code_glyphs[code].push_back(glyph);
        glyph_code[std::move(glyph)] = std::move(code);
    }
    auto table = std::make_shared<CangjieTable>();
    table->reserve(glyph_code.size());
    for (const auto & [glyph, code] : glyph_code) {
        const auto codepoints = unicode_cpts_from_utf8(glyph);
        if (codepoints.size() != 1) {
            continue;  // the reference looks glyphs up one character at a time
        }
        const uint32_t cp = codepoints[0];
        // The reference converts only characters of category Lo. The table's other
        // letters are three bopomofo tone marks (Lm, in the Spacing Modifier Letters
        // block); its symbols, digits and punctuation are not letters at all.
        const auto flags = unicode_cpt_flags_from_cpt(cp);
        if (!flags.is_letter || flags.is_lowercase || flags.is_uppercase || (cp >= 0x02B0U && cp <= 0x02FFU)) {
            continue;
        }
        const auto & glyphs = code_glyphs.at(code);
        const auto rank = static_cast<size_t>(std::find(glyphs.begin(), glyphs.end(), glyph) - glyphs.begin());
        table->emplace(cp, rank > 0 ? code + std::to_string(rank) : code);
    }
    return table;
}

// Each glyph of the table becomes its code spelled as [cj_x] tokens and closed by
// [cj_.], as the reference's ChineseCangjieConverter writes it; everything else
// passes through.
//
// The reference first cuts the text into words with pkuseg and joins them with
// spaces, so the model was trained with a [SPACE] between words. No segmenter is
// included here: this is what the reference does when pkuseg is not installed.
// Spaces in the input are kept, so text that the caller cut into words the way
// pkuseg does gets the reference's tokens.
std::string cangjie_convert(const CangjieTable & table, const std::string & text) {
    std::string out;
    out.reserve(text.size() * 8);
    for (const uint32_t cp : unicode_cpts_from_utf8(text)) {
        const auto it = table.find(cp);
        if (it == table.end()) {
            out += unicode_cpt_to_utf8(cp);
            continue;
        }
        for (const char ch : it->second) {
            out += "[cj_";
            out.push_back(ch);
            out.push_back(']');
        }
        out += "[cj_.]";
    }
    return out;
}

// Compatibility forms (half-width kana, full-width letters, CJK radicals and
// compatibility ideographs) become the characters the dictionary is written
// with, so that they are found there; the NFKD below still applies after.
std::string normalize_nfkc(const std::string & text) {
    utf8proc_uint8_t * output = nullptr;
    const auto size = utf8proc_map(
        reinterpret_cast<const utf8proc_uint8_t *>(text.data()),
        static_cast<utf8proc_ssize_t>(text.size()), &output,
        static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE | UTF8PROC_COMPAT));
    const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> normalized(output, &std::free);
    if (size < 0) {
        throw std::runtime_error(std::string("Chatterbox Japanese text normalization: ") + utf8proc_errmsg(size));
    }
    return std::string(reinterpret_cast<const char *>(normalized.get()), static_cast<size_t>(size));
}

bool has_kanji(const std::string & text) {
    for (const uint32_t cp : unicode_cpts_from_utf8(text)) {
        if (cp >= 0x4E00U && cp <= 0x9FFFU) {
            return true;
        }
    }
    return false;
}

const std::unordered_set<std::string> & supported_chatterbox_languages() {
    static const std::vector<std::string> codes = supported_chatterbox_language_codes();
    static const std::unordered_set<std::string> languages(codes.begin(), codes.end());
    return languages;
}

std::vector<int32_t> encode_marked_text(
    const ChatterboxEnglishTokenizerModel & tokenizer,
    const std::string & marked) {
    std::vector<int32_t> ids;
    std::string segment;
    for (size_t pos = 0; pos < marked.size();) {
        bool matched_special = false;
        for (const auto & special : tokenizer.special_tokens) {
            if (!starts_with_at(marked, pos, special)) {
                continue;
            }
            if (!segment.empty()) {
                const auto segment_ids = bpe_encode_segment(tokenizer, segment);
                ids.insert(ids.end(), segment_ids.begin(), segment_ids.end());
                segment.clear();
            }
            const auto it = tokenizer.vocab.find(special);
            ids.push_back(it != tokenizer.vocab.end() ? it->second : tokenizer.unk_id);
            pos += special.size();
            matched_special = true;
            break;
        }
        if (matched_special) {
            continue;
        }
        const auto [_, width] = read_utf8_codepoint_at(marked, pos);
        segment.append(marked, pos, width);
        pos += width;
    }
    if (!segment.empty()) {
        const auto segment_ids = bpe_encode_segment(tokenizer, segment);
        ids.insert(ids.end(), segment_ids.begin(), segment_ids.end());
    }
    return ids;
}

}  // namespace

namespace {

std::shared_ptr<ChatterboxEnglishTokenizerModel> parse_tokenizer(const std::filesystem::path & tokenizer_path) {
    const auto root = engine::io::json::parse_file(tokenizer_path);
    const auto & model = root.require("model");
    if (model.require("type").as_string() != "BPE") {
        throw std::runtime_error("Chatterbox English tokenizer expects BPE model");
    }
    const auto & vocab_map = model.require("vocab").as_object();
    const auto & merges = model.require("merges").as_array();
    auto tokenizer = std::make_shared<ChatterboxEnglishTokenizerModel>();
    tokenizer->vocab.reserve(vocab_map.size());
    for (const auto & [piece, id_value] : vocab_map) {
        tokenizer->vocab.emplace(piece, static_cast<int32_t>(id_value.as_i64()));
    }
    tokenizer->unk_id = tokenizer->vocab.at("[UNK]");
    tokenizer->start_id = tokenizer->vocab.at("[START]");
    tokenizer->stop_id = tokenizer->vocab.at("[STOP]");

    int32_t rank = 0;
    for (const auto & item : merges) {
        const auto & merge = item.as_string();
        const auto sep = merge.find(' ');
        if (sep == std::string::npos) {
            throw std::runtime_error("invalid tokenizer merge pair");
        }
        tokenizer->merge_ranks.emplace(
            std::make_pair(merge.substr(0, sep), merge.substr(sep + 1)),
            rank++);
    }

    const auto & added_tokens = root.require("added_tokens").as_array();
    for (const auto & item : added_tokens) {
        if (!item.is_object()) {
            continue;
        }
        const auto * content = item.find("content");
        if (content == nullptr || !content->is_string()) {
            continue;
        }
        tokenizer->special_tokens.push_back(content->as_string());
    }
    std::sort(
        tokenizer->special_tokens.begin(),
        tokenizer->special_tokens.end(),
        [](const std::string & a, const std::string & b) {
            if (a.size() != b.size()) {
                return a.size() > b.size();
            }
            return a < b;
        });
    tokenizer->special_tokens.erase(
        std::unique(tokenizer->special_tokens.begin(), tokenizer->special_tokens.end()),
        tokenizer->special_tokens.end());
    return tokenizer;
}

}  // namespace

std::shared_ptr<const ChatterboxEnglishTokenizerModel> load_chatterbox_english_tokenizer(
    const std::filesystem::path & tokenizer_path) {
    return parse_tokenizer(tokenizer_path);
}

std::shared_ptr<const ChatterboxEnglishTokenizerModel> load_chatterbox_multilingual_tokenizer(
    const std::filesystem::path & tokenizer_path,
    const ChatterboxMultilingualTextResources & resources) {
    auto tokenizer = parse_tokenizer(tokenizer_path);
    tokenizer->cangjie.path = resources.cangjie_mapping;
    tokenizer->japanese.path = resources.japanese_dictionary;
    return tokenizer;
}

std::string normalize_chatterbox_tts_text(const std::string & text) {
    if (text.empty()) {
        return "You need to add some text for me to talk.";
    }

    std::string normalized = text;
    if (!normalized.empty() && std::islower(static_cast<unsigned char>(normalized.front())) != 0) {
        normalized.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(normalized.front())));
    }

    std::string compact;
    compact.reserve(normalized.size());
    bool previous_space = false;
    for (char ch : normalized) {
        if (std::isspace(static_cast<unsigned char>(ch)) != 0) {
            if (!previous_space) {
                compact.push_back(' ');
                previous_space = true;
            }
            continue;
        }
        compact.push_back(ch);
        previous_space = false;
    }
    normalized = trim_spaces(std::move(compact));

    const std::vector<std::pair<std::string, std::string>> replacements = {
        {"...", ", "},
        {"…", ", "},
        {":", ","},
        {" - ", ", "},
        {";", ", "},
        {"—", "-"},
        {"–", "-"},
        {" ,", ","},
        {"“", "\""},
        {"”", "\""},
        {"‘", "'"},
        {"’", "'"},
    };
    for (const auto & [old_text, new_text] : replacements) {
        size_t search = 0;
        while ((search = normalized.find(old_text, search)) != std::string::npos) {
            normalized.replace(search, old_text.size(), new_text);
            search += new_text.size();
        }
    }

    normalized = trim_spaces(std::move(normalized));
    const std::vector<std::string> sentence_enders = {".", "!", "?", "-", ",", "、", "，", "。", "？", "！"};
    const bool has_sentence_ender = std::any_of(
        sentence_enders.begin(),
        sentence_enders.end(),
        [&](const std::string & ending) {
            return normalized.size() >= ending.size() &&
                normalized.compare(normalized.size() - ending.size(), ending.size(), ending) == 0;
        });
    if (normalized.empty() || !has_sentence_ender) {
        normalized.push_back('.');
    }
    return normalized;
}

std::vector<std::string> supported_chatterbox_language_codes() {
    return {
        "ar", "da", "de", "el", "en", "es", "fi", "fr", "hi", "it",
        "ja", "ko", "ms", "nl", "no", "pl", "pt", "sv", "sw", "tr",
        "zh",
    };
}

std::string normalize_chatterbox_language_code(const std::string & language) {
    std::string normalized = engine::io::lowercase_ascii(trim_spaces(language.empty() ? "en" : language));
    const auto dash = normalized.find('-');
    if (dash != std::string::npos) {
        normalized = normalized.substr(0, dash);
    }
    if (supported_chatterbox_languages().count(normalized) == 0) {
        throw std::runtime_error("unsupported Chatterbox language: " + language);
    }
    return normalized;
}

bool chatterbox_language_uses_multilingual_t3(const std::string & language) {
    return normalize_chatterbox_language_code(language) != "en";
}

std::vector<int32_t> encode_chatterbox_english_text(
    const ChatterboxEnglishTokenizerModel & tokenizer_base,
    const std::string & text) {
    const auto & tokenizer = tokenizer_base;
    return encode_marked_text(tokenizer, replace_spaces_with_marker(text));
}

std::vector<int32_t> encode_chatterbox_multilingual_text(
    const ChatterboxEnglishTokenizerModel & tokenizer_base,
    const std::string & text,
    const std::string & language) {
    const auto & tokenizer = tokenizer_base;
    const std::string normalized_language = normalize_chatterbox_language_code(language);
    std::shared_ptr<const engine::text::IpadicKanjiReader> japanese;
    std::string prepared = text;
    if (normalized_language == "ja") {
        japanese = lazy_resource(tokenizer.japanese, [](const std::filesystem::path & path) {
            return std::make_shared<const engine::text::IpadicKanjiReader>(path);
        });
        // NFKC before the lookup: the dictionary's words are written with composed,
        // canonical characters. The reference normalizes the readings too (NFKD at
        // the end of its hiragana_normalize), which the step below keeps.
        prepared = normalize_nfkc(prepared);
        if (japanese) {
            std::string kana;
            kana.reserve(prepared.size() * 2);
            for (const auto & segment : japanese->resolve_readings(prepared)) {
                // Chatterbox distinguishes these kanji readings from the particles は/へ.
                if (has_kanji(segment.text) &&
                    (segment.reading.compare(0, 3, "\xE3\x81\xAF") == 0 ||
                     segment.reading.compare(0, 3, "\xE3\x81\xB8") == 0)) {
                    kana.push_back(' ');
                }
                kana += segment.reading;
            }
            prepared = std::move(kana);
        }
    }
    prepared = lower_and_normalize_nfkd(prepared);
    if (normalized_language == "ko") {
        prepared = decompose_korean_hangul(prepared);
    } else if (normalized_language == "zh") {
        const auto cangjie = lazy_resource(tokenizer.cangjie, load_cangjie_table);
        if (!cangjie) {
            throw std::runtime_error("Chatterbox Chinese needs the Cangjie mapping (Cangjie5_TC.json)");
        }
        prepared = cangjie_convert(*cangjie, prepared);
    } else if (normalized_language == "ja" && !japanese && has_kanji(prepared)) {
        // With a dictionary, a kanji it cannot read stays in the text (the model
        // skips it) rather than failing the whole sentence.
        throw std::runtime_error(
            "Chatterbox Japanese text with kanji needs the Japanese dictionary (chatterbox-ja.dict, "
            "next to the model or in its package); without it, write the text in kana");
    }
    return encode_marked_text(tokenizer, "[" + normalized_language + "]" + replace_spaces_with_marker(prepared));
}

int32_t chatterbox_english_start_token_id(const ChatterboxEnglishTokenizerModel & tokenizer_base) {
    return tokenizer_base.start_id;
}

int32_t chatterbox_english_stop_token_id(const ChatterboxEnglishTokenizerModel & tokenizer_base) {
    return tokenizer_base.stop_id;
}

}  // namespace engine::models::chatterbox
