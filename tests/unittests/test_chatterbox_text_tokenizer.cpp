#include "engine/models/chatterbox/text_tokenizer.h"
#include "engine/framework/text/japanese_kanji_reader.h"

#include "test_assert.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace chatterbox = engine::models::chatterbox;
namespace fs = std::filesystem;

// One token per character and no merges, so every id stands for one codepoint.
std::vector<std::string> tokenizer_pieces() {
    std::vector<std::string> pieces = {"[START]", "[STOP]", "[UNK]", "[SPACE]", "[tr]"};
    for (char ch = 'a'; ch <= 'z'; ++ch) {
        pieces.emplace_back(1, ch);
    }
    pieces.emplace_back("\u0131");  // dotless i
    pieces.emplace_back("\u0307");  // combining dot above
    pieces.emplace_back("\u0327");  // combining cedilla
    return pieces;
}

constexpr size_t kSpecialTokenCount = 5;

fs::path temp_file(const std::string & stem, const std::string & extension) {
    return fs::temp_directory_path() /
        ("chatterbox-" + stem + "-test-" + std::to_string(std::random_device{}()) + extension);
}

fs::path write_tokenizer(const std::vector<std::string> & pieces, size_t special_token_count = kSpecialTokenCount) {
    const auto path = temp_file("tokenizer", ".json");
    std::ofstream out(path, std::ios::binary);
    out << "{\"model\":{\"type\":\"BPE\",\"vocab\":{";
    for (size_t i = 0; i < pieces.size(); ++i) {
        out << (i == 0 ? "" : ",") << '"' << pieces[i] << "\":" << i;
    }
    out << "},\"merges\":[]},\"added_tokens\":[";
    for (size_t i = 0; i < special_token_count; ++i) {
        out << (i == 0 ? "" : ",") << "{\"content\":\"" << pieces[i] << "\"}";
    }
    out << "]}";
    return path;
}

int32_t id_of(const std::vector<std::string> & pieces, const std::string & piece) {
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (pieces[i] == piece) {
            return static_cast<int32_t>(i);
        }
    }
    throw std::runtime_error("piece missing from the test vocab: " + piece);
}

// The ids for already prepared text: the language token, then one id per codepoint,
// with [SPACE] for a space.
std::vector<int32_t> ids_for_prepared(
    const std::vector<std::string> & pieces,
    const std::string & prepared,
    const std::string & language = "tr") {
    std::vector<int32_t> ids = {id_of(pieces, "[" + language + "]")};
    for (size_t pos = 0; pos < prepared.size();) {
        size_t end = pos + 1;
        while (end < prepared.size() && (static_cast<unsigned char>(prepared[end]) & 0xC0U) == 0x80U) {
            ++end;
        }
        const std::string piece = prepared.substr(pos, end - pos);
        ids.push_back(id_of(pieces, piece == " " ? "[SPACE]" : piece));
        pos = end;
    }
    return ids;
}

void test_initial_capitalization_preserves_vocabulary() {
    auto pieces = tokenizer_pieces();
    pieces.emplace_back("ß");
    pieces.emplace_back(".");
    const auto path = write_tokenizer(pieces);
    const auto tokenizer = chatterbox::load_chatterbox_english_tokenizer(path);
    fs::remove(path);

    const auto english = chatterbox::normalize_chatterbox_tts_text("ß is a German letter.");
    const auto ids = chatterbox::encode_chatterbox_english_text(*tokenizer, english);
    engine::test::require(!ids.empty() && ids.front() == id_of(pieces, "ß"), "retain initial sharp s");
    const auto turkish = chatterbox::normalize_chatterbox_tts_text("ılık");
    engine::test::require(chatterbox::encode_chatterbox_multilingual_text(*tokenizer, turkish, "tr") ==
                              ids_for_prepared(pieces, "ılık."), "retain initial dotless i");
}

void test_multilingual_lowercase_matches_python_str_lower() {
    const auto pieces = tokenizer_pieces();
    const auto path = write_tokenizer(pieces);
    const auto tokenizer = chatterbox::load_chatterbox_english_tokenizer(path);
    fs::remove(path);

    // The expected text is unicodedata.normalize("NFKD", text.lower()), what the
    // reference MTLTokenizer.preprocess_text returns.
    struct Case {
        const char * text;
        const char * prepared;
    };
    const Case cases[] = {
        {"İstanbul", "i\u0307stanbul"},
        {"İZMİR", "i\u0307zmi\u0307r"},
        {"İyi akşamlar", "i\u0307yi aks\u0327amlar"},
        // str.lower() does not depend on the locale: I gives i, not the dotless ı.
        {"Işık", "is\u0327\u0131k"},
    };
    for (const auto & c : cases) {
        const auto actual = chatterbox::encode_chatterbox_multilingual_text(*tokenizer, c.text, "tr");
        engine::test::require(
            actual == ids_for_prepared(pieces, c.prepared),
            std::string("multilingual ids for ") + c.text);
    }
}

void test_korean_decomposition_preserves_tokenizer_behavior() {
    auto pieces = tokenizer_pieces();
    pieces[4] = "[ko]";
    for (const auto * piece : {"\u1112", "\u1161", "\u11ab", "\u1100", "\u1173", "\u11af"})
        pieces.emplace_back(piece);
    const auto path = write_tokenizer(pieces);
    const auto tokenizer = chatterbox::load_chatterbox_english_tokenizer(path);
    fs::remove(path);
    for (const auto * input : {"한글", "  한글  ", "\u1112\u1161\u11ab\u1100\u1173\u11af"}) {
        const auto actual = chatterbox::encode_chatterbox_multilingual_text(*tokenizer, input, "ko");
        engine::test::require(actual == ids_for_prepared(
            pieces, "\u1112\u1161\u11ab\u1100\u1173\u11af", "ko"), "Korean Jamo and trimming");
    }
}

// Chinese and Japanese pieces: one token per character again, with the language
// and Cangjie tokens as added tokens like in the released vocab.
std::vector<std::string> cjk_tokenizer_pieces() {
    std::vector<std::string> pieces = {"[START]", "[STOP]", "[UNK]", "[SPACE]", "[zh]", "[ja]"};
    for (char ch = 'a'; ch <= 'z'; ++ch) {
        pieces.push_back(std::string("[cj_") + ch + "]");
    }
    for (char ch = '0'; ch <= '9'; ++ch) {
        pieces.push_back(std::string("[cj_") + ch + "]");
    }
    pieces.emplace_back("[cj_.]");
    return pieces;
}

constexpr size_t kCjkSpecialTokenCount = 6 + 26 + 10 + 1;

void add_pieces(std::vector<std::string> & pieces, const std::vector<std::string> & more) {
    pieces.insert(pieces.end(), more.begin(), more.end());
}

// The ids of [cj_x] tokens spelling `code`, then [cj_.].
std::vector<int32_t> cangjie_ids(const std::vector<std::string> & pieces, const std::string & code) {
    std::vector<int32_t> ids;
    for (const char ch : code) {
        ids.push_back(id_of(pieces, std::string("[cj_") + ch + "]"));
    }
    ids.push_back(id_of(pieces, "[cj_.]"));
    return ids;
}

fs::path write_cangjie_mapping(const std::vector<std::string> & entries) {
    const auto path = temp_file("cangjie", ".json");
    std::ofstream out(path, std::ios::binary);
    out << "[";
    for (size_t i = 0; i < entries.size(); ++i) {
        out << (i == 0 ? "" : ",") << '"' << entries[i] << '"';
    }
    out << "]";
    return path;
}

void test_chinese_is_written_as_cangjie_codes() {
    auto pieces = cjk_tokenizer_pieces();
    add_pieces(pieces, {"\uff0c", ",", "\u02ca", "a", "1"});
    const auto tokenizer_path = write_tokenizer(pieces, kCjkSpecialTokenCount);
    // The reference's rules, from ChineseCangjieConverter: the rank of a glyph among
    // those sharing its code follows the code (曰 after 日 under "a"), a glyph listed
    // twice keeps its last code (月), and only characters of category Lo are
    // converted (the full-width comma is Po and the tone mark ˊ is Lm).
    const auto cangjie_path = write_cangjie_mapping({
        "\u65e5\\ta", "\u66f0\\ta", "\u6708\\tb", "\u6708\\tbb", "\uff0c\\tzz", "\u02ca\\tyy"});
    const auto tokenizer = chatterbox::load_chatterbox_multilingual_tokenizer(
        tokenizer_path, chatterbox::ChatterboxMultilingualTextResources{cangjie_path, {}});

    // NFKD turns the full-width comma into ","; ˊ has no decomposition.
    const auto actual = chatterbox::encode_chatterbox_multilingual_text(
        *tokenizer, "\u65e5\u66f0 \u6708\uff0c\u02ca", "zh");
    std::vector<int32_t> expected = {id_of(pieces, "[zh]")};
    for (const auto & part : {cangjie_ids(pieces, "a"), cangjie_ids(pieces, "a1"),
                              std::vector<int32_t>{id_of(pieces, "[SPACE]")}, cangjie_ids(pieces, "bb"),
                              std::vector<int32_t>{id_of(pieces, ","), id_of(pieces, "\u02ca")}}) {
        expected.insert(expected.end(), part.begin(), part.end());
    }
    engine::test::require(actual == expected, "Chinese ids as Cangjie codes");

    const auto without_mapping = chatterbox::load_chatterbox_multilingual_tokenizer(tokenizer_path, {});
    bool refused = false;
    try {
        chatterbox::encode_chatterbox_multilingual_text(*without_mapping, "\u65e5", "zh");
    } catch (const std::runtime_error &) {
        refused = true;
    }
    engine::test::require(refused, "Chinese without the Cangjie mapping is refused");
    fs::remove(tokenizer_path);
    fs::remove(cangjie_path);
}

template <typename T>
void append_raw(std::string & out, const T & value) {
    char bytes[sizeof(T)];
    std::memcpy(bytes, &value, sizeof(T));
    out.append(bytes, sizeof(T));
}

// A dictionary in the layout of tools/gguf/chatterbox/chatterbox_ja_dict_prepare.py
// with one connection id (every connection costs 0), three words and an unknown-word
// template per category that costs more than any word.
fs::path write_japanese_dictionary() {
    struct Word {
        const char * surface;
        const char * reading;
    };
    // Sorted by their UTF-8 bytes, as the reader's binary search needs.
    const Word words[] = {
        {"\u65e5\u672c", "\u306b\u307b\u3093"},  // 日本: にほん
        {"\u672c", "\u307b\u3093"},                // 本: ほん
        {"\u82b1", "\u306f\u306a"},                // 花: はな
    };
    std::string surfaces;
    std::string readings;
    std::vector<uint32_t> surface_offset;
    std::vector<uint32_t> reading_offset;
    for (const auto & word : words) {
        surface_offset.push_back(static_cast<uint32_t>(surfaces.size()));
        surfaces += word.surface;
        reading_offset.push_back(static_cast<uint32_t>(readings.size()));
        readings += word.reading;
        readings.push_back('\0');
    }
    surface_offset.push_back(static_cast<uint32_t>(surfaces.size()));
    const uint32_t n_words = 3;

    std::string blob = "CBJADIC1";
    // n_ids, n_surfaces, n_entries, surface_bytes, reading_bytes, n_categories, n_ranges, n_unknown
    for (const uint32_t value : {1U, n_words, n_words, static_cast<uint32_t>(surfaces.size()),
                                 static_cast<uint32_t>(readings.size()), 3U, 2U, 3U}) {
        append_raw(blob, value);
    }
    append_raw(blob, int16_t{0});  // the matrix
    for (const uint32_t offset : surface_offset) {
        append_raw(blob, offset);
    }
    for (uint32_t i = 0; i <= n_words; ++i) {
        append_raw(blob, i);  // first entry of each surface
    }
    for (uint32_t i = 0; i < n_words; ++i) {
        append_raw(blob, uint16_t{0});
    }
    for (uint32_t i = 0; i < n_words; ++i) {
        append_raw(blob, uint16_t{0});
    }
    for (uint32_t i = 0; i < n_words; ++i) {
        append_raw(blob, int16_t{100});
    }
    for (const uint32_t offset : reading_offset) {
        append_raw(blob, offset);
    }
    blob += surfaces;
    blob += readings;
    // Categories DEFAULT, SPACE, KANJI: invoke, group, length, pad.
    for (const uint8_t value : {0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}) {
        append_raw(blob, value);
    }
    // Ranges: the space is SPACE, the CJK ideographs are KANJI.
    for (const uint32_t value : {0x20U, 0x20U, 2U, 1U, 0x4E00U, 0x9FFFU, 4U, 2U}) {
        append_raw(blob, value);
    }
    // One unknown-word template per category: category, left id, right id, cost.
    for (uint16_t category = 0; category < 3; ++category) {
        append_raw(blob, category);
        append_raw(blob, uint16_t{0});
        append_raw(blob, uint16_t{0});
        append_raw(blob, int16_t{1000});
    }
    const auto path = temp_file("japanese", ".dict");
    std::ofstream out(path, std::ios::binary);
    out << blob;
    return path;
}

void test_japanese_kanji_are_read_as_hiragana() {
    auto pieces = cjk_tokenizer_pieces();
    add_pieces(pieces, {"\u306b", "\u307b", "\u3093", "\u306e", "\u306f", "\u306a", "\u732b",
                        "\u304b", "\u3099"});
    const auto tokenizer_path = write_tokenizer(pieces, kCjkSpecialTokenCount);
    const auto dictionary_path = write_japanese_dictionary();
    const engine::text::IpadicKanjiReader reader(dictionary_path);
    const std::string original = " \u65e5\u672c\u306e\u82b1 ";
    std::string text;
    std::string readings;
    bool found_flower = false;
    for (const auto & segment : reader.resolve_readings(original)) {
        text += segment.text;
        readings += segment.reading;
        if (segment.text == "\u82b1") {
            found_flower = segment.reading == "\u306f\u306a";
        }
    }
    engine::test::require(text == original, "reader segments preserve original text and whitespace");
    engine::test::require(readings == " \u306b\u307b\u3093\u306e\u306f\u306a ",
                          "framework readings do not add Chatterbox spacing");
    engine::test::require(found_flower, "reader returns the original word and its hiragana reading");
    const auto tokenizer = chatterbox::load_chatterbox_multilingual_tokenizer(
        tokenizer_path, chatterbox::ChatterboxMultilingualTextResources{{}, dictionary_path});

    struct Case {
        const char * text;
        const char * prepared;
    };
    const Case cases[] = {
        // 日本の花: the longest word wins over 日 + 本, and a reading that starts with
        // HA gets a space before it, as in the reference.
        {"\u65e5\u672c\u306e\u82b1", "\u306b\u307b\u3093\u306e \u306f\u306a"},
        // 猫 is in no word and has no reading of its own: it stays.
        {"\u732b\u306e\u672c", "\u732b\u306e\u307b\u3093"},
        // NFKC before the lookup: the Kangxi radical ⽇ (U+2F47) is 日, so 日本 is
        // still found as one word.
        {"⽇本の花", "にほんの はな"},
        // Kana pass through, then NFKD splits が into か and the combining mark.
        {"\u304c", "\u304b\u3099"},
    };
    for (const auto & c : cases) {
        const auto actual = chatterbox::encode_chatterbox_multilingual_text(*tokenizer, c.text, "ja");
        engine::test::require(actual == ids_for_prepared(pieces, c.prepared, "ja"),
            std::string("Japanese ids for ") + c.text);
    }

    // Without the dictionary kana are still accepted, kanji are refused.
    const auto kana_only = chatterbox::load_chatterbox_multilingual_tokenizer(tokenizer_path, {});
    engine::test::require(
        chatterbox::encode_chatterbox_multilingual_text(*kana_only, "\u306e", "ja") ==
            ids_for_prepared(pieces, "\u306e", "ja"),
        "Japanese kana without a dictionary");
    bool refused = false;
    try {
        chatterbox::encode_chatterbox_multilingual_text(*kana_only, "\u82b1", "ja");
    } catch (const std::runtime_error &) {
        refused = true;
    }
    engine::test::require(refused, "Japanese kanji without a dictionary are refused");
    fs::remove(tokenizer_path);
    fs::remove(dictionary_path);
}

void test_truncated_japanese_dictionary_is_refused() {
    auto pieces = cjk_tokenizer_pieces();
    add_pieces(pieces, {"\u82b1"});
    const auto tokenizer_path = write_tokenizer(pieces, kCjkSpecialTokenCount);
    const auto dictionary_path = write_japanese_dictionary();
    fs::resize_file(dictionary_path, fs::file_size(dictionary_path) - 1);
    const auto tokenizer = chatterbox::load_chatterbox_multilingual_tokenizer(
        tokenizer_path, chatterbox::ChatterboxMultilingualTextResources{{}, dictionary_path});
    bool refused = false;
    try {
        chatterbox::encode_chatterbox_multilingual_text(*tokenizer, "\u82b1", "ja");
    } catch (const std::runtime_error & error) {
        refused = std::string(error.what()).find("truncated") != std::string::npos;
    }
    engine::test::require(refused, "a truncated Japanese dictionary is refused");
    fs::remove(tokenizer_path);
    fs::remove(dictionary_path);
}

}  // namespace

int main() {
    try {
        engine::test::require_eq(chatterbox::normalize_chatterbox_tts_text("  été\u00a0“bonjour”..."),
                                 std::string("été \"bonjour\","), "preserve accented initial, spaces, quotes and pause");
        engine::test::require_eq(chatterbox::normalize_chatterbox_tts_text("hello"), std::string("Hello."), "ASCII initial");
        engine::test::require_eq(chatterbox::normalize_chatterbox_tts_text(" hello"), std::string("hello."), "trim after casing");
        test_initial_capitalization_preserves_vocabulary();
        engine::test::require_eq(chatterbox::normalize_chatterbox_tts_text("你好\u3000世界！"),
                                 std::string("你好 世界！"), "preserve CJK ending");
        test_multilingual_lowercase_matches_python_str_lower();
        test_korean_decomposition_preserves_tokenizer_behavior();
        test_chinese_is_written_as_cangjie_codes();
        test_japanese_kanji_are_read_as_hiragana();
        test_truncated_japanese_dictionary_is_refused();
        std::cout << "chatterbox_text_tokenizer_test passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "chatterbox_text_tokenizer_test failed: " << ex.what() << "\n";
        return 1;
    }
}
