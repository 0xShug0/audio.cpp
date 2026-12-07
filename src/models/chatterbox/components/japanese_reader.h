#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace engine::models::chatterbox {

// Japanese kanji to hiragana for the multilingual tokenizer.
//
// The reference (MTLTokenizer in resemble-ai/chatterbox) rewrites Japanese text
// with pykakasi before tokenizing: a word written with kanji becomes its reading in
// hiragana, everything else stays. pykakasi's dictionary is GPL, so the readings
// come from IPAdic instead (NAIST/ICOT terms, see
// tools/gguf/chatterbox/chatterbox_ja_dict_prepare.py), with the lattice search
// MeCab runs on it: every way to cut the sentence into dictionary words and unknown
// runs, the cheapest path by word and connection costs. The readings are therefore
// not pykakasi's word for word; both are hiragana readings of the same words, which
// is what the model was trained on.
class ChatterboxJapaneseReader {
public:
    // Loads a dictionary written by chatterbox_ja_dict_prepare.py. Throws
    // std::runtime_error naming the file when it is missing or malformed.
    explicit ChatterboxJapaneseReader(const std::filesystem::path & path);

    // `text` with each word that holds a kanji replaced by its reading in hiragana;
    // the rest is copied byte for byte. As in the reference, a reading that starts
    // with HA or HE gets a space before it (it tells the syllable from the particles
    // written the same way). A kanji that no dictionary word covers and that has no
    // reading of its own is left as it is.
    std::string to_kana(const std::string & text) const;

private:
    struct Category {
        uint8_t invoke;
        uint8_t group;
        uint8_t length;
        uint8_t pad;
    };
    struct Range {
        uint32_t lo;
        uint32_t hi;
        uint32_t mask;
        uint32_t def;
    };
    struct Unknown {
        uint16_t cat;
        uint16_t left_id;
        uint16_t right_id;
        int16_t cost;
    };

    void char_info(uint32_t cp, uint32_t & mask, uint32_t & def) const;
    // Index of the surface equal to [s, s + len), or -1; `has_longer` says whether
    // some surface starts with these bytes and is longer.
    int64_t find_surface(const char * s, size_t len, bool & has_longer) const;
    const char * single_kanji_reading(const char * s, size_t len) const;

    uint32_t n_ids_ = 0;
    std::vector<int16_t> matrix_;
    std::vector<uint32_t> surface_offset_;
    std::vector<uint32_t> first_entry_;
    std::vector<uint16_t> left_id_;
    std::vector<uint16_t> right_id_;
    std::vector<int16_t> cost_;
    std::vector<uint32_t> reading_offset_;
    std::string surfaces_;
    std::string readings_;
    std::vector<Category> categories_;
    std::vector<Range> ranges_;
    std::vector<Unknown> unknown_;
    uint32_t max_surface_bytes_ = 0;
};

}  // namespace engine::models::chatterbox
