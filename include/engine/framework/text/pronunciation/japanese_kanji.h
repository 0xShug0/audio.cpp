#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace engine::text {

// IPADIC lexical fields retain the dictionary's katakana and "*" markers.
// Offsets are bytes into the original UTF-8 text.
struct JapaneseToken {
    std::string surface, part_of_speech, inflection_type, inflection_form, base_form;
    std::string reading, pronunciation;
    size_t offset = 0;
    bool unknown = false, user_dictionary = false;

    enum class WordClass { Other, Numeral, Counter, Verb, Auxiliary, Interjection, Filler };
    WordClass word_class() const noexcept;
    bool takes_volitional_suffix() const noexcept { return inflection_form == "未然ウ接続"; }

    static JapaneseToken from_ipadic(std::string_view surface, size_t offset, std::string_view features,
                                     bool unknown, bool user_dictionary, bool unknown_base_form, char separator = ',');
};

// Resolve Japanese kanji readings using IPAdic word and connection costs.
// Dictionary contents are immutable after loading; each lookup owns its lattice.
class IpadicKanjiReader {
public:
    struct Segment {
        std::string text;
        // Hiragana for resolved kanji; otherwise the original text, including whitespace.
        std::string reading;
    };

    // Loads a prepared IPAdic dictionary in compact CBJADIC1 or full IPADIC02 format.
    // Throws std::runtime_error when the file is missing or malformed.
    explicit IpadicKanjiReader(const std::filesystem::path & path);

    // Segments preserve the input text in order. Normalization and model-specific
    // formatting belong to the caller. Unknown kanji retain the existing per-character
    // reading lookup, with unreadable characters left unchanged.
    std::vector<Segment> resolve_readings(const std::string & text) const;

    // Requires a dictionary prepared with --analysis.
    // Speech resolves dictionary-width symbols and splits compound particles.
    enum class Segmentation { Dictionary, Speech };
    std::vector<JapaneseToken> analyze(const std::string & text, bool unknown_base_form = true,
                                       Segmentation mode = Segmentation::Dictionary) const;

private:
    std::vector<Segment> resolve(const std::string & text, std::vector<JapaneseToken> * tokens,
                                 bool unknown_base_form, Segmentation mode = Segmentation::Dictionary) const;
    bool full_ = false;
    std::vector<std::string> unknown_pos_;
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
    std::vector<uint32_t> prefix_start_;
    std::vector<uint32_t> first_entry_;
    std::vector<uint16_t> left_id_;
    std::vector<uint16_t> right_id_;
    std::vector<int16_t> cost_;
    std::vector<int32_t> analysis_cost_;
    std::vector<uint32_t> reading_offset_;
    std::string surfaces_;
    std::string readings_;
    std::vector<Category> categories_;
    std::vector<Range> ranges_;
    std::vector<Unknown> unknown_;
    uint32_t max_surface_bytes_ = 0;
};

}  // namespace engine::text
