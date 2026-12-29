#pragma once

#include "engine/framework/text/pronunciation/japanese_kanji.h"

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace engine::text {

class MecabReader {
public:
    enum class Dictionary { Ipadic, Unidic };
    enum class WindowsLibrarySearch { ExecutableDirectory, SystemDefault };
    struct Token {
        std::string surface;
        std::u32string reading; // Hiragana. Empty when the dictionary has no reading.
        size_t offset;
        int character_type;
        bool unknown;

        // UniDic char.def categories. Known entries already carry kana readings.
        enum class ReadingClass { Kana, Symbol, Other };
        ReadingClass reading_class() const noexcept {
            constexpr int symbol = 3, hiragana = 6, katakana = 7;
            if (!unknown || character_type == hiragana || character_type == katakana) return ReadingClass::Kana;
            return character_type == symbol ? ReadingClass::Symbol : ReadingClass::Other;
        }
    };

    // A missing shared library is the only recoverable condition for callers
    // with an alternative reader. Invalid symbols or dictionaries always throw.
    static std::unique_ptr<MecabReader> try_load(const std::filesystem::path & directory, Dictionary dictionary,
        WindowsLibrarySearch search = WindowsLibrarySearch::ExecutableDirectory);
    ~MecabReader();
    std::vector<Token> read(std::string_view text) const;

    // Full lexical analysis for IPADIC dictionaries.
    std::vector<JapaneseToken> analyze(std::string_view text, bool unknown_base_form = true) const;

private:
    struct Impl;
    MecabReader();
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::text
