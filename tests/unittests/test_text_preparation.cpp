#include "engine/framework/text/preparation.h"
#include "engine/framework/debug/profiler.h"
#include "test_assert.h"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>

int main() try {
    using namespace engine::text::normalization;
    using engine::test::require_eq;
    engine::debug::configure_logging({true, std::nullopt});
    const auto start = std::chrono::steady_clock::now();

    require_eq(prepare_text("  Cafe\u0301\t  12.50\n"), std::string("Café 12.50"), "NFC without number expansion");
    require_eq(prepare_text("ÉCOLE 中文", LetterCase::Lower), std::string("école 中文"), "Unicode lowercase");
    require_eq(normalize_unicode("ᵊé", UnicodeForm::NFD), std::string("ᵊe\u0301"), "NFD retains IPA modifiers");
    require_eq(normalize_unicode("ᵊé", UnicodeForm::NFKD), std::string("əe\u0301"), "NFKD folds modifiers");

    require_eq(trimmed_end(" \t\u00a0\u3000"), size_t{0}, "blank multilingual lyrics");
    require_eq(trimmed_end(" é\n\u3000"), size_t{3}, "byte offset preserves leading space");

    for (const auto * tail : {" \x80", "\xc2\xa0\x80", "A\x80", "A\x80\x80\x80\x80 "}) {
        bool invalid = false;
        try { (void)trimmed_end(tail); }
        catch (const std::invalid_argument &) { invalid = true; }
        require_eq(invalid, true, "reject stray UTF-8 continuation bytes at trim boundary");
    }

    const PreparationOptions initial{UnicodeForm::Preserve, Whitespace::Collapse, LetterCase::UppercaseFirstChar};
    require_eq(prepare_text(" ß ist", initial), std::string("ß ist"), "capitalize before trimming");
    require_eq(prepare_text("ß ist", initial), std::string("SS ist"), "sharp s expansion");
    require_eq(prepare_text("\ufb03 ligature", initial), std::string("FFI ligature"), "three-letter expansion");
    require_eq(prepare_text("\u01c5ungla", initial), std::string("\u01c5ungla"), "titlecase stays unchanged");
    require_eq(prepare_text("\u0142ódź", initial), std::string("\u0141ódź"), "Polish initial");

    PreparationOptions options;
    options.unicode = UnicodeForm::NFKC;
    options.letter_case = LetterCase::Upper;
    options.whitespace = Whitespace::PreserveLines;
    options.terminal = TerminalPunctuation{".", {".", "!"}};
    require_eq(prepare_text(" ａ \r\n b  ① ", options), std::string("A\nB 1."), "ordered preparation");
    require_eq(prepare_text("ａ！", options), std::string("A!"), "accepted ending");

    options = {};
    options.whitespace = Whitespace::Preserve;
    options.letter_case = LetterCase::UppercaseFirstChar;
    options.quotes = Quotes::Ascii;
    options.terminal = TerminalPunctuation{".", {"!", "?"}};
    const auto trim_then_capitalize = [&](std::string_view input) {
        return prepare_text(prepare_text(input, {UnicodeForm::Preserve, Whitespace::Trim}), options);
    };
    require_eq(trim_then_capitalize("　école  iPhone\n中文\t"), std::string("École  iPhone\n中文."), "trim edges only");
    require_eq(trim_then_capitalize("  ‘A’ “B”  "), std::string("'A' \"B\"."), "both quote pairs");
    require_eq(trim_then_capitalize("  hello世界!"), std::string("Hello世界!"), "uppercase first after trim");
    require_eq(trim_then_capitalize("Hello."), std::string("Hello."), "append is implicitly accepted");
    require_eq(trim_then_capitalize(" \t　\n"), std::string(), "no punctuation for blank input");
    require_eq(trim_then_capitalize(""), std::string(), "empty input");
    const std::string padded = "  hello  ";
    const auto first_letter = padded.find_first_not_of(' ');
    require_eq(padded.substr(0, first_letter) + prepare_text(padded.substr(first_letter), options), std::string("  Hello.  "), "punctuation before trailing spaces");
    require_eq(prepare_text("  Hello.  ", options), std::string("  Hello.  "), "repeat preparation");
    require_eq(prepare_text("  ", options), std::string("  "), "preserve blank input");
    require_eq(prepare_text("“Hello”"), std::string("“Hello”"), "preserve quotes by default");

    options = {};
    // Bengali nukta letters stay decomposed under NFC, while split vowel signs compose.
    require_eq(prepare_text("\u09df \u09dc \u09dd ক\u09c7\u09be ন\u09c7\u09d7"),
               std::string("\u09af\u09bc \u09a1\u09bc \u09a2\u09bc কো নৌ"), "Bengali NFC exclusions");
    require_eq(prepare_text("Tie\u0302\u0301ng Vie\u0323\u0302t"), std::string("Tiếng Việt"), "Vietnamese stacked accents");
    require_eq(prepare_text("한글"), std::string("한글"), "Korean Jamo composition");
    require_eq(prepare_text("می\u200cروم\u00a0  घर"), std::string("می\u200cروم घर"), "Persian join control and Hindi");
    require_eq(prepare_text("straße für öl", LetterCase::UppercaseFirstChar), std::string("Straße für öl"), "German first only");
    require_eq(prepare_text(prepare_text("  ε\u0301να Όνομα"), initial), std::string("Ένα Όνομα"), "Greek tonos");
    require_eq(prepare_text("ЁЖИК І ЇЖАК", LetterCase::Lower), std::string("ёжик і їжак"), "Russian and Ukrainian");
    require_eq(prepare_text("mañana ¿qué?", LetterCase::Upper), std::string("MAÑANA ¿QUÉ?"), "Spanish uppercase");

    options.quotes = Quotes::Space;
    options.letter_case = LetterCase::Lower;
    require_eq(prepare_text("  “CAFÉ”\t‘中文’ \"IT'S\"  ", options), std::string("café 中文 it's"),
               "quote separators collapse with whitespace and preserve apostrophes");
    options = {};
    options.unicode = UnicodeForm::NFKD;
    options.letter_case = LetterCase::Lower;
    require_eq(prepare_text("İZMİR", options), std::string("i\u0307zmi\u0307r"), "Turkish dotted I decomposed before lower");
    require_eq(prepare_text("Zażółć gęślą jaźń", options),
               std::string("zaz\u0307o\u0301łc\u0301 ge\u0328s\u0301la\u0328 jaz\u0301n\u0301"), "Polish combining marks");
    options.terminal = TerminalPunctuation{".", {"!", "?"}};
    require_eq(prepare_text("안녕？", options), std::string("안녕?"), "fold fullwidth ending before punctuation");

    options = {};
    options.quotes = Quotes::Ascii;
    options.whitespace = Whitespace::Trim;
    options.terminal = TerminalPunctuation{".", {"؟", "।", "！"}};
    require_eq(prepare_text("\u2003كيف  حالك؟\u00a0", options), std::string("كيف  حالك؟"), "Arabic question mark");
    require_eq(prepare_text("नमस्ते दुनिया।", options), std::string("नमस्ते दुनिया।"), "Hindi danda");
    require_eq(prepare_text("“C’est”\u202fbon", options), std::string("\"C'est\"\u202fbon."), "French narrow space inside text");
    options.whitespace = Whitespace::PreserveLines;
    require_eq(prepare_text("ไทย\r\n  日本語\u2028 中文！", options), std::string("ไทย\n日本語\n中文！"), "mixed script line breaks");

    options = {};
    // Each input block has 16 codepoints. Keep the expected block independent of the implementation.
    for (const int length : {512, 1024, 2048}) {
        std::string input, expected;
        for (int i = 0; i < length / 16; ++i) {
            input += "Été\t Ελληνικά  中";
            expected += "été ελληνικά 中";
        }
        require_eq(prepare_text(input, LetterCase::Lower), expected, "mixed script lowercase and spacing");
    }

    options.unicode = UnicodeForm::Preserve;
    const PreparationOptions untrimmed{UnicodeForm::Preserve, Whitespace::CollapseWithoutTrim,
                                       LetterCase::Lower, Quotes::Space};
    require_eq(prepare_text("“Hello\t  世界”", untrimmed), std::string(" hello 世界 "), "keep quote boundaries");
    require_eq(prepare_text("\u3000 \n", untrimmed), std::string(" "), "collapse whitespace-only input");
    require_eq(prepare_text("Hello", untrimmed), std::string("hello"), "no added boundaries");
    options.whitespace = Whitespace::TrimEnd;
    require_eq(prepare_text("  中  文\u001c\u3000", options), std::string("  中  文"), "trim only trailing separators");
    require_eq(prepare_text("\t\u00a0", options), std::string(), "trim whitespace-only input from the right");
    options.whitespace = Whitespace::CollapseBreaks;
    require_eq(prepare_text("  a  b \n\t c  ", options), std::string("  a  b c  "), "keep plain spaces");
    options.whitespace = Whitespace::Preserve;
    const std::string raw = std::string(" \0", 2) + "e\u0301\t";
    require_eq(prepare_text(raw, options), raw, "preserve original bytes");
    bool rejected = false;
    try { (void)prepare_text("\xed\xa0\x80", options); }
    catch (const std::invalid_argument &) { rejected = true; }
    engine::test::require(rejected, "preserving text still requires valid UTF-8");

    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(start));
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
