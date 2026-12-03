#include "engine/framework/text/text_normalization.h"

#include "test_assert.h"

#include <iostream>
#include <string>

namespace {

void test_english_numbers() {
    engine::test::require_eq(
        engine::text::normalize_english_numbers("On March 3rd, 2026, uptime was 99.5%."),
        std::string("On March third twenty twenty six, uptime was ninety nine point five percent."),
        "English dates and percentages");
    engine::test::require_eq(
        engine::text::normalize_english_numbers("Use 1/2 now and 123456789012345678901 later."),
        std::string("Use one half now and one two three four five six seven eight nine zero one two three four five six seven eight nine zero one later."),
        "English fraction and overflow-safe long digit spelling");
    engine::test::require_eq(
        engine::text::normalize_english_numbers("Use DS4, R2D2, and 4K video."),
        std::string("Use DS four, R two D two, and four K video."),
        "English letter-digit token verbalization");
}

void test_english_dashed_and_dotted_dates() {
    engine::test::require_eq(
        engine::text::normalize_english_numbers("Born 2012-01-05, moved 2024.05.06 and left 2024/10/01."),
        std::string("Born the fifth of january twenty twelve, moved the sixth of may twenty twenty four and left the first of october twenty twenty four."),
        "English dates with dashes and dots");
    engine::test::require_eq(
        engine::text::normalize_english_numbers("From 2024-5-6 to (2024.10.01)."),
        std::string("From the sixth of may twenty twenty four to (the first of october twenty twenty four)."),
        "English dashed and dotted dates with one-digit parts and brackets");
}

void test_english_grouped_digits_and_large_numbers() {
    engine::test::require_eq(
        engine::text::normalize_english_numbers("About 1,500 people paid $2,000,000, or 1,500.25 each."),
        std::string("About one thousand five hundred people paid two million dollars, or one thousand five hundred point two five each."),
        "English thousands separators");
    engine::test::require_eq(
        engine::text::normalize_english_numbers("The city has 1500000 people and 7000000000 neighbors."),
        std::string("The city has one million five hundred thousand people and seven billion neighbors."),
        "English cardinals of a million and more");
    engine::test::require_eq(
        engine::text::normalize_english_numbers("Not grouped: 12,5 and 1,2,3 and 1,500,25 on May 5,2026."),
        std::string("Not grouped: twelve,five and one,two,three and one,five hundred,twenty five on May fifth twenty twenty six."),
        "English comma runs that are not thousands separators");
}

void test_english_ordinals_of_scales() {
    engine::test::require_eq(
        engine::text::normalize_english_numbers("The 100th, 1000th, 1100th, 2000th and 100000th visitors."),
        std::string("The one hundredth, one thousandth, one thousand one hundredth, two thousandth and one hundred thousandth visitors."),
        "English ordinals that end on a scale word");
    engine::test::require_eq(
        engine::text::normalize_english_numbers("The 1001st, 1021st and 1999th visitors."),
        std::string("The one thousand first, one thousand twenty first and one thousand nine hundred ninety ninth visitors."),
        "English ordinals above a thousand");
    engine::test::require_eq(
        engine::text::normalize_english_numbers("The 1,000th, 1,000,000th and 2500000th visitors."),
        std::string("The one thousandth, one millionth and two million five hundred thousandth visitors."),
        "English ordinals with thousands separators and of a million and more");
    engine::test::require_eq(
        engine::text::normalize_english_numbers("Use 1/1000, 2/1000, 3/2000, 1/1100 and 7/1000000 of it."),
        std::string("Use one one thousandth, two one thousandths, three two thousandths, one one thousand one hundredth and seven one millionths of it."),
        "English fractions whose denominator ends on a scale word");
}

void test_english_four_digit_years() {
    engine::test::require_eq(
        engine::text::normalize_english_numbers(
            "May 5, 1905. June 1, 1850. July 4, 1776. March 3, 1900. April 2, 2005. August 9, 2100. 1219/1/1."),
        std::string(
            "May fifth nineteen oh five. June first eighteen fifty. July fourth seventeen seventy six. "
            "March third nineteen hundred. April second two thousand five. August ninth twenty one hundred. "
            "the first of january twelve nineteen."),
        "English four-digit years in dates");
}

void test_english_index_tts_style() {
    engine::text::EnglishTextNormalizationOptions options;
    options.expand_common_contractions = true;
    options.index_tts_punctuation = true;
    options.uppercase_ascii = true;
    options.verbalize_symbols = true;
    engine::test::require_eq(
        engine::text::normalize_english_text("What's DS4, R2D2, C++_x=y, and 4K？", options),
        std::string("WHAT IS DS FOUR, R TWO D TWO, C PLUS PLUS UNDERSCORE X EQUAL SIGN Y, AND FOUR K?"),
        "IndexTTS-style English alphanumeric and symbol normalization");
}

void test_japanese_katakana() {
    engine::test::require_eq(
        engine::text::normalize_japanese_text("こんにちは　ﾊﾟﾋﾟﾌﾟﾍﾟﾎﾟ？！..."),
        std::string("コンニチハ パピプペポ?!…"),
        "Japanese hiragana, half-width katakana, punctuation, and ellipsis normalization");
    engine::test::require_eq(
        engine::text::normalize_japanese_text("音声クローニング"),
        std::string("音声クローニング"),
        "Japanese kanji passthrough without dictionary dependency");
}

}  // namespace

int main() {
    try {
        test_english_numbers();
        test_english_dashed_and_dotted_dates();
        test_english_grouped_digits_and_large_numbers();
        test_english_ordinals_of_scales();
        test_english_four_digit_years();
        test_english_index_tts_style();
        test_japanese_katakana();
        std::cout << "text_normalization_test passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "text_normalization_test failed: " << ex.what() << "\n";
        return 1;
    }
}
