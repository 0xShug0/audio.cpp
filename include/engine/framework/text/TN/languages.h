#pragma once

#include "engine/framework/text/TN/language_pack.h"
#include "engine/framework/text/TN/number_words.h"
#include "engine/framework/text/TN/rendering.h"

#include <map>

namespace engine::text::normalization {

enum class PunctuationStyle { Preserve, Speech };
enum class ContractionReading { Preserve, Expand };
enum class SymbolReading { Preserve, Verbalize };
enum class VersionReading { Components, DigitsAfterFirst };
enum class EnglishYearReading { CalendarGroups, Cardinal };
enum class EnglishMoneyReading { Decimal, MajorMinor };
enum class EnglishDurationReading { Components, Conjoined };
struct UnitReading { std::string symbol; std::string singular; std::string plural; };
struct EnglishOptions {
    EnglishNumberFormat numbers;
    // Absent selects the full grammar; an explicit empty set preserves numbers.
    std::optional<std::vector<NumericClass>> numeric_classes;
    // Dr. is ambiguous between a title and an address suffix; callers may opt in.
    Lexicon abbreviations = {{"Mr.", "mister"}, {"Mrs.", "missus"},
        {"Ms.", "miz"}, {"e.g.", "for example"}, {"i.e.", "that is"},
        {"etc.", "et cetera"}, {"vs.", "versus"}, {"approx.", "approximately"},
        {"dept.", "department"}, {"U.S.", "United States"}, {"U.S.A.", "United States of America"},
        {"U.K.", "United Kingdom"}};
    Lexicon scale_suffixes;
    ElectronicReading electronic = ElectronicReading::Preserve;
    Lexicon address_words = {{"http", "h t t p"}, {"https", "h t t p s"}, {"www", "w w w"}, {"uk", "u k"}};
    Lexicon address_symbols = {{".", "dot"}, {"@", "at"}, {"/", "slash"}, {"_", "underscore"},
        {"-", "dash"}, {"+", "plus"}, {"?", "question mark"}, {"=", "equals"}, {"&", "and"},
        {"#", "hash"}, {":", "colon"}, {"%", "percent"}, {"~", "tilde"}, {"!", "exclamation mark"},
        {"$", "dollar sign"}, {"'", "apostrophe"}, {"(", "open parenthesis"}, {")", "close parenthesis"},
        {"*", "asterisk"}, {",", "comma"}, {";", "semicolon"}, {"^", "caret"}, {"`", "backtick"},
        {"{", "open brace"}, {"}", "close brace"}, {"|", "vertical bar"}};
    std::vector<UnitReading> units = {
        {"kg", "kilogram", "kilograms"}, {"g", "gram", "grams"}, {"km/h", "kilometer per hour", "kilometers per hour"},
        {"km", "kilometer", "kilometers"}, {"m", "meter", "meters"}, {"cm", "centimeter", "centimeters"},
        {"mm", "millimeter", "millimeters"}, {"h", "hour", "hours"}, {"min", "minute", "minutes"},
        {"s", "second", "seconds"}, {"ms", "millisecond", "milliseconds"}, {"L", "liter", "liters"}, {"ml", "milliliter", "milliliters"},
        {"°C", "degree Celsius", "degrees Celsius"}, {"°F", "degree Fahrenheit", "degrees Fahrenheit"},
        {"%", "percent", "percent"},
        {"Hz", "hertz", "hertz"}, {"kHz", "kilohertz", "kilohertz"},
        {"MHz", "megahertz", "megahertz"}, {"GHz", "gigahertz", "gigahertz"},
        {"B", "byte", "bytes"}, {"kB", "kilobyte", "kilobytes"},
        {"MB", "megabyte", "megabytes"}, {"GB", "gigabyte", "gigabytes"}, {"TB", "terabyte", "terabytes"},
        {"KiB", "kibibyte", "kibibytes"}, {"MiB", "mebibyte", "mebibytes"},
        {"GiB", "gibibyte", "gibibytes"}, {"TiB", "tebibyte", "tebibytes"},
        {"mL", "milliliter", "milliliters"},
        {"ML", "megaliter", "megaliters"},
        {"mph", "mile per hour", "miles per hour"},
        {"dB", "decibel", "decibels"},
        {"V", "volt", "volts"}, {"mV", "millivolt", "millivolts"}, {"kV", "kilovolt", "kilovolts"},
        {"W", "watt", "watts"}, {"kW", "kilowatt", "kilowatts"}, {"MW", "megawatt", "megawatts"},
        {"A", "ampere", "amperes"}, {"mA", "milliampere", "milliamperes"}, {"kA", "kiloampere", "kiloamperes"},
        {"Pa", "pascal", "pascals"}, {"kPa", "kilopascal", "kilopascals"}, {"MPa", "megapascal", "megapascals"},
        {"‰", "per thousand", "per thousand"},
        {"tsp", "teaspoon", "teaspoons"},
        {"tbsp", "tablespoon", "tablespoons"},
        {"Ω", "ohm", "ohms"},
        {"kΩ", "kiloohm", "kiloohms"},
        {"MΩ", "megaohm", "megaohms"},
        {"m/s", "meter per second", "meters per second"},
        {"mm²", "square millimeter", "square millimeters"},
        {"mm2", "square millimeter", "square millimeters"},
        {"mm³", "cubic millimeter", "cubic millimeters"},
        {"mm3", "cubic millimeter", "cubic millimeters"},
        {"cm²", "square centimeter", "square centimeters"},
        {"cm2", "square centimeter", "square centimeters"},
        {"cm³", "cubic centimeter", "cubic centimeters"},
        {"cm3", "cubic centimeter", "cubic centimeters"},
        {"m²", "square meter", "square meters"},
        {"m2", "square meter", "square meters"},
        {"m³", "cubic meter", "cubic meters"},
        {"m3", "cubic meter", "cubic meters"},
        {"km²", "square kilometer", "square kilometers"},
        {"km2", "square kilometer", "square kilometers"},
        {"km³", "cubic kilometer", "cubic kilometers"},
        {"km3", "cubic kilometer", "cubic kilometers"},
        {"kg/m²", "kilogram per square meter", "kilograms per square meter"},
        {"kg/m2", "kilogram per square meter", "kilograms per square meter"},
        {"kg/cm²", "kilogram per square centimeter", "kilograms per square centimeter"},
        {"kg/cm2", "kilogram per square centimeter", "kilograms per square centimeter"},
        {"g/m²", "gram per square meter", "grams per square meter"},
        {"g/m2", "gram per square meter", "grams per square meter"},
        {"g/cm²", "gram per square centimeter", "grams per square centimeter"},
        {"g/cm2", "gram per square centimeter", "grams per square centimeter"},
        {"mg/m²", "milligram per square meter", "milligrams per square meter"},
        {"mg/m2", "milligram per square meter", "milligrams per square meter"},
        {"mg/cm²", "milligram per square centimeter", "milligrams per square centimeter"},
        {"mg/cm2", "milligram per square centimeter", "milligrams per square centimeter"},
        {"m/s²", "meter per second squared", "meters per second squared"},
        {"m/s2", "meter per second squared", "meters per second squared"},
        {"bit", "bit", "bits"}, {"kbit", "kilobit", "kilobits"},
        {"Mbit", "megabit", "megabits"}, {"Gbit", "gigabit", "gigabits"}, {"Tbit", "terabit", "terabits"}
    };
    VersionReading versions = VersionReading::Components;
    DateOrder date_order = DateOrder::ISO;
    EnglishMoneyReading money = EnglishMoneyReading::MajorMinor;
    EnglishYearReading years = EnglishYearReading::CalendarGroups;
    EnglishDurationReading duration = EnglishDurationReading::Components;
    NumericCompounds compounds = NumericCompounds::Preserve;
    PunctuationStyle punctuation = PunctuationStyle::Preserve;
    // Expand installs the ambiguous apostrophe-s -> is interpretation. It runs
    // only with RuleSelection::IncludeHeuristics; other contractions stay literal.
    ContractionReading contractions = ContractionReading::Preserve;
    SymbolReading symbols = SymbolReading::Preserve;
    std::vector<RenderingAlternative> number_patterns = {};
    std::vector<RenderingAlternative> time_patterns = {};
    std::vector<RenderingAlternative> date_patterns = {};
    std::vector<RenderingAlternative> money_patterns = {};
    // These keys keep exact case; other abbreviation entries are case-insensitive.
    std::vector<std::string> case_sensitive_abbreviations = {"Dr.", "Mr.", "Mrs.", "Ms."};
};

enum class JapaneseScript { Preserve, Katakana };
struct JapaneseOptions {
    JapaneseScript script = JapaneseScript::Preserve;
    PunctuationStyle punctuation = PunctuationStyle::Preserve;
    std::optional<std::vector<NumericClass>> numeric_classes;
    std::vector<RenderingAlternative> time_patterns = {};
    std::map<std::string, UnitAffixes> units = {};
};

// Common entry point for built-in primary-language tags. It never substitutes
// another language. Custom packs use the same Language/Frontend interface.
bool has_language(std::string_view tag);
Language make_language(std::string_view tag);

Language english(EnglishOptions options = {});
Language japanese(JapaneseOptions options = {});
enum class PinyinStyle { Preserve, CanonicalV };
// Spoken uses 二百, 两千 and 兆, reads identifiers digit by digit,
// and applies conversational classifier and signed quantity readings.
enum class ChineseNumerals { Standard, Spoken };
struct ChineseOptions {
    NumericCompounds compounds = NumericCompounds::Preserve;
    PunctuationStyle punctuation = PunctuationStyle::Preserve;
    PinyinStyle pinyin = PinyinStyle::Preserve;
    // Symbol-keyed readings: assign to replace, insert to extend, erase to
    // remove. Replacing the whole map replaces the complete vocabulary.
    std::map<std::string, UnitAffixes> units = {
        {"%", {"百分之", ""}}, {"km/h", {"每小时", "公里"}},
        {"°C", {"摄氏", "度"}}, {"°F", {"华氏", "度"}},
        {"kg", {"", "千克"}}, {"g", {"", "克"}}, {"km", {"", "千米"}}, {"m", {"", "米"}},
        {"cm", {"", "厘米"}}, {"mm", {"", "毫米"}}, {"L", {"", "升"}}, {"mL", {"", "毫升"}},
        {"B", {"", "字节"}}, {"kB", {"", "千字节"}}, {"MB", {"", "兆字节"}},
        {"GB", {"", "千兆字节"}}, {"TB", {"", "太字节"}}
    };
    std::optional<std::vector<NumericClass>> numeric_classes;
    std::vector<RenderingAlternative> time_patterns = {};
    ChineseNumerals numerals = ChineseNumerals::Standard;
};
Language chinese(ChineseOptions options = {});
Language danish();
struct FrenchOptions {
    LargeNumberReading large = LargeNumberReading::Digits;
    DateOrder date_order = DateOrder::DayMonthYear;
    std::optional<std::vector<NumericClass>> numeric_classes;
};
Language french(FrenchOptions options = {});
struct GermanOptions { LargeNumberReading large = LargeNumberReading::Digits; Inflection inflection; };
Language german(GermanOptions options = {});
struct SpanishOptions {
    LargeNumberReading large = LargeNumberReading::Digits;
    std::optional<std::vector<NumericClass>> numeric_classes = std::nullopt;
};
Language spanish(SpanishOptions options = {});
struct KoreanOptions {
    LargeNumberReading large = LargeNumberReading::Digits;
    std::optional<std::vector<NumericClass>> numeric_classes = std::nullopt;
};
Language korean(KoreanOptions options = {});
struct RussianUnitReading {
    std::string symbol;
    std::array<std::string, 3> forms; // singular, genitive singular, genitive plural
    GrammaticalGender gender;
};
struct RussianOptions {
    Inflection inflection;
    LargeNumberReading large = LargeNumberReading::Error;
    std::vector<RussianUnitReading> extra_units;
};
Language russian(RussianOptions options = {});
struct ItalianOptions {
    LargeNumberReading large = LargeNumberReading::Digits;
    std::optional<std::vector<NumericClass>> numeric_classes = std::nullopt;
};
Language italian(ItalianOptions options = {});
struct TurkishOptions { LargeNumberReading large = LargeNumberReading::Digits; };
Language turkish(TurkishOptions options = {});
struct DutchOptions { LargeNumberReading large = LargeNumberReading::Digits; };
Language dutch(DutchOptions options = {});
struct HungarianOptions { LargeNumberReading large = LargeNumberReading::Digits; Inflection inflection; };
Language hungarian(HungarianOptions options = {});
struct CzechOptions { LargeNumberReading large = LargeNumberReading::Digits; Inflection inflection; };
Language czech(CzechOptions options = {});
struct VietnameseOptions { LargeNumberReading large = LargeNumberReading::Error; };
Language vietnamese(VietnameseOptions options = {});
struct HindiOptions { LargeNumberReading large = LargeNumberReading::Error; };
Language hindi(HindiOptions options = {});
struct ArabicOptions { LargeNumberReading large = LargeNumberReading::Error; Inflection inflection; };
Language arabic(ArabicOptions options = {});

}  // namespace engine::text::normalization
