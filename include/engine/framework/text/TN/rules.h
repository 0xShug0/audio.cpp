#pragma once

#include "engine/framework/text/TN/frontend.h"

#include <array>
#include <cstdint>
#include <regex>
#include <utility>

namespace engine::text::normalization {

enum class WordBoundary { None, Before, After, Both };
enum class CaseMatch { Exact, Insensitive };
enum class DelimiterNesting { Flat, Balanced };
enum class QuantityBoundary { UnicodeWord, AsciiWord, None };
enum class NumericCompounds { Preserve, SplitPunctuation };
enum class DateOrder { ISO, MonthDayYear, DayMonthYear };
enum class ElectronicReading { Preserve, Verbalize };

// CLDR primary grouping is the rightmost integer group; secondary repeats to
// its left. The leading group may contain fewer secondary-group digits.
struct DigitGrouping { size_t primary = 3; size_t secondary = 3; };

struct NumericSyntax {
    std::string decimal = ".";
    std::vector<std::string> groupings = {","};
    DigitGrouping grouping;
    DateOrder date_order = DateOrder::ISO;
    std::vector<std::string> year_suffixes;
    NumericCompounds compounds = NumericCompounds::Preserve;
    QuantityBoundary quantity_boundary = QuantityBoundary::UnicodeWord;
    std::vector<std::pair<std::string, std::string>> currencies;
    std::vector<std::pair<std::string, std::string>> units;
    std::vector<std::pair<std::string, std::string>> scales;
    // Explicit compound-duration spellings mapped to canonical measurement units.
    // At least two number/unit components are required; standalone units remain measurements.
    std::vector<std::pair<std::string, std::string>> duration_units;
    // Known suffixes stay literal when ordinal reading is not selected;
    // their integer part must not be mistaken for a standalone cardinal.
    std::vector<std::string> ordinal_suffixes;
    // Anchored regex grammar compiled once by numeric_rules. Languages may
    // replace the grouping syntax; parsing/rendering still use Telephone.
    std::string telephone_pattern = R"((?:\+?[0-9]{1,3}[- .])?(?:\([0-9]{3}\)[- .]?|[0-9]{3}[- .])[0-9]{3}[- .][0-9]{4}|[0-9]{3}-[0-9]{4})";
    // Case-sensitive aliases confined to money quantities (e.g. M -> million).
    std::vector<std::pair<std::string, std::string>> money_scales = {};
    // Optional native validation; input is the canonical integer digit string.
    std::function<std::string(std::string_view)> ordinal_suffix = {};
    // Optional written hour/minute/second unit spellings for explicit clocks.
    // Empty leaves the colon grammar unchanged. Bound to input Unicode form.
    std::array<std::string, 3> clock_units = {};
};

// Rules own their compiled patterns/data. They are reusable and never compile
// an expression per request. Regex matching is anchored at the current cursor.
using RegexParser = std::function<std::optional<Value>(const std::cmatch &, const Context &)>;
Rule regex_rule(std::string name, int priority, std::string pattern, RegexParser parse,
    std::regex::flag_type flags = std::regex::ECMAScript);
using Lexicon = std::vector<std::pair<std::string, std::string>>;
Rule lexicon_rule(std::string name, int priority, Lexicon entries,
    WordBoundary boundary = WordBoundary::Both, CaseMatch letter_case = CaseMatch::Insensitive);
// Whole-letter-token segmentation with complete dictionary coverage. Fewest
// segments wins; ties prefer the shorter leading segment. Known whole words and
// incomplete parses stay unchanged. Always a contextual heuristic.
Rule word_segmentation_rule(std::string name, int priority, Lexicon entries,
    CaseMatch letter_case = CaseMatch::Insensitive, std::string separator = " ");
Rule literal_rule(std::string name, int priority, std::string input, std::string output,
    WordBoundary boundary = WordBoundary::Both, CaseMatch letter_case = CaseMatch::Exact);
using CodepointMapping = std::function<std::optional<std::string>(uint32_t)>;
Rule codepoint_rule(std::string name, int priority, CodepointMapping mapping);
using CodepointPredicate = std::function<bool(uint32_t)>;
Rule repetition_rule(std::string name, int priority, CodepointPredicate accepts,
    size_t minimum, size_t retained);
Rule delimited_rule(std::string name, std::string opening, std::string closing,
    DelimiterNesting nesting = DelimiterNesting::Balanced);

enum class DateYearSeparator { Comma, Whitespace };
struct NamedDateSyntax {
    std::vector<std::pair<std::string, int>> months;
    DateOrder order = DateOrder::MonthDayYear;
    std::vector<DateYearSeparator> year_separators = {DateYearSeparator::Comma};
    std::vector<std::string> year_suffixes;
    // Optional language-specific suffix for a day (e.g. st/nd/rd/th).
    // Compiled once for days 1..31; bare day digits remain accepted.
    std::function<std::string(int)> ordinal_suffix;
    // Optional whole words between date fields, in addition to bare whitespace.
    // Both tables are bound to the Frontend's Unicode form with the month data.
    std::vector<std::string> day_month_words = {};
    std::vector<std::string> year_prefixes = {};
};
// Horizontal-whitespace-separated month names and day fields. The same
// Unicode digit scanner and Gregorian validator serve every language.
Rule named_date_rule(std::string name, int priority, NamedDateSyntax syntax);

// Shared Unicode word/digit/symbol lexer for explicitly identified names/codes.
// Numeric runs default to digit reading and never pass through floating point.
Identifier identifier_parts(std::string_view text, NumberReading numbers = NumberReading::Digits);
// Compact leaf filenames with caller-declared extensions, not filesystem paths.
// Inferring a filename from a dotted name is always a contextual heuristic.
Rule filename_rule(std::string name, int priority, std::vector<std::string> extensions,
    NumberReading numbers = NumberReading::Digits);

// Common structure recognition, independent of the language that renders it.
// Recognition precedence: date/time, currency/measurement, phone/version,
// fraction/ordinal, decimal/cardinal. Explicit date policy resolves ambiguous
// day/month ordering. Unsupported or invalid compound forms remain whole.
std::optional<Match> recognize_number(const Context & context, const NumericSyntax & syntax = {});
using InflectionLexicon = std::vector<std::pair<std::string, Inflection>>;
// Apply caller-declared numeral agreement before a following whole-word entry.
// Adjacency is contextual inference; the rule is always opt-in.
Rule number_agreement_rule(std::string name, int priority, NumericSyntax syntax,
    InflectionLexicon following_words, CaseMatch letter_case = CaseMatch::Insensitive);
// Gregorian calendar validation shared by numeric and lexical date grammars.
bool valid_date(int year, int month, int day);
// ASCII dot-atom email and HTTP(S) URLs; bare-domain inference is a separate
// ContextHeuristic rule. No network access, decoding or punctuation guessing.
std::vector<Rule> electronic_rules(ElectronicReading reading = ElectronicReading::Verbalize);
enum class NumericClass { Number, Integer, Ordinal, Fraction, Date, Time, Duration, Money, Measurement, Telephone, Version, Range, MixedFraction };
// A separately named telephone grammar; keeps the language's existing typed
// rendering and always requires heuristic opt-in.
Rule telephone_rule(std::string name, int priority, std::string pattern);
std::vector<Rule> numeric_rules(NumericSyntax syntax = {}, std::vector<NumericClass> classes = {
    NumericClass::Number, NumericClass::Ordinal, NumericClass::Fraction, NumericClass::Date,
    NumericClass::Time, NumericClass::Duration, NumericClass::Money, NumericClass::Measurement, NumericClass::Telephone, NumericClass::Version});

// Common language grammar: numeric classes plus protected or classified
// electronic addresses. Number-only consumers can still use numeric_rules.
std::vector<Rule> syntax_rules(NumericSyntax numbers = {},
    std::optional<std::vector<NumericClass>> classes = std::nullopt,
    ElectronicReading electronic = ElectronicReading::Preserve);

// Context vocabulary maps a written label to its spoken prefix, including
// any desired separator/article. A required reading selects cardinal/ordinal
// morphology through the language's existing Number renderer. Canonical Latin
// uppercase Roman notation I..MMMCMXCIX only; always a contextual heuristic.
Rule roman_number_rule(std::string name, int priority, Lexicon labels,
    NumberReading reading, Inflection inflection = {});

// Caller-supplied spoken forms; recognition remains independent of language.
// Operators require numeric operands on both sides; a unary sign is not an
// operator match. Scale suffix inference is heuristic and must be opted into.
enum class ExpressionOperands { Numbers, SingleLetterVariables };
// Complete flat expressions; typed operands reuse the language renderer. The
// operator lexicon supplies spoken forms. Variables are an explicit grammar
// choice, not a rule that rewrites punctuation throughout ordinary prose.
Rule expression_rule(std::string name, int priority, Lexicon readings,
    NumericSyntax syntax = {}, ExpressionOperands operands = ExpressionOperands::Numbers);
Rule numeric_operator_rule(std::string name, int priority, Lexicon readings, NumericSyntax syntax = {});
Rule scaled_number_rule(std::string name, int priority, NumericSyntax syntax, Lexicon suffixes,
    CaseMatch letter_case = CaseMatch::Exact);

bool word_boundary_before(std::string_view text, size_t offset);
bool word_boundary_after(std::string_view text, size_t offset);
bool word_boundary(std::string_view text, size_t offset);

}  // namespace engine::text::normalization
