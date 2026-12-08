#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace engine::text::normalization {

enum class UnicodeForm { Preserve, NFC, NFD, NFKC, NFKD };
std::string normalize_unicode(std::string_view text, UnicodeForm form);

// CollapseBreaks preserves plain-space runs, including at document edges, but
// replaces an entire whitespace run containing any non-space character by one space.
enum class Whitespace { Preserve, Collapse, PreserveLines, CollapseBreaks };
enum class LetterCase { Preserve, Lower, Upper };
enum class RuleSelection { ExplicitOnly, IncludeHeuristics };
enum class RuleBasis { ExplicitSyntax, ContextHeuristic };
enum class NumberReading { Cardinal, Ordinal, Digits };

struct TerminalPunctuation {
    std::string append;
    std::vector<std::string> accepted;
};

class Spacing;

struct Options {
    UnicodeForm unicode = UnicodeForm::NFC;
    Whitespace whitespace = Whitespace::Collapse;
    LetterCase letter_case = LetterCase::Preserve;
    RuleSelection rules = RuleSelection::ExplicitOnly;
    std::optional<TerminalPunctuation> terminal = std::nullopt;
    std::shared_ptr<const Spacing> spacing;
};

// Digits are stored as text: recognition never overflows a machine integer,
// loses leading zeroes, or rounds a decimal through floating point.
enum class GrammaticalCase { Nominative, Genitive, Dative, Accusative, Instrumental, Prepositional };
enum class GrammaticalGender { Masculine, Feminine, Neuter };
enum class NumeralUse { Standalone, Attributive };
// Only supplied dimensions are requested. Language grammars choose defaults
// for absent dimensions and reject requested forms they cannot realize.
struct Inflection {
    std::optional<GrammaticalCase> grammatical_case = std::nullopt;
    std::optional<GrammaticalGender> gender = std::nullopt;
    std::optional<NumeralUse> use = std::nullopt;
    bool empty() const noexcept { return !grammatical_case && !gender && !use; }
};

struct Number {
    std::string integer;
    std::string fraction;
    bool negative = false;
    NumberReading reading = NumberReading::Cardinal;
    Inflection inflection = {};
};
struct AffixedNumber { std::string prefix; Number number; std::string suffix; };
struct NumberRange { Number first; Number last; };
struct Fraction { Number numerator; Number denominator; };
struct MixedFraction { Number whole; Fraction fraction; };
struct Email { std::string local; std::string domain; };
struct Url { std::string scheme; std::string host; std::string tail; };
struct IdentifierWord { std::string text; };
struct IdentifierSymbol { std::string text; };
using IdentifierPart = std::variant<IdentifierWord, IdentifierSymbol, Number>;
struct Identifier { std::vector<IdentifierPart> parts; };
struct Money { Number amount; std::string currency; std::string scale; };
struct Measurement { Number amount; std::string unit; };
// A range whose trailing quantity supplies the unit/currency for both bounds.
// Numbers remain exact; the quantity owns its ordinary amount and unit grammar.
struct QuantityRange { Number first; std::variant<Money, Measurement> last; };
struct Duration { std::vector<Measurement> components; };
enum class DateNotation { Numeric, MonthName };
struct Date {
    int year = 0;
    int month = 0;
    int day = 0;
    DateNotation notation = DateNotation::Numeric;
};
enum class TimeNotation { Clock, HourOnly };
struct Time { int hour = 0; int minute = 0; std::optional<int> second; std::string meridiem; TimeNotation notation = TimeNotation::Clock; };
struct Telephone { std::vector<std::string> groups; bool international = false; };
struct Version { std::vector<std::string> components; };
struct Expansion { std::string text; };
struct Protected { std::string text; };
using Value = std::variant<Number, AffixedNumber, NumberRange, Fraction, MixedFraction, Email, Url, Identifier, Money, Measurement, QuantityRange, Duration, Date, Time, Telephone, Version, Expansion, Protected>;

enum class TextScope { Input, Segment };
struct Context {
    std::string_view text;
    size_t offset;
    // Set during verbalization; recognizers receive zero.
    size_t length = 0;
    RuleSelection selection = RuleSelection::ExplicitOnly;
    // Rewrite phases may receive only the text between protected spans.
    TextScope scope = TextScope::Input;
    // Borrowed only during structural rewrites; returns a raw protected span's
    // length at the supplied offset, or zero. Never retained by a rule.
    const std::function<size_t(size_t)> * protected_length = nullptr;
};
struct Match {
    size_t length;
    Value value;
};
using Recognizer = std::function<std::optional<Match>(const Context &)>;
using Verbalizer = std::function<std::string(const Value &, const Context &)>;

enum class RulePhase { Protect, Prepare, ProtectPrepared, Recognize, Format, Structure };
struct Rule {
    std::string name;
    int priority = 0;
    // The sole binding operation. Frontend owns the resulting matcher.
    std::function<Recognizer(UnicodeForm)> bind;
    RulePhase phase = RulePhase::Recognize;
    RuleBasis basis = RuleBasis::ExplicitSyntax;
    // Structure/Prepare/Format may have explicitly ordered passes. Protection
    // and semantic recognition always run once and must use pass zero.
    size_t pass = 0;
    Rule() = default;
    Rule(std::string name, int priority, Recognizer matcher,
        RulePhase phase = RulePhase::Recognize, RuleBasis basis = RuleBasis::ExplicitSyntax, size_t pass = 0);
    Rule(std::string name, int priority, std::function<Recognizer(UnicodeForm)> binding,
        RulePhase phase = RulePhase::Recognize, RuleBasis basis = RuleBasis::ExplicitSyntax, size_t pass = 0);
};

// All callbacks and captured resources belong to this definition. They must
// support const concurrent calls if the frontend is shared across threads.
struct Language {
    std::string tag;
    std::vector<Rule> rules;
    // Required for typed semantic values, optional for lexical-only rule packs.
    // Expansion and Protected are handled by the engine itself.
    Verbalizer verbalize;
};

struct Profile {
    Language language;
    Options options;
};

struct Span {
    size_t begin;
    size_t end;
    std::string rule;
    std::string text;
    RulePhase phase = RulePhase::Recognize;
};
struct Result {
    // Byte offsets in spans refer to this Unicode-prepared input, not the raw
    // caller input. Protected spans retain their original bytes.
    std::string prepared_text;
    // Recognition trace before output formatting/case/whitespace. Formatting
    // may change text lengths, so these are not final-output offsets.
    std::vector<Span> spans;
    std::string output;
    std::string text() const;
};

// Construct once in the model frontend/session; reuse for every request.
// Existing normalization helpers and callers are unaffected by this API.
class Frontend {
public:
    explicit Frontend(Language language, Options options = {});
    explicit Frontend(Profile profile);
    Result analyze(std::string_view text) const;
    std::string normalize(std::string_view text) const;
    const std::string & language() const noexcept;

private:
    Language language_;
    Options options_;
    std::vector<Recognizer> matchers_;
};

}  // namespace engine::text::normalization
