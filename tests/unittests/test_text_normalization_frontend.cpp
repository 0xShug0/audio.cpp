#include "engine/framework/text/preparation.h"
#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/TN/rules.h"
#include "engine/framework/text/TN/rule_builders_internal.h"
#include "engine/framework/text/TN/languages.h"
#include "engine/framework/text/TN/text_rules.h"
#include "engine/framework/text/TN/layout.h"
#include "engine/framework/debug/trace.h"
#include "test_assert.h"

#include <chrono>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>

namespace n = engine::text::normalization;
using engine::test::require_eq;

namespace {
// Compose the two public stages for tests that explicitly preserve annotations.
std::string format_unprotected(const n::Result & result, n::PreparationOptions options) {
    options.unicode = n::UnicodeForm::Preserve;
    std::string output;
    for (const auto & span : result.spans) {
        if (span.phase != n::RulePhase::Recognize) {
            output += span.text;
            continue;
        }
        const auto whitespace = options.whitespace;
        if (whitespace == n::Whitespace::Collapse) options.whitespace = n::Whitespace::Preserve;
        output += n::prepare_text(span.text, options);
        options.whitespace = whitespace;
    }
    return output;
}

struct LanguageCase { const char * tag; const char * twelve; };
constexpr LanguageCase language_cases[] = {
    {"en", "twelve"}, {"fr", "douze"}, {"zh", "十二"}, {"ja", "十二"},
    {"de", "zwölf"}, {"es", "doce"}, {"it", "dodici"}, {"ko", "십이"},
    {"ru", "двенадцать"}, {"tr", "on iki"}, {"nl", "twaalf"}, {"da", "tolv"},
    {"hu", "tizenkettő"}, {"cs", "dvanáct"}, {"vi", "mười hai"}, {"hi", "बारह"}, {"ar", "اثنا عشر"}
};

n::Language literal_language(std::vector<n::Rule> rules = {}) {
    return {"test", std::move(rules), [](const n::Value & v, const n::Context &) {
        return std::get<n::Expansion>(v).text;
    }};
}
void test_flat_rule_batches() {
    auto language = n::english();
    language.add_rules({
        {n::Literal, 100, "GPU", "graphics processor"},
        {n::Literal, 100, "price", "$5"},
        {n::Regex, 90, R"(Ch\. ([0-9]+))", "chapter $1"},
        {n::Regex, 150, R"(ID([0-9]+))", "$1"},
        {n::Protect, 200, R"(<laugh/>)"},
        {n::Regex, 100, R"(~([0-9]+))",
            [](const std::cmatch & match, const n::Context &) -> std::optional<n::Value> {
                return n::Number{match[1].str(), ""};
            }}
    });
    language.add_rules({{n::Literal, 100, "CPU", "processor"}});
    const n::Frontend frontend(language);
    require_eq(frontend.normalize("GPU Ch. 12 ~7 price ID23 <laugh/> CPU"),
        std::string("graphics processor chapter 12 seven $5 23 <laugh/> processor"),
        "flat batches combine literal text, regex captures, typed callbacks and protection");
    require_eq(frontend.normalize("GPUs GPU"), std::string("GPUs graphics processor"),
        "flat literals retain whole-word matching");
    require_eq(frontend.normalize("Ch. 8 GPU"), std::string("chapter 8 graphics processor"),
        "compiled batch rules are reused without reprocessing their output");
    bool rejected = false;
    try { language.add_rules({{n::Literal, 100, "bad", "added"}, {n::Regex, 100, "(", "invalid"}}); }
    catch (const std::regex_error &) { rejected = true; }
    require_eq(rejected, true, "malformed regex fails explicitly when constructing the batch");
    require_eq(n::Frontend(language).normalize("bad"), std::string("bad"),
        "failed batch construction does not partially add rules");
}

void test_original_normalization_pairs() {
    // The original inputs and expected strings are retained verbatim. Each
    // frontend corresponds to the original helper/options, with no per-case rules.
    enum class OriginalCase { Numbers, Style, Japanese };
    struct Case { OriginalCase kind; const char * input; const char * expected; const char * label; };
    const Case cases[] = {
        {OriginalCase::Numbers, "On March 3rd, 2026, uptime was 99.5%.",
         "On March third twenty twenty six, uptime was ninety nine point five percent.", "English dates and percentages"},
        {OriginalCase::Numbers, "Use 1/2 now and 123456789012345678901 later.",
         "Use one half now and one two three four five six seven eight nine zero one two three four five six seven eight nine zero one later.", "English fraction and overflow-safe long digit spelling"},
        {OriginalCase::Numbers, "Use DS4, R2D2, and 4K video.",
         "Use DS four, R two D two, and four K video.", "English letter-digit token verbalization"},
        {OriginalCase::Numbers, "Born 2012-01-05, moved 2024.05.06 and left 2024/10/01.",
         "Born the fifth of january twenty twelve, moved the sixth of may twenty twenty four and left the first of october twenty twenty four.", "English dates with dashes and dots"},
        {OriginalCase::Numbers, "From 2024-5-6 to (2024.10.01).",
         "From the sixth of may twenty twenty four to (the first of october twenty twenty four).", "English dashed and dotted dates with one-digit parts and brackets"},
        {OriginalCase::Numbers, "About 1,500 people paid $2,000,000, or 1,500.25 each.",
         "About one thousand five hundred people paid two million dollars, or one thousand five hundred point two five each.", "English thousands separators"},
        {OriginalCase::Numbers, "The city has 1500000 people and 7000000000 neighbors.",
         "The city has one million five hundred thousand people and seven billion neighbors.", "English cardinals of a million and more"},
        {OriginalCase::Numbers, "Not grouped: 12,5 and 1,2,3 and 1,500,25 on May 5,2026.",
         "Not grouped: twelve,five and one,two,three and one,five hundred,twenty five on May fifth twenty twenty six.", "English comma runs that are not thousands separators"},
        {OriginalCase::Numbers, "The 100th, 1000th, 1100th, 2000th and 100000th visitors.",
         "The one hundredth, one thousandth, one thousand one hundredth, two thousandth and one hundred thousandth visitors.", "English ordinals that end on a scale word"},
        {OriginalCase::Numbers, "The 1001st, 1021st and 1999th visitors.",
         "The one thousand first, one thousand twenty first and one thousand nine hundred ninety ninth visitors.", "English ordinals above a thousand"},
        {OriginalCase::Numbers, "The 1,000th, 1,000,000th and 2500000th visitors.",
         "The one thousandth, one millionth and two million five hundred thousandth visitors.", "English ordinals with thousands separators and of a million and more"},
        {OriginalCase::Numbers, "Use 1/1000, 2/1000, 3/2000, 1/1100 and 7/1000000 of it.",
         "Use one one thousandth, two one thousandths, three two thousandths, one one thousand one hundredth and seven one millionths of it.", "English fractions whose denominator ends on a scale word"},
        {OriginalCase::Numbers, "May 5, 1905. June 1, 1850. July 4, 1776. March 3, 1900. April 2, 2005. August 9, 2100. 1219/1/1.",
         "May fifth nineteen oh five. June first eighteen fifty. July fourth seventeen seventy six. "
            "March third nineteen hundred. April second two thousand five. August ninth twenty one hundred. "
            "the first of january twelve nineteen.", "English four-digit years in dates"},
        {OriginalCase::Style, "What's DS4, R2D2, C++_x=y, and 4K？",
         "WHAT IS DS FOUR, R TWO D TWO, C PLUS PLUS UNDERSCORE X EQUAL SIGN Y, AND FOUR K?", "IndexTTS-style English alphanumeric and symbol normalization"},
        {OriginalCase::Japanese, "こんにちは　ﾊﾟﾋﾟﾌﾟﾍﾟﾎﾟ？！...",
         "コンニチハ パピプペポ?!…", "Japanese hiragana, half-width katakana, punctuation, and ellipsis normalization"},
        {OriginalCase::Japanese, "音声クローニング",
         "音声クローニング", "Japanese kanji passthrough without dictionary dependency"},
    };
    n::EnglishOptions numbers;
    numbers.abbreviations.clear();
    numbers.money = n::EnglishMoneyReading::Decimal;
    numbers.compounds = n::NumericCompounds::SplitPunctuation;
    const n::Frontend english(n::english(numbers));
    auto style = numbers;
    style.contractions = n::ContractionReading::Expand;
    style.punctuation = n::PunctuationStyle::Speech;
    style.symbols = n::SymbolReading::Verbalize;
    n::PreparationOptions style_options;
    style_options.letter_case = n::LetterCase::Upper;
    n::Options selection; selection.rules = n::RuleSelection::IncludeHeuristics;
    const n::Frontend styled(n::english(style), selection);
    n::JapaneseOptions japanese;
    japanese.numeric_classes = std::vector<n::NumericClass>{};
    japanese.script = n::JapaneseScript::Katakana;
    japanese.punctuation = n::PunctuationStyle::Speech;
    const n::Frontend ja(n::japanese(japanese));
    size_t failures = 0;
    for (const auto & entry : cases) {
        try {
            const auto & frontend = entry.kind == OriginalCase::Numbers ? english :
                entry.kind == OriginalCase::Style ? styled : ja;
            require_eq(n::prepare_text(frontend.normalize(entry.input), entry.kind == OriginalCase::Style ? style_options : n::PreparationOptions{}), std::string(entry.expected), entry.label);
        } catch (const std::exception & error) {
            ++failures;
            std::cerr << "original pair failed: " << entry.label << ": " << error.what() << '\n';
        }
    }
    std::cout << "original_pairs.total=" << std::size(cases) << " original_pairs.failed=" << failures << '\n';
    require_eq(failures, size_t{0}, "all original input/expected-output pairs through the new frontend");
}

void test_telephone_grouping() {
    n::Options options;
    options.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(n::english(), options).normalize("Call 135-4567-8900."),
        std::string("Call one three five, four five six seven, eight nine zero zero."),
        "shared telephone grammar accepts three-four-four grouping");
    require_eq(n::Frontend(n::chinese(), options).normalize("电话135-4567-8900。"),
        std::string("电话一三五四五六七八九零零。"),
        "Chinese telephone grouping remains unchanged after grammar promotion");
}

void test_minimal_preparation() {
    const n::Frontend linguistic(n::english());
    require_eq(linguistic.normalize("  Cafe\u0301\t12  "), std::string("  Cafe\u0301\ttwelve  "),
               "linguistic TN preserves original Unicode and whitespace");
    require_eq(linguistic.normalize(n::prepare_text("  Cafe\u0301\t12  ")), std::string("Café twelve"),
               "explicit preparation before linguistic TN");
    n::PreparationOptions options;
    options.letter_case = n::LetterCase::Upper;
    const std::string text = "  Café 12 \"quoted\" C++\n next.  ";
    const auto prepared = n::prepare_text(text, options);
    require_eq(prepared, std::string("CAFÉ 12 \"QUOTED\" C++ NEXT."),
               "rule-free preparation changes only configured Unicode, case and whitespace");
    require_eq(n::prepare_text(prepared, options), prepared, "minimal preparation is idempotent");
    require_eq(n::prepare_text(text, n::LetterCase::Upper), prepared,
               "shared preparation uses the same configured framework behavior");
    require_eq(n::prepare_text(prepared, n::LetterCase::Upper), prepared,
               "shared preparation is safe on already-prepared text");
    n::PreparationOptions preserve;
    preserve.unicode = n::UnicodeForm::Preserve;
    preserve.whitespace = n::Whitespace::Preserve;
    require_eq(n::prepare_text(text, preserve), text, "minimal preparation can preserve input exactly");
    bool rejected = false;
    try { n::prepare_text(std::string(1, static_cast<char>(0xff)), options); }
    catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "minimal preparation explicitly rejects malformed UTF-8");
}

void test_lexical_context_wrapper() {
    auto language = n::english();
    auto rule = n::internal::literal_rule("contextual", 100, "Café", "coffee");
    auto bind = std::move(rule.bind);
    int bindings = 0;
    rule.bind = [bind = std::move(bind), &bindings](n::UnicodeForm form) -> n::Recognizer {
        ++bindings;
        return [recognize = bind(form)](const n::Context & context) -> std::optional<n::Match> {
            if (context.offset == 0) return std::nullopt;
            return recognize(context);
        };
    };
    language.add_rules({std::move(rule)});
    n::Options options; options.lexicon_form = n::UnicodeForm::NFKD;
    const n::Frontend frontend(std::move(language), options);
    for (int i = 0; i < 2; ++i)
        require_eq(frontend.normalize(n::normalize_unicode("Café then Café", options.lexicon_form)), std::string("Cafe\u0301 then coffee"),
            "frontend binding retains contextual conditions and Unicode preparation");
    require_eq(bindings, 1, "a rule binds once per frontend, never per request");
}

void test_composite_unicode_compilation() {
    n::Options options; options.lexicon_form = n::UnicodeForm::NFKD;
    const auto date = n::Frontend(n::french(), options).analyze(n::normalize_unicode("3 février 2026", options.lexicon_form));
    bool whole_date = false;
    for (const auto & span : date.spans)
        whole_date = whole_date || (span.rule == "date.month_name" && span.begin == 0 && span.end == date.prepared_text.size());
    n::Inflection feminine; feminine.gender = n::GrammaticalGender::Feminine;
    auto language = n::french();
    language.add_rules({n::number_agreement_rule("agreement", 100, {}, {{"étudiante", feminine}})});
    options.rules = n::RuleSelection::IncludeHeuristics;
    const auto agreement = n::Frontend(std::move(language), options).normalize(n::normalize_unicode("1 étudiante", options.lexicon_form));
    std::cout << "composite.date.whole=" << whole_date << "\ncomposite.agreement=" << agreement << '\n';
    require_eq(whole_date, true, "NFKD month dictionaries retain whole-date recognition");
    require_eq(agreement, std::string("une e\u0301tudiante"), "NFKD agreement dictionaries retain feminine context");
    auto roman = n::english();
    roman.add_rules({n::roman_number_rule("episode", 100, {{"Épisode", "episode "}}, n::NumberReading::Cardinal)});
    require_eq(n::Frontend(std::move(roman), options).normalize(n::normalize_unicode("Épisode II", options.lexicon_form)), std::string("episode two"),
        "composite Roman labels compile their lexical context");
    auto filenames = n::english();
    filenames.add_rules({n::filename_rule("filename", 100, {"ｍｄ"}, n::NumberReading::Cardinal)});
    const auto file = n::Frontend(std::move(filenames), options).analyze(n::normalize_unicode("report2.md", options.lexicon_form));
    require_eq(file.spans.front().rule, std::string("filename"), "composite filename vocabularies compile under compatibility normalization");
    auto named = n::english();
    n::NamedDateSyntax syntax; syntax.order = n::DateOrder::DayMonthYear; syntax.months = {{"March", 3}};
    syntax.year_separators = {n::DateYearSeparator::Whitespace}; syntax.year_suffixes = {"ᴬᴰ"};
    syntax.ordinal_suffix = [](int day) { return day == 3 ? std::string("ʳᵈ") : std::string(); };
    named.add_rules({n::named_date_rule("date.custom", 100, syntax)});
    const auto annotated = n::Frontend(std::move(named), options).analyze(n::normalize_unicode("3ʳᵈ March 2026 ᴬᴰ", options.lexicon_form));
    require_eq(annotated.spans.front().rule, std::string("date.custom"), "named-date ordinal suffix dictionaries compile with the month vocabulary");
    require_eq(annotated.spans.front().end, annotated.prepared_text.size(), "named-date year suffix dictionaries compile and consume prepared bytes");
    n::NumericSyntax numeric; numeric.date_order = n::DateOrder::DayMonthYear; numeric.year_suffixes = {"ᴬᴰ"};
    n::Language numeric_dates{"en", n::numeric_rules(numeric, {n::NumericClass::Date}), n::english().verbalize};
    const auto numeric_date = n::Frontend(std::move(numeric_dates), options).analyze(n::normalize_unicode("3/2/2026 ᴬᴰ", options.lexicon_form));
    require_eq(numeric_date.spans.front().rule, std::string("date"), "numeric dates retain their typed recognizer");
    require_eq(numeric_date.spans.front().end, numeric_date.prepared_text.size(), "numeric-date suffix compilation consumes the prepared suffix");
}

void test_tts_audit_gaps() {
    const n::Frontend en(n::english());
    require_eq(en.normalize("Delay .5 seconds; change -.5 percent; add +.5."),
        std::string("Delay zero point five seconds; change minus zero point five percent; add zero point five."),
        "leading decimals share exact signed number rendering");
    require_eq(en.normalize("... . report.pdf v.5 A.5"), std::string("... . report.pdf v.5 A.5"),
        "leading-decimal coverage preserves punctuation and dot-based identifiers");
    require_eq(n::Frontend(n::french()).normalize(",5 et -,5"), std::string("zéro virgule cinq et moins zéro virgule cinq"),
        "leading decimals follow the selected locale");
    for (const auto form : {n::UnicodeForm::NFC, n::UnicodeForm::NFD, n::UnicodeForm::NFKD}) {
        for (const auto * key : {"Café", "Cafe\u0301"}) {
            auto language = n::english();
            language.add_rules({n::internal::literal_rule("pronunciation", 100, key, "ka fay")});
            n::Options options; options.lexicon_form = form;
            const n::Frontend frontend(language, options);
            for (const auto * input : {"Visit Café today.", "Visit Cafe\u0301 today."})
                require_eq(frontend.normalize(n::normalize_unicode(input, options.lexicon_form)), std::string("Visit ka fay today."),
                    "dictionary compilation shares the profile's canonical preparation");
            const auto result = frontend.analyze(n::normalize_unicode("Café", options.lexicon_form));
            require_eq(result.spans.front().end, result.prepared_text.size(),
                "dictionary consumption uses prepared source byte lengths");
        }
    }
    auto preserve_language = n::english();
    preserve_language.add_rules({n::internal::literal_rule("pronunciation", 100, "Cafe\u0301", "ka fay")});
    require_eq(n::Frontend(std::move(preserve_language)).normalize("Café Cafe\u0301"),
        std::string("Café ka fay"), "Preserve keeps exact dictionary representations");
    auto segmented = n::english();
    segmented.add_rules({n::word_segmentation_rule("dictionary", 100, {{"Café", "coffee"}, {"x", "x"}})});
    n::Options decomposition; decomposition.lexicon_form = n::UnicodeForm::NFD;
    decomposition.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(std::move(segmented), decomposition).normalize(n::normalize_unicode("Caféx", decomposition.lexicon_form)), std::string("coffee x"),
        "segmentation dictionaries share the same constructor-time normalization contract");
    n::RussianOptions russian;
    russian.extra_units.push_back({"мс", {"миллисекунда", "миллисекунды", "миллисекунд"}, n::GrammaticalGender::Feminine});
    const n::Frontend technical(n::russian(russian));
    require_eq(technical.normalize("1 мс, 2 мс, 5 мс, 11 мс, 21 мс"),
        std::string("одна миллисекунда, две миллисекунды, пять миллисекунд, одиннадцать миллисекунд, двадцать одна миллисекунда"),
        "extra Russian units reuse existing coefficient gender and noun agreement");
    require_eq(technical.normalize("1,5 мс; 2 кг"),
        std::string("одна целая пять десятых миллисекунды; два килограмма"),
        "extra units reuse decimal agreement without changing existing units");
}

void test_selection() {
    n::Frontend longest(literal_language({n::internal::literal_rule("short", 1, "ab", "short", n::WordBoundary::None),
        n::internal::literal_rule("long", 1, "abc", "long", n::WordBoundary::None)}));
    require_eq(longest.normalize("abc"), std::string("long"), "longest at equal priority");
    n::Frontend priority(literal_language({n::internal::literal_rule("short", 2, "ab", "short", n::WordBoundary::None),
        n::internal::literal_rule("long", 1, "abc", "long", n::WordBoundary::None)}));
    require_eq(priority.normalize("abc"), std::string("shortc"), "explicit priority precedes match length");
    n::Frontend no_cascade(literal_language({n::internal::literal_rule("first", 0, "cat", "dog"), n::internal::literal_rule("second", 0, "dog", "fox")}));
    require_eq(no_cascade.normalize("cat dog"), std::string("dog fox"), "generated output is not rescanned");
    auto h = n::internal::literal_rule("ambiguous", 1, "St.", "saint");
    h.basis = n::RuleBasis::ContextHeuristic;
    require_eq(n::Frontend(literal_language({h})).normalize("St. Paul"), std::string("St. Paul"), "heuristics disabled by default");
    n::Options options; options.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(literal_language({h}), options).normalize("St. Paul"), std::string("saint Paul"), "heuristic opt in");
}
void test_unicode_and_protection() {
    auto language = literal_language({n::delimited_rule("speaker", "[", "]"), n::delimited_rule("phones", "{", "}"),
        n::internal::literal_rule("number", 0, "42", "forty two")});
    n::PreparationOptions options; options.unicode = n::UnicodeForm::NFKC;
    n::Frontend frontend(language);
    require_eq(frontend.normalize(n::prepare_text("  [S2]  Ｃａｆｅ́ 42 {HH AH0} ", options)), std::string("[S2] Café forty two {HH AH0}"), "Unicode cleanup plus opaque annotations");
    const auto result = frontend.analyze("42 [ a  [b] c ] 42");
    require_eq(result.text(), std::string("forty two [ a  [b] c ] forty two"), "nested protection preserves interior whitespace");
    for (const auto & span : result.spans) if (span.rule == "speaker") {
        require_eq(span.text, result.prepared_text.substr(span.begin, span.end - span.begin), "protected span bytes and offsets");
    }
    n::Frontend punctuation(literal_language({n::internal::literal_rule("abbreviation", 0, "ÉT.", "étage", n::WordBoundary::Both, n::CaseMatch::Insensitive)}));
    require_eq(punctuation.normalize("ét. xét. ét.x"), std::string("étage xét. ét.x"), "Unicode word boundaries and case");
    n::PreparationOptions preserve; preserve.whitespace = n::Whitespace::Preserve;
    require_eq(n::prepare_text(" a\t b\n", preserve), std::string(" a\t b\n"), "preserve whitespace policy");
    n::PreparationOptions lines; lines.whitespace = n::Whitespace::PreserveLines;
    require_eq(n::prepare_text(" a \r\n b\n c ", lines), std::string("a\nb\nc"), "CRLF and line preservation");
    n::PreparationOptions breaks;
    breaks.whitespace = n::Whitespace::CollapseBreaks;
    const std::vector<std::pair<std::string, std::string>> break_cases = {
        {"a\n\nb  c\t d", "a b  c d"}, {"x \x1c y", "x y"},
        {"a.\n\nb", "a. b"}, {"", ""}, {"   ", "   "}, {" \n ", " "},
        {"  a  ", "  a  "}, {"\t a \t", " a "}, {"a\u00a0 b", "a b"},
        {"a\u2028 b", "a b"}, {"a\u3000b", "a b"}
    };
    for (const auto & entry : break_cases) require_eq(n::prepare_text(entry.first, breaks), entry.second, "break-only whitespace collapse");
    const n::Frontend protected_breaks(literal_language({n::delimited_rule("annotation", "[", "]")}));
    require_eq(format_unprotected(protected_breaks.analyze(n::normalize_unicode("a\n[ keep\n\t  spaces ]\t b", breaks.unicode)), breaks), std::string("a [ keep\n\t  spaces ] b"),
        "break collapse preserves annotation interiors");
}
void test_iterative_calendar_time() {
    const n::Frontend frontend(n::english());
    const std::string spaces(60000, ' ');
    require_eq(frontend.normalize("5" + spaces + "pm"), std::string("five p m"), "hour-only parser scans whitespace iteratively");
    require_eq(frontend.normalize("8:05" + spaces + "PM"), std::string("eight oh five p m"), "clock parser scans optional meridiem iteratively");
    require_eq(frontend.normalize("March" + spaces + "3, 2026"), std::string("March third twenty twenty six"), "month-name parser scans day whitespace iteratively");
    require_eq(frontend.normalize("March 3," + spaces + "2026"), std::string("March third twenty twenty six"), "month-name parser scans year whitespace iteratively");
    require_eq(frontend.normalize("٨:٠٥ PM ५pm"), std::string("eight oh five p m five p m"), "clock fields use shared Unicode decimal recognition");
    require_eq(frontend.normalize("8:05abc"), std::string("8:05abc"), "time syntax does not consume an identifier prefix");
    for (const auto * input : {"March 1th, 2026", "March 2st, 2026", "March 3rd, 0000", "March 3rd, 20260"}) {
        bool date = false;
        for (const auto & span : frontend.analyze(input).spans) date = date || span.rule == "date.month_name";
        require_eq(date, false, std::string("invalid lexical date is not classified: ") + input);
    }
}

void test_languages() {
    for (const auto & entry : language_cases) {
        const std::string tag = entry.tag;
        require_eq(n::Frontend(n::make_language(tag)).normalize("B♭ C♯ ∑ →"), std::string("B♭ C♯ ∑ →"),
            std::string("language grammar preserves unclassified musical and mathematical symbols: ") + tag);
        require_eq(n::Frontend(n::make_language(tag)).normalize("A2e R2D2 -2e-3"), std::string("A2e R2D2 -2e-3"),
            std::string("language grammar does not partially read ASCII identifiers or exponents: ") + tag);
        require_eq(n::Frontend(n::make_language(tag)).normalize("A٢e R٢D٢ −٢e−٣"), std::string("A٢e R٢D٢ −٢e−٣"),
            "language grammar preserves Unicode numeric identifiers and scientific signs: " + tag);
    }
    n::Frontend en(n::english());
    for (const auto * input : {"February 31, 2026", "February 29, 2025", "April 31, 2026", "February 29, 1900"}) {
        const auto result = en.analyze(input);
        bool matched_date = false;
        for (const auto & span : result.spans) matched_date = matched_date || span.rule == "date.month_name";
        require_eq(matched_date, false, std::string("invalid month-name calendar date ") + input);
    }
    for (const auto * input : {"February 29, 2024", "February 29, 2000", "February 29", "April 30, 2026"}) {
        const auto result = en.analyze(input);
        bool matched_date = false;
        for (const auto & span : result.spans) matched_date = matched_date || span.rule == "date.month_name";
        require_eq(matched_date, true, std::string("valid month-name calendar date ") + input);
    }
    require_eq(en.normalize("It costs $5 million."), std::string("It costs five million dollars."), "scaled money before generic numbers");
    require_eq(en.normalize("Carry 5kg at 5°C."), std::string("Carry five kilograms at five degrees Celsius."), "units and temperature");
    require_eq(en.normalize("Use 1MB and 2MiB at 3.2GHz."), std::string("Use one megabyte and two mebibytes at three point two gigahertz."), "technical units preserve decimal and binary prefixes");
    require_eq(en.normalize("١GB ٢GiB ٣.٢GHz 1bit 2Gbit"), std::string("one gigabyte two gibibytes three point two gigahertz one bit two gigabits"), "technical quantities use shared numeric recognition and agreement");
    require_eq(en.normalize("1gb 2mb 3mhz 4K ID2GBx"), std::string("1gb 2mb 3mhz 4K ID2GBx"), "case-sensitive unit symbols do not rewrite unknown suffixes or identifiers");
    require_eq(en.normalize("٣٫٢GHz ٣٬٢٠٠ A٣٫٢ −٣٫٢e−٤"), std::string("٣٫٢GHz ٣٬٢٠٠ A٣٫٢ −٣٫٢e−٤"), "unconfigured numeric separators preserve the entire numeric compound");
    require_eq(en.normalize("Version 2.10.3 is ready."), std::string("Version two point ten point three is ready."), "typed version components");
    require_eq(en.normalize("Wait 1h 30m."), std::string("Wait one hour thirty minutes."), "compound duration disambiguates minutes from metres");
    require_eq(en.normalize("Wait 1h30min45s."), std::string("Wait one hour thirty minutes forty five seconds."), "shared three-component duration");
    require_eq(en.normalize("Wait ١h ٣٠min ٤٥s."), std::string("Wait one hour thirty minutes forty five seconds."), "duration uses shared Unicode digits and horizontal whitespace");
    require_eq(en.normalize("Wait 2m 3s."), std::string("Wait two minutes three seconds."), "compound minute and second units");
    require_eq(en.normalize("Walk 2m."), std::string("Walk two meters."), "single m remains a length measurement");
    n::NumericSyntax duration_syntax;
    duration_syntax.decimal = ",";
    duration_syntax.groupings = {"."};
    duration_syntax.duration_units = {{"heure", "h"}, {"minutes", "min"}};
    const auto duration_rules = n::numeric_rules(duration_syntax, {n::NumericClass::Duration});
    const auto duration_rule = std::find_if(duration_rules.begin(), duration_rules.end(), [](const n::Rule & rule) { return rule.name == "duration"; });
    require_eq(duration_rule != duration_rules.end(), true, "duration grammar is shared, not an English rule");
    const auto duration_match = duration_rule->bind(n::UnicodeForm::Preserve)({"١,٥ heure ٣٠ minutes", 0});
    require_eq(duration_match.has_value(), true, "configured duration unit vocabulary and decimal syntax");
    const auto & components = std::get<n::Duration>(duration_match->value).components;
    require_eq(components.size(), size_t{2}, "typed duration preserves component structure");
    require_eq(components[0].amount.fraction, std::string("5"), "duration decimal amount remains exact");
    require_eq(components[1].unit, std::string("min"), "duration canonical unit comes from language data");
    require_eq(duration_rule->bind(n::UnicodeForm::Preserve)({"1 heure\n30 minutes", 0}).has_value(), false, "duration cannot cross paragraph boundaries");
    require_eq(duration_rule->bind(n::UnicodeForm::Preserve)({"1 heureusement 30 minutes", 0}).has_value(), false, "duration unit cannot consume a word prefix");
    require_eq(duration_rule->bind(n::UnicodeForm::Preserve)({"1 heure 2 heure", 0}).has_value(), false, "repeated canonical units do not establish a compound-duration context");
    require_eq(en.normalize("Meet Dr. Smith at 8:05 pm."), std::string("Meet Dr. Smith at eight oh five p m."), "abbreviation and time");
    require_eq(en.normalize("Call 555-0123."), std::string("Call 555-0123."), "bare telephone interpretation is not implicit");
    n::Options inferred; inferred.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(n::english(), inferred).normalize("Call 111.111.1111."), std::string("Call one one one, one one one, one one one one."), "dotted telephone grammar");
    n::EnglishOptions version_digits;
    version_digits.versions = n::VersionReading::DigitsAfterFirst;
    require_eq(n::Frontend(n::english(version_digits)).normalize("Version 1.17.1."), std::string("Version one point one seven point one."), "version component readings are explicit");
    require_eq(n::Frontend(n::english(), inferred).normalize("Call 555-0123."), std::string("Call five five five, zero one two three."), "opt-in telephone groups retain leading zeroes");
    require_eq(en.normalize("Coordinates 2.10.3."), std::string("Coordinates 2.10.3."), "unlabeled dotted sequence is not implicitly a version");
    require_eq(en.normalize("It costs $1.05."), std::string("It costs one dollar and five cents."), "currency minor units");
    require_eq(en.normalize("Use 4K video."), std::string("Use 4K video."), "unclassified resolution token is not interpreted as a quantity");
    require_eq(en.normalize("DS4 R2D2 A21st 1e3"), std::string("DS4 R2D2 A21st 1e3"), "compound-preserving grammar retains identifiers and scientific notation");
    n::EnglishOptions split_identifiers;
    split_identifiers.compounds = n::NumericCompounds::SplitPunctuation;
    const n::Frontend split(n::english(split_identifiers));
    require_eq(split.normalize("GPT-5 GPT+5"), std::string("GPT-five GPT+five"), "identifier separators are not unary signs under explicit splitting");
    require_eq(split.normalize("-5 +5 −5 (-5)"), std::string("minus five five minus five (minus five)"), "standalone and parenthesized signs retain numeric meaning");
    const auto long_identifier = "A" + std::string(16384, '0') + "Z";
    require_eq(en.normalize(long_identifier), long_identifier, "identifier recognition does not recurse per input character");
    require_eq(en.normalize("13:00 hours"), std::string("thirteen o'clock hours"), "clock hours are not reinterpreted as minutes");
    require_eq(en.normalize("It was 3:25:10 exactly."), std::string("It was three twenty five and ten seconds exactly."), "clock seconds do not introduce representation quotes");
    require_eq(en.normalize("I paid £20."), std::string("I paid twenty pounds."), "currency is recognized before transliteration");
    require_eq(en.normalize("I have 1990 memories."), std::string("I have one thousand nine hundred ninety memories."), "four digit quantity is not automatically a year");
    n::PreparationOptions uppercase; uppercase.letter_case = n::LetterCase::Upper;
    require_eq(n::prepare_text(n::Frontend(n::english()).normalize("Dr. Smith has 3 cats."), uppercase), std::string("DR. SMITH HAS THREE CATS."), "case applies after verbalization");
    auto protected_en = n::english();
    protected_en.add_rules({n::delimited_rule("speaker", "[", "]")});
    protected_en.add_rules({n::delimited_rule("phones", "{", "}")});
    require_eq(n::Frontend(protected_en).normalize("[S2] Wait 1h 30m {HH AH0}."), std::string("[S2] Wait one hour thirty minutes {HH AH0}."), "composition preserves annotations while applying rules");
    n::Frontend ja(n::japanese());
    require_eq(ja.normalize("123人です。"), std::string("百二十三人です。"), "Japanese integer verbalization");
    require_eq(n::Frontend(n::chinese()).normalize("123个人。"), std::string("一百二十三个人。"), "Chinese number words");
    require_eq(n::Frontend(n::chinese()).normalize("气温是5°C，增长50%到60%。"), std::string("气温是摄氏五度，增长百分之五十到百分之六十。"), "CJK quantities attach to following CJK words, not Latin symbol prefixes");
    require_eq(n::Frontend(n::chinese()).normalize("https://example.com/a.b"), std::string("https://example.com/a.b"), "Chinese default does not globally rewrite literal periods");
    require_eq(n::Frontend(n::chinese()).normalize("价值$50。"), std::string("价值五十美元。"), "Chinese currency semantics");
    require_eq(n::Frontend(n::chinese()).normalize("搬运5kg，步行2km，倒入1.5L。"),
        std::string("搬运五千克，步行二千米，倒入一点五升。"), "Chinese metric quantities use shared exact number and unit recognition");
    require_eq(n::Frontend(n::chinese()).normalize("١٢mL ３cm 4mm"),
        std::string("十二毫升 三厘米 四毫米"), "Chinese metric units accept shared Unicode digits");
    require_eq(n::Frontend(n::chinese()).normalize("5KG 2ml 3kgx"),
        std::string("5KG 2ml 3kgx"), "unit data remains case-sensitive and unknown compounds stay intact");
    require_eq(n::Frontend(n::chinese()).normalize("内存有32GB，文件1.5MB和٢kB。"),
        std::string("内存有三十二千兆字节，文件一点五兆字节和二千字节。"), "Chinese storage quantities share exact decimal and Unicode coefficient recognition");
    require_eq(n::Frontend(n::chinese()).normalize("32Gb 32gb 32GiB ID32GBx"),
        std::string("32Gb 32gb 32GiB ID32GBx"), "byte-unit vocabulary does not conflate bit, binary or identifier spellings");
    n::ChineseOptions split_chinese;
    split_chinese.compounds = n::NumericCompounds::SplitPunctuation;
    const n::Frontend chinese_identifier_reading(n::chinese(split_chinese));
    require_eq(chinese_identifier_reading.normalize("H3 DS4 H264 R2D2 GPT-5 iPhone15"),
        std::string("H三 DS四 H两百六十四 R二D二 GPT-五 iPhone十五"), "Chinese identifier reading selects the same shared compound policy as English");
    require_eq(n::Frontend(n::chinese()).normalize("H3 DS4 H264 R2D2 GPT-5 iPhone15"),
        std::string("H3 DS4 H264 R2D2 GPT-5 iPhone15"), "explicit Chinese identifier splitting leaves defaults unchanged");
    const n::Frontend chinese(n::chinese());
    require_eq(chinese.normalize("共￥86.40，另付¥5。"), std::string("共八十六点四零元，另付五元。"),
               "Chinese yuan signs preserve decimal precision and attach to surrounding prose");
    const std::vector<std::pair<std::string, std::string>> yuan_amounts = {
        {"100元", "一百元"}, {"100万元", "一百万元"}, {"3.5亿", "三点五亿"}, {"1000日元", "一千日元"},
        {"100 萬元", "一百 萬元"}, {"3.5億", "三点五億"}, {"86.40", "八十六点四零元"}
    };
    for (const auto sign : {"¥", "￥"}) {
        for (const auto & entry : yuan_amounts)
            require_eq(chinese.normalize(sign + entry.first), entry.second, "Chinese currency suffix " + (sign + entry.first));
    }
    const std::vector<std::pair<std::string, std::string>> chinese_cardinals = {
        {"10000", "一万"}, {"1000000", "一百万"}, {"10001", "一万零一"},
        {"10010", "一万零一十"}, {"1010", "一千零一十"}, {"100000001", "一亿零一"},
        {"100010000", "一亿零一万"}, {"200020002", "两亿零两万零二"},
        {"1000000000000", "一万亿"}, {"1200000000000", "一万两千亿"},
        {"$1000000", "一百万美元"}, {"12345.06", "一万两千三百四十五点零六"}
    };
    for (const auto & entry : chinese_cardinals) require_eq(chinese.normalize(entry.first), entry.second, "pure Chinese cardinal " + entry.first);
    const std::vector<std::pair<std::string, std::string>> chinese_ratios = {
        {"糖和水按3:20配", "糖和水按三比二十配"}, {"糖和水的比例是3:20。", "糖和水的比例是三比二十。"},
        {"配比为 1:10", "配比为 一比十"}, {"比例：2:15", "比例：二比十五"}, {"比分3:20落后", "比分三比二十落后"},
        {"以3:20的比例混合", "以三比二十的比例混合"}, {"按照1:10稀释", "按照一比十稀释"},
        {"糖和水按4:25配成糖水", "糖和水按四比二十五配成糖水"}, {"可以按3:20配制", "可以按三比二十配制"},
        {"可以以3:20的比例混合", "可以以三比二十的比例混合"}, {"可以以3:20混合", "可以以三比二十混合"},
        {"请将浓缩液和水以1:10稀释。", "请将浓缩液和水以一比十稀释。"},
        {"树脂和固化剂以3:20混合均匀。", "树脂和固化剂以三比二十混合均匀。"},
        {"甲液和乙液以3:20配比。", "甲液和乙液以三比二十配比。"},
        // Other ratio spellings are not clocks and stay written.
        {"比例是16:9", "比例是16:9"},
        // Clocks without an adjacent ratio word keep their reading.
        {"比赛20:45才结束", "比赛二十点四十五分才结束"}, {"闹钟改成6:50吧", "闹钟改成六点五十分吧"},
        {"按20:45配送", "按二十点四十五分配送"}, {"按3:20的时间出发", "按三点二十分的时间出发"},
        // 以 inside 可以 and 所以 is not a ratio marker.
        {"明早可以8:15配制第一批药吗？", "明早可以八点十五分配制第一批药吗？"},
        {"明早可以8:15混合材料吗？", "明早可以八点十五分混合材料吗？"},
        {"可以8:15配比材料吗？", "可以八点十五分配比材料吗？"}, {"所以8:15稀释", "所以八点十五分稀释"},
        {"按8:15配送", "按八点十五分配送"},
        {"比分在20:45更新", "比分在二十点四十五分更新"}, {"比例会议3:20开始", "比例会议三点二十分开始"},
        // Leading zeros, seconds and meridiems are clock notation.
        {"比分：09:30", "比分：九点三十分"}, {"比例是1:05", "比例是一点五分"},
        {"比分：3:20:15", "比分：三点二十分十五秒"}, {"比分：3:20 pm", "比分：三点二十分 pm"}
    };
    for (const auto & entry : chinese_ratios) require_eq(chinese.normalize(entry.first), entry.second, "Chinese ratio or clock " + entry.first);
    const auto chinese_language = n::chinese();
    require_eq(chinese_language.verbalize(n::Number{"1000000", "", false, n::NumberReading::Digits}, {"", 0}),
        std::string("一零零零零零零"), "Chinese digit reading remains explicit");
    require_eq(chinese_language.verbalize(n::Number{"007", "050", true, n::NumberReading::Digits}, {"", 0}),
        std::string("负零零七点零五零"), "Chinese digit reading preserves sign and fractional digits");
    require_eq(chinese_language.verbalize(n::Number{"2", "", false, n::NumberReading::Ordinal}, {"2个", 0, 1}),
        std::string("第二"), "classifier context cannot replace an explicit ordinal reading");
    require_eq(chinese_language.verbalize(n::Number{"2", "", false, n::NumberReading::Digits}, {"2个", 0, 1}),
        std::string("二"), "classifier context cannot replace explicit digit reading");
    require_eq(n::japanese().verbalize(n::Number{"2024", "", false, n::NumberReading::Digits}, {"2024年", 0, 4}),
        std::string("二零二四"), "year suffix cannot replace explicit Japanese digit reading");
    bool chinese_range = false;
    try { chinese.normalize("10000000000000000"); }
    catch (const std::out_of_range &) { chinese_range = true; }
    require_eq(chinese_range, true, "Chinese cardinal range fails explicitly rather than inferring telephone reading");
    require_eq(chinese_language.verbalize(n::Number{"00000000000000000", "", false, n::NumberReading::Digits}, {"", 0}),
        std::string("零零零零零零零零零零零零零零零零零"), "explicit digit reading supports longer strings");
    require_eq(ja.normalize("2024/10/01に会いましょう。"), std::string("二千二十四年十月一日に会いましょう。"), "Japanese numeric date grammar");
    n::Frontend da(n::danish());
    require_eq(da.normalize("Jeg har 21 æbler."), std::string("Jeg har enogtyve æbler."), "Danish inverted tens");
    require_eq(da.normalize("Det koster 12,50 kroner."), std::string("Det koster tolv komma fem kroner."), "Danish decimal convention");
    require_eq(da.normalize("Jeg er 60 år."), std::string("Jeg er tres år."), "Danish sixty spelling");
    const std::vector<std::pair<std::string, std::string>> danish_groups = {
        {"100", "et hundrede"}, {"101", "et hundrede og et"}, {"1000", "et tusind"},
        {"1001", "et tusind og et"}, {"1101", "et tusind et hundrede og et"},
        {"101001", "et hundrede og et tusind og et"}, {"1000000", "en million"},
        {"2000000", "to millioner"}, {"1000001", "en million og et"},
        {"1000000000", "en milliard"}, {"2000000000", "to milliarder"}
    };
    for (const auto & entry : danish_groups) require_eq(da.normalize(entry.first), entry.second, "Danish scale " + entry.first);
    require_eq(da.normalize(n::prepare_text("  Ångström\t har 21 æbler.  ")), std::string("Ångström har enogtyve æbler."),
        "Danish composes NFC and Unicode whitespace without a model cleanup pass");
    require_eq(da.normalize("Dette -- er stadig tekst."), std::string("Dette -- er stadig tekst."),
        "Danish normalization does not delete text after a double hyphen");
    require_eq(da.normalize("1.000 version2.0 A12B"), std::string("et tusind version2.0 A12B"),
        "Danish grouping and identifier syntax override a broad model-local number regex");
    n::PreparationOptions danish_lines;
    danish_lines.whitespace = n::Whitespace::PreserveLines;
    require_eq(n::prepare_text("Første\n\nAnden\r\nTredje", danish_lines),
        std::string("Første\n\nAnden\nTredje"), "shared line policy preserves blank lines and canonicalizes CRLF once");
    auto alternate_danish = n::danish();
    alternate_danish.add_rules({{"number.dot_decimal", 1, [](const n::Context & context) -> std::optional<n::Match> {
        auto match = n::recognize_number(context);
        if (!match || std::get<n::Number>(match->value).fraction.empty()) return std::nullopt;
        return match;
    }}});
    const n::Frontend alternate_decimals(std::move(alternate_danish));
    const std::vector<std::pair<std::string, std::string>> decimal_cases = {
        {"12.50", "tolv komma fem"}, {"12,50", "tolv komma fem"},
        {"12.050", "tolv komma nul fem"}, {"12.000", "tolv"}, {"1.234", "et komma to tre fire"},
        {"v2.4.1", "v2.4.1"}
    };
    for (const auto & entry : decimal_cases) require_eq(alternate_decimals.normalize(entry.first), entry.second, "explicit alternate decimal syntax " + entry.first);
    require_eq(da.normalize("12.50"), std::string("12.50"), "alternate decimal syntax is not silently enabled");
}

void test_pipeline_phases() {
    const n::Frontend neutral(n::Language{"und", {}, {}});
    require_eq(neutral.normalize("B♭ and C♯"), std::string("B♭ and C♯"), "neutral normalization retains meaningful musical symbols");
    require_eq(neutral.normalize("Hi @ home 🙂"), std::string("Hi @ home 🙂"), "neutral normalization does not delete or translate unclassified symbols");
    require_eq(neutral.normalize("[track_1] A/B → C# ©"), std::string("[track_1] A/B → C# ©"), "neutral normalization preserves identifiers and symbolic syntax");
    n::PreparationOptions compatibility_unicode;
    compatibility_unicode.unicode = n::UnicodeForm::NFKC;
    require_eq(n::prepare_text("Ｂ♭  ① → Ｃ♯", compatibility_unicode), std::string("B♭ 1 → C♯"), "Unicode normalization and whitespace cleanup do not imply symbol deletion");
    require_eq(n::prepare_text("3−2 1—2 ①番", compatibility_unicode), std::string("3−2 1—2 1番"), "compatibility cleanup preserves arithmetic signs and circled-number meaning");
    require_eq(n::prepare_text("こんにちは　世界 Hello\tworld", compatibility_unicode), std::string("こんにちは 世界 Hello world"), "cleanup preserves word boundaries instead of deleting whitespace");
    n::Language cleanup{"und", {}, {}};
    cleanup.add_rules({n::codepoint_rule("emoji", 0, [](uint32_t cp) -> std::optional<std::string> {
        if (cp >= 0x1f600 && cp <= 0x1f64f) return std::string();
        return std::nullopt;
    })});
    n::PreparationOptions options;
    options.terminal = n::TerminalPunctuation{".", {".", "!", "?", "。", "！", "？"}};
    require_eq(n::prepare_text(n::Frontend(cleanup).normalize("你好 🙂"), options), std::string("你好."), "language-neutral cleanup plus configured sentence ending");
    require_eq(n::prepare_text(n::Frontend(cleanup).normalize("你好！"), options), std::string("你好！"), "existing Unicode ending is retained");
}

void test_lexicons() {
    const n::Lexicon segmentation_words = {{"enterprise", "enterprise"}, {"services", "services"}, {"rtx", "RTX"}, {"pro", "pro"}, {"help", "help"}};
    auto segmentation = n::word_segmentation_rule("words", 0, segmentation_words);
    require_eq(n::Frontend(literal_language({segmentation})).normalize("enterpriseservices"), std::string("enterpriseservices"), "dictionary segmentation is heuristic opt in");
    n::Options inferred;
    inferred.rules = n::RuleSelection::IncludeHeuristics;
    const n::Frontend segmented(literal_language({segmentation}), inferred);
    require_eq(segmented.normalize("enterpriseservices rtxprohelp"), std::string("enterprise services RTX pro help"), "complete dictionary segmentation");
    require_eq(segmented.normalize("enterpriseservicesx rtx2pro"), std::string("enterpriseservicesx rtx2pro"), "partial and alphanumeric words are not split");
    const n::Frontend branching(literal_language({n::word_segmentation_rule("words", 0, {{"ab", "AB"}, {"a", "A"}, {"bc", "BC"}})}), inferred);
    require_eq(branching.normalize("abc"), std::string("A BC"), "segmentation explores alternatives rather than greedy dead ends");
    const n::Frontend tied(literal_language({n::word_segmentation_rule("words", 0, {{"ab", "AB"}, {"a", "A"}, {"bc", "BC"}, {"c", "C"}})}), inferred);
    require_eq(tied.normalize("abc"), std::string("A BC"), "equal-cost segmentation has a deterministic shorter-leading-term tie break");
    const n::Frontend whole(literal_language({n::word_segmentation_rule("words", 0, {{"ab", "AB"}, {"a", "A"}, {"bc", "BC"}, {"abc", "whole"}})}), inferred);
    require_eq(whole.normalize("abc"), std::string("abc"), "known whole words are preferred and left to lexical reading rules");
    const n::Frontend unicode_words(literal_language({n::word_segmentation_rule("words", 0, {{"東京", "Tokyo"}, {"大学", "University"}})}), inferred);
    require_eq(unicode_words.normalize("東京大学"), std::string("Tokyo University"), "shared segmentation is Unicode aware");
    const n::Frontend protected_words(literal_language({segmentation, n::delimited_rule("annotation", "[", "]")}), inferred);
    require_eq(protected_words.normalize("[enterpriseservices] enterpriseservices"), std::string("[enterpriseservices] enterprise services"), "segmentation respects protected spans");
    struct Case { const char * language; const char * input; const char * expected; };
    const Case cases[] = {
        {"en", "Dr. Smith", "Dr. Smith"}, {"fr", "Mme. Dupont", "madame Dupont"},
        {"es", "Sra. García", "señora García"}, {"nl", "Dhr. Jansen", "de heer Jansen"},
        {"nl", "Mevr. Jansen", "mevrouw Jansen"}, {"nl", "Mw. Jansen", "mevrouw Jansen"},
        {"tr", "Prof. Dr. Ali", "profesör doktor Ali"}, {"tr", "Av. Ali", "avukat Ali"}
    };
    for (const auto & c : cases)
        require_eq(n::Frontend(n::make_language(c.language)).normalize(c.input), std::string(c.expected),
            std::string("native written title ") + c.language);
    require_eq(n::Frontend(n::make_language("nl")).normalize("xdhr. dhr.mail"), std::string("xdhr. dhr.mail"), "title rules do not consume identifier prefixes");
    require_eq(n::Frontend(n::make_language("hu")).normalize("nov."), std::string("nov."), "unknown abbreviations do not inherit model pronunciation guesses");
    n::Language custom{"custom", {n::internal::lexicon_rule("custom", 0, {{"A.", "short"}, {"A.B.", "long"}})}, {}};
    require_eq(n::Frontend(custom).normalize("A.B. A. XA."), std::string("long short XA."), "compiled lexicon longest match and boundaries");
    bool duplicate = false;
    try { n::Frontend(literal_language({n::internal::lexicon_rule("duplicate", 0, {{"Dr.", "one"}, {"dr.", "two"}})})); }
    catch (const std::invalid_argument &) { duplicate = true; }
    require_eq(duplicate, true, "case-normalized dictionary conflicts rejected");

}

void test_number_words() {
    n::EnglishNumberWords plain;
    require_eq(plain.integer("1234567"), std::string("one million two hundred thirty four thousand five hundred sixty seven"), "spaced cardinal rendering");
    require_eq(plain.integer("123456789012345678901"), std::string("one two three four five six seven eight nine zero one two three four five six seven eight nine zero one"), "large-number policy preserves every digit");
    const std::string large_digits = "one two three four five six seven eight nine zero one two three four five six seven eight nine zero one";
    const n::Fraction negative_large{{"123456789012345678901", "", true}, {"2", ""}};
    require_eq(plain.fraction(negative_large), std::string("minus ") + large_digits + " over two",
        "large fraction digit rendering preserves numerator sign");
    require_eq(plain.fraction({{"2", ""}, {"123456789012345678901", "", true}}),
        std::string("two over minus ") + large_digits, "large fraction digit rendering preserves denominator sign");
    n::EnglishNumberFormat strict_fraction;
    strict_fraction.large = n::LargeNumberReading::Error;
    bool fraction_range_rejected = false;
    try { n::EnglishNumberWords(strict_fraction).fraction(negative_large); }
    catch (const std::out_of_range &) { fraction_range_rejected = true; }
    require_eq(fraction_range_rejected, true, "strict large-fraction policy propagates the range error");
    require_eq(n::Frontend(n::english()).normalize("-1/2 1/-2 -1/-2"), std::string("minus one half minus one half one half"), "signed fraction operands retain the mathematical sign");
    require_eq(n::Frontend(n::english()).normalize("−١/٢"), std::string("minus one half"), "fraction signs and digits share the Unicode amount scanner");
    require_eq(n::Frontend(n::chinese()).normalize("-1/2 1/-2 -1/-2"), std::string("负二分之一 负二分之一 二分之一"), "Chinese fraction sign precedes the whole fraction reading");
    require_eq(n::Frontend(n::japanese()).normalize("-1/2 1/-2 -1/-2"), std::string("マイナス二分の一 マイナス二分の一 二分の一"), "Japanese fraction sign precedes the whole fraction reading");
    for (const auto & language : {n::chinese(), n::japanese()}) {
        bool zero_denominator = false;
        try { language.verbalize(n::Fraction{{"1", ""}, {"0", ""}}, {"", 0}); }
        catch (const std::invalid_argument &) { zero_denominator = true; }
        require_eq(zero_denominator, true, "CJK typed fraction zero denominators fail explicitly");
    }
    n::EnglishNumberFormat format;
    format.compounds = n::CompoundWordJoin::Hyphen;
    format.scales = n::ScaleWordJoin::Comma;
    n::EnglishNumberWords grouped(format);
    require_eq(grouped.integer("1234567"), std::string("one million, two hundred thirty-four thousand, five hundred sixty-seven"), "hyphenated compounds and comma scales");
    require_eq(grouped.ordinal("1021"), std::string("one thousand twenty-first"), "ordinal compound style");
    format = {};
    format.conjunction = n::CardinalConjunction::And;
    require_eq(n::EnglishNumberWords(format).integer("2026"), std::string("two thousand and twenty six"), "explicit cardinal conjunction");
    format.fractions = n::FractionReading::Over;
    require_eq(n::EnglishNumberWords(format).fraction({n::Number{"1", ""}, n::Number{"2", ""}}), std::string("one over two"), "fraction style is independent of arithmetic");
    format.fractions = n::FractionReading::CommonDenominator;
    require_eq(n::EnglishNumberWords(format).fraction({n::Number{"3", ""}, n::Number{"4", ""}}), std::string("three quarters"), "common denominator words");
}

void test_inflect_normalization_cases() {
    n::EnglishOptions language;
    language.abbreviations.push_back({"Dr.", "doctor"});
    language.date_order = n::DateOrder::MonthDayYear;
    language.years = n::EnglishYearReading::Cardinal;
    language.numbers.conjunction = n::CardinalConjunction::And;
    language.date_patterns = {{{}, "{month_name} {day_words} {year_words}"}};
    language.time_patterns = {
        {{{"notation", "hour"}}, "{hour_words} {meridiem_words}"},
        {{{"minute", "0"}}, "{hour_words} o clock {meridiem_words}"},
        {{}, "{hour_words} {minute_padded_words} {meridiem_words}"}
    };
    auto pack = n::english(language);
    // Pronunciation overrides are the original model's explicit lexical data,
    // not a shared assumption about arbitrary model identifiers or acronyms.
    pack.add_rules({n::internal::lexicon_rule("pronunciation", 200, {
        {"RTX 3060", "ar tee ex thirty sixty"}, {"RTX 3090", "ar tee ex thirty ninety"},
        {"RTX 4090", "ar tee ex forty ninety"}, {"RTX 5080", "ar tee ex fifty eighty"},
        {"RTX 5090", "ar tee ex fifty ninety"}, {"PyTorch", "pie torch"}, {"SQLite", "ess cue lite"},
        {"USB-C", "you ess bee see"}, {"Qwen3", "Qwen three"}, {"Qwen", "Qwen"}
    }, n::WordBoundary::Both, n::CaseMatch::Exact)});
    pack.add_rules({n::uppercase_spelling_rule("letter-spelling", 90, {
        {"A", "ay"}, {"B", "bee"}, {"C", "see"}, {"D", "dee"}, {"E", "ee"},
        {"F", "eff"}, {"G", "gee"}, {"H", "aitch"}, {"I", "eye"}, {"J", "jay"},
        {"K", "kay"}, {"L", "ell"}, {"M", "em"}, {"N", "en"}, {"O", "oh"},
        {"P", "pee"}, {"Q", "cue"}, {"R", "ar"}, {"S", "ess"}, {"T", "tee"},
        {"U", "you"}, {"V", "vee"}, {"W", "double you"}, {"X", "ex"}, {"Y", "why"}, {"Z", "zee"}
    })});
    n::Options options;
    options.rules = n::RuleSelection::IncludeHeuristics;
    const n::Frontend frontend(pack, options);
    // All four normalization input/expected pairs from the unchanged
    // tests/unittests/test_inflect_v2_frontend.cpp. G2P/session checks there
    // are separate from this normalization contract and are not claimed here.
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"Dr. Smith paid $12.50 on 3/4/2026 at 9:05 PM.",
         "doctor Smith paid twelve dollars and fifty cents on March fourth two thousand and twenty six at nine oh five p m."},
        {"Call 555-0123 at 8 PM.", "Call five five five, zero one two three at eight p m."},
        {"Version 2.10.3 costs $1.05.", "Version two point ten point three costs one dollar and five cents."},
        {"NASA uses RTX 5090 and USB-C.", "en ay ess ay uses ar tee ex fifty ninety and you ess bee see."}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "Inflect normalization " + entry.first);
}

void test_hour_times_and_spelling() {
    require_eq(n::Frontend(n::english()).normalize("At 8PM and 9 am."), std::string("At eight p m and nine a m."), "explicit hour-only meridiem syntax");
    n::EnglishOptions time_only;
    time_only.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Time};
    require_eq(n::Frontend(n::english(time_only)).normalize("13 PM, 0 AM, 8 PMx"), std::string("13 PM, 0 AM, 8 PMx"), "invalid or partial hour notation does not match");
    auto greek = n::uppercase_spelling_rule("letters", 0, {{"Α", "άλφα"}, {"Β", "βήτα"}});
    require_eq(n::Frontend(literal_language({greek})).normalize("ΑΒ"), std::string("ΑΒ"), "letter spelling remains opt in");
    n::Options enabled;
    enabled.rules = n::RuleSelection::IncludeHeuristics;
    const n::Frontend frontend(literal_language({greek}), enabled);
    require_eq(frontend.normalize("ΑΒ ΑΒγ ΓΔ"), std::string("άλφα βήτα ΑΒγ ΓΔ"), "Unicode alphabet data, mixed case and unknown alphabet preservation");
}

void test_cjk_class_selection() {
    n::JapaneseOptions japanese;
    japanese.numeric_classes = std::vector<n::NumericClass>{};
    japanese.script = n::JapaneseScript::Katakana;
    require_eq(n::Frontend(n::japanese(japanese)).normalize("こんにちは123人、2024/10/01"), std::string("コンニチハ123人、2024/10/01"), "Japanese lexical cleanup does not imply numeric reading");
    n::ChineseOptions chinese;
    chinese.numeric_classes = std::vector<n::NumericClass>{};
    require_eq(n::Frontend(n::chinese(chinese)).normalize("123 ju2 wan22 3.14 2024/10/01"), std::string("123 ju2 wan22 3.14 2024/10/01"), "Chinese number preservation includes affixed pronunciation spans");
    chinese.pinyin = n::PinyinStyle::CanonicalV;
    require_eq(n::Frontend(n::chinese(chinese)).normalize("ju22"), std::string("ju22"), "pinyin spelling selection does not enable ambiguous identifier interpretation");
    n::Options pronunciation; pronunciation.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(n::chinese(chinese), pronunciation).normalize("ju22"), std::string("JV22"), "explicit pinyin inference and numeric suffix reading are independent");
    require_eq(n::Frontend(n::chinese()).normalize("wan22模型 ju22 H3"), std::string("wan22模型 ju22 H3"), "Chinese default does not split model identifiers as pinyin tone plus quantity");
    auto inferred_pinyin = n::chinese();
    bool pinyin_heuristic = false;
    for (const auto & rule : inferred_pinyin.rules())
        if (rule.name == "pronunciation.pinyin") pinyin_heuristic = rule.basis == n::RuleBasis::ContextHeuristic;
    require_eq(pinyin_heuristic, true, "pinyin inference declares its contextual basis");
    chinese.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Money};
    require_eq(n::Frontend(n::chinese(chinese)).normalize("价值$50，合¥360，编号12"), std::string("价值五十美元，合三百六十元，编号12"), "Chinese money-only grammar shares semantic selection");
}

void test_english_class_selection() {
    n::EnglishOptions preserve;
    preserve.numeric_classes = std::vector<n::NumericClass>{};
    preserve.scale_suffixes = {{"K", "thousand"}};
    const n::Frontend written(n::english(preserve));
    require_eq(written.normalize("Dr. Smith: Version 2.10.3, March 3, 2026 at 8:05, $5 and 1h 30m; 4K."),
        std::string("Dr. Smith: Version 2.10.3, March 3, 2026 at 8:05, $5 and 1h 30m; 4K."), "empty numeric classes preserve numeric grammar while retaining lexical rules");
    n::EnglishOptions money;
    money.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Money};
    require_eq(n::Frontend(n::english(money)).normalize("Pay $5 for 12 items at 8:05."), std::string("Pay five dollars for 12 items at 8:05."), "numeric semantic classes can be selected independently");
}

void test_shared_number_grammar() {
    const n::EnglishNumberWords english;
    n::NumberGrammar grammar;
    grammar.language = "custom";
    grammar.cardinal = [english](uint64_t value) { return english.integer(std::to_string(value)); };
    for (size_t i = 0; i < grammar.digits.size(); ++i) grammar.digits[i] = english.integer(std::to_string(i));
    grammar.negative = "negative";
    grammar.decimal = "dot";
    const n::Number exact{"007", "050", true, n::NumberReading::Digits};
    require_eq(n::NumberWords(grammar).number(exact), std::string("negative zero zero seven dot zero five zero"), "shared digit/sign/decimal handling retains precision");
    require_eq(n::NumberWords(grammar, n::LargeNumberReading::Digits, n::FractionalZeros::TrimTrailing).number(exact), std::string("negative zero zero seven dot zero five"), "trailing-zero removal is an explicit policy");
    bool missing = false;
    try { n::NumberWords(grammar).number({"1", "", false, n::NumberReading::Ordinal}); }
    catch (const std::invalid_argument &) { missing = true; }
    require_eq(missing, true, "missing ordinal morphology cannot use cardinal output");
    grammar.ordinal = [english](uint64_t value) { return english.ordinal(std::to_string(value)); };
    require_eq(n::NumberWords(grammar).number({"21", "", false, n::NumberReading::Ordinal}), std::string("twenty first"), "ordinal morphology uses the same number contract");
    const n::Verbalizer shared = n::NumberWords(grammar);
    require_eq(shared(n::Number{"21", ""}, {"21", 0, 2}), std::string("twenty one"), "number grammar is a reusable verbalizer");
    require_eq(shared(n::AffixedNumber{"before ", {"21", ""}, " after"}, {"", 0}), std::string("before twenty one after"), "shared affixed-number dispatch");
    require_eq(shared(n::Expansion{"literal"}, {"", 0}), std::string("literal"), "shared lexical expansion dispatch");
    bool unsupported = false;
    try { shared(n::Time{1, 2, std::nullopt, ""}, {"", 0}); }
    catch (const std::invalid_argument & error) { unsupported = std::string(error.what()).find("custom") != std::string::npos; }
    require_eq(unsupported, true, "number-only grammar rejects unsupported semantics with language identity");
    grammar.decimal_cardinal = [](uint64_t whole, std::string_view fraction, const n::Inflection &) {
        return std::to_string(whole) + " over " + std::string(fraction);
    };
    require_eq(n::NumberWords(grammar).number({"7", "050", true}), std::string("negative 7 over 050"),
        "decimal morphology receives exact fractional precision and shared sign handling");
    require_eq(n::NumberWords(grammar, n::LargeNumberReading::Digits, n::FractionalZeros::TrimTrailing).number({"7", "050"}),
        std::string("7 over 05"), "explicit zero policy precedes decimal morphology");
    require_eq(n::NumberWords(grammar).number({"7", "050", false, n::NumberReading::Digits}),
        std::string("seven dot zero five zero"), "explicit digit reading bypasses decimal morphology");
    bool invalid_decimal = false;
    try { n::NumberWords(grammar).number({"7", "x"}); }
    catch (const std::invalid_argument &) { invalid_decimal = true; }
    require_eq(invalid_decimal, true, "decimal morphology does not bypass shared digit validation");
    bool fractional_ordinal = false;
    try { n::NumberWords(grammar).number({"7", "1", false, n::NumberReading::Ordinal}); }
    catch (const std::invalid_argument &) { fractional_ordinal = true; }
    require_eq(fractional_ordinal, true, "an ordinal cannot silently become an ordinal plus decimal digits");
    fractional_ordinal = false;
    try { n::EnglishNumberWords().number({"7", "1", false, n::NumberReading::Ordinal}); }
    catch (const std::invalid_argument &) { fractional_ordinal = true; }
    require_eq(fractional_ordinal, true, "English and shared grammars enforce the same ordinal integer contract");
    grammar.digits[4].clear();
    bool incomplete = false;
    try { n::NumberWords words(grammar); }
    catch (const std::invalid_argument &) { incomplete = true; }
    require_eq(incomplete, true, "incomplete grammar data fails at construction");
    n::Language number_only{"en", n::numeric_rules({}, {n::NumericClass::Number}), n::english().verbalize};
    n::Options inferred;
    inferred.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(number_only, inferred).normalize("42 555-0123 2024/10/01"), std::string("forty two 555-0123 2024/10/01"), "semantic class selection does not enable unsupported readers");
}

void test_russian() {
    const n::Frontend frontend(n::russian());
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"0", "ноль"}, {"21", "двадцать один"}, {"1000", "одна тысяча"}, {"2000", "две тысячи"},
        {"5000", "пять тысяч"}, {"11000", "одиннадцать тысяч"}, {"21000", "двадцать одна тысяча"},
        {"22000", "двадцать две тысячи"}, {"1000000", "один миллион"}, {"2000000", "два миллиона"},
        {"5000000", "пять миллионов"}, {"1001001", "один миллион одна тысяча один"},
        {"3,14", "три целых четырнадцать сотых"}, {"3.14", "3.14"}, {"2024/10/01", "первого октября две тысячи двадцать четвёртого года"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "Russian " + entry.first);
    require_eq(frontend.normalize("Встреча 05.12.2026."), std::string("Встреча пятого декабря две тысячи двадцать шестого года."),
        "Russian dates use shared recognition and inflected ordinal components");
    require_eq(frontend.normalize("29.02.2000"), std::string("двадцать девятого февраля двухтысячного года"),
        "Russian leap-day date composes the year ordinal");
    require_eq(frontend.normalize("29.02.1900 31.04.2026"), std::string("29.02.1900 31.04.2026"),
        "invalid Russian calendar compounds are not partially verbalized");
    auto ordinal_pack = n::russian();
    const std::vector<std::pair<std::string, std::string>> ordinals = {
        {"3", "третий"}, {"21", "двадцать первый"}, {"40", "сороковой"}, {"200", "двухсотый"},
        {"1001", "тысяча первый"}, {"90000", "девяностотысячный"}, {"120000", "стодвадцатитысячный"}, {"345000", "трёхсотсорокапятитысячный"},
        {"1100001", "миллион сто тысяч первый"}
    };
    require_eq(ordinal_pack.verbalize(n::Date{0, 2, 29}, {"", 0}), std::string("двадцать девятого февраля"),
        "typed yearless Russian dates do not invent a year");
    bool invalid_date = false;
    try { ordinal_pack.verbalize(n::Date{2025, 2, 29}, {"", 0}); }
    catch (const std::invalid_argument &) { invalid_date = true; }
    require_eq(invalid_date, true, "typed dates cannot bypass shared calendar validation");
    for (const auto & entry : ordinals) require_eq(ordinal_pack.verbalize(
        n::Number{entry.first, "", false, n::NumberReading::Ordinal}, {"", 0}), entry.second, "Russian typed ordinal " + entry.first);
    const std::vector<std::pair<std::string, std::string>> currencies = {
        {"1 руб.", "один рубль."}, {"2 руб.", "два рубля."}, {"5 руб.", "пять рублей."},
        {"12,50 руб.", "двенадцать рублей, пятьдесят копеек."},
        {"21,21₽", "двадцать один рубль, двадцать одна копейка"},
        {"-0,25 RUB", "минус ноль рублей, двадцать пять копеек"},
        {"1,00 RUB", "один рубль, ноль копеек"},
        {"$2,02", "два доллара, два цента"}, {"1,01 EUR", "один евро, один цент"},
        {"0,001 руб.", "ноль целых одна тысячная рубля."},
        {"١٢,٥٠ ₽", "двенадцать рублей, пятьдесят копеек"}
    };
    for (const auto & entry : currencies) require_eq(frontend.normalize(entry.first), entry.second, "Russian currency " + entry.first);
    const std::vector<std::pair<std::string, std::string>> measurements = {
        {"100 км/ч", "сто километров в час"}, {"1 км/ч", "один километр в час"},
        {"2 км/ч", "два километра в час"}, {"21 мин", "двадцать одна минута"},
        {"22 мин", "двадцать две минуты"}, {"11 мин", "одиннадцать минут"},
        {"1,5 кг", "одна целая пять десятых килограмма"},
        {"٢ м/с", "два метра в секунду"}, {"-5°C", "минус пять градусов Цельсия"},
        {"2 мл", "два миллилитра"}, {"2кмX", "2кмX"},
        {"5 с половиной", "пять с половиной"}, {"2026 г.", "две тысячи двадцать шесть г."}
    };
    for (const auto & entry : measurements) require_eq(frontend.normalize(entry.first), entry.second, "Russian measurement " + entry.first);
    require_eq(frontend.normalize("1ч21мин"), std::string("один час двадцать одна минута"), "Russian compound duration shares recognition and noun agreement");
    require_eq(frontend.normalize("٢ч ٢٢мин"), std::string("два часа двадцать две минуты"), "Russian duration Unicode digits and independent coefficient genders");
    require_eq(frontend.normalize("11ч11мин"), std::string("одиннадцать часов одиннадцать минут"), "Russian duration teen noun forms");
    require_eq(frontend.normalize("1ч 2мин с другом"), std::string("один час две минуты с другом"), "duration vocabulary does not reinterpret Russian prepositions");
    auto money_pack = n::russian();
    n::Money invalid_money{{"1", "01"}, "RUB", ""};
    invalid_money.amount.inflection.gender = n::GrammaticalGender::Feminine;
    bool currency_gender_rejected = false;
    try { money_pack.verbalize(invalid_money, {"", 0}); }
    catch (const std::invalid_argument &) { currency_gender_rejected = true; }
    require_eq(currency_gender_rejected, true, "explicit currency coefficient gender cannot be silently discarded");
    invalid_money.amount.inflection = {};
    invalid_money.currency = "JPY";
    bool currency_rejected = false;
    try { money_pack.verbalize(invalid_money, {"", 0}); }
    catch (const std::invalid_argument &) { currency_rejected = true; }
    require_eq(currency_rejected, true, "unsupported currency cannot inherit another currency's names or precision");
    const std::vector<std::pair<std::string, std::string>> decimals = {
        {"0,002", "ноль целых две тысячных"}, {"1,1", "одна целая одна десятая"},
        {"1,10", "одна целая десять сотых"}, {"21,01", "двадцать одна целая одна сотая"},
        {"2,0001", "две целых одна десятитысячная"}, {"-12,50", "минус двенадцать целых пятьдесят сотых"},
        {"١,٠١", "одна целая одна сотая"}, {"0,00", "ноль целых ноль сотых"}
    };
    for (const auto & entry : decimals) require_eq(frontend.normalize(entry.first), entry.second, "Russian decimal " + entry.first);
    require_eq(frontend.normalize("-0,25"), std::string("минус ноль целых двадцать пять сотых"), "Russian negative zero retains the sign of the fractional value");
    n::RussianOptions nominative;
    nominative.inflection.grammatical_case = n::GrammaticalCase::Nominative;
    require_eq(n::Frontend(n::russian(nominative)).normalize("1,1"), std::string("одна целая одна десятая"),
        "explicit nominative context reaches decimal morphology");
    nominative.inflection.grammatical_case = n::GrammaticalCase::Genitive;
    require_eq(n::Frontend(n::russian(nominative)).normalize("1,1"), std::string("одной целой одной десятой"),
        "requested genitive reaches both parts of a decimal");
    require_eq(frontend.normalize("1ч1мин1с"), std::string("один час одна минута одна секунда"),
        "Russian compound-duration seconds reuse counted-noun agreement");
    require_eq(frontend.normalize("١ч ٢мин ٣с"), std::string("один час две минуты три секунды"),
        "Russian duration seconds share Unicode digits and horizontal separators");
    require_eq(frontend.normalize("1сек 2сек 5сек 4с с другом"),
        std::string("одна секунда две секунды пять секунд 4с с другом"),
        "explicit second abbreviations agree while ambiguous bare s remains untouched");
    bool precision_rejected = false;
    try { frontend.normalize("0,0000000000000000001"); }
    catch (const std::out_of_range &) { precision_rejected = true; }
    require_eq(precision_rejected, true, "unsupported denominator vocabulary fails explicitly rather than truncating precision");
    struct Case { n::GrammaticalCase grammatical_case; n::GrammaticalGender gender; const char * input; const char * expected; };
    const Case inflected[] = {
        {n::GrammaticalCase::Genitive, n::GrammaticalGender::Feminine, "21", "двадцати одной"},
        {n::GrammaticalCase::Dative, n::GrammaticalGender::Masculine, "22", "двадцати двум"},
        {n::GrammaticalCase::Accusative, n::GrammaticalGender::Feminine, "21", "двадцать одну"},
        {n::GrammaticalCase::Instrumental, n::GrammaticalGender::Masculine, "123", "ста двадцатью тремя"},
        {n::GrammaticalCase::Prepositional, n::GrammaticalGender::Feminine, "2001", "двух тысячах одной"},
        {n::GrammaticalCase::Dative, n::GrammaticalGender::Masculine, "2000", "двум тысячам"},
        {n::GrammaticalCase::Accusative, n::GrammaticalGender::Masculine, "1000", "одну тысячу"},
        {n::GrammaticalCase::Nominative, n::GrammaticalGender::Neuter, "1", "одно"}
    };
    for (const auto & entry : inflected) {
        n::RussianOptions options;
        options.inflection = {entry.grammatical_case, entry.gender};
        require_eq(n::Frontend(n::russian(options)).normalize(entry.input), std::string(entry.expected), "explicit Russian inflection");
    }
    auto legacy = n::russian();
    auto leading_one = n::internal::regex_rule("leading-one-presentation", 0,
        R"(^(?:один|одна|одно|одного|одной|одному|одним|одном|одну) (?=(?:тысяч|миллион|миллиард|триллион)))",
        [](const std::cmatch &, const n::Context &) -> std::optional<n::Value> { return n::Expansion{""}; });
    legacy.verbalize = [read = legacy.verbalize, match = leading_one.bind(n::UnicodeForm::Preserve)](
        const n::Value & value, const n::Context & context) {
        auto text = read(value, context);
        if (context.offset == 0) {
            if (const auto prefix = match({text, 0})) text.erase(0, prefix->length);
        }
        return text;
    };
    require_eq(n::Frontend(legacy).normalize("1001001"), std::string("миллион одна тысяча один"), "leading-one presentation does not erase lower scale agreement");
    n::Number value{"2", ""};
    value.inflection = n::Inflection{n::GrammaticalCase::Genitive, n::GrammaticalGender::Feminine};
    auto pack = n::russian();
    require_eq(pack.verbalize(value, {"2", 0, 1}), std::string("двух"), "typed numbers carry inflection independently of text recognition");
    bool unsupported = false;
    try { n::EnglishNumberWords().number(value); }
    catch (const std::invalid_argument &) { unsupported = true; }
    require_eq(unsupported, true, "unsupported inflection cannot be silently ignored");
}

void test_russian_context() {
    const n::Frontend frontend(n::russian());
    const std::vector<std::pair<std::string, std::string>> cases = {
        // Percent.
        {"5% и 1,5%", "пять процентов и одна целая пять десятых процента"}, {"21 %", "двадцать один процент"},
        {"от 0,5% до 21%", "от нуля целых пяти десятых процента до двадцати одного процента"},
        {"5%-й раствор", "пятипроцентный раствор"}, {"50%-ная скидка", "пятидесятипроцентная скидка"}, {"2,5%-ный", "2,5%-ный"},
        {"между 5% и 10%", "между пятью процентами и десятью процентами"}, {"в 5% от суммы", "в пять процентов от суммы"},
        // Clock times.
        {"Работаем с 9:00 до 18:30.", "Работаем с девяти ноль ноль до восемнадцати тридцати."},
        {"в 13:05", "в тринадцать ноль пять"}, {"к 10:30", "к десяти тридцати"}, {"счёт 21:15", "счёт двадцать один пятнадцать"},
        {"10:15:30", "десять часов пятнадцать минут тридцать секунд"}, {"10:30 pm", "двадцать два тридцать"}, {"12:00 am", "ноль ноль ноль"},
        {"24:30", "24:30"}, {"1:2", "1:2"},
        {"в соотношении 1:2", "в соотношении один к двум"}, {"масштаб 1:50 000", "масштаб один к пятидесяти тысячам"},
        {"масштаб 1:2,5", "масштаб 1:2,5"}, {"в 10:30 от вокзала", "в десять тридцать от вокзала"},
        // Years and decades.
        {"В 2026 году", "В две тысячи двадцать шестом году"}, {"к 2030 году", "к две тысячи тридцатому году"},
        {"в 988 году", "в девятьсот восемьдесят восьмом году"}, {"за 2025 год", "за две тысячи двадцать пятый год"},
        {"с 1995 по 2000 год", "с тысяча девятьсот девяносто пятого по двухтысячный год"},
        {"в 2020 и 2021 годах", "в две тысячи двадцатом и две тысячи двадцать первом годах"},
        {"с 22 года", "с двадцать второго года"}, {"за 22 года", "за двадцать два года"}, {"1 минута", "одна минута"}, {"21 минута", "двадцать одна минута"},
        {"11 минут", "одиннадцать минут"}, {"2 недели назад", "две недели назад"}, {"12 недель", "двенадцать недель"},
        {"22 страницы", "двадцать две страницы"}, {"2 новые книги", "две новые книги"}, {"2 новых стола", "два новых стола"},
        {"1 окно", "одно окно"}, {"2 окна", "два окна"}, {"1 сообщение", "одно сообщение"}, {"1 меню", "одно меню"},
        {"1 или 2 минуты", "одна или две минуты"}, {"2 или 3 недели", "две или три недели"}, {"1 ночь", "одна ночь"},
        {"1 день", "один день"}, {"1 запись", "одна запись"}, {"1 пароль", "один пароль"}, {"1 время", "одно время"},
        {"подожди 1 минуту", "подожди одну минуту"}, {"в 1 минуту", "в одну минуту"}, {"по 1 запросу", "по одному запросу"},
        {"в 1 версии", "в одной версии"}, {"на 2 недели", "на две недели"}, {"в 2 ночи", "в два ночи"},
        {"1 мужчина", "один мужчина"}, {"2 судьи", "два судьи"}, {"2 такси", "два такси"}, {"2 скачали", "два скачали"},
        {"2 и 3", "два и три"}, {"пункт 1 договора", "пункт один договора"}, {"ч. 2 статьи", "ч. два статьи"},
        {"пункты 1 и 2 статьи", "пункты один и два статьи"}, {"в соответствии с частью 2 статьи", "в соответствии с частью два статьи"},
        {"№ 2 модели", "№ два модели"}, {"1 победила", "один победила"}, {"2 посмотрели", "два посмотрели"}, {"51 лимита", "пятьдесят один лимита"},
        {"уже 2 ночи", "уже два ночи"}, {"на 1 ночь", "на одну ночь"}, {"игра 2 на 2 команды", "игра два на два команды"},
        {"в 1 сообщении", "в одном сообщении"}, {"в 1 строке", "в одной строке"}, {"на 1 ядре", "на одном ядре"},
        {"DirectX 2 или 3", "DirectX два или три"},
        {"21 год", "двадцать один год"}, {"в 41 году", "в сорок первом году"},
        {"в 2020–2022 годах", "в две тысячи двадцатом–две тысячи двадцать втором годах"},
        {"до 1990 г.р.", "до одной тысячи девятисот девяноста г.р."}, {"весом до 1500 г. муки", "весом до одной тысячи пятисот г. муки"},
        {"в 2026 г. компания", "в две тысячи двадцать шестом году компания"},
        {"в январе 2026 г. Москва", "в январе две тысячи двадцать шестого года. Москва"},
        {"2026 г.", "две тысячи двадцать шесть г."}, {"в 90-е годы", "в девяностые годы"}, {"в 90-х", "в девяностых"},
        {"к 90-м", "к девяностым"}, {"начало 2000-х", "начало двухтысячных"}, {"1990-е", "тысяча девятьсот девяностые"},
        // Ordinals and numerals with a written ending.
        {"20-е число", "двадцатое число"}, {"30-е мая", "тридцатое мая"}, {"3-е место", "третье место"}, {"5-е классы", "пятые классы"},
        {"3-я улица", "третья улица"}, {"1-ю главу", "первую главу"}, {"01-го сентября", "первого сентября"},
        {"на 5-й этаж", "на пятый этаж"}, {"в 5-й школе", "в пятой школе"}, {"ученик 5-й школы", "ученик пятой школы"},
        {"до 3-й главы", "до третьей главы"}, {"5-й городской больницы", "пятой городской больницы"},
        {"в 5-й и 6-й школах", "в пятой и шестой школах"}, {"5-й и 9-й этажи", "пятый и девятый этажи"},
        {"1-й бой.", "первый бой."}, {"5-й музей страны", "пятый музей страны"}, {"по 5-й авеню", "по пятой авеню"},
        {"инвалиды 1-й и 3-й группы", "инвалиды первой и третьей группы"}, {"за 3-й четвертью", "за третьей четвертью"},
        {"с 5-ю детьми", "с пятью детьми"}, {"20-е воскресенье", "двадцатое воскресенье"}, {"5-е числа", "пятые числа"},
        {"в 5-м классе", "в пятом классе"}, {"стал 5-м", "стал пятым"}, {"в том самом 18-м году", "в том самом восемнадцатом году"},
        {"2-х комнат", "двух комнат"}, {"22-х", "двадцати двух"}, {"5-х классов", "пятых классов"},
        {"5-ти дней", "пяти дней"}, {"7-ми дней", "семи дней"}, {"3-ех", "трёх"}, {"5\u2011Й ЭТАЖ", "пятый ЭТАЖ"},
        {"5-летний 5-ка 6-б GPT-5 COVID-19 5-АБВ 13-14-й", "5-летний 5-ка 6-б GPT-5 COVID-19 5-АБВ 13-14-й"},
        {"123456789012-й", "123456789012-й"},
        // Dates after a preposition.
        {"с 5 по 10 мая", "с пятого по десятое мая"}, {"5 и 6 мая", "пятого и шестого мая"}, {"к 5 мая", "к пятому мая"},
        {"между 5 мая и 6 мая", "между пятым мая и шестым мая"}, {"между 5 и 10 мая", "между пятым и десятым мая"},
        {"перед 9 мая", "перед девятым мая"}, {"на 05.05.2026", "на пятое мая две тысячи двадцать шестого года"},
        {"14 октября 26 года", "четырнадцатого октября двадцать шестого года"}, {"Сегодня 5 мая", "Сегодня пятого мая"},
        // Case after a preposition.
        {"С 10 до 12 часов", "С десяти до двенадцати часов"}, {"с 8 утра до 5 вечера", "с восьми утра до пяти вечера"},
        {"от 2 до 5 км", "от двух до пяти километров"}, {"с 5 кг до 10 кг", "с пяти килограммов до десяти килограммов"},
        {"в 5 км от города", "в пяти километрах от города"}, {"в 5 км", "в пять километров"},
        {"к 1000 км", "к одной тысяче километров"}, {"за 1000 км", "за одну тысячу километров"},
        {"через 1 мин", "через одну минуту"}, {"через 2 минуты", "через две минуты"},
        {"в течение 1ч 30мин", "в течение одного часа тридцати минут"},
        {"между 5 и 10 часами", "между пятью и десятью часами"}, {"при 5 °C", "при пяти градусах Цельсия"},
        {"от -5°C до 21°C", "от минус пяти градусов Цельсия до двадцати одного градуса Цельсия"},
        {"с 3 новыми друзьями", "с тремя новыми друзьями"}, {"с 2 сторон", "с двух сторон"}, {"с 1 стороны", "с одной стороны"},
        {"от 21 книги", "от двадцати одной книги"}, {"в 3 крупных городах", "в трёх крупных городах"}, {"в 5 раз", "в пять раз"},
        {"от 5–10 минут", "от пяти–десяти минут"}, {"с 3 его друзьями", "с тремя его друзьями"},
        {"до 1,5 кг", "до одной целой пяти десятых килограмма"}, {"до 12,50 руб.", "до двенадцати рублей, пятидесяти копеек."},
        {"к 21 руб.", "к двадцати одному рублю."}, {"от $5", "от пяти долларов"}, {"до 5 евро", "до пяти евро"},
        {"из-за 2 ошибок", "из-за двух ошибок"}, {"до\u00a0" "12 часов", "до\u00a0двенадцати часов"},
        // Without evidence for a case the reading does not change.
        {"витамин С 5 таблеток", "витамин С пять таблеток"}, {"Ниже 5 советов", "Ниже пять советов"},
        {"за 2 и более лет", "за два и более лет"}, {"за 2 такси", "за два такси"}, {"с 8000 случаев", "с восемь тысяч случаев"}, {"до (5)", "до (пять)"},
        {"по 5 рублей", "по пять рублей"}, {"до\n5", "до\nпять"}, {"в 2026", "в две тысячи двадцать шесть"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "Russian context " + entry.first);
    // The scan for a neighbouring word stays linear in the text.
    const auto wide = "а" + std::string(200000, ' ') + "б";
    require_eq(frontend.normalize(wide), wide, "Russian context keeps long whitespace");
    n::RussianOptions requested;
    requested.inflection.grammatical_case = n::GrammaticalCase::Dative;
    require_eq(n::Frontend(n::russian(requested)).normalize("до 5 км"), std::string("до пяти километрам"),
        "a requested case takes precedence over the preposition");
    n::RussianOptions extra;
    extra.extra_units.push_back({"дн", {"день", "дня", "дней"}, n::GrammaticalGender::Masculine});
    extra.extra_units.push_back({"мс", {"миллисекунда", "миллисекунды", "миллисекунд"}, n::GrammaticalGender::Feminine});
    require_eq(n::Frontend(n::russian(extra)).normalize("к 5 дн, к 5 мс, через 1 мс"),
        std::string("к пять дней, к пяти миллисекундам, через одну миллисекунду"),
        "extra units decline only when their forms follow a regular pattern");
    n::Options decomposed;
    decomposed.lexicon_form = n::UnicodeForm::NFD;
    const auto input = n::normalize_unicode("до 3-й главы", n::UnicodeForm::NFD);
    require_eq(n::normalize_unicode(n::Frontend(n::russian(), decomposed).normalize(input), n::UnicodeForm::NFC),
        std::string("до третьей главы"), "written endings match decomposed input");
}

void test_korean() {
    const n::Frontend frontend(n::make_language("ko"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"0", "영"}, {"10", "십"}, {"16", "십육"}, {"21", "이십일"}, {"100", "백"},
        {"101", "백일"}, {"1000", "천"}, {"1001", "천일"}, {"10000", "만"},
        {"10001", "만 일"}, {"1234567", "백이십삼만 사천오백육십칠"},
        {"100000000", "일억"}, {"111101111", "일억 천백십만 천백십일"},
        {"1000000000000", "일조"}, {"10000000000000000", "일경"},
        {"1.5", "일 점 오"}, {"0.04", "영 점 영사"}, {"-12.05", "마이너스 십이 점 영오"},
        {"Version 2.10.3", "Version 2.10.3"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "Korean " + entry.first);
    n::KoreanOptions strict;
    strict.large = n::LargeNumberReading::Error;
    bool overflow = false;
    try { n::Frontend(n::korean(strict)).normalize("18446744073709551616"); }
    catch (const std::out_of_range &) { overflow = true; }
    require_eq(overflow, true, "Korean overflow policy is explicit");
}

void test_dutch() {
    const n::Frontend frontend(n::make_language("nl"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"0", "nul"}, {"13", "dertien"}, {"14", "veertien"}, {"18", "achttien"},
        {"21", "eenentwintig"}, {"22", "tweeëntwintig"}, {"32", "tweeëndertig"}, {"43", "drieënveertig"},
        {"80", "tachtig"}, {"101", "honderdeen"}, {"338", "driehonderdachtendertig"},
        {"915", "negenhonderdvijftien"}, {"1000", "duizend"}, {"1001", "duizend een"},
        {"3254", "drieduizend tweehonderdvierenvijftig"},
        {"532283", "vijfhonderdtweeëndertigduizend tweehonderddrieëntachtig"},
        {"1000000", "een miljoen"}, {"2000000", "twee miljoen"}, {"1000000000", "een miljard"},
        {"1000000000000", "een biljoen"}, {"-12,05", "min twaalf komma nul vijf"},
        {"1.234", "duizend tweehonderdvierendertig"}, {"Versie 2.10.3", "Versie 2.10.3"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "Dutch " + entry.first);
    require_eq(frontend.normalize("Dhr. 22"), std::string("de heer tweeëntwintig"), "native Dutch titles compose with number grammar");
}

void test_turkish() {
    // Exact prepared strings from the unchanged Chatterbox multilingual
    // tokenizer test. No tokenizer vocabulary or IDs are part of this check.
    n::PreparationOptions tokenizer_unicode;
    tokenizer_unicode.unicode = n::UnicodeForm::NFKD;
    tokenizer_unicode.letter_case = n::LetterCase::Lower;
    for (const auto & pair : std::vector<std::pair<std::string, std::string>>{
        {"İstanbul", "i\u0307stanbul"}, {"İZMİR", "i\u0307zmi\u0307r"},
        {"İyi akşamlar", "i\u0307yi aks\u0327amlar"}, {"Işık", "is\u0327\u0131k"}}) {
        require_eq(n::prepare_text(pair.first, tokenizer_unicode), pair.second,
            "original Chatterbox Unicode preparation vector through shared NFKD/lowercase configuration");
    }
    const n::Frontend frontend(n::make_language("tr"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"0", "sıfır"}, {"6", "altı"}, {"14", "on dört"}, {"40", "kırk"}, {"60", "altmış"},
        {"100", "yüz"}, {"101", "yüz bir"}, {"365", "üç yüz altmış beş"},
        {"1000", "bin"}, {"1251", "bin iki yüz elli bir"}, {"2000", "iki bin"},
        {"1000000", "bir milyon"}, {"3000255", "üç milyon iki yüz elli beş"},
        {"1500000000", "bir milyar beş yüz milyon"}, {"8412000000000", "sekiz trilyon dört yüz on iki milyar"},
        {"1.234", "bin iki yüz otuz dört"}, {"-12,05", "eksi on iki virgül sıfır beş"},
        {"007", "yedi"}, {"Sürüm 2.10.3", "Sürüm 2.10.3"},
        {"2024/10/01", "2024/10/01"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "Turkish " + entry.first);
    const auto pack = n::turkish();
    require_eq(pack.verbalize(n::Number{"007", "", false, n::NumberReading::Digits}, {"007", 0, 3}),
        std::string("sıfır sıfır yedi"), "explicit Turkish digit reading retains zeroes");
    require_eq(frontend.normalize("Dr. 21"), std::string("doktor yirmi bir"), "native Turkish titles compose with grammar");
    auto lower_language = n::turkish();
    auto lower = n::codepoint_rule("turkish-lowercase", 0, [](uint32_t cp) -> std::optional<std::string> {
        if (cp == U'I') return "ı";
        if (cp == U'İ') return "i";
        return std::nullopt;
    });
    lower_language.add_rules({std::move(lower)});
    lower_language.add_rules({n::delimited_rule("annotation", "[", "]")});
    n::PreparationOptions lower_options;
    lower_options.letter_case = n::LetterCase::Lower;
    const n::Frontend lowercase(std::move(lower_language));
    require_eq(format_unprotected(lowercase.analyze(n::normalize_unicode("ISPARTA İZMİR [ID]", lower_options.unicode)), lower_options), std::string("ısparta izmir [ID]"), "explicit Turkish casing preserves annotation bytes");
    require_eq(format_unprotected(lowercase.analyze(n::normalize_unicode("I\u0307ZMİR IŞIK", lower_options.unicode)), lower_options), std::string("izmir ışık"), "NFC precedes Turkish case rules");

    auto upper_language = n::turkish();
    auto upper = n::codepoint_rule("turkish-uppercase", 0, [](uint32_t cp) -> std::optional<std::string> {
        if (cp == U'i') return "İ";
        return std::nullopt;
    });
    upper_language.verbalize = [read = upper_language.verbalize](const n::Value & value, const n::Context & context) {
        auto text = read(value, context);
        size_t pos = 0;
        while ((pos = text.find('i', pos)) != std::string::npos) { text.replace(pos, 1, "İ"); pos += 2; }
        return text;
    };
    upper_language.add_rules({std::move(upper)});
    n::PreparationOptions upper_options;
    upper_options.letter_case = n::LetterCase::Upper;
    require_eq(n::prepare_text(n::Frontend(std::move(upper_language)).normalize("izmir ışık 1"), upper_options),
        std::string("İZMİR IŞIK BİR"), "explicit Turkish casing applies to original and verbalized text");
}

void test_calendar_period_inference() {
    const n::Frontend explicit_only(n::english());
    require_eq(explicit_only.normalize("The 1990s music"), std::string("The 1990s music"),
        "ambiguous calendar periods are preserved without inference");
    require_eq(explicit_only.normalize("1990s 2020s ١٩٩٠s 1990 s 90s 1991s A1990s"),
        std::string("1990s 2020s ١٩٩٠s one thousand nine hundred ninety seconds ninety seconds one thousand nine hundred ninety one seconds A1990s"),
        "period ambiguity preserves the source while unambiguous seconds and identifiers retain their paths");
    n::Options inferred;
    inferred.rules = n::RuleSelection::IncludeHeuristics;
    const n::Frontend prose(n::english(), inferred);
    require_eq(prose.normalize("The 1990s music and the 2020s."),
        std::string("The nineteen nineties music and the twenty twenties."), "contextual plural calendar-period reading");
    require_eq(prose.normalize("in the 1980s, the 1900s and the 2000s"),
        std::string("in the nineteen eighties, the nineteen hundreds and the two thousands"),
        "calendar-period spelling does not infer a decade versus century extent");
    require_eq(prose.normalize("the ١٩٩٠s"), std::string("the nineteen nineties"), "calendar periods use shared Unicode numeric recognition");
    require_eq(prose.normalize("Wait 1990s; the 1990 s; the 1991s"),
        std::string("Wait 1990s; the one thousand nine hundred ninety seconds; the one thousand nine hundred ninety one seconds"),
        "ambiguous bare periods are preserved; separated units and non-period quantities remain seconds");
    require_eq(prose.normalize("The A1990s the 1990style"), std::string("The A1990s the 1990style"),
        "period inference preserves identifier boundaries");
    n::EnglishOptions disabled;
    disabled.numeric_classes = std::vector<n::NumericClass>{};
    require_eq(n::Frontend(n::english(disabled), inferred).normalize("The 1990s"), std::string("The 1990s"),
        "disabling numbers also disables contextual calendar-period reading");
}

void test_paired_number_reading() {
    const n::EnglishNumberWords words;
    struct Numeral { const char * digits; const char * cardinal; const char * ordinal; };
    const Numeral numerals[] = {
        {"0", "zero", "zeroth"}, {"7", "seven", "seventh"}, {"13", "thirteen", "thirteenth"},
        {"21", "twenty one", "twenty first"}, {"100", "one hundred", "one hundredth"},
        {"101", "one hundred one", "one hundred first"},
        {"1234", "one thousand two hundred thirty four", "one thousand two hundred thirty fourth"},
        {"1000000", "one million", "one millionth"}, {"20000000000", "twenty billion", "twenty billionth"}
    };
    for (const auto & entry : numerals) {
        require_eq(words.integer(entry.digits), std::string(entry.cardinal), "Tiny Voca cardinal");
        require_eq(words.ordinal(entry.digits), std::string(entry.ordinal), "Tiny Voca ordinal");
    }
    // Unchanged paired-number expectations from Tiny Voca's numbers() suite.
    const std::vector<std::pair<int, std::string>> cases = {
        {1984, "nineteen eighty four"}, {1905, "nineteen oh five"}, {1900, "nineteen hundred"},
        {2000, "two thousand"}, {2005, "twenty oh five"}, {2026, "twenty twenty six"},
        {720, "seven twenty"}, {4070, "forty seventy"},
        {0, "zero"}, {7, "seven"}, {99, "ninety nine"}, {100, "one hundred"},
        {700, "seven hundred"}, {1000, "one thousand"}, {9999, "ninety nine ninety nine"}
    };
    for (const auto & entry : cases) require_eq(words.year_pairs(entry.first), entry.second, "paired number " + std::to_string(entry.first));
    const std::vector<std::pair<int, std::string>> years = {
        {1984, "nineteen eighty four"}, {1905, "nineteen oh five"}, {1900, "nineteen hundred"},
        {2000, "two thousand"}, {2005, "two thousand five"}, {2026, "twenty twenty six"},
        {720, "seven hundred twenty"}, {4070, "four thousand seventy"},
        {1005, "ten oh five"}, {3000, "three thousand"}
    };
    for (const auto & entry : years) require_eq(words.year(entry.first), entry.second, "calendar year " + std::to_string(entry.first));
    n::EnglishNumberFormat separated;
    separated.scales = n::ScaleWordJoin::Comma;
    const n::EnglishNumberWords separated_words(separated);
    require_eq(separated_words.integer("2005"), std::string("two thousand, five"), "quantity retains selected scale punctuation");
    require_eq(separated_words.year(2005), std::string("two thousand five"), "calendar year does not acquire quantity scale punctuation");

    auto written = n::english();
    // An explicit reading policy, not a change to the shared numeric scanner.
    written.add_rules({{"written-digit-sequences", 200, [](const n::Context & context) -> std::optional<n::Match> {
        auto match = n::recognize_number(context);
        if (!match) return std::nullopt;
        auto & value = std::get<n::Number>(match->value);
        if (!value.fraction.empty() || !((value.integer.size() > 1 && value.integer.front() == '0') || value.integer.size() > 18)) return std::nullopt;
        value.reading = n::NumberReading::Digits;
        return match;
    }}});
    const n::Frontend written_frontend(std::move(written));
    const std::vector<std::pair<std::string, std::string>> written_cases = {
        {"1,234", "one thousand two hundred thirty four"}, {"3.14", "three point one four"},
        {"007", "zero zero seven"}, {"123456789012345678901234", "one two three four five six seven eight nine zero one two three four five six seven eight nine zero one two three four"},
        {"0.5", "zero point five"}, {"10", "ten"}
    };
    for (const auto & entry : written_cases) require_eq(written_frontend.normalize(entry.first), entry.second, "Tiny Voca written number " + entry.first);

    n::EnglishOptions duration_options;
    duration_options.duration = n::EnglishDurationReading::Conjoined;
    const auto durations = n::english(duration_options);
    require_eq(durations.verbalize(n::Duration{{{{"2", ""}, "h"}, {{"3", ""}, "min"}, {{"45", ""}, "s"}}}, {"", 0}),
        std::string("two hours, three minutes and forty five seconds"), "Tiny Voca three-part duration");
    require_eq(durations.verbalize(n::Duration{{{{"1", ""}, "min"}, {{"1", ""}, "s"}}}, {"", 0}),
        std::string("one minute and one second"), "Tiny Voca two-part duration");
    require_eq(durations.verbalize(n::Duration{{{{"1", ""}, "h"}}}, {"", 0}),
        std::string("one hour"), "Tiny Voca one-part duration");
}

void test_italian() {
    const n::Frontend frontend(n::make_language("it"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"0", "zero"}, {"17", "diciassette"}, {"21", "ventuno"}, {"23", "ventitré"},
        {"28", "ventotto"}, {"38", "trentotto"}, {"101", "centouno"}, {"103", "centotré"},
        {"108", "centotto"}, {"180", "centottanta"}, {"281", "duecentottantuno"},
        {"1000", "mille"}, {"1001", "milleuno"}, {"1003", "milletré"}, {"23000", "ventitremila"},
        {"654321", "seicentocinquantaquattromilatrecentoventuno"},
        {"1.234", "milleduecentotrentaquattro"}, {"1000000", "un milione"},
        {"2000000", "due milioni"}, {"2100000", "due milioni e centomila"},
        {"1000000000", "un miliardo"}, {"-12,05", "meno dodici virgola zero cinque"},
        {"Version 2.10.3", "Version 2.10.3"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "Italian " + entry.first);
}

void test_spanish() {
    const n::Frontend frontend(n::make_language("es"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"16", "dieciséis"}, {"21", "veintiuno"}, {"22", "veintidós"}, {"26", "veintiséis"},
        {"31", "treinta y uno"}, {"100", "cien"}, {"101", "ciento uno"},
        {"500", "quinientos"}, {"700", "setecientos"}, {"900", "novecientos"},
        {"1000", "mil"}, {"21000", "veintiún mil"}, {"31001", "treinta y un mil uno"},
        {"1.234", "mil doscientos treinta y cuatro"}, {"1000000", "un millón"},
        {"21000000", "veintiún millones"}, {"1000000000", "mil millones"},
        {"1000000000000", "un billón"}, {"-12,05", "menos doce coma cero cinco"},
        {"Sra. García", "señora García"}, {"Version 2.10.3", "Version 2.10.3"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "Spanish " + entry.first);
}

void test_german() {
    const n::Frontend frontend(n::make_language("de"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"1", "eins"}, {"16", "sechzehn"}, {"17", "siebzehn"}, {"21", "einundzwanzig"},
        {"30", "dreißig"}, {"71", "einundsiebzig"}, {"101", "einhunderteins"},
        {"1001", "eintausendeins"}, {"1.234", "eintausendzweihundertvierunddreißig"},
        {"1000000", "eine Million"}, {"2000000", "zwei Millionen"},
        {"2120419", "zwei Millionen einhundertzwanzigtausendvierhundertneunzehn"},
        {"1000000000", "eine Milliarde"}, {"1000000000000", "eine Billion"},
        {"-12,05", "minus zwölf Komma null fünf"}, {"Version 2.10.3", "Version 2.10.3"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "German " + entry.first);
    n::GermanOptions strict;
    strict.large = n::LargeNumberReading::Error;
    bool overflow = false;
    try { n::Frontend(n::german(strict)).normalize("18446744073709551616"); }
    catch (const std::out_of_range &) { overflow = true; }
    require_eq(overflow, true, "German overflow policy is explicit");
}

void test_unicode_decimal_digits() {
    const n::Frontend canonical(n::Language{"test", n::numeric_rules({}, {n::NumericClass::Number}),
        [](const n::Value & value, const n::Context &) {
            const auto & number = std::get<n::Number>(value);
            return (number.negative ? "-" : "") + number.integer + (number.fraction.empty() ? "" : "." + number.fraction);
        }});
    for (const auto * input : {"٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹", "०१२३४५६७८९", "০১২৩৪৫৬৭৮৯",
            "๐๑๒๓๔๕๖๗๘๙", "၀၁၂၃၄၅၆၇၈၉", "０１２３４５６７８９",
            "𝟎𝟏𝟐𝟑𝟒𝟓𝟔𝟕𝟖𝟗", "𝟘𝟙𝟚𝟛𝟜𝟝𝟞𝟟𝟠𝟡"})
        require_eq(canonical.normalize(input), std::string("0123456789"), "Unicode Decimal digits retain exact canonical values");
    require_eq(canonical.normalize("1٢३"), std::string("123"), "digit value does not depend on the selected writing script");
    require_eq(canonical.normalize("١,٢٣٤.٠٥"), std::string("1234.05"), "grouping counts digits rather than UTF-8 bytes");
    require_eq(canonical.normalize("-१२.०५०"), std::string("-12.050"), "Unicode digits preserve sign and fractional precision");
    require_eq(canonical.normalize("ID١٢ α٣ модель٤ A١e٢"), std::string("ID١٢ α٣ модель٤ A١e٢"), "Unicode numeric identifiers remain literal");
    require_eq(canonical.normalize("٢٠٢٤/١٠/٠١"), std::string("٢٠٢٤/١٠/٠١"), "unsupported compound syntax does not partially convert Unicode digits");
    auto protected_language = n::english();
    protected_language.add_rules({n::delimited_rule("annotation", "[", "]")});
    require_eq(n::Frontend(protected_language).normalize("[ID١٢] ١٢"), std::string("[ID١٢] twelve"), "Unicode numeric recognition does not rewrite protected bytes");
    require_eq(n::Frontend(n::english()).normalize("٥kg"), std::string("five kilograms"), "declared units consume the same Unicode numeric value");
    require_eq(n::Frontend(n::french()).normalize("٢e"), std::string("deuxième"), "ordinal recognition uses canonical numeric values");
    require_eq(n::Frontend(n::chinese()).normalize("١٢٣人"), std::string("一百二十三人"), "Chinese script adjacency is not an identifier");
    require_eq(n::Frontend(n::japanese()).normalize("١٢٣人"), std::string("百二十三人"), "Japanese script adjacency is not an identifier");
    require_eq(n::Frontend(n::korean()).normalize("١٢٣명"), std::string("백이십삼명"), "Korean script adjacency is not an identifier");
    require_eq(n::Frontend(n::chinese()).normalize("3km/h٢"), std::string("3km/h٢"), "a Unicode digit cannot bypass a quantity's trailing boundary");
}

void test_digit_grouping() {
    n::NumericSyntax syntax;
    syntax.grouping = {3, 2};
    const n::EnglishNumberWords words;
    const n::Frontend grouped(n::Language{"custom", n::numeric_rules(syntax, {n::NumericClass::Number}),
        [words](const n::Value & value, const n::Context &) {
            if (const auto * number = std::get_if<n::Number>(&value)) return words.number(*number);
            return std::get<n::Expansion>(value).text;
        }});
    require_eq(grouped.normalize("12,34,567.05"),
        std::string("one million two hundred thirty four thousand five hundred sixty seven point zero five"),
        "primary and secondary grouping sizes are independent of language");
    require_eq(grouped.normalize("१२,३४,५६७"),
        std::string("one million two hundred thirty four thousand five hundred sixty seven"),
        "grouping sizes count Unicode digits rather than bytes");
    require_eq(grouped.normalize("123,456 1,23,45 1,234,567"), std::string("123,456 1,23,45 1,234,567"),
        "invalid groups are not partly verbalized");
    syntax.grouping = {4, 4};
    const auto match = n::recognize_number({"12,3456,7890", 0}, syntax);
    require_eq(std::get<n::Number>(match->value).integer, std::string("1234567890"),
        "grouping syntax has no hardcoded locale or three-digit group");
    syntax.grouping.primary = 0;
    bool rejected = false;
    try { n::numeric_rules(syntax); } catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "invalid grouping sizes fail when constructing rules");
    rejected = false;
    try { n::recognize_number({"1,234", 0}, syntax); } catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "direct numeric recognition validates grouping sizes too");
}

void test_unicode_numeric_separators() {
    const std::vector<std::pair<std::string, std::string>> languages = {
        {"fr", "mille"}, {"cs", "tisíc"}, {"hu", "ezer"}, {"ru", "одна тысяча"}
    };
    for (const auto & entry : languages) {
        const n::Frontend frontend(n::make_language(entry.first));
        for (const auto * input : {"1\u00a0" "000", "1\u202f" "000"})
            require_eq(frontend.normalize(input), entry.second, "Unicode grouping for " + entry.first);
    }
    n::NumericSyntax syntax;
    syntax.decimal = "\u066b";
    syntax.groupings = {"\u066c"};
    const n::Frontend declared(n::Language{"test", n::numeric_rules(syntax, {n::NumericClass::Number}), n::english().verbalize});
    require_eq(declared.normalize("1\u066c" "234\u066b" "05"),
        std::string("one thousand two hundred thirty four point zero five"), "declared UTF-8 separators produce the same canonical numeric value");
    require_eq(n::prepare_text(n::Frontend(n::make_language("cs")).normalize("1\t234"), n::PreparationOptions{}),
        std::string("jedna dvě stě třicet čtyři"), "whitespace collapse does not invent a grouping separator");
    syntax.decimal.clear();
    bool rejected = false;
    try { n::recognize_number({"12", 0}, syntax); }
    catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "the public scanner rejects an empty decimal spelling");
}

void test_numeral_use() {
    n::HungarianOptions modifier;
    modifier.inflection.use = n::NumeralUse::Attributive;
    const auto hungarian = n::hungarian(modifier);
    const n::Frontend counted(hungarian);
    require_eq(counted.normalize("Van 22 könyvem."), std::string("Van huszonkét könyvem."), "explicit Hungarian attributive profile");
    require_eq(counted.normalize("-2002"), std::string("mínusz kétezer-két"), "attributive morphology retains group boundaries and sign");
    require_eq(hungarian.verbalize(n::Number{"002", "", false, n::NumberReading::Digits}, {"", 0}),
        std::string("nulla nulla kettő"), "digit sequences do not inherit a cardinal's grammatical use");
    n::Number standalone{"22", ""};
    standalone.inflection.use = n::NumeralUse::Standalone;
    require_eq(hungarian.verbalize(standalone, {"", 0}), std::string("huszonkettő"), "an explicit span overrides the profile's numeral use");

    n::GermanOptions feminine;
    feminine.inflection.use = n::NumeralUse::Attributive;
    feminine.inflection.gender = n::GrammaticalGender::Feminine;
    const auto german = n::german(feminine);
    require_eq(n::Frontend(german).normalize("1 Blume"), std::string("eine Blume"), "German uses the same grammatical context contract");
    n::Number masculine{"1", ""};
    masculine.inflection.gender = n::GrammaticalGender::Masculine;
    require_eq(german.verbalize(masculine, {"", 0}), std::string("ein"), "a gender override retains the profile's attributive use");
    require_eq(n::Frontend(n::german()).normalize("1"), std::string("eins"), "default German numeral remains standalone");

    n::RussianOptions russian_options;
    russian_options.inflection.gender = n::GrammaticalGender::Feminine;
    const auto russian = n::russian(russian_options);
    n::Number genitive{"1", ""};
    genitive.inflection.grammatical_case = n::GrammaticalCase::Genitive;
    require_eq(russian.verbalize(genitive, {"", 0}), std::string("одной"), "partial case override retains Russian profile gender");
    require_eq(n::Frontend(russian).normalize("1000"), std::string("одна тысяча"), "unspecified Russian case remains nominative in scale agreement");

    n::Number wrong_gender{"2", ""};
    wrong_gender.inflection.gender = n::GrammaticalGender::Feminine;
    bool rejected = false;
    try { hungarian.verbalize(wrong_gender, {"", 0}); }
    catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "Hungarian does not silently accept gender inflection");
    n::Number wrong_case{"1", ""};
    wrong_case.inflection.grammatical_case = n::GrammaticalCase::Genitive;
    rejected = false;
    try { german.verbalize(wrong_case, {"", 0}); }
    catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "unimplemented German case forms fail explicitly");
    n::Number explicit_digits{"002", "", false, n::NumberReading::Digits};
    explicit_digits.inflection.use = n::NumeralUse::Attributive;
    rejected = false;
    try { hungarian.verbalize(explicit_digits, {"", 0}); }
    catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "explicitly inflected digits are not silently reinterpreted as a cardinal");
}

void test_czech() {
    const n::Frontend frontend(n::make_language("cs"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"0", "nula"}, {"1", "jedna"}, {"2", "dva"}, {"21", "dvacet jedna"},
        {"54", "padesát čtyři"}, {"100", "sto"}, {"200", "dvě stě"},
        {"300", "tři sta"}, {"400", "čtyři sta"}, {"500", "pět set"}, {"900", "devět set"},
        {"1000", "tisíc"}, {"2000", "dva tisíce"}, {"5000", "pět tisíc"},
        {"2168", "dva tisíce sto šedesát osm"}, {"2231", "dva tisíce dvě stě třicet jedna"},
        {"22000", "dvacet dva tisíc"}, {"1000000", "jeden milion"},
        {"2000000", "dva miliony"}, {"5000000", "pět milionů"},
        {"1300783", "jeden milion tři sta tisíc sedm set osmdesát tři"},
        {"1000000000", "jedna miliarda"}, {"2000000000", "dvě miliardy"},
        {"1 300 783", "jeden milion tři sta tisíc sedm set osmdesát tři"},
        {"-21", "minus dvacet jedna"}, {"3,14", "3,14"}, {"3.14", "3.14"},
        {"2024/10/01", "2024/10/01"}, {"1. kapitola", "1. kapitola"},
        {"Číslo 22 je správné.", "Číslo dvacet dva je správné."}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "Czech " + entry.first);
    require_eq(frontend.analyze("1.").spans.front().rule, std::string("ordinal.unclassified"),
        "declared but unavailable ordinal readings use shared preservation");
    n::CzechOptions neuter;
    neuter.inflection.gender = n::GrammaticalGender::Neuter;
    const auto pack = n::czech(neuter);
    require_eq(n::Frontend(pack).normalize("1 okno a 2 okna"), std::string("jedno okno a dvě okna"), "explicit Czech noun gender uses shared inflection");
    n::Number masculine{"1", ""};
    masculine.inflection.gender = n::GrammaticalGender::Masculine;
    require_eq(pack.verbalize(masculine, {"", 0}), std::string("jeden"), "Czech typed gender overrides the profile");
    n::Number genitive{"2", ""};
    genitive.inflection.grammatical_case = n::GrammaticalCase::Genitive;
    bool rejected = false;
    try { pack.verbalize(genitive, {"", 0}); }
    catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "unimplemented Czech case morphology is not approximated");
}

void test_hungarian() {
    const n::Frontend frontend(n::make_language("hu"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"0", "nulla"}, {"2", "kettő"}, {"12", "tizenkettő"}, {"20", "húsz"},
        {"22", "huszonkettő"}, {"200", "kétszáz"}, {"896", "nyolcszázkilencvenhat"},
        {"1000", "ezer"}, {"1001", "ezeregy"}, {"1100", "ezerszáz"},
        {"1772", "ezerhétszázhetvenkettő"}, {"2000", "kétezer"},
        {"2001", "kétezer-egy"}, {"2002", "kétezer-kettő"}, {"2100", "kétezer-száz"},
        {"3016", "háromezer-tizenhat"}, {"22000", "huszonkétezer"},
        {"22001", "huszonkétezer-egy"}, {"47563", "negyvenhétezer-ötszázhatvanhárom"},
        {"53000", "ötvenháromezer"}, {"62000000", "hatvankétmillió"},
        {"1000000", "egymillió"}, {"1000001", "egymillió-egy"},
        {"1001001", "egymillió-ezer-egy"},
        {"7490530", "hétmillió-négyszázkilencvenezer-ötszázharminc"},
        {"62 000 000", "hatvankétmillió"},
        {"-12,050", "mínusz tizenkettő vessző nulla öt nulla"},
        {"2024/10/01", "2024/10/01"}, {"2kg", "2kg"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "Hungarian " + entry.first);
    require_eq(n::hungarian().verbalize(n::Number{"002", "", false, n::NumberReading::Digits}, {"", 0}),
        std::string("nulla nulla kettő"), "Hungarian digit reading retains leading zeros and terminal two");
    n::HungarianOptions strict;
    strict.large = n::LargeNumberReading::Error;
    bool overflow = false;
    try { n::Frontend(n::hungarian(strict)).normalize("18446744073709551616"); }
    catch (const std::out_of_range &) { overflow = true; }
    require_eq(overflow, true, "Hungarian shares the explicit integer-range policy");
}

void test_french() {
    const n::Frontend frontend(n::make_language("fr"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"17", "dix-sept"}, {"21", "vingt et un"}, {"71", "soixante et onze"},
        {"80", "quatre-vingts"}, {"81", "quatre-vingt-un"}, {"91", "quatre-vingt-onze"},
        {"200", "deux cents"}, {"201", "deux cent un"}, {"280", "deux cent quatre-vingts"},
        {"80000", "quatre-vingt mille"}, {"200000", "deux cent mille"},
        {"80000000", "quatre-vingts millions"}, {"200000000", "deux cents millions"},
        {"1 234", "mille deux cent trente-quatre"}, {"-12,05", "moins douze virgule zéro cinq"},
        {"Mme. Martin a 21 ans.", "madame Martin a vingt et un ans."},
        {"Date 2024/10/01.", "Date premier octobre deux mille vingt-quatre."},
        {"18446744073709551616", "un huit quatre quatre six sept quatre quatre zéro sept trois sept zéro neuf cinq cinq un six un six"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "French " + entry.first);
    const std::vector<std::pair<std::string, std::string>> ordinals = {
        {"1er", "premier"}, {"1re", "première"}, {"2d", "second"}, {"2de", "seconde"},
        {"2e", "deuxième"}, {"3e", "troisième"}, {"4e", "quatrième"}, {"5e", "cinquième"},
        {"9e", "neuvième"}, {"21e", "vingt et unième"}, {"61e", "soixante et unième"},
        {"71e", "soixante et onzième"}, {"80e", "quatre-vingtième"}, {"100e", "centième"},
        {"124e", "cent vingt-quatrième"}, {"200e", "deux centième"},
        {"280e", "deux cent quatre-vingtième"}, {"432e", "quatre cent trente-deuxième"},
        {"1000e", "millième"}, {"1001e", "mille unième"},
        {"1224e", "mille deux cent vingt-quatrième"},
        {"115971e", "cent quinze mille neuf cent soixante et onzième"},
        {"1000320e", "un million trois cent vingtième"},
        {"2001000e", "deux millions millième"}
    };
    for (const auto & entry : ordinals) require_eq(frontend.normalize(entry.first), entry.second, "French ordinal " + entry.first);
    const auto french_language = n::french();
    const std::vector<std::pair<std::string, std::string>> feminine = {
        {"1", "une"}, {"21", "vingt et une"}, {"81", "quatre-vingt-une"},
        {"101", "cent une"}, {"1001", "mille une"}, {"21000", "vingt et un mille"},
        {"21001", "vingt et un mille une"}, {"1000000", "un million"}, {"1000001", "un million une"}
    };
    for (const auto & entry : feminine) {
        n::Number value{entry.first, ""};
        value.inflection.gender = n::GrammaticalGender::Feminine;
        require_eq(french_language.verbalize(value, {"", 0}), entry.second, "explicit French feminine cardinal " + entry.first);
    }
    n::Number first{"1", "", false, n::NumberReading::Ordinal};
    first.inflection.gender = n::GrammaticalGender::Feminine;
    require_eq(french_language.verbalize(first, {"", 0}), std::string("première"), "typed feminine ordinal agrees with written 1re");
    first.integer = "21";
    require_eq(french_language.verbalize(first, {"", 0}), std::string("vingt et unième"), "compound ordinal does not turn unième into uneième");
    first.inflection.gender = n::GrammaticalGender::Neuter;
    bool bad_gender = false;
    try { (void)french_language.verbalize(first, {"", 0}); }
    catch (const std::invalid_argument &) { bad_gender = true; }
    require_eq(bad_gender, true, "unsupported French neuter is explicit");
    require_eq(frontend.normalize("1e3 3.14e A2e 2eA 1reX 2,3e+4 -2e-3"), std::string("1e3 3.14e A2e 2eA 1reX 2,3e+4 -2e-3"), "French ordinals do not consume scientific notation, decimals or identifiers");
    require_eq(frontend.normalize("M. Dupont et Mme Martin"), std::string("monsieur Dupont et madame Martin"), "standard French title forms");
    require_eq(frontend.normalize("ltd."), std::string("ltd."), "model-specific ASCII pronunciation data is not a French default");
    const std::vector<std::pair<std::string, std::string>> dates = {
        {"01/02/2026", "premier février deux mille vingt-six"},
        {"02/01/2026", "deux janvier deux mille vingt-six"},
        {"2024-02-29", "vingt-neuf février deux mille vingt-quatre"},
        {"31.12.2026", "trente et un décembre deux mille vingt-six"},
        {"29/02/2023", "29/02/2023"}, {"31/04/2026", "31/04/2026"},
        {"ID2024/10/01 2024/10/01X", "ID2024/10/01 2024/10/01X"}
    };
    for (const auto & entry : dates)
        require_eq(frontend.normalize(entry.first), entry.second, "French calendar syntax " + entry.first);
    for (const auto * input : {"٠١/٠٢/٢٠٢٦", "०१/०२/२०२६", "０１/０２/２０２６"})
        require_eq(frontend.normalize(input), std::string("premier février deux mille vingt-six"),
            "date field widths count Unicode digits rather than bytes");
    require_eq(frontend.normalize("٢٠٢٤-٠٢-٢٩"), std::string("vingt-neuf février deux mille vingt-quatre"),
        "Unicode ISO date retains Gregorian leap validation");
    require_eq(frontend.normalize("٢٩/٠٢/٢٠٢٣ ٠١/٠٢-٢٠٢٦"), std::string("٢٩/٠٢/٢٠٢٣ ٠١/٠٢-٢٠٢٦"),
        "invalid Unicode dates and inconsistent separators remain unclassified");
    require_eq(frontend.normalize("2026/02/0001 001/02/2026"), std::string("2026/02/0001 001/02/2026"),
        "day fields have one or two digits rather than borrowing the year width");
    n::FrenchOptions numbers_only;
    numbers_only.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Number, n::NumericClass::Ordinal};
    require_eq(n::Frontend(n::french(numbers_only)).normalize("01/02/2026 et 12"),
        std::string("01/02/2026 et douze"), "French semantic selection preserves disabled calendar syntax");
    numbers_only.numeric_classes = std::vector<n::NumericClass>{};
    require_eq(n::Frontend(n::french(numbers_only)).normalize("Mme Martin: 1er, 21e, 12 et 01/02/2026."),
        std::string("madame Martin: 1er, 21e, 12 et 01/02/2026."),
        "French numeric selection includes lexical ordinal forms without disabling ordinary titles");
    n::FrenchOptions month_first;
    month_first.date_order = n::DateOrder::MonthDayYear;
    require_eq(n::Frontend(n::french(month_first)).normalize("01/02/2026"),
        std::string("deux janvier deux mille vingt-six"), "French date order is explicit, not guessed from values");
    require_eq(n::french().verbalize(n::Date{0, 2, 1}, {"", 0}), std::string("premier février"),
        "typed French dates can omit the year without inventing one");
    bool bad_date = false;
    try { n::french().verbalize(n::Date{2023, 2, 29}, {"", 0}); }
    catch (const std::invalid_argument &) { bad_date = true; }
    require_eq(bad_date, true, "invalid typed French dates fail explicitly");
    n::FrenchOptions strict;
    strict.large = n::LargeNumberReading::Error;
    bool overflow = false;
    try { n::Frontend(n::french(strict)).normalize("18446744073709551616"); }
    catch (const std::out_of_range &) { overflow = true; }
    require_eq(overflow, true, "French overflow policy is explicit");
    bool invalid = false;
    try { n::parse_integer_digits("999999999999999999999999999999x"); }
    catch (const std::invalid_argument &) { invalid = true; }
    require_eq(invalid, true, "shared integer parser validates digits after overflow");
}

void test_named_dates() {
    const n::Frontend english(n::english());
    const n::Frontend french(n::french());
    const n::Frontend russian(n::russian());
    require_eq(english.normalize("March ٣rd, ٢٠٢٦"), std::string("March third twenty twenty six"), "named English dates share Unicode digit recognition");
    require_eq(french.normalize("Le 1er février 2026."), std::string("Le premier février deux mille vingt-six."), "French lexical date and first-day morphology");
    require_eq(french.normalize("5 DÉCEMBRE 2026"), std::string("cinq décembre deux mille vingt-six"), "French named dates accept Unicode horizontal spaces and case-folded accents");
    require_eq(russian.normalize("5 декабря 2026 года."), std::string("пятого декабря две тысячи двадцать шестого года."), "declared year words do not get duplicated");
    require_eq(russian.normalize("05.12.2026г."), std::string("пятого декабря две тысячи двадцать шестого года."), "numeric dates share year-word completion without consuming the period");
    require_eq(russian.normalize("5 ДЕКАБРЯ ٢٠٢٦ г."), std::string("пятого декабря две тысячи двадцать шестого года."), "shared lexical date scanner is language and digit-script independent");
    require_eq(english.normalize("Jan. 3rd, 2026"), std::string("January third twenty twenty six"), "English abbreviation is expanded inside the typed date");
    require_eq(english.normalize("Sept 3, 2026"), std::string("September third twenty twenty six"), "checked alternative English month spelling");
    require_eq(english.normalize("march 3, 2026"), std::string("March third twenty twenty six"), "semantic month rendering uses canonical calendar data");
    require_eq(english.normalize("Jan arrived."), std::string("Jan arrived."), "standalone names are not globally replaced by month dictionaries");
    require_eq(french.normalize("Le 1er févr. 2026."), std::string("Le premier février deux mille vingt-six."), "French abbreviations share the same date grammar");
    require_eq(french.normalize("1er févr."), std::string("premier février."), "yearless abbreviated date retains its final punctuation");
    require_eq(russian.normalize("5 дек. 2026 г."), std::string("пятого декабря две тысячи двадцать шестого года."), "Russian abbreviation and year label compose without new parser code");
    require_eq(russian.normalize("5 дек."), std::string("пятого декабря."), "Russian yearless abbreviation does not delete the period");
    const auto pack = n::english();
    require_eq(pack.verbalize(n::Date{2026, 3, 3, n::DateNotation::MonthName}, {"", 0}),
        std::string("March third twenty twenty six"), "typed lexical dates do not need an English raw-spelling field");
    bool invalid_typed = false;
    try { pack.verbalize(n::Date{2026, 0, 3, n::DateNotation::MonthName}, {"", 0}); }
    catch (const std::invalid_argument &) { invalid_typed = true; }
    require_eq(invalid_typed, true, "English typed dates use the same calendar validation contract");
    bool classified = false;
    for (const auto & span : french.analyze("31 février 2026").spans) classified = classified || span.rule == "date.month_name";
    require_eq(classified, false, "lexical dates use Gregorian validation rather than matching a shape");
    classified = false;
    for (const auto & span : english.analyze("March\n3, 2026").spans) classified = classified || span.rule == "date.month_name";
    require_eq(classified, false, "horizontal separators do not join dates across paragraphs");
    require_eq(english.normalize("5 kg"), std::string("five kilograms"), "shared horizontal-space scanning also covers numeric quantities");
}

void test_contraction_interpretation() {
    // Original SanoTTS keep_contractions vectors. This selects punctuation
    // representation only; it does not interpret apostrophe-s or change words.
    auto apostrophe = n::internal::regex_rule("apostrophe.typography", 100, R"(([A-Za-z])'(?=[A-Za-z]))",
        [](const std::cmatch & match, const n::Context &) -> std::optional<n::Value> {
            return n::Expansion{match[1].str() + "’"};
        });
    const n::Frontend typography(literal_language({apostrophe}));
    for (const auto & pair : std::vector<std::pair<std::string, std::string>>{
        {"Don't stop, it's fine.", "Don’t stop, it’s fine."},
        {"rock'n'roll", "rock’n’roll"},
        {"'quoted' dogs' 'til 5'6 a ' b '", "'quoted' dogs' 'til 5'6 a ' b '"},
        {"", ""}, {"'", "'"}}) {
        require_eq(typography.normalize(pair.first), pair.second, "original SanoTTS contraction-punctuation contract through shared regex rule");
    }
    require_eq(typography.normalize("a'b'c"), std::string("a’b’c"), "consecutive internal apostrophes retain both boundaries");
    auto protected_typography = literal_language({apostrophe, n::delimited_rule("literal", "[", "]")});
    require_eq(n::Frontend(std::move(protected_typography)).normalize("[don't] don't"),
        std::string("[don't] don’t"), "typographic selection leaves protected annotations untouched");
    n::EnglishOptions language;
    language.contractions = n::ContractionReading::Expand;
    require_eq(n::Frontend(n::english(language)).normalize("She's gone. Blythe's book."),
        std::string("She's gone. Blythe's book."), "ambiguous apostrophe-s interpretation requires heuristic selection");
    n::Options policy;
    policy.rules = n::RuleSelection::IncludeHeuristics;
    const n::Frontend inferred(n::english(language), policy);
    require_eq(inferred.normalize("It's here. What's next?"), std::string("It is here. What is next?"), "explicit is-interpretation keeps stem case");
    require_eq(inferred.normalize("Blythe's book. ×he's αit's it'sX"),
        std::string("Blythe's book. ×he is αit's it'sX"), "contraction matching respects Unicode word boundaries");
    require_eq(inferred.normalize("[it's] https://example.com/it's"), std::string("[it is] https://example.com/it's"), "address protection precedes contraction interpretation");
    bool heuristic = false;
    for (const auto & rule : n::english(language).rules())
        if (rule.name == "contraction.is") heuristic = rule.basis == n::RuleBasis::ContextHeuristic;
    require_eq(heuristic, true, "contraction interpretation is declared in rule metadata");
}

void test_arabic() {
    const n::Frontend frontend(n::make_language("ar"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"0", "صفر"}, {"11", "أحد عشر"}, {"12", "اثنا عشر"},
        {"21", "واحد وعشرون"}, {"200", "مائتان"}, {"201", "مائتان وواحد"},
        {"2000", "ألفان"}, {"101000", "مائة وألف"}, {"200000", "مائتا ألف"},
        {"2000000", "مليونان"}, {"١٢٬٣٤٥", "اثنا عشر ألفًا وثلاثمائة وخمسة وأربعون"},
        {"−٣٫١٤", "سالب ثلاثة فاصلة واحد أربعة"},
        {"https://example.com/12", "https://example.com/12"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "Arabic " + entry.first);
    require_eq(n::Frontend(n::english()).normalize("−12"), std::string("minus twelve"), "Unicode mathematical minus belongs to shared numeric syntax");
    require_eq(frontend.normalize("−٢٬٠٠٠٫٥e−٣"), std::string("−٢٬٠٠٠٫٥e−٣"),
        "scientific identifiers use the pack's declared separators without reading partial quantities");
    require_eq(frontend.normalize("−٢−٣"), std::string("−٢−٣"), "unclassified Unicode-minus compounds are not partially read as unary quantities");
    n::ArabicOptions options;
    options.inflection.gender = n::GrammaticalGender::Feminine;
    require_eq(n::Frontend(n::arabic(options)).normalize("12 23"), std::string("اثنتا عشرة ثلاث وعشرون"), "Arabic feminine noun agreement");
    options.inflection.grammatical_case = n::GrammaticalCase::Genitive;
    require_eq(n::Frontend(n::arabic(options)).normalize("12 23 2000"), std::string("اثنتي عشرة ثلاث وعشرين ألفين"), "Arabic oblique morphology and masculine scale noun");
    options.inflection.use = n::NumeralUse::Attributive;
    bool rejected = false;
    try { n::Frontend(n::arabic(options)).normalize("12"); }
    catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "Arabic does not guess an absent counted noun");
}

void test_hindi() {
    const n::Frontend frontend(n::make_language("hi"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"0", "शून्य"}, {"15", "पन्द्रह"}, {"21", "इक्कीस"}, {"99", "निन्यानबे"},
        {"101", "एक सौ एक"}, {"1,001", "एक हज़ार एक"},
        {"1,23,456", "एक लाख तेईस हज़ार चार सौ छप्पन"},
        {"12,34,567", "बारह लाख चौंतीस हज़ार पाँच सौ सड़सठ"},
        {"१,२३,४५६", "एक लाख तेईस हज़ार चार सौ छप्पन"},
        {"1,00,00,000", "एक करोड़"}, {"1,00,00,00,000", "एक अरब"},
        {"1,00,00,00,00,000", "एक खरब"},
        {"मान -12.050 है।", "मान ऋण बारह दशमलव शून्य पाँच शून्य है।"},
        {"ID12 1,234,567 1,23,45", "ID12 1,234,567 1,23,45"}
    };
    for (const auto & entry : cases)
        require_eq(frontend.normalize(entry.first), entry.second, "Hindi " + entry.first);
    const auto language = n::hindi();
    require_eq(language.verbalize(n::Number{"007", "050", false, n::NumberReading::Digits}, {"", 0}),
        std::string("शून्य शून्य सात दशमलव शून्य पाँच शून्य"), "Hindi shared digit and decimal precision");
    bool rejected = false;
    try { frontend.normalize("1000000000000000000"); } catch (const std::out_of_range &) { rejected = true; }
    require_eq(rejected, true, "Hindi cardinal grammar has an explicit magnitude bound");
}

void test_vietnamese() {
    const n::Frontend frontend(n::make_language("vi"));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"0", "không"}, {"14", "mười bốn"}, {"15", "mười lăm"}, {"21", "hai mươi mốt"},
        {"24", "hai mươi tư"}, {"25", "hai mươi lăm"}, {"101", "một trăm lẻ một"},
        {"115", "một trăm mười lăm"}, {"124", "một trăm hai mươi tư"},
        {"1.001", "một nghìn không trăm lẻ một"}, {"1.010", "một nghìn không trăm mười"},
        {"1.100", "một nghìn một trăm"}, {"1.000.001", "một triệu lẻ một"},
        {"1.000.010", "một triệu mười"}, {"1.000.000.001", "một tỷ lẻ một"},
        {"1.000.000.000.000", "một nghìn tỷ"},
        {"Giá trị -12,050.", "Giá trị âm mười hai phẩy không năm không."},
        {"Số ١٢٣.", "Số một trăm hai mươi ba."},
        {"ID12 2026/12/07", "ID12 2026/12/07"}
    };
    for (const auto & entry : cases)
        require_eq(frontend.normalize(entry.first), entry.second, "Vietnamese " + entry.first);
    const auto language = n::vietnamese();
    require_eq(language.verbalize(n::Number{"007", "050", false, n::NumberReading::Digits}, {"", 0}),
        std::string("không không bảy phẩy không năm không"), "Vietnamese digits use shared precision handling");
    require_eq(language.verbalize(n::Number{"1", "", false, n::NumberReading::Ordinal}, {"", 0}),
        std::string("thứ nhất"), "Vietnamese explicit ordinal grammar");
    require_eq(language.verbalize(n::Number{"24", "", false, n::NumberReading::Ordinal}, {"", 0}),
        std::string("thứ hai mươi tư"), "Vietnamese compound ordinal grammar");
    bool rejected = false;
    try { frontend.normalize("1000000000000000000"); }
    catch (const std::out_of_range &) { rejected = true; }
    require_eq(rejected, true, "Vietnamese does not invent an unimplemented large cardinal reading");
}

void test_native_prose_lexicons() {
    const n::Frontend german(n::make_language("de"));
    require_eq(german.normalize("Prof. Dr. Müller hat 12 Bücher usw., und mehr."),
        std::string("Professor Doktor Müller hat zwölf Bücher und so weiter, und mehr."),
        "German standard lexical forms compose with native numbers and spelling");
    require_eq(german.normalize("Am Fr. treffen wir Dr. Müller."),
        std::string("Am Fr. treffen wir Doktor Müller."), "ambiguous weekday/title forms are not copied from XTTS");
    require_eq(german.normalize("Fr. St. Co. ADr. Dr.X"), std::string("Fr. St. Co. ADr. Dr.X"),
        "German ambiguous forms and identifiers remain written");
    const n::Frontend italian(n::make_language("it"));
    require_eq(italian.normalize("La sig.ra Rossi e la dott.ssa Verdi hanno 23 libri."),
        std::string("La signora Rossi e la dottoressa Verdi hanno ventitré libri."),
        "Italian standard forms do not require an invented trailing dot");
    require_eq(italian.normalize("La sig.na Bianchi e la prof.ssa Neri, ecc.; poi altro."),
        std::string("La signorina Bianchi e la professoressa Neri, eccetera; poi altro."),
        "Italian contracted forms use the same lexical engine");
    require_eq(italian.normalize("sig.ray dott.ssaX xsig.ra"), std::string("sig.ray dott.ssaX xsig.ra"),
        "Italian abbreviation boundaries do not match partial identifiers");
    const n::Frontend russian(n::make_language("ru"));
    require_eq(russian.normalize("г-н Иванов и г-жа Петрова, д-р Сидоров."),
        std::string("господин Иванов и госпожа Петрова, доктор Сидоров."), "Russian contracted titles use Cyrillic written forms without an extra dot");
    require_eq(russian.normalize("Т.Е. 12 пунктов и т. д., и т.п."),
        std::string("то есть двенадцать пунктов и так далее, и тому подобное"), "Russian prose abbreviations compose with shared case folding and numeral grammar");
    require_eq(russian.normalize("г. см. аг-н г-нX т.е.X г-ну"),
        std::string("г. см. аг-н г-нX т.е.X г-ну"), "Russian ambiguous forms, partial tokens and unsupported inflections remain written");
    const n::Frontend czech(n::make_language("cs"));
    require_eq(czech.normalize("NAPŘ. 12 věcí, tj. seznam atd., apod. tzn. příklad."),
        std::string("například dvanáct věcí, to jest seznam a tak dále, a podobně to znamená příklad."),
        "Czech lexical case folding and diacritics are native written forms");
    require_eq(czech.normalize("p. Ing. xnapř. např.X"), std::string("p. Ing. xnapř. např.X"),
        "Czech incomplete context and identifiers are not rewritten by an ad-hoc title rule");
    for (const auto * tag : {"de", "it", "cs"})
        require_eq(n::Frontend(n::make_language(tag)).normalize("Dr.Test@example.com https://example.com/sig.ra/nap%C5%99"),
            std::string("Dr.Test@example.com https://example.com/sig.ra/nap%C5%99"), "native lexical rules retain protected addresses");
}

void test_common_language_interface() {
    n::Inflection feminine; feminine.gender = n::GrammaticalGender::Feminine;
    n::NumericSyntax russian_syntax; russian_syntax.decimal = ","; russian_syntax.groupings = {" "};
    auto russian = n::russian();
    russian.add_rules({n::number_agreement_rule("agreement", 60, russian_syntax,
        {{"книга", feminine}, {"книги", feminine}})});
    n::Options selected; selected.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(russian, selected).normalize("21 книга, 2 книги, 21 стол"),
        std::string("двадцать одна книга, две книги, двадцать один стол"), "declared noun context applies independent numeral gender within one input");
    require_eq(n::Frontend(russian).normalize("21 книга"), std::string("двадцать одна книга"), "a commonly counted Russian noun selects the numeral gender by default");
    require_eq(n::prepare_text(n::Frontend(russian, selected).normalize("٢١ КНИГА 21 книгами 21\nкнига"), n::PreparationOptions{}),
        std::string("двадцать одна КНИГА двадцать один книгами двадцать один книга"), "agreement shares Unicode digits, casefolding and horizontal-space boundaries without suffix or paragraph guessing");
    require_eq(n::Frontend(russian, selected).normalize("ID21 книга [21 книга]"),
        std::string("ID21 книга [двадцать одна книга]"), "agreement does not read a coefficient out of an identifier");
    auto annotated_agreement = russian;
    annotated_agreement.add_rules({n::delimited_rule("annotation", "[", "]")});
    require_eq(n::Frontend(std::move(annotated_agreement), selected).normalize("[21 книга] 21 книга"),
        std::string("[21 книга] двадцать одна книга"), "agreement respects declared protected spans");
    auto french = n::french();
    french.add_rules({n::number_agreement_rule("agreement", 60, {}, {{"femmes", feminine}})});
    require_eq(n::Frontend(french, selected).normalize("21 femmes et 21 hommes"),
        std::string("vingt et une femmes et vingt et un hommes"), "the same agreement rule composes with another native language renderer");
    bool empty_agreement = false;
    try { n::number_agreement_rule("bad", 0, {}, {{"noun", {}}}); }
    catch (const std::invalid_argument &) { empty_agreement = true; }
    require_eq(empty_agreement, true, "agreement context must declare a grammatical request");
    for (const auto & c : language_cases) {
        const n::Frontend frontend(n::make_language(c.tag));
        require_eq(frontend.language(), std::string(c.tag), "common language identity");
        require_eq(frontend.normalize("12"), std::string(c.twelve), std::string("common interface ") + c.tag);
        require_eq(frontend.normalize("item 12 item"), std::string("item ") + c.twelve + " item",
            std::string("numeric grouping does not absorb neighboring prose: ") + c.tag);
    }
    bool rejected = false;
    try { n::make_language("unregistered"); }
    catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "unknown language does not silently use English");
}

void test_rendering_rules() {
    const std::vector<n::RenderingAlternative> compact_time = {
        {{{"minute", "0"}, {"second", ""}, {"notation", "clock"}}, "{hour_words}{hour_unit}"},
        {{}, "{default}"}
    };
    n::ChineseOptions chinese_time; chinese_time.time_patterns = compact_time;
    require_eq(n::Frontend(n::chinese(chinese_time)).normalize("3:00 3:05 3:00:05"),
        std::string("三点 三点五分 三点零分五秒"), "Chinese clock style uses conditional templates without dropping nonzero fields");
    n::JapaneseOptions japanese_time; japanese_time.time_patterns = compact_time;
    require_eq(n::Frontend(n::japanese(japanese_time)).normalize("3:00 3:05"),
        std::string("三時 三時五分"), "Japanese shares the same clock-template interface and semantic fields");
    require_eq(n::Frontend(n::chinese()).normalize("3:00"), std::string("三点零分"), "CJK conditional clock style does not change defaults");
    auto phone_style = n::english();
    const auto default_reader = phone_style.verbalize;
    phone_style.verbalize = [default_reader, words = n::EnglishNumberWords{}](const n::Value & value, const n::Context & context) {
        if (const auto * phone = std::get_if<n::Telephone>(&value)) {
            std::string out;
            for (const auto & group : phone->groups) {
                if (!out.empty()) out += ", ";
                out += words.digits(group, "oh");
            }
            return out;
        }
        return default_reader(value, context);
    };
    n::Options phone_options; phone_options.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(std::move(phone_style), phone_options).normalize("Call 555-0142; 0.5 remains decimal."),
        std::string("Call five five five, oh one four two; zero point five remains decimal."),
        "caller telephone digit style reuses typed groups without changing decimal zeros");
    n::EnglishOptions signed_style;
    signed_style.number_patterns = {
        {{{"negative", "true"}, {"fraction", ""}, {"reading", "cardinal"}}, "negative {integer_words}"},
        {{}, "{default}"}
    };
    require_eq(n::Frontend(n::english(signed_style)).normalize("The temperature is -5 degrees. -0.5"),
        std::string("The temperature is negative five degrees. minus zero point five"), "selected integer sign wording does not drop decimal information");
    n::EnglishOptions url_style;
    url_style.electronic = n::ElectronicReading::Verbalize;
    url_style.address_words.emplace_back("example", "example");
    auto urls_only = n::english(url_style);
    for (auto & rule : n::electronic_rules(n::ElectronicReading::Preserve))
        if (rule.name.rfind("electronic.email.", 0) == 0) urls_only.add_rules({std::move(rule)});
    require_eq(n::Frontend(std::move(urls_only)).normalize("https://example.com test@example.com"),
        std::string("h t t p s colon slash slash example dot com test@example.com"), "shared protection rules select literal emails alongside spoken URLs");
    n::ChineseOptions quote_style; quote_style.punctuation = n::PunctuationStyle::Speech;
    auto quotes = n::chinese(quote_style);
    quotes.add_rules({n::internal::literal_rule("quotes", 50, "\"", "'", n::WordBoundary::None)});
    require_eq(n::Frontend(std::move(quotes)).normalize("他把\"测试\"两个字读错了。"),
        std::string("他把'测试'两个字读错了."), "quote representation is explicit lexical data rather than another language flag");
    n::ChineseOptions unit_style;
    unit_style.units["GB"] = {"", "GB"};
    unit_style.units["ms"] = {"", "毫秒"};
    require_eq(n::Frontend(n::chinese(unit_style)).normalize("内存有32GB，延迟5ms，重量2kg。"),
        std::string("内存有三十二GB，延迟五毫秒，重量二千克。"),
        "Chinese vocabulary data replaces and extends unit readings without a verbalizer wrapper");
    unit_style.units.erase("GB");
    require_eq(n::Frontend(n::chinese(unit_style)).normalize("32GB 5ms 2kg"),
        std::string("32GB 五毫秒 二千克"), "erasing a Chinese unit removes only its recognition");
    unit_style.units = {{"GB", {"", "GB"}}};
    require_eq(n::Frontend(n::chinese(unit_style)).normalize("32GB 2kg"),
        std::string("三十二GB 2kg"), "replacing the vocabulary removes omitted units");
    n::EnglishOptions calendar;
    calendar.number_patterns = {
        {{{"integer", "[12][0-9]{3}"}, {"fraction", ""}, {"reading", "cardinal"}, {"negative", "false"}}, "{integer_year}", n::RuleBasis::ContextHeuristic},
        {{}, "{default}"}
    };
    n::Options calendar_selection;
    calendar_selection.rules = n::RuleSelection::IncludeHeuristics;
    const n::Frontend calendar_frontend(n::english(calendar), calendar_selection);
    require_eq(calendar_frontend.normalize("2000 2005 1905"), std::string("two thousand two thousand five nineteen oh five"), "calendar templates reuse numeric morphology instead of literal year exceptions");
    require_eq(calendar_frontend.normalize("2001st -2005"), std::string("two thousand first minus two thousand five"), "calendar templates retain ordinal and signed-quantity semantics");
    n::EnglishOptions options;
    options.number_patterns = {
        {{{"integer", "1[0-9]{3}"}}, "{integer_year_pairs}", n::RuleBasis::ContextHeuristic},
        {{}, "{default}"},
    };
    require_eq(n::Frontend(n::english(options)).normalize("1905"), std::string("one thousand nine hundred five"), "rendering heuristics are disabled by the same policy");
    n::Options inferred; inferred.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(n::english(), inferred).normalize("Call 111.111.1111."), std::string("Call one one one, one one one, one one one one."), "dotted telephone grammar");
    n::EnglishOptions version_digits;
    version_digits.versions = n::VersionReading::DigitsAfterFirst;
    require_eq(n::Frontend(n::english(version_digits)).normalize("Version 1.17.1."), std::string("Version one point one seven point one."), "version component readings are explicit");
    require_eq(n::Frontend(n::english(options), inferred).normalize("1905"), std::string("nineteen oh five"), "explicit opt in selects a paired year interpretation");
    options.time_patterns = {{{}, "{hour_words} hours {minute_words} minutes"}};
    require_eq(n::Frontend(n::english(options)).normalize("8:05."), std::string("eight hours five minutes."), "clock realization uses a data template");
    options.numbers.compounds = n::CompoundWordJoin::Hyphen;
    options.money_patterns = {
        {{{"currency", "USD"}, {"integer", "0"}, {"fraction", "[0-9]{2}"}, {"negative", "false"}, {"scale", ""}}, "{minor_words} {minor_unit}"},
        {{}, "{default}"},
    };
    require_eq(n::Frontend(n::english(options)).normalize("$0.27"), std::string("twenty-seven cents"), "currency realization conditions are explicit data");
    require_eq(n::Frontend(n::english(options)).normalize("$-0.27"), std::string("minus zero dollars and twenty-seven cents"), "cents-only templates must not discard a negative amount");
    require_eq(n::Frontend(n::english(options)).normalize("$0.27 million"), std::string("zero point two seven million dollars"), "cents-only templates must not discard a scale qualifier");
    n::EnglishOptions file_style;
    file_style.number_patterns = {
        {{{"source", R"(.*\.pdf)"}, {"integer", "[12][0-9]{3}"}, {"fraction", ""}}, "{integer_year}", n::RuleBasis::ContextHeuristic},
        {{}, "{default}"}
    };
    auto filenames = n::english(file_style);
    filenames.add_rules({n::filename_rule("filename", 100, {"pdf"}, n::NumberReading::Cardinal)});
    n::Options file_selection; file_selection.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(std::move(filenames), file_selection).normalize("report_2026.pdf and 1990 memories"),
        std::string("report underscore twenty twenty six dot pdf and one thousand nine hundred ninety memories"), "source-conditioned filename year style leaves ordinary counts unchanged");
    n::RenderingRules context_fields({{{{"source", "raw"}}, "{prefix}{word}{suffix}"}});
    require_eq(context_fields.render([](std::string_view name) -> std::string {
        if (name == "word") return "value";
        throw std::invalid_argument("unrequested semantic field");
    }, n::Context{"pre raw post", 4, 3}), std::string("pre value post"), "all language renderers share lazy source and surrounding-context fields");
    n::RenderingRules lazy({{{{"raw", "ok"}}, "{{{word}}}"}});
    const auto provider = [](std::string_view name) -> std::string {
        if (name == "raw") return "ok";
        if (name == "word") return "value";
        throw std::invalid_argument("unrequested field");
    };
    require_eq(lazy.render(provider), std::string("{value}"), "template escaping and lazy field resolution");
    for (const auto * field : {"integer_year", "integer_year_pairs"}) {
        n::EnglishOptions exact_year;
        exact_year.number_patterns = {{{}, std::string("{") + field + "}"}};
        const auto pack = n::english(exact_year);
        for (const auto * invalid : {"2005junk", "+2005", ""}) {
            bool rejected = false;
            try { pack.verbalize(n::Number{invalid, ""}, {"", 0}); }
            catch (const std::invalid_argument &) { rejected = true; }
            require_eq(rejected, true, "calendar templates validate the complete canonical digit payload");
        }
        bool overflow = false;
        try { pack.verbalize(n::Number{"99999999999999999999999", ""}, {"", 0}); }
        catch (const std::out_of_range &) { overflow = true; }
        require_eq(overflow, true, "calendar template range errors remain explicit");
    }
    n::EnglishOptions raw_numbers;
    raw_numbers.numbers.large = n::LargeNumberReading::Error;
    raw_numbers.number_patterns = {{{{"integer", "[0-9]{24}"}}, "{integer}"}, {{}, "{default}"}};
    const n::Frontend raw_frontend(n::english(raw_numbers));
    require_eq(raw_frontend.normalize("123456789012345678901234"), std::string("123456789012345678901234"),
        "raw template does not invoke an unused out-of-range cardinal renderer");
    auto default_numbers = raw_numbers;
    default_numbers.number_patterns = {{{}, "{default}"}};
    bool range_error = false;
    try { n::Frontend(n::english(default_numbers)).normalize("123456789012345678901234"); }
    catch (const std::out_of_range &) { range_error = true; }
    require_eq(range_error, true, "requesting default still propagates its range error");
    bool unknown = false;
    try { n::TextTemplate("{missing}").render(provider); }
    catch (const std::invalid_argument &) { unknown = true; }
    require_eq(unknown, true, "unknown rendering field fails explicitly");
}

void test_shared_address_preservation() {
    const std::string addresses = "https://example.com/2026/01/02?q=12.05&n=3kg#9 007@example.com";
    for (const auto & entry : language_cases) {
        const n::Frontend frontend(n::make_language(entry.tag));
        require_eq(frontend.normalize(addresses + " 12"), addresses + " " + entry.twelve,
            std::string("shared address syntax protects numeric fields in ") + entry.tag);
    }
    const n::Frontend plain(n::english());
    const auto long_url = "https://example.com/" + std::string(60000, 'a') + "/123?q=12.05";
    require_eq(plain.normalize(long_url), long_url, "address parsing stack does not grow with URI length");
    const auto long_email = std::string(60000, 'a') + "@example.com";
    require_eq(plain.normalize(long_email), long_email, "dot-atom parsing uses bounded parser stack");
    n::PreparationOptions unicode;
    unicode.unicode = n::UnicodeForm::NFKC;
    require_eq(n::Frontend(n::english()).normalize(n::prepare_text("ｈｔｔｐｓ://ｅｘａｍｐｌｅ.com/１２ １２", unicode)),
        std::string("https://example.com/12 twelve"), "prepared addresses protect compatibility-normalized fields");
    n::EnglishOptions none;
    none.numeric_classes = std::vector<n::NumericClass>{};
    require_eq(n::Frontend(n::english(none)).normalize("Dr.Smith@example.com Dr. Smith"),
        std::string("Dr.Smith@example.com Dr. Smith"), "numeric selection does not disable address protection or corrupt addresses with title rules");
    n::PreparationOptions lower;
    lower.letter_case = n::LetterCase::Lower;
    require_eq(format_unprotected(n::Frontend(n::english()).analyze("https://example.com/Case123 HELLO"), lower),
        std::string("https://example.com/Case123 hello"), "raw URI path case survives selected prose lowercasing");
    n::EnglishOptions spoken;
    spoken.electronic = n::ElectronicReading::Verbalize;
    require_eq(n::Frontend(n::english(spoken)).normalize("Dr.Smith@example.com"),
        std::string("Dr dot Smith at example dot com"), "explicit spoken address syntax outranks title expansion");
}

void test_electronic_readings() {
    {
        n::EnglishOptions files;
        files.numeric_classes = std::vector<n::NumericClass>{};
        files.address_words.emplace_back("pdf", "p d f");
        auto language = n::english(files);
        language.add_rules({n::filename_rule("filename", 100, {"pdf", "tar.gz"})});
        n::Options inferred;
        inferred.rules = n::RuleSelection::IncludeHeuristics;
        const n::Frontend filenames(language, inferred);
        require_eq(filenames.normalize("The file is report_2026.pdf."), std::string("The file is report underscore two zero two six dot p d f."), "explicit filename grammar uses shared identifier tokens");
        require_eq(filenames.normalize("résumé_٠٠٧.PDF archive.tar.gz"), std::string("résumé underscore zero zero seven dot p d f archive dot tar dot gz"), "Unicode filename words/digits and compound extensions");
        require_eq(filenames.normalize("Read report.pdf..."), std::string("Read report dot p d f..."), "filename grammar leaves sentence ellipsis outside the entity");
        require_eq(filenames.normalize("example.xyz report..pdf IDreport.pdfx /tmp/report.pdf C:\\docs\\report.pdf 1.2.3"), std::string("example.xyz report..pdf IDreport.pdfx /tmp/report.pdf C:\\docs\\report.pdf 1.2.3"), "unknown extensions, malformed names and unsupported paths stay whole");
        require_eq(filenames.normalize("https://example.com/report.pdf help@report.pdf"), std::string("https://example.com/report.pdf help@report.pdf"), "explicit addresses retain their protection before filename inference");
        require_eq(n::Frontend(language).normalize("report_2026.pdf"), std::string("report_2026.pdf"), "filename inference is disabled by the shared rule selection");
        n::EnglishOptions years;
        years.numeric_classes = std::vector<n::NumericClass>{};
        years.number_patterns = {
            {{{"integer", "[12][0-9]{3}"}, {"reading", "cardinal"}, {"negative", "false"}}, "{integer_year}", n::RuleBasis::ContextHeuristic},
            {{}, "{default}"}
        };
        auto year_language = n::english(years);
        year_language.add_rules({n::filename_rule("filename", 100, {"pdf"}, n::NumberReading::Cardinal)});
        require_eq(n::Frontend(year_language, inferred).normalize("report_2026.pdf"), std::string("report underscore twenty twenty six dot pdf"), "nested identifier numbers use the existing selected rendering templates");
        bool duplicate = false;
        try { n::Frontend(n::Language{"en", {n::filename_rule("filename", 100, {"pdf", "PDF"})}, n::english().verbalize}); }
        catch (const std::invalid_argument &) { duplicate = true; }
        require_eq(duplicate, true, "conflicting filename vocabulary fails during frontend binding");
        const auto parts = n::identifier_parts("é_٠٠٧");
        require_eq(std::get<n::Number>(parts.parts.back()).integer, std::string("007"), "identifier digits use the common Unicode digit scanner");
        files.address_symbols.emplace_back("→", "to");
        require_eq(n::english(files).verbalize(n::identifier_parts("α→007"), {"", 0}), std::string("α to zero zero seven"), "shared identifier rendering accepts explicit Unicode symbols without deleting non-Latin words");
        files.address_symbols.emplace_back("??", "question marks");
        bool bad_symbol = false;
        try { (void)n::english(files); }
        catch (const std::invalid_argument &) { bad_symbol = true; }
        require_eq(bad_symbol, true, "identifier symbol validation does not depend on email recognition being enabled");
        n::EnglishOptions identifiers;
        identifiers.numeric_classes = std::vector<n::NumericClass>{};
        identifiers.address_words.emplace_back("A", "ay");
        auto code_language = n::english(identifiers);
        auto code = n::internal::regex_rule("identifier.code", 100, R"(#[A-Z][0-9]+-[0-9]+)",
            [](const std::cmatch & match, const n::Context & context) -> std::optional<n::Value> {
                if (!n::word_boundary_before(context.text, context.offset) ||
                    !n::word_boundary_after(context.text, context.offset + static_cast<size_t>(match.length()))) return std::nullopt;
                auto value = n::identifier_parts(match.str());
                for (auto & part : value.parts) if (const auto * symbol = std::get_if<n::IdentifierSymbol>(&part)) {
                    if (symbol->text == "#") part = n::IdentifierWord{"number"};
                    else if (symbol->text == "-") part = n::IdentifierWord{","};
                }
                return value;
            });
        code.basis = n::RuleBasis::ContextHeuristic;
        code_language.add_rules({std::move(code)});
        auto punctuation = n::punctuation_rule("punctuation", 0);
        code_language.verbalize = [read = code_language.verbalize](const n::Value & value, const n::Context & context) {
            auto text = read(value, context);
            if (std::holds_alternative<n::Identifier>(value)) {
                size_t pos = 0;
                while ((pos = text.find(" ,", pos)) != std::string::npos) text.erase(pos, 1);
            }
            return text;
        };
        code_language.add_rules({std::move(punctuation)});
        require_eq(n::Frontend(code_language, inferred).normalize("Order #A7-4419 shipped."), std::string("Order number ay seven, four four one nine shipped."), "explicit code grammar composes the same identifier lexer and vocabulary");
        require_eq(n::Frontend(code_language, inferred).normalize("Order #A007-0044 shipped."), std::string("Order number ay zero zero seven, zero zero four four shipped."), "code formatting retains exact leading-zero components");
        require_eq(code_language.verbalize(n::identifier_parts("x-y"), {"x-y", 0, 3}), std::string("x dash y"), "code pause style does not modify other identifiers' shared symbol vocabulary");
        require_eq(n::Frontend(code_language).normalize("Order #A7-4419 shipped."), std::string("Order #A7-4419 shipped."), "identifier-code interpretation is not a global default");
    }
    n::EnglishOptions options;
    options.numeric_classes = std::vector<n::NumericClass>{};
    options.electronic = n::ElectronicReading::Verbalize;
    const n::Frontend frontend(n::english(options));
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"help@shop.example.co.uk", "help at shop dot example dot co dot u k"},
        {"user007+tag@example.com", "user zero zero seven plus tag at example dot com"},
        {"Email help@example.com.", "Email help at example dot com."},
        {"Visit https://example.com.", "Visit h t t p s colon slash slash example dot com."},
        {"http://example.com:8080/a", "h t t p colon slash slash example dot com colon eight zero eight zero slash a"},
        {"https://example.com/a_2?x=10&y=20#top", "h t t p s colon slash slash example dot com slash a underscore two question mark x equals one zero and y equals two zero hash top"},
        {"bad..local@example.com", "bad..local@example.com"}, {"x@-example.com", "x@-example.com"},
        {"x@example..com", "x@example..com"}, {"https://user@example.com", "https://user@example.com"},
        {"https://example.com:bad", "https://example.com:bad"}, {"https://example.com/a%ZZ", "https://example.com/a%ZZ"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), entry.second, "electronic reading " + entry.first);
    options.electronic = n::ElectronicReading::Preserve;
    require_eq(n::Frontend(n::english(options)).normalize("help@example.com"), std::string("help@example.com"), "address reading is opt in");
    options.electronic = n::ElectronicReading::Verbalize;
    auto language = n::english(options);
    language.add_rules({n::delimited_rule("annotation", "[", "]")});
    require_eq(n::Frontend(language).normalize("[help@example.com] help@example.com"),
        std::string("[help@example.com] help at example dot com"), "address grammar respects annotation protection");
    const n::Frontend components(n::Language{"test", n::electronic_rules(), [](const n::Value & value, const n::Context &) {
        if (const auto * email = std::get_if<n::Email>(&value)) return email->local + "|" + email->domain;
        const auto & url = std::get<n::Url>(value);
        return url.scheme + "|" + url.host + "|" + url.tail;
    }});
    require_eq(components.normalize("name+007@example.com"), std::string("name+007|example.com"), "email parser retains structural components");
    require_eq(components.normalize("https://example.com:80/a?q=2#x"), std::string("https|example.com|:80/a?q=2#x"), "URL parser retains components without decoding");
    require_eq(components.normalize("ftp://user@example.com"), std::string("ftp://user@example.com"), "unsupported URI authority is not an email");
    options.numeric_classes.reset();
    require_eq(n::Frontend(n::english(options)).normalize("user007@example.com"), std::string("user zero zero seven at example dot com"),
        "address recognition precedes generic numeric interpretation");
    require_eq(frontend.normalize("www.example.com nvidia.com"), std::string("www.example.com nvidia.com"), "bare-domain inference is off by default");
    n::Options inferred;
    inferred.rules = n::RuleSelection::IncludeHeuristics;
    const n::Frontend domains(n::english(options), inferred);
    require_eq(domains.normalize("www.example.com nvidia.com"), std::string("w w w dot example dot com nvidia dot com"), "explicit bare-domain inference");
    require_eq(domains.normalize("help@example.com https://example.com"), std::string("help at example dot com h t t p s colon slash slash example dot com"), "bare domains do not steal explicit addresses");
    require_eq(domains.normalize("foo..example.com"), std::string("foo..example.com"), "malformed domain is not partially recognized");
}

void test_numeric_composition() {
    const n::Frontend mixed_fraction_frontend(n::english());
    for (const auto & pair : std::vector<std::pair<std::string, std::string>>{
        {"2 ½", "two and a half"}, {"2½", "two and a half"},
        {"-½", "minus one half"}, {"−½", "minus one half"}, {"+½", "one half"},
        {"-2 ½", "minus two and a half"}, {"2 ¾", "two and three fourths"},
        {"1,000½", "one thousand and a half"}, {"1,000 ½", "one thousand and a half"},
        {"1,000 1/2", "one thousand and a half"}}) {
        require_eq(mixed_fraction_frontend.normalize(pair.first), pair.second, "vulgar/signed/grouped fraction: " + pair.first);
    }
    n::PreparationOptions folded;
    folded.unicode = n::UnicodeForm::NFKC;
    require_eq(n::prepare_text(n::Frontend(n::english()).normalize("1,000½"), folded),
               std::string("one thousand and a half"), "grouped mixed fraction after compatibility folding");

    const auto long_integer = std::string(60000, '9');
    std::string digit_words;
    digit_words.reserve(300000);
    for (size_t i = 0; i < long_integer.size(); ++i) { if (i) digit_words += ' '; digit_words += "nine"; }
    require_eq(n::Frontend(n::english()).normalize(long_integer), digit_words,
        "native grammar reaches its digit-reading policy without recursive parser overflow");
    n::EnglishOptions strict_large;
    strict_large.numbers.large = n::LargeNumberReading::Error;
    bool rejected_large = false;
    try { n::Frontend(n::english(strict_large)).normalize(long_integer); }
    catch (const std::out_of_range &) { rejected_large = true; }
    require_eq(rejected_large, true, "native grammar reaches its explicit large-number error policy");
    const auto compound_rules = n::numeric_rules({}, {n::NumericClass::MixedFraction});
    const auto compound = std::find_if(compound_rules.begin(), compound_rules.end(),
        [](const n::Rule & rule) { return rule.name == "fraction.mixed"; });
    const std::string large_fraction = "1 18446744073709551616/18446744073709551617";
    const auto parsed_fraction = compound->bind(n::UnicodeForm::Preserve)({large_fraction, 0});
    require_eq(parsed_fraction.has_value(), true, "proper fraction comparison is not limited by uint64");
    const auto & fraction_value = std::get<n::MixedFraction>(parsed_fraction->value);
    require_eq(fraction_value.fraction.numerator.integer, std::string("18446744073709551616"), "exact large mixed numerator");
    require_eq(fraction_value.fraction.denominator.integer, std::string("18446744073709551617"), "exact adjacent large mixed denominator");
    require_eq(compound->bind(n::UnicodeForm::Preserve)({"1 18446744073709551617/18446744073709551616", 0}).has_value(), false,
        "reversing adjacent large values makes an improper fraction");

    for (const auto form : {n::UnicodeForm::NFC, n::UnicodeForm::NFKC}) {
        n::PreparationOptions unicode;
        unicode.unicode = form;
        require_eq(n::prepare_text(n::Frontend(n::english()).normalize("I ran 1½ miles and 2⅖ miles."), unicode),
            std::string("I ran one and a half miles and two and two fifths miles."),
            "default English owns explicit mixed-fraction quantities before Unicode compatibility folding");
    }
    n::EnglishOptions scalars;
    scalars.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Number};
    require_eq(n::Frontend(n::english(scalars)).normalize("1½ 2⅖ 3² 4Ⅻ"),
        std::string("1½ 2⅖ 3² 4Ⅻ"), "unselected Unicode numeric compounds do not get partial scalar readings");
    n::EnglishOptions fractions;
    fractions.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Fraction, n::NumericClass::MixedFraction};
    fractions.numbers.fractions = n::FractionReading::CommonDenominator;
    const auto fraction_language = n::english(fractions);
    auto mixed_only = fractions;
    mixed_only.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::MixedFraction};
    require_eq(n::Frontend(n::english(mixed_only)).normalize("1½ ½"), std::string("one and a half ½"),
        "mixed-fraction selection does not rewrite standalone fractions when disabled");
    for (const auto form : {n::UnicodeForm::NFC, n::UnicodeForm::NFKC}) {
        n::PreparationOptions unicode;
        unicode.unicode = form;
        const n::Frontend mixed(fraction_language);
        const std::vector<std::pair<std::string, std::string>> fraction_cases = {
            {"1½", "one and a half"}, {"1 1/2", "one and a half"},
            {"2¾", "two and three quarters"}, {"¼", "one quarter"},
            {"3⅜", "three and three eighths"}, {"-1½", "minus one and a half"},
            {"−1½", "minus one and a half"}, {"−١ ١/٢", "minus one and a half"},
            {"1 2/3", "one and two thirds"}, {"A1½B", "A1½B"},
            {"½", "one half"}, {"¾", "three quarters"}, {"⅓", "one third"}, {"⅔", "two thirds"},
            {"⅛", "one eighth"}, {"⅜", "three eighths"}, {"⅝", "five eighths"}, {"⅞", "seven eighths"},
            {"⅐", "one seventh"}, {"⅑", "one ninth"}, {"⅒", "one tenth"},
            {"⅕", "one fifth"}, {"⅖", "two fifths"}, {"⅗", "three fifths"}, {"⅘", "four fifths"},
            {"⅙", "one sixth"}, {"⅚", "five sixths"}, {"2⅖", "two and two fifths"},
            {"٢⅖", "two and two fifths"}, {"-२½", "minus two and a half"},
            {"١ ١/٢", "one and a half"}, {"२ ३/४", "two and three quarters"},
            {"1 0001/0002", "one and a half"}
        };
        for (const auto & entry : fraction_cases) {
            const auto expected = form == n::UnicodeForm::NFKC && entry.first == "A1½B" ? std::string("A11⁄2B") : entry.second;
            require_eq(n::prepare_text(mixed.normalize(entry.first), unicode), expected, "explicit mixed fraction " + entry.first);
        }
        bool recognized_invalid = false;
        for (const auto & span : mixed.analyze("1 1/0 1 3/2").spans) recognized_invalid = recognized_invalid || span.rule == "fraction.mixed";
        require_eq(recognized_invalid, false, "mixed syntax requires a nonzero proper fractional part");
    }
    n::EnglishOptions units;
    units.units.push_back({"ft", "foot", "feet"});
    const n::Frontend custom_units(n::english(units));
    const std::vector<std::pair<std::string, std::string>> unit_cases = {
        {"3.2 GHz", "three point two gigahertz"}, {"1ft", "one foot"}, {"2ft", "two feet"},
        {"1.5ft", "one point five feet"}, {"1°C", "one degree Celsius"},
        {"2°C", "two degrees Celsius"}, {"1km/h", "one kilometer per hour"},
        {"2km/h", "two kilometers per hour"}, {"50%", "fifty percent"},
        {"2ftball", "2ftball"}
    };
    for (const auto & entry : unit_cases) require_eq(custom_units.normalize(entry.first), entry.second, "declarative unit reading " + entry.first);
    require_eq(n::Frontend(n::english()).normalize("2ft"), std::string("2ft"), "custom units do not change the default pack");
    bool duplicate_unit = false;
    units.units.push_back({"ft", "foot", "feet"});
    try { n::english(units); }
    catch (const std::invalid_argument &) { duplicate_unit = true; }
    require_eq(duplicate_unit, true, "ambiguous unit data fails at construction");
    n::EnglishOptions ranges;
    ranges.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Range};
    require_eq(n::Frontend(n::english(ranges)).normalize("10-15"), std::string("10-15"), "range inference is disabled by default");
    n::Options range_selection;
    range_selection.rules = n::RuleSelection::IncludeHeuristics;
    const n::Frontend range_frontend(n::english(ranges), range_selection);
    const std::vector<std::pair<std::string, std::string>> range_cases = {
        {"10-15", "ten to fifteen"}, {"2019-2021", "two thousand nineteen to two thousand twenty one"},
        {"1.5 – 2.5", "one point five to two point five"}, {"-5--2", "minus five to minus two"},
        {"1,000-2,000", "one thousand to two thousand"},
        {"A10-15", "A10-15"}, {"10-15B", "10-15B"}, {"2024-10-01", "2024-10-01"},
        {"1-2-3", "1-2-3"}, {"10-", "10-"}
    };
    for (const auto & entry : range_cases) require_eq(range_frontend.normalize(entry.first), entry.second, "explicit numeric range " + entry.first);
    require_eq(n::Frontend(n::english(), range_selection).normalize("10-15"), std::string("10-15"), "range capability is not enabled implicitly by other heuristic selection");
    n::EnglishOptions quantity_ranges;
    quantity_ranges.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Range, n::NumericClass::Money, n::NumericClass::Measurement};
    const n::Frontend quantities(n::english(quantity_ranges), range_selection);
    for (const auto & entry : std::vector<std::pair<std::string, std::string>>{
        {"5-10 €", "five to ten euros"}, {"1–2kg", "one to two kilograms"},
        {"$5-10", "five to ten dollars"}, {"$5-$10", "five to ten dollars"},
        {"£1–2", "one to two pounds"}, {"5–10°C", "five to ten degrees Celsius"},
        {"١–٢GiB", "one to two gibibytes"}, {"1.5–2.5kg", "one point five to two point five kilograms"},
        {"$1–2 million", "one to two million dollars"}, {"$1–2million", "one to two million dollars"},
        {"$1–2 millionx", "one to two dollars millionx"}})
        require_eq(quantities.normalize(entry.first), entry.second, "shared-unit quantity range " + entry.first);
    require_eq(n::Frontend(n::english(quantity_ranges)).normalize("5-10 €"), std::string("5-10 €"), "quantity range inference remains opt-in");
    require_eq(range_frontend.normalize("5-10kg"), std::string("5-10kg"), "range selection does not implicitly enable measurement grammar");
    n::NumericSyntax localized_ranges;
    localized_ranges.decimal = ",";
    localized_ranges.groupings = {" "};
    localized_ranges.units = {{"kg", "kg"}};
    const auto localized_rules = n::numeric_rules(localized_ranges, {n::NumericClass::Range, n::NumericClass::Measurement});
    const auto quantity_rule = std::find_if(localized_rules.begin(), localized_rules.end(), [](const n::Rule & rule) { return rule.name == "quantity.range"; });
    const auto localized_match = quantity_rule->bind(n::UnicodeForm::Preserve)({"١,٥–٢,٥kg", 0});
    require_eq(localized_match.has_value(), true, "range composition uses declared locale syntax and Unicode digits");
    const auto & quantity_range = std::get<n::QuantityRange>(localized_match->value);
    require_eq(quantity_range.first.fraction, std::string("5"), "first range bound retains exact fraction");
    require_eq(std::get<n::Measurement>(quantity_range.last).amount.integer, std::string("2"), "second range bound is the ordinary typed quantity");
    quantity_ranges.numeric_classes->push_back(n::NumericClass::Telephone);
    require_eq(n::Frontend(n::english(quantity_ranges), range_selection).normalize("555-0123"), std::string("five five five, zero one two three"), "quantity ranges retain existing telephone precedence");
    auto language = n::english();
    language.add_rules({n::numeric_operator_rule("operators", 90, {{"*", "times"}, {"+", "plus"}, {"-", "minus"}})});
    require_eq(n::Frontend(language).normalize("2*3 x*y -5"), std::string("two times three x*y minus five"), "numeric operators preserve nonnumeric and unary uses");
    require_eq(n::Frontend(language).normalize("٢*٣ २+३ ２*３"),
        std::string("two times three two plus three two times three"), "numeric operators share Unicode decimal recognition");
    auto arithmetic = n::english();
    arithmetic.add_rules({n::numeric_operator_rule("arithmetic", 150,
        {{"+", "plus"}, {"-", "minus"}, {"*", "times"}, {"/", "over"}, {"<=", "less than or equal to"}})});
    const n::Frontend arithmetic_frontend(std::move(arithmetic));
    require_eq(arithmetic_frontend.normalize("1 + 2 * 3 - 4 / 5"),
        std::string("one plus two times three minus four over five"), "operator composition reads a complete arithmetic chain without global symbol replacement");
    require_eq(arithmetic_frontend.normalize("2<=3 x<=y x*y -5"),
        std::string("two less than or equal to three x<=y x*y minus five"), "numeric operators preserve symbolic variables and unary signs");
    auto comparisons = n::english();
    comparisons.add_rules({n::numeric_operator_rule("comparisons", 90,
        {{"<", "is less than"}, {">", "is greater than"}, {"=", "equals"}})});
    const n::Frontend comparison_frontend(std::move(comparisons));
    require_eq(comparison_frontend.normalize("2<3 x<y"),
        std::string("two is less than three x<y"), "numeric comparisons preserve symbolic expressions");
    require_eq(comparison_frontend.normalize("I <3 music"),
        std::string("I <3 music"), "a heart without a left numeric operand remains intact");
    const n::Frontend default_math(n::english());
    require_eq(default_math.normalize("2<3 ٢ <= ٣ 2 <3 1,200>=1,100 0.2!=0.3"),
        std::string("two is less than three two is less than or equal to three two is less than three one thousand two hundred is greater than or equal to one thousand one hundred zero point two does not equal zero point three"),
        "default comparisons consume complete numeric operands, locale grouping and Unicode digits");
    require_eq(default_math.normalize("x2<3y x<y <3 <3.14 <tag> U.S. U.K. etc."),
        std::string("x2<3y x<y <3 <three point one four <tag> United States United Kingdom et cetera"),
        "defaults preserve identifiers, symbolic expressions, markup and hearts while expanding written abbreviations");
    auto symbolic = n::english();
    symbolic.add_rules({n::expression_rule("symbolic", 100,
        {{"=", "equals"}, {">", "is greater than"}, {"<", "is less than"}}, {}, n::ExpressionOperands::SingleLetterVariables)});
    require_eq(n::Frontend(std::move(symbolic)).normalize("Let a=10, b=20, b>a. Keep <3 and x2<3y."),
        std::string("Let a equals ten, b equals twenty, b is greater than a. Keep <3 and x2<3y."),
        "shared expression grammar replaces caller regexes without global punctuation replacement");
    auto french_math = n::french();
    n::NumericSyntax french_syntax; french_syntax.decimal = ","; french_syntax.groupings = {" "};
    french_math.add_rules({n::expression_rule("comparison", 90, {{"<", "est inférieur à"}}, french_syntax)});
    require_eq(n::Frontend(std::move(french_math)).normalize("1,5<2,5"),
        std::string("un virgule cinq est inférieur à deux virgule cinq"),
        "shared expressions use the selected language's decimal grammar and number rendering");
    auto french_operators = n::french();
    french_operators.add_rules({n::numeric_operator_rule("sum", 90, {{"+", "plus"}}, french_syntax)});
    require_eq(n::Frontend(std::move(french_operators)).normalize("1,5+2,5"),
        std::string("un virgule cinq plus deux virgule cinq"),
        "operator-level overrides validate operands with the caller's locale syntax");
    auto hindi_math = n::hindi();
    hindi_math.add_rules({n::expression_rule("sum", 90, {{"+", "जोड़"}})});
    require_eq(n::Frontend(std::move(hindi_math)).normalize("२+३"), std::string("दो जोड़ तीन"),
        "shared expressions accept Unicode operands without an English parser or verbalizer");
    auto chinese_math = n::chinese();
    chinese_math.add_rules({n::expression_rule("comparison", 90, {{"<", "小于"}})});
    require_eq(n::Frontend(std::move(chinese_math)).normalize("２<３"), std::string("二 小于 三"),
        "the shared expression grammar also composes with the native CJK renderer");
    n::NumericSyntax phone_syntax;
    phone_syntax.telephone_pattern = R"([0-9]{3}-[0-9]{4}-[0-9]{4})";
    auto phone_language = n::english();
    phone_language.add_rules({n::telephone_rule("telephone.alternate", 41, phone_syntax.telephone_pattern)});
    n::Options phone_selection; phone_selection.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(phone_language, phone_selection).normalize("135-4567-8900"),
        std::string("one three five, four five six seven, eight nine zero zero"), "language-supplied telephone syntax reuses shared typed telephone rendering");
    require_eq(n::Frontend(phone_language, phone_selection).normalize("555-0123"),
        std::string("five five five, zero one two three"), "additional grouping preserves the existing telephone grammar");
    require_eq(n::Frontend(phone_language).normalize("135-4567-8900"),
        std::string("135-4567-8900"), "custom telephone grammar retains heuristic opt-in");
    require_eq(n::Frontend(n::chinese(), phone_selection).normalize("电话是135-4567-8900。"),
        std::string("电话是一三五四五六七八九零零。"), "Chinese telephone groups share recognition and language-owned separators");
    require_eq(n::Frontend(n::chinese()).normalize("电话是135-4567-8900。"),
        std::string("电话是135-4567-8900。"), "Chinese telephone inference is disabled by default");
    bool empty_phone_grammar = false;
    phone_syntax.telephone_pattern.clear();
    try { n::numeric_rules(phone_syntax, {n::NumericClass::Telephone}); }
    catch (const std::invalid_argument &) { empty_phone_grammar = true; }
    require_eq(empty_phone_grammar, true, "empty telephone grammar fails during rule construction");
    auto hindi = n::hindi();
    hindi.add_rules({n::numeric_operator_rule("operators", 90, {{"+", "जोड़"}})});
    require_eq(n::Frontend(hindi).normalize("२+३ 2+3"), std::string("दो जोड़ तीन दो जोड़ तीन"),
        "the same operator grammar accepts language-specific readings without a model parser");
    n::EnglishOptions scales;
    scales.scale_suffixes = {{"K", "thousand"}, {"M", "million"}};
    require_eq(n::Frontend(n::english(scales)).normalize("4K 100m"), std::string("4K one hundred meters"), "declared scale inference still requires heuristic opt in");
    scales.number_patterns = {{{{"integer", "4"}}, "FOUR"}, {{}, "{default}"}};
    n::Options inferred;
    inferred.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(n::english(scales), inferred).normalize("4 4K"), std::string("FOUR FOUR thousand"), "affixed quantities share configured number rendering");
    scales.number_patterns.clear();
    require_eq(n::Frontend(n::english(scales), inferred).normalize("4K 100m 5Mxyz"), std::string("four thousand one hundred million 5Mxyz"), "scale precedence and complete suffix boundaries");
}

void test_prepared_protection() {
    auto url = n::internal::regex_rule("url", 0, R"(https?://[^ ]+)",
        [](const std::cmatch & match, const n::Context &) -> std::optional<n::Value> { return n::Protected{match.str()}; });
    url.phase = n::RulePhase::ProtectPrepared;
    n::PreparationOptions options;
    options.unicode = n::UnicodeForm::NFKC;
    options.letter_case = n::LetterCase::Lower;
    n::Frontend frontend(literal_language({url, n::delimited_rule("raw", "[", "]"), n::internal::literal_rule("replace", 0, "example", "CHANGED")}));
    const auto result = frontend.analyze("https://example.com/X");
    require_eq(result.spans.front().phase == n::RulePhase::ProtectPrepared, true, "trace distinguishes prepared protection");
    require_eq(format_unprotected(frontend.analyze(n::normalize_unicode("example", options.unicode)), options), std::string("changed"), "prepared protection has no retained request state");
    require_eq(format_unprotected(frontend.analyze(n::normalize_unicode("https://example.com/X", options.unicode)), options), std::string("https://example.com/X"), "prepared protection is repeatable");
}

void test_prose_controls() {
    // Echo's punctuation representation is selected data; speaker framing
    // remains outside normalization and is not reproduced by this profile.
    auto echo_marks = n::internal::lexicon_rule("punctuation.echo", 10,
        {{"…", "..."}, {"’", "'"}, {"”", "\""}, {"\n", " "}, {":", ","}, {";", ","}, {"—", ", "}},
        n::WordBoundary::None, n::CaseMatch::Exact);
    const n::Frontend echo_punctuation(literal_language({echo_marks}));
    require_eq(echo_punctuation.normalize("Time: 3; place — here… he said “go” and it’s fine.\nNext line."),
        std::string("Time, 3, place ,  here... he said “go\" and it's fine. Next line."),
        "original Echo punctuation vector without model-owned speaker framing");
    for (const auto & input : {"Hello world.", "[S1] Already tagged.", "(parenthesised start)", "This is S1 talking"}) {
        require_eq(echo_punctuation.normalize(input), std::string(input), "punctuation configuration does not insert or infer speaker tags");
    }
    auto labels = n::label_sequence_rule("labels", 0, {{"[", "]", "."}}, {"."});
    require_eq(n::Frontend(literal_language({labels})).normalize("[Alert]"), std::string("[Alert]"), "label interpretation is a heuristic");
    n::Options enabled;
    enabled.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(literal_language({labels}), enabled).normalize("[One][Two] Text [Three]"), std::string("One.Two. Text [Three]"), "label chains need no repeated rewrite; embedded brackets stay literal");
    const std::string chain = "【一】【二】【三】【四】";
    auto chinese_labels = n::label_sequence_rule("labels", 0, {{"【", "】", "。"}}, {"。"});
    const auto improved = n::Frontend(literal_language({chinese_labels}), enabled).normalize(chain);
    require_eq(improved, std::string("一。二。三。四。"), "arbitrary label chains use one recognition pass");
    using T = n::TokenClass;
    n::Spacing spacing({{"punctuation", {T::Any}, {T::Punctuation}, ""}});
    require_eq(spacing.format({{"see _identifier - note !", ""}}, n::RuleSelection::ExplicitOnly), std::string("see _identifier - note!"), "connector and dash classes are not sentence punctuation");
}

void test_script_spacing() {
    using T = n::TokenClass;
    const std::vector<n::SpacingRule> rules = {
        {"close-han", {T::Han}, {T::Han, T::Number}, ""},
        {"close-number", {T::Number}, {T::Han}, ""},
        {"before-word", {T::Han}, {T::Word}, " "},
        {"after-word", {T::Word}, {T::Han}, " "}
    };
    n::Options options;
    options.spacing = std::make_shared<n::Spacing>(rules, U"._", std::vector<std::pair<std::string, T>>{{"opaque-word", T::Word}});
    n::Frontend frontend(literal_language(), options);
    require_eq(frontend.normalize("这 是 一 段 文本 2026 年"), std::string("这是一段文本2026年"), "explicit Han and numeric spacing");
    require_eq(frontend.normalize("今天update到v2.3.1了"), std::string("今天 update 到 v2.3.1 了"), "word-containing token differs from bare numeric token");
    require_eq(frontend.normalize("русский текст 日本語"), std::string("русский текст 日本語"), "unmatched script gaps remain unchanged");
    auto opaque = literal_language({n::delimited_rule("opaque-word", "{", "}"), n::delimited_rule("speaker", "[", "]")});
    n::Frontend protected_frontend(opaque, options);
    require_eq(protected_frontend.normalize("甲{ a  B }乙[S1]丙"), std::string("甲 { a  B } 乙[S1]丙"), "protected bytes preserved with explicit external token classification");
    require_eq(protected_frontend.normalize("甲{ a  B }乙[S1]丙"), std::string("甲 { a  B } 乙[S1]丙"), "spacing reuse does not retain previous token state");
    auto heuristic = std::make_shared<n::Spacing>(std::vector<n::SpacingRule>{{"optional", {T::Han}, {T::Word}, " ", n::RuleBasis::ContextHeuristic}});
    options.spacing = heuristic;
    require_eq(n::Frontend(literal_language(), options).normalize("甲word"), std::string("甲word"), "boundary heuristics disabled by default");
    options.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(literal_language(), options).normalize("甲word"), std::string("甲 word"), "boundary heuristics obey common selection");
}

void test_structural_rules() {
    auto capitals = n::capital_words_rule("capitals", 0);
    require_eq(n::Frontend(literal_language({capitals})).normalize("HTMLParser CamelCase"), std::string("HTMLParser CamelCase"), "capital interpretation is opt in");
    n::Options heuristic;
    heuristic.rules = n::RuleSelection::IncludeHeuristics;
    require_eq(n::Frontend(literal_language({capitals}), heuristic).normalize("HTMLParser CamelCase HTML"), std::string("HTML Parser Camel Case HTML"), "capital groups retain whole acronyms");
    n::PunctuationRuns punctuation;
    punctuation.preserved = {{U'.', 3, "..."}};
    auto rule = n::punctuation_rule("punctuation", 0, punctuation);
    require_eq(n::Frontend(literal_language({rule})).normalize("Wait ... really !!??"), std::string("Wait... really?"), "ellipsis preservation and punctuation dominance");
}

void test_pictograph_cleanup() {
    const n::Frontend cleanup(n::Language{"und", {n::pictograph_rule("pictographs", 100)}, {}});
    require_eq(cleanup.normalize("go😀now"), std::string("go now"), "pictograph cleanup retains adjacent word boundaries");
    require_eq(cleanup.normalize("A👨‍👩‍👧‍👦B A👩🏽‍💻B A🇨🇦B"), std::string("A B A B A B"), "whole pictographic ZWJ/modifier/flag sequences are consumed");
    require_eq(n::prepare_text(cleanup.normalize("Sunny ☀ day")), std::string("Sunny day"), "explicit pictograph policy includes text-style pictographs");
    require_eq(cleanup.normalize("F♯ minor B♭ major C♮ ☿ ☆"), std::string("F♯ minor B♭ major C♮ ☿ ☆"), "symbol blocks are not assumed to be emoji");
    require_eq(cleanup.normalize("क्‍ष 3️⃣"), std::string("क्‍ष 3️⃣"), "non-pictographic joiners and numeric keycaps are not stripped");
    const std::string reserved = "\xF0\x9F\x80\xAC"; // U+1F02C: reserved, not an assigned Unicode 17 character.
    require_eq(cleanup.normalize(reserved), reserved, "future-reserved pictographic codepoints are not silently deleted");
    require_eq(n::Frontend(n::Language{"und", {}, {}}).normalize("go😀now"), std::string("go😀now"), "pictograph cleanup is not an implicit Unicode normalization behavior");
}

void test_roman_contexts() {
    require_eq(n::parse_roman_digits("CMXLIV").value(), uint64_t{944}, "pure Roman parsing is independent of context and language");
    for (const auto * input : {"", "IIII", "IIV", "IL", "VX", "MMMM", "iv", "IVx"})
        require_eq(n::parse_roman_digits(input).has_value(), false, std::string("unsupported Roman notation stays unrecognized: ") + input);
    auto language = n::english();
    language.add_rules({n::roman_number_rule("roman.ruler", 100, {{"Henry", "Henry the "}}, n::NumberReading::Ordinal)});
    language.add_rules({n::roman_number_rule("roman.series", 100, {{"War", "War "}, {"Chapter", "Chapter "}}, n::NumberReading::Cardinal)});
    n::Options inferred;
    inferred.rules = n::RuleSelection::IncludeHeuristics;
    const n::Frontend selected(language, inferred);
    require_eq(selected.normalize("Henry VIII and World War II."), std::string("Henry the eighth and World War two."), "same Roman syntax with explicitly different contextual readings");
    require_eq(selected.normalize("Henry XVII and World War XIX."), std::string("Henry the seventeenth and World War nineteen."), "Roman grammar is not a small model-local lookup");
    require_eq(selected.normalize("I prefer MIX and CIVIL."), std::string("I prefer MIX and CIVIL."), "Roman-looking ordinary words and pronouns require a declared label");
    require_eq(selected.normalize("Chapter IIII Chapter IIX Chapter VX Chapter MMMM Chapter IVx Chapter IV.pdf"), std::string("Chapter IIII Chapter IIX Chapter VX Chapter MMMM Chapter IVx Chapter IV.pdf"), "noncanonical and continued Roman tokens are not partly read");
    require_eq(selected.normalize("Chapter IV–V Chapter IV—VI Chapter IV_name"), std::string("Chapter IV–V Chapter IV—VI Chapter IV_name"), "single Roman grammar does not partly consume unsupported ranges or identifiers");
    require_eq(n::prepare_text(selected.normalize("Chapter XLIX Chapter\nIV")), std::string("Chapter forty nine Chapter IV"), "Roman label separator accepts horizontal Unicode spaces but not paragraph joins");
    require_eq(n::Frontend(language).normalize("Henry VIII and World War II."), std::string("Henry VIII and World War II."), "Roman interpretation is disabled by the shared selection policy");
    auto french = n::french();
    french.add_rules({n::roman_number_rule("roman.ruler", 100, {{"Louis", "Louis "}}, n::NumberReading::Cardinal)});
    require_eq(n::Frontend(french, inferred).normalize("Louis XIV"), std::string("Louis quatorze"), "shared Roman recognizer uses native French cardinal morphology");
    auto hindi = n::hindi();
    hindi.add_rules({n::roman_number_rule("roman.chapter", 100, {{"अध्याय", "अध्याय "}}, n::NumberReading::Cardinal)});
    require_eq(n::Frontend(hindi, inferred).normalize("अध्याय IV"), std::string("अध्याय चार"), "context labels and rendering are not restricted to Latin text");
    auto russian = n::russian();
    russian.add_rules({n::roman_number_rule("roman.ruler", 100, {{"Пётр", "Пётр "}}, n::NumberReading::Ordinal)});
    require_eq(n::Frontend(russian, inferred).normalize("Пётр I"), std::string("Пётр первый"), "shared Roman recognizer uses native Russian ordinal morphology");
    bool empty = false;
    try { (void)n::roman_number_rule("roman", 100, {}, n::NumberReading::Cardinal); }
    catch (const std::invalid_argument &) { empty = true; }
    require_eq(empty, true, "Roman inference cannot silently become an unbounded all-token rewrite");
}

void test_contract_errors() {
    bool rejected = false;
    try { n::Frontend(literal_language()).normalize(std::string("\xc0\xaf", 2)); }
    catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "reject malformed UTF-8");
    rejected = false;
    try { n::Frontend(literal_language({{"zero", 0, [](const n::Context &) { return std::optional<n::Match>{{0, n::Expansion{"x"}}}; }}})).normalize("a"); }
    catch (const std::logic_error &) { rejected = true; }
    require_eq(rejected, true, "zero length rule cannot stall traversal");
    rejected = false;
    try { n::Frontend(literal_language({n::internal::literal_rule("same", 0, "a", "b"), n::internal::literal_rule("same", 0, "b", "c")})); }
    catch (const std::invalid_argument &) { rejected = true; }
    require_eq(rejected, true, "duplicate rule names rejected");
}
void test_syntax_aggregate_compatibility() {
    n::NumericSyntax numeric{".", {","}, {3, 3}, n::DateOrder::ISO, {},
        n::NumericCompounds::Preserve, n::QuantityBoundary::UnicodeWord,
        {}, {}, {}, {}, {}, "[0-9]{3}-[0-9]{4}"};
    require_eq(numeric.telephone_pattern, std::string("[0-9]{3}-[0-9]{4}"), "original numeric aggregate positions remain valid");
    n::NamedDateSyntax named{{{"April", 4}}, n::DateOrder::MonthDayYear,
        {n::DateYearSeparator::Comma}, {}, [](int day) { return day == 1 ? std::string("st") : std::string("th"); }};
    require_eq(named.ordinal_suffix(1), std::string("st"), "original named-date aggregate callback position remains valid");
}
void test_quantity_vocabulary() {
    const n::Frontend english(n::english());
    const std::pair<const char *, const char *> cases[] = {
        {"1V 2mV 3kV", "one volt two millivolts three kilovolts"},
        {"1W 2kW 3MW", "one watt two kilowatts three megawatts"},
        {"1A 2mA 3kA", "one ampere two milliamperes three kiloamperes"},
        {"1Pa 2kPa 3MPa", "one pascal two kilopascals three megapascals"},
        {"0.5V -2kPa", "zero point five volts minus two kilopascals"},
        {"2mv 3KV 4pa", "2mv 3KV 4pa"},
        {"2kPaX", "2kPaX"},
        {"1mL 2ML", "one milliliter two megaliters"}, {"50mph", "fifty miles per hour"},
        {"0.5dB", "zero point five decibels"}, {"50‰", "fifty per thousand"},
        {"1tsp 2tbsp", "one teaspoon two tablespoons"},
        {"2kg/m²", "two kilograms per square meter"}, {"7cm²/unknown", "7cm²/unknown"}, {"2kg*unknown", "2kg*unknown"}, {"3mg/cm2", "three milligrams per square centimeter"},
        {"1cm² 2km³", "one square centimeter two cubic kilometers"},
        {"9.8m/s²", "nine point eight meters per second squared"},
        {"2kΩ 1MΩ", "two kiloohms one megaohm"}, {"1DB 2KΩ", "1DB 2KΩ"}
    };
    for (const auto & entry : cases) require_eq(english.normalize(entry.first), std::string(entry.second), std::string("quantity vocabulary: ") + entry.first);
    n::Options compatibility; compatibility.lexicon_form = n::UnicodeForm::NFKD;
    require_eq(n::Frontend(n::english(), compatibility).normalize(n::normalize_unicode("2kg/m² 3cm³", compatibility.lexicon_form)), std::string("two kilograms per square meter three cubic centimeters"), "ASCII dimensional spellings retain readings after compatibility preparation");
    const n::Frontend russian(n::russian());
    require_eq(russian.normalize(n::prepare_text("1Ω 2kΩ 5MΩ 21кОм")), std::string("один ом два килоома пять мегаомов двадцать один килоом"), "resistance unit family uses existing Russian noun agreement");
}
void test_spanish_money() {
    const n::Frontend frontend(n::spanish());
    const std::pair<const char *, const char *> cases[] = {
        {"Cuesta 5,32 € al día.", "Cuesta cinco euros con treinta y dos céntimos al día."},
        {"$1", "un dólar"}, {"US$ 5", "cinco dólares"}, {"$25/3/1230", "$25/3/1230"}, {"€21", "veintiún euros"}, {"£200", "doscientas libras"},
        {"£21,01", "veintiuna libras con un penique"}, {"£21.000", "veintiuna mil libras"},
        {"$-1,50", "menos un dólar con cincuenta centavos"},
        {"€0,01", "cero euros con un céntimo"}, {"€1,00", "un euro"},
        {"2.000.000 EUR", "dos millones de euros"},
        {"1.234,56€", "mil doscientos treinta y cuatro euros con cincuenta y seis céntimos"},
        {"€12,345", "doce coma tres cuatro cinco euros"},
        {"£1.200.000", "un millón doscientas mil libras"}, {"$20kg", "$20kg"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), std::string(entry.second), std::string("Spanish money: ") + entry.first);
    auto feminine = n::Number{"221", ""};
    feminine.inflection.gender = n::GrammaticalGender::Feminine;
    feminine.inflection.use = n::NumeralUse::Attributive;
    require_eq(n::spanish().verbalize(feminine, {"", 0}), std::string("doscientas veintiuna"), "Spanish counted-noun morphology is available through typed inflection");
    require_eq(frontend.normalize("221"), std::string("doscientos veintiuno"), "counted money grammar does not change standalone numbers");
}
void test_spanish_fractions() {
    const n::Frontend frontend(n::spanish());
    const std::pair<const char *, const char *> cases[] = {
        {"½", "un medio"}, {"⅔", "dos tercios"}, {"¾", "tres cuartos"},
        {"2/5", "dos quintos"}, {"21/8", "veintiún octavos"},
        {"-2/7", "menos dos séptimos"}, {"0/3", "cero tercios"},
        {"1/11", "uno sobre once"}, {"3/100", "tres sobre cien"},
        {"1½", "uno y medio"}, {"-2½", "menos dos y medio"},
        {"2 3/4", "dos y tres cuartos"}, {"٢/٩", "dos novenos"},
        {"los 17/18 de junio", "los 17/18 de junio"}, {"1/0", "1/0"},
        {"12/03/2021", "doce de marzo de dos mil veintiuno"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), std::string(entry.second), std::string("Spanish fraction: ") + entry.first);
    n::SpanishOptions counts; counts.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Number};
    require_eq(n::Frontend(n::spanish(counts)).normalize("2/5"), std::string("2/5"), "Spanish fraction grammar can be excluded explicitly");
    const auto language = n::spanish();
    require_eq(language.verbalize(n::Fraction{{"2", "", true}, {"3", "", true}}, {"", 0}), std::string("dos tercios"), "Spanish fraction signs compose without double negatives");
    bool zero_rejected = false;
    try { language.verbalize(n::Fraction{{"1", ""}, {"0", ""}}, {"", 0}); }
    catch (const std::invalid_argument &) { zero_rejected = true; }
    require_eq(zero_rejected, true, "Spanish analytical reader rejects a zero denominator explicitly");
}
void test_french_fractions() {
    const n::Frontend frontend(n::french());
    const std::pair<const char *, const char *> cases[] = {
        {"½", "un demi"}, {"⅔", "deux tiers"}, {"¾", "trois quarts"},
        {"2/5", "deux cinquièmes"}, {"1/6", "un sixième"},
        {"1½", "un et un demi"}, {"-1½", "moins un et un demi"},
        {"2 3/4", "deux et trois quarts"},
        {"3/100", "trois centièmes"}, {"0/2", "zéro demi"},
        {"les 17/18 juin", "les 17/18 juin"}, {"1/2 février 2026", "1/2 février 2026"},
        {"١٧/١٨ juin", "١٧/١٨ juin"}, {"3/4 du lait", "trois quarts du lait"},
        {"3/1", "trois entiers"}, {"-2/3", "moins deux tiers"},
        {"٢/٧", "deux septièmes"}, {"1/0", "1/0"},
        {"23/07/2026", "vingt-trois juillet deux mille vingt-six"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), std::string(entry.second), std::string("French fraction: ") + entry.first);
    require_eq(n::Frontend(n::english()).normalize("June 17/18, 2026"), std::string("June 17/18, 2026"), "month-first paired calendar days remain whole");
    n::Options decomposed; decomposed.lexicon_form = n::UnicodeForm::NFKD;
    require_eq(n::Frontend(n::french(), decomposed).normalize(n::normalize_unicode("17/18 février", decomposed.lexicon_form)), std::string("17/18 février"), "paired dates use the compiled Unicode month vocabulary");
    n::FrenchOptions counts;
    counts.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Number};
    require_eq(n::Frontend(n::french(counts)).normalize("2/5"), std::string("2/5"), "French fraction grammar can be excluded explicitly");
    const auto language = n::french();
    require_eq(language.verbalize(n::Fraction{{"2", "", true}, {"3", "", true}}, {"", 0}), std::string("deux tiers"), "fraction signs compose without double negatives");
    require_eq(language.verbalize(n::Fraction{{"3", ""}, {"2", "5"}}, {"", 0}), std::string("trois sur deux virgule cinq"), "decimal denominator uses analytical French reading");
    bool zero_rejected = false;
    try { language.verbalize(n::Fraction{{"1", ""}, {"0", ""}}, {"", 0}); }
    catch (const std::invalid_argument &) { zero_rejected = true; }
    require_eq(zero_rejected, true, "typed zero denominator is an explicit error");
}
void test_native_clocks() {
    const n::Frontend es(n::spanish());
    const std::pair<const char *, const char *> spanish[] = {
        {"a las 10:30.", "a las diez y media."}, {"01:15", "una y cuarto"},
        {"21:45", "veintiuna y cuarenta y cinco"}, {"00:05", "cero y cinco"},
        {"23:59:02", "veintitrés y cincuenta y nueve y dos segundos"},
        {"1:01:01", "una y uno y un segundo"}, {"3 pm", "quince"},
        {"12 AM", "cero"}, {"9:30 PM", "veintiuna y media"},
        {"١٠:١٥", "diez y cuarto"}, {"24:30", "24:30"}, {"10:99", "10:99"},
        {"13:00 pm", "13:00 pm"}
    };
    for (const auto & entry : spanish) require_eq(es.normalize(entry.first), std::string(entry.second), std::string("Spanish clock: ") + entry.first);
    n::SpanishOptions cardinal_only;
    cardinal_only.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Number};
    require_eq(n::Frontend(n::spanish(cardinal_only)).normalize("10:30"), std::string("10:30"), "Spanish clock grammar can be excluded explicitly");
    const std::pair<const char *, const char *> italian[] = {
        {"alle 10:30.", "alle dieci e mezza."}, {"01:15", "una e un quarto"},
        {"17:15:26", "diciassette e un quarto e ventisei secondi"},
        {"08:45", "otto e tre quarti"}, {"05:08:01", "cinque e otto e un secondo"},
        {"15:00:00", "quindici"}, {"3 pm", "quindici"}, {"12 AM", "zero"},
        {"24:30", "24:30"}, {"10:99", "10:99"}
    };
    const n::Frontend it(n::italian());
    for (const auto & entry : italian) require_eq(it.normalize(entry.first), std::string(entry.second), std::string("Italian clock: ") + entry.first);
    const std::pair<const char *, const char *> korean[] = {
        {"10시 30분", "열시 삼십분"}, {"3시", "세시"}, {"1:11", "한시 십일분"},
        {"12:30", "열두시 삼십분"}, {"14:05", "십사시 오분"},
        {"00:30:00", "영시 삼십분"}, {"11시55분5초", "열한시 오십오분 오초"},
        {"5시4분", "다섯시 사분"}, {"3:30 pm", "오후 세시 삼십분"},
        {"13:00", "십삼시"}, {"1 PM", "오후 한시"}, {"24:30", "24:30"}
    };
    const n::Frontend ko(n::korean());
    for (const auto & entry : korean) require_eq(ko.normalize(entry.first), std::string(entry.second), std::string("Korean clock: ") + entry.first);
    for (const auto * text : {"3시간", "3시90분", "3시30분99초"}) {
        const auto result = ko.analyze(text);
        for (const auto & span : result.spans) require_eq(span.rule == "time", false, "elapsed units and invalid fields are not clocks");
    }
    n::Options decomposed; decomposed.lexicon_form = n::UnicodeForm::NFKD;
    require_eq(n::Frontend(n::korean(), decomposed).normalize(n::normalize_unicode("3시5분", decomposed.lexicon_form)), std::string("세시 오분"), "clock unit vocabulary binds to decomposed Korean");
    n::ItalianOptions numbers; numbers.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Number};
    require_eq(n::Frontend(n::italian(numbers)).normalize("10:30"), std::string("10:30"), "Italian numeric-only grammar remains selectable");
    n::KoreanOptions counts; counts.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Number};
    require_eq(n::Frontend(n::korean(counts)).normalize("3시"), std::string("삼시"), "Korean numeric-only grammar retains Sino-Korean counts");
}
void test_spanish_dates() {
    const n::Frontend frontend(n::spanish());
    const std::pair<const char *, const char *> cases[] = {
        {"12/03/2021.", "doce de marzo de dos mil veintiuno."},
        {"El 18 de noviembre de 2027.", "El dieciocho de noviembre de dos mil veintisiete."},
        {"5 febrero 2026", "cinco de febrero de dos mil veintiséis"},
        {"9 DE AGOSTO DEL 2028", "nueve de agosto de dos mil veintiocho"},
        {"1 enero", "uno de enero"}, {"2024-02-29", "veintinueve de febrero de dos mil veinticuatro"},
        {"31/02/2026", "31/02/2026"}, {"ID12/03/2021", "ID12/03/2021"},
        {"marzo 12", "marzo doce"}, {"3.14", "3.14"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), std::string(entry.second), std::string("Spanish date: ") + entry.first);
    n::SpanishOptions numbers;
    numbers.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Number};
    require_eq(n::Frontend(n::spanish(numbers)).normalize("12/03/2021"), std::string("12/03/2021"), "Spanish explicit class selection retains numeric-only grammar");
    n::Options decomposed; decomposed.lexicon_form = n::UnicodeForm::NFKD;
    n::NamedDateSyntax custom;
    custom.months = {{"février", 2}};
    custom.order = n::DateOrder::DayMonthYear;
    custom.day_month_words = {"après"};
    custom.year_prefixes = {"année"};
    custom.year_separators = {n::DateYearSeparator::Whitespace};
    auto french = n::french();
    french.add_rules({n::named_date_rule("date.linked", 90, custom)});
    const auto result = n::Frontend(std::move(french), decomposed).analyze(n::normalize_unicode("3 après février année 2026", decomposed.lexicon_form));
    require_eq(result.spans.front().rule, std::string("date.linked"), "date linking dictionaries compile to decomposed Unicode");
    require_eq(result.spans.front().end, result.prepared_text.size(), "linked date consumes the complete year");
}
void test_turkish_numeral_suffixes() {
    const n::Frontend frontend(n::turkish());
    const auto detached = n::turkish().rules();
    require_eq(n::Frontend(literal_language(detached)).normalize("4'e"), std::string("dörde"), "composed native rules retain their own reader after the originating language is destroyed");
    const std::pair<const char *, const char *> cases[] = {
        {"1995'te", "bin dokuz yüz doksan beşte"}, {"1990'da", "bin dokuz yüz doksanda"},
        {"2000'de", "iki binde"}, {"5'ten", "beşten"}, {"10'dan", "ondan"}, {"1'den", "birden"},
        {"2'ye", "ikiye"}, {"4'e", "dörde"}, {"80'ler", "seksenler"}, {"90'lar", "doksanlar"},
        {"1990'lar", "bin dokuz yüz doksanlar"}, {"2020'ler", "iki bin yirmiler"},
        {"1990'larda", "bin dokuz yüz doksanlarda"},
        {"1'inci", "birinci"}, {"2'nci", "ikinci"}, {"3'üncü", "üçüncü"}, {"4'üncü", "dördüncü"},
        {"5'inci", "beşinci"}, {"6'ncı", "altıncı"}, {"7'nci", "yedinci"}, {"8'inci", "sekizinci"},
        {"9'uncu", "dokuzuncu"}, {"10'uncu", "onuncu"}, {"21'inci", "yirmi birinci"}, {"50'nci", "ellinci"},
        {"24'e", "yirmi dörde"}, {"33'ü", "otuz üçü"}, {"42'nin", "kırk ikinin"},
        {"64'ten", "altmış dörtten"}, {"70'le", "yetmişle"}, {"86'yla", "seksen altıyla"},
        {"100'ün", "yüzün"}, {"2.004'üncü", "iki bin dördüncü"}, {"-4'e", "eksi dörde"},
        {"4’ü", "dördü"}, {"٣’e", "üçe"},
        {"4'ye", "4'ye"}, {"4'inci", "4'inci"}, {"2,5'te", "2,5'te"},
        {"A4'e", "A4'e"}, {"4'example", "dört'example"}
    };
    for (const auto & entry : cases) require_eq(frontend.normalize(entry.first), std::string(entry.second), std::string("Turkish numeral suffix: ") + entry.first);
    require_eq(n::turkish().verbalize(n::Number{"104", "", false, n::NumberReading::Ordinal}, {"", 0}),
        std::string("yüz dördüncü"), "typed ordinal uses the same native morphology");
    n::Options decomposed; decomposed.lexicon_form = n::UnicodeForm::NFKD;
    require_eq(n::Frontend(n::turkish(), decomposed).normalize(n::normalize_unicode("3'üncü", decomposed.lexicon_form)), std::string("üçüncü"), "suffix vocabulary binds to the selected Unicode form");
}
void test_corpus_parser_regressions() {
    for (const auto * separator : {" ", "\u00a0", "\u202f"}) {
        require_eq(n::Frontend(n::spanish()).normalize("1" + std::string(separator) + "000"), std::string("mil"), "Spanish space grouping retains magnitude");
        require_eq(n::Frontend(n::dutch()).normalize("1" + std::string(separator) + "000" + separator + "000"), std::string("een miljoen"), "Dutch repeated grouping retains magnitude");
        require_eq(n::Frontend(n::danish()).normalize("1" + std::string(separator) + "000"), std::string("et tusind"), "Danish grouping uses native cardinal grammar");
        require_eq(n::Frontend(n::turkish()).normalize("1" + std::string(separator) + "000"), std::string("bin"), "Turkish space grouping retains magnitude");
    }
    require_eq(n::Frontend(n::spanish()).normalize("12 34"), std::string("12 34"), "ambiguous space grouping remains whole");
    require_eq(n::Frontend(n::spanish()).normalize("1 2 3"), std::string("1 2 3"), "space grouping does not merge arbitrary lists");
    require_eq(n::Frontend(n::spanish()).normalize("1 000 2"), std::string("1 000 2"), "a malformed grouping run is not partially verbalized");
    require_eq(n::Frontend(n::spanish()).normalize("279 541mtl"), std::string("279 541mtl"), "grouped quantities with unknown suffixes remain whole");
    n::FrenchOptions unselected_fractions;
    unselected_fractions.numeric_classes = std::vector<n::NumericClass>{n::NumericClass::Number};
    require_eq(n::Frontend(n::french(unselected_fractions)).normalize("2 1/2"), std::string("2 1/2"), "unselected mixed fractions remain whole");
    require_eq(n::Frontend(n::russian()).normalize("+1 555 123 4567"), std::string("+1 555 123 4567"), "unselected telephone sequences remain whole");
    n::Frontend english(n::english());
    const std::pair<const char *, const char *> money[] = {
        {"Save $20k.", "Save twenty thousand dollars."},
        {"$1.5k", "one point five thousand dollars"},
        {"$5M", "five million dollars"},
        {"£2bn", "two billion pounds"},
        {"20k USD", "twenty thousand dollars"},
        {"$20xyz", "$20xyz"}, {"$25/3/1230", "$25/3/1230"}, {"CAD$5", "CAD$five"}, {"US$5", "five dollars"}, {"$20kg", "$20kg"}, {"$1.5unknown", "$1.5unknown"}, {"$5Millionaire", "$5Millionaire"},
        {"4K video", "4K video"}, {"$12.50", "twelve dollars and fifty cents"},
        {"25 ms.", "twenty five milliseconds."},
        {"1 ms; Ms. Green", "one millisecond; miz Green"},
        {"Dr. Smith", "Dr. Smith"}, {"U.S. u.s. ETC.", "United States United States et cetera"},
        {"1960s-1980s", "1960s-1980s"}, {"1970s-90s", "1970s-90s"},
        {"1980s–2000s", "1980s–2000s"}, {"-5s", "minus five seconds"},
        {"1th 2st 3nd 11st", "1th 2st 3nd 11st"},
        {"1st 2nd 3rd 11th 21st", "first second third eleventh twenty first"},
        {"the 80's", "the 80's"}, {"the 90’s", "the 90’s"},
        {"1980's-90's", "1980's-90's"}, {"1970’s–1980’s", "1970’s–1980’s"},
        {"80s", "eighty seconds"},
        {"2 ≤ 5", "two is less than or equal to five"},
        {"7≥3", "seven is greater than or equal to three"},
        {"4≠9", "four does not equal nine"},
        {"4≠9", "four does not equal nine"},
        {"≤ ≠ ≥", "≤ ≠ ≥"},
        {"114...48", "one hundred fourteen...forty eight"},
        {"1.25", "one point two five"}, {"1...-2", "one...minus two"},
        {"24/7", "twenty four sevenths"}
    };
    for (const auto & entry : money) require_eq(english.normalize(entry.first), std::string(entry.second), std::string("corpus parser regression: ") + entry.first);
    require_eq(english.normalize("Dr. Smith lives on Oak Dr."), std::string("Dr. Smith lives on Oak Dr."), "ambiguous titles and address suffixes remain written");
    n::EnglishOptions titles;
    titles.abbreviations.push_back({"Dr.", "doctor"});
    require_eq(n::Frontend(n::english(titles)).normalize("Dr. Smith"), std::string("doctor Smith"), "explicit title vocabulary enables doctor reading");
    n::Options decomposed_comparison; decomposed_comparison.lexicon_form = n::UnicodeForm::NFKD;
    require_eq(n::Frontend(n::english(), decomposed_comparison).normalize(n::normalize_unicode("4≠9", decomposed_comparison.lexicon_form)), std::string("four does not equal nine"), "comparison vocabulary includes the canonical decomposed operator spelling");
    n::Options inferred; inferred.rules = n::RuleSelection::IncludeHeuristics;
    for (const auto * input : {"1960s-1980s", "the 1960s-1980s", "the 1970s - 90s", "the 1980s – 2000s"}) {
        require_eq(english.normalize(input), std::string(input), "complete calendar ranges remain preserved by default");
        require_eq(n::Frontend(n::english(), inferred).normalize(input), std::string(input), "calendar inference does not consume only one range endpoint");
    }
    require_eq(n::Frontend(n::english(), inferred).normalize("+1 212-555-0123"), std::string("plus one, two one two, five five five, zero one two three"), "international telephone retains plus");
    require_eq(n::Frontend(n::chinese(), inferred).normalize("+1 212-555-0123"), std::string("加一二一二五五五零一二三"), "Chinese international telephone prefix");
    require_eq(n::Frontend(n::japanese(), inferred).normalize("+1 212-555-0123"), std::string("プラス 一 二一二 五五五 零一二三"), "Japanese international telephone prefix");
}
class VocabularyPack final : public n::LanguagePack {
protected:
    std::string_view tag() const override { return "vocabulary-test"; }
    n::NumberGrammar number_grammar() const override {
        n::NumberGrammar grammar;
        grammar.digits = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"};
        grammar.cardinal = [](uint64_t value) { return n::EnglishNumberWords{}.integer(std::to_string(value)); };
        grammar.negative = "minus";
        grammar.decimal = "point";
        return grammar;
    }
    n::AbbreviationVocabulary abbreviations() const override { return {{{"qty.", "quantity"}}}; }
    std::map<std::string, n::UnitAffixes> units() const override { return {{"kg", {"", " kilos"}}}; }
    std::optional<n::TimeVocabulary> times() const override {
        n::TimeVocabulary time;
        time.hour = " hours";
        time.hour_cycle = n::ClockHourCycle::TwentyFourHour;
        return time;
    }
    std::optional<n::FractionVocabulary> fractions() const override {
        n::FractionVocabulary fractions{" over ", "minus "};
        fractions.mixed_patterns = {{{}, "{whole_words} plus {fraction_words}"}};
        return fractions;
    }
    std::map<std::string, n::CurrencyVocabulary> currencies() const override {
        n::CurrencyVocabulary currency;
        currency.aliases = {"¤"};
        currency.minor_digits = 3;
        currency.patterns = {{{{"amount_format", "decimal"}}, "{amount_words}"},
            {{}, "{major_words}|{minor_words}"}};
        currency.read = [](const n::Number & value, n::CurrencyPart part, const n::NumberWords & words) {
            return words.number(value) + (part == n::CurrencyPart::Minor ? " mills" : " credits");
        };
        return {{"TEST", std::move(currency)}};
    }
    std::optional<n::DateVocabulary> dates() const override {
        n::DateVocabulary vocabulary;
        vocabulary.months = {"January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"};
        return vocabulary;
    }
};
void test_language_pack_vocabulary() {
    auto language = n::LanguagePack::build(std::make_unique<VocabularyPack>());
    n::Frontend frontend(language);
    require_eq(frontend.normalize("qty. 2kg"), std::string("quantity two kilos"), "pack assembles abbreviation and unit vocabulary");
    require_eq(frontend.normalize("3 PM"), std::string("fifteen hours"), "default clock assembly converts AM/PM once without retaining the marker");
    require_eq(frontend.normalize("1½"), std::string("one plus one over two"), "mixed-fraction vocabulary installs the shared grammar without a custom reader");
    require_eq(frontend.normalize("¤2.005"), std::string("two credits|five mills"), "currency vocabulary controls three-digit minor units");
    require_eq(frontend.normalize("¤2.12"), std::string("two credits|one hundred twenty mills"), "minor units retain exact decimal padding");
    require_eq(frontend.normalize("¤2.0051"), std::string("two point zero zero five one credits"), "excess precision remains a decimal rather than being truncated");
    require_eq(frontend.normalize("3 February 2026"), std::string("three February two thousand twenty six"), "pack assembles named dates");
    require_eq(frontend.normalize("qty. 2kg"), std::string("quantity two kilos"), "pack reused after date request");
    n::Frontend copy(std::move(language));
    require_eq(copy.normalize("qty. 2kg"), std::string("quantity two kilos"), "copied language retains pack ownership");
}
void test_reuse_and_custom_language() {
    n::Frontend frontend(literal_language({n::internal::literal_rule("custom", 0, "dog", "cat")}));
    require_eq(frontend.normalize("dog"), std::string("cat"), "custom language rule");
    require_eq(frontend.normalize("dogma"), std::string("dogma"), "same-size prefix boundary");
    require_eq(frontend.normalize("dog dog dog"), std::string("cat cat cat"), "longer request");
    require_eq(frontend.normalize("dog"), std::string("cat"), "repeat after other requests");
}
}  // namespace

int main(int, char **) {
    engine::debug::configure_logging({true, std::nullopt});
    const auto start = std::chrono::steady_clock::now();
    try {
        test_flat_rule_batches(); test_syntax_aggregate_compatibility(); test_quantity_vocabulary(); test_spanish_money(); test_spanish_fractions(); test_french_fractions(); test_native_clocks(); test_spanish_dates(); test_turkish_numeral_suffixes(); test_corpus_parser_regressions(); test_language_pack_vocabulary(); test_original_normalization_pairs(); test_telephone_grouping(); test_minimal_preparation(); test_lexical_context_wrapper(); test_composite_unicode_compilation(); test_tts_audit_gaps(); test_pictograph_cleanup(); test_roman_contexts(); test_selection(); test_unicode_and_protection(); test_contract_errors(); test_reuse_and_custom_language(); test_languages(); test_iterative_calendar_time(); test_pipeline_phases(); test_lexicons(); test_number_words(); test_common_language_interface(); test_native_prose_lexicons(); test_vietnamese(); test_hindi(); test_arabic(); test_contraction_interpretation(); test_named_dates(); test_unicode_decimal_digits(); test_digit_grouping(); test_unicode_numeric_separators(); test_numeral_use(); test_czech(); test_hungarian(); test_french(); test_german(); test_italian(); test_dutch(); test_turkish(); test_paired_number_reading(); test_calendar_period_inference(); test_spanish(); test_korean(); test_russian(); test_russian_context(); test_shared_number_grammar(); test_english_class_selection(); test_cjk_class_selection(); test_inflect_normalization_cases(); test_hour_times_and_spelling(); test_rendering_rules(); test_shared_address_preservation(); test_electronic_readings(); test_structural_rules(); test_numeric_composition(); test_script_spacing(); test_prepared_protection(); test_prose_controls();
        engine::debug::timing_log_scalar("session.wall_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        std::cout << "text_normalization_frontend_test passed\n";
        return 0;
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}
