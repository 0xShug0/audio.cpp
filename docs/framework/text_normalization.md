# Text normalization frontend extension

## Adding a language pack

Derive from `LanguagePack` in `framework/text/TN/language_pack.h`. Implement
`tag()` and `number_grammar()`, then supply the vocabulary categories the language
supports. Public factories return `LanguagePack::build(std::make_unique<Pack>())`.
The returned language owns the pack; its readers and tables are constructed once.

| Hook | What the language supplies | What the base handles |
| --- | --- | --- |
| `number_grammar()` | Digit words, native cardinal/ordinal functions, sign and decimal words | Exact digit parsing, overflow policy, decimal precision and inflection dispatch |
| `dates()` | Month names, date order, day/year reading and output patterns | Named-date rules, Unicode dictionary binding and date formatting |
| `abbreviations()` | Written forms and spoken expansions | Boundaries, case matching and Unicode dictionary binding |
| `units()` | Symbol-to-spoken-prefix/suffix tables | Quantity rule assembly and amount formatting |
| `currencies()` | Aliases, minor-unit precision, native agreement and output patterns | Currency recognition aliases, exact major/minor splitting and pattern assembly |
| `times()` | Numeral forms, hour cycle, period words and component patterns | AM/PM conversion, numeral selection and clock assembly |
| `fractions()` | Denominator morphology, numerator agreement and mixed-number patterns | Sign handling, zero-denominator validation and fraction/mixed-number assembly |
| `numeric_syntax()` | Separators, written aliases and native syntax | Shared recognizers |
| `numeric_classes()` | Optional explicit category selection | Otherwise infers numbers and categories supplied through vocabulary |
| `add_rules()` | Additional native grammar that shared recognizers cannot express | Integration with the same phase and priority system |

A category is optional. Omit its hook when unsupported. An explicitly empty
`numeric_classes()` disables numeric recognition. Providing a verbalizer alone
does not enable a new recognizer. Native grammar overrides such as `read_number()`
are available when vocabulary is insufficient; common semantic dispatch remains
in the base. Use `read_scalar()` for native numeral composition without surrounding
text inference, and `format_output()` for final spacing without affecting nested
numbers.

For example, this pack supplies a small explicit integer grammar and an
abbreviation table:

```cpp
class CountPack final : public LanguagePack {
protected:
    std::string_view tag() const override { return "count"; }
    NumberGrammar number_grammar() const override {
        NumberGrammar grammar;
        grammar.digits = {"zero", "one", "two", "three", "four",
                          "five", "six", "seven", "eight", "nine"};
        grammar.cardinal = [](uint64_t value) -> std::string {
            if (value == 0) return "none";
            if (value == 1) return "single";
            throw std::out_of_range("count grammar supports only zero and one");
        };
        grammar.negative = "minus";
        grammar.decimal = "point";
        return grammar;
    }
    AbbreviationVocabulary abbreviations() const override {
        return {{{"qty.", "quantity"}}};
    }
    std::optional<std::vector<NumericClass>> numeric_classes() const override {
        return std::vector<NumericClass>{NumericClass::Integer};
    }
};

Frontend frontend(LanguagePack::build(std::make_unique<CountPack>()));
// "qty. 1" -> "quantity single"
```

When a pack overrides `read_date()`, clear `DateVocabulary::patterns` to
retain shared date recognition without compiling an unused generic renderer.

Keep morphology algorithms private to the pack. Add input/output cases to the
existing frontend test, retaining its original test pairs. Models select the
language and options; they do not need to assemble these shared rules again.

### Reusing semantic composition

Supply language data before overriding a complete semantic reader:

- `TimeVocabulary` supplies `NumeralVocabulary` for hours, minutes and seconds.
  Each numeral can select inflection and exact word forms. `hour_cycle` chooses
  written hours or explicit AM/PM conversion to 24-hour values. `periods` supplies
  native period words when a pattern requests them. Root and component patterns
  use the same constructor-compiled `RenderingRules` as other frontend output.
- `FractionVocabulary::denominator_noun` supplies native denominator morphology.
  Returning no noun selects the declared analytical reading. The base validates
  zero denominators and composes signs once. `mixed_patterns` joins whole and
  fractional readings without requiring a `read_mixed_fraction()` override.
- `currencies()` returns a map of `CurrencyVocabulary`. Each entry owns its aliases
  and `minor_digits`. Its `read(number, part, words)` callback supplies native
  number/noun agreement for `CurrencyPart::Amount`, `Major` or `Minor`. Shared
  code passes exact components to the callback; native code must not split cents
  or round the amount. Patterns choose component ordering and separators.
  Entries without patterns retain simple `prefix + amount + suffix` formatting.

For example, an Italian-style clock needs vocabulary and patterns, not another
clock renderer:

```cpp
std::optional<TimeVocabulary> times() const override {
    TimeVocabulary vocabulary;
    vocabulary.hour_cycle = ClockHourCycle::TwentyFourHour;
    vocabulary.hours.forms = {{"1", "una"}};
    vocabulary.minutes.forms = {{"15", "un quarto"}, {"30", "mezza"}, {"45", "tre quarti"}};
    vocabulary.patterns = {{{}, "{hour_words}{minute_part}{second_part}"}};
    vocabulary.minute_patterns = {{{{"minute", "0"}}, ""}, {{}, " e {minute_words}"}};
    vocabulary.second_patterns = {{{{"second", "|0"}}, ""},
        {{{"second", "1"}}, " e un secondo"}, {{}, " e {second_words} secondi"}};
    return vocabulary;
}
```

Clock fields include `hour_words`, `minute_words`, `second_words`,
`meridiem_words`, `minute_part` and `second_part`, alongside the existing raw
fields. An absent second has an empty raw `second` field; a written zero has `0`.
Numeral form keys are canonical integer strings. Existing default clock patterns
retain their behavior unless a vocabulary explicitly selects another hour cycle.

Currency fields include `amount_words`, `major_words`, `minor_words`, raw `major`
and `minor`, and fractional `precision`. `amount_format` is `major_minor` when
precision fits the declared minor unit, otherwise `decimal`. Patterns must handle
excess precision explicitly; requesting a minor component with excess precision
throws instead of truncating. A three-digit minor unit uses the same reader as a
two-digit one. All patterns and native callbacks remain owned by the language.

## Numeric token contracts

Locale grouping aliases use the shared group-size validator. Space grouping
accepts valid grouped amounts; ambiguous or malformed runs such as `12 34`
remain written rather than being joined or partially verbalized.
English money scale aliases (`k`, `M`, `bn`) are confined to money recognition;
unsupported attached suffixes remain whole. They do not change `4K` identifiers.
`NumericSyntax::ordinal_suffix` can validate native suffix agreement against the
canonical integer string. Invalid suffixes remain written rather than being
silently corrected.

Abbreviation vocabularies can supply `exact_entries` alongside their ordinary
case-matching table. English uses `case_sensitive_abbreviations` to separate
case-sensitive titles from general abbreviations. This distinguishes `Ms.` from
`ms`. English preserves ambiguous `Dr.` by default. To select a title reading,
add `{"Dr.", "doctor"}` to `EnglishOptions::abbreviations`. Address-specific
readings can use the same explicit vocabulary; no contextual guessing is applied.

`Telephone::international` retains a written leading plus. `telephones()` supplies
both group separators and the spoken international prefix for a language pack.
Telephone interpretation still requires heuristic selection.

## Purpose and boundary

`engine::text::normalization` separates input preparation, recognition of typed
values, language verbalization and output formatting. It is opt-in. Existing
helpers, their expected outputs and model callers remain unchanged.

The extension is still in development. The compatibility targets cover the
English/Japanese, Chinese and Unicode/Supertonic suites listed below. Complete
model-local rule coverage, other helper suites and remaining language grammars
are still required before it can replace those frontends.

The original Soprano suite remains unchanged. The extension does not reproduce
its known incorrect clock, currency and quantity readings. Independent controls
exercise the corresponding semantic readings; full coverage of its valid
normalization behaviors is still required.

The MOSS compatibility adapter reuses its original test harness and both JSON
files unchanged: 38 reference vectors and nine regression vectors, including
idempotence checks. Its configuration uses shared stages rather than calling
the old MOSS helper. Passing these vectors does not establish equivalence for
all untested resource syntaxes or all scripts.

Normalization produces written speech forms. Tokenization, phonemization,
language/speaker wrappers and model prompts remain separate.

### Choosing shared behavior

Existing implementations are compatibility evidence, not a linguistic authority.
Choose shared behavior from syntax and meaning. Keep legitimate reading styles
configurable, but do not add rules merely to reproduce local defects. Preserve
the original tests unchanged and test corrected semantics separately; passing
a defect-reproducing adapter is not evidence of correct normalization.

| Observed legacy behavior | Shared decision | Reason |
| --- | --- | --- |
| Soprano reads `4K video` as `four thousand video` | Leave suffix-scale inference off by default; explicit mappings plus heuristic selection can reproduce it | `K` can denote resolution rather than a count multiplier |
| Soprano reads `13:00` as `thirteen minutes` | Keep hour/minute semantics; do not reproduce the defect | The clock notation does not mean thirteen minutes |
| Soprano renders `3:25:10` with quotes around the minute words | Render the clock components without representation quotes | Python representation punctuation is not a spoken-time rule |
| Local cleaners remove unmapped non-Latin text during ASCII folding | Preserve unmapped characters by default; removal is explicit | A multilingual frontend must not silently delete another language |
| Plapre spells Danish sixty `treds` | Use `tres` in the Danish language grammar | The legacy spelling is not the standard Danish numeral |
| Plapre emits `en millioner` and concatenates thousand groups based on spaces in an intermediate string | Select singular/plural scales and group boundaries from numeric values | These are grammar defects, not defaults to preserve in a new frontend |
| A bare dotted sequence is always read as a version | Require a version label by default; bare-version inference is heuristic | Dotted numbers can also represent identifiers or telephone numbers |
| Kokoro's Chinese number stage renders `3.14` as `三.十四` | Use the existing framework numeral semantics, producing `三点一四` | Decimal fraction digits are not an integer fourteen |
| Cleanup-only Chinese helper replaces decimal and URL periods with `。` | Preserve URL syntax and recognize decimal quantities; do not reproduce the blanket substitution | Global punctuation replacement corrupts non-prose syntax |
| Existing Chinese helper treats long digit sequences as telephone-style readings | Render typed cardinals directly; require explicit digit/telephone interpretation | A whole-text recognizer must not reinterpret an already classified number |
| Local tables replace accented words with ASCII or transliterated pronunciations | Use independently checked native spellings; keep voice pronunciation changes outside the language grammar | Written normalization must not silently impose a particular voice frontend |

These decisions do not modify existing model callers. Legitimate style
configuration uses the same rule engine and semantic types as the defaults.

## Public API

- [`frontend.h`](../../include/engine/framework/text/TN/frontend.h):
  `Frontend`, `Language`, `Profile`, typed `Value`, `Options` and `Result`.
- [`rules.h`](../../include/engine/framework/text/TN/rules.h): numeric
  grammar, compiled lexicons/regexes, literal/codepoint/repetition rules and
  protected delimiters.
- [`languages.h`](../../include/engine/framework/text/TN/languages.h):
  native language packs and language-specific reading options.
- [`number_words.h`](../../include/engine/framework/text/TN/number_words.h):
  shared `NumberGrammar`/`NumberWords` sign, decimal, digit and range handling,
  plus English compound, conjunction and fraction styles.
- [`rendering.h`](../../include/engine/framework/text/TN/rendering.h):
  compiled conditional templates over semantic fields; heuristic alternatives
  follow the same opt-in policy as recognition rules.

Rendering fields are evaluated only when a matching condition or selected
template requests them. A raw-digit template can therefore preserve a numeral
outside the word renderer's range without invoking that renderer. Selecting
`{default}` still invokes it and propagates any range or grammar error; no
fallback suppresses the error.

`RenderingRules::render(field, context)` supplies common `source`, `prefix`
and `suffix` fields for every participating language renderer. `source` is the
matched prepared-text span; the surrounding fields refer to that same prepared
input. English and CJK time templates share this context handling. The older
field-only overload remains available and unchanged.

A source-conditioned filename rule can select `{integer_year}` for four-digit
components of a declared `.pdf` filename, while its `{default}` row leaves an
ordinary quantity such as “1990 memories” cardinal. This avoids a universal
four-digit-year inference. If a typed identifier renders component numbers,
its matched source is the enclosing identifier, not a fabricated numeric span.
All fields remain lazy; unused word conversions and their range limits are not
invoked.

Calendar fields `integer_year` and `integer_year_pairs` validate the complete
canonical integer payload using the shared exact digit parser. They do not
accept numeric prefixes such as `2005junk` or signs embedded in the integer
string. Sign belongs in `Number::negative`. Invalid payloads and unsupported
calendar ranges raise explicit errors; an output template does not relax the
semantic field's input contract.

English money templates expose `negative` (`true`/`false`) and `scale`
(the canonical qualifier, or empty), alongside the currency and amount fields.
A cents-only alternative should require `negative=false` and an empty `scale`;
otherwise a template using only `{minor_words} {minor_unit}` would discard part
of the amount. For example, `$0.27` can read “twenty-seven cents”, while
`$-0.27` and `$0.27 million` must retain their sign and qualifier. These are
semantic conditions on the parsed amount, not guesses from surrounding prose.
- [`text_rules.h`](../../include/engine/framework/text/TN/text_rules.h):
  Unicode-to-ASCII transliteration, sentence-line formatting, opt-in capital-word
  splitting, balanced inline-link reading and configurable punctuation-run reduction.
- [`layout.h`](../../include/engine/framework/text/TN/layout.h):
  ordered token-boundary spacing with explicit script/token classes and protected-token classification.

`normalize` returns the final text. `analyze` additionally returns the prepared
input and the recognition trace. Span offsets refer to UTF-8 bytes in
`Result::prepared_text`, after preparation and Unicode normalization. Trace text
precedes final formatting/case/whitespace processing; it is not a final-output
offset map. `Result::text()` returns the final output.

### Native rule naming

Every native pack uses the same `Language`, `Rule`, `Frontend` and semantic-value
interfaces. Shared numeric classes keep shared rule names; ordinary abbreviation
lexicons use `abbreviations`, including titles. Semantic exceptions use qualified
names such as `ordinal.irregular` and `date.month_name`. Rule names appear in the
analysis trace; they identify grammar behavior rather than a source model.

## Integration example

Construct once in model/session-owned state:

```cpp
#include "engine/framework/text/TN/languages.h"

namespace tn = engine::text::normalization;

tn::Language make_language() {
    auto language = tn::english();
    language.rules.push_back(tn::delimited_rule("speaker", "[", "]"));
    language.rules.push_back(tn::delimited_rule("phonemes", "{", "}"));
    return language;
}

class TextFrontend {
public:
    std::string normalize(std::string_view input) const {
        return normalizer_.normalize(input);
    }
private:
    tn::Frontend normalizer_{make_language()};
};
```

`[S2] Wait 1h 30m {HH AH0}.` becomes
`[S2] Wait one hour thirty minutes {HH AH0}.` Models select their annotation
syntax explicitly.

For Unicode normalization without language-dependent expansion:

```cpp
tn::Options options;
options.unicode = tn::UnicodeForm::NFC;
tn::Frontend normalizer(tn::Language{"und", {}, {}}, options);
```

A `Profile` combines a `Language` and `Options`; it is configuration, not another
normalization engine. Unicode normalization does not imply symbol removal,
transliteration, emoji deletion or added punctuation. In particular, music
accidentals, slashes, brackets and identifiers remain intact. Callers select
lexical readings or cleanup through the same rule API as language packs rather
than inheriting a model's tokenizer restrictions as general normalization.

### Composing speech rules without copying a model normalizer

A checkpoint-specific punctuation representation can be declared with
`lexicon_rule` using `WordBoundary::None` and `Whitespace::Preserve`. Echo's
colon/semicolon/dash/ellipsis/right-quote mappings reproduce its original
punctuation-vector body this way, including the intentional left/right quote
asymmetry. Those mappings are selected representation data, not general
linguistic defaults. Speaker-prefix insertion and suppression remain caller
framing; punctuation normalization does not infer or add a speaker.


English defaults read complete numeric comparisons (`=`, `!=`, `<`, `>`, `<=`,
`>=`). Other operator readings are caller data supplied to `numeric_operator_rule`.
For example, a rule mapping `+`, `-`, `*`, `/` and `<=` to English readings
normalizes `1 + 2 * 3 - 4 / 5` to “one plus two times three minus four over
five”. Complete numeric operands are validated through the shared expression grammar. Thus
`2<=3` is read as a comparison while `x<=y` and `x*y` remain literal; unary
`-5` remains the ordinary signed-number grammar. This is deliberately not a
full mathematical-expression parser.

Known acronym readings belong in an exact-case `lexicon_rule`, before an
optional capital-word splitter. For example, declared `APIs` → “a p i's” and
`CPUs` → “c p u's” avoid interpreting the final capital as the beginning of a
CamelCase word. Put that lexicon and `capital_words_rule` in a Prepare pass,
with the lexicon at higher priority, then optional `uppercase_spelling_rule`
in the next Prepare pass. This reads `HTMLParser` as “h t m l Parser” without
inventing a universal acronym-plural grammar. Capital splitting and uppercase
spelling remain contextual heuristics and require `IncludeHeuristics`; explicit
lexical entries remain deterministic. No acronym dictionary is installed by
default, since uppercase words can also be ordinary words or names.

## Ownership and lifecycle

A frontend owns its language, compiled rules and captured resources. Built-in
rules and lexicons are immutable after construction; matches and output buffers
are request-local. There is no mutable global language registry or retained
request text.

Captured external callbacks/resources must permit concurrent const calls if a
frontend is shared across threads. Patterns and lexicon tries compile at
construction rather than per request.

## Data and mathematical contracts

The pipeline is:

1. Protect declared source spans, preserving their bytes.
2. Apply explicit preparation passes to other text, then Unicode normalization.
3. Protect declared prepared-text tokens with `ProtectPrepared`. Unlike raw
   `Protect` annotations, these tokens have already received preparation and
   Unicode cleanup; their prepared bytes then remain unchanged.
4. Recognize semantic values and verbalize each winning match once.
5. Apply explicit output-formatting passes and case/whitespace policy.
6. Apply optional token-boundary spacing, then optional terminal punctuation.

At a cursor, highest priority wins; equal priority chooses the longest match;
registration order breaks exact ties. Lexicon rules use a compiled trie with
Unicode-aware boundaries and simple Unicode lowercase comparison when selected.

Numeric values retain digit strings and fractional precision. Typed values
include numbers, affixed numbers, money, measurements, durations, fractions,
dates, times, telephone groups and versions. Times distinguish full clock
notation from an hour-only meridiem form, so `8 PM` does not acquire an invented
zero-minute reading. Language renderers supply grammar
and spoken words.

The English large-number policy is explicit: `Digits` retains every digit,
while `Error` rejects out-of-range cardinal values. Large fractions reuse the
same signed number renderer for each digit-spelled component; neither the
numerator nor denominator loses its sign. This policy does not truncate an
integer or catch a language-rendering error and substitute another reading.

Signed integer fractions use the shared exact amount scanner for both
operands, including Unicode decimal digits and minus signs. For example,
`-1/2` and `1/-2` read as `minus one half`, `负二分之一`, or
`マイナス二分の一` in English, Chinese and Japanese. Two negatives give a
positive named-fraction reading. English's explicitly selected `Over` style
can retain the individual operand signs. CJK places a negative sign before
the complete denominator-first fraction phrase; typed zero denominators fail
explicitly. No floating-point conversion or model-specific replacement is used.

Clock and hour-only recognition share an iterative field scanner. Hour, minute
and second widths and bounds are checked before constructing `Time`; the fields
accept Unicode decimal digits. Optional meridiem whitespace is scanned without
recursive regex matching, and identifier suffixes do not become time tokens.
English, French and Russian month-name dates use `named_date_rule` with the
existing compiled lexicon matcher and one iterative day/suffix/year scanner.
Each pack shares its month data between recognition and rendering. Invalid ordinal suffixes, explicit year zero and overlong year
fields are not classified as month-name dates.

Hour-only, colon-time and month-name inputs with 60,000 spaces each previously
crashed in recursive regex matching. The same three inputs now produce the
expected readings. A comparison against the previous parser retains all 41
short control outputs, including field bounds, meridiems, leap dates and all
12 month names. These checks establish this grammar's behavior; they are not
model inference or throughput measurements.

Semantic recognition never runs again on generated words. Preparation/formatting
rules may have explicitly numbered passes; each pass runs once. They return
literal expansions, not semantic values, and cannot cross protected spans. This
allows ordered cleanup without an implicit fixed-point loop.

### Selecting representation without new flags

A declared identifier-code grammar can return `Identifier` parts from
`identifier_parts`. A selected code-specific pause or prefix reading should
modify only those classified parts; changing the language's global dash/hash
vocabulary would also change other identifiers and spoken addresses. Checked
controls preserve leading zeros in code components and retain `dash` in an
unrelated `x-y` identifier. This is caller-selected code interpretation and
remains a contextual heuristic, absent from native defaults.


An integer-only English `number_patterns` alternative can select
`negative {integer_words}` when `negative=true`, `fraction` is empty and
`reading=cardinal`, followed by `{default}` for other values. A tested control
keeps `-0.5` intact under the ordinary decimal reader rather than dropping its
fraction to satisfy an integer style.

To verbalize URLs while preserving email addresses, construct English with
`ElectronicReading::Verbalize`, then add the email rules from
`electronic_rules(ElectronicReading::Preserve)`. Their `electronic.email.raw`
and `electronic.email.prepared` names distinguish the two protection stages
from the ordinary semantic rule. This reuses the address grammar and protection
pipeline; it does not duplicate an email regex or require another mode flag.

Additional telephone grouping can likewise be constructed with
`numeric_rules(custom_syntax, {NumericClass::Telephone})`. Select its named
`telephone` rule, give it a unique caller name and the desired priority, and
append it to `Language::rules`. The default telephone rule can remain present.
Independent controls cover both the added three-four-four grouping and the
existing `555-0123` format, with heuristic selection still required.

### Shared structural rules

`word_segmentation_rule` reuses the compiled lexicon trie to split a whole
letter token only when the dictionary covers it completely. Dynamic programming
selects the fewest dictionary terms, with a shorter-leading-term tie break.
A known whole word is left unchanged, and an incomplete parse does not replace
only a prefix. Lexical pronunciation of a known whole word remains the separate
job of `lexicon_rule`.

This rule is always `ContextHeuristic`. Even a complete dictionary parse may be
wrong when the dictionary omits a valid whole word (`therapist` versus
`the` + `rapist`). It therefore stays disabled without heuristic opt-in. It can
run in a caller-selected Format pass, after semantic address rendering, without
changing protected annotations. Dictionary spellings should use the Unicode
form selected for the profile. UTF-8 matching/case handling and trie validation
are shared with ordinary lexical rules; request-specific search state is not
retained.

All native language packs use `syntax_rules`, which composes numeric recognition
with the shared electronic-address grammar. `numeric_rules` remains the lower-level
number-only builder; address policy is not a field of `NumericSyntax`.
The default preserves recognized ASCII dot-atom emails and HTTP(S) URLs as opaque
spans, so numeric paths, query parameters, fragments and email local parts do not
become spoken numbers. Ordinary quantities outside those spans are still read.
The same parser protects raw addresses before cleanup and newly recognized
addresses after Unicode preparation. A preserved URI path also retains its case
when prose lowercasing is selected. Bare-domain inference is not used for this
preservation. Custom packs can compose the same protection using
`electronic_rules(ElectronicReading::Preserve)`.

A direct before/after probe uses
`https://example.com/2026/01/02?q=12.05&n=3kg#9 007@example.com 12`.
Previously, scalar rules rewrote the query, fragment and numeric email local
part; French even combined the fragment's `9` with `007` as a grouped quantity.
The shared grammar now preserves both addresses, while the trailing `12` is read
in the selected language. The regression test covers all 17 native packs;
independent before/after probe logs additionally cover English, French, Chinese
and Japanese. No source model has been migrated by this change.

`electronic_rules()` classifies explicit ASCII dot-atom emails and HTTP(S) URLs
as `Email{local, domain}` and `Url{scheme, host, tail}`. It does not access the
network, infer bare domains or decode percent escapes. English opts in through
`ElectronicReading::Verbalize`; `address_words` and `address_symbols` supply its
spoken vocabulary. Numeric runs are read as digits, independently of cardinal
or year interpretation elsewhere in the input.

For example, `help@shop.example.co.uk` becomes
`help at shop dot example dot co dot u k`. A language can consume the same typed
components with its own renderer. Protected annotations stay opaque. Unsupported
URI authorities are not reclassified as email local parts. Bare-domain reading
is a separate `ContextHeuristic` rule, enabled only by
`RuleSelection::IncludeHeuristics`. It shares URL parsing and typed components
with the explicit rule; no second address parser or model-specific flag is used.
It can interpret prose such as `Dr.Smith` as a domain, so it remains opt-in.
The current grammar
excludes quoted email local parts, internationalized domains, IP literals and
URL user information; it is not a complete RFC URI/email implementation.

The address grammar uses iterative scans for DNS labels, dot-atom local parts,
ports, URI tails and percent escapes. Its parser stack does not grow with input
length, and it does not add a size cap to mask a parsing failure. A 60,028-character
URI previously exhausted the recursive standard-library regex executor; the same
input and a 60,012-character dot-atom address now finish with exact preserved
text. This is text grammar, not SMTP/DNS transport-length validation.

An output comparison against the previous parser on the saved 650-case corpus
found no changes across 3,900 output and match-count fields (four rendering
profiles and two recognition counts). This proves those parser outputs remain
unchanged; it does not turn the corpus's previously documented provider gaps
into passing coverage.

No sentence-punctuation heuristic is applied inside a URL path/query/fragment:
legal punctuation in that tail is read literally using the selected vocabulary.
Markdown label extraction and spoken address reading remain separate operations.

`NumericClass::MixedFraction` selects proper mixed quantities such as `1½`
and `1 1/2`. English and French include this deterministic syntax in their full default
grammar; explicit class selections can omit it. A preparation rule preserves the whole/fraction boundary before
compatibility Unicode normalization, followed by typed `MixedFraction`
recognition. The fixed symbol table covers halves, thirds, quarters, fifths, sixths, sevenths,
eighths, ninths and tenths;
the same table supplies both matching and conversion data. Add `Fraction` as well
to verbalize standalone symbols. With only `MixedFraction` selected, a standalone
`½` is not rewritten by that preparation rule. The raw symbol scanner accepts Unicode decimal digits in the whole part and
checks token boundaries before scanning, avoiding repeated scans of long numeric
tokens. A scalar-only NFC profile leaves `1½`, `3²` and `4Ⅻ` intact rather than
verbalizing just their first digit. Existing helper and model defaults are
unchanged.

English combines the whole and fractional readings (`one and a half`,
`two and three quarters`); quarter terminology is selected through
`FractionReading::CommonDenominator`. Other language packs supply
`FractionVocabulary::mixed_patterns` to use the shared mixed-number reader. Mixed-fraction recognition accepts Unicode
decimal digits and requires a nonzero proper fractional part. It compares exact
canonical digit strings after ignoring magnitude-irrelevant leading zeros;
recognition is not limited by uint64. The renderer's explicit large-number policy
still chooses digit readings or a range error. Identifier boundaries and protected
spans are respected. The mixed-number scanner is iterative, so a long integer
without a fractional part does not exhaust parser stack before reaching its
selected number-reading policy. Both digit-reading and strict-error policies
are tested with a 60,000-digit integer. NFKC still changes unrelated identifier bytes
according to its declared Unicode policy; that is separate from interpreting a
quantity as a mixed fraction.

English unit recognition and realization share `EnglishOptions::units` data.
Each `UnitReading` declares a symbol and its singular/plural spoken forms:

```cpp
n::EnglishOptions options;
options.units.push_back({"GHz", "gigahertz", "gigahertz"});
options.units.push_back({"ft", "foot", "feet"});
n::Frontend frontend(n::english(options));
```

This produces `3.2 GHz` → `three point two gigahertz` and `2ft` → `two feet`
without another recognizer or renderer branch. The default table also expresses
temperature and speed readings; there is no separate hardcoded symbol list to
keep synchronized. Conflicting or incomplete entries fail at construction.
English selects the singular form for an amount equal to one; other languages
retain responsibility for their grammatical agreement rules.

Numeric intervals use a shared `NumberRange` value with typed first/last numbers.
They are recognized only when `NumericClass::Range` is selected explicitly and
contextual heuristics are enabled. This capability is absent from the default
numeric-class list, so enabling existing phone/version heuristics does not start
interpreting hyphenated identifiers as intervals. The grammar supports signed
and decimal endpoints and hyphen/en-dash separators, preserving incomplete
ranges, dates and alphanumeric identifiers. English renders the endpoints with
its normal number reader (`10-15` → `ten to fifteen`). Other packs must supply
their own range realization before selecting the class. Shared-unit ranges are
described below; inferred year-style endpoints remain outside this grammar.

Structural transformations use the same `Rule` contract as language grammar.
Install them in an explicit preparation or formatting pass rather than silently
changing every language's behavior. ASCII transliteration preserves characters
without a mapping by default; removal or rejection must be selected explicitly.
It is not a general pronunciation system for non-Latin scripts.

Inline links use explicit `LinkReading` selection: label, target, or label plus
target. Labels and destinations may contain balanced brackets/parentheses.
Unclosed forms, image syntax and optional-title syntax are outside this rule's
grammar and are left unreplaced. This rule does not claim to implement a complete
Markdown parser. Install it before other lexical rewriting when its contents
must be processed by subsequent stages.

Sentence-line processing explicitly selects `EveryLine` or `BetweenLines`
termination and its inter-line separator. Label-sequence interpretation is a
contextual heuristic; a caller supplies delimiter pairs, their output endings
and the permitted preceding sentence endings. Consecutive labels are recognized
as one sequence without repeatedly rescanning generated output.

Uppercase letter spelling uses caller-supplied Unicode alphabet readings and is
also a contextual heuristic. It matches complete uppercase tokens; mixed-case
words and tokens outside the declared alphabet remain unreplaced. Pronunciation
spellings and product-name overrides are explicit lexicon data, not built-in
assumptions about particular models. The Inflect compatibility controls reuse
its original four normalization input/expected pairs and pronunciation data;
they do not call its old normalizer or claim its unrelated G2P/session checks.

Capital-word splitting is a contextual heuristic and is disabled under the
normal `ExplicitOnly` selection. Punctuation precedence and preserved runs
(such as ellipses) are explicit configuration, implemented without temporary
sentinel strings.

### Language-sensitive casing

`LetterCase` applies Unicode simple character casing, not a complete locale-aware
case algorithm. Language-specific exceptions can use the existing rule phases.
For example, with NFC input and Turkish lowercasing:

```cpp
auto language = n::turkish();
auto rule = n::codepoint_rule("turkish-lowercase", 0,
    [](uint32_t cp) -> std::optional<std::string> {
        if (cp == U'I') return "ı";
        if (cp == U'İ') return "i";
        return std::nullopt;
    });
rule.phase = n::RulePhase::Format;
language.rules.push_back(std::move(rule));
n::Options options;
options.letter_case = n::LetterCase::Lower;
n::Frontend frontend(std::move(language), options);
```

This explicit recipe produces `ISPARTA İZMİR` → `ısparta izmir`. Format rules
run after semantic verbalization, so the corresponding uppercase recipe also
handles newly generated words (`1` → `BİR`). Protected annotations retain their
original bytes. NFC makes the decomposed dotted-I input equivalent before these
rules run. This recipe is not a full case-mapping implementation for arbitrary
Unicode forms or languages; see the
[Unicode case-mapping specification](https://www.unicode.org/versions/Unicode17.0.0/UnicodeStandard-17.0.pdf).
XTTS's ASCII-only lowercasing is not used as a shared linguistic default.

### Token-boundary spacing

`Options::spacing` optionally owns a reusable `Spacing` definition. Its rules
match pairs of token classes and choose a whitespace separator; an empty
separator joins the tokens. Rules are ordered, and an unmatched boundary keeps
its existing gap. `Word` tokens contain letters; a numeric token has no letters.
Callers explicitly supply any permitted word connectors, such as dots in
`v2.3.1`. Han, Kana and Hangul blocks are classified separately. Connector punctuation
(such as underscores), dashes and sentence punctuation have separate classes,
so a punctuation-spacing policy need not alter identifiers.

For example, a selected Chinese prose policy can join Han/Han and Han/Number
boundaries while separating Han/Word boundaries. The same spacing engine can
apply a different policy for Japanese or leave another script unchanged. No
language-specific spacing policy is enabled by default.

Protected pieces remain indivisible, including their interior whitespace.
Their default class is `Protected`; callers can map a protection rule's name to
another class when appropriate. Thus a URL can behave as a word at its external
boundaries while a speaker annotation stays opaque. Heuristic spacing rules
obey the same `RuleSelection` setting as recognition and rendering rules.

### Shared numeric signs and identifier boundaries

The scalar, mixed-fraction and unclassified-numeric scanners use one immutable
sign vocabulary through the existing lexical matcher: ASCII `+`, ASCII `-`, and
Unicode minus `−`. Canonical sign meaning is separate from source spelling.
Unknown scientific notation retains its source text under default formatting:
`−٢e−٣` remains `−٢e−٣`, rather than becoming `minus two e minus three`.
This corrects a scanner inconsistency; it is not a language-specific exception
or a new reading mode.

Identifier scanning also recognizes the selected pack's decimal and non-whitespace
grouping separators. For example, Arabic `−٢٬٠٠٠٫٥e−٣` remains intact. Whitespace
grouping does not join neighboring prose into an identifier: `item 12 item`
still reads the number in each pack's language. Unclassified Unicode-minus
compounds are not partially reinterpreted as separate unary quantities.
This does not evaluate scientific expressions or provide spoken scientific
notation; explicit formatting/case rules remain separate from numeric recognition.

A single seventeen-language control table now drives factory identity, ordinary
cardinal reading, prose boundaries, musical/mathematical symbol retention,
ASCII/Unicode identifier retention and preserved-address composition. The previous
identity table covered nine packs and the basic guard table fourteen; those
coverage holes are closed. The table does not establish complete language grammar
coverage, nor include the still-missing Portuguese and Polish packs.

### Shared named-date grammar

`named_date_rule(name, priority, NamedDateSyntax)` is used by the English,
French and Russian packs. `NamedDateSyntax` declares a month spelling-to-index
table, day/month order, accepted year separators, optional year-label words and
a day-ordinal suffix function. The suffix function is compiled into the existing
lexicon engine once for days 1–31. No per-request rule compilation or duplicated
language-specific date scanner is used. The result is the same typed `Date` as
numeric recognition; `DateNotation::MonthName` describes lexical notation
without assuming an input field order.

English declares month-first input and a comma before an optional year. French
and Russian declare day-first input with whitespace or a comma before a year.
French supplies `er` only for the first day. Russian declares its year words;
`5 декабря 2026 года` and `05.12.2026 г.` each produce only one `года` in the
rendered result. Numeric and named recognizers share calendar validation,
optional year-label completion and boundary checks. Matching `г` leaves the
source period outside the date token instead of deleting sentence punctuation.
Explicit year zero is rejected before constructing a yearless `Date`.

The scanners accept Unicode decimal digits and horizontal Unicode spacing,
including nonbreaking spaces, while rejecting paragraph-crossing matches.
`1er février 2026` becomes `premier février deux mille vingt-six`;
`March ٣rd, ٢٠٢٦` becomes `March third twenty twenty six`.
Invalid named dates are not classified as `Date`; other independently selected
number/ordinal rules may still read their separate numeric tokens.

The Debug frontend suite passes after replacing the private English scanner, and all
41 saved English calendar/time control outputs remain identical. Nine direct
model comparisons cover the three packs. XTTS leaves the tested French named
dates written; the new frontend reads them. Soprano drops the Arabic-Indic day
and year in the tested English input, and GigaEdge drops the year in the tested
Russian input; the shared scanner retains their numeric values and reads the
complete dates. The three ordinary Russian named/numeric year-label cases match
GigaEdge after removing its stress annotations and comparing case-insensitively.

### Numeric operator readings

`expression_rule` recognizes complete flat expressions and returns typed number
and word parts. It accepts the caller's `NumericSyntax` and operator-reading
table. `ExpressionOperands::Numbers` is the default;
`ExpressionOperands::SingleLetterVariables` also accepts individual ASCII-letter
variables. Number rendering remains owned by the selected language. For example,
French comma decimals and Hindi Unicode digits use the same parser.

The English pack enables numeric comparisons by default. Variable expressions
remain explicitly selected because angle brackets also occur in markup.
`numeric_operator_rule` reuses complete-expression validation while retaining
operator-level overrides, so existing higher-priority caller wording still wins.
It does not rewrite numeric-looking fragments inside identifiers such as
`x2<3y`. English also preserves the complete heart emoticon `<3`; a valid
comparison such as `2 <3` is still read as a comparison.

`numeric_operator_rule` uses the same Unicode decimal-digit scanner as number
recognition. Its operator-to-word table is caller-supplied language data:
English `٢*٣` can be read as `two times three`; the same rule with a Hindi
`+` reading handles both `२+३` and `2+3`. It does not impose an English
alphabet or require a model-local Unicode conversion pass. Non-numeric
`x*y` and unary signs are not binary-operator matches. This rule reads a
configured operator between adjacent numeric operands; it does not evaluate
an expression or infer units, variables or operator precedence.

### Contraction interpretation

`EnglishOptions::contractions = ContractionReading::Expand` installs the
`contraction.is` rule; `RuleSelection::IncludeHeuristics` must also be selected
for it to run. The interpretation is heuristic because apostrophe-s can mean
“is,” “has,” or possession. Under `ExplicitOnly`, `She's gone.` stays literal.
This option does not claim general English contraction disambiguation.

When selected, whole-word `It's here.` becomes `It is here.`, preserving the
stem's case. Unicode word boundaries prevent suffix rewrites inside names:
`Blythe's book.` stays literal. The previous new-frontend implementation and
the unchanged old helper instead produced `Blythe is book.`. This defect is
not reproduced as a compatibility mode. Addresses and protected spans retain
their own protection semantics. The original helper tests remain unchanged and separate from the frontend tests.

### Arabic grammar

`make_language("ar")` and `arabic(ArabicOptions{})` use shared Unicode digit
recognition, exact numeric values and `NumberWords`; no model-local parser or
normalizer is invoked. Arabic decimal `٫` and grouping `٬` are explicit syntax.
ASCII, Arabic-Indic and other Unicode decimal digits use the same scanner.
Mathematical minus `−` and ASCII `-` share the signed-number renderer.
The shared mixed-fraction scanner also retains that sign for both compact
`−1½` and spaced `−١ ١/٢` quantities under NFC and NFKC.

Cardinals below 10^18 support masculine/feminine noun agreement and explicit
nominative, accusative or genitive case through the existing `Inflection`.
Scale nouns keep their own masculine agreement. Standalone duals retain their
ending (`2000 → ألفان`); a hundred modifying a scale uses construct state
(`200000 → مائتا ألف`). Generic attributive use is rejected because it does
not supply the counted noun's morphology. Dates, money, ordinals, automatic
noun inference and inflected decimals are not implemented in this pack.

The implementation uses numeral grammar rather than compatibility with known
converter defects: masculine 11 is `أحد عشر`, not `إحدى عشر`; standalone
200 is `مائتان`, not `مئتا`. The gender and case distinctions follow
[Al Jazeera Learning's numeral grammar](https://learning.aljazeera.net/ar/node/19761).
A pinned independent execution of
[nArabicWords](https://github.com/MohsenAlyafei/nArabicWords/tree/de19efcf7c6f35fabcc1bdcceacd5c63d0edb222)
matched **5,360 cardinal form comparisons** exactly: 1,340 values across
masculine/feminine and nominative/oblique profiles. Values cover all 0–999,
plus scale coefficients, duals and mixed remainders through quadrillions.
This comparison does not establish counted-noun morphology or every noun context.
The new tests separately cover feminine and oblique forms, grouped Unicode
numbers, decimals, address protection and explicit unsupported-use errors.

### Hindi grammar

`make_language("hi")` and `hindi(HindiOptions{})` use the existing shared
language and semantic interfaces. Native lexical forms for 0–99 and composition
through hundred, thousand, lakh, crore, arab and kharab follow
[CLDR 48 Hindi spellout](https://github.com/unicode-org/cldr/blob/release-48/common/rbnf/hi.xml).
The table is language data, not a copied model normalizer or English-number
postprocessing. Cardinal reading is defined below 10^18; larger typed digit
readings remain available and unsupported cardinals fail explicitly.

The pack declares `{3, 2}` digit grouping and period decimals, following the
`#,##,##0.###` format in
[CLDR Hindi](https://github.com/unicode-org/cldr/blob/release-48/common/main/hi.xml).
`1,23,456` and `१,२३,४५६` both become
`एक लाख तेईस हज़ार चार सौ छप्पन`. Decimal `-12.050` becomes
`ऋण बारह दशमलव शून्य पाँच शून्य`, preserving fractional precision.
Malformed grouping and alphanumeric identifiers are not partly expanded.
Dates, units/money, ordinal inflection and contextual abbreviation expansion
remain outside this pack's verified scope.

Independent execution against ICU 78 Hindi spellout matched all **152** cardinal
cases, including all 0–99 lexical forms and every implemented scale boundary.
The unchanged XTTS Hindi normalizer completed all cases but left the numerals
unexpanded (zero exact matches to spoken forms). This verifies an improvement
over that model-local route without claiming complete Hindi normalization.

### Contextual English calendar periods

`number.calendar_period` is explicitly `ContextHeuristic`, not part of the
`ExplicitOnly` grammar. With `RuleSelection::IncludeHeuristics`, an unpadded four-digit
year ending in zero, followed immediately by lowercase `s` and preceded by the
separate article `the`, receives a plural calendar-name reading:
`The 1990s music and the 2020s` becomes
`The nineteen nineties music and the twenty twenties`.
The period spelling follows ordinary English decade usage described by the
[University of Edinburgh style guide](https://information-services.ed.ac.uk/editorial-style-guide/dates-numbers/dates-days)
and [Cambridge's nineties entry](https://dictionary.cambridge.org/dictionary/english/nineties).

The rule reuses exact numeric recognition and the English calendar-number
renderer, including Unicode decimal digits. It does not copy Soprano's
`nineteen ninety s` output. Period names such as `the nineteen hundreds` do not
invent a ten-year versus century extent: that ambiguity remains in the original
written form. Bare/shortened decades, apostrophized spellings, ages and contextual
scope beyond this article pattern remain unimplemented.

The article is evidence, not certainty: a prose phrase can still describe a
number of seconds. The default therefore preserves ambiguous four-digit
period spellings such as `1990s` instead of asserting a seconds reading. Bare
`Wait 1990s` stays unchanged even with heuristics enabled. Separated `the 1990 s`
and non-period `the 1991s` retain the seconds grammar. Disabling numeric classes also
disables period inference. Callers needing unambiguous units should retain
explicit-only selection or write the unit separately. This is not an automatic
context classifier for every number in prose.

Direct model-function comparisons cover Soprano's
`The 1990s music and the 2020s` (local `nineteen ninety s` / `twenty twenty s`,
new inferred `nineteen nineties` / `twenty twenties`), Tiny Voca's
`The 1990s and the 21st century.` (the same period/ordinal readings), and
`Wait 1990s.` (preserved in both new profiles). Original functions and their
expectations remain unchanged; the new frontend does not reproduce Soprano's
separated suffix merely to claim compatibility.

### Vietnamese grammar

`make_language("vi")` and `vietnamese(VietnameseOptions{})` use the same
`Language`, `NumericSyntax` and `NumberGrammar` interfaces as the other packs.
The numeral grammar follows
[CLDR 48 Vietnamese spellout](https://github.com/unicode-org/cldr/blob/release-48/common/rbnf/vi.xml),
including numeral-component changes (`15` → `mười lăm`, `21` → `hai mươi mốt`,
`24` → `hai mươi tư`) and zero bridges after larger scales. These are
value-dependent grammar, not heuristics that infer a reading from surrounding
words. The pack uses CLDR's `nghìn` and `lẻ` forms; it does not infer a regional
pronunciation from prose.

The shared scanner uses comma decimals and dot grouping from
[CLDR Vietnamese number symbols](https://github.com/unicode-org/cldr/blob/release-48/common/main/vi.xml).
For example, `Giá trị -12,050.` becomes
`Giá trị âm mười hai phẩy không năm không.` Fraction digits are retained without
floating-point conversion. The parser also accepts Unicode decimal digits:
`Số ١٢٣.` becomes `Số một trăm hai mươi ba.`

Cardinals below 10^18 have native readings. At or above that grammatical limit,
cardinal reading fails explicitly; callers can supply a typed digit reading.
The shared `large` policy separately controls values beyond uint64. Ordinal
readings are available through typed `NumberReading::Ordinal`, including
`thứ nhất`, `thứ nhì` and `thứ tư`. The text recognizer does not guess an ordinal
from an unmarked numeral. Dates, money/units, dialect selection and VieNeu's
external provider behavior remain outside the verified Vietnamese scope.

Independent execution against the installed ICU 78 Vietnamese spellout engine
matched all **152 cardinal cases**, covering 0–129, hundred/thousand boundaries,
zero bridges, million/billion composition and a value immediately below 10^18.
The comparison calls ICU's own `unum_formatInt64`; the new C++ implementation
does not depend on ICU at build time or runtime. This is component-level grammar
evidence, not a VieNeu model comparison.

### Language coverage in development

The common factory currently registers `en`, `zh`, `ja`, `da`, `fr`, `de`, `es`,
`ko`, `ru`, `it`, `tr`, `nl`, `hu`, `cs`, `vi`, `hi` and `ar`. These
packs do not yet have equal semantic coverage. French currently covers cardinal
numbers, comma decimals, digit readings, singular Arabic-digit ordinals, numeric
calendar dates and standard French title forms.
Standard French title forms follow
the [Académie abbreviation entry](https://www.dictionnaire-academie.fr/article/A9A0138).
Unsupported compound numeric forms remain written; the pack does not claim
currency or unit verbalization yet. Large integers have an explicit
`Digits` or `Error` policy through `FrenchOptions`.

French uses metropolitan forms and traditional hyphenation. Its spelling and
agreement controls follow the [Académie française's number guidance](https://www.academie-francaise.fr/questions-de-langue?tag=g0a6a-21)
and [quatre-vingts dictionary entry](https://www.dictionnaire-academie.fr/article/A8Q0092).

French numeric dates reuse the shared date recognizer and Gregorian calendar
validation. `FrenchOptions::date_order` defaults to `DayMonthYear`; selecting
`MonthDayYear` changes the explicit interpretation of `01/02/2026`. ISO
`2026-02-01` is also recognized. The first day is `premier`, following the
[Canadian Translation Bureau's date guidance](https://nos-langues.canada.ca/fr/cles-de-la-redaction/date-regles-decriture);
other days and years use the same French cardinal grammar as ordinary numbers.
Direct calls to the unchanged XTTS French normalizer leave `Le 01/02/2026.`
written (and lowercase it); the new frontend produces
`Le premier février deux mille vingt-six.` The comparison also checks ISO dates,
leap day, an invalid calendar date and date-like identifiers.
For example, `01/02/2026` becomes `premier février deux mille vingt-six` and
`31.12.2026` becomes `trente et un décembre deux mille vingt-six`.
Invalid calendar dates and date prefixes inside identifiers are left written.
The recognizer uses the existing quantity-boundary policy, retaining supported
CJK adjacency without treating a Latin identifier suffix as date punctuation.

`FrenchOptions::numeric_classes` uses the same selection contract as English,
Chinese and Japanese. Omitting `Date` preserves numeric dates. An empty set
preserves numbers and regular/irregular ordinals while retaining title expansion.
Yearless typed dates omit the year rather than inventing one. French named dates
use the shared recognizer: `Le 1er février 2026.` becomes
`Le premier février deux mille vingt-six.` The numeric `date_order` option does
not change native day-first month-name syntax; custom named grammars declare
that order separately through `NamedDateSyntax`. Checked abbreviated month names use the same date grammar, including `févr.`
and `juil.`/`juill.`. Contextual date inference remains outside this explicit grammar.

French ordinal morphology supplies the existing `NumberGrammar::ordinal`
callback: only the final numeral component becomes ordinal, including `cinq` →
`cinquième`, `neuf` → `neuvième`, `quatre-vingts` → `quatre-vingtième` and
`deux cents` → `deux centième`. The shared recognizer reads the standard `e`
suffix; irregular `1er`, `1re`, `2d` and `2de` spellings are explicit lexical
forms rather than inferred noun agreement. Traditional compound examples and
abbreviations follow the [Canadian Translation Bureau](https://nos-langues.canada.ca/fr/cles-de-la-redaction/nombres-ordinaux)
and [Académie française](https://www.academie-francaise.fr/abreviations-des-adjectifs-numeraux).
The spelling `deux centième` also follows the [Académie dictionary](https://www.dictionnaire-academie.fr/article/A9C1308).
Plural ordinal suffixes, Roman numerals and contextual gender agreement are not
implemented. The existing `num2words` 0.5.14 reference agrees on tested compound
structure but retains erroneous cardinal plural suffixes in some ordinals;
those outputs are not adopted as golden expectations.

Direct comparisons against the unchanged XTTS French normalizer:

| Input | XTTS | New frontend |
| --- | --- | --- |
| `La 1re place et le 21e rang.` | `la 1re place et le 21e rang.` | `La première place et le vingt et unième rang.` |
| `Le 124e et le 200e candidat.` | `le 124e et le 200e candidat.` | `Le cent vingt-quatrième et le deux centième candidat.` |

These demonstrate ordinal normalization, not waveform quality or a model
migration. The new grammar preserves case unless explicitly configured otherwise.
The tests distinguish `quatre-vingts`, `quatre-vingt-un`, `quatre-vingt mille`,
`quatre-vingts millions`, `deux cents` and `deux cent mille`. These are native
language grammar choices over the shared recognizer, not whole-text English
normalization followed by substitutions.

German currently covers cardinal numbers, dot-separated thousands, comma
decimals and digit readings. It uses joined sub-million compounds and separate
scale nouns, following [Duden's number spelling guidance](https://www.duden.de/sprachwissen/sprachratgeber/Schreibung-von-Zahlen)
and [the Goethe-Institut number list](https://www.goethe.de/pro/relaunch/prf/ca/A1_SD1_Wortliste_02.pdf).
Tests cover unit-before-tens order, irregular teens, `eins` versus compound
`ein`, `eine Million`, scale plurals and preservation of unsupported dotted
compound forms. Dates, ordinals and currency/unit agreement are still outside
this pack's implemented classes. `GermanOptions::large` uses the same explicit
large-number policy interface as French.

Spanish currently covers cardinal numbers, comma decimals, dot grouping and
standard title readings. Native morphology handles accented compounds,
`cien` versus `ciento`, irregular hundreds, `veintiún mil` and long-scale nouns.
Spelling references are the [RAE numeral table](https://www.rae.es/diccionario-estudiante/docs/numerales.pdf)
and [RAE-ASALE cardinal grammar](https://temporalweb.asale.org/dpd/cardinales).
Numeric and named dates use day/month/year order and native month data. The
shared named-date grammar accepts optional `de`/`del` linking words. The first
calendar day uses the Spanish cardinal `uno`, an accepted variant described by
[FundéuRAE](https://www.fundeu.es/recomendacion/como-se-escriben-las-fechas/).
EUR, USD and GBP use native currency nouns, counted-noun agreement and exact
minor-unit readings. Two-digit fractions use `con`; longer fractions retain a
decimal reading. Exact million-scale amounts use `de` before the currency noun.
Typed attributive inflection supports masculine and feminine forms, following
[RAE-ASALE cardinal grammar](https://temporalweb.asale.org/dpd/cardinales).
`SpanishOptions::numeric_classes` can select a smaller grammar. Ordinals and
other currencies remain outside this pack's implemented classes.

Danish, French, German, Spanish, Italian, Turkish, Dutch, Hungarian, Czech, Korean and Russian supply morphology and digit words to the same
`NumberGrammar`/`NumberWords` contract. Sign handling, decimal precision and range
validation are shared. Trailing fractional zero removal is an explicit
`FractionalZeros::TrimTrailing` policy rather than an incidental language-helper
implementation detail. Numeric recognizers are selected through `NumericClass`
values; language packs do not remove recognizers by their internal rule names.

The Danish grammar separates hundred/thousand groups and selects scale forms
numerically: `en million`, `to millioner`, `en milliard`, `to milliarder`.
It does not inherit Plapre's plural form after one or its string-content test
for thousand joining. The default unit-one form is neuter `et`; noun-dependent
choice of `en`/`et` is not inferred. The gender boundary follows
[Danish Language Council guidance](https://sproget.dk/sprogviden/spoergsmaal-og-svar/dansk-sprognaevn/sv00017853/).

Alternative input conventions compose through the existing recognizers. Plapre,
for example, accepts a dot as well as a comma for decimals. A caller can append
a higher-priority rule that calls `recognize_number` with dot-decimal syntax,
accepts only values with a fractional part, and returns the same typed `Number`.
The Danish renderer then supplies the same sign, fractional-zero and word rules.
No second numeral implementation or model-specific framework option is needed.
This policy deliberately reads `1.234` as a decimal; the native Danish default
instead treats that notation as grouped digits. The caller must choose the input
convention rather than infer it from a model name.

Plapre's cleanup was compared directly using its packaged tokenizer resources.
The shared frontend matches NFC composition plus Unicode whitespace collapse
(`Ångström` becomes `Ångström`) without a separate Danish cleanup implementation.
`Whitespace::PreserveLines` retains blank lines and maps CRLF to one newline.
Target-only terminal punctuation and tokenizer framing stay outside this language
pack.

| Input | Actual Plapre output | New frontend output |
|---|---|---|
| `Dette -- er stadig tekst.` | `Dette` | `Dette -- er stadig tekst.` |
| `1.000 version2.0 A12B` | `et versionto AtolvB` | `et tusind version2.0 A12B` |
| `Første\r\nAnden`, line preservation selected | Two newlines between the words | One newline between the words |

The first two legacy transformations destroy written content or numeric meaning;
they are excluded defects, not compatibility modes. Plapre's accepted dot-decimal
notation is a separate input convention, already expressible through the shared
recognizer as described above; it is not silently added to native Danish syntax.

`NumberWords` also implements the common `Verbalizer` callable directly. A
number-only pack returns `Language{tag, rules, NumberWords(grammar, policy)}`;
it does not write its own variant-dispatch lambda. This shared renderer handles
`Number`, `AffixedNumber` and `Expansion`, and explicitly rejects other semantic
classes with the grammar's language identity. A language with date, currency or
other semantic renderers supplies a broader verbalizer while reusing the same
number renderer for its numeric fields.

English duration rendering selects `Components` (space-separated, the default)
or `Conjoined` (`two hours, three minutes and forty five seconds`). Both consume
the same typed `Duration` components; they do not reinterpret clock notation.
Calendar-year reading and paired-number reading are distinct: `4070` is
`four thousand seventy` as a calendar year and `forty seventy` as a paired
number. Leading-zero digit interpretation is likewise explicit rule
configuration rather than a universal change to cardinal recognition.

Korean currently implements Sino-Korean bare counts, four-digit grouping and
decimal digit readings. It follows [National Institute of Korean Language guidance
on number grouping](https://www.korean.go.kr/front/onlineQna/onlineQnaView.do?mn_id=216&qna_seq=306080)
and [decimal-point spacing](https://korean.go.kr/front/mcfaq/mcfaqView.do?mcfaq_seq=8292&mn_id=62).
Tests include `111101111` → `일억 천백십만 천백십일`, `1.5` → `일 점 오`
and `0.04` → `영 점 영사`. The shared number grammar declares the separator
between digit words, so joined Korean fractional digits do not require a second
number-reading implementation.

Clocks have a separate native reader: hours through twelve use native forms,
higher hours use Sino-Korean forms, and minutes/seconds retain Sino-Korean
readings. Explicit clock-unit and colon syntax use the same typed `Time` value.
Other native counters, age selection, telephone zero readings, dates and
currency/unit agreement remain outside this pack's implemented grammar.
Sino-Korean expansion of a bare number is not validation of counter-dependent
Korean prose.

Russian recognizes whole cardinals, written comma decimals and numeric dates. `RussianOptions::inflection`
selects grammatical case and gender for the pack; a typed `Number::inflection`
can override individual dimensions for an explicitly recognized value.
`NumberWords` shares default resolution and inflection dispatch and rejects
unsupported requests rather than ignoring them. Unspecified Russian case and
gender remain nominative and masculine.
The current accusative forms describe inanimate quantities. Surrounding-text
case inference, animacy and automatic ordinal-suffix interpretation are not implemented.

Russian decimals use feminine fractional agreement: `1,1` becomes
`одна целая одна десятая`, `3,14` becomes `три целых четырнадцать сотых`,
and `0,002` becomes `ноль целых две тысячных`. Written trailing zeros retain
their precision: `1,10` is read in hundredths, rather than silently reduced to
tenths. Negative fractional values retain the sign even when the whole part is
zero. The agreement follows
[Masaryk University's Russian morphology reference](https://is.muni.cz/do/rect/el/estud/pedf/ps23/morfologie_rustiny2/web/ru/ch03_s02.html)
and [Tambov State Technical University's decimal readings](https://www.tstu.ru/book/elib3/mm/2022/Stepanenko/tema-5/text.html).

`NumberGrammar::decimal_cardinal` is an optional magnitude renderer receiving
the whole value, exact fractional digits and the existing `Inflection` context.
The shared engine owns sign handling, validates every digit and applies the
selected trailing-zero policy before calling it. Explicit digit reading bypasses
fraction morphology. Packs without the callback retain decimal-separator and
digit readings. Fractional ordinals are rejected in both number-rendering paths.

The Russian decimal morphology currently supports nominative agreement and
one through eighteen decimal places. Other requested cases/genders and precision
outside the denominator vocabulary fail explicitly. Longer precision remains
available through typed `NumberReading::Digits`; no runtime truncation or silent
change of reading style is used. The installed num2words 0.5.14 Russian
converter's `to_cardinal` method matched **976 exact-string decimal cases**,
covering feminine endings, teens, leading/trailing fractional zeros and all
eighteen denominator widths. The converter was called directly with exact
strings; its high-level Decimal path rejects scientific notation emitted by
Python for small values, so it was not used as a precision oracle.

Russian singular ordinals use the existing `NumberReading::Ordinal` and
`NumberGrammar` morphology callbacks for all six cases and three genders.
Compound ordinals inflect only their final component. Scale-adjective coefficients
use lexical combining forms (`двух-`, `сто-`, `девяносто-`), not cardinal strings
with spaces removed. The grammar follows
[Gramota's ordinal declension guidance](https://gramota.ru/biblioteka/spravochniki/russkij-yazyk-kratkij-teoreticheskij-kurs-dlya-shkolnikov/grammaticheskie-priznaki-poryadkovykh-chislitelnykh)
and [compound numeral spelling](https://gramota.ru/biblioteka/spravochniki/pravila-russkoy-orfografii-i-punktuatsii/imena-chislitelnye-2201).
The internal ordinal-prefix role omits an explicit one before scale nouns;
ordinary cardinal counting keeps its existing forms. No public policy flag or
model name controls that grammatical distinction.

All **911** independent num2words 0.5.14 ordinal comparisons matched with
`animate=False`, aligning its accusative setting with this grammar. The corpus
covers every small/tens/hundreds lexical stem, gender/case endings, compound
ordinals, scale combining forms and all supported scale nouns. A separate native
control deliberately corrects a reference defect: `1100001` becomes
`миллион сто тысяч первый`, not `миллион сотый тысяч первый`. This follows the
rule that only the final ordinal component changes form.

Numeric dates use the shared Gregorian recognizer with declared day-month-year
order, while unambiguous four-digit year-first forms remain supported.
`05.12.2026` reads `пятого декабря две тысячи двадцать шестого года`.
Month and year case are part of the date reading; no surrounding-text case guess
is made. Typed yearless dates do not invent a year, and typed dates cannot bypass
calendar validation. Fourteen actual GigaEdge comparisons completed: thirteen
match after stress-marker removal and case-insensitive comparison. For the
remaining year-first input `2024/10/01`, GigaEdge reads division/fraction text;
the new declared date grammar reads `первого октября две тысячи двадцать
четвёртого года`. Checked abbreviated month names, such as `дек.`, use the same date grammar.
Context-dependent ordinal suffixes remain unfinished.

Russian money reading uses the existing typed `Money` recognizer and shared
`NumberWords` inflection for `RUB`/`руб`/`₽`, `USD`/`$`, and `EUR`/`€`.
`12,50 руб.` becomes `двенадцать рублей, пятьдесят копеек.`; `21,21₽`
uses `двадцать один рубль, двадцать одна копейка`. Currency-unit gender governs
the coefficient, and teens override the one/few endings. Minor units are
constructed from the exact decimal string; no float conversion or rounding is
used. Explicit fractional zeros are read as zero minor units. Greater-than-cent
precision uses the existing exact fractional grammar and genitive singular unit:
`0,001 руб.` becomes `ноль целых одна тысячная рубля.`. The currency spelling
`руб` leaves a following period untouched by numeric recognition.

An independent num2words 0.5.14 `Num2Word_RU.to_currency` comparison matched all
**468 cases** across the three currencies, one/few/many/teen endings, and minor-unit
zeros. All reference values used exact two-place `Decimal` inputs. Four actual
GigaEdge frontend calls additionally checked rubles, kopecks and a fractional
ruble; its stress annotations stay separate from these native written forms.
Only nominative money amounts and unscaled cardinal values are implemented;
other requested cases, explicit incompatible coefficient genders, unsupported
currencies and scaled amounts fail explicitly rather than borrowing another
currency's grammar. Language-profile gender does not override the currency noun.

Russian measurement and currency rendering share one counted-noun grammar:
coefficient gender, one/few/many endings, teen exceptions, and the genitive
singular unit after a decimal. The shared recognizer supplies typed quantities;
the Russian renderer does not scan numbers again. Built-in measurement symbols
cover `км/ч`, `м/с`, `км`, `м`, `см`, `мм`, `кг`, `л`, `мл`, `мин`, `сек`, `ч`,
`°C` and `°F`. Examples: `100 км/ч` → `сто километров в час`, `21 мин` →
`двадцать одна минута`, and `1,5 кг` → `одна целая пять десятых килограмма`.

Bare `с` can be a preposition; `г` can denote a year or a city. They are not
automatically recognized as units. Consequently `5 с половиной` is not rewritten
as seconds, and `2026 г.` does not become grams. No sentence-position or
neighboring-word heuristic is added to the explicit grammar. Calendar-year
interpretation of `г.` remains unfinished.

Forty-five actual GigaEdge comparisons cover each of thirteen units' one/few/teen
forms plus compound feminine agreement, fractional values and ambiguity controls.
Forty-two outputs match after removing its stress annotations and comparing
case-insensitively. The remaining three are explicit differences: `1,5 кг` uses
an exact decimal rather than its `полтора` contraction; `0,01 л` differs by a
comma after `целых`; and the native pack leaves `г.` uninterpreted where GigaEdge
reads a calendar year. Re-running all 468 currency reference cases checks that
sharing the counted-noun renderer preserves the previous currency readings.

The cardinal component comparison covers six cases and three genders. All 492
cases match the existing GigaEdge component after removing its stress markers
and selecting a compatibility formatting rule that omits the initial one before
a scale. Native defaults retain that word: `одна тысяча` rather than `тысяча`.
Default output matches 426 cases; the other 66 differ only in this presentation.
The compatibility rule is caller configuration, not a change to native grammar.
This component comparison does not establish full GigaEdge frontend coverage.

Italian uses the same numeric recognizer and number grammar for cardinals,
dot grouping and comma decimals. Its spelling rules cover vowel elision before
one/eight, accented final `tré`, compound hundreds/thousands and million/milliard
nouns. Examples include `28` → `ventotto`, `180` → `centottanta` and `23000` →
`ventitremila`. The spelling basis is the
[Treccani numeral grammar](https://www.treccani.it/enciclopedia/numerali-prontuario_%28Enciclopedia-dell%27Italiano%29/)
and its [compound-one guidance](https://www.treccani.it/enciclopedia/numerali-composti-con-prontuario-uno_%28Enciclopedia-dell%27Italiano%29/).
Clocks reuse shared time recognition with native hour/quarter/half readings,
singular seconds and explicit conversion of AM/PM to the 24-hour reading.
`ItalianOptions::numeric_classes` can retain a numeric-only grammar. The
[optional agreement of mezzo](https://www.treccani.it/magazine/lingua_italiana/domande_e_risposte/grammatica/grammatica_599.html)
is a language convention, not a change to numeric values. Noun-dependent
gender/apocope, dates, ordinals and currency readings remain unfinished.

Turkish uses the same cardinal/decimal recognition and rendering contract.
It omits the multiplier one before hundred/thousand, retains it before million
and larger scales, and separates compound number words. Spelling follows the
[Turkish Language Association number-writing rules](https://tdk.gov.tr/icerik/yazim-kurallari/sayilarin-yazilisi/).
Dot grouping and comma decimals are declared numeric syntax. Fractional digits
are read individually to retain precision; this is not a claim to infer idioms
such as half-quantity readings. Digit-by-digit reading uses the same explicit
`NumberReading::Digits` semantic value as other packs. Apostrophe-attached
numeral suffixes use vowel harmony, consonant assimilation and native ordinal
morphology, following the [TDK apostrophe rules](https://tdk.gov.tr/icerik/yazim-kurallari/kesme-isareti/)
and [vowel-harmony guidance](https://tdk.gov.tr/icerik/yazim-kurallari/buyuk-unlu-uyumu/).
The pack handles dative, accusative, genitive, locative, ablative, instrumental,
ordinal, plural and plural-locative forms. Malformed allomorphs remain literal;
no input-specific correction is inferred. Dates and other suffix chains remain
outside this grammar.

Dutch supplies native cardinal morphology to the same number renderer. It
handles inverted units/tens, the diaeresis in `tweeëntwintig` and `drieënveertig`,
compounds through thousand and separate million/milliard scale words. The
spelling basis is [Taaladvies's numeral guidance](https://taaladvies.net/aaneenschrijven-van-telwoorden-algemeen/).
It chooses the accepted `honderdeen` and `duizend een` variants. Dot grouping
and comma decimals are explicit numeric syntax; fractional digits are read
individually rather than inferring idiomatic fractions. Dates, ordinals,
year-specific readings and noun-dependent choices remain unfinished.

Hungarian uses the same scanner and number renderer, with language-specific
cardinal composition. `kettő` is the terminal form of two; coefficients before
scales use `két`, including `huszonkétezer`. It joins numerals through 2000 and
uses hyphens between nonzero three-digit groups above that boundary. Grouping
is determined by the entire numeral, so `1001001` becomes
`egymillió-ezer-egy`, not `egymillió-ezeregy`. These rules follow
[AkH. 12, section 291](https://htp-devel.nytud.hu/helyesiras_webdev/static/content/akh12_content.html).
Input grouping is a space and the decimal separator is a comma. Decimal
fractions use explicit digit readings after `vessző`, retaining leading and
trailing zeros; this does not infer denominator-based fraction readings.
Ordinal, date, currency/unit, contextual noun and year-specific readings remain
unfinished. In particular, the pack does not infer a year just because an
integer has four digits.

In direct runs, XTTS leaves `A szám 22.` as `a szám 22.`; the new Hungarian
grammar produces `A szám huszonkettő.`. For `A szám 22001.`, the new output is
`A szám huszonkétezer-egy.` while XTTS keeps the digits. These are standalone
cardinal examples. They do not establish noun-dependent agreement: for example,
before a counted noun the `két` form may be needed instead of `kettő`. Contextual
inference remains required before claiming complete Hungarian text
normalization. Explicit grammatical context can select the appropriate form
without inferring it from a noun dictionary, as below.

Czech uses the same integer scanner and number renderer, with separated-word
cardinals (`dvě stě`, `tři sta`, `pět set`) and gendered scale nouns
(`dva miliony`, `dvě miliardy`). Its noun-independent counting forms are
`jedna`/`dva`; explicit noun gender selects `jeden`/`jedna`/`jedno` and
`dva`/`dvě`. This follows the Czech Language Institute's
[numeral grammar](https://stream.avcr.cz/ujc/mluvnice-cestiny-2.pdf#page=112)
and [writing guidance](https://m.prirucka.ujc.cas.cz/?ascii=0&dotaz=1&id=jedna).
Only nominative whole cardinals are currently recognized. Decimal text remains
literal rather than approximating Czech whole/fraction agreement. A terminal
period can mark an ordinal or sentence punctuation; `1.` remains literal
because the initial grammar cannot determine that context. Non-nominative
requests fail explicitly. Ordinals, dates, units/currency and automatic noun
case/gender inference remain unfinished.

Direct XTTS comparison: `Číslo 22 je správné.` remains unchanged in XTTS,
while the new grammar produces `Číslo dvacet dva je správné.`. Similarly,
`Částka 2000000000 korun.` becomes `Částka dvě miliardy korun.` instead of
leaving the digits. A non-breaking-space input `Částka 1\u00a0000 korun.`
produces `Částka tisíc korun.`. These compare normalization stages, not model
waveform quality.

### Explicit grammatical context

`Inflection` has independently optional case, gender and `NumeralUse` dimensions.
`Standalone` means a numeral read by itself; `Attributive` means one modifying a
counted noun. Omitting a dimension does not request a fictitious gender or case
from a language that does not have it. The `NumberGrammar::default_inflection`
profile supplies defaults; each supplied `Number::inflection` dimension
overrides just that default. This resolution is shared, not repeated in each
language pack.

For a profile whose numeric inputs are known to modify nouns:

```cpp
tn::HungarianOptions options;
options.inflection.use = tn::NumeralUse::Attributive;
tn::Frontend normalizer(tn::hungarian(options));
// Van 22 könyvem. -> Van huszonkét könyvem.
```

The default standalone profile still renders `22` as `huszonkettő`. A custom
recognizer can instead set `number.inflection.use` on just a classified value,
so a text containing mixed grammatical uses does not require a global profile
change. Setting `Standalone` on that value overrides an attributive profile.
There is no new word-neighbor heuristic or automatic noun tagging.

German uses the same contract. An attributive profile with feminine gender
renders `1 Blume` as `eine Blume`; masculine/neuter forms use `ein`. A standalone
`1` remains `eins`. This distinction follows
[Duden's numeral guidance](https://www.duden.de/sprachwissen/sprachratgeber/Ein-eins-unbestimmter-Artikel-oder-Zahlwort).
Only nominative German forms are implemented. Hungarian rejects gender or
unsupported case requests rather than treating them as irrelevant parameters.
Russian's existing case/gender morphology uses the same default/override path.

Digit sequences do not inherit a cardinal profile's inflection: `002` still
uses three digit words. An explicitly inflected digit sequence is an error,
as are requested grammatical forms without an implemented language renderer.
Inflection currently applies to integer readings; decimal agreement is not
silently approximated.

A direct comparison for `Mme. Martin a 21 ans et 80 livres.` gives:

| Implementation | Output |
| --- | --- |
| Existing XTTS French frontend | `madame martin a 21 ans et 80 livres.` |
| Existing English framework helper | `Mme. Martin a twenty one ans et eighty livres.` |
| New French frontend | `madame Martin a vingt et un ans et quatre-vingts livres.` |

### Calendar abbreviation data

English, French and Russian calendar aliases are recognized only inside the
shared named-date grammar. They resolve to a month number; renderers use the
canonical language month name, not an arbitrary input substring. Standalone
`Jan arrived.` stays unchanged. A yearless day-first abbreviation retains its
final source period: `1er févr.` becomes `premier février.`.

Abbreviation data is checked against [Unicode CLDR 48 calendar data](https://github.com/unicode-org/cldr/tree/release-48/common/main).
French `juill.` is also supported as documented in the
[Canadian month-name guidance](https://our-languages.canada.ca/en/cles-de-la-redaction/mois).
These are explicit date spellings, not global word substitutions or heuristics.

### Explicit compound durations

`NumericSyntax::duration_units` maps written unit spellings to canonical
measurement units. The shared `duration` recognizer uses the same exact decimal
scanner, Unicode digits, grouping and horizontal whitespace as other quantities.
It requires at least two number/unit components with distinct canonical units
and returns typed `Duration::components`; language renderers supply agreement
and conjunctions. Repeated units, including alternate spellings of the same
unit, end the compound rather than adding another component.
No English parser or model-specific branch is required.

English declares `h`, `min`, `m` and `s` in this compound grammar:
`1h30min45s` becomes `one hour thirty minutes forty five seconds`. The alias
`m` means minutes within a recognized compound duration; standalone `2m` remains
`two meters`. Callers constructing other grammars declare their own spellings.
Unit matching cannot consume a word prefix or join across a paragraph boundary.
Selecting numeric classes without `Duration` omits this recognizer.

Colon notation remains a clock in the default English grammar. Tiny Voca instead
reads `2:03:45` as a duration; the notation alone does not establish that meaning,
so that local choice is not promoted to a universal rule. Typed `Duration` remains
available when the caller knows the intended meaning.

Russian uses the same duration recognizer with `ч`, `мин`, `сек` and a
compound-only `с` alias for seconds. Rendering reuses its counted-noun morphology
for both single measurements and each duration component. `1ч1мин1с` becomes
`один час одна минута одна секунда`, selecting coefficient gender independently
for each noun. Standalone `сек` is an explicit measurement spelling; standalone
`с` is not, so `4с` and `с другом` remain intact outside compound context.

Direct GigaEdge comparisons additionally confirm the three-component reading
after removing its stress annotations. For `١ч ٢мин ٣с`, the existing frontend
returns `ч мин с.`, while the new grammar retains the coefficients and renders
`один час две минуты три секунды`. These are text-only comparisons.

Four direct GigaEdge comparisons cover contiguous units, Unicode digits, teen
agreement and neighboring prose. Three match in words after removing the old
frontend's stress marks and terminal punctuation. On `٢ч ٢٢мин`, GigaEdge drops
the digits and returns `ч мин.`; the new frontend renders
`два часа двадцать две минуты`. The frontend unit suite passes after this
addition. These are text-normalization results, not inference-quality claims.

### Explicit French numeral gender

French uses the same `Number::inflection.gender` contract as the other inflected
language packs. Feminine cardinal readings affect only a terminal `un`: `21`
becomes `vingt et une`, but `21000` stays `vingt et un mille`. Coefficients before
scale nouns are not rewritten. This follows the
[Académie rule for un before mille](https://www.dictionnaire-academie.fr/article/DNP1124)
and [OQLF numeral agreement guidance](https://vitrinelinguistique.oqlf.gouv.qc.ca/25228/la-grammaire/les-determinants/determinants-numeraux/determinant-numeral-se-terminant-par-un).
The typed first ordinal becomes `première`, consistent with the existing written
`1re` rule; compound `vingt et unième` does not acquire an extra feminine ending.
Gender is explicit, not inferred from neighboring nouns. Unsupported neuter and
requested non-nominative case are rejected. No new frontend option is required.

An independent ICU 78 comparison covers 114 values in each cardinal/ordinal and
masculine/feminine combination: 456 cases. There are 394 exact matches, 40
hyphenation-only differences and 22 ordinal word-sequence differences. All 228
cardinal word sequences match. The native grammar retains its documented
traditional hyphenation. ICU's `quatre-vingt-et-unième` is not copied: the
[Académie entry](https://dictionnaire-academie.fr/article/A9U0079) gives
`quatre-vingt-unième`. Other high-order ordinal differences are recorded rather
than reported as parity passes. The frontend unit suite passes after this
addition; the full French grammar remains incomplete.

### Case-sensitive technical measurements

English technical units extend the existing `UnitReading` data, not the parser:
frequency `Hz`, `kHz`, `MHz`, `GHz`; decimal storage `B`, `kB`, `MB`, `GB`, `TB`;
binary storage `KiB`, `MiB`, `GiB`, `TiB`; and `bit`, `kbit`, `Mbit`, `Gbit`, `Tbit`.
Names follow [NIST binary-prefix guidance](https://physics.nist.gov/cuu/Units/binary.html)
and [SI prefix/unit conventions](https://www.nist.gov/pml/special-publication-811/nist-guide-si-chapter-4-two-classes-si-units-and-si-prefixes).

`1MB` and `2MiB` read `one megabyte` and `two mebibytes`; no numeric conversion
or decimal/binary equivalence is inferred. Symbol matching remains case-sensitive.
Unknown `1gb`, `2mb` and identifier `ID2GBx` stay unchanged. Informal plural
spellings such as `TBs` are not inferred by stripping a suffix; a caller can
declare a desired spelling explicitly in the same unit vocabulary.

Shared numeric boundaries recognize decimal/grouping punctuation even when it
is not interpreted by the selected language. English therefore preserves
`٣٫٢GHz` as a whole rather than consuming only one side of an Arabic decimal
separator. Arabic's declared decimal/grouping syntax still owns its valid
interpretation. This does not enable cross-locale separator guessing.

Eight direct Soprano/Tiny Voca comparisons confirm the boundary. For
`Use 1MB and 2MiB at 3.2GHz.`, Soprano reads `two mi b` and `three point two g hz`;
Tiny Voca reads `two mib`. The new frontend reads `one megabyte and two mebibytes
at three point two gigahertz`. On the Arabic-digit control it preserves the
English-unconfigured Arabic decimal form whole rather than guessing its value.
Both identifier `ID2GBx` and `4K video` remain unchanged. Soprano's `2TBs` reading
is not a default match; informal suffix aliases remain explicit caller data.
The frontend unit suite passes with the unit vocabulary and boundary fix.

### Shared-unit quantity ranges

`QuantityRange` stores an exact first numeric bound and an ordinary `Money` or
`Measurement` as its trailing quantity. The trailing currency/unit applies to
both bounds; there are no duplicated amount fields or model-specific flags.
The range grammar reuses selected money/measurement recognizers on its right
operand, including their exact decimal, grouping, scaling and boundary logic.
The range delimiter establishes the operand boundary; it is not interpreted as
a unary sign by the nested quantity recognizer. Prefix currency is retained and
conflicting currency/unit interpretations are not combined.

Select `NumericClass::Range` plus the relevant `Money`/`Measurement` classes and
`RuleSelection::IncludeHeuristics`. English then reads `5-10 €` as
`five to ten euros`, `1–2kg` as `one to two kilograms`, and `$5-$10` as
`five to ten dollars`. `quantity.range` has priority above a single amount, while
`number.range` retains its previous priority below telephone recognition. Both
classifiers reuse the same range parser; the former accepts only typed quantity
ranges, and the latter only bare numeric ranges.

This composition is not selected by default. Disabling it does not disable
ordinary component normalization: for example, an en-dash-separated expression
can still contain independently recognized numbers or amounts. It only prevents
the range grammar from assigning a shared quantity/range reading. Unknown
suffixes and identifiers such as `5-10kgx` and `ID5-10kg` remain intact.

Tests cover prefix/suffix currency, decimal and Unicode bounds, data/temperature
units, scaled money, scale-word boundaries, locale-configured comma decimals,
disabled class/heuristic controls and telephone precedence. Four direct
Tiny Voca/Soprano comparisons reproduce Tiny Voca's original
`It ended 5-10 € cheaper.` semantics and verify protected identifiers.
The frontend unit suite passes. Other language packs still need their own
quantity-range verbalization before enabling this class.

### Shared identifiers and explicit filename grammar

`Identifier` contains typed `IdentifierWord`, `Number` and `IdentifierSymbol`
parts. `identifier_parts` performs one shared Unicode lexical pass: letter/mark
runs stay written words, Unicode decimal runs become exact numeric strings, and
symbols retain their UTF-8 spelling. Leading zeros remain present. The lexer
does not infer a file, code or address from arbitrary prose.

English email/URL reading now uses this same structure instead of a private
ASCII-byte lexer. Symbol data accepts one valid Unicode character per entry and
is validated independently of whether email recognition is enabled. Unknown
symbol readings fail explicitly; non-Latin words are preserved rather than
deleted. Existing word/symbol vocabulary remains caller-extensible. Number
parts pass through the existing numeric renderer and selected rendering
templates; their context is the enclosing identifier span.

`filename_rule` recognizes compact leaf filenames with caller-declared extensions
such as `pdf` or `tar.gz`. Its vocabulary uses the existing compiled lexicon.
Filename inference is always `ContextHeuristic`, is not installed by the default
language factory and requires `IncludeHeuristics`. It does not claim filesystem
path or quoted-filename support. Unknown extensions, malformed internal dots,
paths and address continuations are not partly recognized as leaf filenames.
Explicit email/HTTP spans retain their protection.

```cpp
auto language = tn::english();
language.rules.push_back(tn::filename_rule("filename", 100, {"pdf", "tar.gz"}));
tn::Options options;
options.rules = tn::RuleSelection::IncludeHeuristics;
tn::Frontend frontend(std::move(language), options);
// report_2026.pdf -> report underscore two zero two six dot pdf
```

Digit reading is the safe default for identifier numbers. A caller may explicitly
select cardinal parts and a contextual `number_patterns` year template; the
existing test then reads `report_2026.pdf` as
`report underscore twenty twenty six dot pdf`, without a filename-specific year
flag. A declared code pattern can use `regex_rule` plus `identifier_parts`, the
same vocabulary and punctuation formatting. The tested `#A7-4419` recipe is
explicitly heuristic and is not a universal model-independent code detector.

The frontend unit suite passes after this composition. The saved
650-case electronic corpus was replayed with all original data/segmentation
profiles: all 3,900 compared outputs and recognition counts remain identical.
This is regression against the pre-change frontend, not proof of parity with
the external provider. Four actual Tiny Voca comparisons additionally cover
Unicode filenames, compound extensions, paths and protected URLs. Original
model/helper code and original assertions remain unchanged.

### Roman value decoding and contextual reading

`parse_roman_digits` is a pure numeral decoder beside `parse_integer_digits`.
It recognizes canonical Latin uppercase Roman notation for 1–3999 and returns
an exact integer; unsupported forms return `nullopt`. Its bounded positional
grammar has no regex, context inference or model table. It can be used by a
grammar whose contextual evidence appears before or after the numeral.
Historical/additive variants and overbar notation are outside this decoder.

`roman_number_rule` is the separate, explicitly heuristic convenience layer for
declared preceding contexts. Its required `NumberReading` chooses the existing
cardinal/ordinal renderer; optional `Inflection` uses the same morphology
contract as ordinary numbers. A compiled `Lexicon` maps a written context label
to its spoken prefix, including the article/separator that language requires.
It emits the existing `AffixedNumber`; there is no Roman-specific semantic type,
English article or ruler-name list inside the framework.

```cpp
language.rules.push_back(tn::roman_number_rule("roman.ruler", 100,
    {{"Henry", "Henry the "}}, tn::NumberReading::Ordinal));
language.rules.push_back(tn::roman_number_rule("roman.series", 100,
    {{"War", "War "}}, tn::NumberReading::Cardinal));
// With IncludeHeuristics: Henry VIII / World War II
// -> Henry the eighth / World War two
```

The rule is absent from defaults and requires `IncludeHeuristics`. Ordinary
`I`, `MIX` and `CIVIL` without a declared context stay written. Incomplete tokens,
filename continuations and unsupported Roman ranges are not partly consumed.
Horizontal Unicode spaces may separate label and numeral; paragraph boundaries
are not joined during recognition. Choosing a context remains heuristic even
though value decoding is deterministic. This is not a complete language-specific
regnal-name, century or range policy.

Tests exercise English cardinal/ordinal choices and native French, Hindi and
Russian morphology. French cardinal `Louis XIV` follows the
[Académie example](https://www.dictionnaire-academie.fr/article/A8Q0083).
An independent ICU 78 `en@numbers=roman` numbering-system reference generated all
3,999 canonical numerals in the supported interval; the final parser decoded
every one to its original value exactly. ICU is a test reference, not a new C++
runtime dependency. The frontend unit suite passes after the final decoder change.

Actual model comparisons reproduce Tiny Voca's `Henry VIII / World War II`
reading and additionally read `Henry XVII / World War XIX`, which its small
lookup leaves as Roman text. XTTS leaves `Louis XIV` written, while the declared
French context reads `Louis quatorze`. These controls do not establish complete
SDK context/resource coverage; the broader governed-noun and Roman-range
grammars still require explicit language work.

### Pictographic cleanup without symbol-block deletion

`pictograph_rule` is an explicitly installed, deterministic cleanup operation.
It replaces assigned Unicode `Extended_Pictographic` and `Regional_Indicator`
sequences using the vendored utf8proc properties and stateful grapheme-break
implementation. Attached modifiers and ZWJ tails are consumed with their
pictographic base. It uses no copied model ranges or new Unicode tables.
Property and sequence terminology follows [Unicode Emoji 17](https://www.unicode.org/reports/tr51/tr51-29.html).

Replacement defaults to a space, so `go😀now` becomes `go now` rather than
`gonow`. This is a selected cleanup policy, not an inference about an emoji's
spoken meaning. It includes text-style pictographs such as `☀`; it is not a full
RGI validator or a filter for every emoji component. Numeric keycaps and
non-pictographic joiners remain intact. Unassigned code points, including those
reserved for possible future pictographs, are preserved. The rule is absent
from every default language pack.

Unlike a whole-block filter, it preserves meaningful non-pictographic symbols
such as `♯`, `♭` and `♮`. Direct calls using the real Supertonic checkpoint show:

| Input | Existing Supertonic preprocessing | New cleanup profile |
| --- | --- | --- |
| `F♯ minor and B♭ major` | `F minor and B major.` | `F♯ minor and B♭ major.` |
| `go😀now` | `gonow.` | `go now.` |
| Family / programmer ZWJ sequences | Unicode-indexer error for U+200D | Complete pictographic sequence removed; surrounding words retained |

The language-neutral profile composes existing NFKD, punctuation formatting,
whitespace and terminal-punctuation stages with this rule. Model language tags
and codepoint-to-token mapping stay outside it. The original Unicode test source
is included unchanged: 11 preprocessing strings match exactly, and all 64
encoding/indexer cases pass through the new cleanup adapter. Those cases span
32 model tags; they are Unicode/indexing coverage, not 32 native numeral grammars.
Additional model-specific punctuation policies remain separate configuration.

An independent ICU Unicode 17 property comparison covers 3,166 code points:
1,421 assigned pictographic/regional-indicator positives and 1,745 negatives,
including reserved/unassigned points and non-pictographic symbols. All match
the declared assigned-character criterion. Native sequence controls additionally
exercise ZWJ families, skin-tone sequences, flags, word boundaries and preserved
Indic joiners. The frontend unit suite passes.

### Explicit outer-wrapper cleanup

`outer_delimiters_rule(name, priority, pairs)` reuses the shared balanced
`delimited_rule` recognizer. It runs in Prepare and removes only declared pairs
that enclose the complete input, stripping successive outer layers in that
single pass. For example, configured `()` / `「」` / `【】` pairs turn
`(「【12】」)` into `12` before ordinary numeric recognition. `(12)(34)` retains
both groups, `(text (12))` retains the internal group, and unbalanced outer
input is not stripped. Empty content is allowed. Empty delimiter data and
multiple definitions of the same opening fail explicitly.

This is a deterministic caller-selected cleanup policy, absent from built-in
language defaults. It neither deletes arbitrary brackets nor infers that every
parenthetical is nonspoken metadata. Spaces outside the wrapper prevent a
whole-input match; a caller that wants trimming before this rule must declare
that preparation order. `Context::scope` distinguishes `TextScope::Input` from
`TextScope::Segment` when Prepare/Format runs between protected spans. This
rule requires Input scope: `[S1](hello)` keeps the parentheses, and a wrapper
spanning protected content is also left intact. Protected spans remain
protected. The rule does not implement quoted-string escape syntax or
cross-pair bracket validation.

### Punctuation representation versus contraction interpretation

SanoTTS's original `keep_contractions` contract is expressible with the existing
`regex_rule`: pattern `([A-Za-z])'(?=[A-Za-z])`, expansion of capture 1 followed
by U+2019. This caller-selected English ASCII-letter syntax changes
`Don't` to `Don’t` and `rock'n'roll` to `rock’n’roll`, while keeping quotation
marks, `dogs'`, `'til` and `5'6` intact. It does not expand words or guess
possessives. Whitespace preservation is independently selected for exact
representation compatibility. Protected spans remain untouched.

This is explicit punctuation syntax, so it does not require heuristic opt-in.
It is not a general multilingual apostrophe grammar: the declared ASCII class
matches the original contract. A language requiring additional letters must
supply that syntax. The existing apostrophe-s-to-is interpretation is a
separate contextual heuristic, disabled unless explicitly selected.

### Chinese metric quantities

`ChineseOptions::compounds` uses the same `NumericCompounds` policy as English.
The default preserves `H264`, `DS4`, `R2D2` and `iPhone15`. A caller explicitly
selecting `SplitPunctuation` obtains `H两百六十四`, `DS四`, `R二D二` and
`iPhone十五` through the existing numeric scanner. Attached identifier hyphens
remain separators (`GPT-5` → `GPT-五`), not negative signs. This does not
install model-name tables or enable pinyin inference.


The Chinese pack supplies readings for `kg`, `g`, `km`, `m`, `cm`, `mm`, `L`
and `mL` through the existing shared Measurement recognizer. Numeric scanning,
exact decimal rendering, Unicode digits and quantity boundaries remain shared.
For example, `搬运5kg` reads as `搬运五千克`, `١٢mL` as `十二毫升`, and `1.5L`
as `一点五升`. Unit symbols are case-sensitive; unknown forms such as `5KG`,
`2ml` and `3kgx` remain intact. Coefficients use the ordinary cardinal reader
(`2km` → `二千米`); this does not add a universal classifier-based 两 rewrite.

Chinese byte quantities also declare `B`, `kB`, `MB`, `GB` and `TB` in the
same unit data. For example, `内存有32GB` reads as `内存有三十二千兆字节` and
`1.5MB` as `一点五兆字节`. Readings follow the
[IBM Chinese storage terminology](https://www.ibm.com/docs/zh/storage-insights?topic=overview-units-measurement-storage-data).
This is lexical verbalization, not a byte-count conversion: `Gb`, `gb` and
`GiB` are not aliases for `GB` and remain intact until explicitly supported.

Telephone syntax is supplied by `NumericSyntax::telephone_pattern`, compiled
once using the existing regex rule machinery. Its default preserves the prior
North American patterns; language packs may replace the pattern without
replacing the shared recognizer or typed `Telephone` rendering. More-specific
alternatives must precede shorter prefix alternatives, as with ordinary regex
alternation. The Chinese pack additionally declares three-four-four grouping:
with heuristic selection, `135-4567-8900` reads as `一三五四五六七八九零零`.
Group separators are language rendering data, not another phone parser.

Telephone inference remains disabled under `ExplicitOnly`. An empty grammar
fails during numeric-rule construction; malformed expressions propagate their
regex construction errors. The current pattern grammar uses ASCII decimal
digits; this does not establish Unicode-digit phone recognition or national
phone-number validity. Those remain separate grammar requirements.

### Shared CJK clock templates

`ChineseOptions::time_patterns` and `JapaneseOptions::time_patterns` use the
same `RenderingAlternative` interface as English. Conditions can inspect
`hour`, `minute`, `second`, `notation` and `meridiem`; templates can request
`hour_words`, `minute_words`, `second_words`, `hour_unit`, `minute_unit`,
`second_unit` or `default`. Fields are resolved lazily by the existing shared
`RenderingRules`, with the same heuristic-selection policy and explicit errors.

For a compact clock style, select `{hour_words}{hour_unit}` only when
`minute=0`, `second` is empty and `notation=clock`, then use `{default}` for
other times. This reads Chinese `3:00` as `三点` and Japanese `3:00` as `三時`,
while preserving nonzero minutes and explicit seconds. Empty pattern data
retains each pack's previous default. This is rendering configuration, not a
special zero-minute flag or another time parser.

### Declared numeral agreement

`number_agreement_rule(name, priority, syntax, following_words, letter_case)`
combines the existing exact-number recognizer and compiled Unicode lexicon.
`following_words` is an `InflectionLexicon`: written forms mapped to the
existing `Inflection` fields. A matching number receives that request; the
following word, punctuation and spacing are not rewritten by the rule.

For example, declared feminine entries `книга`/`книги` produce
`21 книга, 2 книги, 21 стол` →
`двадцать одна книга, две книги, двадцать один стол`. The same rule with the
French renderer and a feminine `femmes` entry produces
`21 femmes et 21 hommes` → `vingt et une femmes et vingt et un hommes`.
Only the supplied forms acquire agreement. The rule neither inflects nouns nor
adds a language dictionary, morphological tagger or case-guessing algorithm.

The coefficient must begin at a word boundary, so an identifier such as
`ID21` cannot supply its trailing digits. The number and following whole word
must have horizontal whitespace between them. Unicode decimal digits and case-insensitive word lookup reuse existing
parsers; paragraph breaks and undeclared suffix forms do not match. Adjacency
is a contextual interpretation, so this rule always requires
`IncludeHeuristics`. Empty context data, empty inflection requests and duplicate
case-normalized spellings fail during construction. Unsupported grammatical
requests still propagate the selected language renderer's error.

### Pinyin interpretation versus identifiers

The Chinese `pronunciation.pinyin` rule is a `ContextHeuristic`. Unmarked Latin
letters followed by tone-like digits may instead be an identifier: the default
frontend keeps `wan22模型` intact rather than producing `wan2二模型`.
`PinyinStyle::CanonicalV` selects spelling once that interpretation is enabled;
it does not itself enable inference. A caller selecting `IncludeHeuristics`
may opt into pinyin classification and its declared numeric-suffix behavior.

The original Chinese helper tests remain separate. Their inference policy is
not a recommendation to reinterpret arbitrary model names as pronunciation
annotations. Callers needing guaranteed literal
identifiers can keep the default selection or protect their identifier syntax.

### TTS cleanup composition

`markdown_link_rule` runs in `RulePhase::Structure`, pass 0.
`sentence_lines_rule` runs in the same phase, pass 1. Add either factory directly;
callers do not need to repair its phase. Structural cleanup runs before raw URL
protection and Unicode preparation, so numeric labels and line contents are still
recognized normally. Markdown handling remains explicitly selected.

```cpp
auto language = n::english();
language.rules.push_back(n::markdown_link_rule("links", 100, n::LinkReading::Label));
language.rules.push_back(n::sentence_lines_rule("lines", 100, {".", {".", "!", "?"}}));
n::Frontend frontend(std::move(language));
// "Read [chapter 2](https://example.com/chapter2)\nTake 3 steps"
// -> "Read chapter two. Take three steps."
```

The structural context supplies a borrowed protection query. Link cleanup skips
opaque annotations. Line cleanup copies them unchanged and ignores their internal
newlines. Standalone URLs retain the profile's original preserve/verbalize policy;
they do not create artificial line boundaries. Semantic expansions remain
nonrecursive.

Lexicon and literal keys, including segmentation dictionaries, are compiled under
the frontend's Unicode policy during construction. NFC/NFD/NFKC/NFKD inputs and
keys therefore share one preparation contract. Matching consumes prepared source
bytes, so trace offsets remain valid. Raw-stage rules keep exact source matching;
`UnicodeForm::Preserve` also remains exact. No dictionary is compiled per request.

`Rule::bind(UnicodeForm)` is the sole binding operation. Frontend binds each rule
once and keeps its resulting matcher private. Context-only factory callbacks
are wrapped as fixed bindings; lexical factories return preparation-aware
bindings directly. Wrapping a lexical rule means wrapping `bind`, so the context
condition and its prepared dictionary stay together:

```cpp
auto rule = n::literal_rule("pronunciation", 100, "Café", "coffee");
auto bind = std::move(rule.bind);
rule.bind = [bind = std::move(bind)](n::UnicodeForm form) -> n::Recognizer {
    return [match = bind(form)](const n::Context & context) -> std::optional<n::Match> {
        if (context.offset == 0) return std::nullopt;
        return match(context);
    };
};
```

Conflicting prepared dictionary keys fail during Frontend construction.
There is no second public matcher field for construction to overwrite.

Leading decimals such as `.5`, `-.5` and `+.5` use the ordinary exact numeric
scanner. The typed integer is `0`; locale decimal separators, fractional digits
and signs are retained. Ellipses and numeric-looking identifiers keep their
existing boundaries.

A separate telephone format can reuse the language renderer directly:

```cpp
language.rules.push_back(n::telephone_rule("phone.extra", 41, R"([0-9]{3}-[0-9]{4}-[0-9]{4})"));
```

It remains a heuristic requiring explicit selection. There is no need to filter
internal names from `numeric_rules`, copy whole-token guards or increment priority.

Chinese unit readings are supplied through `ChineseOptions::units`. Each symbol
maps to spoken prefix/suffix data around the amount:

```cpp
n::ChineseOptions chinese;
chinese.units["GB"] = {"", "GB"};      // Replace an existing reading.
chinese.units["ms"] = {"", "毫秒"};   // Add a unit.
```

`erase(symbol)` removes a unit. Assigning a new map replaces the complete
vocabulary; `clear()` removes all units. Existing Celsius/Fahrenheit aliases
follow their canonical units unless given their own reading. Number parsing
and Chinese rendering remain shared. English's `units` table likewise controls
recognition and reading; Russian's additive table retains its language-specific
noun agreement.

Russian technical units are data supplied through `RussianOptions::extra_units`:

```cpp
n::RussianOptions russian;
russian.extra_units.push_back({"мс",
    {"миллисекунда", "миллисекунды", "миллисекунд"},
    n::GrammaticalGender::Feminine});
auto language = n::russian(std::move(russian));
```

The existing numeral gender, noun-form and decimal agreement algorithms handle
the added unit. Built-in units retain their readings. Duplicate symbols or missing
noun forms fail during language construction.

## Configuration and backends

This is backend-independent C++17 text processing using existing vendored
utf8proc. It does not initialize a GPU or phonemizer.

`Options` selects Unicode form, output case/whitespace, heuristic selection and
optional terminal punctuation. Language options control reading choices such as
currency style, date order, Japanese script and pinyin spelling.

Whitespace choices are independent of language grammar:

| Selection | Behavior |
|---|---|
| `Preserve` | Keep whitespace bytes in unprotected output |
| `Collapse` | Trim edges and collapse all whitespace runs to one space |
| `PreserveLines` | Collapse horizontal whitespace and retain line breaks |
| `CollapseBreaks` | Keep plain-space runs and document-edge spaces; collapse a run containing non-space whitespace to one space |

All choices preserve protected interiors. `CollapseBreaks` covers the Zonos3
fallback's valid-UTF-8 whitespace behavior without requiring that model or its
optional provider. It does not imply parity with the provider's language grammar.

| Rule basis | Meaning | Default |
|---|---|---|
| `ExplicitSyntax` | A configured grammar or dictionary defines the reading | Enabled |
| `ContextHeuristic` | A pattern is interpreted without an explicit label | Disabled |

Both are deterministic: equal input/configuration produces equal output. The
distinction concerns inferred intent, not randomness. Bare telephone-shaped
numbers and unlabeled dotted versions are heuristics. A labeled version uses a
separate explicit rule. `RuleSelection::IncludeHeuristics` enables inferred
readings. New ambiguous rules must declare that basis.

### Selecting numeric grammar

`EnglishOptions::numeric_classes`, `ChineseOptions::numeric_classes` and
`JapaneseOptions::numeric_classes` select semantic classes such as numbers,
money, dates, times and durations. An absent selection uses the selected language
grammar. An explicitly empty selection preserves numeric text, including
labeled versions and hour/minute expressions; lexical rules remain independent.
For example:

```cpp
tn::EnglishOptions language;
language.numeric_classes = std::vector<tn::NumericClass>{};
language.abbreviations.clear(); // Optional: preserve abbreviations as written.
tn::Frontend normalizer(tn::english(language));
```

The existing Japanese helper is cleanup-only: its compatibility profile selects
an empty numeric-class set while keeping Katakana and punctuation processing.
It therefore preserves numeric dates and decimals instead of inadvertently
spelling their numbers. Chinese pronunciation-spelling rules also honor numeric
selection: disabling number reading preserves numeric suffixes rather than
verbalizing them through an affixed-number path.

Typed readings take precedence over surrounding text. A classifier after a
Chinese number may select the cardinal form `两`, but must not replace an
explicit ordinal `第二` or digit reading `二`. A Japanese year suffix likewise
must not turn an explicit digit sequence into a cardinal. Digit readings retain
the sign, decimal separator and every fractional digit, including trailing zeros.

With `NumericCompounds::Preserve`, unclassified ASCII alphanumeric tokens such
as `DS4`, `4K`, `A21st` and `1e3` stay intact. Declared ordinals and measurements
have higher precedence, so `21st` and `5kg` still use their typed readings.
This is lexical syntax preservation, not a guess that a resolution token means
thousands. `SplitPunctuation` retains the explicitly requested loose numeric
splitting used by the old English helper adapter. CJK text adjacent to a number
is not classified as an ASCII identifier.

A money-only selection uses `{tn::NumericClass::Money}`. The common
`numeric_rules` builder accepts the same class selection for custom language
packs. No selected classes means no numeric recognizers, including no numeric
protection rule that would accidentally swallow independently selected symbols.

`NumericClass::Number` accepts integers and decimals; `NumericClass::Integer`
accepts whole numbers only while retaining the same sign, grouping, compound
boundary and unsupported-syntax handling. Russian currently selects the latter
because its decimal morphology is unfinished. A language does not need to
replace the shared scanner to restrict the numeric classes it supports.

Known ordinal suffixes remain literal when ordinal reading is not selected;
the scanner does not read just their integer prefix as a cardinal. Czech uses
this to preserve ambiguous period-marked forms until ordinal context is known.

`NumericSyntax::decimal` is a UTF-8 spelling and `groupings` is a set of
accepted UTF-8 spellings, not single bytes. The shared scanner validates
digit grouping and stores canonical digit strings without separators.
`NumericSyntax::grouping` specifies the rightmost (`primary`) and repeated
preceding (`secondary`) digit counts. The default `{3, 3}` retains ordinary
three-digit groups; `{3, 2}` accepts Indian grouping such as `12,34,567`.
The leading group may be shorter. Zero sizes fail at rule construction and in
direct recognition. Group counts use Unicode decimal digits, not UTF-8 bytes.
This is syntax data, not a per-language branch in the parser.
Under `NumericCompounds::Preserve`, a malformed grouped compound stays literal;
`SplitPunctuation` retains its explicit comma-separated-number interpretation.
French, Czech, Hungarian and Russian accept space, non-breaking space and
narrow non-breaking space as grouping spellings. The locale basis includes
[CLDR Czech symbols](https://raw.githubusercontent.com/unicode-org/cldr/main/common/main/cs.xml)
and [CLDR French symbols](https://raw.githubusercontent.com/unicode-org/cldr/main/common/main/fr.xml).
For example, `1\u00a0000` is one thousand, not separate quantities one and zero.
Tabs/newlines are not silently added to this set by whitespace cleanup.
Custom packs can declare other UTF-8 separators without modifying the scanner.
The scalar scanner also accepts all Unicode `Nd` decimal digits, canonicalizing
only recognized numeric values to ASCII digit strings. It counts digits rather
than UTF-8 bytes when validating grouping. Protected text and alphanumeric
identifiers retain their original spelling. This is shared recognition, not a
separate parser for each script. Independent comparison against all **770**
decimal digits in
[Unicode 17 UnicodeData](https://www.unicode.org/Public/17.0.0/ucd/UnicodeData.txt)
passed; expected English words came from the published decimal values and
`num2words` 0.5.14. The unchanged XTTS normalizer expanded only the ten ASCII
digits in that comparison. This does not establish native Arabic/Hindi grammar,
Unicode-digit support in every lexical-date/phone recognizer, or locale-specific
grouping patterns.
Abbreviation readings are lexicon data rather than unconditional substitutions
that a caller cannot disable.

## Errors and limitations

Malformed UTF-8, duplicate rule names/dictionary spellings, missing semantic
verbalizers, invalid or zero-length spans and illegal phase/pass combinations
fail explicitly. Language renderer errors propagate. Unknown text is preserved;
unclassified numeric compounds are not partially rewritten.

Custom regexes are trusted developer-defined patterns, not a guarantee of linear
time. Native numeric scanners handle unbounded digit strings without recursive
regex matching. Individual language renderers still impose their documented
numeric ranges.

Numeric date fields use the shared Unicode decimal scanner, with four-digit
years and one- or two-digit day/month fields. For example, French reads
`٠١/٠٢/٢٠٢٦`, `०१/०२/२०२६` and `０１/０２/２０２６` as
`premier février deux mille vingt-six`. Field widths count digits, not UTF-8
bytes. Date order is declared by the language/caller; it is not inferred from
the digit script. Separators must match, invalid leap days remain unclassified,
and a day field cannot borrow the four-digit year width. The parser does not
convert dates through floating point or depend on a model-specific prepass.

Numeric and named dates use the same Gregorian calendar validator,
including century leap-year rules. An absent year permits February 29 without
adding a year to the recognized value. Invalid month-name dates do not receive
date interpretation; independently recognized numbers can still be verbalized.

Chinese cardinal rendering is independent of the old whole-text helper. It
groups quantities by ten-thousand and hundred-million scales, handles zero gaps
and decimal digits, and retains one in internal tens (`10010` → `一万零一十`).
Cardinal values must be below 10^16; values outside that range fail explicitly.
`NumberReading::Digits` accepts longer digit strings without cardinal conversion.
The grouping basis is the [Chinese Ministry of Education explanation](https://www.moe.gov.cn/jyb_xxgk/xxgk_jyta/jyta_yxs/202201/t20220111_593737.html).
This avoids inheriting telephone heuristics for quantities such as `1000000`
(`一百万`) and `$1000000` (`一百万美元`).

The current native registry has 17 packs. Against XTTS's actual local language
list, Portuguese (`pt`) and Polish (`pl`) still lack a native pack. Danish and
Vietnamese are additional covered languages, so comparing registry counts would
hide the two missing routes. The local `zh-cn` route corresponds to this API's
primary Chinese tag `zh`; model language aliases remain at the model boundary.
This inventory does not establish full grammar coverage for the implemented packs.

Current coverage:

| Component | Verified scope | Remaining scope |
|---|---|---|
| English | Existing helper corpus; additional duration, money, unit/version cases | Full Tiny Voca, Soprano, Inflect and XTTS reading profiles |
| Chinese | Existing Index-style corpus, pinyin, temperature, units/currency; independent syntax-preservation controls | Full local/provider grammar union |
| Japanese | Existing helper corpus, integer/date reading and script policy | Full Irodori cleanup and provider grammar union |
| Danish | Native cardinals/comma decimals, optional dot-decimal composition, NFC/whitespace and CRLF controls | Broader local corpus and noun-dependent gender remain unverified |
| French | Cardinal/decimal grammar, singular Arabic-digit ordinals, numeric/named calendar dates, fractions and title forms | Currency/units, plural ordinal agreement and full Roman context policies |
| German, Hungarian | Cardinal/decimal grammar and explicit nominative numeral-use profiles | Automatic grammatical context, other cases, dates, ordinals and broader local reading profiles |
| Czech | Nominative whole cardinals, separated words, scale/gender agreement and explicit noun gender | Decimals, other cases, ordinals, dates, units/currency and automatic grammatical context |
| Spanish, Italian, Turkish, Dutch | Native cardinal/decimal grammar and direct controls | Dates, ordinals and broader local reading profiles |
| Korean | Sino-Korean cardinal/decimal controls | Counter-dependent readings and broader semantic classes |
| Russian | Explicit cardinal case/gender morphology (492 comparisons); nominative decimal morphology (976 comparisons), currency agreement (468 comparisons), measurements, singular ordinal morphology (911 comparisons), numeric/named dates, precision and sign controls | Automatic ordinal suffixes, inflected decimals/currency beyond nominative, denominator widths above eighteen, scaled money, context inference and animacy |
| Unicode normalization | Original decomposition corpus through the new frontend; independent symbol-preservation controls | Model-specific cleanup contracts remain separate and need further audit |
| Native lexical rules | Checked English/French/Spanish titles, Dutch/Turkish forms and German/Italian/Czech/Russian written abbreviations use the shared lexicon engine | Broader native lexical coverage remains unfinished; no copied model pronunciation registry |
| Arabic | Native cardinals, explicit gender/case, scale agreement, Unicode digits and exact decimals | Dates, money/units, ordinals and counted-noun morphology |
| Hindi | Native cardinals, Indian grouping, Unicode digits and exact decimals | Dates, units/money, ordinal inflection and abbreviation grammar |
| Vietnamese | Native cardinal/comma-decimal grammar; 152 exact ICU spellout comparisons; typed ordinal and precision controls | Dates, money/units, other regional forms and VieNeu external-provider behavior |
| Portuguese, Polish | No native pack yet | Required native language coverage remains incomplete |
| Other language providers | Extension API accepts new rule/renderer/data packs | Zonos linked provider and remaining external grammar coverage |

Russian native prose rules expand `г-н`, `г-жа` and `д-р` into Cyrillic
`господин`, `госпожа` and `доктор`, without requiring an extra trailing period.
The existing case-folded lexicon also handles `т. е.`/`т.е.`, `т. д.`/`т.д.`
and `т. п.`/`т.п.`. These follow
[Gramota's abbreviation guidance](https://gramota.ru/biblioteka/spravochniki/pismovnik/kak-pravilno-sokrashchat-slova)
and [forms of address](https://gramota.ru/biblioteka/spravochniki/pismovnik/tovarishch-ili-gospodin-kak-pravilno-obratitsya).
`г.` can mean a year or a city and is not given a guessed expansion. Different
case endings such as `г-ну` are not reduced to the nominative. Latin phonetic
transliterations and stress annotations remain outside written normalization.

Native lexical rules retain written spelling and diacritics. A model-specific
pronunciation adaptation belongs outside that grammar. Custom reading tables
can still use `lexicon_rule`, but are not promoted to framework defaults merely
because a model used them.

German canonical `Dr.`/`Prof.` and prose `usw.` forms follow Duden's
[abbreviation guidance](https://www.duden.de/sprachwissen/rechtschreibregeln/abkuerzungen)
and [Professor entry](https://www.duden.de/rechtschreibung/Professor). Their written
forms retain German capitalization. Ambiguous `Fr.` and `St.` are not copied
from XTTS's fixed `Frau`/`Sankt` substitutions.

Italian contracted `sig.ra` and `sig.na`, explicit feminine `dott.ssa` and
`prof.ssa`, and `ecc.` use standard written forms documented by
[Treccani](https://www.treccani.it/vocabolario/signora/), its
[feminine abbreviation guidance](https://www.treccani.it/magazine/lingua_italiana/domande_e_risposte/grammatica/grammatica_027.html)
and [eccetera entry](https://www.treccani.it/vocabolario/eccetera/).
No extra dot is required after `sig.ra`. XTTS's local table expects `sig.ra.`;
its shorter `sig.` entry consequently rewrites the standard form to `signorera`.
The native lexicon recognizes the whole form instead. Masculine title apocope
and contextual title inflection are not claimed by this addition.

Czech `např.`, `atd.`, `apod.`, `tj.` and `tzn.` follow
[ÚJČ's abbreviation guidance](https://m.prirucka.ujc.cas.cz/?ascii=0&dotaz=1&id=%C4%8D.+j._1).
Native UTF-8 case folding recognizes `NAPŘ.` and preserves the written form
`například`; it does not substitute an ASCII pronunciation spelling. Canonical
prose expansions do not infer the grammatical case or gender of a personal
title. Broader academic-title readings remain unfinished.

The same compiled `lexicon_rule` handles all three additions, including whole-word
boundaries and protection of addresses. Direct unchanged-XTTS comparisons on eight
inputs confirm the Italian prefix error, German `Fr.` becoming `Frau`, Czech
prose abbreviations remaining unexpanded, and partial identifier replacement.
The new native rules correct/extend those cases without changing any model caller.

Dutch address abbreviations `dhr.`, `mevr.` and `mw.` use the forms documented
by [Taaladvies](https://taaladvies.net/taal-en-gender-brieven-en-e-mails-algemeen/).
Turkish `Prof.`, `Dr.` and `Av.` expand to `profesör`, `doktor` and `avukat`,
following the [Turkish Language Association](https://tdk.gov.tr/icerik/yazim-kurallari/kisaltmalar/).
These use the same compiled lexicon matching and word boundaries as other
native lexical rules. Attached inflectional suffixes require additional language
morphology; they are not read through a partial title match. Ambiguous or
unimplemented abbreviations remain written.

Direct unchanged-XTTS comparisons:

| Input | XTTS | Native frontend |
| --- | --- | --- |
| `Prof. Dr. Ali geldi.` | `prof. dr. ali geldi.` | `profesör doktor Ali geldi.` |
| `Mw. Jansen` | `mw. jansen` | `mevrouw Jansen` |

The former twelve-language pronunciation-table registry was removed. These
native examples do not establish coverage of every legitimate abbreviation in
the original model frontends; that coverage still needs a semantic audit.

## Callers and validation

No production model has been migrated. The new tests exercise the extension:

- [`text_normalization_frontend_test`](../../tests/unittests/test_text_normalization_frontend.cpp):
  precedence, non-cascading semantics, phases, protected spans, Unicode,
  heuristic opt-in, reuse, dictionary matching and language cases. It also
  retains all 16 original `text_normalization_test` input/expected-output pairs
  unchanged, using the corresponding built-in frontend options.

Original helper tests remain separate. Model compatibility adapters are not
permanent frontend test targets.

Direct original-source comparisons also establish cases where both the local
stage and existing helper are insufficient: English `1h 30m`, Japanese ISO-date
reading and Chinese Celsius notation. These are text-normalization results, not
claims of complete waveform parity or full model migration.

The Zonos3 oracle was also run directly with Python 3.12.13, NeMo text processing
1.2.0 and Pynini 2.1.6.post1. Four English inputs completed without fallback.
The new frontend exactly matches its scaled-money and mixed-fraction examples.
For `Wait 1h 30m.`, the oracle produces `Wait one H thirty M.` and Tiny Voca
produces `wait one hour thirty meters .`; the new frontend reads
`Wait one hour thirty minutes.`. Bare telephone interpretation remains an
explicit caller choice rather than copying the oracle's cardinal/digit hybrid.

This is a focused comparison, not full provider equivalence. The frozen English
reference alone contains 33,668 rows and 33,961 grammar calls, spanning cardinal,
date, decimal, electronic, fraction, measurement, money, ordinal, telephone and
time categories. Complete electronic-address coverage and the rest of that corpus
remain required work; the initial shared email/HTTP(S) grammar does not establish
full provider equivalence.

A complete pass over the frozen English calls tagged only as electronic uses
650 unique inputs:

| Selection | Inputs with recognized addresses | Exact output matches |
|---|---:|---:|
| Explicit addresses | 409 | 94 |
| Include bare-domain heuristics | 562 | 130 |
| Include heuristics with reference word/symbol tables | 562 | 408 |
| Reference tables with opt-in dictionary segmentation | 562 | 410 |

Adding the heuristic rule leaves all 650 explicit-mode outputs unchanged.
Recognition alone does not clear the remaining output differences. Examples
include provider domain-label casing (`DE`, `FR`) versus literal labels and other
address-reading policies. The 88 inputs unrecognized in heuristic mode include
file URIs, slash-separated words and card-number instructions; those are distinct
grammars even though the provider groups them under electronic. This pass compares
frozen reference outputs; it does not run the Rust-linked provider.

The data-profile comparison supplies 32 word and 19 symbol readings from the
installed NeMo 1.2.0 resources through the existing configuration. It does not
install product-name rules in the framework. Compared with native heuristic
readings, it gains 299 exact matches and loses 21: a flat vocabulary is not an
exact compatibility profile for every reference context. Of the 432 originally
recognized differences, 140 differ only in text case; that observation does not
establish equivalent pronunciation in a downstream model. Remaining work includes
role-sensitive word reading, segmentation, numeric conventions and broader syntax.

The segmentation configuration changes exactly two corpus outputs:
`rtxprohelp` → `RTX pro help` and `enterpriseservices` → `enterprise services`
inside email addresses. Both gain exact matches, with no lost matches. The
unsegmented data-profile outputs remain unchanged across all 650 inputs.

### Compatibility coverage

| Existing route | Current evidence | Remaining work |
| --- | --- | --- |
| English/Japanese helper suites | Original assertions pass through adapters; 16 English number-preserving option combinations and Japanese numeric/iteration-mark cases additionally match direct helper calls | Other inputs and option interactions outside those controls remain unverified |
| Chinese helper routes | Original IndexTTS assertions pass; independent decimal and URL controls preserve their syntax | Cleanup-only model defects are not compatibility requirements; other inputs and interactions remain unverified |
| Unicode/Supertonic suite | Original Unicode assertions and 11 exact preprocessing vectors now use the frontend; 64 original encoding/indexer cases use a cleanup adapter | Production tokenizer is unchanged. Additional model punctuation/deletion policies and language-specific numeral grammars are not established by these Unicode controls |
| Soprano | All 49 original corpus inputs compared directly; original calls match their source expectations. Independent corrected-semantic controls cover clocks, currency, quantities and scale ambiguity | Complete coverage of valid original behaviors remains unfinished; exact reproduction of known defects is excluded |
| MOSS | All 38 reference and nine regression vectors pass, including idempotence | Resource syntax outside those vectors remains incomplete |
| Inflect | All four original normalization input/expected pairs pass through explicit configuration | Other preprocessing branches remain unverified; its session/G2P tests are separate |
| SanoTTS | All five original contraction-punctuation inputs pass through an explicit shared regex configuration; repeated-apostrophe and protected-span controls also pass | Chunking, seed hashing and phonemization are separate contracts, not normalization coverage |
| Chatterbox multilingual | All four original Turkish prepared-string vectors pass through shared NFKD plus locale-independent lowercase configuration | This checks prepared text, not tokenizer IDs or universal Python lowercase equivalence |
| Echo | Original punctuation-vector body matches through an explicit lexicon/whitespace configuration; four framing-related inputs remain untouched | Speaker-prefix insertion/suppression stays model-owned; this is not a replacement tokenizer or full original-suite replay |
| Tiny Voca | Original numeric goldens covered; all 29 text inputs replayed through a shared configuration and the real packaged normalizer, with 19 exact token-text matches; explicit compound-duration parsing additionally tested | Original annotation assertions use a different minimal lexicon and phoneme flags. Remaining lexical, pronunciation, informal and contextual cases are not cleared by token-text matches |
| XTTS language routes | Direct original-function comparisons and independently checked native rules | Full valid-behavior coverage and remaining native grammars are unfinished; copied pronunciation tables were removed |
| Plapre | Direct native-number, NFC, Unicode whitespace and line-policy comparisons; dot decimals compose through the existing recognizer | Legacy truncation, identifier corruption and doubled CRLF are excluded defects; target punctuation/tokenizer framing remain model-owned |
| GigaEdge | 492 cardinal-component comparisons across six cases and three genders; all match after explicit leading-one presentation and removal of reference stress annotations | Context inference and full packaged lexical-resource coverage remain unfinished; independently checked decimals, ordinals, money, measurements and dates are described below |
| Zonos3 | 13 exact unlinked-wrapper comparisons; four official English NeMo-oracle comparisons with no fallback | Rust-linked implementation and full frozen multilingual corpus remain unvalidated; spoken electronic-address grammar is incomplete |
| VieNeu | Source audit | External normalization behavior has not been validated |

Irodori's tokenizer-only `normalize_text_for_llm_jp` and
`normalize_text_for_metaspace` functions perform tokenizer-space-marker
conversion. Its rare-piece splitting and padding tests exercise tokenization,
not a spoken-text normalization grammar; they are not evidence for this
frontend's normalization coverage.

Its separate session-level `normalize_text` was also compared directly on
12 cleanup inputs. It deletes the minus in `3−2` (producing `32`), the number in
`①番` (producing `番`) and the tab separating `Hello\tworld` (producing
`Helloworld`). The shared NFKC/whitespace configuration preserves the minus,
converts the circled digit to `1`, and preserves a word boundary. Those lossy
local substitutions are not shared defaults. Outer-bracket stripping,
wave-dash reading and ellipsis formatting remain separate policy gaps; Unicode
normalization alone is not full Irodori compatibility.

The IndexTTS bilingual corpus contains 53 inputs. The configured frontend has
six textual differences from the existing helper. They have different meanings:

| Input | Decision |
| --- | --- |
| `内存有32GB。` | Both readings are valid. Set `ChineseOptions::units["GB"] = {"", "GB"}` to retain the symbol without replacing the verbalizer. |
| Quoted Chinese text | Quote style belongs in caller literal rules; it is not another Chinese grammar option. |
| `3:00` | Keep the correct clock reading. Do not reproduce the local `three,oh zero`. |
| `-5 degrees` | `negative` and `minus` are valid alternatives. Existing number templates select the wording without dropping decimal information. |
| `wan2.2` | An identifier needs an explicit reading policy. Do not reproduce a decimal with a spoken integer but a literal decimal point. |
| `https://example.com` | Preserve by default, or explicitly verbalize the URL. Do not reproduce the local colon-to-`comma` substitution. |

No identifier, clock or URL defect becomes a compatibility requirement.
Original model helpers and their assertions remain unchanged.

### Full text-corpus coverage boundary

The source inventory covers all 49 Soprano and 29 Tiny Voca text-rule inputs,
not a selected subset. Original Soprano calls reproduce every original expected
string. New-default outputs are independently recorded; that is not a claim of
configured compatibility with every valid style. Tiny Voca's original annotated
token expectations use a minimal dictionary, while direct packaged-model calls
use the GGUF lexicon. Neither result should be relabeled as the other.

Declared Roman contexts, explicit filename/code readings and shared-unit ranges
now use the typed composition described below. Full language-specific context
policies remain incomplete; universal Roman conversion would misread ordinary
`I` tokens.
These need semantic grammar rather than per-example substitutions. Existing
rendering templates already express cents-only money output; it does not need
another model-shaped option.


### Tiny Voca reading choices

The full 29-input corpus separates text normalization from model-specific G2P
annotations. A normalized string is not expected to reproduce `{explicit-phones}`.

| Difference | Shared handling |
| --- | --- |
| `pm`/`am` instead of `p m`/`a m` | Existing time-template fields expose the original meridiem. |
| Telephone `oh` instead of `zero` | Override rendering of typed telephone groups and call `EnglishNumberWords::digits(group, "oh")`. Other numeric zeros remain unchanged. |
| Address `uk` instead of `u k` | Supply the desired entry in `address_words`. |
| `a=10` or `b>a` | Select the framework `expression_rule` with `ExpressionOperands::SingleLetterVariables`. No caller parser or global operator substitution is needed. |
| `St.` and `U.S.` | Default English expands `U.S.` to `United States`, alongside `U.S.A.` and `U.K.`. Ambiguous `St.` still needs explicit context; do not turn `U.S.` into the English pronoun `us`. |
| `gr8`, `k`, emoticons and elongated spelling | These are context-dependent shorthand or expressive text, not universal default replacements. |
| Braced phonemes and pronunciation annotations | Protect them as opaque spans. G2P remains model-local. |
| `2:03:45` as a duration | A caller that knows the value is a duration can supply typed `Duration` components. The default clock reading must not be globally replaced by a duration reading. |

The numeric comparison rule requires two numeric operands. A separate symbolic
expression grammar also requires complete operands and word boundaries; neither
is a reason to interpret a standalone heart `<3` as “is less than three”.

### Native clock fields

`NumericSyntax::clock_units` declares optional hour/minute/second spellings.
These are bound once to the input Unicode form and share colon-clock parsing,
field validation and `Time` values. An isolated hour unit requires a word boundary;
elapsed units such as Korean `시간` are not treated as clock units.

Korean clocks use native hour forms through twelve and Sino-Korean forms above
twelve, with Sino-Korean minutes and seconds. This follows the
[National Institute of Korean Language guidance](https://korean.go.kr/nkview/nklife/2006_1/2006_0115.pdf).
Colon clocks and explicit `시/분/초` fields share that reader. Bare quantities
retain their Sino-Korean number grammar. `KoreanOptions::numeric_classes` can
select number-only behavior.

Spanish colon clocks use the shared validated `Time` grammar and native
feminine hour readings (`una`, `veintiuna`). Quarter and half hours read
`y cuarto` and `y media`; other minutes are stated directly. Explicit AM/PM
converts to a 24-hour reading without guessing a day-period phrase. Seconds
use `un segundo` or the counted plural. Dotted numeric tokens are not inferred
as clocks. `SpanishOptions::numeric_classes` can exclude `Time` explicitly.
This distinguishes clock readings from duration quantities, following
[RAE-ASALE's guidance on hours](https://temporalweb.asale.org/dpd/hora).

### Quantity vocabulary

English's unit table includes case-distinct SI spellings, electrical prefixes,
area/volume units, mass per area and common rates. Dimensional spellings have
explicit superscript and ASCII aliases, so compatibility preparation retains
their readings. Russian resistance units reuse its existing counted-noun forms.
No conversion of the numeric amount is performed. Unsupported attached unit
products remain written rather than normalizing only a known unit prefix.

Numeric and named-date syntax extensions are appended to their public data
structures, preserving existing aggregate-initializer field positions.

### French fraction readings

French installs the shared `Fraction` and `MixedFraction` grammars. Its reader
uses `demi`, invariant `tiers`, `quart`, and ordinary ordinal denominators,
with numerator-dependent noun agreement. Mixed quantities use `et`.
Decimal or out-of-range denominator spellings use the analytical `sur` reading
through the existing scalar precision and range policy. A zero denominator is
an explicit error for typed calls; malformed written fractions remain intact.
Recognition is shared; no French fraction parser is added.
These forms follow [OQLF's fraction guidance](https://vitrinelinguistique.oqlf.gouv.qc.ca/25138/la-typographie/nombres/ecriture-des-fractions).

Named-calendar compounds with paired days, such as `17/18 juin` or
`June 17/18, 2026`, stay whole. The existing named-date recognizer validates both
days against the month and optional year before preserving the expression.
A bare `17/18` remains a fraction when that grammar is selected. This avoids
reading a calendar pair as an arithmetic fraction without choosing a spoken
interpretation for the paired dates.

### Spanish fraction readings

Spanish installs the shared `Fraction` and `MixedFraction` grammars. It supplies
conventional denominator nouns from `medio` through `décimo`, with masculine
numerator agreement (`un medio`, `veintiún octavos`). Other denominators use the
mathematical `sobre` reading, such as `uno sobre once`; this does not claim to
implement every Spanish partitive noun. Mixed quantities use `y`, with the
ordinary half form `dos y medio`. Explicit class selections can omit fractions.
The readers follow [RAE-ASALE's partitive descriptions](https://temporalweb.asale.org/dpd/fraccionarios)
and the [Spanish education ministry's mathematical reading](https://nuevaescuelamexicana.sep.gob.mx/contenido/coleccion/relaciones-entre-operaciones-y-numeros-racionales/).

English's existing numeric-comparison grammar also accepts `≤`, `≥`, and `≠`.
The not-equal spelling includes its canonical decomposed form for NFKD profiles.
These aliases retain the same requirement for two numeric operands; standalone
symbols and general symbolic algebra are not newly interpreted.
