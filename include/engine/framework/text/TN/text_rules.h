#pragma once

#include "engine/framework/text/TN/rules.h"

#include <map>

namespace engine::text::normalization {

enum class UnmappedCharacter { Preserve, Remove, Error };
struct AsciiTransliteration {
    UnmappedCharacter unmapped = UnmappedCharacter::Preserve;
    std::map<uint32_t, std::string> overrides;
};
Rule ascii_transliteration_rule(std::string name, int priority, AsciiTransliteration options = {});
// Explicit cleanup of assigned Unicode extended-pictographic and regional-indicator
// grapheme sequences, including attached modifiers/ZWJ tails. Text-style
// pictographs are included; this does not infer spoken meaning or validate RGI.
// Replacement defaults to a word boundary rather than joining adjacent words.
Rule pictograph_rule(std::string name, int priority, std::string replacement = " ");
enum class LineTermination { EveryLine, BetweenLines };
// Structural pass 1, after link cleanup and before Unicode/numeric reading.
Rule sentence_lines_rule(std::string name, int priority, TerminalPunctuation ending,
    LineTermination termination = LineTermination::EveryLine, std::string separator = " ");
struct LabelDelimiter { std::string opening; std::string closing; std::string ending; };
Rule label_sequence_rule(std::string name, int priority, std::vector<LabelDelimiter> delimiters,
    std::vector<std::string> preceding_endings);

// Remove declared balanced wrappers only when each encloses the entire input.
// All removable outer layers are handled in one pass; internal groups stay intact.
Rule outer_delimiters_rule(std::string name, int priority,
    std::vector<std::pair<std::string, std::string>> delimiters);

enum class LinkReading { Label, LabelAndTarget, Target };
// Balanced inline-link syntax. Unclosed labels/targets are not rewritten.
// Structural pass 0; raw opaque annotations are preserved.
Rule markdown_link_rule(std::string name, int priority, LinkReading reading = LinkReading::LabelAndTarget);

// Spelling an all-uppercase token is a pronunciation heuristic. The alphabet
// is caller-supplied Unicode letter data, not an implicit English mapping.
Rule uppercase_spelling_rule(std::string name, int priority, Lexicon alphabet, size_t minimum = 2);

enum class CapitalGroups { KeepAcronyms, SplitWithinWords };
// A heuristic for capital-started identifiers. Entire all-capital words remain
// unchanged; embedded capital groups can be retained or separated into letters.
Rule capital_words_rule(std::string name, int priority, CapitalGroups groups = CapitalGroups::KeepAcronyms);

struct PreservedPunctuationRun {
    char32_t mark;
    size_t minimum;
    std::string replacement;
};
struct PunctuationRuns {
    // Least to most dominant. Only these characters form a punctuation run.
    std::u32string precedence = U",.!?";
    std::vector<PreservedPunctuationRun> preserved;
};
// Removes spaces immediately before punctuation and resolves each run while
// retaining declared sub-runs, such as an ellipsis. No sentinel substitution.
Rule punctuation_rule(std::string name, int priority, PunctuationRuns options = {});

}  // namespace engine::text::normalization
