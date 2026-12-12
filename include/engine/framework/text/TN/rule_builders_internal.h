#pragma once

#include "engine/framework/text/TN/rules.h"

// Internal construction helpers for builtin grammars. Callers register flat
// Rule entries through Language::add_rules().
namespace engine::text::normalization::internal {

Rule literal_rule(std::string name, int priority, std::string input, std::string output,
    WordBoundary boundary = WordBoundary::Both, CaseMatch letter_case = CaseMatch::Exact);
Rule lexicon_rule(std::string name, int priority, Lexicon entries,
    WordBoundary boundary = WordBoundary::Both, CaseMatch letter_case = CaseMatch::Insensitive);
Rule regex_rule(std::string name, int priority, std::string pattern, RegexParser parse,
    std::regex::flag_type flags = std::regex::ECMAScript);

}  // namespace engine::text::normalization::internal
