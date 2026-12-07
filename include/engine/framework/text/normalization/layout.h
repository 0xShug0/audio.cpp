#pragma once

#include "engine/framework/text/normalization/frontend.h"

#include <cstdint>
#include <utility>

namespace engine::text::normalization {

enum class TokenClass { Any, Word, Number, Han, Kana, Hangul, Opening, Closing, Connector, Dash, Punctuation, CjkPunctuation, Protected, Other };
TokenClass classify_codepoint(uint32_t codepoint);
struct SpacingRule {
    std::string name;
    std::vector<TokenClass> left;
    std::vector<TokenClass> right;
    std::string separator;
    RuleBasis basis = RuleBasis::ExplicitSyntax;
};
struct SpacingPiece {
    std::string_view text;
    std::string_view protection;
};

// First matching boundary rule wins. Unmatched gaps retain their original
// whitespace. Protected pieces are indivisible and their bytes never change.
// Word connectors are caller-declared, not inferred from a model identity.
class Spacing {
public:
    explicit Spacing(std::vector<SpacingRule> rules, std::u32string word_connectors = {},
        std::vector<std::pair<std::string, TokenClass>> protected_classes = {});
    std::string format(const std::vector<SpacingPiece> & pieces, RuleSelection selection) const;
private:
    std::vector<SpacingRule> rules_;
    std::u32string connectors_;
    std::vector<std::pair<std::string, TokenClass>> protected_classes_;
};

}  // namespace engine::text::normalization
