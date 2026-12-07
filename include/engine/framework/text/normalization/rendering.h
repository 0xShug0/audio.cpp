#pragma once

#include "engine/framework/text/normalization/frontend.h"

#include <regex>
#include <utility>

namespace engine::text::normalization {

// Fields are evaluated lazily: a rule can test raw semantic fields without
// computing unrelated word forms or imposing their numeric ranges.
using RenderField = std::function<std::string(std::string_view)>;
struct RenderingAlternative {
    std::vector<std::pair<std::string, std::string>> when;
    std::string pattern;
    RuleBasis basis = RuleBasis::ExplicitSyntax;
};

class TextTemplate {
public:
    explicit TextTemplate(std::string_view pattern);
    std::string render(const RenderField & field) const;
private:
    enum class Kind { Literal, Field };
    struct Part { Kind kind; std::string text; };
    std::vector<Part> parts_;
};

// First matching, explicitly ordered alternative wins. Guard regexes match
// entire field values. A missing field or unmatched table is an error; an
// unconditional final row is an explicit caller-defined default.
class RenderingRules {
public:
    explicit RenderingRules(const std::vector<RenderingAlternative> & rules = {});
    bool empty() const noexcept;
    std::string render(const RenderField & field, RuleSelection selection = RuleSelection::ExplicitOnly) const;
    // Shared prepared-source fields: source, prefix and suffix. Other fields
    // are supplied lazily by the semantic language renderer.
    std::string render(const RenderField & field, const Context & context) const;
private:
    struct Row {
        std::vector<std::pair<std::string, std::regex>> conditions;
        TextTemplate text;
        RuleBasis basis;
    };
    std::vector<Row> rows_;
};

}  // namespace engine::text::normalization
