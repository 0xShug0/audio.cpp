#if defined(__FreeBSD__)
#include <sys/types.h>
#undef minor
#undef major
#endif
#include "engine/framework/text/TN/rendering.h"

#include <stdexcept>

namespace engine::text::normalization {

TextTemplate::TextTemplate(std::string_view pattern) {
    std::string literal;
    const auto flush = [&] {
        if (!literal.empty()) { parts_.push_back({Kind::Literal, std::move(literal)}); literal.clear(); }
    };
    for (size_t pos = 0; pos < pattern.size();) {
        if (pattern[pos] == '{') {
            if (pos + 1 < pattern.size() && pattern[pos + 1] == '{') { literal += '{'; pos += 2; continue; }
            flush();
            const auto end = pattern.find('}', pos + 1);
            if (end == std::string_view::npos || end == pos + 1) throw std::invalid_argument("invalid normalization template field");
            const auto name = pattern.substr(pos + 1, end - pos - 1);
            if (name.find('{') != std::string_view::npos) throw std::invalid_argument("nested normalization template field");
            parts_.push_back({Kind::Field, std::string(name)});
            pos = end + 1;
        } else if (pattern[pos] == '}') {
            if (pos + 1 >= pattern.size() || pattern[pos + 1] != '}') throw std::invalid_argument("unmatched normalization template brace");
            literal += '}';
            pos += 2;
        } else literal += pattern[pos++];
    }
    flush();
}

std::string TextTemplate::render(const RenderField & field) const {
    std::string out;
    for (const auto & part : parts_) out += part.kind == Kind::Literal ? part.text : field(part.text);
    return out;
}

RenderingRules::RenderingRules(const std::vector<RenderingAlternative> & rules) {
    for (const auto & rule : rules) {
        Row row{{}, TextTemplate(rule.pattern), rule.basis};
        for (const auto & condition : rule.when) {
            if (condition.first.empty()) throw std::invalid_argument("normalization rendering condition requires a field");
            row.conditions.emplace_back(condition.first, std::regex(condition.second));
        }
        rows_.push_back(std::move(row));
    }
}

bool RenderingRules::empty() const noexcept { return rows_.empty(); }

std::string RenderingRules::render(const RenderField & field, RuleSelection selection) const {
    if (!field) throw std::invalid_argument("normalization rendering requires field values");
    for (const auto & row : rows_) {
        if (row.basis == RuleBasis::ContextHeuristic && selection == RuleSelection::ExplicitOnly) continue;
        bool matches = true;
        for (const auto & condition : row.conditions) {
            if (!std::regex_match(field(condition.first), condition.second)) { matches = false; break; }
        }
        if (matches) return row.text.render(field);
    }
    throw std::logic_error("no normalization rendering alternative matched");
}

std::string RenderingRules::render(const RenderField & field, const Context & context) const {
    return render([&](std::string_view name) -> std::string {
        if (name == "source") return std::string(context.text.substr(context.offset, context.length));
        if (name == "prefix") return std::string(context.text.substr(0, context.offset));
        if (name == "suffix") return std::string(context.text.substr(context.offset + context.length));
        return field(name);
    }, context.selection);
}

}  // namespace engine::text::normalization
