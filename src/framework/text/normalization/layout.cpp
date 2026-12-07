#include "engine/framework/text/normalization/layout.h"

#include <utf8proc.h>

#include <algorithm>
#include <set>
#include <stdexcept>

namespace engine::text::normalization {
namespace {
struct Character { utf8proc_int32_t value; size_t width; };
Character decode(std::string_view text, size_t pos) {
    utf8proc_int32_t cp;
    const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + pos),
        static_cast<utf8proc_ssize_t>(text.size() - pos), &cp);
    if (n < 0) throw std::invalid_argument("invalid UTF-8 in spacing input");
    return {cp, static_cast<size_t>(n)};
}
bool whitespace(utf8proc_int32_t cp) {
    const auto category = utf8proc_category(cp);
    return (cp >= 9 && cp <= 13) || cp == 0x20 || cp == 0x85 ||
        category == UTF8PROC_CATEGORY_ZS || category == UTF8PROC_CATEGORY_ZL || category == UTF8PROC_CATEGORY_ZP;
}
}  // namespace

TokenClass classify_codepoint(uint32_t codepoint) {
    const auto cp = static_cast<utf8proc_int32_t>(codepoint);
    if ((cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x4e00 && cp <= 0x9fff) ||
        (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x20000 && cp <= 0x323af)) return TokenClass::Han;
    if ((cp >= 0x3040 && cp <= 0x30ff) || (cp >= 0x31f0 && cp <= 0x31ff)) return TokenClass::Kana;
    if ((cp >= 0x1100 && cp <= 0x11ff) || (cp >= 0x3130 && cp <= 0x318f) ||
        (cp >= 0xac00 && cp <= 0xd7af)) return TokenClass::Hangul;
    if (std::u32string_view(U"，。！？；：、").find(static_cast<char32_t>(cp)) != std::u32string_view::npos) return TokenClass::CjkPunctuation;
    const auto category = utf8proc_category(cp);
    if (category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO) return TokenClass::Word;
    if (category >= UTF8PROC_CATEGORY_ND && category <= UTF8PROC_CATEGORY_NO) return TokenClass::Number;
    if (category == UTF8PROC_CATEGORY_PS || category == UTF8PROC_CATEGORY_PI) return TokenClass::Opening;
    if (category == UTF8PROC_CATEGORY_PE || category == UTF8PROC_CATEGORY_PF) return TokenClass::Closing;
    if (category == UTF8PROC_CATEGORY_PC) return TokenClass::Connector;
    if (category == UTF8PROC_CATEGORY_PD) return TokenClass::Dash;
    if (category >= UTF8PROC_CATEGORY_PC && category <= UTF8PROC_CATEGORY_PO) return TokenClass::Punctuation;
    return TokenClass::Other;
}
namespace {
bool matches(const std::vector<TokenClass> & classes, TokenClass actual) {
    return std::find(classes.begin(), classes.end(), TokenClass::Any) != classes.end() ||
        std::find(classes.begin(), classes.end(), actual) != classes.end();
}
}

Spacing::Spacing(std::vector<SpacingRule> rules, std::u32string word_connectors,
    std::vector<std::pair<std::string, TokenClass>> protected_classes)
    : rules_(std::move(rules)), connectors_(std::move(word_connectors)), protected_classes_(std::move(protected_classes)) {
    std::set<std::string> names;
    for (const auto & rule : rules_) {
        if (rule.name.empty() || !names.insert(rule.name).second || rule.left.empty() || rule.right.empty())
            throw std::invalid_argument("spacing rules require unique names and nonempty token classes");
        for (size_t pos = 0; pos < rule.separator.size();) {
            const auto cp = decode(rule.separator, pos);
            if (!whitespace(cp.value)) throw std::invalid_argument("spacing separator must contain only whitespace");
            pos += cp.width;
        }
    }
    names.clear();
    for (const auto & entry : protected_classes_) {
        if (entry.first.empty() || !names.insert(entry.first).second || entry.second == TokenClass::Any)
            throw std::invalid_argument("invalid protected spacing classification");
    }
}

std::string Spacing::format(const std::vector<SpacingPiece> & pieces, RuleSelection selection) const {
    std::string out;
    std::string gap;
    std::optional<TokenClass> previous;
    const auto append = [&](std::string_view text, TokenClass type) {
        std::string_view separator = gap;
        if (previous) {
            for (const auto & rule : rules_) {
                if (rule.basis == RuleBasis::ContextHeuristic && selection == RuleSelection::ExplicitOnly) continue;
                if (matches(rule.left, *previous) && matches(rule.right, type)) { separator = rule.separator; break; }
            }
        }
        out += separator;
        out += text;
        gap.clear();
        previous = type;
    };
    for (const auto & piece : pieces) {
        if (piece.text.empty()) continue;
        if (!piece.protection.empty()) {
            // Validate opaque bytes too; protection is not an invalid-UTF8 escape.
            for (size_t pos = 0; pos < piece.text.size();) pos += decode(piece.text, pos).width;
            auto type = TokenClass::Protected;
            for (const auto & entry : protected_classes_) if (entry.first == piece.protection) type = entry.second;
            append(piece.text, type);
            continue;
        }
        for (size_t pos = 0; pos < piece.text.size();) {
            auto cp = decode(piece.text, pos);
            if (whitespace(cp.value)) { gap.append(piece.text.substr(pos, cp.width)); pos += cp.width; continue; }
            const size_t begin = pos;
            auto type = classify_codepoint(static_cast<uint32_t>(cp.value));
            pos += cp.width;
            if (type == TokenClass::Word || type == TokenClass::Number) {
                while (pos < piece.text.size()) {
                    cp = decode(piece.text, pos);
                    const auto next = classify_codepoint(static_cast<uint32_t>(cp.value));
                    const auto category = utf8proc_category(cp.value);
                    const bool mark = category == UTF8PROC_CATEGORY_MN || category == UTF8PROC_CATEGORY_MC || category == UTF8PROC_CATEGORY_ME;
                    if (next != TokenClass::Word && next != TokenClass::Number && !mark && connectors_.find(static_cast<char32_t>(cp.value)) == std::u32string::npos) break;
                    if (next == TokenClass::Word) type = TokenClass::Word;
                    pos += cp.width;
                }
            }
            append(piece.text.substr(begin, pos - begin), type);
        }
    }
    out += gap;
    return out;
}
}  // namespace engine::text::normalization
