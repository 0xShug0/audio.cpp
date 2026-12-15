#if defined(__FreeBSD__)
#include <sys/types.h>
#undef minor
#undef major
#endif
#include "engine/framework/text/TN/rule_builders_internal.h"
#include "engine/framework/text/TN/rules.h"

#include <utf8proc.h>

#include <map>
#include <memory>
#include <stdexcept>
#include <utility>

namespace engine::text::normalization {
namespace {

struct Node {
    std::map<unsigned char, size_t> edges;
    std::optional<std::string> spoken;
};
struct LexiconData {
    std::vector<Node> nodes{1};
    WordBoundary boundary;
    CaseMatch letter_case;
    LexiconData(Lexicon entries, WordBoundary word_boundary, CaseMatch casing, UnicodeForm unicode);
};

std::pair<size_t, std::string> character(std::string_view text, size_t pos, CaseMatch letter_case) {
    auto byte = static_cast<unsigned char>(text[pos]);
    if (byte < 0x80) {
        if (letter_case == CaseMatch::Insensitive && byte >= 'A' && byte <= 'Z') byte += 'a' - 'A';
        return {1, std::string(1, static_cast<char>(byte))};
    }
    utf8proc_int32_t cp = 0;
    const auto count = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + pos),
        static_cast<utf8proc_ssize_t>(text.size() - pos), &cp);
    if (count < 0) throw std::invalid_argument("text normalization lexicon contains invalid UTF-8");
    if (letter_case == CaseMatch::Insensitive) cp = utf8proc_tolower(cp);
    utf8proc_uint8_t bytes[4];
    const auto size = utf8proc_encode_char(cp, bytes);
    return {static_cast<size_t>(count), std::string(reinterpret_cast<const char *>(bytes), static_cast<size_t>(size))};
}

LexiconData::LexiconData(Lexicon entries, WordBoundary word_boundary, CaseMatch casing, UnicodeForm unicode)
    : boundary(word_boundary), letter_case(casing) {
    for (auto & entry : entries) {
        entry.first = normalize_unicode(entry.first, unicode);
        if (entry.first.empty()) throw std::invalid_argument("text normalization lexicon cannot contain an empty spelling");
        size_t node = 0;
        for (size_t pos = 0; pos < entry.first.size();) {
            const auto cp = character(entry.first, pos, letter_case);
            for (const auto byte : cp.second) {
                auto edge = nodes[node].edges.find(static_cast<unsigned char>(byte));
                if (edge == nodes[node].edges.end()) {
                    const size_t next = nodes.size();
                    nodes[node].edges.emplace(static_cast<unsigned char>(byte), next);
                    nodes.emplace_back();
                    node = next;
                } else node = edge->second;
            }
            pos += cp.first;
        }
        if (nodes[node].spoken) throw std::invalid_argument("text normalization lexicon has duplicate case-normalized spelling: " + entry.first);
        nodes[node].spoken = std::move(entry.second);
    }
}

}  // namespace

Rule internal::lexicon_rule(std::string name, int priority, Lexicon entries, WordBoundary boundary, CaseMatch letter_case) {
    auto bind = [entries = std::move(entries), boundary, letter_case](UnicodeForm unicode) -> Recognizer {
        const auto immutable = std::make_shared<const LexiconData>(entries, boundary, letter_case, unicode);
        return [immutable](const Context & context) -> std::optional<Match> {
        const auto & data = *immutable;
        size_t node = 0;
        size_t pos = context.offset;
        if (pos == context.text.size()) return std::nullopt;
        auto first = static_cast<unsigned char>(context.text[pos]);
        if (first < 0x80 || data.letter_case == CaseMatch::Exact) {
            if (data.letter_case == CaseMatch::Insensitive && first >= 'A' && first <= 'Z') first += 'a' - 'A';
            const auto edge = data.nodes.front().edges.find(first);
            if (edge == data.nodes.front().edges.end()) return std::nullopt;
            node = edge->second;
            ++pos;
        }
        if ((data.boundary == WordBoundary::Before || data.boundary == WordBoundary::Both) && !word_boundary_before(context.text, context.offset)) return std::nullopt;
        std::optional<Match> longest;
        for (;;) {
            if (data.nodes[node].spoken && ((data.boundary != WordBoundary::After && data.boundary != WordBoundary::Both) || word_boundary_after(context.text, pos))) {
                longest = Match{pos - context.offset, Expansion{*data.nodes[node].spoken}};
            }
            if (pos == context.text.size()) break;
            if (data.letter_case == CaseMatch::Exact) {
                const auto edge = data.nodes[node].edges.find(static_cast<unsigned char>(context.text[pos]));
                if (edge == data.nodes[node].edges.end()) return longest;
                node = edge->second;
                ++pos;
            } else {
                const auto cp = character(context.text, pos, data.letter_case);
                for (const auto byte : cp.second) {
                    const auto edge = data.nodes[node].edges.find(static_cast<unsigned char>(byte));
                    if (edge == data.nodes[node].edges.end()) return longest;
                    node = edge->second;
                }
                pos += cp.first;
            }
        }
        return longest;
        };
    };
    return {std::move(name), priority, std::move(bind)};
}

Rule word_segmentation_rule(std::string name, int priority, Lexicon entries, CaseMatch letter_case, std::string separator) {
    auto bind = [entries = std::move(entries), letter_case, separator = std::move(separator)](UnicodeForm unicode) -> Recognizer {
        const auto data = std::make_shared<const LexiconData>(entries, WordBoundary::Both, letter_case, unicode);
        return [data, separator](const Context & context) -> std::optional<Match> {
        if (!word_boundary_before(context.text, context.offset)) return std::nullopt;
        size_t end = context.offset;
        std::vector<std::string> characters;
        while (end < context.text.size()) {
            utf8proc_int32_t cp = 0;
            const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(context.text.data() + end),
                static_cast<utf8proc_ssize_t>(context.text.size() - end), &cp);
            if (width < 0) throw std::invalid_argument("text normalization segmentation contains invalid UTF-8");
            const auto category = utf8proc_category(cp);
            if (!((category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO) ||
                category == UTF8PROC_CATEGORY_MN || category == UTF8PROC_CATEGORY_MC || category == UTF8PROC_CATEGORY_ME)) break;
            auto character_value = character(context.text, end, data->letter_case);
            characters.push_back(std::move(character_value.second));
            end += character_value.first;
        }
        if (characters.empty() || !word_boundary_after(context.text, end)) return std::nullopt;
        const auto size = characters.size();
        const auto missing = size + 1;
        std::vector<size_t> cost(size + 1, missing), next(size + 1);
        std::vector<const std::string *> spoken(size + 1, nullptr);
        cost[size] = 0;
        for (size_t begin = size; begin-- > 0;) {
            size_t node = 0;
            for (size_t pos = begin; pos < size; ++pos) {
                bool found = true;
                for (const auto byte : characters[pos]) {
                    const auto edge = data->nodes[node].edges.find(static_cast<unsigned char>(byte));
                    if (edge == data->nodes[node].edges.end()) { found = false; break; }
                    node = edge->second;
                }
                if (!found) break;
                if (data->nodes[node].spoken && cost[pos + 1] != missing && cost[pos + 1] + 1 < cost[begin]) {
                    cost[begin] = cost[pos + 1] + 1;
                    next[begin] = pos + 1;
                    spoken[begin] = &*data->nodes[node].spoken;
                }
            }
        }
        if (cost[0] == missing || cost[0] <= 1) return std::nullopt;
        std::string out;
        for (size_t pos = 0; pos < size; pos = next[pos]) {
            if (pos) out += separator;
            out += *spoken[pos];
        }
        return Match{end - context.offset, Expansion{std::move(out)}};
        };
    };
    return {std::move(name), priority, std::move(bind), RulePhase::Recognize, RuleBasis::ContextHeuristic};
}

}  // namespace engine::text::normalization
