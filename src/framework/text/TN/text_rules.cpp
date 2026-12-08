#include "engine/framework/text/TN/text_rules.h"
#include "engine/framework/io/text.h"

#include <utf8proc.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <stdexcept>

namespace engine::text::normalization {
namespace {
struct Character { uint32_t value; size_t width; };
Character character(std::string_view text, size_t pos) {
    utf8proc_int32_t cp = 0;
    const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + pos),
        static_cast<utf8proc_ssize_t>(text.size() - pos), &cp);
    if (n < 0) throw std::invalid_argument("invalid UTF-8 in text normalization rule");
    return {static_cast<uint32_t>(cp), static_cast<size_t>(n)};
}
std::string encoded(uint32_t cp) {
    utf8proc_uint8_t bytes[4];
    const auto count = utf8proc_encode_char(static_cast<utf8proc_int32_t>(cp), bytes);
    return std::string(reinterpret_cast<const char *>(bytes), static_cast<size_t>(count));
}
bool alpha(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
bool upper(char c) { return c >= 'A' && c <= 'Z'; }
}  // namespace

Rule ascii_transliteration_rule(std::string name, int priority, AsciiTransliteration options) {
    return {std::move(name), priority, [options = std::move(options)](const Context & context) -> std::optional<Match> {
        const auto source = character(context.text, context.offset);
        const auto override = options.overrides.find(source.value);
        if (override != options.overrides.end()) return Match{source.width, Expansion{override->second}};
        if (source.value < 128) return std::nullopt;
        utf8proc_uint8_t * raw = nullptr;
        const auto count = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t *>(context.text.data() + context.offset),
            static_cast<utf8proc_ssize_t>(source.width), &raw,
            static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPAT | UTF8PROC_DECOMPOSE));
        const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> owner(raw, &std::free);
        if (count < 0) throw std::runtime_error(utf8proc_errmsg(count));
        const std::string_view decomposed(reinterpret_cast<const char *>(raw), static_cast<size_t>(count));
        std::string ascii;
        bool unmapped = false;
        for (size_t pos = 0; pos < decomposed.size();) {
            const auto cp = character(decomposed, pos);
            const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(cp.value));
            if (cp.value < 128) ascii += static_cast<char>(cp.value);
            else if (category != UTF8PROC_CATEGORY_MN && category != UTF8PROC_CATEGORY_MC && category != UTF8PROC_CATEGORY_ME) unmapped = true;
            pos += cp.width;
        }
        // Do not erase a detached combining mark from a non-Latin word when
        // the caller requested preservation of unmapped characters.
        const auto category = utf8proc_category(static_cast<utf8proc_int32_t>(source.value));
        if (category == UTF8PROC_CATEGORY_MN || category == UTF8PROC_CATEGORY_MC || category == UTF8PROC_CATEGORY_ME) {
            if (context.offset == 0 || !alpha(context.text[context.offset - 1])) unmapped = true;
        }
        if (unmapped) {
            if (options.unmapped == UnmappedCharacter::Preserve) return std::nullopt;
            if (options.unmapped == UnmappedCharacter::Error) throw std::invalid_argument("no ASCII transliteration for codepoint " + std::to_string(source.value));
        }
        return Match{source.width, Expansion{std::move(ascii)}};
    }};
}

Rule pictograph_rule(std::string name, int priority, std::string replacement) {
    return {std::move(name), priority, [replacement = std::move(replacement)](const Context & context) -> std::optional<Match> {
        auto previous = character(context.text, context.offset);
        const auto * property = utf8proc_get_property(static_cast<utf8proc_int32_t>(previous.value));
        if (property->category == UTF8PROC_CATEGORY_CN) return std::nullopt;
        const auto bound = property->boundclass;
        if (bound != UTF8PROC_BOUNDCLASS_EXTENDED_PICTOGRAPHIC && bound != UTF8PROC_BOUNDCLASS_E_ZWG &&
            bound != UTF8PROC_BOUNDCLASS_REGIONAL_INDICATOR) return std::nullopt;
        size_t end = context.offset + previous.width;
        utf8proc_int32_t state = 0;
        while (end < context.text.size()) {
            const auto next = character(context.text, end);
            if (utf8proc_grapheme_break_stateful(static_cast<utf8proc_int32_t>(previous.value),
                static_cast<utf8proc_int32_t>(next.value), &state)) break;
            end += next.width;
            previous = next;
        }
        return Match{end - context.offset, Expansion{replacement}};
    }};
}

Rule sentence_lines_rule(std::string name, int priority, TerminalPunctuation ending, LineTermination termination, std::string separator) {
    if (ending.append.empty()) throw std::invalid_argument("sentence-line ending cannot be empty");
    return {std::move(name), priority, [ending = std::move(ending), termination, separator = std::move(separator)](const Context & context) -> std::optional<Match> {
        if (context.offset != 0 && context.text[context.offset - 1] != '\n') return std::nullopt;
        size_t end = context.offset;
        while (end < context.text.size()) {
            const size_t protected_size = context.protected_length ? (*context.protected_length)(end) : 0;
            if (protected_size) { end += protected_size; continue; }
            if (context.text[end] == '\n') break;
            end += character(context.text, end).width;
        }
        const auto newline = end == context.text.size() ? std::string_view::npos : end;
        auto line = engine::io::trim_ascii_whitespace(std::string(context.text.substr(context.offset, end - context.offset)));
        if (!line.empty()) {
            const bool complete = std::any_of(ending.accepted.begin(), ending.accepted.end(), [&](const std::string & mark) {
                return line.size() >= mark.size() && line.compare(line.size() - mark.size(), mark.size(), mark) == 0;
            });
            size_t next = end;
            while (next < context.text.size() && (context.text[next] == ' ' || context.text[next] == '\t' || context.text[next] == '\r' || context.text[next] == '\n')) ++next;
            const bool following = next < context.text.size();
            if (!complete && (termination == LineTermination::EveryLine || following)) line += ending.append;
            if (following) line += separator;
        }
        return Match{end - context.offset + (newline == std::string_view::npos ? 0 : 1), Expansion{std::move(line)}};
    }, RulePhase::Structure, RuleBasis::ExplicitSyntax, 1};
}

Rule outer_delimiters_rule(std::string name, int priority,
    std::vector<std::pair<std::string, std::string>> delimiters) {
    if (delimiters.empty()) throw std::invalid_argument("outer delimiters require at least one pair");
    struct Wrapper { std::string opening; std::string closing; Recognizer recognize; };
    std::vector<Wrapper> wrappers;
    for (const auto & pair : delimiters) {
        for (const auto & existing : wrappers)
            if (existing.opening == pair.first) throw std::invalid_argument("outer delimiters require unique openings");
        auto parser = delimited_rule("outer.syntax", pair.first, pair.second);
        wrappers.push_back({pair.first, pair.second, parser.bind(UnicodeForm::Preserve)});
    }
    return {std::move(name), priority, [wrappers = std::move(wrappers)](const Context & context) -> std::optional<Match> {
        if (context.offset != 0 || context.scope != TextScope::Input) return std::nullopt;
        auto remaining = context.text;
        bool removed = false;
        while (!remaining.empty()) {
            bool matched = false;
            for (const auto & wrapper : wrappers) {
                const auto span = wrapper.recognize({remaining, 0});
                if (!span || span->length != remaining.size()) continue;
                remaining.remove_prefix(wrapper.opening.size());
                remaining.remove_suffix(wrapper.closing.size());
                removed = matched = true;
                break;
            }
            if (!matched) break;
        }
        if (!removed) return std::nullopt;
        return Match{context.text.size(), Expansion{std::string(remaining)}};
    }, RulePhase::Prepare};
}

Rule label_sequence_rule(std::string name, int priority, std::vector<LabelDelimiter> delimiters,
    std::vector<std::string> preceding_endings) {
    for (const auto & pair : delimiters) if (pair.opening.empty() || pair.closing.empty()) throw std::invalid_argument("empty label delimiter");
    return {std::move(name), priority, [delimiters = std::move(delimiters), preceding_endings = std::move(preceding_endings)](const Context & context) -> std::optional<Match> {
        size_t before = context.offset;
        while (before > 0 && (context.text[before - 1] == ' ' || context.text[before - 1] == '\t')) --before;
        bool boundary = before == 0;
        for (const auto & mark : preceding_endings) {
            if (!mark.empty() && before >= mark.size() && context.text.substr(before - mark.size(), mark.size()) == mark) boundary = true;
        }
        if (!boundary) return std::nullopt;
        size_t pos = context.offset;
        std::string out;
        while (pos < context.text.size()) {
            const auto pair = std::find_if(delimiters.begin(), delimiters.end(), [&](const LabelDelimiter & p) { return context.text.substr(pos, p.opening.size()) == p.opening; });
            if (pair == delimiters.end()) break;
            const size_t begin = pos + pair->opening.size();
            const auto end = context.text.find(pair->closing, begin);
            if (end == std::string_view::npos) break;
            out += context.text.substr(begin, end - begin);
            out += pair->ending;
            pos = end + pair->closing.size();
        }
        if (pos == context.offset) return std::nullopt;
        return Match{pos - context.offset, Expansion{std::move(out)}};
    }, RulePhase::Recognize, RuleBasis::ContextHeuristic};
}

Rule markdown_link_rule(std::string name, int priority, LinkReading reading) {
    return {std::move(name), priority, [reading](const Context & context) -> std::optional<Match> {
        if (context.protected_length && (*context.protected_length)(context.offset)) return std::nullopt;
        const auto text = context.text;
        if (text[context.offset] != '[') return std::nullopt;
        if (context.offset > 0 && (text[context.offset - 1] == '!' || text[context.offset - 1] == '\\')) return std::nullopt;
        size_t pos = context.offset + 1;
        size_t depth = 1;
        const size_t label_begin = pos;
        while (pos < text.size() && depth != 0) {
            if (text[pos] == '\\' && pos + 1 < text.size()) { pos += 2; continue; }
            if (text[pos] == '[') ++depth;
            if (text[pos] == ']') --depth;
            if (depth != 0) ++pos;
        }
        if (depth != 0 || pos + 1 >= text.size() || text[pos + 1] != '(') return std::nullopt;
        const auto label = text.substr(label_begin, pos - label_begin);
        pos += 2;
        const size_t target_begin = pos;
        depth = 1;
        while (pos < text.size() && depth != 0) {
            if (text[pos] == '\\' && pos + 1 < text.size()) { pos += 2; continue; }
            if (text[pos] == '(') ++depth;
            if (text[pos] == ')') --depth;
            if (depth != 0) ++pos;
        }
        if (depth != 0) return std::nullopt;
        const auto target = text.substr(target_begin, pos - target_begin);
        // This grammar deliberately excludes optional Markdown titles and
        // whitespace-bearing destinations rather than guessing their meaning.
        if (target.find_first_of(" \t\r\n") != std::string_view::npos) return std::nullopt;
        std::string output;
        if (reading != LinkReading::Target) output = label;
        if (reading != LinkReading::Label) {
            if (!output.empty() && !target.empty()) output += ' ';
            output += target;
        }
        return Match{pos + 1 - context.offset, Expansion{std::move(output)}};
    }, RulePhase::Structure};
}

Rule uppercase_spelling_rule(std::string name, int priority, Lexicon alphabet, size_t minimum) {
    if (minimum == 0 || alphabet.empty()) throw std::invalid_argument("uppercase spelling requires an alphabet and positive minimum");
    std::map<uint32_t, std::string> readings;
    for (const auto & entry : alphabet) {
        if (entry.first.empty() || entry.second.empty()) throw std::invalid_argument("empty alphabet entry");
        const auto cp = character(entry.first, 0);
        if (cp.width != entry.first.size() || utf8proc_category(static_cast<utf8proc_int32_t>(cp.value)) != UTF8PROC_CATEGORY_LU ||
            !readings.emplace(cp.value, entry.second).second) throw std::invalid_argument("alphabet keys must be unique uppercase codepoints");
    }
    return {std::move(name), priority, [readings = std::move(readings), minimum](const Context & context) -> std::optional<Match> {
        if (!word_boundary_before(context.text, context.offset)) return std::nullopt;
        size_t pos = context.offset;
        size_t count = 0;
        std::string out;
        while (pos < context.text.size()) {
            const auto cp = character(context.text, pos);
            if (utf8proc_category(static_cast<utf8proc_int32_t>(cp.value)) != UTF8PROC_CATEGORY_LU) break;
            const auto reading = readings.find(cp.value);
            if (reading == readings.end()) return std::nullopt;
            if (!out.empty()) out += ' ';
            out += reading->second;
            pos += cp.width;
            ++count;
        }
        if (count < minimum || !word_boundary_after(context.text, pos)) return std::nullopt;
        return Match{pos - context.offset, Expansion{std::move(out)}};
    }, RulePhase::Recognize, RuleBasis::ContextHeuristic};
}

Rule capital_words_rule(std::string name, int priority, CapitalGroups groups) {
    return {std::move(name), priority, [groups](const Context & context) -> std::optional<Match> {
        if (!upper(context.text[context.offset]) || !word_boundary_before(context.text, context.offset)) return std::nullopt;
        size_t end = context.offset;
        while (end < context.text.size() && alpha(context.text[end])) ++end;
        if (!word_boundary_after(context.text, end)) return std::nullopt;
        const auto word = context.text.substr(context.offset, end - context.offset);
        if (std::all_of(word.begin(), word.end(), upper)) return std::nullopt;
        std::vector<size_t> starts{0};
        for (size_t i = 1; i < word.size(); ++i) {
            if (!upper(word[i])) continue;
            if (groups == CapitalGroups::SplitWithinWords || !upper(word[i - 1]) || (i + 1 < word.size() && !upper(word[i + 1]))) starts.push_back(i);
        }
        if (starts.size() == 1) return std::nullopt;
        starts.push_back(word.size());
        std::string out;
        for (size_t i = 0; i + 1 < starts.size(); ++i) { if (!out.empty()) out += ' '; out += word.substr(starts[i], starts[i + 1] - starts[i]); }
        return Match{end - context.offset, Expansion{std::move(out)}};
    }, RulePhase::Recognize, RuleBasis::ContextHeuristic};
}

Rule punctuation_rule(std::string name, int priority, PunctuationRuns options) {
    if (options.precedence.empty()) throw std::invalid_argument("punctuation run requires precedence characters");
    for (const auto & keep : options.preserved) if (keep.minimum == 0 || options.precedence.find(keep.mark) == std::u32string::npos) throw std::invalid_argument("invalid preserved punctuation run");
    return {std::move(name), priority, [options = std::move(options)](const Context & context) -> std::optional<Match> {
        size_t pos = context.offset;
        while (pos < context.text.size() && (context.text[pos] == ' ' || context.text[pos] == '\t' || context.text[pos] == '\r' || context.text[pos] == '\n')) ++pos;
        if (pos == context.text.size() || options.precedence.find(static_cast<char32_t>(character(context.text, pos).value)) == std::u32string::npos) return std::nullopt;
        std::u32string run;
        size_t end = pos;
        while (pos < context.text.size()) {
            const auto cp = character(context.text, pos);
            if (options.precedence.find(static_cast<char32_t>(cp.value)) != std::u32string::npos) {
                run += static_cast<char32_t>(cp.value);
                pos += cp.width;
                end = pos;
            } else if (cp.value == ' ' || cp.value == '\t' || cp.value == '\r' || cp.value == '\n') pos += cp.width;
            else break;
        }
        std::string out;
        std::optional<size_t> strongest;
        const auto flush = [&] { if (strongest) { out += encoded(static_cast<uint32_t>(options.precedence[*strongest])); strongest.reset(); } };
        for (size_t i = 0; i < run.size();) {
            size_t count = 1;
            while (i + count < run.size() && run[i + count] == run[i]) ++count;
            const auto preserved = std::find_if(options.preserved.begin(), options.preserved.end(), [&](const PreservedPunctuationRun & keep) { return keep.mark == run[i] && count >= keep.minimum; });
            if (preserved != options.preserved.end()) { flush(); out += preserved->replacement; }
            else {
                const auto rank = options.precedence.find(run[i]);
                if (!strongest || rank > *strongest) strongest = rank;
            }
            i += count;
        }
        flush();
        return Match{end - context.offset, Expansion{std::move(out)}};
    }};
}

}  // namespace engine::text::normalization
