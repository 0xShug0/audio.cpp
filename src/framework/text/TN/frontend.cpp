#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/TN/layout.h"

#include <utf8proc.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <set>
#include <stdexcept>
#include <utility>

namespace engine::text::normalization {

Rule::Rule(std::string name, int priority, Recognizer matcher, RulePhase phase, RuleBasis basis, size_t pass)
    : Rule(std::move(name), priority,
        std::function<Recognizer(UnicodeForm)>{[matcher = std::move(matcher)](UnicodeForm) { return matcher; }},
        phase, basis, pass) {}

Rule::Rule(std::string name, int priority, std::function<Recognizer(UnicodeForm)> binding,
    RulePhase phase, RuleBasis basis, size_t pass)
    : name(std::move(name)), priority(priority), bind(std::move(binding)), phase(phase), basis(basis), pass(pass) {}

std::string normalize_unicode(std::string_view text, UnicodeForm form) {
    utf8proc_option_t flags = UTF8PROC_STABLE;
    if (form == UnicodeForm::NFC) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_COMPOSE);
    if (form == UnicodeForm::NFD) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_DECOMPOSE);
    if (form == UnicodeForm::NFKC) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_COMPOSE | UTF8PROC_COMPAT);
    if (form == UnicodeForm::NFKD) flags = static_cast<utf8proc_option_t>(flags | UTF8PROC_DECOMPOSE | UTF8PROC_COMPAT);
    utf8proc_uint8_t * raw = nullptr;
    const auto count = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t *>(text.data()),
        static_cast<utf8proc_ssize_t>(text.size()), &raw, flags);
    const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> owner(raw, &std::free);
    if (count < 0) throw std::invalid_argument("text normalization: " + std::string(utf8proc_errmsg(count)));
    return std::string(reinterpret_cast<const char *>(raw), static_cast<size_t>(count));
}

namespace {

size_t width(std::string_view text, size_t offset) {
    utf8proc_int32_t cp = 0;
    const auto count = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + offset),
        static_cast<utf8proc_ssize_t>(text.size() - offset), &cp);
    if (count < 0) throw std::invalid_argument("text normalization: invalid UTF-8 at byte " + std::to_string(offset));
    return static_cast<size_t>(count);
}

bool boundary(std::string_view text, size_t offset) {
    return offset == text.size() || (static_cast<unsigned char>(text[offset]) & 0xc0U) != 0x80U;
}

std::string prepare(std::string_view text, const Options & options) {
    const auto mapped = normalize_unicode(text, options.unicode);
    std::string result;
    for (size_t i = 0; i < mapped.size();) {
        utf8proc_int32_t cp = 0;
        const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(mapped.data() + i), static_cast<utf8proc_ssize_t>(mapped.size() - i), &cp);
        if (options.letter_case == LetterCase::Lower) cp = utf8proc_tolower(cp);
        if (options.letter_case == LetterCase::Upper) cp = utf8proc_toupper(cp);
        utf8proc_uint8_t bytes[4];
        const auto encoded = utf8proc_encode_char(cp, bytes);
        result.append(reinterpret_cast<const char *>(bytes), static_cast<size_t>(encoded));
        i += static_cast<size_t>(n);
    }
    return result;
}

struct Winner { const Rule * rule; Match match; };
std::optional<Winner> choose(const Language & language, const std::vector<Recognizer> & matchers, RulePhase phase, const Context & context, RuleSelection selection, size_t pass = 0) {
    std::optional<Winner> winner;
    for (size_t i = 0; i < language.rules.size(); ++i) {
        const auto & rule = language.rules[i];
        if (rule.phase != phase || rule.pass != pass || (rule.basis == RuleBasis::ContextHeuristic && selection == RuleSelection::ExplicitOnly)) continue;
        if (winner && rule.priority < winner->rule->priority) break;
        auto match = matchers[i](context);
        if (!match) continue;
        if (match->length == 0 || match->length > context.text.size() - context.offset ||
            !boundary(context.text, context.offset + match->length)) {
            throw std::logic_error("text normalization rule '" + rule.name + "' returned an invalid span");
        }
        if ((phase == RulePhase::Protect || phase == RulePhase::ProtectPrepared) && !std::holds_alternative<Protected>(match->value)) {
            throw std::logic_error("text normalization protection rule '" + rule.name + "' must return Protected");
        }
        if (phase == RulePhase::Recognize && std::holds_alternative<Protected>(match->value)) {
            throw std::logic_error("text normalization rule '" + rule.name + "' must use the protection phase");
        }
        if ((phase == RulePhase::Structure || phase == RulePhase::Prepare || phase == RulePhase::Format) && !std::holds_alternative<Expansion>(match->value)) {
            throw std::logic_error("text normalization rewrite rule '" + rule.name + "' must return Expansion");
        }
        if (!winner || rule.priority > winner->rule->priority || match->length > winner->match.length) {
            winner = Winner{&rule, std::move(*match)};
        }
    }
    return winner;
}

std::string rewrite(std::string_view text, const Language & language, const std::vector<Recognizer> & matchers, RulePhase phase, RuleSelection selection, TextScope scope = TextScope::Input) {
    std::set<size_t> passes;
    for (const auto & rule : language.rules) {
        if (rule.phase == phase && (rule.basis != RuleBasis::ContextHeuristic || selection == RuleSelection::IncludeHeuristics)) passes.insert(rule.pass);
    }
    std::string input(text);
    for (const auto pass : passes) {
        std::string out;
        std::function<size_t(size_t)> protected_length;
        if (phase == RulePhase::Structure) protected_length = [&](size_t pos) {
            const auto match = choose(language, matchers, RulePhase::Protect, {input, pos, 0, selection}, selection);
            return match ? match->match.length : size_t{0};
        };
        for (size_t pos = 0; pos < input.size();) {
            const auto n = width(input, pos);
            const auto match = choose(language, matchers, phase,
                {input, pos, 0, selection, scope, phase == RulePhase::Structure ? &protected_length : nullptr}, selection, pass);
            if (match) {
                out += std::get<Expansion>(match->match.value).text;
                pos += match->match.length;
            } else {
                const size_t length = phase == RulePhase::Structure ? protected_length(pos) : 0;
                out.append(input, pos, length ? length : n);
                pos += length ? length : n;
            }
        }
        for (size_t pos = 0; pos < out.size();) pos += width(out, pos);
        input = std::move(out);
    }
    return input;
}

bool space(utf8proc_int32_t cp) {
    const auto category = utf8proc_category(cp);
    return (cp >= 9 && cp <= 13) || (cp >= 0x1c && cp <= 0x20) || cp == 0x85 ||
        category == UTF8PROC_CATEGORY_ZS || category == UTF8PROC_CATEGORY_ZL || category == UTF8PROC_CATEGORY_ZP;
}

}  // namespace

std::string Result::text() const { return output; }

Frontend::Frontend(Language language, Options options) : language_(std::move(language)), options_(options) {
    if (language_.tag.empty()) throw std::invalid_argument("text normalization requires a language tag");
    if (options_.terminal) {
        if (options_.terminal->append.empty()) throw std::invalid_argument("text normalization terminal punctuation cannot be empty");
        for (const auto & mark : options_.terminal->accepted) {
            if (mark.empty()) throw std::invalid_argument("text normalization accepted ending cannot be empty");
        }
    }
    std::set<std::string> names;
    for (const auto & rule : language_.rules) {
        if ((rule.phase == RulePhase::Protect || rule.phase == RulePhase::ProtectPrepared || rule.phase == RulePhase::Recognize) && rule.pass != 0) {
            throw std::invalid_argument("text normalization protection and recognition cannot have multiple passes");
        }
        if (rule.name.empty() || !rule.bind || !names.insert(rule.name).second) {
            throw std::invalid_argument("text normalization requires uniquely named, callable rules");
        }
    }
    std::stable_sort(language_.rules.begin(), language_.rules.end(), [](const Rule & a, const Rule & b) {
        return a.priority > b.priority;
    });
    matchers_.reserve(language_.rules.size());
    for (const auto & rule : language_.rules) {
        const auto form = rule.phase == RulePhase::Recognize || rule.phase == RulePhase::Format ||
            rule.phase == RulePhase::ProtectPrepared ? options_.unicode : UnicodeForm::Preserve;
        auto matcher = rule.bind(form);
        if (!matcher) throw std::invalid_argument("text normalization rule binding returned an empty matcher: " + rule.name);
        matchers_.push_back(std::move(matcher));
    }
}

Frontend::Frontend(Profile profile) : Frontend(std::move(profile.language), std::move(profile.options)) {}

Result Frontend::analyze(std::string_view text) const {
    struct Segment { size_t begin; size_t end; std::string protection; RulePhase phase = RulePhase::Protect; };
    Result result;
    std::string structured;
    if (std::any_of(language_.rules.begin(), language_.rules.end(), [](const Rule & rule) { return rule.phase == RulePhase::Structure; })) {
        structured = rewrite(text, language_, matchers_, RulePhase::Structure, options_.rules);
        text = structured;
    }
    std::vector<Segment> segments;
    size_t plain_begin = 0;
    const auto add_plain = [&](size_t end) {
        if (end == plain_begin) return;
        auto input_options = options_;
        input_options.letter_case = LetterCase::Preserve;
        auto prepared = prepare(rewrite(text.substr(plain_begin, end - plain_begin), language_, matchers_, RulePhase::Prepare, options_.rules,
            plain_begin == 0 && end == text.size() ? TextScope::Input : TextScope::Segment), input_options);
        const size_t begin = result.prepared_text.size();
        result.prepared_text += prepared;
        segments.push_back({begin, result.prepared_text.size(), {}});
    };
    for (size_t pos = 0; pos < text.size();) {
        // Validate even protected content; malformed text is never hidden by a rule.
        const size_t n = width(text, pos);
        auto match = choose(language_, matchers_, RulePhase::Protect, {text, pos, 0, options_.rules}, options_.rules);
        if (!match) { pos += n; continue; }
        add_plain(pos);
        const auto source = text.substr(pos, match->match.length);
        for (size_t i = 0; i < source.size();) i += width(source, i);
        if (std::get<Protected>(match->match.value).text != source) {
            throw std::logic_error("text normalization protection must preserve the source bytes");
        }
        const size_t begin = result.prepared_text.size();
        result.prepared_text += source;
        segments.push_back({begin, result.prepared_text.size(), match->rule->name});
        pos += match->match.length;
        plain_begin = pos;
    }
    add_plain(text.size());

    if (std::any_of(language_.rules.begin(), language_.rules.end(), [](const Rule & rule) { return rule.phase == RulePhase::ProtectPrepared; })) {
        std::vector<Segment> guarded;
        for (const auto & segment : segments) {
            if (!segment.protection.empty()) { guarded.push_back(segment); continue; }
            const std::string_view input(result.prepared_text.data(), segment.end);
            size_t begin = segment.begin;
            for (size_t pos = segment.begin; pos < segment.end;) {
                auto match = choose(language_, matchers_, RulePhase::ProtectPrepared, {input, pos, 0, options_.rules}, options_.rules);
                if (!match) { pos += width(input, pos); continue; }
                if (std::get<Protected>(match->match.value).text != input.substr(pos, match->match.length))
                    throw std::logic_error("prepared-text protection must preserve prepared bytes");
                if (begin < pos) guarded.push_back({begin, pos, {}});
                guarded.push_back({pos, pos + match->match.length, match->rule->name, RulePhase::ProtectPrepared});
                pos += match->match.length;
                begin = pos;
            }
            if (begin < segment.end) guarded.push_back({begin, segment.end, {}});
        }
        segments = std::move(guarded);
    }

    for (const auto & segment : segments) {
        if (!segment.protection.empty()) {
            result.spans.push_back({segment.begin, segment.end, segment.protection,
                result.prepared_text.substr(segment.begin, segment.end - segment.begin), segment.phase});
            continue;
        }
        const std::string_view prepared(result.prepared_text.data(), segment.end);
        for (size_t pos = segment.begin; pos < segment.end;) {
            const Context context{prepared, pos, 0, options_.rules};
            auto match = choose(language_, matchers_, RulePhase::Recognize, context, options_.rules);
            if (match) {
                std::string spoken;
                if (const auto * expansion = std::get_if<Expansion>(&match->match.value)) spoken = expansion->text;
                else {
                    if (!language_.verbalize) throw std::logic_error("text normalization language '" + language_.tag + "' has no semantic verbalizer");
                    spoken = language_.verbalize(match->match.value, {prepared, pos, match->match.length, options_.rules});
                }
                // A language/provider emitting invalid UTF-8 is a contract failure.
                for (size_t i = 0; i < spoken.size();) i += width(spoken, i);
                result.spans.push_back({pos, pos + match->match.length, match->rule->name, std::move(spoken)});
                pos += match->match.length;
            } else {
                const auto n = width(prepared, pos);
                if (!result.spans.empty() && result.spans.back().rule.empty() && result.spans.back().end == pos) {
                    result.spans.back().end += n;
                    result.spans.back().text.append(prepared, pos, n);
                } else {
                    result.spans.push_back({pos, pos + n, {}, std::string(prepared.substr(pos, n))});
                }
                pos += n;
            }
        }
    }

    // Format contiguous unprotected output as a separate document stage. The
    // recognition trace stays intact, and annotations are never fed to layout
    // rules or Unicode/case transformations.
    std::vector<Span> formatted;
    std::string pending;
    size_t pending_begin = 0;
    size_t pending_end = 0;
    const auto flush = [&] {
        if (pending.empty()) return;
        formatted.push_back({pending_begin, pending_end, {}, rewrite(pending, language_, matchers_, RulePhase::Format, options_.rules,
            pending_begin == 0 && pending_end == result.prepared_text.size() ? TextScope::Input : TextScope::Segment)});
        pending.clear();
    };
    for (const auto & span : result.spans) {
        if ((span.phase == RulePhase::Protect || span.phase == RulePhase::ProtectPrepared)) { flush(); formatted.push_back(span); }
        else {
            if (pending.empty()) pending_begin = span.begin;
            pending += span.text;
            pending_end = span.end;
        }
    }
    flush();

    if (options_.letter_case != LetterCase::Preserve) {
        auto output_options = options_;
        output_options.unicode = UnicodeForm::Preserve;
        for (auto & span : formatted) {
            if (span.phase == RulePhase::Recognize) span.text = prepare(span.text, output_options);
        }
    }

    if (options_.whitespace == Whitespace::CollapseBreaks) {
        for (auto & span : formatted) {
            if (span.phase == RulePhase::Protect || span.phase == RulePhase::ProtectPrepared) continue;
            std::string out;
            size_t run_begin = 0;
            bool in_run = false;
            bool non_space = false;
            for (size_t pos = 0; pos < span.text.size();) {
                utf8proc_int32_t cp = 0;
                const auto count = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(span.text.data() + pos),
                    static_cast<utf8proc_ssize_t>(span.text.size() - pos), &cp);
                if (space(cp)) {
                    if (!in_run) run_begin = pos;
                    in_run = true;
                    non_space = non_space || cp != ' ';
                } else {
                    if (in_run) out += non_space ? " " : span.text.substr(run_begin, pos - run_begin);
                    in_run = non_space = false;
                    out.append(span.text, pos, static_cast<size_t>(count));
                }
                pos += static_cast<size_t>(count);
            }
            if (in_run) out += non_space ? " " : span.text.substr(run_begin);
            span.text = std::move(out);
        }
    } else if (options_.whitespace != Whitespace::Preserve) {
        bool at_start = true;
        bool pending_space = false;
        for (size_t span_index = 0; span_index < formatted.size(); ++span_index) {
            auto & span = formatted[span_index];
            if ((span.phase == RulePhase::Protect || span.phase == RulePhase::ProtectPrepared)) {
                if (pending_space && !at_start) formatted[span_index - 1].text += ' ';
                pending_space = false;
                at_start = false;
                continue;
            }
            std::string out;
            for (size_t i = 0; i < span.text.size();) {
                utf8proc_int32_t cp = 0;
                const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(span.text.data() + i),
                    static_cast<utf8proc_ssize_t>(span.text.size() - i), &cp);
                if (space(cp)) {
                    const bool line = cp == '\n' || cp == '\r' || cp == 0x2028 || cp == 0x2029;
                    if (options_.whitespace == Whitespace::PreserveLines && line) {
                        if (cp != '\n' || i == 0 || span.text[i - 1] != '\r') out += '\n';
                        at_start = true;
                        pending_space = false;
                    } else pending_space = !at_start;
                } else {
                    if (pending_space) out += ' ';
                    pending_space = false;
                    out.append(span.text, i, static_cast<size_t>(n));
                    at_start = false;
                }
                i += static_cast<size_t>(n);
            }
            span.text = std::move(out);
        }
    }
    if (options_.spacing) {
        std::vector<SpacingPiece> pieces;
        pieces.reserve(formatted.size());
        for (const auto & span : formatted) pieces.push_back({span.text, (span.phase == RulePhase::Protect || span.phase == RulePhase::ProtectPrepared) ? std::string_view(span.rule) : std::string_view{}});
        result.output = options_.spacing->format(pieces, options_.rules);
    } else {
        for (const auto & span : formatted) result.output += span.text;
    }
    if (options_.terminal) {
        const auto & terminal = *options_.terminal;
        const bool accepted = std::any_of(terminal.accepted.begin(), terminal.accepted.end(), [&](const std::string & mark) {
            return result.output.size() >= mark.size() && result.output.compare(result.output.size() - mark.size(), mark.size(), mark) == 0;
        });
        if (!accepted) result.output += terminal.append;
    }
    return result;
}

std::string Frontend::normalize(std::string_view text) const { return analyze(text).text(); }
const std::string & Frontend::language() const noexcept { return language_.tag; }

}  // namespace engine::text::normalization
