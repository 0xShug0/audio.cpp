#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/TN/rules.h"
#include "engine/framework/text/TN/layout.h"

#include "../preparation_internal.h"

#include <utf8proc.h>

#include <algorithm>
#include <set>
#include <stdexcept>
#include <utility>

namespace engine::text::normalization {

Rule::Rule(std::string name, int priority, Recognizer matcher, RulePhase phase, RuleBasis basis)
    : Rule(std::move(name), priority,
        std::function<Recognizer(UnicodeForm)>{[matcher = std::move(matcher)](UnicodeForm) { return matcher; }},
        phase, basis) {}

Rule::Rule(std::string name, int priority, std::function<Recognizer(UnicodeForm)> binding,
    RulePhase phase, RuleBasis basis)
    : name(std::move(name)), priority(priority), bind(std::move(binding)), phase(phase), basis(basis) {}

namespace {

size_t width(std::string_view text, size_t offset) {
    if (static_cast<unsigned char>(text[offset]) < 0x80) return 1;
    utf8proc_int32_t cp = 0;
    const auto count = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + offset),
        static_cast<utf8proc_ssize_t>(text.size() - offset), &cp);
    if (count < 0) throw std::invalid_argument("text normalization: invalid UTF-8 at byte " + std::to_string(offset));
    return static_cast<size_t>(count);
}

bool boundary(std::string_view text, size_t offset) {
    return offset == text.size() || (static_cast<unsigned char>(text[offset]) & 0xc0U) != 0x80U;
}

std::string prepare_for_rules(std::string_view text, UnicodeForm form) {
    // Compatibility folding must not join a whole number to the numerator
    // of a following vulgar fraction: 1½ is 1 + 1/2, not 11/2.
    std::string numeric_input;
    if ((form == UnicodeForm::NFKC || form == UnicodeForm::NFKD) &&
        !std::all_of(text.begin(), text.end(), [](unsigned char cp) { return cp < 0x80; })) {
        bool integer = false, previous_digit = false;
        size_t copied = 0;
        for (size_t pos = 0; pos < text.size();) {
            utf8proc_int32_t cp = 0;
            const auto count = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + pos),
                static_cast<utf8proc_ssize_t>(text.size() - pos), &cp);
            if (count < 0) throw std::invalid_argument("text normalization: invalid UTF-8 at byte " + std::to_string(pos));
            const auto n = static_cast<size_t>(count);
            const auto category = utf8proc_category(cp);
            if (category == UTF8PROC_CATEGORY_ND) {
                if (!previous_digit) integer = word_boundary_before(text, pos);
            } else {
                if (integer && category == UTF8PROC_CATEGORY_NO && word_boundary_after(text, pos + n) &&
                    normalize_unicode(text.substr(pos, n), form).find("⁄") != std::string::npos) {
                    if (numeric_input.empty()) numeric_input.reserve(text.size());
                    numeric_input.append(text.substr(copied, pos - copied));
                    numeric_input += ' ';
                    copied = pos;
                }
                integer = false;
            }
            previous_digit = category == UTF8PROC_CATEGORY_ND;
            pos += n;
        }
        if (copied != 0) {
            numeric_input.append(text.substr(copied));
            text = numeric_input;
        }
    }
    return normalize_unicode(text, form);
}

using PhaseRules = std::array<std::vector<size_t>, static_cast<size_t>(RulePhase::Recognize) + 1>;
struct Winner { const Rule * rule; Match match; };
std::optional<Winner> choose(const Language & language, const std::vector<Recognizer> & matchers, const PhaseRules & phases, RulePhase phase, const Context & context) {
    std::optional<Winner> winner;
    for (const auto i : phases[static_cast<size_t>(phase)]) {
        const auto & rule = language.rules()[i];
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
        if (!winner || rule.priority > winner->rule->priority || match->length > winner->match.length) {
            winner = Winner{&rule, std::move(*match)};
        }
    }
    return winner;
}

}  // namespace

std::string Result::text() const { return output; }

Frontend::Frontend(Language language, Options options) : language_(std::move(language)), options_(options) {
    if (language_.tag.empty()) throw std::invalid_argument("text normalization requires a language tag");
    if (options_.terminal) options_.terminal->validate();
    std::set<std::string> names;
    for (const auto & rule : language_.rules_) {
        if (rule.name.empty() || !rule.bind || !names.insert(rule.name).second) {
            throw std::invalid_argument("text normalization requires uniquely named, callable rules");
        }
    }
    std::stable_sort(language_.rules_.begin(), language_.rules_.end(), [](const Rule & a, const Rule & b) {
        return a.priority > b.priority;
    });
    matchers_.reserve(language_.rules_.size());
    for (const auto & rule : language_.rules_) {
        const auto form = rule.phase != RulePhase::Protect ? options_.unicode : UnicodeForm::Preserve;
        auto matcher = rule.bind(form);
        if (!matcher) throw std::invalid_argument("text normalization rule binding returned an empty matcher: " + rule.name);
        const auto index = matchers_.size();
        matchers_.push_back(std::move(matcher));
        if (rule.basis != RuleBasis::ContextHeuristic || options_.rules == RuleSelection::IncludeHeuristics) {
            phase_rules_[static_cast<size_t>(rule.phase)].push_back(index);
        }
    }
}

Frontend::Frontend(Options options) : Frontend(Language{"und"}, std::move(options)) {}

Frontend::Frontend(Profile profile) : Frontend(std::move(profile.language), std::move(profile.options)) {}

std::string Frontend::process(std::string_view text, Result * analysis) const {
    struct Segment { size_t begin; size_t end; std::string_view protection; RulePhase phase = RulePhase::Protect; };
    std::string prepared_text;
    std::string output;
    std::vector<Segment> segments;
    size_t plain_begin = 0;
    const auto add_plain = [&](size_t end) {
        if (end == plain_begin) return;
        auto prepared = prepare_for_rules(text.substr(plain_begin, end - plain_begin), options_.unicode);
        const size_t begin = prepared_text.size();
        if (prepared_text.empty()) prepared_text = std::move(prepared);
        else prepared_text += prepared;
        segments.push_back({begin, prepared_text.size(), {}});
    };
    for (size_t pos = 0; !phase_rules_[static_cast<size_t>(RulePhase::Protect)].empty() && pos < text.size();) {
        // Validate even protected content; malformed text is never hidden by a rule.
        const size_t n = width(text, pos);
        auto match = choose(language_, matchers_, phase_rules_, RulePhase::Protect, {text, pos, 0, options_.rules});
        if (!match) { pos += n; continue; }
        add_plain(pos);
        const auto source = text.substr(pos, match->match.length);
        for (size_t i = 0; i < source.size();) i += width(source, i);
        if (std::get<Protected>(match->match.value).text != source) {
            throw std::logic_error("text normalization protection must preserve the source bytes");
        }
        const size_t begin = prepared_text.size();
        prepared_text += source;
        segments.push_back({begin, prepared_text.size(), match->rule->name});
        pos += match->match.length;
        plain_begin = pos;
    }
    add_plain(text.size());

    if (!phase_rules_[static_cast<size_t>(RulePhase::ProtectPrepared)].empty()) {
        std::vector<Segment> guarded;
        for (const auto & segment : segments) {
            if (!segment.protection.empty()) { guarded.push_back(segment); continue; }
            const std::string_view input(prepared_text.data(), segment.end);
            size_t begin = segment.begin;
            for (size_t pos = segment.begin; pos < segment.end;) {
                auto match = choose(language_, matchers_, phase_rules_, RulePhase::ProtectPrepared, {input, pos, 0, options_.rules});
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

    // Output formatting needs only contiguous ordinary text and protected
    // pieces. Retain per-match names and offsets only for analyze().
    struct OutputPiece { std::string text; std::string_view protection; };
    std::vector<OutputPiece> formatted;
    std::string pending;
    const auto flush = [&] {
        if (pending.empty()) return;
        formatted.push_back({std::move(pending), {}});
        pending.clear();
    };
    const auto emit = [&](size_t begin, size_t end, std::string_view rule, std::string_view spoken,
                          RulePhase phase = RulePhase::Recognize) {
        if (analysis) {
            if (rule.empty() && !analysis->spans.empty() && analysis->spans.back().rule.empty() && analysis->spans.back().end == begin) {
                analysis->spans.back().end = end;
                analysis->spans.back().text.append(spoken);
            } else {
                analysis->spans.push_back({begin, end, std::string(rule), std::string(spoken), phase});
            }
        }
        if (phase == RulePhase::Protect || phase == RulePhase::ProtectPrepared) {
            flush();
            formatted.push_back({std::string(spoken), rule});
        } else pending.append(spoken);
    };
    for (const auto & segment : segments) {
        if (!segment.protection.empty()) {
            emit(segment.begin, segment.end, segment.protection,
                std::string_view(prepared_text).substr(segment.begin, segment.end - segment.begin), segment.phase);
            continue;
        }
        const std::string_view prepared(prepared_text.data(), segment.end);
        pending.reserve(pending.size() + segment.end - segment.begin);
        if (phase_rules_[static_cast<size_t>(RulePhase::Recognize)].empty()) {
            emit(segment.begin, segment.end, {}, prepared.substr(segment.begin));
            continue;
        }
        size_t plain = segment.begin;
        for (size_t pos = segment.begin; pos < segment.end;) {
            const Context context{prepared, pos, 0, options_.rules};
            auto match = choose(language_, matchers_, phase_rules_, RulePhase::Recognize, context);
            if (match) {
                if (plain < pos) emit(plain, pos, {}, prepared.substr(plain, pos - plain));
                std::string spoken;
                if (auto * expansion = std::get_if<Expansion>(&match->match.value)) spoken = std::move(expansion->text);
                else {
                    if (!language_.verbalize) throw std::logic_error("text normalization language '" + language_.tag + "' has no semantic verbalizer");
                    spoken = language_.verbalize(match->match.value, {prepared, pos, match->match.length, options_.rules});
                }
                // A language/provider emitting invalid UTF-8 is a contract failure.
                for (size_t i = 0; i < spoken.size();) i += width(spoken, i);
                emit(pos, pos + match->match.length, match->rule->name, spoken);
                pos += match->match.length;
                plain = pos;
            } else pos += width(prepared, pos);
        }
        if (plain < segment.end) emit(plain, segment.end, {}, prepared.substr(plain));
    }
    flush();
    for (size_t i = 0; i < formatted.size(); ++i) {
        if (formatted[i].protection.empty()) {
            format_run(formatted[i].text, options_.letter_case, options_.whitespace, i != 0, i + 1 < formatted.size());
        }
    }
    if (options_.spacing) {
        std::vector<SpacingPiece> pieces;
        pieces.reserve(formatted.size());
        for (const auto & span : formatted) pieces.push_back({span.text, span.protection});
        output = options_.spacing->format(pieces, options_.rules);
    } else if (formatted.size() == 1) output = std::move(formatted.front().text);
    else {
        size_t size = 0;
        for (const auto & span : formatted) size += span.text.size();
        output.reserve(size);
        for (const auto & span : formatted) output += span.text;
    }
    if (options_.terminal) options_.terminal->apply(output);
    if (analysis) analysis->prepared_text = std::move(prepared_text);
    return output;
}

Result Frontend::analyze(std::string_view text) const {
    Result result;
    result.output = process(text, &result);
    return result;
}
std::string Frontend::normalize(std::string_view text) const { return process(text, nullptr); }
const std::string & Frontend::language() const noexcept { return language_.tag; }

}  // namespace engine::text::normalization
