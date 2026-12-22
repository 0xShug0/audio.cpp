#include "engine/models/cohere_asr2/model.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include <utf8proc.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace engine::models::cohere_asr2 {
namespace {
constexpr const char * boundary = "\xE2\x96\x81";
constexpr size_t max_input_bytes = 65536, max_words = 512, max_segmentations = 6, max_states = 8192;
constexpr float max_score = 10.0f;

namespace prep = engine::text::normalization;
const prep::PreparationOptions kClean{prep::UnicodeForm::Preserve, prep::Whitespace::Collapse};
const prep::PreparationOptions kLower{prep::UnicodeForm::Preserve, prep::Whitespace::Preserve, prep::LetterCase::Lower};

bool special(const std::string & piece) {
    return piece == "<unk>" || piece == "<pad>" ||
        (piece.size() >= 4 && piece.rfind("<|", 0) == 0 && piece.substr(piece.size() - 2) == "|>");
}

bool byte_piece(const std::string & piece) {
    return piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece[5] == '>' &&
        std::isxdigit(static_cast<unsigned char>(piece[3])) && std::isxdigit(static_cast<unsigned char>(piece[4]));
}

// Letters and digits in a vocabulary piece, without the word marker or marks.
// Byte-fallback pieces never reach this (they are excluded from the builder).
int piece_word_chars(const std::string & piece) {
    int count = 0;
    for (size_t i = 0; i < piece.size();) {
        int32_t cp = 0;
        const auto n = utf8proc_iterate(reinterpret_cast<const uint8_t *>(piece.data() + i), piece.size() - i, &cp);
        if (n < 0) return 2; // Undecodable pieces are not treated as weak starts.
        if (cp != 0x2581 && (text::is_unicode_letter(static_cast<uint32_t>(cp)) ||
                             text::is_unicode_number(static_cast<uint32_t>(cp))))
            ++count;
        i += static_cast<size_t>(n);
    }
    return count;
}
} // namespace

std::vector<std::string> parse_cohere_hotwords(const std::string & value) try {
    if (value.size() > max_input_bytes) throw std::runtime_error("Cohere hotwords exceed 64 KiB");
    const bool separated = value.find_first_of(",\n;") != value.npos;
    const auto prepared = prep::prepare_text(value, {prep::UnicodeForm::Preserve,
        separated ? prep::Whitespace::Trim : prep::Whitespace::Collapse});
    std::vector<std::string> out;
    if (!prepared.empty() && prepared.front() == '[') {
        const auto json = engine::io::json::parse(value);
        for (const auto & entry : json.as_array()) {
            if (!entry.is_string()) throw std::runtime_error("Cohere hotwords JSON list must contain strings");
            auto term = prep::prepare_text(entry.as_string(), kClean);
            if (!term.empty()) out.push_back(std::move(term));
        }
    } else {
        // An explicit comma/newline/semicolon preserves multi-word terms.
        const std::string_view terms = prepared;
        const auto delimiters = separated ? ",\n;" : " ";
        for (size_t start = 0; start < terms.size();) {
            const auto end = terms.find_first_of(delimiters, start);
            const auto part = terms.substr(start, end - start);
            auto term = separated ? prep::prepare_text(part, kClean) : std::string(part);
            if (!term.empty()) out.push_back(std::move(term));
            if (end == terms.npos) break;
            start = end + 1;
        }
    }
    std::vector<std::string> distinct;
    std::unordered_set<std::string> seen;
    for (auto & term : out) {
        if (!term.empty() && seen.insert(prep::prepare_text(term, kLower)).second && distinct.size() < max_words) {
            if (term.size() > 256) throw std::runtime_error("Cohere hotword term is too long");
            distinct.push_back(std::move(term));
        }
    }
    return distinct;
} catch (const std::invalid_argument & error) {
    throw runtime::InvalidRequestError(std::string("Invalid hotwords input: ") + error.what());
} catch (const std::runtime_error & error) {
    // io::json::parse reports malformed JSON as runtime_error; every failure
    // above is caused by the hotwords value itself, so surface it as a
    // client error rather than an internal one.
    throw runtime::InvalidRequestError(std::string("Invalid hotwords input: ") + error.what());
}

std::vector<std::string> parse_cohere_prompt_hotwords(const std::string & value) try {
    const auto trimmed = prep::prepare_text(value, {prep::UnicodeForm::Preserve, prep::Whitespace::Trim});
    if (!trimmed.empty() && trimmed.front() == '[') {
        size_t i = 1;
        while (i < trimmed.size() && (trimmed[i] == ' ' || trimmed[i] == '\t')) ++i;
        // Bracket-led prose such as "[Music] A quiet conversation" is a
        // recognition-context prompt, not a JSON string list; leave it
        // uninterpreted, as before hotwords existed for this family.
        if (i >= trimmed.size() || (trimmed[i] != '"' && trimmed[i] != ']')) return {};
    }
    return parse_cohere_hotwords(value);
} catch (const std::exception &) {
    // Recognition context is a best-effort hint: malformed values yield no
    // biasing instead of rejecting an otherwise valid transcription request.
    return {};
}

std::shared_ptr<const HotwordVocabularyIndex> build_cohere_hotword_vocabulary(
    const std::vector<std::string> & vocabulary) {
    auto index = std::make_shared<HotwordVocabularyIndex>();
    index->weak_piece.assign(vocabulary.size(), 0);
    for (size_t i = 0; i < vocabulary.size(); ++i) {
        if (special(vocabulary[i]) || byte_piece(vocabulary[i]) || vocabulary[i].empty()) continue;
        index->pieces.emplace(vocabulary[i], static_cast<int32_t>(i));
        index->max_piece_length = std::max(index->max_piece_length, vocabulary[i].size());
        index->weak_piece[i] = piece_word_chars(vocabulary[i]) < 2 ? 1 : 0;
        // Only characters spellable by this vocabulary can match a hotword.
        for (auto c : text::utf8_to_utf32(vocabulary[i])) {
            if (utf8proc_isupper(c)) index->upper.emplace(utf8proc_tolower(c), c);
        }
    }
    return index;
}

std::shared_ptr<const HotwordVocabularyIndex> Assets::hotword_vocabulary_index() const {
    std::call_once(hotword_vocabulary_once_, [this] {
        if (!tokenizer) throw std::runtime_error("Cohere Transcribe 2.0 assets have no tokenizer");
        hotword_vocabulary_cache_ = build_cohere_hotword_vocabulary(tokenizer->id_to_token());
    });
    return hotword_vocabulary_cache_;
}

HotwordAutomaton::HotwordAutomaton(const std::vector<std::string> & terms,
                                   const std::vector<std::string> & vocabulary, float score) {
    build(terms, *build_cohere_hotword_vocabulary(vocabulary), score);
}

HotwordAutomaton::HotwordAutomaton(const std::vector<std::string> & terms,
                                   std::shared_ptr<const HotwordVocabularyIndex> vocabulary, float score) {
    if (!vocabulary) throw std::runtime_error("Cohere hotword vocabulary index is missing");
    build(terms, *vocabulary, score);
}

void HotwordAutomaton::build(const std::vector<std::string> & terms,
                             const HotwordVocabularyIndex & vocabulary, float score) {
    score_ = score;
    if (!std::isfinite(score) || score < 0 || score > max_score)
        throw runtime::InvalidRequestError("Cohere hotwords_score must be finite and between 0 and 10");
    if (score == 0 || terms.empty()) return;
    const auto & pieces = vocabulary.pieces;
    const auto & upper = vocabulary.upper;
    const size_t max_length = vocabulary.max_piece_length;
    std::set<std::vector<int32_t>> phrases;
    for (const auto & term : terms) {
        const auto normalized = prep::prepare_text(term, kClean);
        auto capitalized = text::utf8_to_utf32(normalized);
        bool first = true;
        for (auto & c : capitalized) {
            if (first) {
                const auto found = upper.find(c);
                if (found != upper.end()) c = found->second;
            }
            first = c == ' ';
        }
        for (const auto & variant : std::set<std::string>{normalized, prep::prepare_text(normalized, kLower), text::utf32_to_utf8(capitalized)}) {
            if (variant.empty()) continue;
            std::string text = boundary;
            for (char c : variant) text += c == ' ' ? std::string(boundary) : std::string(1, c);
            using Sequences = std::vector<std::vector<int32_t>>;
            std::unordered_map<size_t, Sequences> memo;
            memo[text.size()] = {{}};
            std::function<Sequences(size_t)> segment = [&](size_t pos) -> Sequences {
                if (auto it = memo.find(pos); it != memo.end()) return it->second;
                Sequences result;
                for (size_t end = std::min(text.size(), pos + max_length); end > pos; --end) {
                    auto it = pieces.find(text.substr(pos, end - pos));
                    if (it == pieces.end()) continue;
                    for (auto tail : segment(end)) {
                        tail.insert(tail.begin(), it->second);
                        result.push_back(std::move(tail));
                        if (result.size() >= 4 * max_segmentations) break;
                    }
                    if (result.size() >= 4 * max_segmentations) break;
                }
                std::stable_sort(result.begin(), result.end(), [](const auto & a, const auto & b) { return a.size() < b.size(); });
                if (result.size() > max_segmentations) result.resize(max_segmentations);
                memo[pos] = result;
                return result;
            };
            for (auto seq : segment(0)) phrases.insert(std::move(seq));
        }
    }
    for (const auto & phrase : phrases) {
        int32_t s = 0;
        for (auto t : phrase) {
            auto it = nodes_[s].children.find(t);
            if (it == nodes_[s].children.end()) {
                if (nodes_.size() >= max_states)
                    throw runtime::InvalidRequestError("Cohere hotword automaton exceeds 8192 states");
                const auto next = static_cast<int32_t>(nodes_.size());
                const auto depth = nodes_[s].depth + 1;
                nodes_[s].children.emplace(t, next);
                nodes_.push_back({{}, 0, false, depth});
                s = next;
            } else s = it->second;
        }
    }
    // A first token with fewer than two letters or digits also starts many
    // ordinary words; giving it no start bonus keeps those words unchanged
    // while the continuation bonus still applies once it is emitted.
    for (const auto & [token, child] : nodes_[0].children)
        nodes_[child].weak_start = token >= 0 && static_cast<size_t>(token) < vocabulary.weak_piece.size() &&
            vocabulary.weak_piece[static_cast<size_t>(token)] != 0;
    std::queue<int32_t> queue;
    for (const auto & [_, s] : nodes_[0].children) queue.push(s);
    while (!queue.empty()) {
        const auto s = queue.front(); queue.pop();
        for (const auto & [t, child] : nodes_[s].children) {
            const auto next = step(nodes_[s].fail, t);
            nodes_[child].fail = next == child ? 0 : next;
            queue.push(child);
        }
    }
}

int32_t HotwordAutomaton::step(int32_t state, int32_t token) const {
    if (token < 0 || state < 0 || static_cast<size_t>(state) >= nodes_.size()) return 0;
    while (state && !nodes_[state].children.count(token)) state = nodes_[state].fail;
    const auto it = nodes_[state].children.find(token);
    return it == nodes_[state].children.end() ? 0 : it->second;
}

float HotwordAutomaton::bonus(int32_t state, int32_t token) const {
    if (empty() || token < 0 || state < 0 || static_cast<size_t>(state) >= nodes_.size()) return 0;
    // Only a token that extends the matched prefix earns a bonus (the
    // Phonon-2 depth rule). Summing every failure-link interpretation, as
    // before, re-biases each token of a completed term through the suffix
    // term that starts inside it, sustaining runaway repetition for
    // overlapping hotwords such as ["the tents", "tents the"].
    const auto next = step(state, token);
    if (nodes_[next].depth != nodes_[state].depth + 1) return 0;
    if (nodes_[state].depth == 0) return nodes_[next].weak_start ? 0.0f : score_;
    return 2 * score_;
}

void HotwordAutomaton::biased_tokens(int32_t state, std::vector<int32_t> & out) const {
    out.clear();
    if (empty() || state < 0 || static_cast<size_t>(state) >= nodes_.size()) return;
    for (int32_t cur = state;; cur = nodes_[cur].fail) {
        for (const auto & [token, child] : nodes_[cur].children) {
            (void)child;
            if (std::find(out.begin(), out.end(), token) == out.end()) out.push_back(token);
        }
        if (cur == 0) break;
    }
    out.erase(std::remove_if(out.begin(), out.end(),
        [&](int32_t token) { return bonus(state, token) <= 0; }), out.end());
}

void HotwordAutomaton::apply(int32_t state, float * scores, size_t vocab) const {
    if (empty() || !scores) return;
    std::vector<int32_t> tokens;
    biased_tokens(state, tokens);
    for (const auto token : tokens)
        if (token >= 0 && static_cast<size_t>(token) < vocab) scores[token] += bonus(state, token);
}
}  // namespace engine::models::cohere_asr2
