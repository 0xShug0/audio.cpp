#include "engine/framework/decoders/hotword_decoder.h"
#include "engine/framework/runtime/session.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include <utf8proc.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace engine::decoders {
namespace {
constexpr char boundary[] = "\xE2\x96\x81";
constexpr size_t max_segmentations = 6;
using runtime::InvalidRequestError;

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

std::string normalized_hotword(std::string_view input) {
    constexpr std::string_view whitespace = " \t\r\n\f\v";
    std::string normalized;
    normalized.reserve(input.size() + 3);
    // ASCII delimiters never occur inside a multibyte UTF-8 character.
    for (auto pos = input.find_first_not_of(whitespace); pos != input.npos;
         pos = input.find_first_not_of(whitespace, pos)) {
        const auto end = input.find_first_of(whitespace, pos);
        const auto word = input.substr(pos, end - pos);
        if (normalized.empty() || word.substr(0, sizeof(boundary) - 1) != boundary) {
            normalized.append(boundary);
        }
        normalized.append(word);
        pos = end;
    }
    return normalized;
}


// Piece-level bonus policy derived from fermion-research 0.2.11
// (Apache-2.0), fermion/_speech/hotwords.py.
struct Term {
    std::string word;
    std::vector<std::string> spoken;
};

std::vector<Term> parse(const std::string & value, const HotwordConfig & config) try {
    if (config.input == HotwordConfig::Input::SlashSeparated) {
        std::vector<Term> terms;
        for (size_t start = 0; start < value.size();) {
            const auto end = value.find_first_of("/\r\n", start);
            auto phrase = normalized_hotword(std::string_view(value).substr(start, end - start));
            if (!phrase.empty()) terms.push_back({std::move(phrase), {}});
            if (end == value.npos) break;
            start = end + 1;
        }
        return terms;
    }
    const bool separated = value.find_first_of(",\n;") != value.npos;
    const auto prepared = prep::prepare_text(value, {prep::UnicodeForm::Preserve,
        separated ? prep::Whitespace::Trim : prep::Whitespace::Collapse});
    std::vector<Term> out;
    if (!prepared.empty() && prepared.front() == '[') {
        const auto json = engine::io::json::parse(value);
        for (const auto & entry : json.as_array()) {
            Term item;
            if (entry.is_string()) item.word = entry.as_string();
            else if (!config.spoken_aliases) throw std::runtime_error("hotwords must be strings");
            else if (entry.is_object()) {
                item.word = entry.require("word").as_string();
                if (const auto * spoken = entry.find("spoken")) {
                    for (const auto & v : spoken->as_array()) item.spoken.push_back(prep::prepare_text(v.as_string(), kClean));
                }
            } else throw std::runtime_error("hotwords must be strings or word/spoken objects");
            item.word = prep::prepare_text(item.word, kClean);
            out.push_back(std::move(item));
        }
    } else {
        // An explicit comma/newline/semicolon preserves multi-word terms.
        const std::string_view terms = prepared;
        const auto delimiters = separated ? ",\n;" : " ";
        for (size_t start = 0; start < terms.size();) {
            const auto end = terms.find_first_of(delimiters, start);
            const auto part = terms.substr(start, end - start);
            auto term = separated ? prep::prepare_text(part, kClean) : std::string(part);
            if (!term.empty()) out.push_back({std::move(term), {}});
            if (end == terms.npos) break;
            start = end + 1;
        }
    }
    std::vector<Term> distinct;
    std::unordered_set<std::string> seen;
    for (auto & entry : out) {
        if (!entry.word.empty() && seen.insert(prep::prepare_text(entry.word, kLower)).second && distinct.size() < config.max_terms) {
            if (entry.word.size() > 256 || entry.spoken.size() > 8)
                throw std::runtime_error("hotword term or pronunciation list is too long");
            for (const auto & v : entry.spoken) if (v.size() > 256)
                throw std::runtime_error("hotword pronunciation is too long");
            distinct.push_back(std::move(entry));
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


} // namespace

struct HotwordDecoder::Index {
    std::unordered_map<std::string, int32_t> pieces;
    std::unordered_map<uint32_t, uint32_t> upper;
    std::vector<bool> weak;
    size_t max_length = 0;

    explicit Index(const HotwordDecoder & decoder) {
        const auto & exclusions = decoder.excluded_;
        const bool variants = decoder.config_.encoding == HotwordConfig::Encoding::CaseVariants;
        weak.resize(decoder.vocabulary_.size());
        for (size_t i = 0; i < weak.size(); ++i) {
            const auto & piece = decoder.vocabulary_[i];
            if (piece.empty() || static_cast<int32_t>(i) == decoder.blank_ ||
                std::find(exclusions.begin(), exclusions.end(), static_cast<int32_t>(i)) != exclusions.end()) continue;
            if (variants && (special(piece) || byte_piece(piece))) continue;
            pieces.emplace(piece, static_cast<int32_t>(i));
            max_length = std::max(max_length, piece.size());
            if (!variants && !decoder.config_.min_start_chars) continue;
            int letters = 0;
            for (auto cp : text::utf8_to_utf32(piece)) {
                if (utf8proc_isupper(cp)) upper.emplace(utf8proc_tolower(cp), cp);
                if (decoder.config_.min_start_chars && (text::is_unicode_letter(cp) || text::is_unicode_number(cp)))
                    ++letters;
            }
            weak[i] = letters < decoder.config_.min_start_chars;
        }
    }

    // Single shortest segmentation. Earlier start wins ties at the same end
    // position, preferring the longer final piece.
    std::vector<int32_t> shortest(const std::string & input) const {
        std::vector<size_t> cost(input.size()+1, input.size()+1);
        std::vector<int32_t> token(input.size()+1);
        std::vector<size_t> previous(input.size()+1);
        cost[0] = 0;
        for (size_t i = 0; i < input.size(); ++i) {
            if (cost[i] > input.size()) continue;
            for (size_t j = i+1; j <= std::min(i+max_length, input.size()); ++j) {
                if (cost[i]+1 >= cost[j]) continue;
                const auto it = pieces.find(input.substr(i,j-i));
                if (it == pieces.end()) continue;
                cost[j] = cost[i]+1;
                previous[j] = i;
                token[j] = it->second;
            }
        }
        if (cost.back() > input.size()) throw InvalidRequestError("Hotword cannot be represented by the vocabulary: " + input);
        std::vector<int32_t> out;
        for (size_t end=input.size(); end; end=previous[end]) out.push_back(token[end]);
        std::reverse(out.begin(), out.end());
        return out;
    }

    void variants(const std::string & normalized, std::set<std::vector<int32_t>> & phrases) const {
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
            for (char c : variant) {
                if (c == ' ') text += boundary;
                else text += c;
            }
            using Sequences = std::vector<std::vector<int32_t>>;
            // Visit only reachable offsets. Store suffix paths in reverse so each
            // extension needs one allocation and no insertion at the front.
            std::vector<Sequences> memo(text.size() + 1);
            std::vector<bool> visited(text.size() + 1);
            memo.back().emplace_back();
            visited.back() = true;
            const auto segment = [&](auto & self, size_t pos) -> const Sequences & {
                auto & result = memo[pos];
                if (visited[pos]) return result;
                visited[pos] = true;
                for (size_t end = std::min(text.size(), pos + max_length); end > pos; --end) {
                    const auto it = pieces.find(text.substr(pos, end - pos));
                    if (it == pieces.end()) continue;
                    for (const auto & tail : self(self, end)) {
                        auto & path = result.emplace_back();
                        path.reserve(tail.size() + 1);
                        path.insert(path.end(), tail.begin(), tail.end());
                        path.push_back(it->second);
                        if (result.size() >= 4 * max_segmentations) break;
                    }
                    if (result.size() >= 4 * max_segmentations) break;
                }
                std::stable_sort(result.begin(), result.end(), [](const auto & a, const auto & b) {
                    return a.size() < b.size();
                });
                if (result.size() > max_segmentations) result.resize(max_segmentations);
                return result;
            };
            for (const auto & path : segment(segment, 0)) phrases.emplace(path.rbegin(), path.rend());
        }
    }
};

HotwordDecoder::HotwordDecoder(const std::vector<std::string> & vocabulary, HotwordConfig config,
                               int32_t blank, std::vector<int32_t> excluded)
    : vocabulary_(vocabulary), config_(config), blank_(blank), excluded_(std::move(excluded)) {}

std::shared_ptr<const HotwordBias> HotwordDecoder::prepare(const runtime::TaskRequest & request, bool enabled) const {
    const float score = runtime::parse_finite_float_option(request.options, {"hotwords_score"}).value_or(config_.default_score);
    if (score < 0) throw InvalidRequestError("hotwords_score must be non-negative");
    if (score > config_.max_score)
        throw InvalidRequestError("hotwords_score must be between 0 and " + std::to_string(config_.max_score));

    if (!enabled) return {};
    const auto scalar = request.options.find("hotwords");
    const auto array = request.option_arrays.find("hotwords");
    const bool prompt = scalar == request.options.end() && array == request.option_arrays.end();
    const bool slash = config_.input == HotwordConfig::Input::SlashSeparated;
    if (prompt && (slash || !request.text_input)) return {};
    std::string serialized;
    if (scalar == request.options.end() && !prompt) {
        if (slash) return {};
        io::json::Value::Array entries;
        for (const auto & term : array->second) entries.push_back(io::json::Value::make_string(term));
        serialized = io::json::stringify(io::json::Value::make_array(std::move(entries)));
    }
    const auto & input = prompt ? request.text_input->text :
        (scalar != request.options.end() ? scalar->second : serialized);
    if (input.empty()) return {};
    if (score == 0 && config_.skip_disabled_input) return {};
    std::lock_guard<std::mutex> lock(mutex_);
    if (score == cached_score_ && cached_input_ == input) return cached_;
    std::vector<Term> terms;
    try {
        if (input.size() > config_.max_input_bytes) throw InvalidRequestError("Hotwords input exceeds byte limit");
        terms = parse(input, config_);
    } catch (const InvalidRequestError &) {
        // Recognition context can be prose such as "[Music] A conversation".
        if (prompt) return {};
        throw;
    }
    if (terms.empty() || (score == 0 && !slash)) return {};
    if (!index_) index_ = std::make_shared<Index>(*this);
    auto bias = std::make_shared<HotwordBias>();
    bias->blank_ = blank_;
    bias->refund_ = config_.scoring == HotwordConfig::Scoring::RefundIncomplete;
    bias->terms_ = terms.size();
    auto & nodes = bias->nodes_;
    std::set<std::vector<int32_t>> phrases;
    for (const auto & term : terms) {
        if (config_.encoding == HotwordConfig::Encoding::ShortestPath) {
            phrases.insert(index_->shortest(slash ? term.word : normalized_hotword(term.word)));
        } else {
            index_->variants(term.word, phrases);
            for (const auto & alias : term.spoken) index_->variants(alias, phrases);
        }
    }
    for (const auto & phrase : phrases) {
        int32_t state = 0;
        for (auto token : phrase) {
            const auto next = static_cast<int32_t>(nodes.size());
            auto [it, inserted] = nodes[state].children.emplace(token, next);
            if (!inserted) {
                state = it->second;
                continue;
            }
            if (nodes.size() >= config_.max_states) {
                if (prompt) return {};
                throw InvalidRequestError("Hotword automaton exceeds " + std::to_string(config_.max_states) + " states");
            }
            HotwordBias::Node child;
            child.reward = state ? score * config_.continuation_multiplier : (index_->weak[token] ? 0 : score);
            child.total = nodes[state].total + child.reward;
            nodes.push_back(std::move(child));
            state = next;
        }
        nodes[state].match = state;
    }
    std::queue<int32_t> queue;
    for (const auto & edge : nodes.front().children) queue.push(edge.second);
    while (!queue.empty()) {
        const auto parent = queue.front();
        queue.pop();
        for (const auto & [token, child] : nodes[parent].children) {
            auto & node = nodes[child];
            node.fail = bias->step(nodes[parent].fail, token);
            if (!node.match) node.match = nodes[node.fail].match;
            queue.push(child);
        }
    }
    cached_input_ = input;
    cached_score_ = score;
    cached_ = nodes.size() > 1 ? bias : nullptr;
    return cached_;
}

int32_t HotwordBias::step(int32_t state, int32_t token) const {
    if (token == blank_) return state;
    while (true) {
        const auto & node = nodes_[state];
        const auto it = node.children.find(token);
        if (it != node.children.end()) return it->second;
        if (!state) return 0;
        state = node.fail;
    }
}

// A failure link can retain a suffix but cannot earn another prefix bonus.
// This prevents alternating overlaps from rewarding themselves indefinitely.
float HotwordBias::bonus(int32_t state, int32_t token) const {
    const auto & edges = nodes_[state].children;
    const auto it = edges.find(token);
    return it == edges.end() ? 0 : nodes_[it->second].reward;
}

float HotwordBias::consume(int32_t & state, int32_t token) const {
    if (token == blank_) return 0;
    const auto & previous = nodes_[state];
    const auto edge = previous.children.find(token);
    const bool direct = edge != previous.children.end();
    state = direct ? edge->second : (state ? step(previous.fail, token) : 0);
    const auto & next = nodes_[state];
    if (!refund_) return direct ? next.reward : 0;
    const float gain = direct ? next.reward : next.total - previous.total;
    if (!next.match) return gain;
    state = 0;
    return gain + nodes_[next.match].total - next.total;
}

int32_t HotwordBias::select(float * logits, size_t vocab, int32_t & state) const {
    if (!logits || vocab == 0) throw std::runtime_error("hotword decoding sampler cannot select from empty logits");
    for (const auto & [token, child] : nodes_[state].children)
        if (static_cast<size_t>(token) < vocab) logits[token] += nodes_[child].reward;
    const auto token = static_cast<int32_t>(std::max_element(logits, logits + vocab) - logits);
    state = step(state, token);
    return token;
}

void HotwordBias::restore_candidates(int32_t state, const float * raw, std::vector<float> & top) const {
    for (const auto & [token, child] : nodes_[state].children) {
        if (nodes_[child].reward > 0 && static_cast<size_t>(token) < top.size())
            top[token] = raw[token];
    }
}

} // namespace engine::decoders
