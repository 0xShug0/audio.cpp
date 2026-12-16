// SPDX-License-Identifier: MIT
//
// Focused port of cppjieba's MixSegment. Derived from:
//   cppjieba, Copyright (c) 2013 Yanyi Wu (MIT)
//   jieba,    Copyright (c) 2012 Sun Junyi  (MIT)
//
// The MIT License (MIT)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of
// this software and associated documentation files (the "Software"), to deal in
// the Software without restriction, including without limitation the rights to
// use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
// the Software, and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//

#include "engine/framework/text/pronunciation/jieba_segmenter.h"

#include "engine/framework/text/codepoints.h"
#include "engine/framework/io/text.h"
#include "engine/framework/io/json.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace engine::text {
namespace {

// cppjieba Utils.hpp MIN_DOUBLE, used as the "impossible" log-probability.
constexpr double kMinDouble = -3.14e+100;

// cppjieba HMMModel::STATUS_SUM order: 0=B, 1=E, 2=M, 3=S.
constexpr std::string_view kStates = "BEMS";
constexpr CodepointRange kJiebaHan{0x4E00, 0x9FD5};
constexpr size_t kStateE = 1;
constexpr size_t kStateS = 3;

}  // namespace

JiebaSegmenter::JiebaSegmenter(const std::filesystem::path & dict_path,
                               const std::filesystem::path & hmm_path) {
    // --- dictionary: <word> <freq> <tag>, weight = log(freq / freq_sum) ---
    std::ifstream dict(dict_path);
    if (!dict) {
        throw std::runtime_error("cannot open jieba dictionary " + dict_path.string());
    }
    std::vector<std::pair<std::string, double>> entries;
    entries.reserve(400000);
    double freq_sum = 0.0;
    std::string line;
    while (std::getline(dict, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t first = line.find(' ');
        if (first == std::string::npos) continue;
        const size_t second = line.find(' ', first + 1);
        if (second == std::string::npos) continue;
        std::string word = line.substr(0, first);
        const double freq = std::strtod(line.c_str() + first + 1, nullptr);
        freq_sum += freq;
        const auto length = text::count_codepoints(word);
        if (length > 1) {
            auto & longest = max_length_by_first_[first_codepoint(word)];
            longest = std::max(longest, length);
        }
        entries.emplace_back(std::move(word), freq);
    }
    if (entries.empty() || !(freq_sum > 0.0)) {
        throw std::runtime_error("empty jieba dictionary " + dict_path.string());
    }
    weights_.reserve(entries.size() * 2);
    double min_weight = std::numeric_limits<double>::infinity();
    for (const auto & [word, freq] : entries) {
        const double weight = std::log(freq / freq_sum);
        weights_[word] = weight;
        min_weight = std::min(min_weight, weight);
    }
    min_weight_ = min_weight;

    // --- HMM: start/trans/emit tables (cppjieba hmm_model.utf8) ---
    std::ifstream hmm(hmm_path);
    if (!hmm) {
        throw std::runtime_error("cannot open jieba HMM model " + hmm_path.string());
    }
    const auto next_content_line = [&](std::string & out) {
        while (std::getline(hmm, out)) {
            out = io::trim_ascii_whitespace(std::move(out));
            if (!out.empty() && out[0] != '#') return true;
        }
        return false;
    };
    const auto parse_doubles = [](const std::string & text, double * out, size_t count) {
        std::istringstream stream(text);
        for (size_t i = 0; i < count; ++i) {
            if (!(stream >> out[i])) {
                throw std::runtime_error("malformed jieba HMM model");
            }
        }
    };
    if (!next_content_line(line)) throw std::runtime_error("truncated jieba HMM model");
    parse_doubles(line, start_prob_, 4);
    for (size_t i = 0; i < 4; ++i) {
        if (!next_content_line(line)) throw std::runtime_error("truncated jieba HMM model");
        parse_doubles(line, trans_prob_[i], 4);
    }
    for (size_t state = 0; state < 4; ++state) {
        if (!next_content_line(line)) throw std::runtime_error("truncated jieba HMM model");
        size_t pos = 0;
        while (pos < line.size()) {
            const size_t comma = line.find(',', pos);
            const std::string entry = line.substr(
                pos, comma == std::string::npos ? std::string::npos : comma - pos);
            const size_t colon = entry.find(':');
            if (colon != std::string::npos && colon > 0) {
                const auto runes = text::split_codepoints(entry.substr(0, colon));
                if (!runes.empty()) {
                    emit_prob_[state][runes.front()] =
                        std::strtod(entry.c_str() + colon + 1, nullptr);
                }
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
}

JiebaSegmenter::JiebaSegmenter(std::shared_ptr<const io::json::Value> frequencies, double total,
                               const io::json::Value & start, const io::json::Value & transitions,
                               const io::json::Value & emissions) : frequencies_(std::move(frequencies)) {
    if (!(total > 0) || !frequencies_ || frequencies_->as_object().empty())
        throw std::invalid_argument("Expected positive Jieba frequency total and a nonempty dictionary");
    const double log_total = std::log(total);
    min_weight_ = -log_total;
    for (const auto & [word, value] : frequencies_->as_object()) {
        const double frequency = value.as_number();
        if (!(frequency > 0) || word.empty()) throw std::invalid_argument("Invalid Jieba dictionary entry");
        const auto length = count_codepoints(word);
        if (length > 1) {
            auto & longest = max_length_by_first_[first_codepoint(word)];
            longest = std::max(longest, length);
        }
    }
    for (size_t i = 0; i < kStates.size(); ++i) {
        const std::string state(1, kStates[i]);
        start_prob_[i] = start.require(state).as_number();
        const auto & row = transitions.require(state);
        for (size_t j = 0; j < kStates.size(); ++j) {
            const auto * value = row.find(std::string(1, kStates[j]));
            trans_prob_[i][j] = value ? value->as_number() : -std::numeric_limits<double>::infinity();
        }
        for (const auto & [ch, value] : emissions.require(state).as_object())
            emit_prob_[i].emplace(ch, value.as_number());
    }
}

bool JiebaSegmenter::contains_word(const std::string & word) const {
    if (frequencies_) return frequencies_->find(word) != nullptr;
    const auto found = weights_.find(word);
    return found != weights_.end() && std::isfinite(found->second);
}

bool JiebaSegmenter::is_separator(std::string_view cp) const {
    if (frequencies_) {
        const auto c = first_codepoint(cp);
        return !kJiebaHan.contains(c) && !is_ascii_alnum(c) && std::string_view("+#&._%-").find(cp) == std::string_view::npos;
    }
    // cppjieba SegmentBase SPECIAL_SEPARATORS: " \t\n，。".
    return cp == " " || cp == "\t" || cp == "\n" || cp == "，" || cp == "。";
}

double JiebaSegmenter::emit_probability(size_t state, const std::string & cp) const {
    const auto & table = emit_prob_[state];
    const auto it = table.find(cp);
    return it == table.end() ? kMinDouble : it->second;
}

void JiebaSegmenter::viterbi_cut(const std::vector<std::string> & runes,
                                 size_t begin, size_t end, std::vector<std::string> & words) const {
    const size_t X = end - begin;
    if (X == 0) return;
    std::vector<double> weight(4 * X);
    std::vector<int> path(4 * X);
    for (size_t y = 0; y < 4; ++y) {
        weight[y * X] = start_prob_[y] + emit_probability(y, runes[begin]);
        path[y * X] = -1;
    }
    for (size_t x = 1; x < X; ++x) {
        for (size_t y = 0; y < 4; ++y) {
            const size_t now = x + y * X;
            weight[now] = frequencies_ ? -std::numeric_limits<double>::infinity() : kMinDouble;
            path[now] = static_cast<int>(kStateE);
            const double emit = emit_probability(y, runes[begin + x]);
            for (size_t prev = 0; prev < 4; ++prev) {
                const double candidate = weight[x - 1 + prev * X] + trans_prob_[prev][y] + emit;
                if (candidate > weight[now] ||
                    (frequencies_ && candidate == weight[now] && kStates[prev] > kStates[path[now]])) {
                    weight[now] = candidate;
                    path[now] = static_cast<int>(prev);
                }
            }
        }
    }
    const double end_e = weight[(X - 1) + kStateE * X];
    const double end_s = weight[(X - 1) + kStateS * X];
    int state = (end_e > end_s || (!frequencies_ && end_e == end_s)) ? static_cast<int>(kStateE) : static_cast<int>(kStateS);
    std::vector<int> status(X);
    for (size_t x = X; x-- > 0;) {
        status[x] = state;
        state = path[x + static_cast<size_t>(state) * X];
    }
    size_t left = begin;
    for (size_t i = 0; i < X; ++i) {
        if (status[i] % 2 != 0) {  // E or S ends a word
            words.push_back(text::slice_codepoints(runes, left, begin + i - left + 1));
            left = begin + i + 1;
        }
    }
}

void JiebaSegmenter::hmm_cut(const std::vector<std::string> & runes,
                             size_t begin, size_t end, std::vector<std::string> & words) const {
    if (frequencies_ && (end - begin == 1 || contains_word(slice_codepoints(runes, begin, end - begin)))) {
        words.insert(words.end(), runes.begin() + begin, runes.begin() + end);
        return;
    }
    size_t left = begin;
    size_t right = begin;
    while (right < end) {
        if (runes[right].size() == 1) {
            if (left != right) viterbi_cut(runes, left, right, words);
            left = right;
            if (is_ascii_alnum(runes[right][0])) {
                do {
                    ++right;
                } while (right < end && runes[right].size() == 1 && is_ascii_alnum(runes[right][0]));
                if (right + 1 < end && runes[right] == "." && runes[right + 1].size() == 1 &&
                    is_ascii_digit(runes[right + 1][0])) {
                    ++right;
                    while (right < end && runes[right].size() == 1 && is_ascii_digit(runes[right][0])) ++right;
                }
                // Python finalseg includes an optional percent suffix and
                // preserves each intervening run of non-alphanumeric symbols.
                if (frequencies_ && right < end && runes[right] == "%") ++right;
            } else {
                ++right;
                if (frequencies_) {
                    while (right < end && runes[right].size() == 1 && !is_ascii_alnum(runes[right][0])) ++right;
                }
            }
            words.push_back(text::slice_codepoints(runes, left, right - left));
            left = right;
        } else {
            ++right;
        }
    }
    if (left != right) viterbi_cut(runes, left, right, words);
}

void JiebaSegmenter::segment_range(const std::vector<std::string> & runes,
                                   size_t begin, size_t end, std::vector<std::string> & words) const {
    const size_t n = end - begin;
    if (n == 0) return;
    // Score each dictionary match against its already-computed suffix.
    // cppjieba keeps the shortest equal score, Python jieba the longest.
    struct Route {
        double weight;
        size_t length;
    };
    std::vector<Route> route(n + 1);
    std::string word;
    for (size_t k = n; k-- > 0;) {
        auto & best = route[k];
        best = {kMinDouble, 1};
        word.clear();
        const auto first = max_length_by_first_.find(first_codepoint(runes[begin + k]));
        const size_t limit = first == max_length_by_first_.end() ? 1 : std::min(first->second, n - k);
        for (size_t len = 1; len <= limit; ++len) {
            word += runes[begin + k + len - 1];
            double weight = min_weight_;
            if (frequencies_) {
                const auto * frequency = frequencies_->find(word);
                if (!frequency) continue;
                weight += std::log(frequency->as_number());
            } else {
                const auto it = weights_.find(word);
                if (it != weights_.end()) weight = it->second;
                else if (len > 1) continue;
            }
            const double score = weight + route[k + len].weight;
            if (score > best.weight || (frequencies_ && score == best.weight)) best = {score, len};
        }
        // Python inserts a singleton only when no dictionary edge exists.
        if (frequencies_ && best.weight == kMinDouble) best = {min_weight_ + route[k + 1].weight, 1};
    }
    // MixSegment re-segments consecutive single-character matches with the HMM.
    for (size_t k = 0; k < n;) {
        const size_t start = k;
        k += route[k].length;
        if (route[start].length == 1) {
            while (k < n && route[k].length == 1) ++k;
            hmm_cut(runes, begin + start, begin + k, words);
        } else {
            words.push_back(text::slice_codepoints(runes, begin + start, k - start));
        }
    }
}

std::vector<std::string> JiebaSegmenter::cut(std::string_view text) const {
    std::vector<std::string> words;
    const auto runes = text::split_codepoints(text);
    if (runes.empty()) return words;
    // Segment each run between separators independently.
    size_t i = 0;
    while (i < runes.size()) {
        if (is_separator(runes[i])) {
            if (frequencies_ && runes[i] == "\r" && i + 1 < runes.size() && runes[i + 1] == "\n") {
                words.emplace_back("\r\n");
                i += 2;
            } else {
                words.push_back(runes[i++]);
            }
            continue;
        }
        size_t j = i;
        while (j < runes.size() && !is_separator(runes[j])) ++j;
        segment_range(runes, i, j, words);
        i = j;
    }
    return words;
}

}  // namespace engine::text
