#pragma once

// SPDX-License-Identifier: MIT
//
// Chinese word segmentation using cppjieba's dictionary and BMES HMM formats.
// The caller supplies jieba.dict.utf8 and hmm_model.utf8 once at construction.
// See the implementation for attribution and license terms.

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace engine::io::json { class Value; }

namespace engine::text {

class JiebaSegmenter {
public:
    JiebaSegmenter(const std::filesystem::path & dict_path,
                   const std::filesystem::path & hmm_path);

    // Python jieba's positive FREQ entries, total and finalseg probability tables.
    // The segmenter shares the dictionary and uses Python's route and HMM tie rules.
    JiebaSegmenter(std::shared_ptr<const io::json::Value> frequencies, double total,
                   const io::json::Value & start, const io::json::Value & transitions,
                   const io::json::Value & emissions);

    // Exact dictionary lookup. Words inferred by the HMM do not count.
    [[nodiscard]] bool contains_word(const std::string & word) const;

    // Segment UTF-8 using the supplied dictionary and BMES model.
    std::vector<std::string> cut(std::string_view text) const;

private:
    bool is_separator(std::string_view cp) const;
    std::shared_ptr<const io::json::Value> frequencies_;
    // MP DAG + HMM over the rune range [begin, end).
    void segment_range(const std::vector<std::string> & runes,
                       size_t begin, size_t end, std::vector<std::string> & words) const;
    void hmm_cut(const std::vector<std::string> & runes,
                 size_t begin, size_t end, std::vector<std::string> & words) const;
    void viterbi_cut(const std::vector<std::string> & runes,
                     size_t begin, size_t end, std::vector<std::string> & words) const;
    double emit_probability(size_t state, const std::string & cp) const;

    std::unordered_map<std::string, double> weights_;  // word -> log(freq/freq_sum)
    double min_weight_ = 0.0;
    std::unordered_map<char32_t, size_t> max_length_by_first_;
    double start_prob_[4] = {};
    double trans_prob_[4][4] = {};
    std::unordered_map<std::string, double> emit_prob_[4];
};

}  // namespace engine::text
