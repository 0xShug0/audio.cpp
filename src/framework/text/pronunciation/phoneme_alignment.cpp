#include "contextual_phones.h"
#include "engine/framework/text/pronunciation/phoneme_alignment.h"

#include <algorithm>
#include <string_view>
#include <unordered_map>

namespace engine::text {
namespace {
// Timestamp alignment retains gaps. Pronunciation alignment must assign
// every contextual phone, including insertions, to a source word.
enum class PhoneAlignment { MatchedOnly, AllPhones };
struct WordAlignment {
    std::vector<int64_t> owners;
    size_t edits;
    size_t reference_size;
};

WordAlignment align_phonemes(const std::vector<std::string> & stream,
    const std::vector<std::vector<std::string>> & words, PhoneAlignment policy) {
    std::vector<std::string_view> reference;
    std::vector<size_t> owners;
    for (size_t word = 0; word < words.size(); ++word) {
        for (const auto & phone : words[word]) {
            reference.push_back(phone);
            owners.push_back(word);
        }
    }
    // Traceback always prefers a matching diagonal. Assign the common suffix
    // directly, including the frequent case of identical phones regrouped into words.
    WordAlignment result{std::vector<int64_t>(stream.size(), -1), 0, reference.size()};
    auto & assignment = result.owners;
    size_t n = stream.size(), m = reference.size();
    while (n && m && stream[n - 1] == reference[m - 1])
        assignment[--n] = static_cast<int64_t>(owners[--m]);
    if (!n && !m) return result;

    // Intern phone strings once instead of comparing UTF-8 in every DP cell.
    std::unordered_map<std::string_view, size_t> alphabet;
    std::vector<size_t> symbols;
    symbols.reserve(m);
    for (size_t j = 0; j < m; ++j)
        symbols.push_back(alphabet.try_emplace(reference[j], alphabet.size()).first->second);

    // Only the traceback directions need to survive the current cost row.
    enum Step : uint8_t { diagonal, up, left };
    std::vector<Step> path(n * m);
    std::vector<size_t> cost(m + 1);
    for (size_t j = 0; j <= m; ++j) cost[j] = j;
    for (size_t i = 1; i <= n; ++i) {
        const auto found = alphabet.find(stream[i - 1]);
        const size_t symbol = found == alphabet.end() ? alphabet.size() : found->second;
        size_t prior = cost[0];
        cost[0] = i;
        for (size_t j = 1; j <= m; ++j) {
            const auto sub = prior + (symbol != symbols[j - 1]);
            const auto del = cost[j] + 1, ins = cost[j - 1] + 1;
            prior = cost[j];
            cost[j] = std::min({sub, del, ins});
            // Preserve the traceback order of the two alignment directions.
            const bool skip_stream = del < ins || (del == ins && policy == PhoneAlignment::AllPhones);
            path[(i - 1) * m + j - 1] = cost[j] == sub ? diagonal : (skip_stream ? up : left);
        }
    }
    result.edits = cost[m];
    size_t i = n, j = m;
    while (i && j) {
        const auto step = path[(i - 1) * m + j - 1];
        if (step == diagonal) {
            assignment[i - 1] = static_cast<int64_t>(owners[j - 1]);
            --i;
            --j;
        } else if (step == up) --i;
        else --j;
    }
    if (policy == PhoneAlignment::AllPhones && !reference.empty()) {
        // Attach insertions to the preceding word, or the first matched
        // word for an insertion before the first match.
        const auto first = std::find_if(assignment.begin(), assignment.end(), [](int64_t i) { return i >= 0; });
        if (first != assignment.end()) std::fill(assignment.begin(), first, *first);
        for (size_t k = 1; k < assignment.size(); ++k)
            if (assignment[k] < 0) assignment[k] = assignment[k - 1];
    }
    return result;
}

} // namespace

// Preserve the contextual phonemes and recover source-word boundaries from the
// stand-alone readings, with the same edit-distance/backtracking order as upstream.
std::vector<std::vector<std::string>> align_phone_words(
    const std::vector<std::string> & phones, std::vector<std::vector<std::string>> reference) {
    const auto base = [](std::string phone) {
        while (phone.rfind("ˈ", 0) == 0 || phone.rfind("ˌ", 0) == 0) phone.erase(0, 2);
        while (phone.size() >= 2 && phone.compare(phone.size() - 2, 2, "ː") == 0) phone.resize(phone.size() - 2);
        return phone;
    };
    for (auto & word : reference)
        for (auto & phone : word) phone = base(std::move(phone));
    std::vector<std::string> actual;
    actual.reserve(phones.size());
    for (const auto & phone : phones) actual.push_back(base(phone));
    const auto alignment = align_phonemes(actual, reference, PhoneAlignment::AllPhones);
    std::vector<std::vector<std::string>> output(reference.size());
    for (size_t i = 0; i < phones.size(); ++i) {
        const auto owner = alignment.owners[i];
        if (owner >= 0) output[owner].push_back(phones[i]);
    }
    return output;
}

WordPhoneRanges align_word_phonemes(const std::vector<std::string> & stream,
    const std::vector<std::vector<std::string>> & words) {
    const auto alignment = align_phonemes(stream, words, PhoneAlignment::MatchedOnly);
    const auto & stream_word = alignment.owners;
    std::vector<std::pair<int64_t, int64_t>> extent(words.size(), {-1, -1});
    for (size_t k = 0; k < stream_word.size(); ++k) {
        if (stream_word[k] < 0) {
            continue;
        }
        auto & range = extent[static_cast<size_t>(stream_word[k])];
        if (range.first < 0) {
            range.first = static_cast<int64_t>(k);
        }
        range.second = static_cast<int64_t>(k);
    }
    return {std::move(extent), alignment.edits, alignment.reference_size};
}

} // namespace engine::text
