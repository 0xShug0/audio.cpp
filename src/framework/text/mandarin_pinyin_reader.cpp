#include "engine/framework/text/mandarin_pinyin_reader.h"

#include "engine/framework/text/unicode_normalization.h"

#include <utf8proc.h>

#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace engine::text {
namespace {

struct Character {
    uint32_t codepoint;
    size_t offset;
    size_t bytes;
};

std::vector<Character> characters(std::string_view text) {
    std::vector<Character> result;
    for (size_t pos = 0; pos < text.size();) {
        utf8proc_int32_t cp = 0;
        const auto width = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + pos),
            static_cast<utf8proc_ssize_t>(text.size() - pos), &cp);
        if (width < 0) throw std::invalid_argument("pinyin: invalid UTF-8 at byte " + std::to_string(pos));
        result.push_back({static_cast<uint32_t>(cp), pos, static_cast<size_t>(width)});
        pos += static_cast<size_t>(width);
    }
    return result;
}

bool is_han(uint32_t cp) {
    return cp == 0x3007U || (cp >= 0x3400U && cp <= 0x4dbfU) ||
        (cp >= 0x4e00U && cp <= 0x9fffU) || (cp >= 0xf900U && cp <= 0xfaffU) ||
        (cp >= 0x20000U && cp <= 0x2fa1fU) || (cp >= 0x30000U && cp <= 0x3347fU);
}

}  // namespace

MandarinPinyinSyllable::MandarinPinyinSyllable(std::string_view pronunciation) {
    std::vector<uint32_t> codepoints;
    for (const auto & ch : characters(pronunciation)) {
        codepoints.push_back(static_cast<uint32_t>(utf8proc_tolower(static_cast<utf8proc_int32_t>(ch.codepoint))));
    }
    const auto decomposed = normalize_nfkd_codepoints(codepoints);
    bool marked = false;
    for (size_t i = 0; i < decomposed.size(); ++i) {
        const auto cp = decomposed[i];
        if (cp >= 'a' && cp <= 'z') {
            spelling_ += static_cast<char>(cp);
        } else if ((cp == ':' || cp == 0x308U) && !spelling_.empty() && spelling_.back() == 'u') {
            spelling_.back() = 'v';
        } else if (cp == 0x302U && !spelling_.empty() && spelling_.back() == 'e') {
            spelling_.pop_back();
            spelling_ += "\xc3\xaa";  // ê is a distinct pinyin vowel.
        } else if (cp == 0x304U || cp == 0x301U || cp == 0x30cU || cp == 0x300U) {
            if (marked || spelling_.empty()) throw std::invalid_argument("pinyin: misplaced tone mark");
            marked = true;
            tone_ = cp == 0x304U ? 1U : cp == 0x301U ? 2U : cp == 0x30cU ? 3U : 4U;
        } else if (cp >= '0' && cp <= '5' && i + 1 == decomposed.size() && !spelling_.empty()) {
            const unsigned digit = cp == '0' ? 5U : cp - '0';
            if (marked && tone_ != digit) throw std::invalid_argument("pinyin: conflicting numbered and marked tones");
            tone_ = digit;
        } else {
            throw std::invalid_argument("pinyin: invalid syllable: " + std::string(pronunciation));
        }
    }
    if (spelling_.empty()) throw std::invalid_argument("pinyin: empty syllable");
}

std::string MandarinPinyinSyllable::numbered() const {
    return spelling_ + static_cast<char>('0' + tone_);
}

struct MandarinPinyinReader::Data {
    struct Node {
        std::map<uint32_t, size_t> edges;
        std::vector<MandarinPinyinSyllable> pronunciation;
    };
    std::vector<Node> nodes{1};

    explicit Data(std::vector<MandarinPinyinDictionaryEntry> entries) {
        if (entries.empty()) throw std::invalid_argument("pinyin: dictionary is empty");
        for (auto & entry : entries) {
            const auto chars = characters(entry.text);
            if (chars.empty() || chars.size() != entry.pronunciations.size()) {
                throw std::invalid_argument("pinyin: dictionary needs one syllable per character: " + entry.text);
            }
            size_t node = 0;
            for (const auto & ch : chars) {
                const auto edge = nodes[node].edges.find(ch.codepoint);
                if (edge == nodes[node].edges.end()) {
                    const size_t next = nodes.size();
                    nodes[node].edges.emplace(ch.codepoint, next);
                    nodes.emplace_back();
                    node = next;
                } else {
                    node = edge->second;
                }
            }
            if (!nodes[node].pronunciation.empty()) {
                throw std::invalid_argument("pinyin: duplicate dictionary entry: " + entry.text);
            }
            for (const auto & syllable : entry.pronunciations) nodes[node].pronunciation.emplace_back(syllable);
        }
    }

    const std::vector<MandarinPinyinSyllable> * exact(const std::vector<Character> & chars, size_t begin, size_t end) const {
        size_t node = 0;
        for (size_t i = begin; i < end; ++i) {
            const auto edge = nodes[node].edges.find(chars[i].codepoint);
            if (edge == nodes[node].edges.end()) return nullptr;
            node = edge->second;
        }
        return nodes[node].pronunciation.empty() ? nullptr : &nodes[node].pronunciation;
    }
};

MandarinPinyinReader::MandarinPinyinReader(std::vector<MandarinPinyinDictionaryEntry> entries)
    : data_(std::make_shared<const Data>(std::move(entries))) {}

MandarinPinyinReader MandarinPinyinReader::from_tsv(std::string_view dictionary) {
    std::vector<MandarinPinyinDictionaryEntry> entries;
    std::istringstream stream{std::string(dictionary)};
    std::string line;
    size_t line_number = 0;
    while (std::getline(stream, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        const auto tab = line.find('\t');
        if (tab == std::string::npos || line.find('\t', tab + 1) != std::string::npos) {
            throw std::invalid_argument("pinyin: invalid dictionary TSV at line " + std::to_string(line_number));
        }
        MandarinPinyinDictionaryEntry entry{line.substr(0, tab), {}};
        std::istringstream reading(line.substr(tab + 1));
        std::string syllable;
        while (reading >> syllable) entry.pronunciations.push_back(std::move(syllable));
        entries.push_back(std::move(entry));
    }
    return MandarinPinyinReader(std::move(entries));
}

const std::vector<MandarinPinyinSyllable> * MandarinPinyinReader::lookup(std::string_view text) const {
    const auto chars = characters(text);
    return data_->exact(chars, 0, chars.size());
}

std::vector<MandarinPinyinReading> MandarinPinyinReader::resolve_readings(std::string_view text, MandarinPinyinMatch matching) const {
    const auto chars = characters(text);
    std::vector<MandarinPinyinReading> result;
    result.reserve(chars.size());
    const auto emit = [&](size_t begin, const std::vector<MandarinPinyinSyllable> & pronunciation) {
        for (size_t i = 0; i < pronunciation.size(); ++i) {
            const auto & ch = chars[begin + i];
            result.push_back({std::string(text.substr(ch.offset, ch.bytes)), ch.offset,
                MandarinPinyinReadingKind::Pronunciation, pronunciation[i]});
        }
    };
    if (matching == MandarinPinyinMatch::WholeWord) {
        if (const auto * whole = data_->exact(chars, 0, chars.size())) {
            emit(0, *whole);
            return result;
        }
    }
    for (size_t begin = 0; begin < chars.size();) {
        const std::vector<MandarinPinyinSyllable> * best = nullptr;
        size_t node = 0;
        for (size_t end = begin; end < chars.size(); ++end) {
            const auto edge = data_->nodes[node].edges.find(chars[end].codepoint);
            if (edge == data_->nodes[node].edges.end()) break;
            node = edge->second;
            const auto & pronunciation = data_->nodes[node].pronunciation;
            if (!pronunciation.empty()) best = &pronunciation;
            if (matching == MandarinPinyinMatch::WholeWord) break;
        }
        if (best != nullptr) {
            emit(begin, *best);
            begin += best->size();
        } else {
            const auto & ch = chars[begin++];
            result.push_back({std::string(text.substr(ch.offset, ch.bytes)), ch.offset,
                is_han(ch.codepoint) ? MandarinPinyinReadingKind::UnresolvedHan : MandarinPinyinReadingKind::Literal, std::nullopt});
        }
    }
    return result;
}

}  // namespace engine::text
