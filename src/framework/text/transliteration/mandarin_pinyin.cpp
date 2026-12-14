#include "engine/framework/text/transliteration/mandarin_pinyin.h"

#include "engine/framework/text/utf8.h"

#include <utf8proc.h>

#include <algorithm>
#include <charconv>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace engine::text {
namespace {

void append_pronunciation(const io::json::Value & pronunciation,
    const std::string & word, std::vector<std::string> & result) {
    const auto before = result.size();
    if (pronunciation.is_string()) {
        const auto & value = pronunciation.as_string();
        if (!value.empty() && value.find_first_of(" \t\r\n\f\v") == std::string::npos) {
            result.push_back(value);
        } else {
            std::istringstream input(value);
            std::string syllable;
            while (input >> syllable) result.push_back(std::move(syllable));
        }
    } else {
        const auto & syllables = pronunciation.as_array();
        result.reserve(result.size() + syllables.size());
        for (const auto & syllable : syllables) result.push_back(syllable.as_string());
    }
    if (result.size() == before) throw std::runtime_error("Mandarin pinyin: empty pronunciation for " + word);
}

}  // namespace

std::vector<std::string> MandarinPinyinReader::lookup_word(
    const io::json::Value::Object & dictionary, const std::string & word) {
    const auto found = dictionary.find(word);
    if (found == dictionary.end()) return {};
    std::vector<std::string> result;
    append_pronunciation(found->second, word, result);
    return result;
}

std::vector<std::string> MandarinPinyinReader::read_word(const io::json::Value::Object & phrases,
    const io::json::Value::Object & characters, const std::string & word) {
    std::vector<std::string> result;
    const auto length = utf8_codepoint_count(word, "Mandarin word");
    result.reserve(length);
    if (const auto phrase = phrases.find(word); phrase != phrases.end()) {
        append_pronunciation(phrase->second, word, result);
        if (result.size() != length)
            throw std::runtime_error("Mandarin pinyin: one pronunciation per character required for " + word);
        return result;
    }
    for (size_t offset = 0; offset < word.size();) {
        utf8proc_int32_t codepoint;
        const auto bytes = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(word.data() + offset),
            static_cast<utf8proc_ssize_t>(word.size() - offset), &codepoint);
        if (bytes < 0) throw std::runtime_error("Mandarin pinyin: malformed UTF-8");
        const auto character = word.substr(offset, static_cast<size_t>(bytes));
        const auto reading = characters.find(character);
        if (reading == characters.end()) throw std::runtime_error("Mandarin pinyin: missing pronunciation for " + character);
        const auto before = result.size();
        append_pronunciation(reading->second, character, result);
        if (result.size() != before + 1) throw std::runtime_error("Mandarin pinyin: single-character pronunciation required for " + character);
        offset += static_cast<size_t>(bytes);
    }
    return result;
}

MandarinPinyinReader::MandarinPinyinReader(const std::filesystem::path & character_path,
    const std::filesystem::path & phrase_path) {
    std::ifstream characters(character_path);
    if (!characters) throw std::runtime_error("Mandarin pinyin: failed to read " + character_path.string());
    std::string line;
    while (std::getline(characters, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        const auto tab = line.find('\t');
        if (tab == std::string::npos) throw std::runtime_error("Mandarin pinyin: missing TSV separator in " + character_path.string());
        const char * first = line.data();
        const char * last = first + tab;
        if (tab > 2 && line[0] == '0' && (line[1] == 'x' || line[1] == 'X')) first += 2;
        uint32_t codepoint = 0;
        const auto parsed = std::from_chars(first, last, codepoint, 16);
        if (parsed.ec != std::errc{} || parsed.ptr != last || codepoint > 0x10ffffU ||
            !utf8proc_codepoint_valid(static_cast<utf8proc_int32_t>(codepoint)))
            throw std::runtime_error("Mandarin pinyin: invalid codepoint in " + character_path.string() + ": " + line.substr(0, tab));
        characters_[codepoint] = line.substr(tab + 1);
    }
    if (characters.bad()) throw std::runtime_error("Mandarin pinyin: failed to read " + character_path.string());

    std::ifstream phrases(phrase_path);
    if (!phrases) throw std::runtime_error("Mandarin pinyin: failed to read " + phrase_path.string());
    while (std::getline(phrases, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line.front() == '#') continue;
        const auto tab = line.find('\t');
        if (tab == std::string::npos) throw std::runtime_error("Mandarin pinyin: missing TSV separator in " + phrase_path.string());
        const auto phrase = line.substr(0, tab);
        std::vector<std::string> syllables;
        std::istringstream input(line.substr(tab + 1));
        std::string syllable;
        while (input >> syllable) syllables.push_back(std::move(syllable));
        const auto length = utf8_codepoint_count(phrase, "Mandarin phrase");
        if (length == 0 || length != syllables.size())
            throw std::runtime_error("Mandarin pinyin: one pronunciation per character required for " + phrase);
        max_phrase_chars_ = (std::max)(max_phrase_chars_, length);
        phrases_[phrase] = std::move(syllables);
    }
    if (phrases.bad()) throw std::runtime_error("Mandarin pinyin: failed to read " + phrase_path.string());
}

std::vector<std::string> MandarinPinyinReader::read_text(const std::string & text) const {
    struct Character { size_t offset; uint32_t codepoint; };
    std::vector<Character> characters;
    for (size_t offset = 0; offset < text.size();) {
        utf8proc_int32_t codepoint;
        const auto bytes = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t *>(text.data() + offset),
            static_cast<utf8proc_ssize_t>(text.size() - offset), &codepoint);
        if (bytes < 0) throw std::runtime_error("Mandarin pinyin: malformed UTF-8");
        characters.push_back({offset, static_cast<uint32_t>(codepoint)});
        offset += static_cast<size_t>(bytes);
    }
    characters.push_back({text.size(), 0});
    std::vector<std::string> result;
    result.reserve(characters.size() - 1);
    for (size_t position = 0; position + 1 < characters.size();) {
        size_t matched_length = 0;
        const std::vector<std::string> * matched = nullptr;
        std::string candidate;
        const size_t limit = position + (std::min)(max_phrase_chars_, characters.size() - 1 - position);
        for (size_t cursor = position; cursor < limit; ++cursor) {
            candidate.append(text, characters[cursor].offset,
                characters[cursor + 1].offset - characters[cursor].offset);
            const auto found = phrases_.find(candidate);
            if (found != phrases_.end()) {
                matched_length = cursor - position + 1;
                matched = &found->second;
            }
        }
        if (matched) {
            result.insert(result.end(), matched->begin(), matched->end());
            position += matched_length;
        } else {
            const auto found = characters_.find(characters[position].codepoint);
            if (found != characters_.end() && found->second.empty())
                throw std::runtime_error("Mandarin pinyin: empty character pronunciation");
            result.push_back(found == characters_.end() ?
                text.substr(characters[position].offset, characters[position + 1].offset - characters[position].offset) : found->second);
            ++position;
        }
    }
    return result;
}

}  // namespace engine::text
