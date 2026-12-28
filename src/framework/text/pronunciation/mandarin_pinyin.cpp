#include "engine/framework/text/pronunciation/mandarin_pinyin.h"

#include "engine/framework/text/TN/frontend.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/pronunciation/jieba_segmenter.h"
#include "engine/framework/text/preparation.h"

#include "engine/framework/runtime/errors.h"

#include <utf8proc.h>

#include <algorithm>
#include <array>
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
        for (const auto & syllable : syllables) {
            if (syllable.as_string().empty())
                throw std::runtime_error("Mandarin pinyin: empty syllable for " + word);
            result.push_back(syllable.as_string());
        }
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
    const auto length = count_codepoints(word);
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

std::vector<std::string> MandarinPinyinReader::read_word(const io::json::Value::Object & dictionary,
    std::u32string_view word, const std::function<std::string(size_t)> & resolve) {
    if (word.size() > 1) {
        auto phrase = lookup_word(dictionary, utf32_to_utf8(word));
        if (!phrase.empty()) {
            if (phrase.size() != word.size())
                throw std::runtime_error("Mandarin pinyin: one pronunciation per character required for " + utf32_to_utf8(word));
            return phrase;
        }
    }
    std::vector<std::string> result;
    result.reserve(word.size());
    for (size_t i = 0; i < word.size(); ++i) {
        auto reading = resolve(i);
        if (!reading.empty()) {
            result.push_back(std::move(reading));
            continue;
        }
        auto key = utf32_to_utf8(word.substr(i, 1));
        const auto found = dictionary.find(key);
        if (found == dictionary.end()) result.push_back(std::move(key));
        else append_pronunciation(found->second, key, result);
        if (result.size() != i + 1)
            throw std::runtime_error("Mandarin pinyin: single-character pronunciation required for " + key);
    }
    return result;
}

void MandarinPinyinReader::add_phrase(const std::string & phrase, std::vector<std::string> syllables) {
    index_phrase(phrase, syllables.size());
    phrases_[phrase] = std::move(syllables);
}

void MandarinPinyinReader::index_phrase(const std::string & phrase, size_t count) {
    const auto length = count_codepoints(phrase);
    if (length == 0 || length != count)
        throw std::runtime_error("Mandarin pinyin: one pronunciation per character required for " + phrase);
    auto & maximum = max_length_by_first_[first_codepoint(phrase)];
    maximum = (std::max)(maximum, length);
}

MandarinPinyinReader::MandarinPinyinReader(Dictionary dictionary)
    : characters_(std::move(dictionary.characters)), phrases_(std::move(dictionary.phrases)) {
    for (const auto & [phrase, readings] : phrases_) {
        index_phrase(phrase, readings.size());
    }
}

MandarinPinyinReader::MandarinPinyinReader(const io::json::Value::Object & words) {
    for (const auto & [word, value] : words) {
        std::vector<std::string> syllables;
        append_pronunciation(value, word, syllables);
        if (syllables.size() == 1 && count_codepoints(word) == 1)
            characters_.emplace(first_codepoint(word), std::move(syllables.front()));
        else
            add_phrase(word, std::move(syllables));
    }
}

MandarinPinyinReader::MandarinPinyinReader(const io::json::Value::Object & characters,
    const io::json::Value::Object & phrases) {
    characters_.reserve(characters.size());
    for (const auto & [key, value] : characters) {
        std::vector<std::string> syllables;
        append_pronunciation(value, key, syllables);
        if (count_codepoints(key) != 1 || syllables.size() != 1)
            throw std::runtime_error("Mandarin pinyin: expected one character and one reading for " + key);
        characters_.emplace(first_codepoint(key), std::move(syllables.front()));
    }
    phrases_.reserve(phrases.size());
    for (const auto & [word, value] : phrases) {
        std::vector<std::string> syllables;
        append_pronunciation(value, word, syllables);
        add_phrase(word, std::move(syllables));
    }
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
        add_phrase(phrase, std::move(syllables));
    }
    if (phrases.bad()) throw std::runtime_error("Mandarin pinyin: failed to read " + phrase_path.string());
}

namespace {
// pypinyin 0.55.0 (MIT, see docs/framework/pypinyin-LICENSE.txt).
// Its RE_HANS includes private-use characters and partial extension blocks.
bool is_han(char32_t cp) {
    return cp == 0x3007 || (cp >= 0xe815 && cp <= 0xe864) ||
        cjk_extension_a_block.contains(cp) || is_cjk_unified_ideograph(cp) ||
        cjk_compatibility_ideographs_block.contains(cp) || cjk_extension_b_block.contains(cp) ||
        (cp >= 0x2a703 && cp <= 0x2b81d) || (cp >= 0x2b825 && cp <= 0x2bf6e) ||
        (cp >= 0x2c029 && cp <= 0x2ce93) || cp == 0x2d016 || (cp >= 0x2d11b && cp <= 0x2ebd9) ||
        (cp >= 0x2f80a && cp <= 0x2fa1f) || (cp >= 0x30000 && cp <= 0x3134a) ||
        (cp >= 0x31350 && cp <= 0x32389);
}

size_t run_end(const std::vector<CodepointSpan> & spans, size_t i) {
    const bool han = is_han(spans[i].codepoint);
    do { ++i; } while (i < spans.size() && is_han(spans[i].codepoint) == han);
    return i;
}

constexpr std::u32string_view mandarin_digits = U"零〇一二三四五六七八九十";

void resolve_third_tone(char & tone, char next) {
    if (tone == '3' && next == '3') tone = '2';
}

// pypinyin's trailing-run policy differs from prosodic foot and group sandhi.
void pypinyin_sandhi(const CodepointSpan * word, std::string * readings, size_t size) {
    // ToneSandhiMixin counts the trailing third tones, then changes that
    // many minus one from the left. It does not change every adjacent pair.
    size_t trailing = 0;
    while (trailing < size && readings[size - trailing - 1].back() == '3') ++trailing;
    for (size_t i = 0; trailing > 1; ++i) {
        if (readings[i].back() == '3') {
            readings[i].back() = '2';
            --trailing;
        }
    }
    for (const auto target : {U'不', U'一'}) {
        for (size_t i = 0; i < size; ++i) {
            if (word[i].codepoint != target) continue;
            auto & tone = readings[i].back();
            if (tone < '1' || tone > '4') continue;
            if (i + 1 < size && readings[i + 1].back() == '4') {
                if (tone == '4') tone = '2';
            } else {
                tone = target == U'一' && i + 1 == size ? '1' : '4';
            }
        }
    }
}

size_t mark_position(const std::string & base) {
    for (const auto cluster : {"iou", "uei", "uen"}) {
        const auto pos = base.find(cluster);
        if (pos != std::string::npos) return pos + (cluster[2] == 'n' ? 0 : 2);
    }
    for (const char c : std::string_view("aoe")) {
        const auto pos = base.find(c);
        if (pos != std::string::npos) return pos;
    }
    for (const auto cluster : {"iu", "ui"}) {
        const auto pos = base.find(cluster);
        if (pos != std::string::npos) return pos + 1;
    }
    for (const char c : std::string_view("iuvnmE")) {
        const auto pos = base.find(c);
        if (pos != std::string::npos) return pos;
    }
    return std::string::npos;
}

std::string standard_final(std::string base, size_t initial) {
    if (base[0] == 'y') {
        base.erase(0, 1);
        if (base[0] == 'u') base[0] = 'v';
        else if (base[0] != 'i' && base != "o") base.insert(0, "i");
    } else if (base[0] == 'w') {
        base.erase(0, 1);
        if (base[0] != 'u' && base != "ong") base.insert(0, "u");
    } else {
        const bool palatal = base.find_first_of("jqx") == 0;
        base.erase(0, initial);
        if (palatal && base[0] == 'u') base[0] = 'v';
    }
    if (base == "iu") return "iou";
    if (base == "ui") return "uei";
    if (base == "un") return "uen";
    constexpr std::string_view finals = " i u v a ia ua o uo e ie ve ai uai ei uei ao iao ou iou an ian uan van "
                                        "en in uen vn ang iang uang eng ing ueng ong iong er E ";
    return finals.find(" " + base + " ") == std::string_view::npos ? "" : base;
}

// pypinyin 0.55.0 style/bopomofo.py (MIT). Collapse digraphs before
// mapping the remaining letters so each symbol has one Zhuyin equivalent.
std::string bopomofo(std::string base, char tone, bool first) {
    if (base == "m" && tone != '5') base = "mu";
    if (base == "n" && tone != '5') base = "N";
    if (base == "r" && tone == '5') base = "er";
    const auto replace = [&](std::string_view from, std::string_view to) {
        const auto pos = base.find(from);
        if (pos != base.npos) base.replace(pos, from.size(), to);
    };
    replace("iu", "iou");
    replace("ui", "uei");
    replace("ong", "ung");
    if (base.front() == 'y') base.replace(0, base[1] == 'i' ? 2 : 1, "i");
    if (base.front() == 'w') base.replace(0, base[1] == 'u' ? 2 : 1, "u");
    replace("iu", "v");
    if (base.find_first_of("jqx") == 0 && base[1] == 'u') base[1] = 'v';
    const auto nasal = base.find_first_of("iuv");
    if (nasal != base.npos && base[nasal + 1] == 'n') base.insert(nasal + 1, "e");
    if (base.find_first_of("zcs") == 0 && base[1] == 'h') {
        base[0] -= 'a' - 'A';
        base.erase(1, base[2] == 'i' ? 2 : 1);
    } else if (base.find_first_of("zcsr") == 0 && base[1] == 'i') {
        base.erase(1, 1);
    }
    replace("ai", "A");
    replace("ei", "I");
    replace("ao", "O");
    replace("ou", "U");
    replace("ang", "K");
    replace("eng", "G");
    replace("an", "M");
    replace("en", "N");
    replace("er", "R");
    replace("eh", "E");
    replace("ie", "iE");
    replace("ve", "vE");

    constexpr std::string_view letters = "bpmfdtnlgkhjqxZCSrzcsiuvaoeEAIOUMNKGR";
    constexpr std::u32string_view symbols = U"ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏㄐㄑㄒㄓㄔㄕㄖㄗㄘㄙㄧㄨㄩㄚㄛㄜㄝㄞㄟㄠㄡㄢㄣㄤㄥㄦ";
    static_assert(letters.size() == symbols.size());
    std::u32string out;
    for (char c : base) {
        const auto pos = letters.find(c);
        if (pos == letters.npos) throw std::runtime_error("Invalid pinyin for Bopomofo: " + base);
        out += symbols[pos];
    }
    if (first) out.resize(1);
    else if (tone != '1') out += U"ˊˇˋ˙"[tone - '2'];
    return utf32_to_utf8(out);
}
}  // namespace

std::string format_pinyin(std::string_view syllable, PinyinOptions options) {
    using namespace normalization;
    using Style = PinyinStyle;
    const auto style = options.style;
    if (syllable.empty()) return {};
    constexpr std::u32string_view accents = U"\u0304\u0301\u030c\u0300";
    std::string base;
    char tone = '5';
    // One byte per vowel internally so that mark positions survive ü and ê.
    if (std::all_of(syllable.begin(), syllable.end(), [](unsigned char c) { return c < 128; })) {
        base = syllable;
    } else {
        for (auto cp : utf8_to_utf32(normalize_unicode(syllable, UnicodeForm::NFD))) {
            const auto index = accents.find(cp);
            if (index != accents.npos) tone = static_cast<char>('1' + index);
            else if (cp == 0x308 && !base.empty() && base.back() == 'u') base.back() = 'v';
            else if (cp == 0x302 && !base.empty() && base.back() == 'e') base.back() = 'E';
            else if (cp < 128) base.push_back(static_cast<char>(cp));
            else return std::string(syllable);
        }
    }
    const bool zhuyin = style == Style::Bopomofo || style == Style::BopomofoFirst;
    if (const auto pos = base.find_first_of(zhuyin ? "012345" : "12345"); pos != base.npos) {
        tone = base[pos] == '0' ? '5' : base[pos];
        base.erase(pos, 1);
    }
    if (base.empty()) return {};
    if (zhuyin) {
        return bopomofo(std::move(base), tone, style == Style::BopomofoFirst);
    }
    if (style == Style::FirstLetter) base.resize(1);
    if (style == Style::Initials || style == Style::Finals || style == Style::FinalsTone ||
        style == Style::FinalsTone2 || style == Style::FinalsTone3) {
        size_t initial = base.find_first_of("bpmfdtnlgkhjqxrzcs") == 0 ||
                         (!options.strict && base.find_first_of("yw") == 0);
        if (base.find_first_of("zcs") == 0 && base[1] == 'h') initial = 2;
        if (style == Style::Initials) {
            // Initials are matched on the input spelling, before removing marks.
            if (syllable.front() != base.front()) return {};
            return base.substr(0, initial);
        }
        if (options.strict) base = standard_final(base, initial);
        else if (initial < base.size()) base.erase(0, initial);
        if (base.empty()) return {};
    }
    const bool marked = style == Style::Tone || style == Style::FinalsTone;
    if (tone != '5' || options.neutral_tone_with_five) {
        if (style == Style::Tone3 || style == Style::FinalsTone3) base.push_back(tone);
        if (style == Style::Tone2 || style == Style::FinalsTone2) {
            const auto pos = mark_position(base);
            if (pos != base.npos) base.insert(pos + 1, 1, tone);
            else if (tone != '5') base.push_back(tone);
        }
    }
    const auto index = marked && tone != '5' ? mark_position(base) : std::string::npos;
    if (marked || options.v_to_u) {
        if (auto pos = base.find('v'); pos != base.npos) base.replace(pos, 1, "ü");
    }
    if (auto pos = base.find('E'); pos != base.npos) base.replace(pos, 1, "ê");
    if (marked && tone != '5' && index == std::string::npos) base.push_back(tone);
    if (index != std::string::npos) {
        auto letters = utf8_to_utf32(base);
        letters.insert(index + 1, 1, accents[tone - '1']);
        return normalize_unicode(utf32_to_utf8(letters), UnicodeForm::NFC);
    }
    return base;
}

const std::vector<std::string> * MandarinPinyinReader::match(const CodepointSpan * start, size_t available) const {
    const auto limit = max_length_by_first_.find(start->codepoint);
    if (limit == max_length_by_first_.end()) return nullptr;
    for (size_t n = (std::min)(available, limit->second); n > 0; --n) {
        const auto found = phrases_.find(std::string(start->text.data(), start[n - 1].end - start->start));
        if (found != phrases_.end()) return &found->second;
    }
    return nullptr;
}

std::vector<std::string> MandarinPinyinReader::split_runs(std::string_view text) {
    const auto spans = codepoint_spans(text);
    std::vector<std::string> runs;
    for (size_t i = 0; i < spans.size();) {
        const auto start = spans[i].start;
        i = run_end(spans, i);
        runs.emplace_back(text.substr(start, spans[i - 1].end - start));
    }
    return runs;
}

std::vector<std::string> MandarinPinyinReader::segment(std::string_view text) const {
    const auto spans = codepoint_spans(text);
    std::vector<std::string> words;
    for (size_t i = 0; i < spans.size();) {
        const auto * phrase = match(&spans[i], spans.size() - i);
        const size_t n = phrase ? phrase->size() : 1;
        words.emplace_back(text.substr(spans[i].start, spans[i + n - 1].end - spans[i].start));
        i += n;
    }
    return words;
}

void MandarinPinyinReader::convert(std::string_view text, bool word, const PinyinOptions * options,
    std::vector<std::string> & output) const {
    const auto spans = codepoint_spans(text);
    for (size_t i = 0, end = 0; i < spans.size();) {
        if (i == end) {
            end = spans.size();
            if (options) {
                end = run_end(spans, i);
                if (!is_han(spans[i].codepoint)) {
                    output.emplace_back(text.substr(spans[i].start, spans[end - 1].end - spans[i].start));
                    i = end;
                    continue;
                }
            }
        }
        const bool exact = word && i == 0 && end == spans.size();
        const std::vector<std::string> * phrase = nullptr;
        if (exact) {
            const auto found = phrases_.find(std::string(text));
            if (found != phrases_.end()) phrase = &found->second;
        } else {
            phrase = match(&spans[i], end - i);
        }
        const size_t n = exact ? spans.size() : (phrase ? phrase->size() : 1);
        const auto first = output.size();
        if (phrase) {
            output.insert(output.end(), phrase->begin(), phrase->end());
        } else {
            for (size_t j = i; j < i + n; ++j) {
                const auto found = characters_.find(spans[j].codepoint);
                if (found == characters_.end()) output.emplace_back(spans[j].text);
                else if (found->second.empty()) throw std::runtime_error("Mandarin pinyin: empty character pronunciation");
                else output.push_back(found->second);
            }
        }
        if (options) {
            for (size_t j = first; j < output.size(); ++j) {
                const auto & value = output[j];
                if (value != spans[i + j - first].text && (value.size() < 2 || value.back() < '1' || value.back() > '5'))
                    throw std::runtime_error("Mandarin pinyin: expected TONE3 with tones 1-5, got " + value);
            }
            if (options->tone_sandhi) pypinyin_sandhi(&spans[i], output.data() + first, n);
            const bool format = options->style != PinyinStyle::Tone3 || !options->neutral_tone_with_five || options->v_to_u;
            for (size_t j = first; format && j < output.size(); ++j) {
                auto & value = output[j];
                if (value == spans[i + j - first].text) continue;
                // The upstream initials converter receives marked syllables (e.g. ń).
                if (options->style == PinyinStyle::Initials) value = format_pinyin(value, {PinyinStyle::Tone});
                value = format_pinyin(value, *options);
            }
        }
        i += n;
    }
}

std::vector<PinyinReading> MandarinPinyinReader::pronounce(
    std::string_view text, const JiebaSegmenter & segmenter, HanCoverage coverage) const {
    const auto spans = codepoint_spans(text);
    using Kind = PinyinReading::Kind;
    const auto han = [coverage](char32_t cp) {
        return coverage == HanCoverage::UnifiedIdeographs ? is_cjk_unified_ideograph(cp) : is_han(cp);
    };
    std::vector<PinyinReading> result;
    result.reserve(spans.size());
    std::vector<std::string> readings;
    for (size_t i = 0; i < spans.size();) {
        if (!han(spans[i].codepoint)) {
            result.push_back({std::string(spans[i].text), Kind::Literal, false});
            ++i;
            continue;
        }
        const auto start = spans[i].start;
        size_t end = i + 1;
        while (end < spans.size() && han(spans[end].codepoint)) ++end;
        const PinyinOptions options;
        for (const auto & word : segmenter.cut(text.substr(start, spans[end - 1].end - start))) {
            readings.clear();
            convert(word, false, &options, readings);
            if (readings.empty() || readings.size() > end - i)
                throw std::runtime_error("Mandarin segmentation does not align with the input");
            bool first = true;
            for (auto & reading : readings) {
                const auto kind = reading == spans[i++].text ? Kind::Unresolved : Kind::Syllable;
                result.push_back({std::move(reading), kind, first});
                first = false;
            }
        }
        if (i != end) throw std::runtime_error("Mandarin segmentation omitted input characters");
    }
    return result;
}

namespace {
void append_pinyin_phones(std::vector<std::string> & output, std::string syllable, bool erhua) {
    if (syllable.empty() || syllable.back() < '1' || syllable.back() > '5')
        throw runtime::InvalidRequestError("Cannot pronounce " + syllable + ". Supply phonemes.");
    static const std::array<std::string, 5> tones{"˥", "˧˥", "˨˩˦", "˥˩", ""};
    const auto & letters = tones[syllable.back() - '1'];
    syllable.pop_back();
    static const std::unordered_map<std::string, std::array<std::string, 2>> syllabic{
        {"m", {"", "m̩"}}, {"n", {"", "n̩"}}, {"ng", {"", "ŋ̍"}},
        {"hm", {"x", "m̩"}}, {"hn", {"x", "n̩"}}, {"hng", {"x", "ŋ̍"}}};
    if (const auto found = syllabic.find(syllable); found != syllabic.end()) {
        if (!found->second[0].empty()) output.push_back(found->second[0]);
        output.push_back(found->second[1] + letters);
        return;
    }
    static const std::unordered_map<std::string, std::string> initials{
        {"b", "p"}, {"p", "pʰ"}, {"m", "m"}, {"f", "f"}, {"d", "t"}, {"t", "tʰ"},
        {"n", "n"}, {"l", "l"}, {"g", "k"}, {"k", "kʰ"}, {"h", "x"}, {"j", "tɕ"},
        {"q", "tɕʰ"}, {"x", "ɕ"}, {"zh", "ʈʂ"}, {"ch", "ʈʂʰ"}, {"sh", "ʂ"},
        {"r", "ʐ"}, {"z", "ts"}, {"c", "tsʰ"}, {"s", "s"}};
    static const std::unordered_map<std::string, std::array<std::string, 3>> finals{
        {"a", {"", "a", ""}}, {"o", {"", "o", ""}}, {"e", {"", "ɤ", ""}}, {"ê", {"", "ɛ", ""}},
        {"ai", {"", "ai", ""}}, {"ei", {"", "ei", ""}}, {"ao", {"", "au", ""}}, {"ou", {"", "ou", ""}},
        {"an", {"", "a", "n"}}, {"en", {"", "ə", "n"}}, {"ang", {"", "ɑ", "ŋ"}},
        {"eng", {"", "ə", "ŋ"}}, {"ong", {"", "ʊ", "ŋ"}}, {"er", {"", "ɚ", ""}},
        {"i", {"", "i", ""}}, {"ia", {"j", "a", ""}}, {"ie", {"j", "ɛ", ""}}, {"io", {"j", "o", ""}},
        {"iao", {"j", "au", ""}}, {"iu", {"j", "ou", ""}}, {"iou", {"j", "ou", ""}},
        {"ian", {"j", "ɛ", "n"}}, {"in", {"", "i", "n"}}, {"iang", {"j", "ɑ", "ŋ"}},
        {"ing", {"", "i", "ŋ"}}, {"iong", {"j", "ʊ", "ŋ"}},
        {"u", {"", "u", ""}}, {"ua", {"w", "a", ""}}, {"uo", {"w", "o", ""}}, {"uai", {"w", "ai", ""}},
        {"ui", {"w", "ei", ""}}, {"uei", {"w", "ei", ""}}, {"uan", {"w", "a", "n"}},
        {"un", {"w", "ə", "n"}}, {"uen", {"w", "ə", "n"}}, {"uang", {"w", "ɑ", "ŋ"}}, {"ueng", {"w", "ə", "ŋ"}},
        {"ü", {"", "y", ""}}, {"üe", {"ɥ", "ɛ", ""}}, {"üan", {"ɥ", "ɛ", "n"}}, {"ün", {"", "y", "n"}}};
    std::string initial = syllable.substr(0, 2);
    if (initial != "zh" && initial != "ch" && initial != "sh") initial = syllable.substr(0, 1);
    std::string final;
    if (initial == "y" || initial == "w") {
        final = syllable.substr(1);
        if (initial == "y") {
            if (final.rfind("u", 0) == 0) final.replace(0, 1, "ü");
            else if (final.rfind("i", 0) != 0) final = "i" + final;
        } else if (final != "u") final = "u" + final;
        initial.clear();
    } else if (initials.count(initial)) {
        final = syllable.substr(initial.size());
        if ((initial == "j" || initial == "q" || initial == "x") && final.rfind("u", 0) == 0) final.replace(0, 1, "ü");
    } else { initial.clear(); final = syllable; }
    const auto found = finals.find(final);
    if (found == finals.end()) throw runtime::InvalidRequestError("Unsupported pinyin: " + syllable);
    auto [medial, nucleus, coda] = found->second;
    if (final == "i" && (initial == "z" || initial == "c" || initial == "s")) nucleus = "ɹ̩";
    else if (final == "i" && (initial == "zh" || initial == "ch" || initial == "sh" || initial == "r")) nucleus = "ɻ̩";
    else if (final == "o" && (initial == "b" || initial == "p" || initial == "m" || initial == "f")) medial = "w";
    if (erhua) {
        if (nucleus == "ɹ̩" || nucleus == "ɻ̩") {
            nucleus = "ɚ";
            coda.clear();
        } else {
            if (nucleus == "ai") nucleus = "a";
            else if (nucleus == "ei") nucleus = "ə";
            coda = "ɻ";
        }
    }
    if (!initial.empty()) output.push_back(initials.at(initial));
    if (!medial.empty()) output.push_back(medial);
    output.push_back(nucleus + letters);
    if (!coda.empty()) output.push_back(coda);
}

// Adjacent third tones resolve inside each two-syllable foot first,
// then across feet within a word and finally across word boundaries.
void clause_tones(std::u32string_view chars, const std::vector<size_t> & ends,
                  const JiebaSegmenter & segmenter, std::vector<std::string> & syllables) {
    std::vector<size_t> internal;
    constexpr std::u32string_view numbers = U"零〇一二三四五六七八九十百千万亿两第";
    // VoXtream MandarinG2P: these suffixes preserve the citation tone of 一.
    constexpr std::u32string_view fixed = U"月号楼级等流";
    size_t begin = 0;
    for (auto end : ends) {
        for (size_t i = begin; i + 1 < chars.size() && i < end; ++i) {
            if (chars[i] != U'一' && chars[i] != U'不') continue;
            auto & tone = syllables[i].back();
            const auto next = syllables[i + 1].back();
            if (i && chars[i - 1] == chars[i + 1]) tone = '5';
            else if (chars[i] == U'不') {
                if (next == '4') tone = '2';
            } else if ((i && numbers.find(chars[i - 1]) != numbers.npos) ||
                       mandarin_digits.find(chars[i + 1]) != mandarin_digits.npos || fixed.find(chars[i + 1]) != fixed.npos ||
                       (i > begin && i + 1 == end)) tone = '1';
            else if (next == '4' || (next == '5' && (chars[i + 1] == U'个' || chars[i + 1] == U'個'))) tone = '2';
            else tone = '4';
        }
        size_t foot = begin;
        if (end - begin == 3 && segmenter.contains_word(utf32_to_utf8(chars.substr(begin + 1, 2))) &&
            !segmenter.contains_word(utf32_to_utf8(chars.substr(begin, 2)))) ++foot;
        for (; foot < end; foot += 2) {
            if (foot != begin) internal.push_back(foot);
            if (foot + 1 < end) resolve_third_tone(syllables[foot].back(), syllables[foot + 1].back());
        }
        begin = end;
    }
    const auto resolve = [&](const std::vector<size_t> & boundaries) {
        for (auto it = boundaries.rbegin(); it != boundaries.rend(); ++it) {
            const auto i = *it;
            if (i < chars.size()) resolve_third_tone(syllables[i - 1].back(), syllables[i].back());
        }
    };
    resolve(internal);
    resolve(ends);
}
} // namespace

std::string MandarinPinyinReader::pinyin_text(std::string_view input, const JiebaSegmenter & segmenter,
    PinyinOptions options) const {
    std::string result;
    result.reserve(input.size());
    for (const auto & unit : lazy_pinyin(segmenter.cut(input), options)) {
        if (unit.empty() || unit == " ") continue;
        if (unit == "。") {
            result += '.';
            continue;
        }
        if (!result.empty() && std::string_view(",.!?:;").find(unit) == std::string_view::npos)
            result += ' ';
        result += unit;
    }
    return result;
}

std::vector<SpeechWord> MandarinPinyinReader::ipa_words(const std::vector<normalization::Span> & spans,
    const JiebaSegmenter & segmenter) const {
    // Lexical 儿 (child), as distinguished from a rhotic suffix by MandarinG2P.
    static constexpr std::u32string_view lexical_er[] = {
        U"女儿", U"婴儿", U"幼儿", U"胎儿", U"孤儿", U"男儿", U"健儿", U"少儿", U"小儿", U"生儿", U"血儿",
        U"宠儿", U"弃儿", U"患儿", U"妻儿", U"产儿", U"能儿", U"运儿", U"侄儿", U"孙儿", U"病儿"};
    std::vector<SpeechWord> result;
    PinyinOptions options;
    options.v_to_u = true;
    std::vector<std::string> words;
    // Phrase lookup spans word boundaries, while sandhi and IPA emission
    // retain the segmentation of each lexical word and TN expansion.
    const auto flush = [&] {
        if (words.empty()) return;
        std::string run;
        for (const auto & word : words) run += word;
        auto syllables = lazy_pinyin(run, options);
        const auto chars = utf8_to_utf32(run);
        std::vector<size_t> ends;
        size_t count = 0;
        for (const auto & word : words) {
            count += count_codepoints(word);
            ends.push_back(count);
        }
        if (count != chars.size() || count != syllables.size())
            throw std::runtime_error("Mandarin phrase and word spans disagree");
        clause_tones(chars, ends, segmenter, syllables);
        size_t begin = 0;
        for (size_t w = 0; w < words.size(); ++w) {
            const auto end = ends[w];
            const bool erhua = end - begin > 1 && chars[end - 1] == U'儿' &&
                syllables[end - 1].size() == 3 && syllables[end - 1].compare(0, 2, "er") == 0 &&
                std::find(std::begin(lexical_er),
                    std::end(lexical_er), std::u32string_view(chars).substr(end - 2, 2)) == std::end(lexical_er);
            SpeechWord word{std::move(words[w])};
            const auto limit = end - erhua;
            word.phones.reserve(4 * (limit - begin)); // initial, medial, nucleus and coda
            for (size_t i = begin; i < limit; ++i)
                append_pinyin_phones(word.phones, std::move(syllables[i]), erhua && i + 1 == limit);
            result.push_back(std::move(word));
            begin = end;
        }
        words.clear();
    };
    const auto segment = [&](std::string_view text) {
        for (const auto & run : split_runs(text)) {
            if (is_han(first_codepoint(run))) {
                for (auto & word : segmenter.cut(run)) words.push_back(std::move(word));
                continue;
            }
            const auto chars = utf8_to_utf32(run);
            for (size_t i = 0; i < chars.size();) {
                const auto start = i;
                const auto cp = chars[i++];
                if (is_unicode_letter(cp)) {
                    flush();
                    while (i < chars.size() && (is_unicode_letter(chars[i]) || is_unicode_mark(chars[i]))) ++i;
                    result.push_back({utf32_to_utf8(std::u32string_view(chars).substr(start, i - start))});
                } else if (is_unicode_number(cp)) {
                    throw runtime::InvalidRequestError("Mandarin IPA requires verbalized numbers");
                } else if (std::u32string_view(U".,?!").find(cp) != std::u32string_view::npos) {
                    flush();
                    if (!result.empty()) result.back().mark = static_cast<char>(cp);
                } else if (!is_unicode_whitespace(cp)) {
                    // Punctuation joins a clause. Symbols interrupt sandhi.
                    const auto category = utf8proc_category(cp);
                    if (category < UTF8PROC_CATEGORY_PC || category > UTF8PROC_CATEGORY_PO) flush();
                }
            }
        }
    };
    for (const auto & span : spans) {
        if (span.text.empty()) continue;
        if (span.quantity) words.push_back(span.text);
        else segment(span.text);
    }
    flush();
    return result;
}

std::string MandarinPinyinReader::ipa_text(std::string_view input,
    const JiebaSegmenter & segmenter, const io::json::Value::Object & inventory, HanCoverage coverage) const {
    using Kind = PinyinReading::Kind;
    std::string output;
    bool in_word = false;
    for (const auto & reading : pronounce(input, segmenter, coverage)) {
        if (reading.kind == Kind::Literal) {
            output += reading.value;
            in_word = false;
            continue;
        }
        if (reading.kind == Kind::Unresolved)
            throw std::runtime_error("Missing Chinese pronunciation for " + reading.value);
        const auto phone = inventory.find(reading.value);
        if (phone == inventory.end())
            throw std::runtime_error("Missing Chinese pinyin mapping: " + reading.value);
        if (in_word && reading.word_start) output += ' ';
        output += phone->second.as_string();
        in_word = true;
    }
    return output;
}

void apply_mandarin_tone_sandhi(std::u32string_view word, std::vector<std::string> & readings,
    const std::vector<MandarinToneOverride> & overrides, std::u32string_view numeric_characters) {
    for (const auto & rule : overrides) {
        if (rule.index >= rule.pattern.size() || rule.tone < 1 || rule.tone > 5)
            throw std::invalid_argument("Mandarin tone override requires a valid pattern index and tone 1-5");
    }
    if (word.size() != readings.size())
        throw std::runtime_error("Mandarin sandhi requires one reading per character");
    for (size_t i = 0; i < word.size(); ++i) {
        const auto & value = readings[i];
        if (value.size() >= 2 && value.back() >= '0' && value.back() <= '5') continue;
        if (value != utf32_to_utf8(word.substr(i, 1)))
            throw std::runtime_error("Invalid numbered pinyin: " + value);
    }

    // The caller supplies the prosodic group. Scan left to right so the
    // following syllable still carries its underlying tone.
    const bool numeric = word.find(U'一') != word.npos &&
        std::any_of(word.begin(), word.end(), [&](char32_t cp) {
            return cp != U'一' && (is_unicode_number(cp) || mandarin_digits.find(cp) != mandarin_digits.npos ||
                numeric_characters.find(cp) != word.npos);
        });
    for (size_t i = 0; i < word.size(); ++i) {
        auto & tone = readings[i].back();
        if (tone < '0' || tone > '5') continue;
        if (word[i] == U'一' && numeric && (i != 0 || mandarin_digits.find(word[1]) != mandarin_digits.npos)) {
            tone = '1';
            continue;
        }
        if (i + 1 == word.size()) break;
        const auto next = readings[i + 1].back();
        if (next < '0' || next > '5') continue;
        resolve_third_tone(tone, next);
        if (word[i] != U'一' && word[i] != U'不') continue;
        if (i && word[i - 1] == word[i + 1] && word[i] != word[i - 1] && !numeric) {
            tone = '5';
        } else if (word[i] == U'不') {
            const bool medial = word.size() == 3 && i == 1 && word[0] != U'不' && word[2] != U'不';
            if (medial && readings[i].compare(0, 2, "bu") == 0) {
                tone = '5';
            } else if (next == '4' && word != U"不字" && word[i + 1] != U'不') {
                tone = '2';
            }
        } else if ((i && word[i - 1] == U'第') ||
                   (i == 0 && std::u32string_view(U"月日号").find(word[1]) != word.npos)) {
            tone = '1';
        } else if (numeric || (next >= '1' && next <= '4')) {
            tone = next == '4' || (numeric && (next == '5' || next == '0')) ? '2' : '4';
        }
    }

    for (const auto & rule : overrides) {
        if (rule.pattern.size() > word.size()) continue;
        const size_t start = rule.match == MandarinToneOverride::Match::Prefix ? 0 : word.size() - rule.pattern.size();
        if (word.substr(start, rule.pattern.size()) != rule.pattern) continue;
        if (std::find(rule.exclusions.begin(), rule.exclusions.end(), word) != rule.exclusions.end()) continue;
        auto & reading = readings[start + rule.index];
        if (reading.size() >= 2 && reading.back() >= '0' && reading.back() <= '5')
            reading.back() = static_cast<char>('0' + rule.tone);
    }
}

std::vector<std::string> MandarinPinyinReader::read_text(const std::string & text) const {
    std::vector<std::string> output;
    convert(text, false, nullptr, output);
    return output;
}

std::vector<std::string> MandarinPinyinReader::lazy_pinyin(std::string_view text, PinyinOptions options) const {
    std::vector<std::string> output;
    convert(text, false, &options, output);
    return output;
}

std::vector<std::string> MandarinPinyinReader::lazy_pinyin(
    const std::vector<std::string> & words, PinyinOptions options) const {
    std::vector<std::string> output;
    for (const auto & word : words) convert(word, true, &options, output);
    return output;
}

}  // namespace engine::text
