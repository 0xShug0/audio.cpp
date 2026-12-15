#include "engine/framework/text/language.h"
#include "engine/framework/io/text.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace engine::text {
std::string language_key(std::string_view input) {
    return io::lowercase_ascii(io::trim_ascii_whitespace(std::string(input)));
}

std::string_view base_language(std::string_view key, std::string_view separators) {
    return key.substr(0, key.find_first_of(separators));
}

int language_index(const std::vector<std::string> & codes, std::string_view code) {
    const auto it = std::find(codes.begin(), codes.end(), code);
    return it == codes.end() ? -1 : static_cast<int>(it - codes.begin());
}

void LanguageInventory::add(std::string id, std::string name) {
    ids_.insert(id);
    names_.emplace(std::move(name), std::move(id));
}

std::optional<std::string> LanguageInventory::find(const std::string & name, std::string_view exact_id) const {
    if (!exact_id.empty() && ids_.count(std::string(exact_id))) return std::string(exact_id);
    const auto it = names_.find(name);
    if (it == names_.end()) return std::nullopt;
    return it->second;
}

namespace {

// ISO 639-1 and 639-3 codes for the shared prompt and pronunciation inventories.
// Keep distinct languages separate even when a checkpoint groups them together.
struct Language {
    std::string_view iso2;
    std::string_view iso3;
    std::string_view name;
    std::string_view bibliographic{};
};

constexpr Language languages[] = {
    {"ar", "ara", "Arabic"}, {"bg", "bul", "Bulgarian"}, {"bn", "ben", "Bengali"},
    {"", "yue", "Cantonese"}, {"zh", "zho", "Chinese", "chi"}, {"hr", "hrv", "Croatian"},
    {"cs", "ces", "Czech", "cze"}, {"da", "dan", "Danish"}, {"nl", "nld", "Dutch", "dut"},
    {"en", "eng", "English"}, {"et", "est", "Estonian"}, {"", "fil", "Filipino"},
    {"fi", "fin", "Finnish"}, {"fr", "fra", "French", "fre"}, {"de", "deu", "German", "ger"},
    {"el", "ell", "Greek", "gre"}, {"he", "heb", "Hebrew"}, {"hi", "hin", "Hindi"},
    {"hu", "hun", "Hungarian"}, {"id", "ind", "Indonesian"}, {"it", "ita", "Italian"},
    {"ja", "jpn", "Japanese"}, {"kk", "kaz", "Kazakh"}, {"ko", "kor", "Korean"},
    {"la", "lat", "Latin"}, {"lv", "lav", "Latvian"}, {"lt", "lit", "Lithuanian"},
    {"mk", "mkd", "Macedonian", "mac"}, {"ms", "msa", "Malay", "may"},
    {"mt", "mlt", "Maltese"}, {"", "cmn", "Mandarin"}, {"no", "nor", "Norwegian"},
    {"nb", "nob", "Norwegian Bokm\u00e5l"}, {"nn", "nno", "Norwegian Nynorsk"},
    {"fa", "fas", "Persian", "per"}, {"pl", "pol", "Polish"}, {"pt", "por", "Portuguese"},
    {"pa", "pan", "Punjabi"}, {"ro", "ron", "Romanian", "rum"}, {"ru", "rus", "Russian"},
    {"sk", "slk", "Slovak", "slo"}, {"sl", "slv", "Slovenian"}, {"es", "spa", "Spanish"},
    {"sv", "swe", "Swedish"}, {"tl", "tgl", "Tagalog"}, {"ta", "tam", "Tamil"},
    {"th", "tha", "Thai"}, {"tr", "tur", "Turkish"}, {"uk", "ukr", "Ukrainian"},
    {"ur", "urd", "Urdu"}, {"vi", "vie", "Vietnamese"}, {"hy", "hye", "Armenian", "arm"},
};

std::string key_for(std::string_view input) {
    auto key = language_key(input);
    std::replace(key.begin(), key.end(), '_', '-');
    return key;
}

const Language * lookup(std::string_view key) {
    static const auto index = [] {
        std::unordered_map<std::string, const Language *> result;
        for (const auto & lang : languages) {
            for (auto spelling : {lang.iso2, lang.iso3, lang.name, lang.bibliographic}) {
                if (!spelling.empty()) result.emplace(key_for(spelling), &lang);
            }
        }
        result.emplace("iw", result.at("he"));
        result.emplace("in", result.at("id"));
        return result;
    }();
    const auto found = index.find(std::string(key));
    return found == index.end() ? nullptr : found->second;
}

// Canonicalize the language part of recognized spellings, leaving model aliases intact.
std::string map_key(std::string_view input) {
    auto key = key_for(input);
    const auto dash = key.find('-');
    const auto base = std::string_view(key).substr(0, dash);
    if (const auto * lang = lookup(base); lang && (dash == std::string::npos || base.size() <= 3))
        key.replace(0, base.size(), lang->iso2.empty() ? lang->iso3 : lang->iso2);
    return key;
}

}  // namespace

std::string resolve_language(std::string_view input, LanguageFormat format) {
    const auto key = key_for(input);
    const auto dash = key.find('-');
    const auto base = std::string_view(key).substr(0, dash);
    const auto * lang = lookup(base);
    if (!lang || (dash != std::string::npos && base.size() > 3))
        throw std::invalid_argument("unsupported language: " + std::string(input));

    std::string tag(lang->iso2.empty() ? lang->iso3 : lang->iso2);
    bool script = false;
    bool region = false;
    for (auto pos = dash; pos != std::string::npos;) {
        const auto next = key.find('-', pos + 1);
        auto part = key.substr(pos + 1, next - pos - 1);
        const bool letters = part.find_first_not_of("abcdefghijklmnopqrstuvwxyz") == std::string::npos;
        if (!script && !region && part.size() == 4 && letters) {
            part.front() -= 'a' - 'A';
            script = true;
        } else if (!region && part.size() == 2 && letters) {
            for (auto & ch : part) ch -= 'a' - 'A';
            region = true;
        } else if (!region && part.size() == 3 && part.find_first_not_of("0123456789") == std::string::npos) {
            region = true;
        } else {
            throw std::invalid_argument("invalid language tag: " + std::string(input));
        }
        tag += '-' + part;
        pos = next;
    }
    switch (format) {
        case LanguageFormat::ISO2:
            if (lang->iso2.empty()) throw std::invalid_argument("no ISO 639-1 code for " + tag);
            return std::string(lang->iso2);
        case LanguageFormat::ISO3: return std::string(lang->iso3);
        case LanguageFormat::LowerName: return io::lowercase_ascii(lang->name);
        case LanguageFormat::Name: return std::string(lang->name);
        case LanguageFormat::Tag: return tag;
    }
    throw std::invalid_argument("invalid language format");
}

LanguageMap::Entry::Entry(std::string tag, std::string output, std::vector<std::string> aliases)
    : tag(std::move(tag)), output(std::move(output)), aliases(std::move(aliases)) {}

LanguageMap::LanguageMap(std::initializer_list<Entry> entries) : LanguageMap(entries, std::nullopt) {}

LanguageMap LanguageMap::exact(std::initializer_list<Entry> entries, LanguageFormat format) {
    return LanguageMap(entries, format);
}

LanguageMap::LanguageMap(std::initializer_list<Entry> entries, std::optional<LanguageFormat> format)
    : exact_(format.has_value()) {
    for (const auto & entry : entries) {
        auto output = entry.output;
        if (output.empty()) {
            output = format == LanguageFormat::Tag ? entry.tag
                : resolve_language(entry.tag, format.value_or(LanguageFormat::Tag));
        }
        const auto add = [&](std::string_view spelling) {
            const auto key = exact_ ? std::string(spelling) : map_key(spelling);
            if (key.empty()) throw std::invalid_argument("empty language alias");
            auto [it, inserted] = values_.emplace(key, output);
            if (!inserted && it->second != output)
                throw std::invalid_argument("conflicting language alias: " + key);
        };
        tags_.push_back(entry.tag);
        add(entry.tag);
        for (const auto & alias : entry.aliases) add(alias);
    }
}

std::optional<std::string_view> LanguageMap::find(std::string_view input) const {
    const auto found = values_.find(exact_ ? std::string(input) : map_key(input));
    if (found == values_.end()) return std::nullopt;
    return found->second;
}

bool LanguageMap::equivalent(std::string_view a, std::string_view b) const {
    if (a == b) return true;
    const auto left = find(a);
    return left && left == find(b);
}

std::string LanguageMap::resolve(std::string_view input) const {
    if (auto value = find(input)) return std::string(*value);
    throw std::invalid_argument("unsupported model language: " + std::string(input));
}

}  // namespace engine::text
