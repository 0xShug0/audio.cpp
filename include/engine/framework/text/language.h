#pragma once

#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace engine::text {

enum class LanguageFormat { Tag, ISO2, ISO3, Name, LowerName };

std::string language_key(std::string_view input);
std::string_view base_language(std::string_view key, std::string_view separators = "-_");
int language_index(const std::vector<std::string> & codes, std::string_view code);

// Checkpoint ids are exact. Names are looked up separately from ids.
class LanguageInventory {
public:
    void add(std::string id, std::string name);
    std::optional<std::string> find(const std::string & name, std::string_view exact_id = {}) const;
private:
    std::unordered_map<std::string, std::string> names_;
    std::unordered_set<std::string> ids_;
};

// Tag preserves optional script and region. Other formats describe the base language.
// Throws std::invalid_argument for unknown input or an unavailable ISO2 code.
// Callers own missing values, automatic detection and request precedence.
std::string resolve_language(std::string_view input, LanguageFormat format = LanguageFormat::Tag);

// Declare once per supported inventory. Each tag accepts its standard names and
// codes. Other locales require an explicit alias. Outputs are opaque model values.
// LanguageMap languages = {{"en-US", "a", {"en", "american"}}, {"en-GB", "b"}, "ja"};
class LanguageMap {
public:
    struct Entry {
        std::string tag;
        std::string output;
        std::vector<std::string> aliases;

        Entry(const char * tag) : tag(tag) {}
        Entry(std::string tag, std::string output, std::vector<std::string> aliases = {});
    };

    LanguageMap(std::initializer_list<Entry> entries);
    // Fixed model contracts accept only the declared spellings, byte for byte.
    // The format selects the default output for entries without an override.
    static LanguageMap exact(std::initializer_list<Entry> entries, LanguageFormat format = LanguageFormat::Tag);
    std::optional<std::string_view> find(std::string_view input) const;
    const std::vector<std::string> & tags() const { return tags_; }
    // Compare mapped outputs. Unknown inputs only match identical literals.
    bool equivalent(std::string_view a, std::string_view b) const;
    std::string resolve(std::string_view input) const;

private:
    LanguageMap(std::initializer_list<Entry> entries, std::optional<LanguageFormat> format);
    std::vector<std::string> tags_;
    bool exact_ = false;
    std::unordered_map<std::string, std::string> values_;
};

}  // namespace engine::text
