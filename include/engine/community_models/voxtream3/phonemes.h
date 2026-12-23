#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/io/json.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::community_models::voxtream3 {

using PhoneRow = std::array<int32_t, 7>;

// Checkpoint-defined factored IPA vocabulary. Punctuation and word boundaries
// belong to the text stream; row() sets only a phoneme's own attributes.
class PhoneVocabulary {
public:
    explicit PhoneVocabulary(const io::json::Value & vocabulary);
    PhoneRow row(const std::string & phoneme) const;

private:
    std::unordered_map<std::string, int32_t> roots_, stress_, tones_, marks_;
    std::vector<std::string> mark_order_;
};

struct TextRows {
    std::vector<PhoneRow> phones;
    std::vector<int32_t> languages;
    std::string last_word;
    int32_t carry_punctuation = 0;
};

class TextFrontend {
public:
    TextFrontend(const io::json::Value & vocabulary, const std::vector<std::string> & languages,
                 const assets::ResourceBundle & resources);
    ~TextFrontend();
    TextRows encode(const std::string & text, const std::string & language, bool ipa = false, bool streaming = false,
                    const std::string & previous = {});
    int32_t language_id(const std::string & language) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::community_models::voxtream3
