#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace engine::models::chatterbox {

struct ChatterboxEnglishTokenizerModel;

std::shared_ptr<const ChatterboxEnglishTokenizerModel> load_chatterbox_english_tokenizer(
    const std::filesystem::path & tokenizer_path);

// The data the multilingual tokenizer reads for Chinese and Japanese. Each file is
// read the first time its language is encoded, so a session that never sees one of
// these languages never loads its data.
struct ChatterboxMultilingualTextResources {
    // Cangjie5_TC.json from the checkpoint: Chinese is written as Cangjie codes.
    // Without it Chinese is refused.
    std::filesystem::path cangjie_mapping;
    // chatterbox-ja.dict, written by tools/gguf/chatterbox/chatterbox_ja_dict_prepare.py:
    // the readings of Japanese words written with kanji. Without it Japanese is
    // accepted in kana only.
    std::filesystem::path japanese_dictionary;
};

std::shared_ptr<const ChatterboxEnglishTokenizerModel> load_chatterbox_multilingual_tokenizer(
    const std::filesystem::path & tokenizer_path,
    const ChatterboxMultilingualTextResources & resources);

std::string normalize_chatterbox_tts_text(const std::string & text, bool multilingual);
std::vector<std::string> supported_chatterbox_language_codes();
std::string normalize_chatterbox_language_code(const std::string & language);
bool chatterbox_language_uses_multilingual_t3(const std::string & language);

std::vector<int32_t> encode_chatterbox_english_text(
    const ChatterboxEnglishTokenizerModel & tokenizer,
    const std::string & text);
std::vector<int32_t> encode_chatterbox_multilingual_text(
    const ChatterboxEnglishTokenizerModel & tokenizer,
    const std::string & text,
    const std::string & language);

int32_t chatterbox_english_start_token_id(const ChatterboxEnglishTokenizerModel & tokenizer);
int32_t chatterbox_english_stop_token_id(const ChatterboxEnglishTokenizerModel & tokenizer);

}  // namespace engine::models::chatterbox
