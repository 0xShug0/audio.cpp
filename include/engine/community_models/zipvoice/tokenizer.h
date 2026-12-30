#pragma once

// ZipVoice supports direct codepoints, eSpeak and the mixed-language
// EmiliaTokenizer (zipvoice/tokenizer/tokenizer.py). Chinese segments are
// converted with baked pypinyin tables (tone3 syllables split into
// initial+"0" / final+tone tokens, e.g. "w0 o3") plus run-time tone sandhi;
// English segments are phonemized with eSpeak-ng; <pin3yin1> overrides use
// the same syllable formatter. Output token ids follow tokens.txt with OOV
// tokens skipped, exactly like the reference.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::audio {
class EspeakPhonemizer;
}

namespace engine::text {
class JiebaSegmenter;
class MandarinPinyinReader;
}

namespace engine::models::zipvoice {

class ZipVoiceTokenizer {
public:
    struct EspeakConfig {
        std::string library_path;  // optional: libespeak-ng path
        std::string data_path;     // optional: espeak-ng data directory
        std::string lang = "en-us";
    };

    // Frontend table locations. The spec-registered resource bundle hands
    // over materialized GGUF-embedded sidecars; development directories and
    // direct API callers fill the paths from the model directory.
    struct TablePaths {
        std::filesystem::path chars;       // zh_chars.tsv
        std::filesystem::path phrases;     // zh_phrases.tsv
        std::filesystem::path jieba_dict;  // zh_jieba_dict.txt
        std::filesystem::path hmm_model;   // zh_hmm_model.txt

        // Loose-file layout: everything in one model directory.
        static TablePaths from_model_dir(const std::filesystem::path & dir) {
            return {dir / "zh_chars.tsv", dir / "zh_phrases.tsv",
                    dir / "zh_jieba_dict.txt",
                    dir / "zh_hmm_model.txt"};
        }
    };

    explicit ZipVoiceTokenizer(const std::filesystem::path & tokens_path);
    ~ZipVoiceTokenizer();

    void set_mandarin_tables(TablePaths tables);
    std::optional<int32_t> token_id(const std::string & token) const;
    // The owning session serializes access to lazy pronunciation resources.
    std::vector<int32_t> encode(const std::string & text, const std::string & mode,
                                const EspeakConfig & espeak, bool text_normalization = false);

private:
    std::vector<std::string> mandarin_readings(const std::string & text);
    std::string phonemize(const std::string & text, const EspeakConfig & config);

    std::unordered_map<std::string, int32_t> vocab_;
    TablePaths tables_;
    EspeakConfig espeak_;
    std::unique_ptr<audio::EspeakPhonemizer> phonemizer_;
    std::unique_ptr<text::MandarinPinyinReader> pinyin_;
    std::unique_ptr<text::JiebaSegmenter> segmenter_;
};

}  // namespace engine::models::zipvoice
