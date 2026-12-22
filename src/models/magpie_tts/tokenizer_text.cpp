#include "engine/models/magpie_tts/tokenizer_text.h"
#include "engine/framework/io/text.h"
#include "engine/framework/io/filesystem.h"
#include "engine/framework/text/language.h"
#include "engine/framework/text/text_normalization.h"

#include "engine/framework/text/chunking.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/text/preparation.h"
#include "engine/framework/text/pronunciation/mandarin_pinyin.h"
#include "engine/framework/text/pronunciation/jieba_segmenter.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace engine::models::magpie_tts {
namespace {

namespace fs = std::filesystem;

struct IpaConfig {
    std::string tokenizer_name;
    int32_t offset = 0;
    std::string dict_hint;
    std::string heteronym_hint;
    std::string locale = "en-US";
    std::string grapheme_case = "upper";
    std::string grapheme_prefix;
    bool pad_with_space = false;
};

namespace prep = text::normalization;
const prep::PreparationOptions uppercase{prep::UnicodeForm::Preserve, prep::Whitespace::Preserve, prep::LetterCase::Upper};

// IPA lookup has a restricted case map. Full Unicode uppercase changes
// Spanish and Portuguese dictionary hits and can discard fallback graphemes.
std::string ipa_dictionary_key(std::string word) {
    bool ascii = true;
    for (char & ch : word) {
        if (text::ascii_lower.contains(static_cast<unsigned char>(ch))) ch -= 'a' - 'A';
        else if (static_cast<unsigned char>(ch) >= 128) ascii = false;
    }
    if (ascii) return word;
    static const std::vector<text::CodepointReplacement> accents = {
        {{U'ä', U'ä'}, "Ä"}, {{U'ö', U'ö'}, "Ö"}, {{U'ü', U'ü'}, "Ü"}, {{U'ß', U'ß'}, "ẞ"},
        {{U'é', U'é'}, "É"}, {{U'è', U'è'}, "È"}, {{U'ê', U'ê'}, "Ê"}, {{U'à', U'à'}, "À"}, {{U'á', U'á'}, "Á"},
    };
    return text::replace_codepoints(word, accents);
}

std::vector<std::string> exact_ipa_tokens(const std::string & tokenizer_name) {
    if (tokenizer_name == "english_phoneme") {
        return {
            "!", "\"", "'", "(", ")", ",", "-", ".", "/", "0", "1", "2", "3", "4", "5", "6",
            "7", "8", "9", ":", ";", "?", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
            "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
            "[", "]", "a", "b", "d", "e", "f", "h", "i", "j", "k", "l", "m", "n", "o", "p",
            "s", "t", "u", "v", "w", "z", "{", "}", "À", "É", "æ", "ð", "ŋ", "ɑ", "ɔ", "ə",
            "ɚ", "ɛ", "ɝ", "ɡ", "ɪ", "ɹ", "ʃ", "ʊ", "ʌ", "ʒ", "ˈ", "ˌ", "θ", " ", "<pad>", "<oov>",
        };
    }
    if (tokenizer_name == "german_phoneme") {
        return {
            "!", "\"", "#A", "#B", "#C", "#D", "#E", "#F", "#G", "#H", "#I", "#J", "#K",
            "#L", "#M", "#N", "#O", "#P", "#Q", "#R", "#S", "#T", "#U", "#V", "#W", "#X",
            "#Y", "#Z", "#a", "#b", "#c", "#d", "#e", "#f", "#g", "#h", "#i", "#j", "#k",
            "#l", "#m", "#n", "#o", "#p", "#q", "#r", "#s", "#t", "#u", "#v", "#w", "#x",
            "#y", "#z", "#Ä", "#Å", "#Ö", "#Ü", "#ß", "#à", "#á", "#ä", "#å", "#ç", "#è",
            "#é", "#ê", "#ë", "#í", "#ó", "#ö", "#ø", "#ü", "'", "(", ")", ",", "-",
            ".", "/", "1", ":", ";", "?", "[", "]", "a", "b", "d", "e", "f",
            "h", "i", "j", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u",
            "v", "w", "x", "y", "z", "{", "}", "«", "»", "ç", "ð", "ø", "ŋ",
            "œ", "ɐ", "ɑ", "ɒ", "ɔ", "ə", "ɛ", "ɜ", "ɡ", "ɪ", "ɹ", "ɾ", "ʃ",
            "ʊ", "ʌ", "ʒ", "ˈ", "ˌ", "ː", "̃", "θ", "‒", "–", "—", "‘", "‚",
            "“", "„", "‹", "›", " ", "<pad>", "<oov>",
        };
    }
    if (tokenizer_name == "spanish_phoneme") {
        return {
            "!", "\"", "'", "(", ")", ",", "-", ".", "/", ":", ";", "?", "A", "B", "C", "D",
            "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S",
            "T", "U", "V", "W", "X", "Y", "Z", "[", "]", "a", "b", "d", "e", "f", "h",
            "i", "j", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "w", "x", "{",
            "}", "¡", "«", "»", "¿", "Á", "Ç", "É", "Í", "Î", "Ñ", "Ó", "Ö", "Ú", "Ü",
            "Ý", "ð", "ŋ", "ɛ", "ɟ", "ɡ", "ɣ", "ɪ", "ɲ", "ɾ", "ʃ", "ʊ", "ʎ", "ʒ",
            "ʝ", "ˈ", "ˌ", "ː", "̯", "͡", "β", "θ", "‹", "›", " ", "<pad>", "<oov>",
        };
    }
    if (tokenizer_name == "portuguese_Brazilian_phoneme") {
        return {
            "!", "\"", "#A", "#B", "#C", "#D", "#E", "#F", "#G", "#H", "#I", "#J",
            "#K", "#L", "#M", "#N", "#O", "#P", "#Q", "#R", "#S", "#T", "#U", "#V",
            "#W", "#X", "#Y", "#Z", "#À", "#Á", "#Â", "#Ã", "#Ç", "#É", "#Ê", "#Í",
            "#Ó", "#Ô", "#Õ", "#Ú", "#Ü", "'", "(", ")", ",", "-", ".", "/", ":", ";",
            "?", "[", "]", "a", "b", "d", "e", "f", "h", "i", "j", "k", "l", "m", "n",
            "o", "p", "r", "s", "t", "u", "v", "w", "x", "y", "z", "{", "}", "ð", "õ",
            "ĩ", "ŋ", "ũ", "ɐ", "ɑ", "ɒ", "ɔ", "ə", "ɛ", "ɜ", "ɡ", "ɪ", "ɲ", "ɹ", "ɾ",
            "ʁ", "ʃ", "ʊ", "ʌ", "ʎ", "ʒ", "ʲ", "ˈ", "ˌ", "ː", "̃", "θ", "ẽ", " ",
            "<pad>", "<oov>",
        };
    }
    if (tokenizer_name == "hindi_phoneme") {
        return {
            "!", "\"", "'", "(", ")", ",", "-", ".", "/", "0", "1", "2", "3", "4", "5",
            "6", "7", "8", "9", ":", ";", "?", "A", "B", "C", "D", "E", "F", "G", "H",
            "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V",
            "W", "X", "Y", "Z", "[", "]", "a", "b", "c", "d", "e", "f", "h", "i",
            "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w",
            "x", "z", "{", "}", "À", "É", "ã", "æ", "ð", "õ", "ĩ", "ŋ", "ũ", "ɑ",
            "ɔ", "ɖ", "ə", "ɚ", "ɛ", "ɝ", "ɟ", "ɡ", "ɣ", "ɪ", "ɭ", "ɲ", "ɳ", "ɹ",
            "ɾ", "ʂ", "ʃ", "ʈ", "ʊ", "ʋ", "ʌ", "ʒ", "ʰ", "ˈ", "ˌ", "ː", "̃", "̩",
            "θ", "χ", "ँ", "ं", "ः", "अ", "आ", "इ", "ई", "उ", "ऊ", "ऋ", "ऌ", "ऍ",
            "ऎ", "ए", "ऐ", "ऑ", "ओ", "औ", "क", "ख", "ग", "घ", "ङ", "च", "छ", "ज",
            "झ", "ञ", "ट", "ठ", "ड", "ढ", "ण", "त", "थ", "द", "ध", "न", "ऩ", "प",
            "फ", "ब", "भ", "म", "य", "र", "ऱ", "ल", "ळ", "ऴ", "व", "श", "ष", "स",
            "ह", "ऺ", "़", "ऽ", "ा", "ि", "ी", "ु", "ू", "ृ", "ॅ", "ॆ", "े", "ै",
            "ॉ", "ॊ", "ो", "ौ", "्", "ॐ", "॓", "ॠ", "ॡ", "ॢ", "।", "॥", "॰", "ẽ",
            " ", "<pad>", "<oov>",
        };
    }
    throw std::runtime_error("MagpieTTS has no IPA token table for " + tokenizer_name);
}

IpaConfig ipa_config_for_language(const std::string & language) {
    if (language == "en") {
        return {"english_phoneme", 0, "ipa_cmudict", "heteronyms-052722", "en-US", "upper", "", false};
    }
    if (language == "de") {
        return {
            "german_phoneme",
            583,
            "de_nv230119.dict",
            "de_nv230119.heteronym",
            "de-DE",
            "mixed",
            "#",
            true,
        };
    }
    if (language == "es") {
        return {"spanish_phoneme", 480, "es_ES_nv230301.dict", "", "es-ES", "upper", "", true};
    }
    if (language == "pt-BR") {
        return {
            "portuguese_Brazilian_phoneme",
            1017,
            "pt_br_prondict",
            "",
            "pt-BR",
            "upper",
            "#",
            true,
        };
    }
    if (language == "hi") {
        return {
            "hindi_phoneme",
            1128,
            "hindi_phoneme_merged_phoneme_dict",
            "",
            "hi-IN",
            "upper",
            "",
            true,
        };
    }
    throw std::runtime_error("MagpieTTS native tokenizer does not support " + language);
}

struct TokenizerSpec {
    const char * name;
    int32_t offset;
};

std::optional<TokenizerSpec> byt5_tokenizer(const std::string & language) {
    if (language == "fr") return TokenizerSpec{"french_chartokenizer", 1821};
    if (language == "it") return TokenizerSpec{"italian_chartokenizer", 2205};
    if (language == "vi") return TokenizerSpec{"vietnamese_chartokenizer", 2589};
    if (language == "ko") return TokenizerSpec{"korean_chartokenizer", 2973};
    return std::nullopt;
}

std::vector<int32_t> encode_byt5_chars(const std::string & text, int32_t aggregate_offset) {
    std::vector<int32_t> ids;
    ids.reserve(text.size() + 1);
    for (const unsigned char byte : text) {
        ids.push_back(aggregate_offset + 3 + static_cast<int32_t>(byte));
    }
    ids.push_back(aggregate_offset + 1);
    return ids;
}

std::optional<TokenizerSpec> arabic_tokenizer(const std::string & language) {
    if (language == "ar-AE") return TokenizerSpec{"arabic_AE_chartokenizer", 1329};
    if (language == "ar-SA") return TokenizerSpec{"arabic_SA_chartokenizer", 1493};
    if (language == "ar-MSA" || language == "ar") return TokenizerSpec{"arabic_MSA_chartokenizer", 1657};
    return std::nullopt;
}

using Vocabulary = std::unordered_map<std::string, int32_t>;

Vocabulary index_tokens(const std::vector<std::string> & tokens, int32_t offset = 0) {
    Vocabulary ids;
    ids.reserve(tokens.size());
    // Duplicate symbols in the Arabic table use the last ID.
    for (size_t i = 0; i < tokens.size(); ++i) ids[tokens[i]] = offset + static_cast<int32_t>(i);
    return ids;
}

const Vocabulary & arabic_vocabulary() {
    static const auto ids = index_tokens({
        " ", "ء", "آ", "أ", "إ", "ؤ", "ئ", "ا", "ب", "ة", "ت", "ث", "ج", "ح",
        "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ", "ف",
        "ق", "ك", "ل", "م", "ن", "ه", "و", "ى", "ي", "ً", "ٌ", "ٍ", "َ", "ُ",
        "ِ", "ّ", "ٰ", "ْ", "ء", "آ", "أ", "إ", "ؤ", "ئ", "ا", "ب", "ة", "ت",
        "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص", "ض", "ط", "ظ",
        "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ى", "ي", "ً", "ٌ",
        "ٍ", "َ", "ُ", "ِ", "ّ", "ٰ", "ْ", "a", "b", "c", "d", "e", "f", "g",
        "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u",
        "v", "w", "x", "y", "z", "A", "B", "C", "D", "E", "F", "G", "H", "I",
        "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V",
        "W", "X", "Y", "Z", "'", "!", "\"", "(", ")", ",", "-", ".", "/",
        ":", ";", "?", "[", "]", "{", "}", "،", "؛", "؟", "<pad>", "<oov>",
    });
    return ids;
}

fs::path find_file_containing(const fs::path & root, const std::string & needle);

// Arabic and Mandarin collapse spaces after filtering unknown symbols.
// IPA preserves leading and repeated spaces and may add its own padding.
class SymbolEncoder {
public:
    enum class Spacing { CollapseAndPad, Preserve, PreserveAndPad };

    SymbolEncoder(const Vocabulary & vocabulary, Spacing spacing, int32_t offset = 0)
        : vocab_(vocabulary), spacing_(spacing), offset_(offset), space_(offset + vocabulary.at(" ")) {}

    void append(const std::string & symbol) {
        const auto it = vocab_.find(symbol);
        if (it == vocab_.end()) return;
        const auto id = offset_ + it->second;
        if (id == space_ && spacing_ == Spacing::CollapseAndPad &&
            (ids_.empty() || ids_.back() == space_)) return;
        ids_.push_back(id);
    }

    std::vector<int32_t> finish() {
        while (!ids_.empty() && ids_.back() == space_) ids_.pop_back();
        if (spacing_ != Spacing::Preserve) {
            ids_.insert(ids_.begin(), space_);
            ids_.push_back(space_);
        }
        return std::move(ids_);
    }

private:
    const Vocabulary & vocab_;
    Spacing spacing_;
    int32_t offset_;
    int32_t space_;
    std::vector<int32_t> ids_;
};

std::vector<std::string> split_ascii_words(const std::string & text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    std::string value;
    while (in >> value) {
        out.push_back(value);
    }
    return out;
}

std::vector<std::string> exact_mandarin_tokens() {
    return {
        " ", "a", "ai", "au", "e", "ei", "f", "i", "j", "k", "kʰ", "l", "m", "n", "o",
        "ou", "p", "pʰ", "s", "t", "ts", "tsʰ", "tɕ", "tɕʰ", "tʰ", "u", "w", "x",
        "y", "ŋ", "ɕ", "ə", "ɚ", "ɛ", "ɤ", "ɥ", "ʂ", "ʈʂ", "ʈʂʰ", "ʊ", "ʐ",
        "#1", "#2", "#3", "#4", "#5", "A", "B", "C", "D", "E", "F", "G", "H", "I",
        "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X",
        "Y", "Z", "'", "，", "。", "？", "！", "；", "：", "、", "‘", "’", "“", "”",
        "（", "）", "【", "】", "「", "」", "《", "》", ",", ".", "!", "?", "-", ":",
        ";", "/", "\"", "(", ")", "[", "]", "{", "}", "<pad>", "<oov>",
    };
}

fs::path find_mandarin_data_dir(const fs::path & root) {
    const std::vector<fs::path> candidates = {
        root / "mandarin_data",
        root / "mandarin_g2p",
        root,
    };
    for (const auto & path : candidates) {
        if (fs::is_regular_file(path / "pinyin_chars.tsv") &&
            fs::is_regular_file(path / "pinyin_phrases.tsv")) {
            return path;
        }
    }
    return {};
}

class MandarinTokenizer {
public:
    explicit MandarinTokenizer(fs::path root)
        : root_(std::move(root)) {
        load();
    }

    std::vector<int32_t> encode(const std::string & raw_text) const {
        const auto prepared = prep::prepare_text(raw_text, uppercase);
        const auto readings = pinyin_reader_->pronounce(prepared, *jieba_);
        SymbolEncoder symbols(token_to_id_, SymbolEncoder::Spacing::CollapseAndPad);
        for (const auto & reading : readings) {
            const auto & value = reading.value;
            if (reading.kind != text::PinyinReading::Kind::Syllable) {
                symbols.append(value);
                continue;
            }
            const auto found = phonemes_.find(value.substr(0, value.size() - 1));
            if (found == phonemes_.end()) continue;
            for (const auto & phone : found->second) symbols.append(phone);
            symbols.append("#" + value.substr(value.size() - 1));
        }
        return symbols.finish();
    }

    int32_t pad_id() const {
        return token_to_id_.at("<pad>");
    }

private:
    fs::path root_;
    fs::path data_dir_;
    std::optional<text::JiebaSegmenter> jieba_;
    std::optional<engine::text::MandarinPinyinReader> pinyin_reader_;
    std::unordered_map<std::string, std::vector<std::string>> phonemes_;
    Vocabulary token_to_id_;

    void load() {
        data_dir_ = find_mandarin_data_dir(root_);
        if (data_dir_.empty()) {
            throw std::runtime_error("MagpieTTS Mandarin tokenizer data is missing");
        }
        const auto phoneme_path = find_file_containing(root_, "ipa_dict");
        if (phoneme_path.empty()) {
            throw std::runtime_error("MagpieTTS Mandarin pinyin dictionary is missing");
        }
        jieba_.emplace(data_dir_ / "jieba.dict.utf8", data_dir_ / "hmm_model.utf8");
        pinyin_reader_.emplace(data_dir_ / "pinyin_chars.tsv", data_dir_ / "pinyin_phrases.tsv");
        load_phonemes(phoneme_path);
        token_to_id_ = index_tokens(exact_mandarin_tokens(), 733);
    }

    void load_phonemes(const fs::path & path) {
        std::ifstream input(path);
        if (!input) {
            throw std::runtime_error("failed to read " + path.string());
        }
        std::string line;
        while (std::getline(input, line)) {
            if (line.empty() || line.rfind(";;;", 0) == 0) {
                continue;
            }
            const auto tab = line.find('\t');
            if (tab == std::string::npos) {
                continue;
            }
            std::string syllable = line.substr(0, tab);
            std::transform(syllable.begin(), syllable.end(), syllable.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            std::string pronunciation = line.substr(tab + 1);
            std::transform(pronunciation.begin(), pronunciation.end(), pronunciation.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            phonemes_[syllable] = split_ascii_words(pronunciation);
        }
    }


};

fs::path find_file_containing(const fs::path & root, const std::string & needle) {
    if (!fs::is_directory(root)) {
        return {};
    }
    for (const auto & entry : fs::directory_iterator(root)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const auto name = entry.path().filename().string();
        if (name.find(needle) != std::string::npos) {
            return entry.path();
        }
    }
    return {};
}

bool is_space_char(const std::string & c) {
    return c == " " || c == "\t" || c == "\n" || c == "\r";
}

std::string trim_ascii_space(const std::string & text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

void pad_short_text_chunk_before_eos(std::vector<int32_t> & tokens, int32_t eos_id, int32_t pad_id) {
    constexpr size_t kMinTokensExcludingFirstAndEos = 4;
    if (tokens.size() < 2 || tokens.back() != eos_id) {
        return;
    }
    const size_t middle = tokens.size() - 2;
    if (middle >= kMinTokensExcludingFirstAndEos) {
        return;
    }
    tokens.insert(tokens.begin() + 1, kMinTokensExcludingFirstAndEos - middle, pad_id);
}

class IpaTokenizer {
public:
    IpaTokenizer(fs::path root, IpaConfig config)
        : root_(std::move(root)),
          config_(std::move(config)) {
        load();
    }

    std::vector<int32_t> encode(const std::string & raw_text) const {
        SymbolEncoder symbols(token_to_id_, config_.pad_with_space ?
            SymbolEncoder::Spacing::PreserveAndPad : SymbolEncoder::Spacing::Preserve);
        phonemize(raw_text, symbols);
        return symbols.finish();
    }

    int32_t pad_id() const { return token_to_id_.at("<pad>"); }
    const std::string & tokenizer_name() const noexcept { return config_.tokenizer_name; }

private:
    void phonemize(const std::string & raw_text, SymbolEncoder & symbols) const {
        const auto pieces = lexical_pieces(raw_text);
        for (size_t i = 0; i < pieces.size(); ++i) {
            const auto & piece = pieces[i];
            if (!piece.word) {
                symbols.append(piece.value);
                continue;
            }
            const bool adjacent = (i >= 2 && pieces[i - 1].value == " " && pieces[i - 2].single) ||
                (i + 2 < pieces.size() && pieces[i + 1].value == " " && pieces[i + 2].single);
            const auto word = config_.grapheme_case == "upper" ? ipa_dictionary_key(piece.value) : piece.value;
            emit_word(word, piece.single && !adjacent, symbols);
        }
    }

    fs::path root_;
    IpaConfig config_;
    std::unordered_map<std::string, std::vector<std::string>> dict_;
    std::unordered_set<std::string> heteronyms_;
    Vocabulary token_to_id_;

    void load() {
        const auto dict_path = find_file_containing(root_, config_.dict_hint);
        if (dict_path.empty()) {
            throw std::runtime_error("MagpieTTS tokenizer dictionary is missing: " + config_.dict_hint);
        }
        if (!config_.heteronym_hint.empty()) {
            const auto path = find_file_containing(root_, config_.heteronym_hint);
            if (!path.empty()) {
                std::istringstream in(io::read_text_file(path));
                std::string line;
                while (std::getline(in, line)) {
                    if (!line.empty() && line.back() == '\r') {
                        line.pop_back();
                    }
                    line = trim_ascii_space(line);
                    if (!line.empty()) {
                        heteronyms_.insert(config_.grapheme_case == "upper" ? ipa_dictionary_key(line) : line);
                    }
                }
            }
        }
        std::istringstream in(io::read_text_file(dict_path));
        std::string line;
        const std::regex alt_re("\\([0-9]+\\)");
        while (std::getline(in, line)) {
            if (line.empty()) {
                continue;
            }
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            const auto first = static_cast<unsigned char>(line[0]);
            if (!(first == '\'' || first >= 0x80U || text::is_ascii_alnum(static_cast<char>(first)))) {
                continue;
            }
            std::istringstream ls(line);
            std::string word;
            ls >> word;
            std::string pron;
            std::getline(ls, pron);
            if (word.empty() || pron.empty()) {
                continue;
            }
            word = std::regex_replace(word, alt_re, "");
            if (config_.grapheme_case == "upper") word = ipa_dictionary_key(word);
            pron.erase(
                std::remove_if(pron.begin(), pron.end(), [](unsigned char c) { return c == ' ' || c == '\t'; }),
                pron.end());
            auto pron_chars = text::split_codepoints(pron);
            // Inference always uses the first pronunciation in dictionary order.
            if (config_.grapheme_case == "mixed") {
                const auto upper = ipa_dictionary_key(word);
                if (upper != word) dict_.try_emplace(upper, pron_chars);
            }
            dict_.try_emplace(std::move(word), std::move(pron_chars));
        }
        token_to_id_ = index_tokens(exact_ipa_tokens(config_.tokenizer_name), config_.offset);
    }

    static bool is_word_char(const std::string & c) {
        if (c.size() == 1) {
            const char ch = c[0];
            return text::is_ascii_alnum(ch) || ch == '\'' || ch == '-';
        }
        static const std::unordered_set<std::string> utf8_punct = {
            "¡", "«", "»", "¿", "‘", "’", "‚", "“", "”", "„", "‹", "›", "‒", "–", "—",
        };
        return utf8_punct.count(c) == 0;
    }

    struct Piece {
        std::string value;
        bool word = false;
        bool single = false;
    };

    static std::vector<Piece> lexical_pieces(const std::string & input) {
        auto chars = text::split_codepoints(input);
        std::vector<Piece> pieces;
        for (size_t i = 0; i < chars.size();) {
            if (is_space_char(chars[i])) {
                if (pieces.empty() || pieces.back().value != " ") pieces.push_back({" "});
                ++i;
                continue;
            }
            const size_t start = i;
            bool word = false;
            while (i < chars.size() && (chars[i] == "’" || is_word_char(chars[i]))) {
                if (chars[i] == "’") chars[i] = "'";
                if (chars[i] != "-") word = true;
                ++i;
            }
            if (!word) {
                // Punctuation and hyphen-only runs emit one symbol per character.
                if (start == i) ++i;
                for (size_t j = start; j < i; ++j) pieces.push_back({std::move(chars[j])});
                continue;
            }
            std::string value;
            for (size_t j = start; j < i; ++j) value += chars[j];
            pieces.push_back({std::move(value), true, i == start + 1 && chars[start] != "'"});
        }
        return pieces;
    }

    void emit_word(const std::string & word, bool phonemize_single, SymbolEncoder & symbols) const {
        // Apostrophe-only pieces are punctuation, even in prefixed vocabularies.
        if (word.find_first_not_of("'-") == word.npos) {
            for (char c : word) symbols.append(std::string(1, c));
            return;
        }
        char32_t initial;
        const bool single = word.size() == text::try_decode_first(word, initial);
        if ((!single || phonemize_single) && !heteronyms_.count(word)) {
            auto found = dict_.find(word);
            if (found == dict_.end() && config_.grapheme_case == "mixed")
                found = dict_.find(ipa_dictionary_key(word));
            if (found != dict_.end()) {
                for (const auto & phone : found->second) symbols.append(phone);
                return;
            }
            if (config_.locale == "en-US" && word.back() == 'S') {
                for (const std::string_view suffix : {"'S", "S"}) {
                    if (word.size() <= suffix.size() || word.compare(word.size() - suffix.size(), suffix.size(), suffix)) continue;
                    const auto base = dict_.find(word.substr(0, word.size() - suffix.size()));
                    if (base == dict_.end()) continue;
                    for (const auto & phone : base->second) symbols.append(phone);
                    symbols.append("z");
                    return;
                }
            }
            // Only split unknown compounds. Each part is looked up independently.
            if (word.find('-') != word.npos) {
                bool first = true;
                for (auto begin = word.find_first_not_of('-'); begin != word.npos;) {
                    const auto end = word.find('-', begin);
                    if (!first) symbols.append("-");
                    emit_word(word.substr(begin, end - begin), false, symbols);
                    first = false;
                    begin = word.find_first_not_of('-', end);
                }
                return;
            }
        }
        for (const auto & c : text::split_codepoints(word)) symbols.append(config_.grapheme_prefix + c);
    }
};

}  // namespace

class MagpieTextTokenizer::Impl {
public:
    explicit Impl(std::filesystem::path root)
        : root_(std::move(root)) {}

    MagpieTokenizationResult tokenize(const std::string & text, const MagpieTTSGenerationOptions & options) const {
        const std::string language = MagpieTextTokenizer::normalize_language(options.language);
        // Each segment gets max_tokens (500 frames, 23 s). A 300-codepoint Chinese or Korean chunk needs about a minute
        // of speech, so its end was cut. NeMo splits Chinese text into sentences from 100 characters on; a smaller budget
        // would also cut short mixed-language text into fragments the model speaks poorly.
        const int64_t chunk_size = options.text_chunk_size.value_or(language == "zh" || language == "ko" ? 100 : 300);
        MagpieTokenizationResult out;
        out.language = language;
        constexpr int32_t kTextEosId = 3358;
        auto units = engine::text::split_text_chunks(text, chunk_size, options.text_chunk_mode);
        if (units.empty()) units.push_back(text);
        out.chunks.reserve(units.size());
        const auto encode_chunks = [&](int32_t pad_id, auto encode) {
            for (auto & unit : units) {
                auto ids = encode(unit);
                ids.push_back(kTextEosId);
                pad_short_text_chunk_before_eos(ids, kTextEosId, pad_id);
                out.tokens.insert(out.tokens.end(), ids.begin(), ids.end());
                out.chunks.push_back({std::move(unit), std::move(ids)});
            }
        };
        if (const auto arabic = arabic_tokenizer(language)) {
            out.tokenizer_name = arabic->name;
            const auto & vocab = arabic_vocabulary();
            encode_chunks(arabic->offset + vocab.at("<pad>"), [&](const auto & unit) {
                SymbolEncoder symbols(vocab, SymbolEncoder::Spacing::CollapseAndPad, arabic->offset);
                for (auto & c : text::split_codepoints(unit)) {
                    if (c == "’") c = "'";
                    symbols.append(c);
                }
                return symbols.finish();
            });
        } else if (language == "zh") {
            const auto & tokenizer = mandarin_tokenizer();
            out.tokenizer_name = "mandarin_phoneme";
            encode_chunks(tokenizer.pad_id(), [&](const auto & unit) { return tokenizer.encode(unit); });
        } else if (const auto byt5 = byt5_tokenizer(language)) {
            out.tokenizer_name = byt5->name;
            encode_chunks(byt5->offset, [&](const auto & unit) { return encode_byt5_chars(unit, byt5->offset); });
        } else {
            const auto & tokenizer = tokenizer_for_config(language, ipa_config_for_language(language));
            out.tokenizer_name = tokenizer.tokenizer_name();
            encode_chunks(tokenizer.pad_id(), [&](const auto & unit) { return tokenizer.encode(unit); });
        }
        if (out.tokens.empty()) {
            throw std::runtime_error("MagpieTTS tokenizer produced no text tokens");
        }
        return out;
    }

private:
    const IpaTokenizer & tokenizer_for_config(const std::string & language, const IpaConfig & config) const {
        auto it = ipa_tokenizers_.find(language);
        if (it == ipa_tokenizers_.end()) {
            it = ipa_tokenizers_.emplace(language, std::make_unique<IpaTokenizer>(root_, config)).first;
        }
        return *it->second;
    }

    const MandarinTokenizer & mandarin_tokenizer() const {
        if (!mandarin_tokenizer_) {
            mandarin_tokenizer_ = std::make_unique<MandarinTokenizer>(root_);
        }
        return *mandarin_tokenizer_;
    }

    std::filesystem::path root_;
    mutable std::unordered_map<std::string, std::unique_ptr<IpaTokenizer>> ipa_tokenizers_;
    mutable std::unique_ptr<MandarinTokenizer> mandarin_tokenizer_;
};

MagpieTextTokenizer::MagpieTextTokenizer(std::filesystem::path resource_root)
    : impl_(std::make_unique<Impl>(std::move(resource_root))) {}

MagpieTextTokenizer::~MagpieTextTokenizer() = default;

MagpieTokenizationResult MagpieTextTokenizer::tokenize(
    const std::string & text,
    const MagpieTTSGenerationOptions & options) const {
    return impl_->tokenize(text, options);
}

std::string MagpieTextTokenizer::normalize_language(std::string language) {
    if (language.empty()) {
        return "en";
    }
    std::replace(language.begin(), language.end(), '_', '-');
    language = engine::io::lowercase_ascii(language);
    static const auto locales = text::LanguageMap::exact({
        {"pt-br", "pt-BR", {"pt", "pt-brasil", "portuguese"}},
        {"ar-msa", "ar-MSA", {"ar", "arabic"}},
        {"ar-ae", "ar-AE"}, {"ar-sa", "ar-SA"}});
    return std::string(locales.find(language).value_or(text::base_language(language)));
}

std::vector<std::string> MagpieTextTokenizer::supported_native_languages() {
    return {"ar-AE", "ar-MSA", "ar-SA", "de", "en", "es", "fr", "hi", "it", "ko", "pt-BR", "vi", "zh"};
}

}  // namespace engine::models::magpie_tts
