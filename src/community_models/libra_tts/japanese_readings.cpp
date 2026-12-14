#include "japanese_readings.h"

#include "engine/framework/io/dynamic_library.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/text/transliteration/japanese_kanji.h"
#include "unicode.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace engine::community_models::libra_tts {
namespace {

bool kanji(uint32_t cp) {
    return (cp >= 0x3400 && cp <= 0x9fff) || text::cjk_compatibility_ideographs_block.contains(cp) || cp == 0x3005;
}

std::string hiragana(const std::string & reading) {
    std::string result;
    for (auto cp : unicode_cpts_from_utf8(reading)) {
        result += unicode_cpt_to_utf8(text::katakana_with_hiragana_offset.contains(cp) ? cp - 0x60 : cp);
    }
    return result;
}

}  // namespace

struct JapaneseReadings::Impl {
    using Parse = const char * (*)(void *, const char *, size_t);
    using Destroy = void (*)(void *);
    using Library = std::unique_ptr<std::remove_pointer_t<io::DynamicLibraryHandle>, decltype(&io::close_dynamic_library)>;
    Library library{nullptr, io::close_dynamic_library};
    std::unique_ptr<void, Destroy> tagger{nullptr, nullptr};
    Parse parse = nullptr;
    std::unique_ptr<text::IpadicKanjiReader> native;
};

JapaneseReadings::JapaneseReadings() {
    const auto * dictionary = std::getenv("AUDIOCPP_LIBRA_TTS_MECAB_DICDIR");
    const auto * native_dictionary = std::getenv("AUDIOCPP_LIBRA_TTS_IPADIC_PATH");
    if ((!dictionary || !*dictionary) && (!native_dictionary || !*native_dictionary)) return;

    auto frontend = std::make_unique<Impl>();
    const auto * override_library = std::getenv("AUDIOCPP_MECAB_LIBRARY");
    if (dictionary && *dictionary) {
        frontend->library.reset(override_library && *override_library ? io::open_dynamic_library(std::string(override_library))
            : io::open_dynamic_library({"libmecab.so.2", "libmecab.dylib", "libmecab.dll"}));
    }
    if (!frontend->library) {
        if (!native_dictionary || !*native_dictionary)
            throw std::runtime_error("Libra-TTS Japanese readings require libmecab or a prepared IPAdic dictionary in AUDIOCPP_LIBRA_TTS_IPADIC_PATH");
        frontend->native = std::make_unique<text::IpadicKanjiReader>(std::filesystem::u8path(native_dictionary));
        const char * warning = "MeCab/IPAdic unavailable; using the native IPAdic reader. Readings may differ.";
        if (debug::log_enabled()) debug::log_message(debug::LogLevel::Warning, "libra_tts.japanese", warning);
        else std::fprintf(stderr, "[warning][libra_tts.japanese] %s\n", warning);
        impl_ = std::move(frontend);
        return;
    }
    const auto symbol = [&](const char * name) {
        return io::dynamic_library_symbol(frontend->library.get(), name);
    };
    const auto create = reinterpret_cast<void * (*)(int, char **)>(symbol("mecab_new"));
    const auto destroy = reinterpret_cast<Impl::Destroy>(symbol("mecab_destroy"));
    frontend->parse = reinterpret_cast<Impl::Parse>(symbol("mecab_sparse_tostr2"));
    if (!create || !destroy || !frontend->parse) throw std::runtime_error("Libra-TTS found an incompatible MeCab library");
    // IPADIC places the kana reading in field 7. Unknown words have no reading.
    const auto config = (std::filesystem::u8path(dictionary) / "dicrc").u8string();
    std::vector<std::string> args{"mecab", "-r", config, "-d", dictionary,
        "-F", "%m\\t%f[7]\\n", "-U", "%m\\n", "-E", ""};
    std::vector<char *> argv;
    for (auto & arg : args) argv.push_back(arg.data());
    frontend->tagger = decltype(frontend->tagger)(create(static_cast<int>(argv.size()), argv.data()), destroy);
    if (!frontend->tagger) throw std::runtime_error("Libra-TTS could not open the configured MeCab IPADIC dictionary");
    impl_ = std::move(frontend);
}

JapaneseReadings::~JapaneseReadings() = default;

std::string JapaneseReadings::apply(std::string_view input) const {
    if (!impl_) return std::string(input);

    const auto convert = [&](std::string_view segment) {
        const auto cps = unicode_cpts_from_utf8(std::string(segment));
        if (std::none_of(cps.begin(), cps.end(), kanji)) return std::string(segment);
        if (impl_->native) {
            std::string result;
            for (const auto & reading : impl_->native->resolve_readings(std::string(segment))) {
                const auto word = unicode_cpts_from_utf8(reading.text);
                result += std::any_of(word.begin(), word.end(), kanji) ? reading.reading : reading.text;
            }
            return result;
        }
        const auto * parsed = impl_->parse(impl_->tagger.get(), segment.data(), segment.size());
        if (!parsed) throw std::runtime_error("Libra-TTS MeCab Japanese reading lookup failed");
        std::string result;
        size_t pos = 0;
        std::istringstream lines(parsed);
        for (std::string line; std::getline(lines, line);) {
            const auto tab = line.find('\t');
            const auto word = line.substr(0, tab);
            if (word.empty()) continue;
            const auto at = segment.find(word, pos);
            if (at == std::string_view::npos) throw std::runtime_error("Libra-TTS MeCab returned a word outside the input text");
            result += segment.substr(pos, at - pos);
            const auto reading = tab == std::string::npos ? std::string{} : line.substr(tab + 1);
            const auto word_cps = unicode_cpts_from_utf8(word);
            result += !reading.empty() && reading != "*" && std::any_of(word_cps.begin(), word_cps.end(), kanji)
                ? hiragana(reading) : word;
            pos = at + word.size();
        }
        result += segment.substr(pos);
        return result;
    };

    std::string result;
    size_t start = 0;
    for (size_t tag = input.find('<'); tag != std::string_view::npos; tag = input.find('<', tag + 1)) {
        const auto end = input.find_first_of("<>", tag + 1);
        if (end == std::string_view::npos || input[end] != '>' || end == tag + 1 || end - tag > 41) continue;
        result += convert(input.substr(start, tag - start));
        result += input.substr(tag, end + 1 - tag);
        start = end + 1;
        tag = end;
    }
    result += convert(input.substr(start));
    return result;
}

}  // namespace engine::community_models::libra_tts
