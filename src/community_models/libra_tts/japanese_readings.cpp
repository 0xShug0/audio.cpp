#include "japanese_readings.h"

#include "engine/framework/text/pronunciation/mecab_reader.h"
#include "engine/framework/text/codepoints.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/text/pronunciation/japanese_kanji.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace engine::community_models::libra_tts {

struct JapaneseReadings::Impl {
    std::unique_ptr<text::MecabReader> mecab;
    std::unique_ptr<text::IpadicKanjiReader> native;
};

JapaneseReadings::JapaneseReadings() {
    const auto * dictionary = std::getenv("AUDIOCPP_LIBRA_TTS_MECAB_DICDIR");
    const auto * native_dictionary = std::getenv("AUDIOCPP_LIBRA_TTS_IPADIC_PATH");
    if ((!dictionary || !*dictionary) && (!native_dictionary || !*native_dictionary)) return;

    auto frontend = std::make_unique<Impl>();
    if (dictionary && *dictionary) {
        frontend->mecab = text::MecabReader::try_load(std::filesystem::u8path(dictionary),
            text::MecabReader::Dictionary::Ipadic, text::MecabReader::WindowsLibrarySearch::SystemDefault);
    }
    if (!frontend->mecab) {
        if (!native_dictionary || !*native_dictionary)
            throw std::runtime_error("Libra-TTS Japanese readings require libmecab or a prepared IPAdic dictionary in AUDIOCPP_LIBRA_TTS_IPADIC_PATH");
        frontend->native = std::make_unique<text::IpadicKanjiReader>(std::filesystem::u8path(native_dictionary));
        const char * warning = "MeCab/IPAdic unavailable; using the native IPAdic reader. Readings may differ.";
        if (debug::log_enabled()) debug::log_message(debug::LogLevel::Warning, "libra_tts.japanese", warning);
        else std::fprintf(stderr, "[warning][libra_tts.japanese] %s\n", warning);
    }
    impl_ = std::move(frontend);
}

JapaneseReadings::~JapaneseReadings() = default;

std::string JapaneseReadings::apply(std::string_view input) const {
    if (!impl_) return std::string(input);

    const auto convert = [&](std::string_view segment) {
        const auto cps = text::utf8_to_utf32(segment);
        if (std::none_of(cps.begin(), cps.end(), is_han)) return std::string(segment);
        if (impl_->native) {
            std::string result;
            for (const auto & reading : impl_->native->resolve_readings(std::string(segment))) {
                const auto word = text::utf8_to_utf32(reading.text);
                result += std::any_of(word.begin(), word.end(), is_han) ? reading.reading : reading.text;
            }
            return result;
        }
        std::string result;
        size_t pos = 0;
        for (const auto & token : impl_->mecab->read(segment)) {
            result += segment.substr(pos, token.offset - pos);
            const auto word = text::utf8_to_utf32(token.surface);
            result += !token.reading.empty() && std::any_of(word.begin(), word.end(), is_han)
                ? text::utf32_to_utf8(token.reading) : token.surface;
            pos = token.offset + token.surface.size();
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
