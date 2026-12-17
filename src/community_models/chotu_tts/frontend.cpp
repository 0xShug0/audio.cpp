#include "engine/community_models/chotu_tts/assets.h"
#include "engine/framework/text/espeak_phonemizer.h"
#include "engine/framework/text/preparation.h"
#include <cstdlib>

namespace engine::community_models::chotu_tts {
namespace {
void replace(std::string & text, const std::string & from, const std::string & to) {
    size_t pos = 0;
    while ((pos = text.find(from,pos)) != std::string::npos) { text.replace(pos,from.size(),to); pos += to.size(); }
}
std::filesystem::path environment_path(const char * name) {
    const auto * value = std::getenv(name);
    return value && *value ? std::filesystem::u8path(value) : std::filesystem::path{};
}
}
std::string phonemize(const std::string & text, bool british) {
    // Chotu uses the Misaki/Kokoro English alphabet. Reuse the framework eSpeak
    // API, keeping the checkpoint-specific mapping local (same English mapping
    // as kokoro_tts/g2p_multilingual.cpp). No Kokoro model linkage is required.
    audio::EspeakPhonemizer frontend(environment_path("AUDIOCPP_ESPEAK_LIBRARY"),
        environment_path("AUDIOCPP_ESPEAK_DATA"),british ? std::vector<std::string>{"en-gb","en"} : std::vector<std::string>{"en-us"});
    std::string source = text;
    replace(source,u8"«",u8"“"); replace(source,u8"»",u8"”");
    static constexpr audio::EspeakOptions options{
        u8";:,.!?¡¿—…\"“”()",audio::EspeakIpa::Tied,true,U'^',audio::EspeakSpacing::Preserve,u8"¿¡"};
    auto phones = frontend.phonemize(source,options);
    const std::vector<std::pair<std::string,std::string>> mapping{
        {u8"ʔˌn\u0329",u8"ʔn"},{u8"ʔn\u0329",u8"ʔn"},
        {u8"a^ɪ","I"},{u8"a^ʊ","W"},{u8"d^ʒ",u8"ʤ"},{u8"e^ɪ","A"},
        {u8"t^ʃ",u8"ʧ"},{u8"ɔ^ɪ","Y"},{u8"ə^l",u8"ᵊl"},{u8"ʲo","jo"},{u8"ʲə",u8"jə"},
        {"e","A"},{u8"ʲ",""},{u8"ɚ",u8"əɹ"},{"r",u8"ɹ"},{"x","k"},{u8"ç","k"},
        {u8"ɐ",u8"ə"},{u8"ɬ","l"},{u8"\u0303",""}};
    for (const auto & item : mapping) replace(phones,item.first,item.second);
    phones = audio::syllabic_to_schwa(std::move(phones));
    if (british) {
        // Keep upstream ordering: bare e was already replaced above.
        replace(phones,u8"e^ə",u8"ɛː"); replace(phones,u8"iə",u8"ɪə"); replace(phones,u8"ə^ʊ","Q");
    } else {
        replace(phones,u8"o^ʊ","O"); replace(phones,u8"ɜːɹ",u8"ɜɹ"); replace(phones,u8"ɜː",u8"ɜɹ");
        replace(phones,u8"ɪə",u8"iə"); replace(phones,u8"ː","");
    }
    replace(phones,"o",u8"ɔ"); replace(phones,u8"ɾ","T"); replace(phones,u8"ʔ","t");
    replace(phones,"^",""); replace(phones,"-","");
    namespace prep = text::normalization;
    return prep::prepare_text(phones,{prep::UnicodeForm::Preserve,prep::Whitespace::Collapse});
}
}
