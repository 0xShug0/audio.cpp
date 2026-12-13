#include "../../src/community_models/libra_tts/english_pronunciation.h"

#include <iostream>
#include <stdexcept>

int main() {
    using engine::community_models::libra_tts::EnglishPronunciation;
    try {
        EnglishPronunciation frontend;
        const auto expect = [&](const char * input, const char * expected) {
            const auto output = frontend.apply(input);
            if (output != expected) throw std::runtime_error(std::string(input) + " -> " + output);
        };
        expect("A Porsche at NIH.", "A Porsche at NIH.");

        frontend.load("Porsche\tP AO1 R SH AH0\ti\n"
                      "Visa\tV IY1 Z AH0\texact\n"
                      "Rene\tR AH0 N EY1\ti\n"
                      "Coca-Cola\tK OW1 K AH0 | K OW1 L AH0\ti\n",
                      "NIH joined\nGPS\n");
        expect("A Porsche at NIH.", u8"A /pˈɔɹʃə/ at /ˌɛnˌaɪˈeɪtʃ/.");
        expect("visa Visa", u8"visa /vˈizə/");
        expect(u8"René’s Coca-Cola", u8"/ɹənˈeɪz/ /kˈoʊkə/-/kˈoʊlə/");
        expect("At <NIH> use GPS.", u8"At <NIH> use /dʒˈi/ /pˈi/ /ˈɛs/.");
        expect("NIH GPS", "NIH GPS");
        expect(u8"René   visa Visa", u8"/ɹənˈeɪ/   visa /vˈizə/");
        expect("Coca, Cola", "Coca, Cola");
        std::cout << "Libra-TTS English pronunciation passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
