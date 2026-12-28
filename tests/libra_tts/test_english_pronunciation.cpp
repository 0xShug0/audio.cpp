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
                      "WWII\tW ER1 L D | W AO1 R | T UW1\texact\n"
                      "Visa\tV IY1 Z AH0\texact\n"
                      "Rene\tR AH0 N EY1\ti\n"
                      "Coca-Cola\tK OW1 K AH0 | K OW1 L AH0\ti\n",
                      "NIH joined\nGPS\n");
        expect("A Porsche at NIH.", u8"A /pˈɔɹʃə/ at /ˌɛnˌaɪˈeɪtʃ/.");
        expect("WWII", "/wˈɜɹld/ /wˈɔɹ/ /tˈu/");
        expect("visa Visa", u8"visa /vˈizə/");
        expect(u8"René’s Coca-Cola", u8"/ɹənˈeɪz/ /kˈoʊkə/-/kˈoʊlə/");
        expect("At <NIH> use GPS.", u8"At <NIH> use /dʒˈi/ /pˈi/ /ˈɛs/.");
        expect("NIH GPS", "NIH GPS");
        expect(u8"René   visa Visa", u8"/ɹənˈeɪ/   visa /vˈizə/");
        expect("Coca, Cola", "Coca, Cola");
        expect("Coca Cola’s", "/kˈoʊkə/ /kˈoʊləz/");
        expect("Visa’s", "/vˈizəz/");
        expect("Visa’S", "Visa’S");
        frontend.load("Visa's\tK AE1 T\texact\n", "");
        expect("Visa's", "/kˈæt/");
        frontend.load("New\tN UW1\ti\nNew York\tN UW1 | Y AO1 R K\ti\n", "");
        expect("New York, New!", "/nˈu/ /jˈɔɹk/, /nˈu/!");
        frontend.load("Visa\tK AE1 T\ti\nVisa\tV IY1 Z AH0\texact\n", "");
        expect("Visa visa", "/vˈizə/ /kˈæt/");
        std::cout << "Libra-TTS English pronunciation passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
