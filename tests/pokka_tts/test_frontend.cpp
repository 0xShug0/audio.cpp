#include "engine/community_models/pokka_tts/frontend.h"
#include "engine/community_models/pokka_tts/noise.h"
#include "../unittests/test_assert.h"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace engine::community_models::pokka_tts;
using engine::test::require;
using engine::test::require_close;

// The vectors of upstream's sampling.rs::matches_mlx_seed_470: the first six
// values of the first two 32-value frames.
void test_frame_noise_matches_upstream() {
    const float expected[2][6] = {
        {-0.09437954F, -0.65780336F, -1.5944144F, 1.3573525F, -1.7449994F, 0.5507706F},
        {0.01748154F, 1.5440935F, 0.6433053F, -1.4951944F, 0.5288848F, -0.70646244F},
    };
    FrameNoise noise(470);
    std::vector<float> frame(32);
    for (int f = 0; f < 2; ++f) {
        noise.fill(frame.data(), frame.size(), 1.0F);
        for (int i = 0; i < 6; ++i)
            require_close(frame[static_cast<size_t>(i)], expected[f][i], 2e-6F,
                          "seed 470 frame " + std::to_string(f) + " value " + std::to_string(i));
    }
    // Scaling only multiplies: the same key gives sqrt(temperature) times the unit draw.
    FrameNoise unit(7), scaled(7);
    std::vector<float> a(32), b(32);
    unit.fill(a.data(), a.size(), 1.0F);
    scaled.fill(b.data(), b.size(), 0.5F);
    for (size_t i = 0; i < a.size(); ++i) require_close(b[i], 0.5F * a[i], 1e-7F, "noise scale");
    // An odd width uses the right half of the last Threefry pair as 0.
    FrameNoise odd(470);
    std::vector<float> c(5);
    odd.fill(c.data(), c.size(), 1.0F);
    for (const float value : c) require(std::isfinite(value), "odd-width noise is finite");
}

std::vector<std::string> items(const std::string & text) {
    std::vector<std::string> out;
    for (const auto item : split_latin_items(text)) out.emplace_back(item);
    return out;
}

void test_latin_items() {
    require(items("The quick fox.") == std::vector<std::string>{"The", " ", "quick", " ", "fox", "."}, "plain words");
    require(items("don't re-enter") == std::vector<std::string>{"don't", " ", "re-enter"}, "apostrophe and hyphen join");
    require(items("end- start'") == std::vector<std::string>{"end", "- ", "start", "'"}, "dangling joiners split off");
    require(items("say [tomato](/təmˈAtO/) now") ==
            std::vector<std::string>{"say", " ", "[tomato](/təmˈAtO/)", " ", "now"}, "inline pronunciation");
    require(items("a <tag> b") == std::vector<std::string>{"a", " ", "<tag>", " ", "b"}, "angle tag");
    require(items("a < b") == std::vector<std::string>{"a", " ", "<", " ", "b"}, "lone angle bracket");
    require(items("[x] y") == std::vector<std::string>{"[", "x", "] ", "y"}, "bracket without pronunciation");
    require(items("café naïve") == std::vector<std::string>{"café", " ", "naïve"}, "Latin-1 letters");
    require(items("12, 3") == std::vector<std::string>{"12, 3"}, "digits and punctuation stay together");
}

}  // namespace

int main() {
    try {
        test_frame_noise_matches_upstream();
        test_latin_items();
        std::cout << "pokka_tts frame noise and text items: passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
