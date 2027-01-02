#include "engine/community_models/mt_sidon/activity.h"
#include "test_assert.h"
#include <iostream>

int main() {
    using engine::community_models::mt_sidon::Activity;
    using engine::test::require;
    try {
        const std::vector<float> p{0.f, .8f, .35f, .2f, .6f, .35f,
                                   .9f, .1f, .35f, .9f, .1f, .35f,
                                   1.f, 1.f, 1.f};
        Activity two(p, 3, 2);
        require(two.size() == 2, "forced count");
        const auto first = two.window(0, 0, 2);
        const auto second = two.window(1, 1, 3);
        require(std::abs(first[0][0] - .7f) < 1e-6f, "pair mean, onset order");
        require(first[1][0] == .35f && first[1][1] == .9f, "unselected channel in background");
        require(second[0] == std::vector<float>(3, .9f), "odd tail ignored and last frame repeated");
        require(second[1][1] == .35f, "global activity stays aligned");
        require(Activity({.1f, .3f}, 2, 0).window(0, 0, 1)[0][0] == .3f, "short input fallback");
        require(Activity(std::vector<float>(100 * 3, .6f), 3, 0).size() == 1, "strict one-second threshold");
        require(Activity(std::vector<float>(102 * 3, .6f), 3, 0).size() == 3, "detect active speakers");
        require(Activity(std::vector<float>(102 * 8, .6f), 8, 0).size() == 4, "auto cap");
        for (int count : {-1, 4}) {
            bool rejected = false;
            try { Activity invalid(p, 3, count); } catch (const std::invalid_argument &) { rejected = true; }
            require(rejected, "reject unsupported count");
        }
        std::cout << "MT-Sidon activity: PASS\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
