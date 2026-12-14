#include "engine/framework/sampling/torch_cpu_random.h"

#include "test_assert.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Reference values: tests/unittests/torch_cpu_randn_reference.py.

namespace {

using engine::test::require;

struct RandnCase {
    uint32_t seed;
    size_t count;
    uint64_t checksum;
    std::vector<std::pair<size_t, float>> spots;
};

const std::vector<RandnCase> & cases() {
    static const std::vector<RandnCase> values = {
    {0U, 3200, 0x3D62E6E9E22465E2ULL, {{0, -0x1.20370a0000000p+0F}, {8, 0x1.4a02700000000p-2F}, {15, -0x1.fa6cf80000000p-3F}, {16, -0x1.5a47840000000p+0F}, {3184, 0x1.b6e00e0000000p-1F}, {3199, 0x1.3fcd360000000p-3F}}},
    {1234U, 3200, 0x8C906B4952203149ULL, {{0, -0x1.c999680000000p-4F}, {8, -0x1.b8d6880000000p-3F}, {15, -0x1.0598740000000p+0F}, {16, 0x1.9900960000000p-1F}, {3184, 0x1.3a7a460000000p+1F}, {3199, -0x1.7707ec0000000p-6F}}},
    {4294967295U, 3200, 0xDE71428155C2B52BULL, {{0, -0x1.5507b40000000p+1F}, {8, -0x1.c061f40000000p+0F}, {15, 0x1.2095380000000p-3F}, {16, 0x1.cb1c420000000p+0F}, {3184, 0x1.5cf4220000000p-1F}, {3199, 0x1.071b200000000p-1F}}},
    {1234U, 35, 0xB244A4A931E2F65FULL, {{0, -0x1.c999680000000p-4F}, {8, -0x1.b8d6880000000p-3F}, {15, -0x1.0598740000000p+0F}, {16, 0x1.9900960000000p-1F}, {19, -0x1.de34980000000p-1F}, {34, -0x1.3f9dd40000000p+0F}}},
    {7U, 16, 0x8EA1894E5F6EB846ULL, {{0, -0x1.a3e8ac0000000p-1F}, {8, 0x1.da63d80000000p-1F}, {15, 0x1.1715100000000p+0F}}},
    {7U, 17, 0xAE5C406BE95AA895ULL, {{0, -0x1.a3e8ac0000000p-1F}, {1, -0x1.4c5b320000000p-2F}, {8, -0x1.b2a4240000000p-1F}, {15, -0x1.5c19d20000000p+0F}, {16, -0x1.bbc0500000000p-1F}}},
    };
    return values;
}

uint64_t fnv1a64(const std::vector<float> & values) {
    uint64_t hash = 0xCBF29CE484222325ULL;
    for (const float value : values) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int shift = 0; shift < 32; shift += 8) {
            hash = (hash ^ ((bits >> shift) & 0xFFU)) * 0x100000001B3ULL;
        }
    }
    return hash;
}

void test_reference() {
    for (const auto & item : cases()) {
        const auto noise = engine::sampling::generate_torch_cpu_randn(item.count, item.seed);
        const std::string label = "seed " + std::to_string(item.seed) + " count " + std::to_string(item.count);
        require(noise.size() == item.count, label + ": size");
        for (const auto & [index, expected] : item.spots) {
            require(noise[index] == expected, label + " at " + std::to_string(index) + ": got " +
                                                  std::to_string(noise[index]) + ", expected " +
                                                  std::to_string(expected));
        }
        require(fnv1a64(noise) == item.checksum, label + ": checksum");
    }
}

void test_short_count() {
    bool rejected = false;
    try {
        (void)engine::sampling::generate_torch_cpu_randn(15, 0);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "fewer than 16 values are rejected");
}

}  // namespace

int main() {
    try {
        test_reference();
        test_short_count();
        std::cout << "torch_cpu_random_test passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "torch_cpu_random_test failed: " << ex.what() << "\n";
        return 1;
    }
}
