#include "../../src/models/higgs_audio_stt/attention_mask.h"
#include "test_assert.h"

#include <limits>
#include <vector>

int main() {
    using engine::models::higgs_audio_stt::attention_mask_values;
    const auto mask = attention_mask_values(3, 3, {
        1, 1, 1, 1, 1, 1,
        1, 1, 1, 0, 0, 0,
        1, 1, 0, 0, 0, 0,
    });
    const float blocked = -std::numeric_limits<float>::infinity();
    const std::vector<float> expected = {
        0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, blocked, 0, 0, blocked, 0, 0, blocked,
        0, blocked, blocked, 0, blocked, blocked, 0, blocked, blocked,
    };
    engine::test::require(mask == expected, "expected only padded keys to be masked in each attention row");
}
