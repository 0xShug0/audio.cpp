#include "../../src/community_models/beat_this/processing.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace bt = engine::community_models::beat_this;

void check(bool condition) {
    if (!condition) throw std::runtime_error("Beat This! processing mismatch");
}

int main() {
    bool rejected = false;
    try {
        bt::log_mel({0}, 22050, 1, 1);
    } catch (const std::exception &) {
        rejected = true;
    }
    check(rejected);
    const auto mel = bt::log_mel(std::vector<float>(22050), 22050, 1, 1);
    check(mel.size() == 51 * 128);
    check(std::all_of(mel.begin(), mel.end(), [](float x) { return x == 0; }));
    const auto empty = bt::minimal({0, 0, -1, -1});
    check(empty.beats.empty() && empty.downbeats.empty());
    const auto inf = std::numeric_limits<float>::infinity();
    for (float value : {std::numeric_limits<float>::quiet_NaN(), inf, -inf}) {
        for (int channel : {0, 1}) {
            std::vector<float> invalid{1, 1, 0, 0};
            invalid[2 + channel] = value;
            try {
                bt::minimal(invalid);
            } catch (const std::runtime_error &) {
                continue;
            }
            throw std::runtime_error("Beat This! accepted non-finite logits");
        }
    }
    std::vector<float> logits(40, -1);
    logits[0] = logits[2] = 2;
    logits[4] = 1;
    logits[20] = logits[38] = 3;
    logits[15] = logits[25] = logits[39] = 1;
    const auto events = bt::minimal(logits);
    check(events.beats == std::vector<double>({0.01, 0.20, 0.38}));
    check(events.downbeats == std::vector<double>({0.20, 0.38}));
    for (int frames : {1, 1488, 1489, 2976, 3100}) {
        std::vector<float> input(frames * 128);
        for (int i = 0; i < frames; ++i) input[i * 128] = i + 1;
        int call = 0;
        const auto result = bt::track(input, [&](const auto & chunk) {
            const auto n = chunk.size() / 128;
            check(n == size_t(std::min(1500, frames + 12)));
            if (!call) check(chunk[0] == 0 && chunk[6 * 128] == 1);
            if ((call + 1) * 1488 >= frames) check(chunk[(n - 6) * 128] == 0);
            std::vector<float> out(2 * n);
            for (size_t i = 0; i < n; ++i) {
                out[2 * i] = chunk[i * 128];
                out[2 * i + 1] = call;
            }
            ++call;
            return out;
        });
        check(result.size() == size_t(2 * frames));
        for (int i = 0; i < frames; ++i) {
            check(result[2 * i] == i + 1);
            check(result[2 * i + 1] == i / 1488);
        }
    }
}
