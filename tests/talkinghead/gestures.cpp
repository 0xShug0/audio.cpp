#include "engine/community_models/talkinghead/gestures.h"
#include "engine/framework/debug/profiler.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

int main(int argc, char ** argv) {
    namespace th = engine::community_models::talkinghead;
    namespace debug = engine::debug;
    const auto started = std::chrono::steady_clock::now();
    try {
        bool logging = false;
        std::string log_file;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--log") logging = true;
            else if (arg == "--log-file" && i + 1 < argc) log_file = argv[++i];
            else throw std::invalid_argument("Expected --log --log-file PATH");
        }
        if (!logging || log_file.empty()) throw std::invalid_argument("Require --log --log-file PATH");
        debug::configure_logging({true, log_file});
        const auto require = [](bool ok, const std::string & name) {
            if (!ok) throw std::runtime_error(name);
        };
        const auto near = [&](double actual, double expected, const std::string & name) {
            require(std::isfinite(actual) && std::abs(actual - expected) < 1e-5, name);
        };
        // Hand-derived Hann/sine values at quarter/eighth turns, not a second
        // implementation of the production curve or an implementation fixture.
        struct Golden { const char * type; size_t axis, m; std::vector<std::pair<size_t, double>> samples; };
        const std::vector<Golden> golden{
            {"nod", 0, 5, {{1, 4}, {3, -4}}},
            {"double_nod", 0, 9, {{1, 1.171572875}, {3, -6.828427125}}},
            {"shake", 1, 5, {{1, 2.828427125}, {2, -8}}},
            {"tilt", 2, 5, {{2, 8}}}, {"look_right", 1, 5, {{2, 8}}},
            {"look_left", 1, 5, {{2, -8}}}, {"look_up", 0, 5, {{2, -8}}}};
        for (const auto & g : golden) {
            const auto offsets = th::gesture_offsets({{.08, g.type, double(g.m) / 25, 8}}, g.m + 4);
            require(offsets.size() == g.m + 4, "curve output length");
            for (size_t i = 0; i < offsets.size(); ++i)
                for (size_t axis = 0; axis < 3; ++axis)
                    require(offsets[i][axis].has_value() == (axis == g.axis && i >= 2 && i < g.m + 2),
                            std::string(g.type) + " axis presence including zero endpoints");
            near(*offsets[2][g.axis], 0, "start endpoint");
            near(*offsets[g.m + 1][g.axis], 0, "end endpoint");
            for (const auto & [j, value] : g.samples) near(*offsets[j + 2][g.axis], value, g.type);
        }
        // Python round uses ties-to-even: .02*25=.5 -> 0; .06*25=1.5 -> 2.
        for (const auto & [time, first] : std::vector<std::pair<double, size_t>>{{.02, 0}, {.06, 2}}) {
            const auto offsets = th::gesture_offsets({{time, "tilt", .2, 8}}, 8);
            for (size_t i = 0; i < offsets.size(); ++i)
                require(offsets[i][2].has_value() == (i >= first && i < first + 5), "ties-even start");
            near(*offsets[first + 2][2], 8, "ties-even peak");
        }
        for (const auto & [duration, count] : std::vector<std::pair<double, size_t>>{{.02, 2}, {.06, 2}, {.10, 2}, {.18, 4}}) {
            const auto offsets = th::gesture_offsets({{0, "tilt", duration, 8}}, 7);
            for (size_t i = 0; i < offsets.size(); ++i)
                require(offsets[i][2].has_value() == (i < count), "ties-even duration and minimum two frames");
        }
        const auto clipped = th::gesture_offsets({{-.04, "nod", .2, 8}}, 6);
        require(clipped[0][0].has_value() && !clipped[4][0], "negative start clipping");
        near(*clipped[0][0], 4, "clipping preserves original curve phase");
        const auto truncated = th::gesture_offsets({{.16, "tilt", .2, 8}}, 6);
        require(!truncated[3][2] && truncated[4][2] && truncated[5][2], "right clipping");
        near(*truncated[5][2], 4, "right clipping preserves original phase");
        const auto overlap = th::gesture_offsets({{.08, "look_left", .2, 8}, {.08, "look_right", .2, 8},
                                                  {.08, "nod", .2, 8}, {.08, "nod", .2, 8}}, 9);
        for (size_t i = 2; i < 7; ++i) {
            require(overlap[i][1].has_value(), "cancellation retains presence");
            near(*overlap[i][1], 0, "opposite gestures cancel");
        }
        near(*overlap[3][0], 8, "overlapping nods add");
        const auto windowed = th::gesture_offsets({{.08, "nod", .2, 8}}, 3, 3);
        near(*windowed[0][0], 4, "window starts inside the original gesture");
        near(*windowed[1][0], 0, "window preserves gesture midpoint");
        near(*windowed[2][0], -4, "window preserves gesture phase after midpoint");
        require(th::gesture_offsets({}, 0).empty(), "zero frames");
        std::vector<float> waveform(3 * 16000, 0);
        std::fill_n(waveform.begin(), 2 * 16000, .25f);
        const auto events = th::auto_gestures(waveform, 123);
        const auto repeated = th::auto_gestures(waveform, 123);
        require(events.size() == 1 && repeated.size() == events.size(), "one phrase-end event");
        const auto & event = events.front();
        near(event.time_sec, 1.78, "upstream centered-RMS phrase-end time");
        require(event.type == "tilt" || event.type == "look_left" || event.type == "look_right" || event.type == "nod",
                "phrase-end gesture type");
        require(event.duration_sec >= .8 && event.duration_sec <= 1.1 && event.amplitude >= 2 && event.amplitude <= 4,
                "phrase-end duration and amplitude ranges");
        require(event.time_sec == repeated[0].time_sec && event.type == repeated[0].type &&
                event.duration_sec == repeated[0].duration_sec && event.amplitude == repeated[0].amplitude,
                "same-seed deterministic events");
        require(th::auto_gestures(std::vector<float>(3 * 16000, 0), 123).empty(), "silence has no gestures");
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & error) {
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        std::cerr << error.what() << '\n';
        return 1;
    }
}
