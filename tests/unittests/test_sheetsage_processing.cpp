#include "engine/models/sheetsage/processing.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    try {
        // Expected spellings from the Python notation implementation.
        const std::vector<std::array<std::string, 4>> cases = {
            {"A#:major", "A#:maj/3", "Bb", "Bb/D"},
            {"D#:major", "D#:maj7/7", "Eb", "Ebmaj7/D"},
            {"G#:major", "G:min7/5", "Ab", "Gm7/D"},
            {"G:minor", "G:min/b3", "Gm", "Gm/Bb"},
            {"A#:minor", "A#:maj/5", "Bbm", "Bb/F"},
            {"C#:major", "G#:7", "Db", "Ab7"},
            {"G:major", "A#:maj", "G", "Bb"},
            {"E:major", "C:maj", "E", "C"},
            {"C:major", "C:maj/2", "C", "C/D"},
            {"G:major", "G:maj", "G", "G"},
        };
        const auto beats = [](size_t count) {
            std::vector<engine::models::sheetsage::SheetSage2Event> events(count);
            for (size_t i = 0; i < events.size(); ++i) {
                auto & event = events[i];
                event.time = static_cast<float>(i) * 0.5F;
                event.subbeat = event.source_subbeat = event.global_subbeat = static_cast<int64_t>(i) * 8;
                event.timestamp = event.time;
                event.meter = std::make_pair(4, 4);
                event.eighth_position = static_cast<int64_t>(i % 4) * 2;
            }
            return events;
        };
        for (const auto & test : cases) {
            auto events = beats(9);
            events[0].key = test[0];
            events[0].chord = test[1];
            events[0].notes.push_back({70, 0, 3, 4});
            events[0].note_end_times.push_back(0.5F);
            events[4].notes.push_back({59, 0, 3, 4});
            events[4].note_end_times.push_back(2.5F);
            const auto abc = engine::models::sheetsage::events_to_abc(events, 4.0);
            // MIDI 59 is B below middle C, written C flat in Db and Bbm, as in the Python.
            const std::string low = test[2] == "Bbm" || test[2] == "Db" ? "_C4" : "B,4";
            if (abc.find("K:" + test[2] + "\n") == std::string::npos ||
                abc.find("\"" + test[3] + "\"") == std::string::npos ||
                abc.find(low) == std::string::npos) {
                throw std::runtime_error("notation mismatch for " + test[0] + " " + test[1] + "\n" + abc);
            }
        }
        // Each chord takes the key at its middle (the Python's export example).
        auto events = beats(16);
        events[0].key = "D#:major";
        events[0].chord = "D#:maj/3";
        events[4].chord = "G#:maj";
        events[8].key = "G#:minor";
        events[8].chord = "D#:min";
        const auto abc = engine::models::sheetsage::events_to_abc(events, 8.0);
        for (const std::string expected : {"K:Eb\n", "\"Eb/G\"", "\"Ab\"", "K:G#m", "\"D#m\""}) {
            if (abc.find(expected) == std::string::npos) {
                throw std::runtime_error("key change mismatch, missing " + expected + "\n" + abc);
            }
        }
        std::cout << "PASS SheetSage2 key signatures and chord inversions\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
