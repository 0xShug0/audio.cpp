#include "engine/models/sheetsage/processing.h"

#include "engine/framework/midi/midi_file.h"
#include "test_assert.h"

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
        using engine::midi::read_standard_midi_file;
        using engine::models::sheetsage::events_to_midi;
        using engine::test::require;
        require(read_standard_midi_file(events_to_midi({}, 1.0)).notes.empty(), "empty transcription");
        auto parts = beats(9);
        parts[0].notes = {{64, 0}, {64, 1}};
        parts[0].note_end_times = {0.125F, 4.5F};
        parts[0].chord = "C:maj/2";
        parts[6].chord = "N";
        const auto midi = read_standard_midi_file(events_to_midi(parts, 4.0));
        require(midi.ticks_per_beat == 960 && midi.notes.size() == 12, "two melodies and two inverted chords");
        int vocal = -1, instrumental = -1;
        std::array<int, 2> bass{};
        for (const auto & note : midi.notes) {
            if (note.pitch == 64 && note.offset_tick == 240) vocal = note.channel;
            if (note.pitch == 64 && note.offset_tick == 7680) instrumental = note.channel;
            if (note.pitch == 38 && note.onset_tick == 0 && note.offset_tick == 3840) ++bass[0];
            if (note.pitch == 38 && note.onset_tick == 3840 && note.offset_tick == 5760) ++bass[1];
        }
        require(vocal >= 0 && instrumental >= 0 && vocal != instrumental, "preserve separate melodies and clip to input");
        require(bass[0] == 1 && bass[1] == 1, "rearticulate inversion bass on downbeat and stop at N");
        for (int i = 0; i <= 360; ++i) {
            auto chord = beats(1);
            chord.front().chord = engine::models::sheetsage::sheetsage2_chord_label(true, i);
            const auto sequence = read_standard_midi_file(events_to_midi(chord, 1.0));
            require(sequence.notes.empty() == (i == 0), "chord vocabulary " + *chord.front().chord);
        }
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
