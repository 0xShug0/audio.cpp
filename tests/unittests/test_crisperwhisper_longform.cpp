#include "engine/models/crisperwhisper/model.h"

#include "test_assert.h"

#include <cstdint>
#include <iostream>
#include <vector>

using engine::models::crisperwhisper::CrisperWhisperSeekPlan;
using engine::models::crisperwhisper::CrisperWhisperSeekWindow;
using engine::models::crisperwhisper::CrisperWhisperWord;
using engine::models::crisperwhisper::plan_seek_window;
using engine::test::require;
using engine::test::require_eq;

namespace {

constexpr int64_t kRate = 16000;

int64_t at(double seconds) {
    return static_cast<int64_t>(seconds * kRate + 0.5);
}

// Words of 0.4 s each, one every 0.5 s, from `from` until `to` (seconds from the window start).
std::vector<CrisperWhisperWord> speech_words(double from, double to) {
    std::vector<CrisperWhisperWord> words;
    for (double t = from; t + 0.4 <= to + 1e-9; t += 0.5) {
        words.push_back({"w", t, t + 0.4});
    }
    return words;
}

// Speech energy per 10 ms frame of a 30 s window, on in the given [from, to) ranges.
std::vector<uint8_t> speech_mask(const std::vector<std::pair<double, double>> & ranges) {
    std::vector<uint8_t> speech(3000, 0);
    for (const auto & [from, to] : ranges) {
        for (auto f = static_cast<size_t>(from * 100); f < static_cast<size_t>(to * 100) && f < speech.size(); ++f) {
            speech[f] = 1;
        }
    }
    return speech;
}

struct Window {
    std::vector<CrisperWhisperWord> words;
    std::vector<uint8_t> speech = speech_mask({});
    double start = 0.0, length = 30.0, input = 600.0;
    bool eos = true;

    CrisperWhisperSeekPlan plan() const {
        CrisperWhisperSeekWindow window;
        window.start = at(start);
        window.samples = at(length);
        window.input_samples = at(input);
        window.reached_eos = eos;
        window.words = &words;
        window.speech = &speech;
        return plan_seek_window(window);
    }
};

void require_next(const CrisperWhisperSeekPlan & plan, double seconds, const std::string & label) {
    require(plan.next_start.has_value(), label + ": expected a next window");
    require_eq(*plan.next_start, at(seconds), label + " next start");
}

void seek_from_last_kept_word() {
    // A window that ends early (end-of-text after 9 s of a 30 s window) does not lose the rest:
    // the next window starts at its last word, not a fixed hop later.
    Window w;
    w.start = 100.0;
    w.words = speech_words(0.5, 9.0);
    const auto plan = w.plan();
    require_eq(plan.keep, w.words.size(), "early stop keeps every word");
    require_next(plan, 100.0 + w.words.back().end, "early stop");
}

void leave_edge_words_to_next_window() {
    Window w;
    w.words = speech_words(20.0, 29.6);  // the last word ends at 29.5 s, within 1 s of the edge
    const auto plan = w.plan();
    require_eq(plan.keep, w.words.size() - 1, "edge word is not committed");
    require_next(plan, w.words[w.words.size() - 2].end, "edge word");
}

void leave_last_word_of_unfinished_window() {
    Window w;
    w.eos = false;  // ran out of tokens: the last word may be cut
    w.words = speech_words(0.0, 20.0);
    const auto plan = w.plan();
    require_eq(plan.keep, w.words.size() - 1, "unfinished window drops its last word");
    require_next(plan, w.words[w.words.size() - 2].end, "unfinished window");
}

void leave_unplaced_words() {
    Window w;
    w.words = speech_words(0.0, 10.0);
    w.words.push_back({"unplaced", -1.0, -1.0});
    const auto plan = w.plan();
    require_eq(plan.keep, w.words.size() - 1, "unplaced trailing word is not committed");
    require_next(plan, w.words[w.words.size() - 2].end, "unplaced word");
}

void empty_window_moves_a_full_window() {
    Window w;
    w.start = 60.0;
    const auto plan = w.plan();
    require_eq(plan.keep, size_t{0}, "empty window");
    require_next(plan, 90.0, "empty window");
}

void every_seek_advances() {
    Window w;
    w.words = {{"a", 0.0, 0.3}};
    const auto plan = w.plan();
    require_next(plan, 1.0, "minimum advance");
}

void final_window_tail() {
    // The window reaches the end of the recording. If it stopped early with speech after its last word,
    // the tail is decoded again; otherwise the recording is done.
    Window w;
    w.start = 580.0;
    w.length = 20.0;
    w.words = speech_words(0.0, 10.0);
    w.speech = speech_mask({{0.0, 10.0}, {12.0, 15.0}});
    auto plan = w.plan();
    require_eq(plan.keep, w.words.size(), "final window keeps every word");
    require_next(plan, 580.0 + w.words.back().end, "final window with speech after the last word");

    w.speech = speech_mask({{0.0, 10.0}});
    plan = w.plan();
    require(!plan.next_start, "final window without speech after the last word ends the recording");

    w.speech = speech_mask({{0.0, 10.0}, {12.0, 15.0}});
    w.eos = false;
    plan = w.plan();
    require(!plan.next_start, "final window that ran out of tokens ends the recording");
}

}  // namespace

int main() {
    try {
        seek_from_last_kept_word();
        leave_edge_words_to_next_window();
        leave_last_word_of_unfinished_window();
        leave_unplaced_words();
        empty_window_moves_a_full_window();
        every_seek_advances();
        final_window_tail();
    } catch (const std::exception & error) {
        std::cerr << "crisperwhisper_longform_test: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
