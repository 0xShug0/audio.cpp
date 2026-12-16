#include "engine/models/crisperwhisper/model.h"

#include "test_assert.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <tuple>
#include <utility>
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
    double chunk = 30.0, overlap = 4.0;  // audio_chunk_duration_sec, audio_chunk_overlap_sec
    bool eos = true;
    bool reach_back = false;  // audio_chunk_mode=auto_overlap

    CrisperWhisperSeekPlan plan() const {
        CrisperWhisperSeekWindow window;
        window.start = at(start);
        window.samples = at(length);
        window.input_samples = at(input);
        window.window_samples = at(chunk);
        window.overlap_samples = at(overlap);
        window.reach_back = reach_back;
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

void short_window_keeps_its_words() {
    // audio_chunk_duration_sec=0.8, audio_chunk_overlap_sec=0.2: the edge margin is the 0.2 s overlap, not 1 s.
    Window w;
    w.length = w.chunk = 0.8;
    w.overlap = 0.2;
    w.input = 3.5;
    w.words = {{"a", 0.05, 0.45}, {"b", 0.55, 0.8}};
    auto plan = w.plan();
    require_eq(plan.keep, size_t{1}, "word clear of the 0.2 s edge is committed");
    require_next(plan, 0.45, "short window continues after its kept word");

    // Every word of the window reaches into the margin and the next window could not start at the first one:
    // the window steps like the fixed plan (words that start before the margin, next window at the margin)
    // rather than commit nothing.
    w.words = {{"a", 0.1, 0.7}};
    plan = w.plan();
    require_eq(plan.keep, size_t{1}, "a short window never commits nothing because of the edge margin");
    require_next(plan, 0.6, "next window at the margin, as the fixed plan");
    w.words = {{"[breath]", 0.0, 0.8}, {"b", 0.65, 0.8}};
    plan = w.plan();
    require_eq(plan.keep, size_t{1}, "a tag stretched over the window is committed, a word inside the margin is not");
    require_next(plan, 0.6, "the word inside the margin is heard again");
    // A window that ran out of tokens does not fall back: its words may be a loop.
    w.eos = false;
    w.words = {{"a", 0.1, 0.7}};
    plan = w.plan();
    require_eq(plan.keep, size_t{0}, "unfinished short window");
    require_next(plan, 0.2, "unfinished short window moves the minimum advance");

    // ... but with a full window, a lone word near the edge still goes to the next window, which starts at it.
    Window full;
    full.words = {{"late", 28.6, 29.5}};
    plan = full.plan();
    require_eq(plan.keep, size_t{0}, "late word of a full window");
    require_next(plan, 28.6, "next window starts at the late word");
}

void short_window_margins_scale() {
    // The minimum advance is a quarter of a short window, and the edge margin also at most a quarter of it.
    Window w;
    w.length = w.chunk = 2.0;
    w.overlap = 1.5;
    w.input = 20.0;
    w.words = {{"a", 0.0, 0.1}};
    auto plan = w.plan();
    require_next(plan, 0.5, "minimum advance of a 2 s window");
    w.words = {{"a", 0.0, 0.4}, {"b", 0.5, 1.4}, {"c", 1.5, 1.6}};
    plan = w.plan();
    require_eq(plan.keep, size_t{2}, "edge margin of a 2 s window is 0.5 s");
    // With no overlap there is no margin: words up to the window edge are committed, as fixed windows do.
    w.overlap = 0.0;
    w.words = {{"a", 0.0, 0.4}, {"b", 0.5, 1.99}};
    plan = w.plan();
    require_eq(plan.keep, size_t{2}, "no overlap, no edge margin");
}

void auto_overlap_reaches_back() {
    // auto_overlap: the next window starts audio_chunk_overlap_sec before the last kept word ends, so it hears again
    // the words its context ends with, as a fixed window does. Everything else is planned as in auto.
    Window w;
    w.reach_back = true;
    w.start = 100.0;
    w.words = speech_words(0.5, 9.0);
    auto plan = w.plan();
    require_eq(plan.keep, w.words.size(), "auto_overlap: early stop keeps every word");
    require_next(plan, 100.0 + w.words.back().end - 4.0, "auto_overlap: early stop reaches back 4 s");

    w.words = speech_words(0.0, 29.0);
    plan = w.plan();
    require_next(plan, 100.0 + w.words.back().end - 4.0, "auto_overlap: full window reaches back 4 s");

    w.words = speech_words(20.0, 29.6);  // the last word ends within 1 s of the edge
    plan = w.plan();
    require_eq(plan.keep, w.words.size() - 1, "auto_overlap: edge word is not committed");
    require_next(plan, 100.0 + w.words[w.words.size() - 2].end - 4.0, "auto_overlap: reach back from the kept word");

    w.eos = false;
    w.words = speech_words(0.0, 20.0);
    plan = w.plan();
    require_eq(plan.keep, w.words.size() - 1, "auto_overlap: unfinished window drops its last word");
    require_next(plan, 100.0 + w.words[w.words.size() - 2].end - 4.0, "auto_overlap: unfinished window");
    w.eos = true;

    w.overlap = 0.0;
    w.words = speech_words(0.0, 29.0);
    plan = w.plan();
    require_next(plan, 100.0 + w.words.back().end, "auto_overlap: no overlap, no reach back");

    // A window that commits no timed word moves as in auto.
    Window empty;
    empty.reach_back = true;
    empty.start = 60.0;
    plan = empty.plan();
    require_next(plan, 90.0, "auto_overlap: empty window moves a full window");

    // The tail of the last window reaches back too.
    Window last;
    last.reach_back = true;
    last.start = 580.0;
    last.length = 20.0;
    last.words = speech_words(0.0, 10.0);
    last.speech = speech_mask({{0.0, 10.0}, {12.0, 15.0}});
    plan = last.plan();
    require_next(plan, 580.0 + last.words.back().end - 4.0, "auto_overlap: final window tail");

    // Short chunk settings reach back their overlap, never below the minimum advance.
    Window shrt;
    shrt.reach_back = true;
    shrt.length = shrt.chunk = 0.8;
    shrt.overlap = 0.2;
    shrt.input = 3.5;
    shrt.words = {{"a", 0.05, 0.45}, {"b", 0.55, 0.8}};
    plan = shrt.plan();
    require_next(plan, 0.25, "auto_overlap: short window reaches back the 0.2 s overlap");
    shrt.words = {{"a", 0.0, 0.3}};
    plan = shrt.plan();
    require_next(plan, 0.2, "auto_overlap: minimum advance");
}

// Plays a recording of `count` words (0.4 s each, one every 0.5 s) through the planner with the given chunk
// settings. A window hears the words that start inside it, cut at its end. With reach_back (auto_overlap) it also
// hears committed words again; CrisperWhisper transcribes only what follows its context, so those are left out.
// Returns the committed words.
std::vector<int> committed_words(double chunk, double overlap, int count, bool reach_back = false) {
    std::vector<int> committed;
    Window w;
    w.chunk = chunk;
    w.overlap = overlap;
    w.reach_back = reach_back;
    w.input = 0.5 * count;
    for (int window = 0; window < 4 * count; ++window) {
        w.length = std::min(chunk, w.input - w.start);
        w.words.clear();
        std::vector<int> ids;
        for (int i = 0; i < count; ++i) {
            const double from = 0.5 * i + 0.05 - w.start;
            if (from >= -1e-9 && from < w.length && (!reach_back || committed.empty() || i > committed.back())) {
                w.words.push_back({"w", from, std::min(from + 0.4, w.length)});
                ids.push_back(i);
            }
        }
        w.speech = speech_mask({{0.0, w.length}});
        const auto plan = w.plan();
        committed.insert(committed.end(), ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(plan.keep));
        if (!plan.next_start) {
            break;
        }
        require(*plan.next_start > at(w.start), "every window advances");
        w.start = static_cast<double>(*plan.next_start) / kRate;
    }
    return committed;
}

void short_windows_lose_no_words() {
    for (const auto & [chunk, overlap] : std::vector<std::pair<double, double>>{{0.8, 0.2}, {1.0, 0.0}, {2.0, 0.5},
             {5.0, 1.0}}) {
        const auto label = "chunk " + std::to_string(chunk) + " overlap " + std::to_string(overlap);
        const auto committed = committed_words(chunk, overlap, 20);
        require_eq(committed.size(), size_t{20}, label + ": every word is committed once");
        for (int i = 0; i < 20; ++i) {
            require_eq(committed[static_cast<size_t>(i)], i, label + ": word order");
        }
    }
}

void auto_overlap_loses_no_words() {
    for (const auto & [chunk, overlap, count] : std::vector<std::tuple<double, double, int>>{
             {0.8, 0.2, 20}, {1.0, 0.0, 20}, {2.0, 0.5, 20}, {5.0, 1.0, 20}, {30.0, 4.0, 200}}) {
        const auto label = "auto_overlap chunk " + std::to_string(chunk) + " overlap " + std::to_string(overlap);
        const auto committed = committed_words(chunk, overlap, count, true);
        require_eq(committed.size(), static_cast<size_t>(count), label + ": every word is committed once");
        for (int i = 0; i < count; ++i) {
            require_eq(committed[static_cast<size_t>(i)], i, label + ": word order");
        }
    }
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
        short_window_keeps_its_words();
        short_window_margins_scale();
        short_windows_lose_no_words();
        auto_overlap_reaches_back();
        auto_overlap_loses_no_words();
    } catch (const std::exception & error) {
        std::cerr << "crisperwhisper_longform_test: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
