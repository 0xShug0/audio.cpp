#include "server_protocol.h"

#include "engine/framework/io/json.h"
#include "engine/framework/runtime/errors.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using engine::runtime::StreamEvent;
using engine::runtime::TaskResult;
using engine::runtime::WordTimestamp;
using minitts::server::chunking_strategy_options;
using minitts::server::DetailStreamEvents;
using minitts::server::detail_options_object;

void require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

WordTimestamp word(const char * text, int64_t start, int64_t end) {
    WordTimestamp value;
    value.word = text;
    value.span.start_sample = start;
    value.span.end_sample = end;
    return value;
}

StreamEvent words_event(std::vector<WordTimestamp> words) {
    StreamEvent event;
    event.word_timestamps = std::move(words);
    return event;
}

// Applies transcript.words.delta events the way the API describes: keep the words before `index`, replace the
// rest with `words`. Returns the number of word entries the events carried.
size_t apply_deltas(const std::vector<std::string> & lines, std::vector<WordTimestamp> & client) {
    size_t entries = 0;
    for (const auto & line : lines) {
        const auto event = engine::io::json::parse(line);
        if (engine::io::json::require_string(event, "type") != "transcript.words.delta") {
            continue;
        }
        const auto index = static_cast<size_t>(event.find("index")->as_number());
        require(index <= client.size(), "words.delta index beyond the client's list");
        client.resize(index);
        for (const auto & item : event.find("words")->as_array()) {
            client.push_back(word(engine::io::json::require_string(item, "word").c_str(),
                static_cast<int64_t>(item.find("start_sample")->as_number()),
                static_cast<int64_t>(item.find("end_sample")->as_number())));
            ++entries;
        }
    }
    return entries;
}

bool same(const std::vector<WordTimestamp> & a, const std::vector<WordTimestamp> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].word != b[i].word || a[i].span.start_sample != b[i].span.start_sample ||
            a[i].span.end_sample != b[i].span.end_sample) {
            return false;
        }
    }
    return true;
}

// A cumulative list whose last word runs to the end of the decoded audio and may still change its text: each
// word is sent once, after a later word fixed its end, and the last one with the final result.
void cumulative_last_word_held_back() {
    DetailStreamEvents details(16000);
    std::vector<WordTimestamp> client;
    size_t entries = 0;
    entries += apply_deltas(details.events(words_event({word("Some", 13440, 32000)})), client);
    require(client.empty(), "the open last word is not sent");
    entries += apply_deltas(details.events(words_event({word("Some", 13440, 22400), word("call", 22400, 26240),
                                                 word("me", 26240, 30720), word("nature", 30720, 48000)})),
                     client);
    require(client.size() == 3 && client[0].span.end_sample == 22400, "settled words carry their final end");
    entries += apply_deltas(details.events(words_event({word("Some", 13440, 22400), word("call", 22400, 26240),
                                                 word("me", 26240, 30720), word("nature,", 30720, 50560),
                                                 word("others", 50560, 64000)})),
                     client);
    TaskResult result;
    result.word_timestamps = {word("Some", 13440, 22400), word("call", 22400, 26240), word("me", 26240, 30720),
                              word("nature,", 30720, 50560), word("others", 50560, 62720)};
    const auto final_lines = details.final_events(result, "{}");
    entries += apply_deltas(final_lines, client);
    require(same(client, result.word_timestamps), "the client's words equal the final words");
    require(entries == result.word_timestamps.size(), "each word is sent once");
    const auto done = engine::io::json::parse(final_lines.back());
    require(engine::io::json::require_string(done, "type") == "transcript.text.done", "done comes last");
}

// A word the model changes after it was sent is sent again with its index, and the client replaces it.
void settled_word_correction() {
    DetailStreamEvents details(16000);
    std::vector<WordTimestamp> client;
    size_t entries = apply_deltas(details.events(words_event({word("a", 0, 100), word("b", 100, 200), word("c", 200, 300)})),
                           client);
    require(client.size() == 2, "two settled words");
    entries += apply_deltas(details.events(words_event({word("a", 0, 150), word("b", 150, 200), word("c", 200, 300),
                                                 word("d", 300, 400)})),
                     client);
    const std::vector<WordTimestamp> corrected = {word("a", 0, 150), word("b", 150, 200), word("c", 200, 300)};
    require(same(client, corrected), "end correction applied");
    require(entries == 5, "a and b again, then c");
}

// Sessions that append committed words send only new ones, nothing held back; an appended word may start before
// the previous one ends without being taken for a new whole list.
void appended_words() {
    DetailStreamEvents details(48000);
    std::vector<WordTimestamp> client;
    auto first = words_event({word("one", 0, 4800), word("two", 4800, 9600)});
    first.word_timestamps_update = engine::runtime::WordTimestampsUpdate::Append;
    apply_deltas(details.events(first), client);
    require(client.size() == 2, "appended words are final at once");
    auto appended = words_event({word("three", 12000, 16800)});
    appended.word_timestamps_update = engine::runtime::WordTimestampsUpdate::Append;
    apply_deltas(details.events(appended), client);
    const std::vector<WordTimestamp> expected = {word("one", 0, 4800), word("two", 4800, 9600),
                                                 word("three", 12000, 16800)};
    require(same(client, expected), "appended words are sent as they come");
    TaskResult result;
    result.word_timestamps = client;
    require(details.final_events(result, "{}").size() == 1, "nothing left to send at the end");
}

StreamEvent segment_event(std::vector<WordTimestamp> words, int64_t start, int64_t end) {
    StreamEvent event = words_event(std::move(words));
    engine::runtime::VoiceActivityEvent activity;
    activity.kind = engine::runtime::VoiceActivityEvent::Kind::SpeechSegment;
    activity.sample = end;
    activity.segment = engine::runtime::SpeechSegment{{start, end}, 0.0F, ""};
    event.voice_activity.push_back(activity);
    return event;
}

std::string event_type(const std::string & line) {
    return engine::io::json::require_string(engine::io::json::parse(line), "type");
}

// A closed segment ends the phrase: its open last word is sent at once, ahead of the segment event, and a later
// change to it (Kroko stretches the end to the next word's start) goes out when a following word settles it.
void phrase_end_releases_last_word() {
    DetailStreamEvents details(16000);
    std::vector<WordTimestamp> client;
    apply_deltas(details.events(words_event({word("Some", 100, 200), word("you.", 200, 300)})), client);
    require(client.size() == 1, "open last word held");
    const auto lines = details.events(segment_event({word("Some", 100, 200), word("you.", 200, 320)}, 0, 320));
    require(lines.size() == 2 && event_type(lines[0]) == "transcript.words.delta" &&
                event_type(lines[1]) == "transcript.text.segment",
            "the phrase's words come before its segment");
    apply_deltas(lines, client);
    require(client.size() == 2 && client[1].span.end_sample == 320, "the last word goes with its segment");
    require(details.events(words_event({word("Some", 100, 200), word("you.", 200, 900)})).empty(),
            "a released word that keeps growing is not resent while it is still the last");
    size_t entries = apply_deltas(
        details.events(words_event({word("Some", 100, 200), word("you.", 200, 1000), word("Again", 1000, 1100)})),
        client);
    require(entries == 1 && client.size() == 2 && client[1].span.end_sample == 1000,
            "its final end goes out once a later word follows, the new word stays held");
}

// A session that keeps back the word it is still decoding marks its whole lists final: nothing is held back.
void whole_list_final() {
    DetailStreamEvents details(16000);
    std::vector<WordTimestamp> client;
    auto event = words_event({word("So.", 18560, 36480)});
    event.word_timestamps_update = engine::runtime::WordTimestampsUpdate::ReplaceFinal;
    apply_deltas(details.events(event), client);
    require(client.size() == 1, "a final whole list is sent in full");
}

// Appended words that overlap the previous ones are still appended.
void overlapping_append() {
    DetailStreamEvents details(16000);
    std::vector<WordTimestamp> client;
    auto first = words_event({word("w0", 0, 100), word("w1", 100, 200)});
    first.word_timestamps_update = engine::runtime::WordTimestampsUpdate::Append;
    auto second = words_event({word("w2", 190, 300)});
    second.word_timestamps_update = engine::runtime::WordTimestampsUpdate::Append;
    size_t entries = apply_deltas(details.events(first), client);
    entries += apply_deltas(details.events(second), client);
    require(client.size() == 3 && entries == 3, "no list taken back");
}

// A model that reports words only with its final result keeps them in transcript.text.done only.
void final_only_words() {
    DetailStreamEvents details(16000);
    require(details.events(StreamEvent{}).empty(), "no events without words");
    TaskResult result;
    result.word_timestamps = {word("x", 0, 10)};
    require(details.final_events(result, "{}").size() == 1, "no words.delta for final-only words");
}

// Request fields the caller got wrong are client errors (InvalidRequestError, answered with 400), not faults.
template <typename Fn>
void require_invalid_request(Fn fn, std::string_view message) {
    try {
        fn();
    } catch (const engine::runtime::InvalidRequestError &) {
        return;
    } catch (const std::exception & ex) {
        throw std::runtime_error(std::string(message) + ": wrong exception: " + ex.what());
    }
    throw std::runtime_error(std::string(message) + ": accepted");
}

void request_fields() {
    require(detail_options_object("{\"seed\":-1}").is_object(), "an options object reads");
    require_invalid_request([] { detail_options_object("{bad"); }, "options that do not parse");
    require_invalid_request([] { detail_options_object("[1]"); }, "options that are not an object");
    const auto options = chunking_strategy_options(
        std::string("{\"type\":\"server_vad\",\"silence_duration_ms\":500,\"threshold\":0.5,\"prefix_padding_ms\":300}"));
    require(options.size() == 1 && options.at("endpoint_silence_ms") == "500", "server_vad becomes endpoint_silence_ms");
    for (const char * bad : {"{bad", "[1]", "\"auto\"", "auto", "{\"type\":1}", "{\"type\":\"semantic_vad\"}",
                             "{\"type\":\"server_vad\"}",
                             "{\"type\":\"server_vad\",\"silence_duration_ms\":\"500\"}",
                             "{\"type\":\"server_vad\",\"silence_duration_ms\":-1}",
                             "{\"type\":\"server_vad\",\"silence_duration_ms\":0.5}",
                             "{\"type\":\"server_vad\",\"silence_duration_ms\":1e30}",
                             "{\"type\":\"server_vad\",\"silence_duration_ms\":500,\"threshold\":\"0.5\"}",
                             "{\"type\":\"server_vad\",\"silence_duration_ms\":500,\"prefix_padding_ms\":\"x\"}",
                             "{\"type\":\"server_vad\",\"silence_duration_ms\":500,\"create_response\":true}"}) {
        require_invalid_request([bad] { chunking_strategy_options(std::string(bad)); }, bad);
    }
}

} // namespace

int main() {
    try {
        cumulative_last_word_held_back();
        settled_word_correction();
        appended_words();
        phrase_end_releases_last_word();
        whole_list_final();
        overlapping_append();
        final_only_words();
        request_fields();
    } catch (const std::exception & ex) {
        std::cerr << "server detail stream test failed: " << ex.what() << "\n";
        return 1;
    }
    std::cout << "server detail stream test passed\n";
    return 0;
}
