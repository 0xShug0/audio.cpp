#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/mandarin_pinyin_reader.h"

#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

// Manual external-dictionary parity test. The dependency-free unit test lives
// in tests/unittests; no generated dictionary or reference dump is vendored.
int main(int argc, char ** argv) try {
    namespace json = engine::io::json;
    using namespace engine::text;
    std::string dictionary_path, vectors_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--log") engine::debug::configure_logging({true, std::nullopt});
        else if (arg == "--dictionary" && i + 1 < argc) dictionary_path = argv[++i];
        else if (arg == "--vectors" && i + 1 < argc) vectors_path = argv[++i];
        else throw std::invalid_argument("Unknown or incomplete argument: " + arg);
    }
    if (dictionary_path.empty() || vectors_path.empty()) {
        throw std::invalid_argument("Required: --dictionary mandarin_pinyin.tsv --vectors reference.json --log");
    }
    const auto started = std::chrono::steady_clock::now();
    std::ifstream stream(dictionary_path, std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot open dictionary: " + dictionary_path);
    const std::string dictionary{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    const auto reader = MandarinPinyinReader::from_tsv(dictionary);
    engine::debug::timing_log_scalar("mandarin_pinyin.dictionary_load_ms", engine::debug::elapsed_ms(started));
    const auto vectors = json::parse_file(vectors_path);
    size_t passed = 0;
    for (const auto & item : vectors.require("syllables").as_array()) {
        const auto & input = item.require("input").as_string();
        const auto & expected = item.require("expected").as_string();
        const auto actual = MandarinPinyinSyllable(input).numbered();
        if (actual != expected) throw std::runtime_error("Syllable mismatch: " + input + " -> " + actual + "; expected " + expected);
        ++passed;
    }
    for (const auto & item : vectors.require("readings").as_array()) {
        const auto & input = item.require("text").as_string();
        const auto & mode = item.require("mode").as_string();
        if (mode != "word" && mode != "longest" && mode != "segmented") throw std::invalid_argument("Unknown reference matching mode");
        std::vector<std::string> words;
        if (mode == "segmented") {
            for (const auto & word : item.require("words").as_array()) words.push_back(word.as_string());
        } else {
            words.push_back(input);
        }
        std::string actual, original;
        for (const auto & word : words) {
            size_t offset = 0;
            for (const auto & reading : reader.resolve_readings(word, mode == "longest" ? MandarinPinyinMatch::LongestPhrase : MandarinPinyinMatch::WholeWord)) {
                if (reading.kind == MandarinPinyinReadingKind::UnresolvedHan) throw std::runtime_error("Unresolved reference character: " + reading.text);
                if (reading.byte_offset != offset) throw std::runtime_error("Reference source offset changed");
                offset += reading.text.size();
                original += reading.text;
                actual += reading.syllable ? reading.syllable->numbered() : reading.text;
            }
        }
        const auto & expected = item.require("expected").as_string();
        if (original != input || actual != expected) {
            throw std::runtime_error(mode + " mismatch: " + input + " -> " + actual + "; expected " + expected);
        }
        ++passed;
    }
    engine::debug::trace_log_scalar("mandarin_pinyin.reference.cases", static_cast<uint64_t>(passed));
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
    std::cout << "mandarin_pinyin_reference passed " << passed << " cases\n";
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
