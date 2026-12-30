// Vocabulary file and prompt assembly of F5-TTS on small synthetic vocabularies:
// LF and CRLF line ends, with all, some and none of the tokens of Habibi Unified, with
// and without curly quotes.
#include "engine/community_models/f5_tts/synthesize.h"
#include "test_assert.h"

#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

namespace {

using Entries = std::vector<std::string>;
using Ids = std::vector<int32_t>;

struct ScopedTempDir {
    std::filesystem::path path;

    ScopedTempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("audiocpp_f5_tts_prompt_" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    ScopedTempDir(const ScopedTempDir &) = delete;
    ScopedTempDir & operator=(const ScopedTempDir &) = delete;
};

// The text of a vocab.txt: one entry per line, its line number is its id.
std::string vocab_text(const Entries & entries, const Entries & marks, const std::string & line_end) {
    std::string text;
    for (const auto & entry : entries) text += entry + line_end;
    for (const auto & mark : marks) text += mark + line_end;
    return text;
}

void check(
    const std::string & label, const std::string & vocab, const std::string & dialect,
    const std::string & ref_text, const Ids & expected) {
    const ScopedTempDir dir;
    {
        std::ofstream out(dir.path / "vocab.txt", std::ios::binary);
        out << vocab;
        engine::test::require(out.good(), "cannot write vocab.txt");
    }
    const auto ids = engine::models::f5_tts::f5_test_token_ids(
        (dir.path / "model.safetensors").string(), dialect, ref_text, "ba\xD0\xB1");
    std::string got;
    for (const auto id : ids) got += " " + std::to_string(id);
    engine::test::require(ids == expected, label + ": wrong token ids:" + got);
}

}  // namespace

int main() {
    try {
        const Entries letters = {" ", ".", "a", "b", "\xD0\xB1"};
        const std::string unk = "\xE2\x93\xAA";
        const std::string msa = "\xE2\x91\xA0";
        const std::string open = "\xE3\x80\x88";
        const std::string close = "\xE3\x80\x89";
        const std::string lsquo = "\xE2\x80\x98", rsquo = "\xE2\x80\x99";
        const std::string ldquo = "\xE2\x80\x9C", rdquo = "\xE2\x80\x9D";
        const std::string quoted = ldquo + "a" + rdquo + lsquo + "b" + rsquo + ";";
        const Ids plain = {2, 3, 1, 0, 3, 2, 4};  // "ab." + space + "ba\xD0\xB1"
        const Ids straight = {5, 2, 5, 6, 3, 6, 7, 0, 3, 2, 4};  // "\"a\"'b'," + space + "ba\xD0\xB1"
        for (const char * line_end : {"\n", "\r\n"}) {
            const std::string end = line_end[0] == '\n' ? "LF, " : "CRLF, ";
            // F5-TTS, its finetunes and Habibi Specialized: reference + text, whatever the dialect.
            const auto f5 = vocab_text(letters, {}, line_end);
            check(end + "plain", f5, "UNK", "ab.", plain);
            check(end + "plain, dialect ignored", f5, "MSA", "ab.", plain);
            check(end + "plain, unknown character", f5, "UNK", "x", {0, 0, 3, 2, 4});
            check(end + "plain, empty reference", f5, "UNK", "", {3, 2, 4});
            check(end + "plain, no space after a non-ASCII reference", f5, "UNK", "\xD0\xB1", {4, 3, 2, 4});
            check(end + "plain, last line without its \\n", f5.substr(0, f5.size() - 1), "UNK", "ab.", plain);
            // Curly quotes and ';' are replaced, unless the vocabulary has '‘' like those of Habibi.
            check(end + "F5-TTS, curly quotes", vocab_text(letters, {"\"", "'", ",", ";"}, line_end), "UNK", quoted, straight);
            check(end + "finetune with some curly quotes",
                vocab_text(letters, {"\"", "'", ",", ";", ldquo, rdquo, rsquo}, line_end), "UNK", quoted, straight);
            check(end + "Habibi Specialized, curly quotes",
                vocab_text(letters, {"\"", "'", ",", ";", lsquo, rsquo}, line_end), "UNK", quoted,
                {0, 2, 0, 9, 3, 10, 8, 0, 3, 2, 4});
            // Habibi Unified: dialect token and brackets around both.
            const auto unified = vocab_text(letters, {unk, msa, open, close}, line_end);
            check(end + "Unified", unified, "UNK", "ab.", {5, 7, 2, 3, 1, 0, 3, 2, 4, 8});
            check(end + "Unified, curly quotes",
                vocab_text(letters, {unk, msa, open, close, "\"", "'", ",", ";", ldquo, rdquo, lsquo, rsquo}, line_end),
                "UNK", quoted, {5, 7, 13, 2, 14, 15, 3, 16, 12, 0, 3, 2, 4, 8});
            check(end + "Unified, MSA", unified, "MSA", "ab.", {6, 7, 2, 3, 1, 0, 3, 2, 4, 8});
            check(end + "Unified, unknown dialect", unified, "XYZ", "ab.", {5, 7, 2, 3, 1, 0, 3, 2, 4, 8});
            // Only some of the tokens, as another CJK vocabulary may have them: plain.
            for (const Entries & some : {
                     Entries{msa, open, close}, {unk, open, close}, {unk, msa, close}, {unk, msa, open}}) {
                check(end + "some of the tokens", vocab_text(letters, some, line_end), "MSA", "ab.", plain);
            }
        }
    } catch (const std::exception & error) {
        std::cerr << "f5_tts_prompt_test failed: " << error.what() << "\n";
        return 1;
    }
    std::cout << "f5_tts_prompt_test passed\n";
    return 0;
}
