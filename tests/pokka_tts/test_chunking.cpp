#include "engine/community_models/pokka_tts/chunking.h"
#include "engine/framework/text/codepoints.h"
#include "../unittests/test_assert.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace engine::community_models::pokka_tts;
using engine::test::require;
using engine::test::require_eq;

// Stand-in for the Pokka frontend: one prefix token, then one token per code
// point that is neither whitespace nor sentence punctuation.
std::vector<int32_t> fake_encode(std::string_view text) {
    std::vector<int32_t> ids{0};
    for (const char32_t c : engine::text::utf8_to_utf32(text)) {
        if (engine::text::is_unicode_whitespace(c) || std::u32string_view(U".,;:!?").find(c) != std::u32string_view::npos)
            continue;
        ids.push_back(static_cast<int32_t>(c));
    }
    return ids;
}

TokenChunkOptions options(size_t max_tokens, int64_t chunk_size = 1000,
                          engine::text::TextChunkMode mode = engine::text::TextChunkMode::Default) {
    TokenChunkOptions out;
    out.chunk_size = chunk_size;
    out.mode = mode;
    out.max_tokens = max_tokens;
    out.prefix_tokens = 1;
    return out;
}

std::vector<std::string> texts(const std::vector<EncodedChunk> & chunks) {
    std::vector<std::string> out;
    for (const auto & chunk : chunks) out.push_back(chunk.text);
    return out;
}

// The characters that carry tokens. A chunk without any is dropped, so only these must survive.
std::string spoken(std::string_view text) {
    std::u32string out;
    for (const auto id : fake_encode(text)) {
        if (id != 0) out.push_back(static_cast<char32_t>(id));
    }
    return engine::text::utf32_to_utf8(out);
}

// Every chunk fits, carries its own tokens and the chunks cover the spoken text in order.
void require_valid(const std::string & text, const std::vector<EncodedChunk> & chunks, const TokenChunkOptions & opts,
                   const std::string & label) {
    std::string joined;
    for (const auto & chunk : chunks) {
        require(chunk.tokens.size() <= opts.max_tokens, label + ": chunk over the token budget: " + chunk.text);
        require(chunk.tokens.size() > opts.prefix_tokens, label + ": empty chunk kept");
        require(chunk.tokens == fake_encode(chunk.text), label + ": tokens do not match the chunk text");
        joined += chunk.text;
    }
    require_eq(spoken(joined), spoken(text), label + ": text coverage");
}

void test_token_heavy_chunk() {
    std::string text;
    for (int i = 0; i < 23; ++i) text += (i ? " " : "") + std::string(9, static_cast<char>('a' + i % 26));
    const auto opts = options(50);
    const auto chunks = encode_text_chunks(text, opts, fake_encode);
    require_valid(text, chunks, opts, "token-heavy");
    require_eq(chunks.size(), size_t{5}, "five words (46 tokens) per chunk");
}

void test_breaks_are_preferred() {
    require(texts(encode_text_chunks("Aaaa bbbb. Cccc dddd eeee.", options(13), fake_encode)) ==
                std::vector<std::string>{"Aaaa bbbb.", "Cccc dddd eeee."},
            "cut after the last sentence that fits");
    require(texts(encode_text_chunks("aaaa, bbbb cccc dddd", options(11), fake_encode)) ==
                std::vector<std::string>{"aaaa,", "bbbb cccc", "dddd"},
            "cut after a clause, then between words");
}

void test_long_word() {
    const std::string word(1000, 'a');
    const auto opts = options(50);
    const auto chunks = encode_text_chunks(word, opts, fake_encode);
    require_valid(word, chunks, opts, "long word");
    require_eq(chunks.size(), size_t{21}, "49 letters per piece");
}

void test_pronunciation_stays_whole() {
    const std::string pronunciation = "[New York](/nˈu jˈɔɹk/)";
    const auto check = [&](const std::string & text, const TokenChunkOptions & opts, const std::string & label) {
        const auto chunks = encode_text_chunks(text, opts, fake_encode);
        require_valid(text, chunks, opts, label);
        bool whole = false;
        for (const auto & chunk : chunks) {
            const bool opens = chunk.text.find("[New") != std::string::npos;
            const bool complete = chunk.text.find(pronunciation) != std::string::npos;
            require(opens == complete, label + ": pronunciation cut: " + chunk.text);
            whole = whole || complete;
        }
        require(whole, label + ": pronunciation kept");
    };
    // The 20-code-point chunk budget ends inside the pronunciation.
    check("aaaa bbbb cccc " + pronunciation + " dddd eeee", options(1000, 20), "code point budget");
    // The token budget fills up just before it.
    check("aa bb cc " + pronunciation + " dd", options(25), "token budget");
    check("aa bb cc " + pronunciation + " dd", options(1000, 12, engine::text::TextChunkMode::Endline), "endline");
}

// Deterministic mixed inputs: the budget always holds and output repeats exactly.
void test_budget_always_holds() {
    uint32_t state = 12345;
    const auto next = [&](uint32_t bound) {
        state = state * 1664525U + 1013904223U;
        return (state >> 8) % bound;
    };
    const std::vector<std::string> extras = {"[tomato](/təmˈeɪtoʊ/)", "[New York](/nˈu jˈɔɹk/)", "...", "!?", "\n"};
    for (int round = 0; round < 40; ++round) {
        std::string text;
        const auto words = 5 + next(80);
        for (uint32_t w = 0; w < words; ++w) {
            if (!text.empty()) text += ' ';
            if (next(8) == 0) {
                text += extras[next(static_cast<uint32_t>(extras.size()))];
                continue;
            }
            text += std::string(1 + next(next(10) == 0 ? 120 : 12), static_cast<char>('a' + next(26)));
            if (next(5) == 0) text += ".,;:!?"[next(6)];
        }
        for (const size_t max_tokens : {size_t{8}, size_t{20}, size_t{64}, size_t{280}}) {
            for (const int64_t chunk_size : {int64_t{16}, int64_t{60}, int64_t{240}}) {
                for (const auto mode : {engine::text::TextChunkMode::Default, engine::text::TextChunkMode::Endline}) {
                    const auto opts = options(max_tokens, chunk_size, mode);
                    const auto label = "round " + std::to_string(round) + " max " + std::to_string(max_tokens) +
                                       " size " + std::to_string(chunk_size);
                    const auto first = encode_text_chunks(text, opts, fake_encode);
                    require_valid(text, first, opts, label);
                    require(texts(first) == texts(encode_text_chunks(text, opts, fake_encode)), label + ": not deterministic");
                }
            }
        }
    }
}

void test_edges() {
    require(encode_text_chunks("... !?", options(280), fake_encode).empty(), "prefix-only chunk dropped");
    const auto expensive = [](std::string_view text) {
        return std::vector<int32_t>(1 + 10 * engine::text::utf8_to_utf32(text).size(), 1);
    };
    bool threw = false;
    try {
        encode_text_chunks("ab", options(5), expensive);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "one code point over the budget throws");
    threw = false;
    try {
        encode_text_chunks("ab", options(1), fake_encode);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    require(threw, "a budget that only holds the prefix is rejected");
}

}  // namespace

int main() {
    try {
        test_token_heavy_chunk();
        test_breaks_are_preferred();
        test_long_word();
        test_pronunciation_stays_whole();
        test_budget_always_holds();
        test_edges();
        std::cout << "pokka_tts token-budget chunking: passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
