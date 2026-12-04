// Decoder prompts and token suppression for CrisperWhisper and plain Whisper checkpoints, on two tiny synthetic
// checkpoints (config, generation config and byte-level BPE tokenizer files written here; no weights are read).
// argv[1]: the family model spec (model_specs/crisperwhisper.json).

#include "engine/framework/model_spec/package.h"
#include "engine/models/crisperwhisper/model.h"

#include "test_assert.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using engine::models::crisperwhisper::CrisperWhisperAssets;
using engine::models::crisperwhisper::load_assets;
using engine::test::require;

namespace {

// Text tokens, then the Whisper control tokens, then (CrisperWhisper only) the mode and context tokens.
const std::vector<std::string> kText = {"h", "i", "\xC4\xA0", "\xC4\xA0h", "\xC4\xA0hi"};  // "Ġ" is U+0120
const std::vector<std::string> kWhisper = {"<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|ru|>", "<|de|>",
    "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"};
const std::vector<std::string> kCrisper = {"[verbatim_1]", "[verbatim_2]", "[verbatim_3]", "[verbatim_4]",
    "[verbatim_5]", "[intended_1]", "[intended_2]", "[intended_3]", "[intended_4]", "[intended_5]", "<ctx>", "<ectx>",
    "<vtx>", "<evtx>"};

void write(const std::filesystem::path & path, const std::string & text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    require(out.good(), "write " + path.string());
}

std::filesystem::path make_checkpoint(const std::string & name, bool crisper, const std::string & suppress) {
    const auto dir = std::filesystem::temp_directory_path() / ("crisperwhisper_prompt_test_" + name);
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    std::vector<std::string> added = kWhisper;
    if (crisper) {
        added.insert(added.end(), kCrisper.begin(), kCrisper.end());
    }
    const auto vocab_size = kText.size() + added.size();
    std::string vocab = "{", added_json = "[", added_decoder = "{";
    for (size_t i = 0; i < kText.size(); ++i) {
        vocab += (i ? "," : "") + std::string("\"") + kText[i] + "\":" + std::to_string(i);
    }
    vocab += "}";
    for (size_t i = 0; i < added.size(); ++i) {
        const auto id = std::to_string(kText.size() + i);
        const auto token = "{\"id\":" + id + ",\"content\":\"" + added[i] +
            "\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}";
        added_json += (i ? "," : "") + token;
        added_decoder += (i ? "," : "") + std::string("\"") + id + "\":" + token;
    }
    added_json += "]";
    added_decoder += "}";
    const std::string merges = "\xC4\xA0 h\n\xC4\xA0h i\n";
    write(dir / "vocab.json", vocab);
    write(dir / "merges.txt", "#version: 0.2\n" + merges);
    write(dir / "tokenizer.json", "{\"added_tokens\":" + added_json +
        ",\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab + ",\"merges\":[\"\xC4\xA0 h\",\"\xC4\xA0h i\"]}}");
    write(dir / "tokenizer_config.json", "{\"added_tokens_decoder\":" + added_decoder + "}");
    write(dir / "config.json", "{\"model_type\":\"whisper\",\"num_mel_bins\":80,\"max_source_positions\":1500,"
        "\"d_model\":64,\"encoder_attention_heads\":2,\"encoder_layers\":1,\"encoder_ffn_dim\":256,"
        "\"decoder_layers\":2,\"decoder_attention_heads\":2,\"decoder_ffn_dim\":256,\"vocab_size\":" +
        std::to_string(vocab_size) + ",\"max_target_positions\":448,\"eos_token_id\":5,"
        "\"activation_function\":\"gelu\"}");
    write(dir / "generation_config.json", "{\"alignment_heads\":[[1,0],[1,1]],\"suppress_tokens\":" + suppress + "}");
    // A safetensors file with an empty header: assets never read tensors.
    const std::string header = "{}      ";
    const uint64_t length = header.size();
    std::string weights(reinterpret_cast<const char *>(&length), sizeof(length));
    write(dir / "model.safetensors", weights + header);
    return dir;
}

int32_t id_of(const CrisperWhisperAssets & assets, const std::string & token) {
    const auto id = assets.tokenizer->find_token_id(token);
    require(id.has_value(), "token " + token);
    return *id;
}

std::string show(const std::vector<int32_t> & tokens) {
    std::string out;
    for (const auto id : tokens) {
        out += (out.empty() ? "" : " ") + std::to_string(id);
    }
    return out;
}

void require_tail(const CrisperWhisperAssets & assets, const std::vector<int32_t> & prompt, const std::string & language,
    const std::string & what) {
    const std::vector<int32_t> tail = {id_of(assets, "<|startoftranscript|>"), id_of(assets, "<|" + language + "|>"),
        id_of(assets, "<|transcribe|>"), id_of(assets, "<|notimestamps|>")};
    require(prompt.size() >= tail.size() && std::equal(tail.begin(), tail.end(), prompt.end() - 4),
        what + ": prompt ends with the task tokens (" + show(prompt) + ")");
}

bool contains(const std::vector<int32_t> & tokens, int32_t id) {
    return std::find(tokens.begin(), tokens.end(), id) != tokens.end();
}

void test_plain_whisper(const std::filesystem::path & spec) {
    // Out-of-range ids are dropped, as for CrisperWhisper.
    const auto dir = make_checkpoint("plain", false, "[1,3,-1,9999]");
    engine::model_spec::ScopedSpecOverride scoped(spec, dir);
    const auto assets = load_assets(dir);
    require(assets->suppress == std::vector<int32_t>{1, 3}, "plain: suppress_tokens from generation_config");

    const auto sot = id_of(*assets, "<|startoftranscript|>");
    const auto ru = id_of(*assets, "<|ru|>");
    const auto transcribe = id_of(*assets, "<|transcribe|>");
    const auto notimestamps = id_of(*assets, "<|notimestamps|>");
    const auto previous = id_of(*assets, "<|startofprev|>");
    const auto hi = id_of(*assets, "\xC4\xA0hi");

    // First window: only the task tokens, in both modes.
    const std::vector<int32_t> first = {sot, ru, transcribe, notimestamps};
    require(assets->prompt("ru", "verbatim") == first, "plain verbatim, no context: " + show(assets->prompt("ru", "verbatim")));
    require(assets->prompt("ru", "intended") == first, "plain intended, no context");

    // Continuation windows: the previous text after <|startofprev|>, with a leading space as Whisper encodes it.
    const std::vector<int32_t> next = {previous, hi, sot, ru, transcribe, notimestamps};
    require(assets->prompt("ru", "verbatim", "hi") == next, "plain verbatim with context: " +
        show(assets->prompt("ru", "verbatim", "hi")));
    require(assets->prompt("ru", "intended", "hi") == next, "plain intended with context");

    bool refused = false;
    try {
        (void) assets->prompt("ru", "verbatimize", {}, "hi");
    } catch (const std::runtime_error &) {
        refused = true;
    }
    require(refused, "plain: verbatimize is refused");
}

void test_crisperwhisper(const std::filesystem::path & spec) {
    const auto dir = make_checkpoint("crisper", true, "[]");
    engine::model_spec::ScopedSpecOverride scoped(spec, dir);
    const auto assets = load_assets(dir);
    require(assets->suppress.empty(), "crisper: empty suppress_tokens");

    const auto previous = id_of(*assets, "<|startofprev|>");
    const auto context = id_of(*assets, "<ctx>");
    const auto context_end = id_of(*assets, "<ectx>");
    for (const std::string mode : {"verbatim", "intended"}) {
        const auto prompt = assets->prompt("en", mode, "hi");
        for (int i = 0; i < 5; ++i) {
            require(prompt.at(static_cast<size_t>(i)) == id_of(*assets, "[" + mode + "_" + std::to_string(i + 1) + "]"),
                "crisper " + mode + ": mode tokens first (" + show(prompt) + ")");
        }
        require(contains(prompt, context) && contains(prompt, context_end), "crisper " + mode + ": <ctx> context");
        require(!contains(prompt, previous), "crisper " + mode + ": no <|startofprev|>");
        require_tail(*assets, prompt, "en", "crisper " + mode);
    }
    const auto verbatimize = assets->prompt("en", "verbatimize", {}, "hi");
    require(verbatimize.front() == id_of(*assets, "[verbatim_1]") && contains(verbatimize, id_of(*assets, "<vtx>")),
        "crisper: verbatimize prompt");
    require_tail(*assets, verbatimize, "en", "crisper verbatimize");
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "usage: crisperwhisper_prompt_test <model_specs/crisperwhisper.json>\n";
        return 2;
    }
    try {
        test_plain_whisper(argv[1]);
        test_crisperwhisper(argv[1]);
    } catch (const std::exception & error) {
        std::cerr << "crisperwhisper_prompt_test: " << error.what() << "\n";
        return 1;
    }
    std::cout << "crisperwhisper_prompt_test: ok\n";
    return 0;
}
