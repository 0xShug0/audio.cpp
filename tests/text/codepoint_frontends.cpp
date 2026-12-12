// Manual model-frontend A/B probe. Prints complete results before timing the
// production operation; baseline and candidate use the identical input corpus.
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/text/codepoints.h"
#include "../unittests/test_assert.h"

#if defined(TEXT_CODEPOINT_MODEL_SUPERTONIC)
#include "engine/models/supertonic/tokenizer_text.h"
#elif defined(TEXT_CODEPOINT_MODEL_KALE)
#include "engine/community_models/kale_tts/frontend.h"
#elif defined(TEXT_CODEPOINT_MODEL_PIPER)
#include "engine/community_models/piper_tts/assets.h"
#include "engine/community_models/piper_tts/frontend.h"
#endif

#include <chrono>
#include <iostream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#ifndef TEXT_CODEPOINT_BASELINE
void check_shared_operations() {
    namespace text = engine::text;
    using engine::test::require;
    const std::string input = std::string("A\0", 2) + "𠀀e\u0301";
    const std::u32string scalars{U'A', U'\0', U'𠀀', U'e', U'\u0301'};
    require(text::utf8_to_utf32(input) == scalars && text::utf32_to_utf8(scalars) == input,
        "UTF-32 conversion preserves scalar order and original UTF-8 bytes");
    const std::vector<uint32_t> values(scalars.begin(), scalars.end());
    require(text::decode_codepoints(input) == values && text::encode_codepoints(values) == input,
        "numeric-vector conversion agrees with UTF-32 conversion");
    for (const auto cp : {uint32_t{0xD800}, uint32_t{0xDFFF}, uint32_t{0x110000}, uint32_t{0xFFFFFFFF}}) {
        bool rejected = false;
        try { (void)text::encode_codepoints({cp}); }
        catch (const std::invalid_argument &) { rejected = true; }
        require(rejected, "encoding rejects surrogate and out-of-range scalars");
    }
}
#endif

[[maybe_unused]] void print(const std::string & value) { std::cout << engine::io::json::stringify_string(value); }
template<typename T> void print(const T & value) { std::cout << value; }
template<typename T> void print(const std::vector<T> & values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) { if (i) std::cout << ','; print(values[i]); }
    std::cout << ']';
}
[[maybe_unused]] size_t result_size(const std::string & value) { return value.size(); }
template<typename T> size_t result_size(const std::vector<T> & value) { return value.size(); }
template<typename T> size_t result_size(const T &) { return 1; }

std::vector<std::string> corpus() {
    const std::string sentence = "The morning light filled the room. We prepared for a walk through the park, beside the river. ";
    std::string long_text;
    for (int i = 0; i < 64; ++i) long_text += sentence;
    return {sentence, "état, Straße, mañana. café e\u0301", "こんにちは。今天一起散步！", "𠀀 😀 ｶﾅ カナ かな",
        "[laugh] <en>Hello</en> <|emotion_1|> (quietly) world!", long_text};
}

template<typename Function>
void check(const char * label, const std::vector<std::string> & inputs, Function function, int repeats) {
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto result = function(inputs[i]);
        std::cout << label << " case=" << i << " result=";
        print(result);
        std::cout << '\n';
    }
    volatile size_t retained = 0;
    for (const auto index : {size_t{0}, inputs.size() - 1}) {
        const auto started = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) retained += result_size(function(inputs[index]));
        const auto elapsed = engine::debug::elapsed_ms(started);
        engine::debug::timing_log_scalar(std::string("text.codepoints.") + label +
            (index ? ".long.ms_per_call" : ".short.ms_per_call"), elapsed / repeats);
    }
    if (retained == 0) throw std::runtime_error("frontend probe produced no results");
}

} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) != "--log" || argc > 4)
            throw std::invalid_argument("usage: codepoint_frontend_probe --log [repeats] [model.gguf]");
        const int repeats = argc >= 3 ? std::stoi(argv[2]) : 100;
        if (repeats <= 0) throw std::invalid_argument("repeats must be positive");
        engine::debug::configure_logging({true, std::nullopt});
        const auto started = std::chrono::steady_clock::now();
#ifndef TEXT_CODEPOINT_BASELINE
        check_shared_operations();
#endif
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        const auto inputs = corpus();
#if defined(TEXT_CODEPOINT_MODEL_SUPERTONIC)
        if (argc != 4) throw std::invalid_argument("Supertonic probe requires model.gguf");
        namespace model = engine::models::supertonic;
        const model::SupertonicTextTokenizer tokenizer(model::load_supertonic_assets(argv[3]));
        check("supertonic_ids", std::vector<std::string>{inputs[0], inputs[1], inputs[2], "😀 カナ かな", inputs[4], inputs[5]}, [&](const auto & text) { return tokenizer.encode(text, "en").ids; }, repeats);
#elif defined(TEXT_CODEPOINT_MODEL_KALE)
        if (argc != 4) throw std::invalid_argument("Kale probe requires model.gguf");
        namespace model = engine::models::kale_tts;
        const auto assets = model::load_kale_assets(argv[3]);
        const model::KaleFrontend frontend(*assets, {}, {});
        check("kale_ids", std::vector<std::string>{"həlˈəʊ wˈɜːld", "kɹiːˈeɪt ðə nˈɛkst θˈɪŋ"},
            [&](const auto & text) { return frontend.phoneme_ids(text); }, repeats);
        if (const auto * ettin = frontend.ettin()) {
            check("kale_ettin", inputs, [&](const auto & text) {
                const auto encoded = ettin->encode(text);
                std::vector<int64_t> result(encoded.ids.begin(), encoded.ids.end());
                for (const auto & offset : encoded.offsets) {
                    result.insert(result.end(), {offset.first, offset.second});
                }
                return result;
            }, repeats);
            check("kale_wavg", inputs, [&](const auto & text) {
                return model::ettin_inputs(*ettin, text, "The previous sentence.").wavg;
            }, repeats);
        }
#elif defined(TEXT_CODEPOINT_MODEL_PIPER)
        if (argc != 4) throw std::invalid_argument("Piper probe requires model.gguf");
        namespace model = engine::models::piper_tts;
        const auto assets = model::load_piper_tts_assets(argv[3]);
        const model::PiperTtsFrontend frontend({}, {}, assets->config.espeak_voice,
            assets->config.phoneme_id_map, 100000);
        check("piper_ids", std::vector<std::string>{inputs.front(), "Café, mañana! A quiet voice; three birds.", inputs.back()},
            [&](const auto & text) { return frontend.encode(text).token_ids; }, repeats);
#endif
        engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started));
        return 0;
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}
